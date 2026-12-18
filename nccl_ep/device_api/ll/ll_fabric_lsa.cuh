/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../handle.cuh"
#include "ll_fabric.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

#if NCCL_EP_CFT_DEVICE_SUPPORTED

// Apply the wave mask before deduplicating ranks, including in the independent census.
template <typename Index>
__device__ __forceinline__ int lsaCftExpert(const StoreDispatchInput& input, Index expert) {
    const int id = static_cast<int>(expert);
    return id >= 0 && (input.expert_mask == nullptr || test_bit(input.expert_mask, id)) ? id : -1;
}

// Match getExpertRankIdx for a nonnegative ID. As in the Host
// routing census, the high product is the quotient or one less.
__device__ __forceinline__ int lsaCftRank(const StoreDispatchTransport& transport, int id) {
    return storeQuotient(id, transport.local_experts, transport.cft->expertRankReciprocal);
}

// LsaCftSmem sized from the prepared rank and token counts. One bit per
// CTA-local row records its destinations. The reservation scan assigns a
// contiguous range of slots and a header batch offset to each destination.
struct LsaCftRouting {
    unsigned long long* masks;
    int* base;
    int* count;
    int* offset;
    int words;

    __device__ __forceinline__ int slot(int peer, int row) const {
        if (words == 1) {
            return base[peer] + __popcll(masks[peer] & ((1ull << (row % 64)) - 1));
        }
        const auto* mask = masks + peer * words;
        const int index = row / 64;
        int before = 0;
#pragma unroll 1
        for (int word = 0; word < index; ++word) {
            before += __popcll(mask[word]);
        }
        return base[peer] + before + __popcll(mask[index] & ((1ull << (row % 64)) - 1));
    }

    __device__ __forceinline__ void reserve(int* sent, int ranks, int lane) const {
        int carry = 0;
        for (int first = 0; first < ranks; first += kWarpSize) {
            const int peer = first + lane;
            int rows = 0;
            if (peer < ranks) {
                const auto* mask = masks + peer * words;
                rows = __popcll(mask[0]);
#pragma unroll 1
                for (int word = 1; word < words; ++word) {
                    rows += __popcll(mask[word]);
                }
            }
            int prefix = rows;
#pragma unroll
            for (int distance = 1; distance < kWarpSize; distance *= 2) {
                const int prior = __shfl_up_sync(kStoreWarpMask, prefix, distance);
                if (lane >= distance) {
                    prefix += prior;
                }
            }
            const int total = __shfl_sync(kStoreWarpMask, prefix, kWarpSize - 1);
            if (peer < ranks) {
                count[peer] = rows;
                offset[peer] = carry + prefix - rows;
                base[peer] = rows == 0 ? 0 : atomic_add_relaxed_global(sent + peer, rows);
            }
            carry += total;
        }
        __syncwarp();
    }
};

template <typename Index, int kTopK>
__device__ __forceinline__ void routeLsaCftRows(
    const StoreDispatchTransport& transport, const StoreDispatchInput& input, const LsaCftRouting& routes,
    StoreDispatchShare share, int rows, int* list, int* destinations, int helper, int helpers, int lane) {
    for (int row = helper; row < rows; row += helpers) {
        const int token = share.index + row * share.count;
        int peer = -1;
        if (lane < kTopK) {
            const auto expert = ld_volatile_global(
                static_cast<const Index*>(input.experts) + static_cast<size_t>(token) * kTopK + lane);
            const int id = lsaCftExpert(input, expert);
            if (id >= 0) {
                peer = lsaCftRank(transport, id);
            }
        }
        const auto same = __match_any_sync(kStoreWarpMask, peer);
        const bool leader = peer >= 0 && lane == __ffs(same) - 1;
        const auto selected = __ballot_sync(kStoreWarpMask, leader);
        if (leader) {
            const int pos = __popc(selected & ((1u << lane) - 1));
            list[row * kTopK + pos] = peer;
            atomic_or_relaxed_shared(routes.masks + peer * routes.words + row / 64, 1ull << (row % 64));
        }
        if (lane == 0) {
            destinations[row] = __popc(selected);
        }
    }
}

// Each lane reads its route once per token. Header helpers replicate that
// entry to each destination, as in lsaCftPrepareHeaders.
struct LsaCftHeaderEntry {
    uint16_t expert;
    float weight;

    template <int kTopK>
    __device__ __forceinline__ void write(uint8_t* dst, int token, int lane) const {
        auto* header = reinterpret_cast<nccl_ep::ll::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(dst);
        if (lane == 0) {
            header->token_id = token;
        }
        if (lane < kTopK) {
            header->rtr[lane].expert_id = expert;
            header->rtr[lane].topk_weight = weight;
        }
    }
};

template <typename Index, typename Weight, int kTopK>
__device__ __forceinline__ LsaCftHeaderEntry loadLsaCftHeader(
    const StoreDispatchInput& input, int token, int lane) {
    LsaCftHeaderEntry entry{};
    if (lane < kTopK) {
        const size_t route = static_cast<size_t>(token) * kTopK + lane;
        const auto expert = ld_volatile_global(static_cast<const Index*>(input.experts) + route);
        const int id = lsaCftExpert(input, expert);
        entry.expert = id < 0 ? kStoreNoExpert : static_cast<uint16_t>(id);
        entry.weight = static_cast<float>(static_cast<const Weight*>(input.weights)[route]);
    }
    return entry;
}

// Geometry fixes the token stride at compile time. The scale stride is a
// tensor property of the prepared handle and can vary at the same width.
template <class Geometry, bool kForward>
__device__ __forceinline__ void stageLsaCftRow(
    nccl_ep::ll::CftSendContext<Geometry>& ctx, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, int slot, int token) {
    if constexpr (!kForward) {
        const nccl_ep::ll::CftMessageLayout msg{
            wire.header_bytes, wire.data_bytes, wire.data_bytes, wire.packet_bytes, 0};
        nccl_ep::ll::cftStagePayload(ctx, slot, reinterpret_cast<const int4*>(input.tokens + token * wire.data_bytes),
                                    msg);
        return;
    }
    const size_t scale = wire.scale_bytes;
    auto* dst = ctx.tile(slot) + slot * scale + Geometry::kPayloadOffset;
    auto* barrier = ctx.tmaMbars + slot;
    nccl_ep::cft::cft_tma_expect_tx(barrier, static_cast<unsigned>(wire.data_bytes + scale));
    nccl_ep::cft::cft_tma_g2s(dst, input.tokens + token * wire.data_bytes, static_cast<unsigned>(wire.data_bytes),
                             barrier);
    if constexpr (kForward) {
        nccl_ep::cft::cft_tma_g2s(dst + wire.data_bytes, input.scales + token * scale,
                                 static_cast<unsigned>(scale), barrier);
    }
}

template <class Geometry, bool kForward, int kTopK>
__device__ __forceinline__ void putLsaCftRow(
    nccl_ep::ll::CftSendContext<Geometry>& ctx, const nccl_ep::ll::cft_dispatch_args_t& cft,
    const nccl_ep::ll::CftSelfDestination& self, const StoreDispatchWire& wire, const LsaCftRouting& routes,
    const uint8_t* tile, const int* list, const int* pairs, int row, int peers, int rank, int capacity) {
    if constexpr (!Geometry::kZeroCopy && !kForward) {
        const nccl_ep::ll::CftMessageLayout msg{
            wire.header_bytes, wire.data_bytes, wire.data_bytes, wire.packet_bytes, capacity};
        nccl_ep::ll::cftPutToken(ctx, cft, self, msg, pairs, tile, (1u << peers) - 1, 0, rank,
                                /*skipHdr=*/true, /*uncountedPayload=*/true);
        return;
    }
    if constexpr (!Geometry::kZeroCopy) {
        nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release, nccl_ep::cft::ProxyType::Generic,
                               nccl_ep::cft::ProxyType::Fabric, nccl_ep::cft::FenceScope::Cta);
    }
    const auto* payload = tile + Geometry::kPayloadOffset;
#pragma unroll 1
    for (int i = 0; i < peers; ++i) {
        const int peer = Geometry::kZeroCopy ? list[row * kTopK + i] : pairs[2 * i];
        const int slot = Geometry::kZeroCopy ? routes.slot(peer, row) : pairs[2 * i + 1];
        if (peer == rank) {
            const bool separate_scales = kForward && self.scaleBase != nullptr;
            const size_t stride = wire.data_bytes + (separate_scales ? 0 : wire.scale_bytes);
            nccl_ep::cft::cft_tma_s2g(self.payloadBase + slot * stride, payload, static_cast<unsigned>(stride));
            if (separate_scales) {
                nccl_ep::cft::cft_tma_s2g(self.scaleBase + slot * wire.scale_bytes, payload + wire.data_bytes,
                                         static_cast<unsigned>(wire.scale_bytes));
            }
            nccl_ep::cft::cft_bulk_commit();
        } else if constexpr (Geometry::kZeroCopy) {
            const size_t output = static_cast<size_t>(rank) * capacity + slot;
            ctx.fabric.put(ncclCoopThread{}, ctx.leMirror[peer], cft.outputOffset + output * wire.data_bytes,
                           payload, static_cast<unsigned>(wire.data_bytes));
            if constexpr (kForward) {
                ctx.fabric.put(ncclCoopThread{}, ctx.leMirror[peer], cft.scaleOutputOffset + output * wire.scale_bytes,
                               payload + wire.data_bytes, static_cast<unsigned>(wire.scale_bytes));
            }
        } else {
            const auto base = cft.parityOff + rank * cft.srcRankRegionBytes;
            ctx.fabric.put(ncclCoopThread{}, ctx.leMirror[peer], base + slot * wire.packet_bytes,
                           tile, static_cast<unsigned>(wire.packet_bytes));
        }
    }
}

template <class Geometry>
__device__ __forceinline__ void putLsaCftHeaders(
    nccl_ep::ll::CftSendContext<Geometry>& ctx, const nccl_ep::ll::cft_dispatch_args_t& cft,
    const StoreDispatchTransport& transport, const LsaCftRouting& routes, const uint8_t* headers,
    size_t header_bytes, unsigned settle_units) {
    unsigned units = 0;
    for (int peer = 0; peer < transport.ranks; ++peer) {
        if (peer != transport.rank) {
            units += static_cast<unsigned>(routes.count[peer] * header_bytes / 16);
        }
    }
    if (units == 0) {
        return;
    }
    if (ctx.fabric.pendingTxCount + units > settle_units) {
        nccl_ep::ll::cftDrainPuts(ctx, transport.timeout_cycles, transport.host_error, transport.rank);
    }
    nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release, nccl_ep::cft::ProxyType::Generic,
                           nccl_ep::cft::ProxyType::Fabric, nccl_ep::cft::FenceScope::Cta);
    const auto region = cft.parityOff + transport.rank * cft.srcRankRegionBytes;
#pragma unroll 1
    for (int peer = 0; peer < transport.ranks; ++peer) {
        if (peer == transport.rank || routes.count[peer] == 0) {
            continue;
        }
        ctx.fabric.put(ncclCoopThread{}, ctx.leMirror[peer], region + routes.base[peer] * header_bytes,
                       headers + routes.offset[peer] * header_bytes,
                       static_cast<unsigned>(routes.count[peer] * header_bytes));
    }
    ctx.fabric.submit(ncclCoopThread{});
}

template <typename Index, typename Weight, int kTopK, class Geometry, bool kForward>
__device__ __forceinline__ void streamLsaCftRows(
    nccl_ep::ll::CftSendContext<Geometry>& ctx, const nccl_ep::ll::cft_dispatch_args_t& cft,
    const nccl_ep::ll::CftSelfDestination& self, const StoreDispatchTransport& transport,
    const StoreDispatchWire& wire, const StoreDispatchInput& input, const LsaCftRouting& routes,
    const int* list, const int* destinations, StoreDispatchShare share, int rows, unsigned settle_units, int lane) {
    for (int row = 0; row < rows; ++row) {
        const int stage = row % Geometry::kRingDepth;
        auto* tile = ctx.tile(stage) + stage * (kForward ? wire.scale_bytes : 0);
        int* pairs = ctx.destScratch + stage * (nccl_ep::ll::kCftDestScratchInts / 2);
        const int peers = destinations[row];
        if constexpr (!Geometry::kZeroCopy) {
            int self_slot = -1;
            if (lane < peers) {
                const int peer = list[row * kTopK + lane];
                const int slot = routes.slot(peer, row);
                pairs[2 * lane] = peer;
                pairs[2 * lane + 1] = slot;
                if (peer == transport.rank) {
                    self_slot = slot;
                }
            }
            self_slot = __reduce_max_sync(kStoreWarpMask, self_slot);
            const int token = share.index + row * share.count;
            const auto entry = loadLsaCftHeader<Index, Weight, kTopK>(input, token, lane);
            entry.template write<kTopK>(tile, token, lane);
            __syncwarp();
            if (self_slot >= 0) {
                auto* output = reinterpret_cast<int4*>(self.recvBase + self_slot * wire.header_bytes);
                const auto* source = reinterpret_cast<const int4*>(tile);
                for (int i = lane; i < static_cast<int>(wire.header_bytes / sizeof(int4)); i += kWarpSize) {
                    st_na_global(output + i, source[i]);
                }
            }
            __syncwarp();
        }
        if (lane == 0) {
            uint32_t phase = (row / Geometry::kRingDepth) & 1;
            nccl_ep::ll::cftAwaitStagedPayload(ctx, stage, &phase, transport.timeout_cycles,
                                               transport.host_error, transport.rank);
            if (row + 1 < rows) {
                stageLsaCftRow<Geometry, kForward>(ctx, wire, input, stage ^ 1,
                                                  share.index + (row + 1) * share.count);
            }
            if (peers != 0) {
                putLsaCftRow<Geometry, kForward, kTopK>(ctx, cft, self, wire, routes, tile, list, pairs,
                                                       row, peers, transport.rank, transport.capacity);
                nccl_ep::ll::cftReleaseTile(ctx);
                if (ctx.fabric.pendingTxCount >= settle_units) {
                    nccl_ep::ll::cftDrainPuts(ctx, transport.timeout_cycles, transport.host_error, transport.rank);
                }
            }
        }
    }
    __syncwarp();
}

template <typename Index, typename Weight, int kWidth, int kTopK, ncclDataType_t kType,
          bool kForward, bool kDirect, bool kContiguousWorker = false, typename Clear>
__device__ __forceinline__ StoreDispatchStatus sendLsaCftWorker(
    const ncclEpDevHandle& d, const StoreDispatchTransport& transport, const StoreDispatchWave& wave,
    const StoreDispatchWire& wire, const StoreDispatchInput& input, StoreDispatchShare share, unsigned slot,
    Clear clear) {
    namespace host = nccl_ep::ll;
    using Geometry = host::CftTileGeometry<kWidth, kTopK, NCCL_EP_LAYOUT_RANK_MAJOR, kDirect,
                                           static_cast<int>(kWidth * size_u8<kType>())>;
    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread / kWarpSize;
    const int lane = thread % kWarpSize;
    const int warps = static_cast<int>(blockDim.x) / kWarpSize;
    // A whole-operation CTA also visits these prepared partitions in order.
    const int full = d.dev_slot.cft_rows_per_worker;
    const int remainder = input.token_count - full * share.count;
    const int rows_max = full + (remainder != 0);
    const int rows = full + (share.index < remainder);
    const int words = d.dev_slot.cft_mask_words;
    const auto cft = countedDispatchArgs(*transport.cft);
    const size_t scale_bytes = kForward ? wire.scale_bytes : 0;
    const size_t ring_bytes = Geometry::kTilesBytes + Geometry::kRingDepth * scale_bytes;
    const unsigned settle_units = Geometry::kTxSettleUnits - static_cast<unsigned>(kTopK * scale_bytes / 16);

    extern __shared__ __align__(128) uint8_t stages[];
    __shared__ nccl_ep::cft::Smem fabric;
    __shared__ __align__(8) uint64_t barriers[Geometry::kRingDepth];
    auto ctx = host::cftCarveSendContext<Geometry>(stages, &fabric, barriers, transport.ranks);
    // The scale plane extends both tiles ahead of the ID mirror.
    auto* mirror = stages + ring_bytes;
    ctx.leMirror = reinterpret_cast<uint32_t*>(mirror);
    // Align offsets within the shared allocation. Rounding an integer
    // pointer here loses the shared address space for the entire routing scan.
    const size_t mirror_bytes = align<size_t>(transport.ranks * sizeof(uint32_t), 16);
    ctx.destScratch = reinterpret_cast<int*>(mirror + mirror_bytes);
    const size_t list_offset = ring_bytes + mirror_bytes + host::kCftDestScratchBytes;
    int* list = reinterpret_cast<int*>(stages + list_offset);
    int* destinations = list + rows_max * kTopK;
    const size_t list_bytes = rows_max * (kTopK + 1) * sizeof(int);
    auto* headers = stages + align<size_t>(list_offset + list_bytes, 16);
    const size_t batch_bytes = kDirect ? rows_max * kTopK * wire.header_bytes : 0;
    auto* masks = reinterpret_cast<unsigned long long*>(headers + batch_bytes);
    int* base = reinterpret_cast<int*>(masks + words * transport.ranks);
    const LsaCftRouting routes{masks, base, base + transport.ranks, base + 2 * transport.ranks, words};
    auto* self_headers = transport.receive + transport.rank * wire.source_region_bytes;
    const size_t first = static_cast<size_t>(transport.rank) * transport.capacity;
    const bool indexed = !kContiguousWorker && d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_INDEXED;
    auto* output = static_cast<uint8_t*>(d.recv_out.base) + slot * d.wave_window_strides.recv_out_slot_bytes;
    const host::CftSelfDestination self{
        self_headers, indexed ? self_headers + wire.split_headers_bytes : output + first * wire.data_bytes,
        kForward && !indexed ? static_cast<uint8_t*>(d.recv_out_scales) +
            (slot * static_cast<size_t>(transport.ranks) * transport.capacity + first) * scale_bytes : nullptr};
#pragma unroll 1
    for (int i = thread; i < words * transport.ranks; i += warps * kWarpSize) {
        masks[i] = 0;
    }
    if (warp == 0) {
        host::cftInitSender(ctx, cft.peerLeIds, transport.ranks, lane);
    }
    __syncthreads();

    if (warp == 0) {
        if (lane == 0 && rows != 0) {
            stageLsaCftRow<Geometry, kForward>(ctx, wire, input, 0, share.index);
        }
    } else {
        routeLsaCftRows<Index, kTopK>(
            transport, input, routes, share, rows, list, destinations, warp - 1, warps - 1, lane);
        clear(share, thread - kWarpSize, (warps - 1) * kWarpSize);
    }
    // Barrier A publishes all routing bits before the reservation scan.
    __syncthreads();
    if (warp == 0) {
        routes.reserve(wave.sent, transport.ranks, lane);
    }
    if constexpr (kDirect) {
        __syncthreads(); // Header helpers consume warp zero's reservation ranges.
        if (warp != 0) {
            for (int row = warp - 1; row < rows; row += warps - 1) {
                const int token = share.index + row * share.count;
                const auto entry = loadLsaCftHeader<Index, Weight, kTopK>(input, token, lane);
                const int peers = destinations[row];
                for (int i = 0; i < peers; ++i) {
                    const int peer = list[row * kTopK + i];
                    const int position = routes.slot(peer, row);
                    const int batch = routes.offset[peer] + position - routes.base[peer];
                    auto* dst = peer == transport.rank ? self_headers + position * wire.header_bytes :
                                                        headers + batch * wire.header_bytes;
                    entry.template write<kTopK>(dst, token, lane);
                }
            }
        }
    }
    if (warp == 0) {
        streamLsaCftRows<Index, Weight, kTopK, Geometry, kForward>(ctx, cft, self, transport, wire,
            input, routes, list, destinations, share, rows, settle_units, lane);
    }
    if constexpr (kDirect) {
        __syncthreads(); // All batch headers must be ready before the fabric release.
        if (thread == 0) {
            putLsaCftHeaders(ctx, cft, transport, routes, headers, wire.header_bytes, settle_units);
        }
    }
    if (thread == 0) {
        finishCftSender(ctx, transport);
        nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release, nccl_ep::cft::ProxyType::Fabric,
                               nccl_ep::cft::ProxyType::Generic, nccl_ep::cft::FenceScope::Sys);
    }
    __syncthreads(); // Barrier B joins the transport drain before count publication.
    if (thread == 0) {
        atomic_add_release_global(transport.count + transport.rank,
            (1 << host::kLsaCftCtaShift) | routes.count[transport.rank]);
    }
    host::lsaCftFinishAndPublish(warp, warps, lane, wave.completed, share.count, transport.ranks, wave.sent,
        transport.rank, transport.count, transport.count_offset, transport.windows, transport.comm,
        transport.host_error, wave.expected);
    return StoreDispatchStatus::Success;
}
#endif

template <typename Index, typename Weight, int kWidth, int kTopK, ncclDataType_t kType, ncclEpDispQuant_t kRecipe,
          bool kContiguousWorker = false, typename Clear>
__device__ __forceinline__ StoreDispatchStatus sendLsaCft(
    const ncclEpDevHandle& d, const StoreDispatchTransport& transport, const StoreDispatchWave& wave,
    const StoreDispatchWire& wire, const StoreDispatchInput& input, StoreDispatchShare share, unsigned slot,
    Clear clear) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    constexpr bool kForward = kRecipe == NCCL_EP_DISP_QUANT_FWD;
    if constexpr (kContiguousWorker) {
        if (d.zero_copy) {
            return sendLsaCftWorker<Index, Weight, kWidth, kTopK, kType, kForward, true, true>(
                d, transport, wave, wire, input, share, slot, clear);
        }
        return sendLsaCftWorker<Index, Weight, kWidth, kTopK, kType, kForward, false, true>(
            d, transport, wave, wire, input, share, slot, clear);
    }
    // A whole-operation CTA iterates the prepared partitions so its mask
    // extent, dynamic scratch and expected self arrivals remain unchanged.
    for (int worker = share.index; worker < transport.cft_lsa_workers; worker += share.count) {
        const StoreDispatchShare part{worker, transport.cft_lsa_workers};
        const auto status = d.zero_copy ?
            sendLsaCftWorker<Index, Weight, kWidth, kTopK, kType, kForward, true>(
                d, transport, wave, wire, input, part, slot, clear) :
            sendLsaCftWorker<Index, Weight, kWidth, kTopK, kType, kForward, false>(
                d, transport, wave, wire, input, part, slot, clear);
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
    }
    return StoreDispatchStatus::Success;
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
