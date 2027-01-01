/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "device/lamport.cuh"
#include "ll_fabric_lsa.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

template <typename Index>
struct CompactCftLoads {
    Index expert;
    float weight;
};

// The whole-role overload uses one CTA. Worker calls reserve the final
// CTA even when the token workers publish the counts themselves.
__host__ __device__ constexpr int compactCftTokenWorkers(int workers) {
    return workers == 1 ? 1 : workers - 1;
}

#if NCCL_EP_CFT_DEVICE_SUPPORTED
// The count CTA owns the census, independently of the token CTAs issuing
// the payloads. Match lsaCftCountCta's packing of routing rows per warp.
template <int kTopK, typename Index>
__device__ __forceinline__ StoreDispatchStatus countCompactCftRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchInput& input,
    int* counts, int thread, int threads) {
    namespace host = nccl_ep::ll;
    constexpr int kRows = host::lsaCftCountRowsPerWarp(kTopK);
    constexpr int kLanes = kWarpSize / kRows;
    const int lane = get_lane_id();
    const int counters = threads - kWarpSize;
    const int count_warps = counters / kWarpSize;
    // The compact launch reserves one aligned counter and peer pointer
    // per rank. Match lsaCftCountCta: overlap the last warp's idle-bank
    // release with routing loads and address resolution in the other warps.
    auto** peers = reinterpret_cast<int**>(counts + ((transport.ranks + 1) & ~1));
    if (thread >= counters) {
        __syncwarp();
        memory_fence_release_sys();
    } else {
        const int row = lane / kLanes;
        const int route = lane % kLanes;
        const auto load = [&](int batch) {
            const int token = (batch * count_warps + thread / kWarpSize) * kRows + row;
            const auto* experts = static_cast<const Index*>(input.experts);
            return route < kTopK && token < input.token_count ?
                ld_volatile_global(experts + static_cast<size_t>(token) * kTopK + route) : Index{-1};
        };
        const auto count = [&](Index expert) {
            const int id = lsaCftExpert(input, expert);
            const int peer = id >= 0 ? lsaCftRank(transport, id) : -1;
            const int key = peer < 0 ? -1 : ((row << 16) | peer);
            const unsigned same = __match_any_sync(kStoreWarpMask, key);
            if (peer >= 0 && lane == __ffs(same) - 1) {
                atomicAdd(counts + peer, 1);
            }
        };
        constexpr int kEarlyBatches = 4;
        Index early[kEarlyBatches];
#pragma unroll
        for (int batch = 0; batch < kEarlyBatches; ++batch) {
            early[batch] = load(batch);
        }
        for (int rank = thread; rank < transport.ranks; rank += counters) {
            counts[rank] = 0;
            if (rank != transport.rank) {
                peers[rank] = static_cast<int*>(ncclGetPeerPointer(transport.windows[0],
                    transport.count_offset + static_cast<size_t>(transport.rank) * sizeof(int), rank));
            }
        }
        host::syncSmGroup(host::kLsaCftCountBarrier, counters);
#pragma unroll
        for (int batch = 0; batch < kEarlyBatches; ++batch) {
            count(early[batch]);
        }
#pragma unroll 1
        for (int batch = kEarlyBatches; batch * count_warps * kRows < input.token_count; batch += 2) {
            const auto first = load(batch);
            const auto second = load(batch + 1);
            count(first);
            count(second);
        }
    }
    __syncthreads();
    if (thread >= counters) {
        // Only the byte counter makes the remote payload visible. The packed
        // size word itself needs release ordering for the self source only.
        constexpr unsigned kHead = host::kLsaCftCountedFlag | (1u << host::kLsaCftCtaShift);
        for (int peer = lane; peer < transport.ranks; peer += kWarpSize) {
            const int total = counts[peer];
            if (wave.expected != nullptr) {
                wave.expected[peer] = total;
            }
            if (peer != transport.rank) {
                if (peers[peer] == nullptr) {
                    host::cftReportSendFailure(transport.host_error, transport.rank, peer, "count publish");
                } else {
                    st_relaxed_sys_global(peers[peer], static_cast<int>(kHead | static_cast<unsigned>(total)));
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            st_release_gpu_global(transport.count + transport.rank,
                static_cast<int>(kHead | static_cast<unsigned>(counts[transport.rank])));
        }
    }
    return StoreDispatchStatus::Success;
}

// Warp zero of a token CTA. Like issueCountedTokenLoadsCftLsa, the
// first payload and routing loads have no dependency on the active bank.
template <int kTopK, typename Index, typename Weight, bool kForward, typename Geometry>
__device__ __forceinline__ CompactCftLoads<Index> loadCompactCftToken(
    nccl_ep::ll::CftSendContext<Geometry>& sender, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, int token, int lane) {
    if (lane == 0) {
        nccl_ep::cft::cft_tma_mbar_init(sender.tmaMbars);
        stageLsaCftRow<Geometry, kForward>(sender, wire, input, 0, token);
    }
    const size_t route = static_cast<size_t>(token) * kTopK + lane;
    // As in issueCountedTokenLoadsCftLsa, issue both routing loads
    // together from the buffers bound at preparation.
    const Index expert = lane < kTopK ? ld_volatile_global(static_cast<const Index*>(input.experts) + route) :
                                       Index{-1};
    const float weight = lane < kTopK ? static_cast<float>(static_cast<const Weight*>(input.weights)[route]) : 0.f;
    return {expert, weight};
}

template <typename Index, typename Weight, int kWidth, int kTopK, ncclDataType_t kType>
__device__ __forceinline__ CompactCftLoads<Index> preloadCompactCft(
    const ncclEpDevHandle& d, const StoreDispatchWire& wire, const StoreDispatchInput& input,
    StoreDispatchShare share) {
    namespace host = nccl_ep::ll;
    using Geometry = host::CftTileGeometry<kWidth, kTopK, NCCL_EP_LAYOUT_RANK_MAJOR, true,
                                           static_cast<int>(kWidth * size_u8<kType>()), 0, 1>;
    const auto& plan = d.cft[0];
    const int token = share.index >> (__ffs(plan.destSplit) - 1);
    if (threadIdx.x < kWarpSize && share.index < compactCftTokenWorkers(share.count) && token < input.token_count) {
        extern __shared__ __align__(16) uint8_t compact_tiles[];
        auto* state = reinterpret_cast<ncclCftSmem*>(
            compact_tiles + sizeof(host::LsaCftCountedWireHeader<kTopK>));
        host::CftSendContext<Geometry> sender;
        host::cftCarveSendContext(sender, compact_tiles, state, &state->bar, d.num_ranks);
        return loadCompactCftToken<kTopK, Index, Weight, false>(sender, wire, input, token, get_lane_id());
    }
    return {};
}

// Warp 0 writes the staged token's compact header. Each distinct
// destination belongs to exactly one part, even for duplicate experts.
template <int kTopK, typename Index, typename Geometry>
__device__ __forceinline__ unsigned routeCompactCftToken(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchInput& input,
    nccl_ep::ll::CftSendContext<Geometry>& sender, CompactCftLoads<Index> loads,
    int token, int part, int lane, int* control) {
    namespace host = nccl_ep::ll;
    const auto& bank = *transport.cft;
    const auto expert = loads.expert;
    const float weight = loads.weight;
    const int id = lsaCftExpert(input, expert);
    auto* header = reinterpret_cast<host::LsaCftCountedWireHeader<kTopK>*>(sender.tile(0));
    if (lane == 0) {
        header->tokenId = token;
    }
    if (lane < kTopK) {
        header->expertIds[lane] = static_cast<uint16_t>(id + bank.lamportHdr);
        header->topkWeights[lane] = bank.lamportHdr && __float_as_uint(weight) == lamport::kSentinel ?
            __uint_as_float(lamport::sanitized_word<ncclFloat32>()) : weight;
    }
    __syncwarp();
    if (lane == 0) {
        ncclMemFence(ncclCoopThread{}, cuda::memory_order_release, ncclMemProxyType::Generic,
                               ncclMemProxyType::Fabric, ncclMemFenceScope::Cta);
    }
    // The header needs only the expert ID. Release it to the fabric
    // before resolving destination ranks and reserving slots.
    const int dest = id >= 0 ? lsaCftRank(transport, id) : -1;
    const unsigned same = __match_any_sync(kStoreWarpMask, dest);
    const bool first = dest >= 0 && lane == __ffs(same) - 1;
    bool mine = first;
    unsigned owned = __ballot_sync(kStoreWarpMask, first);
    if (bank.destSplit > 1) {
        const int ordinal = __popc(owned & ((1u << lane) - 1u));
        mine = first && (ordinal & (bank.destSplit - 1)) == part;
        owned = __ballot_sync(kStoreWarpMask, mine);
    }
    int self_slot = -1;
    int slot = 0;
    // The Host tiny-grid specialization assigns stable slots by counting
    // earlier tokens whose routing masks contain this rank.
    const int tiny = host::ll_lsa_cft_tiny_num_sms(true, input.token_count * bank.destSplit, transport.ranks);
    if (tiny >= 2 && bank.destSplit == 1) {
        int total = 0;
#pragma unroll
        for (int previous = 0; previous < 3; ++previous) {
            if (previous < token) {
                const Index prior = lane < kTopK ? static_cast<const Index*>(input.experts)[
                    static_cast<size_t>(previous) * kTopK + lane] : Index{-1};
                const int prior_id = lsaCftExpert(input, prior);
                const unsigned bit = prior_id >= 0 ? 1u << lsaCftRank(transport, prior_id) : 0u;
                const unsigned ranks = __reduce_or_sync(kStoreWarpMask, bit);
                if (mine) {
                    slot += (ranks >> dest) & 1u;
                }
                total += (ranks >> lane) & 1u;
            }
        }
        if (!bank.countCta && token == input.token_count - 1) {
            const unsigned ranks = __reduce_or_sync(kStoreWarpMask, dest >= 0 ? 1u << dest : 0u);
            if (lane < transport.ranks) {
                wave.sent[lane] = total + ((ranks >> lane) & 1u);
            }
        }
    } else if (mine) {
        if (input.token_count != 1) {
            slot = atomic_add_relaxed_global(wave.sent + dest, 1);
        } else if (!bank.countCta) {
            wave.sent[dest] = 1;
        }
    }
    if (mine) {
        const int pos = __popc(owned & ((1u << lane) - 1u));
        sender.destScratch[pos] = static_cast<int>(host::ll_lsa_cft_pack_counted_dest(dest, slot));
        if (dest == transport.rank) {
            self_slot = slot;
        }
    }
    self_slot = __reduce_max_sync(kStoreWarpMask, self_slot);
    if (lane == 0) {
        control[0] = self_slot;
    }
    return owned;
}

template <int kTopK, typename Weight, bool kForward, typename Geometry>
__device__ __forceinline__ void sendCompactCftSelf(
    const ncclEpDevHandle& d, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const uint8_t* tile, int token, int local_slot, unsigned slot, int lane) {
    namespace host = nccl_ep::ll;
    const int row = d.rank * d.max_tokens_per_rank + local_slot;
    const size_t metadata_row = static_cast<size_t>(slot) * d.num_ranks * d.max_tokens_per_rank + row;
    if (lane == 0) {
        auto* data = static_cast<uint8_t*>(d.recv_out.base) + slot * d.wave_window_strides.recv_out_slot_bytes;
        nccl_ep::cft::cft_tma_s2g(data + static_cast<size_t>(row) * wire.data_bytes, tile + Geometry::kPayloadOffset,
                                 static_cast<unsigned>(wire.data_bytes));
        if constexpr (kForward) {
            auto* scales = static_cast<uint8_t*>(d.recv_out_scales) + slot * d.wave_window_strides.recv_out_scales_slot_bytes;
            nccl_ep::cft::cft_tma_s2g(scales + static_cast<size_t>(row) * wire.scale_bytes,
                                     tile + Geometry::kPayloadOffset + wire.data_bytes,
                                     static_cast<unsigned>(wire.scale_bytes));
        }
        nccl_ep::cft::cft_bulk_commit();
        nccl_ep::cft::cft_bulk_wait_all();
        nccl_ep::cft::cft_publish_bulk_stores_global();
    }
    const auto* header = reinterpret_cast<const host::LsaCftCountedWireHeader<kTopK>*>(tile);
    int output = -1;
    float weight = 0.f;
    if (lane < kTopK) {
        const int id = static_cast<int>(header->expertIds[lane]) - d.cft[0].lamportHdr;
        output = host::lsaCftPackedOutputExpert(id, d.rank, d.num_local_experts, d.recv_topk_idx_type);
        weight = header->topkWeights[lane];
    }
    const unsigned mask = __ballot_sync(kStoreWarpMask, output >= 0);
    if (lane < kTopK) {
        const size_t entry = metadata_row * kTopK + lane;
        st_na_global(d.recv_topk_idx + entry, output);
        host::lsaCftStoreWeight(static_cast<Weight*>(d.recv_topk_weights) + entry, weight);
    }
    if (lane == 0) {
        auto* record = wave.source_info + d.num_ranks + static_cast<size_t>(row) * (kTopK + 1);
        record[0] = token;
        record[1] = row;
        if constexpr (kTopK > 1) {
            record[2] = __ffs(mask) - 1;
        }
    }
}

template <int kTopK, typename Weight, bool kForward, bool kOrdered, typename Geometry>
__device__ __forceinline__ void issueCompactCftToken(
    const ncclEpDevHandle& d, const StoreDispatchTransport& transport, const StoreDispatchWave& wave,
    const StoreDispatchWire& wire, nccl_ep::ll::CftSendContext<Geometry>& sender,
    const nccl_ep::ll::CftMessageLayout& msg, unsigned owned, int token, int* control, unsigned slot,
    int warp, int lane) {
    namespace host = nccl_ep::ll;
    if (warp == 0 && lane == 0) {
        uint32_t phase = 0;
        const bool ready = host::cftAwaitStagedPayload(
            sender, 0, &phase, transport.timeout_cycles, transport.host_error, transport.rank);
        mbarrier_inval(sender.tmaMbars);
        control[1] = ready ? static_cast<int>(owned) : 0;
    }
    host::syncSmGroup(host::kLsaCftSelfRemoteBarrier, 2 * kWarpSize);
    if (warp == 0 && lane == 0) {
        // Keep the winning lanes across fabric initialization, as in sendPreparedCountedTokenCftLsa.
        const unsigned winners = static_cast<unsigned>(control[1]);
        if (winners == 0) {
            return;
        }
        const auto args = countedDispatchArgs(*transport.cft);
        const uint64_t counter = args.parityOff + args.bytesCntrBaseOff +
                                 static_cast<uint64_t>(transport.rank) * kStoreCftCounterStride;
        sender.fabric.init(ncclCoopThread{}, *sender.fabricSmem);
        host::cftPutToken<Geometry, false, true, true>(
            sender, args, {}, msg, sender.destScratch, sender.tile(0), winners,
            counter, transport.rank, false, false);
        // Forwarded scales have a handle-dependent row stride. They share
        // this source's counted completion with the header and token.
        if constexpr (kForward) {
            for (int i = 0; i < __popc(winners); ++i) {
                const unsigned packed = static_cast<unsigned>(sender.destScratch[i]);
                const int peer = host::ll_lsa_cft_counted_dest_rank(packed);
                if (peer != transport.rank) {
                    const size_t row = static_cast<size_t>(transport.rank) * transport.capacity +
                                       host::ll_lsa_cft_counted_dest_slot(packed);
                    sender.fabric.putCounted(ncclCoopThread{}, sender.leMirror[peer],
                        args.scaleOutputOffset + row * wire.scale_bytes, counter,
                        sender.tile(0) + Geometry::kPayloadOffset + wire.data_bytes,
                        static_cast<unsigned>(wire.scale_bytes));
                }
            }
        }
        host::cftReleaseCountedTileTerminal(sender, transport.timeout_cycles, transport.host_error, transport.rank);
        mbarrier_inval(&sender.fabricSmem->bar);
    } else if (warp == 1 && control[0] >= 0) {
        sendCompactCftSelf<kTopK, Weight, kForward, Geometry>(d, wave, wire, sender.tile(0), token, control[0], slot, lane);
        if constexpr (kOrdered) {
            // A compact count is a size, not a completion. Publish only
            // self rows after the TMA store and every metadata lane finish.
            __syncwarp();
            if (lane == 0) {
                red_add_release_global(wave.ready + transport.rank, 1);
            }
        }
    }
}
#endif

template <typename Index, typename Weight, int kWidth, int kTopK, ncclDataType_t kType,
          ncclEpDispQuant_t kRecipe, bool kOrdered = false, typename Execution>
__device__ __forceinline__ StoreDispatchStatus sendCompactCftLsa(
    const ncclEpDevHandle& d, const StoreDispatchTransport& transport, const StoreDispatchWave& wave,
    const StoreDispatchWire& wire, const StoreDispatchInput& input, StoreDispatchShare share, unsigned slot,
    Execution execution, CompactCftLoads<Index> first = {}) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    namespace host = nccl_ep::ll;
    static_assert(host::ll_lsa_cft_inline_counted_shape(kTopK));
    constexpr bool kForward = kRecipe == NCCL_EP_DISP_QUANT_FWD;
    static_assert(kForward || kRecipe == NCCL_EP_DISP_QUANT_NONE);
    using Geometry = host::CftTileGeometry<kWidth, kTopK, NCCL_EP_LAYOUT_RANK_MAJOR, true,
                                           static_cast<int>(kWidth * size_u8<kType>()), 0, 1>;
    constexpr size_t kHeader = sizeof(host::LsaCftCountedWireHeader<kTopK>);
    const size_t payload = wire.data_bytes + wire.scale_bytes;
    const host::CftMessageLayout msg{kHeader, wire.data_bytes, payload, kHeader + payload, transport.capacity};
    const auto& bank = *transport.cft;
    const int thread = execution.thread();
    const int warp = thread / kWarpSize;
    const int lane = get_lane_id();
    extern __shared__ __align__(16) uint8_t compact_tiles[];
    auto* state = reinterpret_cast<ncclCftSmem*>(compact_tiles + kHeader);
    const int jobs = input.token_count * bank.destSplit;
    const int workers = compactCftTokenWorkers(share.count);
    if (share.index == workers || jobs == 0) {
        // An empty source has no token job to publish its zero counts.
        if (share.index == share.count - 1 && (bank.countCta || jobs == 0)) {
            return countCompactCftRows<kTopK, Index>(transport, wave, input, reinterpret_cast<int*>(compact_tiles),
                                                    thread, execution.threads());
        }
        return StoreDispatchStatus::Success;
    }
    const bool count_after_send = share.count == 1 && bank.countCta;
    // ll_lsa_cft_dest_split selects a power of two. Each token owns
    // that many consecutive jobs, one per destination partition.
    const int split_shift = __ffs(bank.destSplit) - 1;
    for (int job = share.index; job < jobs; job += workers) {
        const int token = job >> split_shift;
        const int part = job & (bank.destSplit - 1);
        if (warp < 2) {
            host::CftSendContext<Geometry> sender;
            host::cftCarveSendContext(sender, compact_tiles, state, &state->bar, transport.ranks);
            sender.destScratch = reinterpret_cast<int*>(compact_tiles + kHeader + sizeof(*state));
            sender.leMirror = bank.peerLeIds;
            auto* control = reinterpret_cast<int*>(compact_tiles + Geometry::kPayloadOffset) - 2;
            unsigned owned = 0;
            if (warp == 0) {
                // A caller can place more than one token on this CTA.
                const auto loads = kOrdered && job == share.index ? first :
                    loadCompactCftToken<kTopK, Index, Weight, kForward>(sender, wire, input, token, lane);
                owned = routeCompactCftToken<kTopK, Index>(
                    transport, wave, input, sender, loads, token, part, lane, control);
                if (!bank.countCta) {
                    __syncwarp();
                    const auto arrived = lane == 0 ? atomic_add_release_global(wave.completed, 1) : 0;
                    if (__shfl_sync(kStoreWarpMask, arrived, 0) == jobs - 1) {
                        ld_acquire_global(wave.completed);
                        memory_fence_release_sys();
                        host::lsaCftPublishCounts(wave.sent, jobs, transport.ranks, transport.rank, transport.count,
                            transport.count_offset, transport.windows, transport.comm, transport.host_error,
                            lane, true, 0u, wave.expected);
                    }
                }
            }
            issueCompactCftToken<kTopK, Weight, kForward, kOrdered>(
                d, transport, wave, wire, sender, msg, owned, token, control, slot, warp, lane);
        }
        // Drain both issuers before reusing the tile for another row or the census.
        if (jobs > workers || count_after_send) {
            __syncthreads();
        }
    }
    // Match dispatch_kernel_impl_cft_rm_lsa. The token issuer can
    // overlap part of the fabric drain with Recv. This fence is a performance hint.
    if (thread == 0 && share.index < jobs) {
        memory_fence_seq_cst_gpu();
    }
    if (count_after_send) {
        return countCompactCftRows<kTopK, Index>(transport, wave, input, reinterpret_cast<int*>(compact_tiles),
                                                thread, execution.threads());
    }
    return StoreDispatchStatus::Success;
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

#if NCCL_EP_CFT_DEVICE_SUPPORTED
// As in loadCompactCountedRowCftLsa, read two packed IDs per word.
// The caller can retire and reuse this bank within the same kernel.
// Use coherent loads after the byte-counter acquire on every reuse.
template <int kTopK, int kRows>
__device__ __forceinline__ nccl_ep::ll::LsaCftCompactRowImage<kTopK, kRows> loadCompactCftRow(
    const nccl_ep::ll::LsaCftCountedWireHeader<kTopK>* header, int row_lane, bool active) {
    using Image = nccl_ep::ll::LsaCftCompactRowImage<kTopK, kRows>;
    static_assert(Image::kEntriesPerLane <= 2);
    Image image{};
#pragma unroll
    for (int entry = 0; entry < Image::kEntriesPerLane; ++entry) {
        const int route = row_lane + entry * Image::kLanesPerRow;
        if (active && route < kTopK) {
            image.packedExperts[entry] = ld_na_relaxed(
                reinterpret_cast<const uint32_t*>(header->expertIds) + route / 2);
            image.weights[entry] = __uint_as_float(ld_na_relaxed(
                reinterpret_cast<const uint32_t*>(header->topkWeights + route)));
        }
    }
    if (active && row_lane == 0) {
        image.tokenId = static_cast<int>(ld_na_relaxed(reinterpret_cast<const uint32_t*>(&header->tokenId)));
    }
    return image;
}

// A compact header can arrive before its payload. Only complete system
// words participate. Odd-sized ID arrays have one ignored high half-word.
template <int kTopK, int kRows>
__device__ __forceinline__ bool loadLamportCftRow(
    const StoreDispatchTransport& transport, nccl_ep::ll::LsaCftCountedWireHeader<kTopK>* header,
    int row_lane, bool active, nccl_ep::ll::LsaCftCompactRowImage<kTopK, kRows>& image) {
    using Image = nccl_ep::ll::LsaCftCompactRowImage<kTopK, kRows>;
    const uint64_t start = clock64();
    bool valid = true;
    const auto poll = [&](int* word) {
        int value = ld_volatile_global(word);
        while (static_cast<unsigned>(value) == lamport::kSentinel) {
            if (clock64() - start >= transport.timeout_cycles) {
                valid = false;
                break;
            }
            value = ld_volatile_global(word);
        }
        return value;
    };
#pragma unroll
    for (int entry = 0; entry < Image::kEntriesPerLane; ++entry) {
        const int route = row_lane + entry * Image::kLanesPerRow;
        auto* ids = reinterpret_cast<int*>(header->expertIds);
        unsigned packed = 0;
        if (active && route < kTopK && (route & 1) == 0) {
            packed = static_cast<unsigned>(poll(ids + route / 2));
            st_relaxed_sys_global(ids + route / 2, -1);
        }
        packed = __shfl_sync(kStoreWarpMask, packed, row_lane & ~1, Image::kLanesPerRow);
        const unsigned id = (packed >> (16 * (route & 1))) & 0xffffu;
        image.packedExperts[entry] = ((id - 1u) & 0xffffu) << (16 * (route & 1));
        if (active && route < kTopK) {
            auto* word = reinterpret_cast<int*>(header->topkWeights + route);
            image.weights[entry] = __int_as_float(poll(word));
            st_relaxed_sys_global(word, -1);
        }
    }
    if (active && row_lane == 0) {
        image.tokenId = poll(&header->tokenId);
        st_relaxed_sys_global(&header->tokenId, -1);
    }
    return __all_sync(kStoreWarpMask, valid);
}
#endif

// The checked receiver has acquired the source's complete byte target
// before it can publish any tile. Self payload and metadata use warp 1's
// writes, acquired through Dispatch completion rather than the count.
template <typename Weight, int kTopK, int kRows, typename Output, typename Progress>
__device__ __forceinline__ StoreDispatchStatus recordCompactCftRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const Output& output, int source, int count, int stripe, int stripes, int lane, Progress& progress) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    namespace host = nccl_ep::ll;
    using Image = host::LsaCftCompactRowImage<kTopK, kRows>;
    using Header = host::LsaCftCountedWireHeader<kTopK>;
    const int row_lane = lane % Image::kLanesPerRow;
    const int group = lane / Image::kLanesPerRow;
    const int base = source * transport.capacity;
    if (source != transport.rank) {
        auto* headers = reinterpret_cast<Header*>(transport.receive + source * wire.source_region_bytes);
        // Match recordCompactRowsCftLsa: issue a batch of fabric header
        // loads together before consuming any. Lamport polls and re-poisons
        // each word, so it still consumes one pass at a time.
        const int stride = stripes * kRows;
        const auto record_rows = [&](auto lamport) {
            constexpr bool kLamport = decltype(lamport)::value;
            constexpr int kBatch = kLamport ? 1 : host::kLsaCftRecordBatch;
#pragma unroll 1
            for (int first = stripe * kRows; first < count; first += stride * kBatch) {
                Image images[kBatch];
#pragma unroll
                for (int pass = 0; pass < kBatch; ++pass) {
                    const int local = first + pass * stride + group;
                    const bool active = local < count;
                    auto* header = headers + (active ? local : 0);
                    if constexpr (kLamport) {
                        images[pass] = {};
                        if (!loadLamportCftRow<kTopK, kRows>(transport, header, row_lane, active, images[pass])) {
                            return storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                        }
                    } else {
                        images[pass] = loadCompactCftRow<kTopK, kRows>(header, row_lane, active);
                    }
                }
#pragma unroll
                for (int pass = 0; pass < kBatch; ++pass) {
                    const int local = first + pass * stride + group;
                    const bool active = local < count;
                    const int slot = base + (active ? local : 0);
                    auto* record = wave.source_info + transport.ranks + static_cast<size_t>(slot) * (kTopK + 1);
                    const auto store = [&](auto kind) {
                        // false: the loaders above already hold plain ids (Lamport: id - 1).
                        host::storeCompactCountedRowCftLsa<kTopK, decltype(kind)::value, kRows, false>(
                            images[pass], slot, lane, row_lane, active, record, output.experts,
                            static_cast<Weight*>(output.weights), transport.local_experts, transport.rank);
                    };
                    if (output.expert_id_kind == NCCL_EP_EXPERT_ID_GLOBAL) {
                        store(std::integral_constant<ncclEpExpertIdKind_t, NCCL_EP_EXPERT_ID_GLOBAL>{});
                    } else {
                        store(std::integral_constant<ncclEpExpertIdKind_t, NCCL_EP_EXPERT_ID_LOCAL>{});
                    }
                }
            }
            return StoreDispatchStatus::Success;
        };
        const auto status = transport.cft->lamportHdr ? record_rows(std::true_type{}) : record_rows(std::false_type{});
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
    }
    if (wave.recv_copied != nullptr || output.expert_mask != nullptr) {
        __syncwarp();
        for (int first = stripe * kRows; first < count; first += stripes * kRows) {
            for (int local = first; local < min(count, first + kRows); ++local) {
                const int row = base + local;
                const auto* record = wave.source_info + transport.ranks + static_cast<size_t>(row) * (kTopK + 1);
                if (output.expert_mask != nullptr && lane < kTopK) {
                    const int expert = output.experts[static_cast<size_t>(row) * kTopK + lane];
                    if (expert >= 0) {
                        const int local_expert = output.expert_id_kind == NCCL_EP_EXPERT_ID_GLOBAL ?
                            expert - transport.rank * transport.local_experts : expert;
                        atomicOr(reinterpret_cast<unsigned long long*>(output.expert_mask + bit_word(local_expert)),
                                 1ull << (local_expert & 63));
                    }
                }
                progress.rowCopied(source, row, lane, source, local, record[0], kTopK > 1 ? record[2] : 0);
            }
        }
    }
    if (output.fill_rank_tail) {
        for (int i = stripe * kWarpSize + lane; i < (transport.capacity - count) * kTopK; i += stripes * kWarpSize) {
            output.experts[static_cast<size_t>(base + count) * kTopK + i] = -1;
        }
    }
    progress.channelDone(source, stripe, stripes, lane);
    return StoreDispatchStatus::Success;
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

// Use the Host JIT's local batch geometry. A remote source with at
// least 64 rows takes the wide specialization even in an uneven batch.
template <typename Weight, int kTopK, typename Output, typename Progress>
__device__ __forceinline__ StoreDispatchStatus receiveCompactCftRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const Output& output, int source, int count, int stripe, int stripes, int lane, Progress& progress) {
    namespace host = nccl_ep::ll;
    constexpr int kMaxRows = host::ll_lsa_cft_max_recv_rows_per_warp(kTopK);
    const int rows = count >= host::kLlCftRecvRowsMinTokensDefault ? kMaxRows : transport.cft->recvRowsPerWarp;
    if constexpr (kMaxRows == 8) {
        if (rows == 8) {
            return recordCompactCftRows<Weight, kTopK, 8>(
                transport, wave, wire, output, source, count, stripe, stripes, lane, progress);
        }
    }
    if (rows == 4) {
        return recordCompactCftRows<Weight, kTopK, 4>(
            transport, wave, wire, output, source, count, stripe, stripes, lane, progress);
    }
    return recordCompactCftRows<Weight, kTopK, 1>(
        transport, wave, wire, output, source, count, stripe, stripes, lane, progress);
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
