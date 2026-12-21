/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "device/ll/ll_combine_lsa.cuh"
#include "device/ll_ep.cuh"

#include "ll_combine_wire.cuh"
#include "ll_dispatch.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

// Prepared for a single wave. A live Dispatch/Recv wave must have disjoint
// transport extents if it can overlap with these Return/Combine buffers.
struct StoreReturnBuffers {
    uint8_t* staging;
    uint8_t* receive;
    int* flags;           // NVLink completion words, one per peer or channel
    size_t staging_offset;
    size_t receive_offset;
    size_t flags_offset;
    size_t signals_offset; // [channels, ranks] in the transport window
    bool combine_tma = false; // peer agreement: consumers may use the async proxy
};

struct StoreReturnWave {
    int* arrived; // [ranks], Return stripes completed for each destination
    int* ready;  // [ranks], release marks the peer's packets visible to Combine
    int* peer_flags = nullptr; // NVLink whole-peer completion, consumed in place until retirement
    int* channel_flags = nullptr; // [ranks, local_experts], including empty stripes
    int* cleanup = nullptr; // Publications remaining after clearing the spare bank
};

struct StoreReturnInput {
    const uint8_t* rows;
    const float* scales; // optional per-row NVFP4 global scale
    ncclWindow_t window{}; // registered NONE input, retained through ReleaseStaging
    size_t window_offset = 0;
};

struct StoreReturnRow {
    int source; // original dispatch rank
    int slot;   // index in the receiver's source block
    int token;  // original token on the dispatch rank
    int topk;   // original routing column
    int row;    // expert output row in Return input
};

__device__ __forceinline__ int* storeReturnPeerFlag(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, int peer) {
    const size_t offset = buffers.flags_offset + static_cast<size_t>(transport.rank) * sizeof(int);
    const auto address = nccl_ep::ll::ncclGetP2pPtr(
        reinterpret_cast<uint64_t>(buffers.flags + transport.rank), offset, transport.rank, peer,
        transport.windows, transport.comm);
    return reinterpret_cast<int*>(address);
}

__device__ __forceinline__ void putStoreReturnPacket(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, int peer, int channel,
    size_t destination, ncclWindow_t source_window, size_t source, size_t bytes) {
    ncclGin net(*transport.comm, transport.fabric_context(peer, channel));
    net.put(ncclTeamWorld(*transport.comm), peer, transport.windows[0], buffers.receive_offset + destination,
            source_window, source, bytes, ncclGin_None{}, ncclGin_None{}, ncclCoopThread{});
}

// Called by a warp after these output rows have been produced. Streaming
// Return can pass a row directly from Recv's progress metadata and does not
// need to wait for every stripe of Recv to finish. The caller assigns each
// {source, token, topk} to exactly one Return worker.
template <typename Wire, ncclEpLayout_t kLayout, int kTopK, bool kStreaming>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus sendStoreReturnRow(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, const StoreReturnInput& input,
    StoreReturnRow row, bool completes_peer, bool defer_completion, StoreTmaScratch* scratch, int lane) {
    static_assert(kTopK > 0 && kTopK <= kWarpSize - nccl_ep::ll::kLlDispatchControlWarps);
    const auto rank_rows = static_cast<int64_t>(transport.ranks) * transport.capacity;
    const auto output_rows = kLayout == NCCL_EP_LAYOUT_RANK_MAJOR ? rank_rows : rank_rows * transport.local_experts;
    if (row.source < 0 || row.source >= transport.sources() || row.slot < 0 || row.slot >= transport.capacity ||
        row.token < 0 || row.token >= transport.capacity || row.topk < 0 || row.topk >= kTopK ||
        row.row < 0 || row.row >= output_rows) {
        return StoreDispatchStatus::InvalidRoute;
    }
    if constexpr (kStreaming) {
        if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
            return StoreDispatchStatus::GroupFailed;
        }
        if (nccl_ep::ll::isRankMasked<true>(transport.rank_mask, row.source)) {
            return StoreDispatchStatus::Success;
        }
    }
    const size_t dst = (static_cast<size_t>(row.token) * kTopK + row.topk) * Wire::kSlotBytes;
    size_t src = 0;
    const bool nvlink = transport.uses_nvlink(row.source);
    const bool direct = !nvlink && !Wire::kNvfp4 && input.window != ncclWindow_t{};
    uint8_t* packet = nullptr;
    if (nvlink) {
        unsigned long long address = 0;
        if (lane == 0) {
            address = nccl_ep::ll::ncclGetP2pPtr(reinterpret_cast<uint64_t>(buffers.receive + dst),
                                                buffers.receive_offset + dst, transport.rank, row.source,
                                                transport.windows, transport.comm);
        }
        packet = reinterpret_cast<uint8_t*>(__shfl_sync(kStoreWarpMask, address, 0));
        if (packet == nullptr) {
            return StoreDispatchStatus::UnmappedPeer;
        }
    } else {
        if (transport.gin_contexts <= 0) {
            return StoreDispatchStatus::UnsupportedTransport;
        }
        if (!direct) {
            // Whole and partial Return share one unique slot per source row and route.
            size_t slot = row.row;
            if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
                if (kTopK < transport.local_experts) {
                    slot = (static_cast<size_t>(row.source) * transport.capacity + row.slot) * kTopK + row.topk;
                }
            }
            src = slot * Wire::kSlotBytes;
            packet = buffers.staging + src;
        }
    }

    const float* scale = nullptr;
    if constexpr (Wire::kNvfp4) {
        if (input.scales != nullptr) {
            scale = input.scales + row.row;
        }
    }
    if (!direct) {
        const bool peer_output = nvlink && row.source != transport.rank;
        const auto* source = input.rows + static_cast<size_t>(row.row) * Wire::kInputBytes;
        if (!writeStoreReturnPacket<Wire>(source, packet, scale, scratch, lane, transport, peer_output)) {
            return StoreDispatchStatus::DeviceFailure;
        }
        if (nvlink && buffers.combine_tma && (scratch == nullptr || Wire::kNvfp4 || peer_output)) {
            fence_proxy_async_global();
        }
    }
    if (nvlink && row.source != transport.rank) {
        __threadfence_system();
    }
    if (defer_completion) {
        return StoreDispatchStatus::Success;
    }
    __syncwarp();
    auto status = StoreDispatchStatus::Success;
    if (lane == 0) {
        if (nvlink) {
            if (kStreaming || completes_peer) {
                auto* flag = storeReturnPeerFlag(transport, buffers, row.source);
                if (flag == nullptr) {
                    status = StoreDispatchStatus::UnmappedPeer;
                } else {
                    compiler_fence();
                    if (completes_peer) {
                        st_release_sys_global(flag, 1);
                    } else {
                        atomic_add_release_sys_global(flag, 1);
                    }
                }
            }
        } else {
            const int channel = row.slot % transport.fabric_channels();
            const ncclWindow_t source_window = direct ? input.window : transport.windows[0];
            const size_t source_offset = direct ? input.window_offset + static_cast<size_t>(row.row) * Wire::kInputBytes
                                                : buffers.staging_offset + src;
            if (kStreaming || completes_peer) {
                putStorePacketWithCompletion(
                    transport, transport.fabric_context(row.source, channel), row.source, buffers.receive_offset + dst,
                    source_window, source_offset, Wire::kMessageBytes,
                    transport.fabric_signal_offset(buffers.signals_offset, transport.rank, channel), 1);
            } else {
                putStoreReturnPacket(transport, buffers, row.source, channel, dst, source_window, source_offset,
                                     Wire::kMessageBytes);
            }
        }
        if (status != StoreDispatchStatus::Success) {
            storeDispatchFail(transport, status);
        }
    }
    return static_cast<StoreDispatchStatus>(__shfl_sync(kStoreWarpMask, static_cast<int>(status), 0));
}

template <bool kNvlinkOnly>
__device__ __forceinline__ StoreDispatchStatus publishStoreReturnPeer(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, int peer, int dispatch_count) {
    if (storeDispatchGroupFailed(transport)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (kNvlinkOnly || transport.uses_nvlink(peer)) {
        auto* flag = storeReturnPeerFlag(transport, buffers, peer);
        if (flag == nullptr) {
            return storeDispatchFail(transport, StoreDispatchStatus::UnmappedPeer);
        }
        st_release_sys_global(flag, 1);
    } else {
        if (transport.gin_contexts <= 0) {
            return storeDispatchFail(transport, StoreDispatchStatus::UnsupportedTransport);
        }
        const int channels = transport.fabric_signals(dispatch_count);
        for (int channel = 0; channel < channels; ++channel) {
            ncclGin net(*transport.comm, transport.fabric_context(peer, channel));
            net.signal(ncclTeamWorld(*transport.comm), peer,
                       ncclGin_StrongVASignalAdd{
                           transport.windows[0],
                           transport.fabric_signal_offset(buffers.signals_offset, transport.rank, channel), 1});
        }
    }
    return StoreDispatchStatus::Success;
}

// Whole-peer Return starts after Recv row metadata and expert output are
// visible. Only stripes that own rows contribute to the peer's completion.
template <typename Wire, ncclEpLayout_t kLayout, int kTopK, bool kStreaming, bool kChannel>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus returnStorePeerStripe(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnBuffers& buffers,
    const StoreReturnWave& wave, const StoreReturnInput& input, int source, int stripe, int stripes,
    StoreTmaScratch* scratch, int lane) {
    if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (nccl_ep::ll::isRankMasked<true>(transport.rank_mask, source)) {
        return StoreDispatchStatus::Success;
    }
    const int count = ld_volatile_global(dispatch.source_info + source);
    if (count == 0) {
        return StoreDispatchStatus::Success;
    }
    if (count < 0 || count > transport.capacity) {
        if (lane == 0) {
            storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
        }
        return StoreDispatchStatus::InvalidCount;
    }

    constexpr bool kRankMajor = kLayout == NCCL_EP_LAYOUT_RANK_MAJOR;
    constexpr int kEntriesPerToken = kRankMajor ? 1 : kTopK;
    const bool defer_completion = kChannel || (!kStreaming && !Wire::kNvfp4 && kRankMajor && wave.peer_flags != nullptr);
    const bool single = !kStreaming && kEntriesPerToken == 1 && count == 1;
    const auto* records = dispatch.source_info + transport.ranks +
                          static_cast<size_t>(source) * transport.capacity * (kTopK + 1);
    const size_t entries = static_cast<size_t>(count) * kEntriesPerToken;
    if (static_cast<size_t>(stripe) >= entries) {
        return StoreDispatchStatus::Success;
    }
    const int active_stripes = entries < static_cast<size_t>(stripes) ? static_cast<int>(entries) : stripes;
    for (size_t entry = stripe; entry < entries; entry += stripes) {
        const int slot = static_cast<int>(entry / kEntriesPerToken);
        const auto* record = records + static_cast<size_t>(slot) * (kTopK + 1);
        int column = static_cast<int>(entry % kEntriesPerToken);
        const int row = record[column + 1];
        if (row < 0 && !kRankMajor && !single) {
            continue;
        }
        if constexpr (kRankMajor && kTopK > 1) {
            column = record[2];
        }
        const auto status = sendStoreReturnRow<Wire, kLayout, kTopK, kStreaming>(
            transport, buffers, input, {source, slot, record[0], column, row}, single, defer_completion, scratch, lane);
        if (status != StoreDispatchStatus::Success) {
            if (lane == 0) {
                storeDispatchFail(transport, status);
            }
            return status;
        }
    }

    auto status = StoreDispatchStatus::Success;
    if constexpr (!kStreaming) {
        if (!defer_completion && !single && lane == 0) {
            if (active_stripes == 1) {
                status = publishStoreReturnPeer<false>(transport, buffers, source, count);
            } else if (atomic_add_release_sys_global(wave.arrived + source, 1) == active_stripes - 1) {
                ld_acquire_sys_global(wave.arrived + source);
                compiler_fence();
                status = publishStoreReturnPeer<false>(transport, buffers, source, count);
            }
        }
    }
    return static_cast<StoreDispatchStatus>(__shfl_sync(kStoreWarpMask, static_cast<int>(status), 0));
}

template <typename Wire, ncclEpLayout_t kLayout, int kTopK, bool kStreaming, typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus returnStoreShare(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnBuffers& buffers,
    const StoreReturnWave& wave, const StoreReturnInput& input, StoreDispatchShare share, StoreTmaScratch* scratch,
    Execution execution) {
    if (transport.rank < transport.attention_ranks ||
        nccl_ep::ll::isRankMasked<true>(transport.rank_mask, transport.rank)) {
        return StoreDispatchStatus::Success;
    }
    const int thread = execution.thread();
    const int lane = thread % kWarpSize;
    auto* warp_scratch = scratch == nullptr ? nullptr : scratch + thread / kWarpSize;
    const size_t warps = execution.threads() / kWarpSize;
    const size_t workers = static_cast<size_t>(share.count) * warps;
    // Spread adjacent rows across CTAs, as in the host Return pipeline.
    const size_t warp = thread / kWarpSize;
    const size_t worker = transport.gin_contexts == 0 ? warp * share.count + share.index
                                                     : static_cast<size_t>(share.index) * warps + warp;
    const size_t sources = transport.sources();
    const int stripe = static_cast<int>(worker / sources);
    for (size_t source = worker % sources; source < sources; source += workers) {
        const int stripes = workers <= sources ? 1 : static_cast<int>(1 + (workers - 1 - source) / sources);
        const auto status = returnStorePeerStripe<Wire, kLayout, kTopK, kStreaming, false>(
            transport, dispatch, buffers, wave, input, static_cast<int>(source), stripe, stripes, warp_scratch, lane);
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
    }
    return StoreDispatchStatus::Success;
}

struct StoreChannelPartition {
    int channels_per_worker;
    int warps_per_channel;
    int channels;
};

__device__ __forceinline__ StoreChannelPartition partitionStoreReturnChannels(
    const StoreDispatchTransport& transport, StoreDispatchShare share, int warps) {
    const int channels = transport.ranks * transport.local_experts;
    const int channels_per_worker = min(warps, 1 + (channels - 1) / share.count);
    return {channels_per_worker, warps / channels_per_worker, channels};
}

__device__ __forceinline__ int* storeReturnFlag(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, int peer, int flag) {
    const size_t offset = buffers.flags_offset + static_cast<size_t>(flag) * sizeof(int);
    const auto address = nccl_ep::ll::ncclGetP2pPtr(
        reinterpret_cast<uint64_t>(buffers.flags + flag), offset, transport.rank, peer,
        transport.windows, transport.comm);
    return reinterpret_cast<int*>(address);
}

template <int kWidth, ncclDataType_t kType>
__device__ __forceinline__ auto storeReturnBarriers(uint8_t* scratch) {
    namespace smem = nccl_ep::ll::combine_smem;
    constexpr int kUnrolls = smem::send_unrolls(kWidth, ncclTypeSize(kType));
    constexpr int kTileBytes = smem::recv_tile_int4(kUnrolls) * sizeof(int4);
    constexpr int kStageBytes = kTileBytes + smem::kTmaBarrierAndPaddingBytes;
    return PatternVisitor([=](int stage) {
        return reinterpret_cast<uint64_t*>(scratch + stage * kStageBytes + kTileBytes);
    });
}

template <int kWidth, ncclDataType_t kType>
__device__ __forceinline__ void finishStoreReturnStripe(uint8_t* scratch, int lane) {
    __syncwarp();
    if (lane < nccl_ep::ll::combine_smem::kNumStages) {
        auto barriers = storeReturnBarriers<kWidth, kType>(scratch);
        mbarrier_inval(barriers[lane]);
        fence_barrier_init();
    }
    __syncwarp();
}

// Recv may have produced these records in this kernel. Keep loadCombineSendItem's
// record order, but use coherent loads instead of the read-only cache.
template <ncclEpLayout_t kLayout, int kTopK, bool kOrdered = false>
__device__ __forceinline__ nccl_ep::ll::CombineSrcToken loadStoreSendItem(const int* records, int item) {
    constexpr int kItems = nccl_ep::ll::kCombineSendItemsPerToken<kLayout, kTopK>;
    const auto* record = records + static_cast<size_t>(item / kItems) * (kTopK + 1);
    const auto field = [&](int index) {
        if constexpr (kOrdered) {
            return __shfl_sync(kStoreWarpMask, record[index], 0);
        }
        return __shfl_sync(kStoreWarpMask, ld_volatile_global(record + index), 0);
    };
    if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        const int row = field(1 + item % kTopK);
        return row < 0 ? nccl_ep::ll::CombineSrcToken{0, row, -1}
                       : nccl_ep::ll::CombineSrcToken{field(0), row, item % kTopK};
    }
    return {field(0), field(1), kTopK > 1 ? field(2) : 0};
}

template <int kWidth, int kTopK, ncclDataType_t kType, bool kLsa, ncclEpLayout_t kLayout, bool kGin>
__device__ __forceinline__ StoreDispatchStatus returnStoreStripeTma(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnBuffers& buffers,
    const StoreReturnInput& input, uint8_t* scratch, int peer, int stripe, int stripes, int rows, int lane) {
    namespace smem = nccl_ep::ll::combine_smem;
    constexpr int kElementBytes = ncclTypeSize(kType);
    constexpr int kUnrolls = smem::send_unrolls(kWidth, kElementBytes);
    constexpr int kTileBytes = smem::recv_tile_int4(kUnrolls) * sizeof(int4);
    constexpr int kStageBytes = kTileBytes + smem::kTmaBarrierAndPaddingBytes;
    constexpr int kRowVectors = smem::hidden_int4(kWidth, kElementBytes);
    constexpr size_t kSlotBytes = smem::none_slot_bytes(kWidth, kElementBytes);
    constexpr int kRecordWords = kTopK + 1;
    const auto* records = dispatch.source_info + transport.ranks +
        static_cast<size_t>(peer) * transport.capacity * kRecordWords;
    auto tiles = PatternVisitor([=](int stage) {
        return reinterpret_cast<int4*>(scratch + stage * kStageBytes);
    });
    auto barriers = storeReturnBarriers<kWidth, kType>(scratch);
    if (lane < smem::kNumStages) {
        mbarrier_init(barriers[lane], 1);
        fence_barrier_init();
    }
    __syncwarp();

    auto load = [&](int stage, const int4* source, int bytes) {
        tma_load_1d(tiles[stage], source, barriers[stage], bytes);
        mbarrier_arrive_and_expect_tx(barriers[stage], bytes);
    };
    auto tile_bytes = [](int offset) {
        return min(kTileBytes, static_cast<int>((kRowVectors - offset) * sizeof(int4)));
    };
    uint32_t phase = 0;
    auto status = StoreDispatchStatus::Success;
    constexpr int kItems = nccl_ep::ll::kCombineSendItemsPerToken<kLayout, kTopK>;
    const size_t row_limit = static_cast<size_t>(transport.ranks) * transport.capacity *
        (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR ? transport.local_experts : 1);
    for (int item = stripe; item < rows * kItems; item += stripes) {
        const auto token = loadStoreSendItem<kLayout, kTopK, kGin || kLsa>(records, item);
        if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
            if (token.returnTopkIndex < 0) {
                continue;
            }
        }
        if (token.tokenId < 0 || token.tokenId >= transport.capacity || token.dataSlot < 0 ||
            static_cast<size_t>(token.dataSlot) >= row_limit ||
            token.returnTopkIndex < 0 || token.returnTopkIndex >= kTopK) {
            status = StoreDispatchStatus::InvalidCount;
            break;
        }
        const size_t offset = (static_cast<size_t>(token.tokenId) * kTopK + token.returnTopkIndex) * kSlotBytes;
        const auto receive = reinterpret_cast<uint64_t>(buffers.receive + offset);
        const auto destination = nccl_ep::ll::ncclGetP2pPtr(
            receive, buffers.receive_offset + offset, transport.rank, peer, transport.windows, transport.comm);
        if (destination == 0 && (!kGin || transport.uses_nvlink(peer))) {
            status = StoreDispatchStatus::UnmappedPeer;
            break;
        }
        const auto* source = reinterpret_cast<const int4*>(input.rows) +
            static_cast<size_t>(token.dataSlot) * kRowVectors;
        if constexpr (kLsa) {
            nccl_ep::ll::PlainSendHooks hooks{};
            nccl_ep::ll::processAndSendTokenLsa<kUnrolls, smem::kNumStages, smem::kNumTmaPrefetch>(
                source, nullptr, destination, kRowVectors, false, tiles, barriers, phase, load, hooks,
                transport.rank, transport.rank_mask, lane);
        } else {
            const size_t send_offset = static_cast<size_t>(token.dataSlot) * kSlotBytes;
            auto* staging = kGin ? reinterpret_cast<int4*>(buffers.staging + send_offset) : nullptr;
            nccl_ep::ll::processAndSendToken<false, NCCL_EP_COMB_QUANT_NONE, kWidth, kUnrolls, smem::kNumStages,
                                             smem::kNumTmaPrefetch>(
                token.tokenId, nullptr, token.dataSlot, source, staging, receive, buffers.receive_offset + offset,
                kGin ? buffers.staging_offset + send_offset : 0,
                peer, stripe % transport.local_experts, transport.rank, transport.ranks, transport.capacity, kSlotBytes,
                kWidth, kRowVectors, kRowVectors, 0, kTileBytes, false, destination, tiles, barriers, nullptr, phase,
                load, tile_bytes, lane, transport.comm, transport.windows);
        }
    }
    return status;
}

template <int kWidth, int kTopK, ncclDataType_t kType, bool kTma, bool kLsa,
          ncclEpLayout_t kLayout = NCCL_EP_LAYOUT_RANK_MAJOR, bool kGin = false, bool kSinglePass = false,
          typename Execution>
__device__ __forceinline__ StoreDispatchStatus returnStoreChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnBuffers& buffers,
    const StoreReturnWave& wave, const StoreReturnInput& input, StoreDispatchShare share,
    StoreChannelPartition partition, uint8_t* scratch, Execution execution) {
    static_assert(!kGin || (kTma && !kLsa && kLayout == NCCL_EP_LAYOUT_RANK_MAJOR));
    const int warp = execution.thread() / kWarpSize;
    const int lane = execution.thread() % kWarpSize;
    const int group = warp / partition.warps_per_channel;
    const int sub_warp = warp % partition.warps_per_channel;
    const int local_experts = transport.local_experts;
    const int stripes = partition.warps_per_channel * local_experts;
    const bool multiple_senders = partition.warps_per_channel > 1;
    const int channel_threads = partition.warps_per_channel * kWarpSize;
    const bool subgroup_sync = multiple_senders &&
        execution.subgroup_fits(partition.channels_per_worker, channel_threads);
    const int publisher = multiple_senders ? 1 : 0;
    namespace smem = nccl_ep::ll::combine_smem;
    constexpr size_t kStride = smem::send_warp_smem_bytes_lsa(kWidth, ncclTypeSize(kType));
    auto* warp_scratch = kTma ? scratch + warp * kStride : nullptr;
    auto status = StoreDispatchStatus::Success;
    for (int first = share.index * partition.channels_per_worker; first < partition.channels;
         first += share.count * partition.channels_per_worker) {
        const int index = first + group;
        const bool active = group < partition.channels_per_worker && index < partition.channels;
        const int peer = index / local_experts;
        const int channel = index % local_experts;
        if (active && !kTma) {
            // Keep the channel publisher below as the sole signal owner.
            using Wire = StoreCombineWire<kType, NCCL_EP_COMB_QUANT_NONE, kWidth>;
            const int stripe = sub_warp * local_experts + channel;
            const auto sent = returnStorePeerStripe<Wire, NCCL_EP_LAYOUT_RANK_MAJOR, kTopK, false, true>(
                transport, dispatch, buffers, wave, input, peer, stripe, stripes, nullptr, lane);
            __syncwarp();
            if (sent != StoreDispatchStatus::Success) {
                status = sent;
            }
        } else if (active) {
            // LSA and hierarchical Return follow all local Recv workers. Read
            // their counts and records through the coherent data path.
            const int count = (kGin || kLsa) ? dispatch.source_info[peer] :
                                              ld_volatile_global(dispatch.source_info + peer);
            const int rows = __shfl_sync(kStoreWarpMask, count, 0);
            const int stripe = sub_warp * local_experts + channel;
            const bool valid = rows >= 0 && rows <= transport.capacity;
            auto stripe_status = valid ? StoreDispatchStatus::Success : StoreDispatchStatus::InvalidCount;
            // Host initializes every channel warp before sending, including empty stripes.
            constexpr int kItems = nccl_ep::ll::kCombineSendItemsPerToken<kLayout, kTopK>;
            if (valid && stripe < rows * kItems) {
                fence_proxy_async_global();
            }
            const auto sent = returnStoreStripeTma<kWidth, kTopK, kType, kLsa, kLayout, kGin>(
                transport, dispatch, buffers, input, warp_scratch, peer, stripe, stripes, valid ? rows : 0, lane);
            if (valid) {
                stripe_status = sent;
            }
            if (stripe_status != StoreDispatchStatus::Success) {
                status = stripe_status;
                if (lane == 0) {
                    storeDispatchFail(transport, stripe_status);
                }
            }
        }
        if constexpr (kLsa) {
            // LSA elects one publisher after all Return workers drain their stripes.
            if (active) {
                finishStoreReturnStripe<kWidth, kType>(warp_scratch, lane);
                // The pipeline waits for shared reads. Finish the global
                // writes before this CTA participates in the release election.
                tma_store_wait_complete<0>();
            }
            continue;
        }
        bool sent = status == StoreDispatchStatus::Success;
        if (multiple_senders) {
            if (subgroup_sync) {
                if (active) {
                    sent = execution.subgroup_all(group + 1, channel_threads, sent);
                }
            } else {
                sent = execution.sync_all(sent);
            }
        }
        if (active && sub_warp == publisher && lane == 0 && sent) {
            if (wave.cleanup != nullptr) {
                const uint64_t start = clock64();
                unsigned misses = 0;
                while (ld_acquire_global(wave.cleanup) == 0) {
                    if (storeChannelWaitFailed(transport, start, misses)) {
                        status = storeDispatchGroupFailed(transport) ? StoreDispatchStatus::GroupFailed :
                            storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                        break;
                    }
                }
            }
            if (status == StoreDispatchStatus::Success) {
                const int flag_index = transport.rank * local_experts + channel;
                auto* flag = storeReturnFlag(transport, buffers, peer, flag_index);
                if (kGin && flag == nullptr && !transport.uses_nvlink(peer)) {
                    // Every issuing warp drained its TMA stores before posting
                    // the puts. Publish on the same GIN context as those puts.
                    ncclGin net(*transport.comm, nccl_ep::ll::getCtxId(transport.comm, channel));
                    const auto offset = transport.fabric_signal_offset(buffers.signals_offset, transport.rank, channel);
                    net.signal(ncclTeamWorld(*transport.comm), peer,
                               ncclGin_StrongVASignalAdd{transport.windows[0], offset, 1});
                } else if (flag == nullptr) {
                    status = storeDispatchFail(transport, StoreDispatchStatus::UnmappedPeer);
                } else {
                    // Empty channels publish too, so their receivers can finish.
                    st_release_sys_global(flag, 1);
                    if (wave.cleanup != nullptr) {
                        atomic_add_release_global(wave.cleanup, -1);
                    }
                }
            }
        }
        if (active && kTma) {
            finishStoreReturnStripe<kWidth, kType>(warp_scratch, lane);
        }
        if constexpr (kSinglePass) {
            static_assert(kGin);
            break;
        }
    }
    return status;
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
