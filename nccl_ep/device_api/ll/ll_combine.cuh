/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "ll_return.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

struct StoreCombineInput {
    const void* experts;
    const void* weights;
    const uint64_t* expert_mask; // the same snapshot that Dispatch used
    int tokens;
    int warps_per_token = 1; // prepared geometry, divides the participating warps
};

template <typename Index, int kTopK>
__device__ __forceinline__ int storeCombinePeer(
    const StoreDispatchTransport& transport, const StoreCombineInput& input, int token, int lane) {
    int64_t expert = -1;
    if (lane < kTopK) {
        expert = ld_volatile_global(static_cast<const Index*>(input.experts) + static_cast<size_t>(token) * kTopK +
                                    lane);
    }
    const int experts = (transport.ranks - transport.attention_ranks) * transport.local_experts;
    if (__any_sync(kStoreWarpMask, expert >= experts)) {
        return -2;
    }
    if (expert < 0 || (input.expert_mask != nullptr &&
                       ((input.expert_mask[expert / 64] >> (expert % 64)) & 1u) == 0)) {
        return -1;
    }
    const int peer = static_cast<int>(expert) / transport.local_experts + transport.attention_ranks;
    return nccl_ep::ll::isRankMasked(transport.rank_mask, peer) ? -1 : peer;
}

template <bool kStreaming>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus tryReadStoreReturnFabric(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, int peer, int dispatch_count,
    int rows) {
    if (transport.gin_contexts <= 0) {
        return storeDispatchFail(transport, StoreDispatchStatus::UnsupportedTransport);
    }
    const int channels = transport.fabric_signals(dispatch_count);
    uint64_t observed = 0;
    for (int channel = 0; channel < channels; ++channel) {
        ncclGin net(*transport.comm, transport.fabric_context(transport.rank, channel));
        const uint64_t value = net.readSignal(
            transport.windows[0], transport.fabric_signal_offset(buffers.signals_offset, peer, channel));
        if constexpr (!kStreaming) {
            if (value == 0) {
                return StoreDispatchStatus::Pending;
            }
            if (value != 1) {
                return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
            }
        } else {
            if (value > static_cast<uint64_t>(rows) - observed) {
                return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
            }
            observed += value;
        }
    }
    if (kStreaming && observed != static_cast<uint64_t>(rows)) {
        return StoreDispatchStatus::Pending;
    }
    compiler_fence();
    for (int channel = 0; channel < channels; ++channel) {
        ncclGin net(*transport.comm, transport.fabric_context(transport.rank, channel));
        net.resetSignal(transport.windows[0], transport.fabric_signal_offset(buffers.signals_offset, peer, channel));
    }
    return StoreDispatchStatus::Success;
}

// Exactly one control thread consumes a peer's flags. A first poll that
// observes only part of a peer's traffic leaves those signals intact.
template <ncclEpLayout_t kLayout, bool kStreaming>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus tryAcceptStoreReturn(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnBuffers& buffers,
    const StoreReturnWave& wave, int peer) {
    if (storeDispatchGroupFailed(transport)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (nccl_ep::ll::isRankMasked(transport.rank_mask, peer)) {
        return StoreDispatchStatus::Success;
    }
    const int packets = dispatch.expected[peer];
    if (packets == 0) {
        return StoreDispatchStatus::Success;
    }
    int rows = packets;
    if constexpr (kStreaming && kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        if (dispatch.return_rows == nullptr) {
            return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
        }
        rows = dispatch.return_rows[peer];
    }
    if (packets < 0 || packets > transport.capacity || (kStreaming && rows < packets)) {
        return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
    }
    if (transport.uses_nvlink(peer)) {
        const int expected = kStreaming ? rows : 1;
        const int observed = ld_acquire_sys_global(buffers.flags + peer);
        if (observed < 0 || observed > expected) {
            return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
        }
        if (observed < expected) {
            return StoreDispatchStatus::Pending;
        }
        compiler_fence();
        st_relaxed_sys_global(buffers.flags + peer, 0);
    } else {
        const auto status = tryReadStoreReturnFabric<kStreaming>(transport, buffers, peer, packets, rows);
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
    }
    st_release_sys_global(wave.ready + peer, 1);
    return StoreDispatchStatus::Success;
}

template <typename Wire, ncclDataType_t kType>
__device__ __forceinline__ void accumulateStoreCombinePair(
    const uint8_t* packet, const uint8_t* staged, int pair, int staged_pair, float weight, float2& sum) {
    if constexpr (Wire::kNvfp4) {
#if NCCL_EP_HAS_CUDA_FP4_TYPES
        const uint8_t encoded = staged == nullptr ? ld_na_relaxed(packet + pair) : staged[staged_pair];
        const auto decoded = decodeStoreNvfp4Pair<Wire>(packet, encoded, pair, weight);
        sum.x += decoded.x;
        sum.y += decoded.y;
#else
        static_assert(!Wire::kNvfp4, "STORE NVFP4 requires CUDA FP4 types");
#endif
    } else {
        const auto value = staged == nullptr ? ld_token_pair<kType>(packet, pair)
                                             : ld_token_pair<kType>(staged, staged_pair);
        sum.x = fmaf(value.x, weight, sum.x);
        sum.y = fmaf(value.y, weight, sum.y);
    }
}

// Each lane owns one complete vector and packs the result after accumulating
// every contributing packet in routing order.
template <typename Wire, ncclDataType_t kType>
__device__ __forceinline__ void reduceStoreRawVectors(
    const uint8_t* packets, uint8_t* row, unsigned live, float local_weight, int tile_stripe,
    int tile_stripes, int lane) {
    constexpr int kVectors = Wire::kInputBytes / sizeof(uint4);
    constexpr int kPairsPerVector = pairs_per_int4<kType>();
    auto* out = reinterpret_cast<uint4*>(row);
    for (int first = tile_stripe * kWarpSize; first < kVectors; first += tile_stripes * kWarpSize) {
        const int vector = first + lane;
        float2 sums[kPairsPerVector]{};
        for (unsigned remaining = live; remaining != 0; remaining &= remaining - 1) {
            const int route = __ffs(remaining) - 1;
            const auto* packet = reinterpret_cast<const uint4*>(packets + static_cast<size_t>(route) * Wire::kSlotBytes);
            const float weight = __shfl_sync(kStoreWarpMask, local_weight, route);
            if (vector < kVectors) {
                const uint4 packed = packet[vector];
#pragma unroll
                for (int j = 0; j < kPairsPerVector; ++j) {
                    const auto pair = ld_token_pair<kType>(&packed, j);
                    sums[j].x = fmaf(pair.x, weight, sums[j].x);
                    sums[j].y = fmaf(pair.y, weight, sums[j].y);
                }
            }
        }
        if (vector < kVectors) {
            uint4 packed{};
#pragma unroll
            for (int j = 0; j < kPairsPerVector; ++j) {
                st_token_pair<kType>(&packed, j, sums[j]);
            }
            out[vector] = packed;
        }
    }
}

template <typename Wire, ncclDataType_t kType, ncclEpLayout_t kLayout, typename Index, typename Weight, int kTopK>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus combineStoreToken(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, const StoreReturnWave& wave,
    const StoreCombineInput& input, uint8_t* output, int token, int tile_stripe, int tile_stripes,
    StoreTmaScratch* scratch, int lane) {
    static_assert(kTopK > 0 && kTopK <= kWarpSize - nccl_ep::ll::kLlDispatchControlWarps);
    int peer = storeCombinePeer<Index, kTopK>(transport, input, token, lane);
    if (__any_sync(kStoreWarpMask, peer == -2)) {
        return StoreDispatchStatus::InvalidRoute;
    }
    if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        const unsigned matches = __match_any_sync(kStoreWarpMask, peer);
        if (lane != __ffs(matches) - 1) {
            peer = -1;
        }
    }
    const unsigned live = __ballot_sync(kStoreWarpMask, peer >= 0);
    const auto* readiness = wave.peer_flags != nullptr ? wave.peer_flags : wave.ready;
    int observed = peer < 0 ? 1 : ld_acquire_sys_global(readiness + peer);
    if (__any_sync(kStoreWarpMask, observed == 0)) {
        const uint64_t start = clock64();
        do {
            if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
                return StoreDispatchStatus::GroupFailed;
            }
            const int timed_out = lane == 0 && clock64() - start >= transport.timeout_cycles;
            if (__shfl_sync(kStoreWarpMask, timed_out, 0)) {
                return StoreDispatchStatus::Timeout;
            }
            if (observed == 0) {
                observed = ld_acquire_sys_global(readiness + peer);
            }
        } while (__any_sync(kStoreWarpMask, observed == 0));
    }
    if (wave.peer_flags != nullptr && __any_sync(kStoreWarpMask, observed != 1)) {
        return StoreDispatchStatus::InvalidCount;
    }
    // Carry the lane-local acquire for each contributing peer to every lane
    // that reads that peer's packet.
    compiler_fence();
    __syncwarp();

    float local_weight = 1.f;
    if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        if (peer >= 0) {
            local_weight = static_cast<float>(
                static_cast<const Weight*>(input.weights)[static_cast<size_t>(token) * kTopK + lane]);
        }
    }
    const auto* packets = buffers.receive + static_cast<size_t>(token) * kTopK * Wire::kSlotBytes;
    auto* row = output + static_cast<size_t>(token) * Wire::kInputBytes;
    if constexpr (!Wire::kNvfp4) {
        if (scratch == nullptr) {
            reduceStoreRawVectors<Wire, kType>(packets, row, live, local_weight, tile_stripe, tile_stripes, lane);
            return StoreDispatchStatus::Success;
        }
    }
    constexpr int kPairsPerVector = sizeof(uint4) / (2 * size_u8<kType>());
    constexpr int kPairsPerTile = kWarpSize * kPairsPerVector;
    constexpr int kPacketPairBytes = Wire::kNvfp4 ? 1 : 2 * size_u8<kType>();
    const bool tma = scratch != nullptr && live != 0;
    unsigned phase = 0;
    if (tma && lane == 0) {
        fence_proxy_async_global();
        initStoreTma(*scratch);
    }
    for (int first = tile_stripe * kPairsPerTile; first < Wire::kPairs; first += tile_stripes * kPairsPerTile) {
        const int staged_pair = lane * kPairsPerVector;
        const int pair = first + staged_pair;
        const int remaining_pairs = Wire::kPairs - first;
        const int bytes = (remaining_pairs < kPairsPerTile ? remaining_pairs : kPairsPerTile) * kPacketPairBytes;
        const size_t input_offset = static_cast<size_t>(first) * kPacketPairBytes;
        float2 sums[kPairsPerVector]{};
        if (tma && lane == 0) {
            const size_t first_packet = static_cast<size_t>(__ffs(live) - 1) * Wire::kSlotBytes;
            loadStoreTmaTile(*scratch, 0, packets + first_packet + input_offset, bytes);
        }
        int stage = 0;
        for (unsigned remaining = live; remaining != 0; stage ^= 1) {
            const int k = __ffs(remaining) - 1;
            remaining &= remaining - 1;
            const auto* packet = packets + static_cast<size_t>(k) * Wire::kSlotBytes;
            const uint8_t* staged = nullptr;
            if (tma) {
                int loaded = 1;
                if (lane == 0) {
                    if (remaining != 0) {
                        const size_t next = static_cast<size_t>(__ffs(remaining) - 1) * Wire::kSlotBytes;
                        loadStoreTmaTile(*scratch, stage ^ 1, packets + next + input_offset, bytes);
                    }
                    if (!waitStoreTmaTile(*scratch, stage, phase, transport)) {
                        drainStoreTmaLoads(*scratch, stage, phase, remaining != 0);
                        mbarrier_inval(scratch->barriers);
                        mbarrier_inval(scratch->barriers + 1);
                        loaded = 0;
                    }
                }
                if (__shfl_sync(kStoreWarpMask, loaded, 0) == 0) {
                    return StoreDispatchStatus::DeviceFailure;
                }
                __syncwarp();
                staged = scratch->tile[stage];
            }
            const float weight = __shfl_sync(kStoreWarpMask, local_weight, k);
            if (pair < Wire::kPairs) {
#pragma unroll
                for (int j = 0; j < kPairsPerVector; ++j) {
                    accumulateStoreCombinePair<Wire, kType>(packet, staged, pair + j, staged_pair + j, weight,
                                                             sums[j]);
                }
            }
            if (tma) {
                __syncwarp();
            }
        }
        if (pair < Wire::kPairs) {
#pragma unroll
            for (int j = 0; j < kPairsPerVector; ++j) {
                st_token_pair<kType>(row, pair + j, sums[j]);
            }
        }
    }
    if (tma && lane == 0) {
        mbarrier_inval(scratch->barriers);
        mbarrier_inval(scratch->barriers + 1);
    }
    return StoreDispatchStatus::Success;
}

template <typename Wire, ncclDataType_t kType, ncclEpLayout_t kLayout, typename Index, typename Weight, int kTopK,
          typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus combineStoreShare(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, const StoreReturnWave& wave,
    const StoreCombineInput& input, uint8_t* output, StoreDispatchShare share, StoreTmaScratch* scratch,
    Execution execution) {
    if (transport.rank >= transport.sources()) {
        return StoreDispatchStatus::Success;
    }
    const int thread = execution.thread();
    const int lane = thread % kWarpSize;
    const int warp = thread / kWarpSize;
    auto* warp_scratch = buffers.combine_tma && scratch != nullptr ? scratch + warp : nullptr;
    if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (nccl_ep::ll::isRankMasked<true>(transport.rank_mask, transport.rank)) {
        return StoreDispatchStatus::Success;
    }
    const int warps = execution.threads() / kWarpSize;
    const int group_warps = resolveReductionGroupWarps(input.warps_per_token, warps, Execution::kPlaced);
    if (group_warps == 0) {
        return StoreDispatchStatus::InvalidCount;
    }
    const size_t groups = warps / group_warps;
    const int group = warp / group_warps;
    const int stripe = warp % group_warps;
    for (size_t token = static_cast<size_t>(share.index) * groups + group;
         token < static_cast<size_t>(input.tokens); token += static_cast<size_t>(share.count) * groups) {
        const auto status = combineStoreToken<Wire, kType, kLayout, Index, Weight, kTopK>(
            transport, buffers, wave, input, output, static_cast<int>(token), stripe, group_warps, warp_scratch, lane);
        if (status != StoreDispatchStatus::Success) {
            if (lane == 0) {
                storeDispatchFail(transport, status);
            }
            return status;
        }
    }
    return StoreDispatchStatus::Success;
}

// The Device path can use wider receive tiles to fit a caller's warp group.
template <int kWidth, int kTopK, ncclDataType_t kType, int kUnrolls,
          ncclEpLayout_t kLayout = NCCL_EP_LAYOUT_RANK_MAJOR, typename Weight = float,
          typename Execution, typename SelectPeer, typename FindRow>
__device__ __forceinline__ void combineStoreRowsTma(
    uint8_t* scratch, void* output, int tokens, StoreDispatchShare share, Execution execution,
    SelectPeer select_peer, FindRow find_row, const void* weights = nullptr) {
    namespace smem = nccl_ep::ll::combine_smem;
    constexpr int kElementBytes = ncclTypeSize(kType);
    constexpr int kElementsPerVector = smem::elements_per_int4(kElementBytes);
    constexpr int kDecodeWarps = smem::recv_decode_warps_at(kWidth, kElementBytes, kUnrolls);
    constexpr int kGroupWarps = kDecodeWarps + smem::kNumRecvTmaWarps;
    constexpr int kStages = smem::kNumStages;
    constexpr int kStageBytes = smem::recv_tma_buffer_bytes(kWidth, kElementBytes, false);
    constexpr int kGroupBytes = smem::recv_group_smem_bytes_lsa(kWidth, kElementBytes);
    constexpr int kWarpBytes = smem::recv_tile_int4(kUnrolls) * sizeof(int4);
    constexpr int kRowBytes = kWidth * kElementBytes;
    static_assert(kDecodeWarps * kWarpBytes == kRowBytes);

    const int warps = execution.threads() / kWarpSize;
    const int groups = min(smem::max_recv_groups(kElementBytes), warps / kGroupWarps);
    const int warp = execution.thread() / kWarpSize;
    const int group = warp / kGroupWarps;
    const int group_warp = warp % kGroupWarps;
    const int lane = execution.thread() % kWarpSize;
    const bool producer = group_warp == kDecodeWarps;
    auto* ring = scratch + (group < groups ? group : 0) * kGroupBytes;
    auto full = PatternVisitor([=](int stage) {
        return reinterpret_cast<uint64_t*>(ring + stage * kStageBytes);
    });
    auto empty = PatternVisitor([=](int stage) {
        return reinterpret_cast<uint64_t*>(ring + stage * kStageBytes + smem::kRecvTmaEmptyBarrierOffsetBytes);
    });
    auto payload = PatternVisitor([=](int stage) {
        return ring + stage * kStageBytes + smem::kRecvTmaPayloadOffsetBytes;
    });
    auto reduced = PatternVisitor([=](int warp_in_group) {
        return reinterpret_cast<uint32_t*>(ring + kStages * kStageBytes + warp_in_group * kWarpBytes);
    });

    uint32_t phase = producer ? (1u << kStages) - 1u : 0u;
    if (group < groups && producer && lane < kStages) {
        mbarrier_init(full[lane], 1);
        mbarrier_init(empty[lane], kDecodeWarps);
        fence_barrier_init();
    }
    execution.sync();

    int stage = 0;
    for (int token = share.index + share.count * group; group < groups && token < tokens; token += share.count * groups) {
        const int peer = select_peer(token, lane);
        if (producer) {
            for (int route = 0; route < kTopK; ++route) {
                const int source = __shfl_sync(kStoreWarpMask, peer, route);
                if (source < 0) {
                    continue;
                }
                mbarrier_wait<true>(empty[stage], phase, stage);
                if (elect_one_sync()) {
                    tma_load_1d(payload[stage], find_row(token, route, source), full[stage], kRowBytes);
                    mbarrier_arrive_and_expect_tx(full[stage], kRowBytes);
                }
                __syncwarp();
                stage = (stage + 1) % kStages;
            }
        } else {
            // The active mask indexes routes. Rank-major keeps the first
            // route per peer. Expert-major reduces every routed row.
            [[maybe_unused]] float weight = 0.f;
            if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
                if (lane < kTopK) {
                    weight = static_cast<float>(static_cast<const Weight*>(weights)[size_t(token) * kTopK + lane]);
                }
            }
            const uint32_t routes = __ballot_sync(kStoreWarpMask, peer >= 0);
            nccl_ep::ll::combineReduceTokenLsa<kStages, kElementsPerVector, kUnrolls, kType, false>(
                token, kTopK, lane, group_warp, kWarpBytes, kWidth / kElementsPerVector, &routes,
                full, empty, payload, reduced, phase, stage, output,
                [](int route) { return route; }, [&](int route) {
                    if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
                        return __shfl_sync(kStoreWarpMask, weight, route);
                    }
                    return nccl_ep::ll::kCombineUnitWeight;
                });
        }
    }
    if (group < groups && !producer) {
        tma_store_wait_complete<0>();
    }
    // A fused caller may repurpose this scratch immediately after Combine.
    execution.sync();
    if (group < groups && producer && lane < kStages) {
        mbarrier_inval(full[lane]);
        mbarrier_inval(empty[lane]);
        fence_barrier_init();
    }
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
