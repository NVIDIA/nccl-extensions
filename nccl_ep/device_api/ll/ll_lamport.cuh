/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../handle.cuh"
#include "ll_combine.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

__device__ __forceinline__ int lamportQuotient(unsigned n, DevDivisor d) {
    return (__umulhi(n, d.magic) + n) >> d.shift;
}

// Ordered calls alternate two segments. A round word belongs to a rank,
// independent of the segment. Checked calls already fence reuse at retirement.
struct LamportRound {
    int* words;
    size_t offset;
    unsigned round;
    const uint64_t* epoch;
    size_t bank_stride;
};

__device__ __forceinline__ bool waitLamportPeer(
    const StoreDispatchTransport& transport, const LamportRound& round, int peer) {
    const uint64_t start = clock64();
    while (!__all_sync(kStoreWarpMask, lamport::round_reached(
               static_cast<unsigned>(ld_volatile_global(round.words + peer)), round.round))) {
        if (__any_sync(kStoreWarpMask, clock64() - start >= transport.timeout_cycles)) {
            return false;
        }
    }
    return true;
}

template <int kWidth, ncclDataType_t kType>
struct LamportChunk {
    static constexpr int kElementBytes = ncclTypeSize(kType);
    static constexpr int kUnroll = nccl_ep::ll::combine_smem::send_unrolls(kWidth, kElementBytes);
    static constexpr int kBytes = kWarpSize * kUnroll * sizeof(int4);
    static_assert(kWidth * kElementBytes % kBytes == 0);
    static constexpr int kPerItem = nccl_ep::ll::kChunkSendChunks<kWidth, kType, kUnroll>;
};

// Mirrors combineSendChunksLsa. A whole-wave warp walks its strided
// chunks. A listed-row warp owns all chunks of its claimed row.
template <int kWidth, int kTopK, ncclDataType_t kType, bool kOrdered, typename LoadItem>
__device__ __forceinline__ StoreDispatchStatus sendLamportChunks(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, const StoreReturnInput& input,
    LamportRound round, int peer, int worker, int workers, int items, LoadItem load_item, uint8_t* scratch, int lane,
    bool peer_ready = false) {
    namespace smem = nccl_ep::ll::combine_smem;
    using Chunk = LamportChunk<kWidth, kType>;
    constexpr int kBytes = Chunk::kElementBytes;
    constexpr int kChunk = Chunk::kBytes;
    constexpr int kChunks = Chunk::kPerItem;
    constexpr size_t kSlot = smem::none_slot_bytes(kWidth, kBytes);
    constexpr auto kSanitized = lamport::sanitized_word<kType>();
    const int count = items * kChunks;
    auto* barrier = reinterpret_cast<uint64_t*>(scratch + kChunk);
    if (lane == 0) {
        mbarrier_init(barrier, 1);
        fence_barrier_init();
    }
    __syncwarp();
    unsigned phase = 0;
    bool first = true;
    uint64_t peer_base = 0;
    auto status = StoreDispatchStatus::Success;
    for (int e = worker; e < count; e += workers) {
        const auto token = load_item(e / kChunks);
        if (token.returnTopkIndex < 0) {
            continue;
        }
        const size_t offset = static_cast<size_t>(e % kChunks) * kChunk;
        const auto* src = input.rows + static_cast<size_t>(token.dataSlot) * kWidth * kBytes + offset;
        if (elect_one_sync()) {
            tma_load_1d(scratch, src, barrier, kChunk);
            mbarrier_arrive_and_expect_tx(barrier, kChunk);
        }
        __syncwarp();
        if (first) {
            if constexpr (kOrdered) {
                if (!peer_ready && !waitLamportPeer(transport, round, peer)) {
                    status = storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                }
            }
            // Resolve the selected receive bank once, under the first TMA load.
            if constexpr (kOrdered) {
                // Preparation requires every Lamport peer to be in this LSA
                // team. Resolve the window in parallel with the stage load.
                const size_t bank = (round.round & 1U) * round.bank_stride;
                peer_base = reinterpret_cast<uint64_t>(peer == transport.rank ? buffers.receive + bank :
                    ncclGetLsaPointer(transport.windows[0], buffers.receive_offset + bank, peer));
            } else if (status == StoreDispatchStatus::Success) {
                peer_base = nccl_ep::ll::ncclGetP2pPtr(reinterpret_cast<uint64_t>(buffers.receive),
                    buffers.receive_offset, transport.rank, peer, transport.windows, transport.comm);
            }
            first = false;
        }
        if constexpr (kOrdered) {
            // The local load must drain even after a peer timeout. As in
            // combineSendChunksLsa, the peer decision is warp-uniform.
            mbarrier_wait<true>(barrier, phase, 0);
            if (status != StoreDispatchStatus::Success) {
                break;
            }
        } else {
            if (!waitStoreTmaStage(barrier, 0, phase, transport)) {
                mbarrier_wait<true>(barrier, phase, 0);
                status = StoreDispatchStatus::DeviceFailure;
            }
            if (__any_sync(kStoreWarpMask, status != StoreDispatchStatus::Success)) {
                status = StoreDispatchStatus::DeviceFailure;
                break;
            }
        }
        lamport::sanitize_stage<Chunk::kUnroll, kSanitized>(reinterpret_cast<uint4*>(scratch), lane);
        tma_store_fence();
        __syncwarp();
        const size_t dst = (static_cast<size_t>(token.tokenId) * kTopK + token.returnTopkIndex) * kSlot;
        if (elect_one_sync()) {
            tma_store_1d(scratch, reinterpret_cast<uint8_t*>(peer_base + dst) + offset, kChunk);
        }
        __syncwarp();
        tma_store_wait<0>();
        __syncwarp();
    }
    if (lane == 0) {
        mbarrier_inval(barrier);
        fence_barrier_init();
    }
    __syncwarp();
    tma_store_wait<0>();
    return status;
}

template <int kWidth, int kTopK, ncclEpLayout_t kLayout, ncclDataType_t kType, bool kOrdered, typename Execution>
__device__ __forceinline__ StoreDispatchStatus returnLamportShare(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnBuffers& buffers,
    const StoreReturnInput& input, StoreDispatchShare share, LamportRound round, uint8_t* scratch, Execution execution,
    int prepared_blocks, DevDivisor divisor) {
    constexpr int kItems = nccl_ep::ll::kCombineSendItemsPerToken<kLayout, kTopK>;
    constexpr size_t kStride = nccl_ep::ll::combine_smem::send_warp_smem_bytes_lsa(kWidth, ncclTypeSize(kType));
    const int warp = __shfl_sync(kStoreWarpMask, execution.thread() / kWarpSize, 0);
    const int lane = get_lane_id();
    const int warps = __shfl_sync(kStoreWarpMask, execution.threads(), 0) / kWarpSize;
    namespace host = nccl_ep::ll;
    using Chunk = LamportChunk<kWidth, kType>;
    // As in chunkSendBlock, each rank owns equally many logical CTAs.
    // A whole-role or uneven placement covers the remaining IDs by striding.
    const int rank_blocks = kOrdered ? prepared_blocks : ceil_div(share.count, transport.ranks);
    const int blocks = rank_blocks * transport.ranks;
    auto result = StoreDispatchStatus::Success;
    bool needs_fence = true;
    for (int id = share.index; id < blocks; id += share.count) {
        const int peer = kOrdered ? lamportQuotient(id, divisor) : id / rank_blocks;
        const host::ChunkSendBlock block{peer, warp * rank_blocks + id - peer * rank_blocks, rank_blocks * warps};
        const int* records = dispatch.source_info + transport.ranks +
            static_cast<size_t>(peer) * transport.capacity * (kTopK + 1);
        // As in lamportEntryWordAddr, fetch the round, count, destination
        // word and first record together. Ordered Return sees a stable epoch
        // until all reducers finish. Lamport uses only its low 32 bits.
        const int item = block.worker / Chunk::kPerItem;
        const int field = lane - host::kLamportEntryItemLane;
        const int* word = nullptr;
        if (kOrdered && lane == host::kLamportEntryRoundLane) {
            word = reinterpret_cast<const int*>(round.epoch);
        } else if (lane == host::kLamportEntryCountLane) {
            word = dispatch.source_info + peer;
        } else if (kOrdered && lane == host::kLamportEntryDstRoundLane) {
            word = round.words + peer;
        } else if (field >= 0 && field < host::kLamportEntryItemWords && item / kItems < transport.capacity) {
            word = host::combineSendItemWord<kLayout, kTopK>(records, item, field);
        }
        const auto entry = host::loadLamportEntry<kWidth, kTopK, kLayout, kType, Chunk::kUnroll>(
            word, block, transport.rank_mask, true);
        if constexpr (kOrdered) {
            round.round = entry.round;
        }
        const int count = entry.numRecvTokens;
        if (entry.dstMasked || block.worker >= count * kItems * Chunk::kPerItem) {
            continue;
        }
        // Order the caller's writes before this warp's first TMA load.
        // A strided warp may skip empty peers before finding work.
        if (needs_fence) {
            fence_proxy_async_global();
            needs_fence = false;
        }
        const bool peer_ready = kOrdered &&
            lamport::round_reached(static_cast<unsigned>(entry.dstRoundWord), round.round);
        const auto status = sendLamportChunks<kWidth, kTopK, kType, kOrdered>(
            transport, buffers, input, round, peer, block.worker, block.numWorkers, count * kItems,
            [&](int index) {
                return index == item ? entry.item : loadStoreSendItem<kLayout, kTopK, kOrdered>(records, index);
            }, scratch + warp * kStride, lane, peer_ready);
        if (status != StoreDispatchStatus::Success) {
            if constexpr (!kOrdered) {
                return status;
            }
            // A round timeout closes only this destination. A worker
            // covering multiple ranks must still serve its other peers.
            result = status;
        }
    }
    if constexpr (kOrdered) {
        // This word certifies retirement of the previous round, even
        // when the current send failed. Its peer need not be the sender's
        // destination. Preserve the error for the caller's worker vote.
        // Same reverse CTA order as publishLamportRoundLsa. Ordered
        // execution excludes rank masking and preparation guarantees LSA.
        const int first = share.count - 1 - share.index + execution.thread() * share.count;
        for (int peer = first; peer < transport.ranks; peer += execution.threads() * share.count) {
            const auto offset = round.offset + transport.rank * sizeof(int);
            auto* dst = peer == transport.rank ? round.words + transport.rank :
                static_cast<int*>(ncclGetLsaPointer(transport.windows[0], offset, peer));
            st_relaxed_sys_global(dst, static_cast<int>(round.round + 1));
        }
    }
    return result;
}

// One vector per thread, up to four contributions in flight, accumulated
// in routing order. Re-arm every consumed vector before releasing this bank.
template <int kWidth, int kTopK, typename Index, typename Weight, ncclEpLayout_t kLayout, ncclDataType_t kType,
          bool kOrdered = false, bool kLsaCft = false, typename Execution>
__device__ __forceinline__ StoreDispatchStatus combineLamportShare(
    const StoreDispatchTransport& transport, const StoreReturnBuffers& buffers, const StoreCombineInput& input,
    void* output, StoreDispatchShare share, Execution execution, DevDivisor divisor) {
    constexpr int kBytes = ncclTypeSize(kType);
    constexpr int kVectors = kWidth * kBytes / lamport::kVecBytes;
    constexpr int kElements = lamport::kVecBytes / kBytes;
    constexpr size_t kSlot = nccl_ep::ll::combine_smem::none_slot_bytes(kWidth, kBytes);
    constexpr int kGroup = 4;
    const int lane = execution.thread() % kWarpSize;
    const int64_t first = static_cast<int64_t>(share.index) * execution.threads() + execution.thread();
    const int64_t stride = static_cast<int64_t>(share.count) * execution.threads();
    for (int64_t g = first; g < static_cast<int64_t>(input.tokens) * kVectors; g += stride) {
        // LSA CFT bounds each source by the packed token count. Narrow
        // the division only when all live vector indices fit. Keep the
        // loop increment wide so even its final step cannot wrap.
        constexpr uint64_t kCountLimit = uint64_t{1} << nccl_ep::ll::kLlLsaCftCtaShift;
        using VectorIndex = std::conditional_t<kLsaCft && kCountLimit * kVectors <= (uint64_t{1} << 32),
                                               uint32_t, uint64_t>;
        const auto index = static_cast<VectorIndex>(g);
        const int token = index / kVectors;
        [[maybe_unused]] float weight = 0;
        bool live;
        if constexpr (kOrdered) {
            static_assert(kLayout == NCCL_EP_LAYOUT_RANK_MAJOR);
            // Apply the wave mask before choosing the first route per rank.
            int peer = -1;
            if (lane < kTopK) {
                const auto entry = static_cast<size_t>(token) * kTopK + lane;
                const auto id = ld_volatile_global(static_cast<const Index*>(input.experts) + entry);
                if (id >= 0 && (kLsaCft || id < transport.ranks * transport.local_experts) &&
                    (input.expert_mask == nullptr || test_bit(input.expert_mask, static_cast<int>(id)))) {
                    peer = lamportQuotient(static_cast<unsigned>(id), divisor);
                }
            }
            live = nccl_ep::ll::warpFirstTopKOccurence(peer, 1, lane) >= 0;
        } else {
            int peer = storeCombinePeer<Index, kTopK>(transport, input, token, lane);
            if (peer == -2) {
                return storeDispatchFail(transport, StoreDispatchStatus::InvalidRoute);
            }
            if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                peer = nccl_ep::ll::warpFirstTopKOccurence(peer, 1, lane);
            } else if (lane < kTopK) {
                const auto entry = static_cast<size_t>(token) * kTopK + lane;
                weight = static_cast<float>(static_cast<const Weight*>(input.weights)[entry]);
            }
            live = peer >= 0;
        }
        unsigned remaining = __ballot_sync(kStoreWarpMask, live);
        float acc[kElements]{};
        auto* base = buffers.receive + static_cast<size_t>(token) * kTopK * kSlot +
                     (index % kVectors) * lamport::kVecBytes;
        while (remaining) {
            int slots[kGroup];
            const unsigned taken = nccl_ep::ll::takeCombineSlots<kGroup>(remaining, slots);
            [[maybe_unused]] float weights[kGroup];
            if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
#pragma unroll
                for (int j = 0; j < kGroup; ++j) {
                    weights[j] = __shfl_sync(kStoreWarpMask, weight, slots[j]);
                }
            }
            uint4 values[kGroup];
            const auto vector = [&](int j) {
                return reinterpret_cast<uint4*>(base + static_cast<size_t>(slots[j]) * kSlot);
            };
            const unsigned pending = lamport::poll_vec_per_thread<kGroup>(
                taken, transport.timeout_cycles, values, [&](int j) { return ld_volatile_global(vector(j)); });
            // The vote reconverges the polling lanes. Each lane owns its
            // vector and re-arms it only after a successful poll.
            if (__any_sync(kStoreWarpMask, pending != 0)) {
                return storeDispatchFail(transport, StoreDispatchStatus::Timeout);
            }
#pragma unroll
            for (int j = 0; j < kGroup; ++j) {
                if ((taken >> j) & 1u) {
                    st_volatile_global(vector(j), lamport::sentinel_vec());
                    const float factor = kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR ?
                        weights[j] : nccl_ep::ll::kCombineUnitWeight;
                    nccl_ep::ll::decodeAndAccumulateLsa<1, kType>(
                        reinterpret_cast<uint32_t*>(&values[j]), acc, factor);
                }
            }
        }
        uint32_t packed[4];
        nccl_ep::ll::encodeCombinedLsa<1, kType>(packed, acc);
        static_cast<uint4*>(output)[g] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        __syncwarp();
    }
    return StoreDispatchStatus::Success;
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
