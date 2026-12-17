/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../device_primitives.cuh"

namespace nccl_ep {

namespace ll {

// Entry into operation n proves this rank has retired all readers of n-1.
// Publish on every LL family so mixed handles/protocols share one sequence.
// The proof rests on stream order: a programmatic dependent (PDL) must wait
// for the kernel before it ahead of this call.
__device__ __forceinline__ void publishLowLatencyEntry(
    LowLatencyEpochState* state, uint64_t epoch, int threadId) {
    if (state->cft_credits == nullptr || threadId >= state->cft_ranks) return;
    memory_fence_release_sys();
    for (int peer = threadId; peer < state->cft_ranks; peer += blockDim.x) {
        auto* credit = static_cast<uint64_t*>(ncclGetPeerPointer(state->cft_credit_window,
            state->cft_credit_offset + static_cast<size_t>(state->cft_rank) * 256, peer));
        EP_DEVICE_ASSERT(credit != nullptr);
        st_relaxed_sys_global(credit, epoch + 1);
    }
}

__device__ __forceinline__ void waitLowLatencyEntry(
    const LowLatencyEpochState* state, int peer, uint64_t expected, uint64_t timeoutCycles) {
    const auto* credit = state->cft_credits + static_cast<size_t>(peer) * (256 / sizeof(uint64_t));
    const auto start = clock64();
    uint64_t observed;
    while ((observed = ld_relaxed_sys_global(credit)) - expected > (~uint64_t{0} >> 1)) {
        if (clock64() - start > timeoutCycles) {
            printf("Warning: NCCL EP CFT combine entry timeout, rank %d, peer %d, expected %llu, observed %llu\n",
                state->cft_rank, peer, static_cast<unsigned long long>(expected),
                static_cast<unsigned long long>(observed));
            trap();
        }
    }
    memory_fence_acquire_sys();
}

// Pairs the send-only and recv-only launches of a split-phase call, on the control thread (smId 0, threadId 0): at most
// one staged call per group, whatever kernel it runs. A send-only launch marks it in flight and the recv-only launch
// that completes it clears the mark; any send launch started while one is pending is a misuse, as is a recv-only
// launch with none. Shared with the Lamport combine, which uses no epoch otherwise.
__device__ __forceinline__ void pairStagedLaunch(LowLatencyEpochState* epochState, int phases) {
    if (phases & LOW_LATENCY_SEND_PHASE) {
        EP_DEVICE_ASSERT(epochState->send_in_flight == 0);
        if ((phases & LOW_LATENCY_RECV_PHASE) == 0) {
            epochState->send_in_flight = 1;
        }
    } else {
        EP_DEVICE_ASSERT(epochState->send_in_flight == 1);
        epochState->send_in_flight = 0;
    }
}

// Selects the epoch (send-buffer bank) for this launch and, on the control
// thread, advances/pairs the send/recv halves of a split-phase launch so a
// send-only call's epoch is picked up by the matching recv-only call.
__device__ __forceinline__ uint64_t selectLowLatencyEpoch(
    LowLatencyEpochState* epochState, int phases, int smId, int threadId, bool publishEntry = true) {
    if (phases & LOW_LATENCY_SEND_PHASE) {
        const uint64_t epoch = epochState->epoch;
        if (smId == 0 && threadId == 0) {
            pairStagedLaunch(epochState, phases);
            if ((phases & LOW_LATENCY_RECV_PHASE) == 0) {
                epochState->pending_epoch = epoch;
            }
        }
        if (smId == 0 && publishEntry) publishLowLatencyEntry(epochState, epoch, threadId);
        return epoch;
    }

    const uint64_t epoch = epochState->pending_epoch;
    if (smId == 0 && threadId == 0) {
        pairStagedLaunch(epochState, phases);
        EP_DEVICE_ASSERT(epoch == epochState->epoch);
        ++epochState->epoch;
    }
    return epoch;
}

// Advances the epoch for a combined send+recv launch at the caller's
// SEND-completion boundary. The caller establishes required ordering and elects
// one updating thread; this helper does not wait for RECV work to complete.
// Shared by both overloads so the phase-mask check and update stay together.
__device__ __forceinline__ void completeFullLowLatencyEpochImpl(
    LowLatencyEpochState* epochState, int phases, bool shouldUpdate) {
    if ((phases & (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE)) ==
            (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE) &&
        shouldUpdate) {
        ++epochState->epoch;
    }
}

// Elects smId == 0, threadId == 0 to perform the update -- correct for
// callers whose SEND/RECV phase boundary is a real grid-wide convergence
// point (e.g. cg::this_grid().sync()), so every CTA (including smId == 0)
// only reaches this call once every other CTA's SEND-phase work is done.
__device__ __forceinline__ void completeFullLowLatencyEpoch(
    LowLatencyEpochState* epochState, int phases, int smId, int threadId) {
    completeFullLowLatencyEpochImpl(epochState, phases, smId == 0 && threadId == 0);
}

// For callers with no grid-wide SEND/RECV boundary: isElectedCta must be
// true only in the CTA elected after the caller establishes the required
// SEND-completion ordering (e.g. ll_dispatch_lsa.cuh's
// syncAndSendCounts's isLastCta). smId == 0 alone carries no such guarantee
// without a barrier.
__device__ __forceinline__ void completeFullLowLatencyEpoch(
    LowLatencyEpochState* epochState, int phases, bool isElectedCta, int threadId) {
    completeFullLowLatencyEpochImpl(epochState, phases, isElectedCta && threadId == 0);
}

// Enable compiler memory ordering by default; callers can explicitly opt out.
template <bool kMemoryClobber = true>
__device__ __forceinline__ void syncSmGroup(int groupIdx, int nThreads) {
    if constexpr (kMemoryClobber) {
        asm volatile("bar.sync %0, %1;" ::"r"(groupIdx), "r"(nThreads) : "memory");
    } else {
        asm volatile("bar.sync %0, %1;" ::"r"(groupIdx), "r"(nThreads));
    }
}

// Non-blocking arrival at a named barrier that other warps wait on with syncSmGroup (same group index and the
// same nThreads, which counts the arriving warp too). The caller does not wait; the barrier completes only after
// the arrival, and the arrival orders the caller's earlier memory accesses before everything the waiters do
// after the barrier (PTX bar.arrive: prior accesses are performed with respect to the participating threads).
__device__ __forceinline__ void arriveSmGroup(int groupIdx, int nThreads) {
    asm volatile("bar.arrive %0, %1;" ::"r"(groupIdx), "r"(nThreads) : "memory");
}

// Signal cells of the LL count/flag banks (LlSignalWord in common.hpp), shared by every LL
// dispatch/combine variant. A store publishes a value under the tag of the writer's epoch; a load
// returns the value, or zero while the cell is not of the reader's epoch. No kernel clears a cell
// that a peer writes, so no clear has to be ordered before a peer's next store.
__device__ __forceinline__ void stSignalRelaxedSys(LlSignalWord* cell, uint32_t tag, int value) {
    st_relaxed_sys_global(cell, ll_signal_word(tag, value));
}

__device__ __forceinline__ void stSignalReleaseSys(LlSignalWord* cell, uint32_t tag, int value) {
    st_release_sys_global(cell, ll_signal_word(tag, value));
}

__device__ __forceinline__ int ldSignalRelaxedSys(const LlSignalWord* cell, uint32_t tag) {
    return ll_signal_value(ld_relaxed_sys_global(cell), tag);
}

__device__ __forceinline__ int ldSignalAcquireSys(const LlSignalWord* cell, uint32_t tag) {
    return ll_signal_value(ld_acquire_sys_global(cell), tag);
}

// Untagged 32-bit cells: only nccl_ep/device_api uses this overload (its own workspace and protocol).
// Remove it when that API takes the tagged cells.
__device__ __forceinline__ void cleanNextRecvCntBufStrided(
    int* nextRecvCntBuf, int nextRecvCntBufSize, int offset, int stride) {
    for (int i = offset; i < nextRecvCntBufSize; i += stride) {
        nextRecvCntBuf[i] = 0;
    }
}

// Record one rank-major token after the caller has established readiness and
// decoded its output slot and source-info address. All 32 lanes of one warp
// call together with the same header, slot and geometry. This helper owns no
// transport synchronization, count decoding or payload copies.
// numAttnRanks: AFD attention ranks, which precede the expert ranks and own no experts (0 in classic EP).
template <typename WeightT>
__device__ __forceinline__ void recordRankMajorRecvTokenMetadata(
    const DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>* recvHdr,
    int slot,
    int numTopk,
    int numLocalExperts,
    int currRank,
    int numAttnRanks,
    int laneId,
    int* recvSrcInfo,
    int32_t* outRecvTopkIdx,
    WeightT* outRecvTopkWeights,
    ncclEpExpertIdKind_t recvTopkIdxKind) {
    const auto rtr = recvHdr->rtr;
    const auto recvSrcTopkInfo = recvSrcInfo + 1;
    const auto globalExpertStartIdx = (currRank - numAttnRanks) * numLocalExperts;
    if (laneId == 0) {
        recvSrcInfo[0] = recvHdr->token_id;
        recvSrcTopkInfo[0] = slot;
    }

    EP_DEVICE_ASSERT(outRecvTopkIdx != nullptr && outRecvTopkWeights != nullptr);
    EP_DEVICE_ASSERT(recvTopkIdxKind == NCCL_EP_EXPERT_ID_LOCAL || recvTopkIdxKind == NCCL_EP_EXPERT_ID_GLOBAL);
    if (laneId < numTopk) {
        int globalExpertIdx = (int)rtr[laneId].expert_id;
        int localExpertIdx = globalExpertIdx - globalExpertStartIdx;
        bool valid = (localExpertIdx >= 0 && localExpertIdx < numLocalExperts);
        int writeIdx = (recvTopkIdxKind == NCCL_EP_EXPERT_ID_GLOBAL) ? globalExpertIdx : localExpertIdx;
        outRecvTopkIdx[slot * numTopk + laneId] = valid ? (int32_t)writeIdx : (int32_t)-1;
        outRecvTopkWeights[slot * numTopk + laneId] = static_cast<WeightT>(rtr[laneId].topk_weight);
    }
    // recvSrcTopkInfo[1]: the token's first top-k entry routed to currRank, or -1.
    if (numTopk > 1) {
        bool matchesCurrRank = (laneId < numTopk) &&
            (getExpertRankIdx((int)rtr[laneId].expert_id, numLocalExperts) + numAttnRanks == currRank);
        uint32_t currRankMask = __ballot_sync(0xffffffff, matchesCurrRank);
        int j_eff = currRankMask ? (__ffs(currRankMask) - 1) : -1;
        if (laneId == 0) {
            recvSrcTopkInfo[1] = j_eff;
        }
    }
}

// Warp-cooperative: all 32 lanes must call together.
// Each lane inspects its own topk index and matches it with others via __match_any_sync.
// If this lane is not the first occurrence of its source rank, topkIdxByLane is dropped to -1.
__device__ __forceinline__ int warpFirstTopKOccurence(int topkIdxByLane, int numLocalExperts, int laneId) {
    int rank = getExpertRankIdx(topkIdxByLane, numLocalExperts);
    uint32_t mask = __match_any_sync(0xffffffff, rank);
    bool isFirst = (laneId == (__ffs(mask) - 1));
    return topkIdxByLane * (int)isFirst - (int)(!isFirst);
}

// This function is very efficient and outperforms orignal expert counting
// one (that it is replacing) even though it is more complex.
// TopkIdxT is int32_t or int64_t. When the narrower type is used, the
// caller is responsible for ensuring expert ids do not overflow it.
template <typename TopkIdxT>
__forceinline__ __device__ void countTokensPerRank_mask(
    const TopkIdxT* inTopkIdx,
    int numTokens,
    int numTopk,
    int numLocalExperts,
    int rankBeginIdx,
    int rankEndIdx,
    int* rankCount,
    uint64_t* rankMap,
    int* sharedRankCount,
    int laneId) {
    const int batchSize = 32;
    const int rankRangeSize = rankEndIdx - rankBeginIdx;
    assert(rankRangeSize <= 8 * sizeof(uint64_t));

    // Per lane count

    int batchIdx = 0;

    for (int i = laneId; i < numTokens; i += 32) {
        // Scan all topK indices and store in rankMap
#pragma unroll 8
        for (int k = 0; k < numTopk; k++) {
            auto idx = static_cast<int>(__ldg(inTopkIdx + i * numTopk + k));
            auto rankIdx = getExpertRankIdx(idx, numLocalExperts);
            if (rankIdx < 0) {
                continue;
            }
            bool rankInRange = rankIdx >= rankBeginIdx and rankIdx < rankEndIdx;
            rankMap[batchIdx] |= rankInRange * (1 << (rankIdx - rankBeginIdx));
        }
        batchIdx++;
        if (batchIdx == batchSize) {
            for (int j = 0; j < batchSize; ++j) {
#pragma unroll 8
                for (int k = 0; k < rankRangeSize; k++) {
                    if (rankMap[j] & (1 << k)) {
                        rankCount[k]++;
                    }
                }
                // Clear the rankMap for the next batch
                rankMap[j] = 0;
            }
            batchIdx = 0;
        }
    }

    for (int j = 0; j < batchIdx; ++j) {
#pragma unroll 8
        for (int k = 0; k < rankRangeSize; k++) {
            if (rankMap[j] & (1 << k)) {
                rankCount[k]++;
            }
            // no need to clear the rankMap for the last batch
        }
    }

    // Warp reduce
#pragma unroll
    for (int i = rankBeginIdx; i < rankEndIdx; ++i) {
        auto sum = warp_reduce_sum(rankCount[i - rankBeginIdx]);
        if (laneId == 0) {
            sharedRankCount[i - rankBeginIdx] = sum;
        }
    }
}

} // namespace ll

} // namespace nccl_ep
