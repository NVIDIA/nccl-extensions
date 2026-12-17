/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../ll_ep_adapter.cuh"
#include "../cft.cuh"
#include "ll_combine_lsa.cuh"

// Mid-stream Fabric drain threshold of the combine sender, in 16 B units.
// Zero selects 2^19 units (8 MiB per warp); one tracking phase must stay
// below 2^20 units. Nonzero compile-time overrides let tests drain within
// a row, for example NVCC_EXTRA_FLAGS=-DNCCL_EP_CFT_COMBINE_SETTLE_UNITS=1,
// and assert that the drain ran.
#ifndef NCCL_EP_CFT_COMBINE_SETTLE_UNITS
#define NCCL_EP_CFT_COMBINE_SETTLE_UNITS 0u   /* 0 = 1u << 19 */
#endif

namespace nccl_ep::ll {

// Check the override before it narrows to 32 bits: one tracking phase must stay below 2^20 units.
static_assert((NCCL_EP_CFT_COMBINE_SETTLE_UNITS) < (1ull << 20),
              "NCCL_EP_CFT_COMBINE_SETTLE_UNITS must be below 2^20 units");
constexpr uint32_t kCftCombineSettleUnits =
    NCCL_EP_CFT_COMBINE_SETTLE_UNITS != 0u ? NCCL_EP_CFT_COMBINE_SETTLE_UNITS : (1u << 19);

// Send one row in kStageBytes chunks through a ring of kNumStages TMA stages;
// the last chunk carries the remainder. Chunk c uses stage c % kNumStages,
// and every row starts at stage 0.
template <
    int kTokenBytes,
    int kStageBytes,
    int kNumStages,
    bool kCountedPayload,
    typename TmaBuffersT,
    typename FullBarriersT,
    typename TmaLoadAndArriveT>
__forceinline__ __device__ void processAndSendTokenCft(
    const int4* srcDataInt4Ptr,
    int4* selfDstPtr,
    int dstRank,
    int currRank,
    size_t remoteDataOffset,
    size_t remoteCounterOffset,
    const cft_combine_args_t& cftArgs,
    nccl_ep::cft::Cft<ncclCoopThread>& fabric,
    TmaBuffersT tmaBuffers,
    FullBarriersT fullBarriers,
    uint32_t& tmaPhase,
    TmaLoadAndArriveT& tmaLoadAndArrive,
    int laneId,
    uint64_t timeoutCycles) {
    constexpr int kNumChunks = (kTokenBytes + kStageBytes - 1) / kStageBytes;
    constexpr int kLastChunkBytes = kTokenBytes - (kNumChunks - 1) * kStageBytes;
    constexpr int kStageInt4 = kStageBytes / static_cast<int>(sizeof(int4));
    // With two or more stages, the next chunk loads while this one is sent.
    constexpr int kNumPrefetch = kNumStages > 1 ? 1 : 0;
    EP_STATIC_ASSERT(kNumStages >= 1 and kNumStages < 32, "Stage parity bits live in tmaPhase");
    EP_STATIC_ASSERT(kStageBytes % 16 == 0 and kLastChunkBytes % 16 == 0, "TMA and Fabric move 16 B multiples");
    EP_STATIC_ASSERT(kCftCombineSettleUnits < (1u << 20) - kStageBytes / 16,
                     "One Fabric tracking phase must stay below 2^20 units");

    // Prefetch
    if constexpr (kNumPrefetch > 0) {
        if (laneId == 0) {
            tmaLoadAndArrive(0, srcDataInt4Ptr, kNumChunks > 1 ? kStageBytes : kLastChunkBytes);
        }
        __syncwarp();
    }

    // Every lane runs the same trip count. A lane-strided int4 index would
    // not: with 3 KiB stages at H7168, lane 0 would run five chunks and lane
    // 31 four, and the warp-wide waits below would diverge.
#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
        const int stageIdx = c % kNumStages;
        // The loaded stage last held chunk loadIdx - kNumStages. flushSmem
        // released its Fabric read; a self store must also have read it.
        // Chunk c's store is not issued yet.
        const int loadIdx = c + kNumPrefetch;
        if (loadIdx < kNumChunks and laneId == 0) {
            tma_store_wait<kNumStages - kNumPrefetch - 1>();
            tmaLoadAndArrive(loadIdx % kNumStages, srcDataInt4Ptr + loadIdx * kStageInt4,
                loadIdx + 1 < kNumChunks ? kStageBytes : kLastChunkBytes);
        }
        __syncwarp();

        // Wait the current TMA arrival
        mbarrier_wait<true>(fullBarriers[stageIdx], tmaPhase, stageIdx);

        // BF16-family original values, unquantized, no LogFMT packing.
        if (laneId == 0) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
            const int numBytes = c + 1 < kNumChunks ? kStageBytes : kLastChunkBytes;
            if (dstRank == currRank) {
                tma_store_1d(tmaBuffers[stageIdx], selfDstPtr + c * kStageInt4, numBytes);
            } else {
                const size_t chunkOffset = static_cast<size_t>(c) * kStageBytes;
                ncclMemFence(ncclCoopThread{}, cuda::memory_order_release,
                    ncclMemProxyType::Generic, ncclMemProxyType::Fabric,
                    ncclMemFenceScope::Cta);
                if constexpr (kCountedPayload) {
                    fabric.putCounted(ncclCoopThread{}, cftArgs.peerLeIds[dstRank],
                        remoteDataOffset + chunkOffset, remoteCounterOffset, tmaBuffers[stageIdx], numBytes);
                } else {
                    fabric.put(ncclCoopThread{}, cftArgs.peerLeIds[dstRank],
                        remoteDataOffset + chunkOffset, tmaBuffers[stageIdx], numBytes);
                }
                fabric.submit(ncclCoopThread{});
                // Stage release point for the next load.
                fabric.flushSmem(ncclCoopThread{});
                if (fabric.pendingTxCount >= kCftCombineSettleUnits &&
                    !fabric.flush(ncclCoopThread{}, timeoutCycles)) {
                    printf("Warning: NCCL EP CFT combine send timeout, rank %d, dst_rank %d\n", currRank, dstRank);
                    trap();
                }
#if NCCL_EP_CFT_COMBINE_SETTLE_UNITS != 0
                // Test overrides: the final flush alone keeps the outputs exact, so check here that a put reaching
                // the define's threshold drained. Comparing with the define, not kCftCombineSettleUnits, also fails
                // a threshold that stops following it.
                EP_DEVICE_ASSERT(fabric.pendingTxCount < static_cast<uint32_t>(NCCL_EP_CFT_COMBINE_SETTLE_UNITS));
#endif
            }
#endif

        }
        __syncwarp();
    }

    // Flush all stores; the next row restarts at stage 0.
    tma_store_wait<0>();
    __syncwarp();
}

// cftArgs and recvBuf address the parity copy of this combine (cftCombineArgsOfBank).
template <int kHidden, int kNumTopk, ncclDataType_t kTokenDtype, bool kCountedPayload, typename WeightT>
__device__ __forceinline__ void combineSendTokensCft(
    const combine_kernel_args_t<WeightT>& p, const cft_combine_args_t& cftArgs, void* recvBuf,
    uint8_t* smemBuffer, ncclCftSmem* cftTrackingSmem,
    int warpId, int laneId, int subWarpId, int responsibleExpertIdx, int numLocalExperts) {
    constexpr int numTopk = kNumTopk;
    constexpr int kElemBytes = kTokenDtype == ncclFloat32 ? 4 : 2;
    constexpr int kWarpSize = combine_smem::kWarpSize;
    constexpr int kNumSendUnrolls = combine_smem::send_unrolls(kHidden, kElemBytes);
    constexpr int hiddenBf16Int4 = kHidden / combine_smem::elements_per_int4(kElemBytes);
    constexpr size_t numBytesPerSlot = static_cast<size_t>(kHidden * kElemBytes);
    const auto* srcInfo = p.srcInfo;
    auto* rankMask = p.rankMask;
    const auto* inData = p.inData;
    const int numExperts = p.numExperts;
    const int numRanks = p.numRanks;
    const int currRank = p.currRank;
    const int handleMaxTokens = p.handleMaxTokens;
    const int numWarpsPerGroup = p.numWarpsPerGroup;
    const uint64_t timeoutCycles = p.timeoutCycles;
    // Issue tokens sending
    if (responsibleExpertIdx < numExperts) {
        const auto dstRank = responsibleExpertIdx / numLocalExperts;
        // Each pair of rank establish numLocalExperts channels for parallelization
        const auto rankLaneIdx = responsibleExpertIdx % numLocalExperts;

        nccl_ep::cft::Cft<ncclCoopThread> fabric{};

#if NCCL_EP_CFT_DEVICE_SUPPORTED
        // Lane 0 owns this warp's transport and tracking barrier.
        if (laneId == 0) fabric.init(ncclCoopThread{}, cftTrackingSmem[warpId]);
        __syncwarp();
#endif

        // Read # of tokens received from this rank and set it's source info
        const auto numRecvTokens = __shfl_sync(0xffffffff, __ldg(srcInfo + dstRank), 0);

        auto slotsPerToken = numTopk + 1; // token_id + topk_idx's
        // We have numRanks entries with per-rank count first, then the rest is (tokenId + numTopk) entries for each token
        const auto localSrcInfo = srcInfo + numRanks + dstRank * handleMaxTokens * slotsPerToken;

        // TMA stuffs. The host strides LSA send warps by kNumStages 2 KiB
        // tiles and their barriers (send_warp_smem_bytes_lsa, 6192 B for every
        // CFT row). Counted payload re-partitions that stride into two 3 KiB
        // stages, each followed by its barrier, so one stage loads the next
        // chunk while the other is sent and an H7168 row takes five puts
        // instead of seven. Rank-ready keeps the three 2 KiB tiles.
        constexpr int kNumTMABufferBytes = sizeof(int4) * kWarpSize * kNumSendUnrolls;
        constexpr int kNumStages = combine_smem::kNumStages;
        constexpr int kNumPrefetch = combine_smem::kNumTmaPrefetch;
        EP_STATIC_ASSERT(kNumStages == 3 and kNumPrefetch == 1, "Invalid stages");
        constexpr int kCftSendStages = kCountedPayload ? 2 : kNumStages;
        constexpr int kWarpStrideBytes = kNumStages * (kNumTMABufferBytes + combine_smem::kTmaBarrierAndPaddingBytes);
        EP_STATIC_ASSERT(kWarpStrideBytes == combine_smem::send_warp_smem_bytes_lsa(kHidden, kElemBytes),
                         "CFT send staging must use the host's send-warp stride");
        constexpr int kCftStageBytes = kNumStages * kNumTMABufferBytes / kCftSendStages;
        constexpr int kCftStageStrideBytes = kCftStageBytes + combine_smem::kTmaBarrierAndPaddingBytes;
        EP_STATIC_ASSERT((kNumStages * kNumTMABufferBytes) % kCftSendStages == 0 and kCftStageBytes % 16 == 0,
                         "CFT stages must split the tiles into 16 B multiples");
        EP_STATIC_ASSERT(kCftSendStages * kCftStageStrideBytes <= kWarpStrideBytes,
                         "CFT staging must fit the send-warp stride");

        auto smemPtr = smemBuffer + warpId * kWarpStrideBytes;
        uint32_t tmaPhase = 0;
        auto tmaBuffers = PatternVisitor([=](const int& i) {
            return reinterpret_cast<int4*>(smemPtr + i * kCftStageStrideBytes);
        });
        auto fullBarriers = PatternVisitor([=](const int& i) {
            return reinterpret_cast<uint64_t*>(smemPtr + i * kCftStageStrideBytes + kCftStageBytes);
        });
        EP_STATIC_ASSERT(kNumSendUnrolls * kNumStages <= 12, "TMA buffer size exceed limit");

        // Initialize m-barriers. Init, inval and the send loop must all use
        // the kCftSendStages barriers of this layout.
        if (laneId < kCftSendStages) {
            mbarrier_init(fullBarriers[laneId], 1);
            fence_barrier_init();
        }
        __syncwarp();

        auto tmaLoadAndArrive = [&](const int& stageIdx, const int4* gmemPtr, const int& numBytes) {
            tma_load_1d(tmaBuffers[stageIdx], gmemPtr, fullBarriers[stageIdx], numBytes);
            mbarrier_arrive_and_expect_tx(fullBarriers[stageIdx], numBytes);
        };

        // Each source record contains [token_id, slot, j_eff] (j_eff is implicit
        // zero for top-k1). Return inData[slot] to inbox[token_id * numTopk + j_eff].
        // CFT rejects masking/elasticity at group creation. Dispatch records only
        // routed destinations, so valid records cannot skip an expected return.
        // Rank-ready: set once this warp's lane 0 has issued a Fabric put; that
        // lane releases its drained completions below. Warp-uniform.
        [[maybe_unused]] bool issuedFabricPuts = false;
        if (not isRankMasked<true>(rankMask, dstRank)) {
            for (int i = subWarpId * numLocalExperts + rankLaneIdx; i < numRecvTokens;
                 i += numWarpsPerGroup * numLocalExperts) {
                auto localSrcTokenInfo = localSrcInfo + i * slotsPerToken;
                auto localSrcTopkInfo = localSrcTokenInfo + 1;
                int tokenIdx = __shfl_sync(0xffffffff, __ldg(localSrcTokenInfo), 0);

                int slot = __shfl_sync(0xffffffff, __ldg(localSrcTopkInfo + 0), 0);
                int j_eff = (numTopk > 1) ? __shfl_sync(0xffffffff, __ldg(localSrcTopkInfo + 1), 0) : 0;
                if (j_eff < 0) continue; // no local expert found (shouldn't happen)

                // The byte offsets can exceed INT_MAX even when the row indices fit.
                const size_t recvTokenOffset = static_cast<size_t>(tokenIdx * numTopk + j_eff) * numBytesPerSlot;
                const auto* srcDataInt4Ptr = static_cast<const int4*>(inData) + static_cast<size_t>(slot) * hiddenBf16Int4;
                auto* selfDstPtr = reinterpret_cast<int4*>(static_cast<uint8_t*>(recvBuf) + recvTokenOffset);

                const size_t cftRemoteDataOffset = cftArgs.parityOff + cftArgs.dataBaseOff + recvTokenOffset;
                const size_t cftRemoteCounterOffset = cftArgs.parityOff + cftArgs.bytesCntrBaseOff +
                    static_cast<size_t>(currRank) * 256;
                processAndSendTokenCft<kHidden * kElemBytes, kCftStageBytes, kCftSendStages, kCountedPayload>(
                    srcDataInt4Ptr,
                    selfDstPtr,
                    dstRank, currRank, cftRemoteDataOffset, cftRemoteCounterOffset, cftArgs, fabric,
                    tmaBuffers,
                    fullBarriers,
                    tmaPhase,
                    tmaLoadAndArrive,
                    laneId,
                    timeoutCycles);
                if constexpr (!kCountedPayload) issuedFabricPuts |= dstRank != currRank;
            }
        }

#if NCCL_EP_CFT_DEVICE_SUPPORTED
        if (laneId == 0 && fabric.pendingTxCount != 0 &&
            !fabric.flush(ncclCoopThread{}, timeoutCycles)) {
            printf("Warning: NCCL EP CFT combine send timeout, rank %d, dst_rank %d\n", currRank, dstRank);
            trap();
        }
        if constexpr (!kCountedPayload) {
            // The last warp of the last sender CTA publishes readiness after
            // the census, one lane per peer; for most issuing lanes that is
            // another thread, usually in another CTA. Release this lane's
            // completed Fabric writes to the generic proxy here, on the lane
            // that issued them and observed their reports (this drain and any
            // budget drain), before the CTA join, as LSA-CFT dispatch does
            // before its barrier. The publisher's release then need not be
            // cumulative over completions observed by other threads.
            if (laneId == 0 && issuedFabricPuts) {
                ncclMemFence(ncclCoopThread{}, cuda::memory_order_release,
                    ncclMemProxyType::Fabric, ncclMemProxyType::Generic,
                    ncclMemFenceScope::Sys);
            }
        }
        __syncwarp();
#endif

        // Destroy m-barriers (per-warp, no cross-warp dependency -- each
        // warp owns its own m-barrier region via smemPtr's warpId offset
        // above, so no bar.sync is needed to gate this).
        if (laneId < kCftSendStages) {
            mbarrier_inval(fullBarriers[laneId]);
            fence_barrier_init();
        }
        __syncwarp();

        // Wait for all stores to complete
        tma_store_wait_complete<0>();
#if NCCL_EP_CFT_DEVICE_SUPPORTED
        // Publish self TMA stores on the issuing lane before the grid handoff.
        if (laneId == 0) nccl_ep::cft::cft_publish_bulk_stores_global();
#endif
    }
}

// cftArgs addresses the parity copy of this combine (cftCombineArgsOfBank), the row cache excepted.
template <typename TopkIdxT>
__forceinline__ __device__ void waitForAllRanksFinishCft(
    int threadId, int numThreads, int numCombinedTokens, int numTopk, int numLocalExperts,
    int numRanks, int currRank, int tokenBytes, const TopkIdxT* inTopkIdx,
    const cft_combine_args_t& cftArgs, uint32_t* activeRankMask, uint64_t timeoutCycles,
    const LowLatencyEpochState* epochState, uint64_t epoch) {
    clearRankMaskLocal(activeRankMask, combine_smem::kCftActiveRankMaskWords, threadId, numThreads);
    __syncthreads();
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    if (blockIdx.x == 0) {
        // The rows the last dispatch of this handle published, in the row cache copy of the bank that dispatch
        // ran in. That bank is not this combine's: look the handle up in both copies. A dispatch retires the
        // other entry of its handle, so at most one copy matches.
        const int* cachedRows = nullptr;
        if (cftArgs.expectedReturnRows != nullptr) {
            for (int bank = 0; bank < 2; ++bank) {
                if (cft_return_rows_valid(cftArgs.returnRowsState + bank, cftArgs.returnRowsOwner,
                                          numCombinedTokens)) {
                    EP_DEVICE_ASSERT(cachedRows == nullptr);
                    cachedRows = cftArgs.expectedReturnRows + bank * numRanks;
                }
            }
        }
        if (cachedRows != nullptr) {
            for (int src = threadId; src < numRanks; src += numThreads) {
                const int rows = cachedRows[src];
                EP_DEVICE_ASSERT(rows >= 0 && rows <= numCombinedTokens);
                if (src != currRank) cftArgs.cumulByteExpect[src] += static_cast<size_t>(rows) * tokenBytes;
            }
        } else {
            const int lane = threadId & 31;
            const int warp = threadId / 32;
            const int numWarps = numThreads / 32;
            // Each source contributes one payload per token even when several
            // topk experts belong to that source. Spread tokens across a warp
            // and stop at the first matching expert to count each row once.
            for (int src = warp; src < numRanks; src += numWarps) {
                // Expert IDs are contiguous per rank. Hoist these bounds out
                // of the token scan to avoid a runtime integer division per ID.
                const int firstExpert = src * numLocalExperts;
                const int endExpert = firstExpert + numLocalExperts;
                unsigned int rows = 0;
                if (src != currRank) {
                    for (int token = lane; token < numCombinedTokens; token += 32) {
                        for (int j = 0; j < numTopk; ++j) {
                            const int expert = static_cast<int>(inTopkIdx[token * numTopk + j]);
                            if (expert >= firstExpert && expert < endExpert) {
                                ++rows;
                                break;
                            }
                        }
                    }
                }
                // All lanes participate, including those with no tokens. One
                // writer per source updates the cumulative byte expectation;
                // the following grid barrier publishes it before receive waits.
                for (int offset = 16; offset > 0; offset /= 2) {
                    rows += __shfl_down_sync(0xffffffff, rows, offset);
                }
                if (lane == 0) {
                    cftArgs.cumulByteExpect[src] += static_cast<size_t>(rows) * tokenBytes;
                }
            }
        }
    }
    cg::this_grid().sync();
    // One hardware counter per source at the head of a 256-byte slot, behind the inbox of this parity copy.
    const uint64_t* const recvByteCounters = reinterpret_cast<const uint64_t*>(
        static_cast<const uint8_t*>(cftArgs.recvBase) + cftArgs.bytesCntrBaseOff);
    for (int src = threadId; src < numRanks; src += numThreads) {
        // Every peer, even one with no rows: its entry proves it cleared both LL control banks, which this rank's next
        // operation can write into, and retired its readers of the dispatch copy this rank's next dispatch reuses.
        waitLowLatencyEntry(epochState, src, epoch + 1, timeoutCycles);
        if (src != currRank) {
            const ncclResult_t st = nccl_ep::cft::waitCounted(
                ncclCoopThread{}, cuda::memory_order_acquire, ncclMemProxyType::Generic,
                recvByteCounters + static_cast<size_t>(src) * (256 / sizeof(uint64_t)),
                cftArgs.cumulByteExpect[src], timeoutCycles);
            if (st != ncclSuccess) {
                printf("Warning: NCCL EP CFT combine receive timeout, rank %d, src_rank %d\n", currRank, src);
                trap();
            }
        }
        setRankActiveLocal(activeRankMask, src);
    }
    __syncthreads();
#else
    (void)numCombinedTokens; (void)numTopk; (void)numLocalExperts; (void)numRanks;
    (void)currRank; (void)tokenBytes; (void)inTopkIdx; (void)cftArgs; (void)timeoutCycles;
    trap();
#endif
}

// Entry credits use byte 128 of each existing 256-byte completion slot.
// Payload readiness uses bytes 192/200 for the two banks, in a region never
// cleared between calls. It is independent of both LL control banks.
constexpr size_t kCftReadyOffsetFromEntry = 64;
static_assert(128 + kCftReadyOffsetFromEntry + 2 * sizeof(uint64_t) <= 256,
              "payload readiness must fit the existing completion slot");

__device__ __forceinline__ void publishCftPayloadReady(
    const LowLatencyEpochState* state, uint64_t epoch, int laneId) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    // Each issuing lane released its drained Fabric writes before the CTA
    // join (combineSendTokensCft); self TMA keeps its async fence on its
    // issuing lane. Lane release -> CTA join -> release census -> last-CTA
    // acquire precedes the generic system release below. This rank-wide
    // Fabric->Generic release is a defensive repeat; correctness does not
    // rely on it covering completions observed by other threads.
    if (laneId == 0) {
        ncclMemFence(ncclCoopThread{}, cuda::memory_order_release,
            ncclMemProxyType::Fabric, ncclMemProxyType::Generic,
            ncclMemFenceScope::Sys);
    }
    __syncwarp();
    memory_fence_release_sys();
    for (int peer = laneId; peer < state->cft_ranks; peer += 32) {
        auto* ready = static_cast<uint64_t*>(ncclGetPeerPointer(state->cft_credit_window,
            state->cft_credit_offset + kCftReadyOffsetFromEntry +
                (epoch & 1U) * sizeof(uint64_t) + static_cast<size_t>(state->cft_rank) * 256, peer));
        EP_DEVICE_ASSERT(ready != nullptr);
        st_relaxed_sys_global(ready, epoch + 1);
    }
#else
    (void)state; (void)epoch; (void)laneId;
    trap();
#endif
}

__forceinline__ __device__ void waitForCftPayloadReady(
    int threadId, int numThreads, int numRanks, uint32_t* activeRankMask,
    uint64_t timeoutCycles, const LowLatencyEpochState* state, uint64_t epoch) {
    clearRankMaskLocal(activeRankMask, combine_smem::kCftActiveRankMaskWords, threadId, numThreads);
    __syncthreads();
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    for (int src = threadId; src < numRanks; src += numThreads) {
        // Every peer, even one with no rows: its entry proves it cleared both LL control banks, which this rank's next
        // operation can write into, and retired its readers of the dispatch copy this rank's next dispatch reuses.
        waitLowLatencyEntry(state, src, epoch + 1, timeoutCycles);
        const auto* ready = reinterpret_cast<const uint64_t*>(
            reinterpret_cast<const uint8_t*>(state->cft_credits) +
            static_cast<size_t>(src) * 256 + kCftReadyOffsetFromEntry +
            (epoch & 1U) * sizeof(uint64_t));
        const auto start = clock64();
        while (ld_relaxed_sys_global(ready) - (epoch + 1) > (~uint64_t{0} >> 1)) {
            if (clock64() - start > timeoutCycles) {
                // Also reached when a peer resolved this cft_auto call to counted arrival (a step-bound mismatch).
                printf("Warning: NCCL EP CFT combine ready timeout, rank %d, src_rank %d\n", state->cft_rank, src);
                trap();
            }
        }
        memory_fence_acquire_sys();
        ncclMemFence(ncclCoopThread{}, cuda::memory_order_acquire,
            ncclMemProxyType::Fabric, ncclMemProxyType::Generic,
            ncclMemFenceScope::Sys);
        setRankActiveLocal(activeRankMask, src);
    }
    __syncthreads();
#else
    (void)numRanks; (void)timeoutCycles; (void)state; (void)epoch;
    trap();
#endif
}

template <int kHidden, int kNumTopk, ncclDataType_t kTokenDtype, typename TopkIdxT>
__device__ __forceinline__ void combineRecvTokensCft(
    const TopkIdxT* inTopkIdx, void* recvBuf, void* outData, uint8_t* smemBuffer,
    const uint32_t* activeRankMaskShared, int smId, int numSms, int numThreads,
    int warpId, int laneId, int numCombinedTokens, int numLocalExperts) {
    constexpr int numTopk = kNumTopk;
    constexpr int kElemBytes = kTokenDtype == ncclFloat32 ? 4 : 2;
    constexpr int kNumElemsPerInt4 = combine_smem::elements_per_int4(kElemBytes);
    constexpr int kWarpSize = combine_smem::kWarpSize;
    constexpr int kNumRecvUnrolls = combine_smem::recv_unrolls(kHidden, kElemBytes);
    constexpr int64_t hiddenBf16Int4 = kHidden / kNumElemsPerInt4;
    constexpr size_t numBytesPerSlot = static_cast<size_t>(kHidden * kElemBytes);
    // Reassign warp groups; FP32 doubles SMEM per group, drop to 1 group to stay within limits
    constexpr int kMaxNumGroups = combine_smem::max_recv_groups(kElemBytes);
    constexpr int numDecodeWarps = combine_smem::recv_decode_warps(kHidden, kElemBytes);
    const int warpsPerRecvGroup = numDecodeWarps + combine_smem::kNumRecvTmaWarps;
    const int numGroups = min(kMaxNumGroups, (numThreads / kWarpSize) / warpsPerRecvGroup);
    const int decodeWarpIdx = __shfl_sync(0xffffffff, warpId % warpsPerRecvGroup, 0);
    const int groupIdx = __shfl_sync(0xffffffff, warpId / warpsPerRecvGroup, 0);
    EP_DEVICE_ASSERT(numTopk <= kWarpSize);
    EP_DEVICE_ASSERT(numGroups > 0);

    if (groupIdx < numGroups) {
        constexpr int kNumStages = combine_smem::kNumStages;
        constexpr int kNumTMABufferBytes = combine_smem::recv_tma_buffer_bytes(kHidden, kElemBytes, /*nvfp4=*/false);
        constexpr int kNumBF16PerWarpBytes = kWarpSize * kNumRecvUnrolls * kNumElemsPerInt4 * kElemBytes;
        constexpr int kTokenBytes = kHidden * kElemBytes;
        // No LogFMT metadata region (logAmax/logAmin/castInfo) -- nothing
        // populates or consumes it once LogFMT is gone.
        constexpr int kNumBytesPerGroup = kNumStages * kNumTMABufferBytes + kTokenBytes;

        // Reallocate shared memory
        const auto smemGroupBuffer = smemBuffer + kNumBytesPerGroup * groupIdx;
        auto fullBarriers = PatternVisitor(
            [=](const int& i) { return reinterpret_cast<uint64_t*>(smemGroupBuffer + i * kNumTMABufferBytes); });
        auto emptyBarriers = PatternVisitor([=](const int& i) {
            return reinterpret_cast<uint64_t*>(
                smemGroupBuffer + i * kNumTMABufferBytes + combine_smem::kRecvTmaEmptyBarrierOffsetBytes);
        });
        auto tmaLdBuffers = PatternVisitor([=](const int& i) {
            return reinterpret_cast<uint8_t*>(
                smemGroupBuffer + i * kNumTMABufferBytes + combine_smem::kRecvTmaPayloadOffsetBytes);
        });
        auto tmaStBuffers = PatternVisitor([=](const int& i) {
            return reinterpret_cast<uint32_t*>(
                smemGroupBuffer + kNumStages * kNumTMABufferBytes + i * kNumBF16PerWarpBytes);
        });

        uint32_t tmaPhase = 0;
        EP_STATIC_ASSERT(kNumStages < kWarpSize, "Too many stages");
        if (decodeWarpIdx == numDecodeWarps) tmaPhase = (1 << kNumStages) - 1;

        // Initialize m-barriers
        if (decodeWarpIdx == numDecodeWarps and laneId < kNumStages) {
            mbarrier_init(fullBarriers[laneId], 1);
            mbarrier_init(emptyBarriers[laneId], numDecodeWarps);
            fence_barrier_init();
        }
        syncSmGroup(groupIdx + 1, warpsPerRecvGroup * kWarpSize);

        int stageIdx = 0;
        int topkIdxByLane = 0;
        EP_STATIC_ASSERT(
            kNumTopk <= kWarpSize,
            "numTopk must not exceed warp size: warpFirstTopKOccurence relies on active "
            "lanes (0..numTopk-1) having lower IDs than inactive lanes (numTopk..31)");

        if (decodeWarpIdx == numDecodeWarps) {
            // TMA load warp
            for (int tokenIdx = smId + numSms * groupIdx; tokenIdx < numCombinedTokens;
                 tokenIdx += numSms * numGroups) {
                if (laneId < numTopk) topkIdxByLane = static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + laneId));

                topkIdxByLane = warpFirstTopKOccurence(topkIdxByLane, numLocalExperts, laneId);

                for (int i = 0; i < numTopk; ++i) {
                    int topkIdxReg = __shfl_sync(0xffffffff, topkIdxByLane, i);
                    if (topkIdxReg < 0) continue;
                    if (not isRankActiveLocal<false>(activeRankMaskShared, topkIdxReg / numLocalExperts)) continue;

                    mbarrier_wait<true>(emptyBarriers[stageIdx], tmaPhase, stageIdx);
                    auto recvBufData = static_cast<uint8_t*>(recvBuf) + (tokenIdx * numTopk + i) * numBytesPerSlot;

                    if (elect_one_sync()) {
                        // Bridge the counted wait's generic view to the TMA async proxy.
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                        const int numTmaBytes = kHidden * kElemBytes;
                        tma_load_1d(tmaLdBuffers[stageIdx], recvBufData, fullBarriers[stageIdx], numTmaBytes);
                        mbarrier_arrive_and_expect_tx(fullBarriers[stageIdx], numTmaBytes);
                    }
                    __syncwarp();
                    stageIdx = (stageIdx + 1) % kNumStages;
                }
            }
        } else {
            // Reduction warps
            for (int tokenIdx = smId + numSms * groupIdx; tokenIdx < numCombinedTokens;
                 tokenIdx += numSms * numGroups) {
                if (laneId < numTopk) {
                    topkIdxByLane = static_cast<int>(__ldg(inTopkIdx + tokenIdx * numTopk + laneId));
                }
                __syncwarp();

                topkIdxByLane = warpFirstTopKOccurence(topkIdxByLane, numLocalExperts, laneId);

                combineReduceTokenLsa<kNumStages, kNumElemsPerInt4, kNumRecvUnrolls, kTokenDtype, false>(
                    tokenIdx, numTopk, laneId, decodeWarpIdx, kNumBF16PerWarpBytes, hiddenBf16Int4,
                    activeRankMaskShared, fullBarriers, emptyBarriers, tmaLdBuffers, tmaStBuffers, tmaPhase, stageIdx,
                    outData,
                    [&](int i) {
                        const int topkIdxReg = __shfl_sync(0xffffffff, topkIdxByLane, i);
                        return topkIdxReg < 0 ? -1 : topkIdxReg / numLocalExperts;
                    },
                    [](int) { return kCombineUnitWeight; });
            }
        }
    }
}

// CFT has its own phase flow; the STORE/LSA combine entry remains unchanged.
template <int kHidden, int kNumTopk, int kNumMaxUnrolls, typename TopkIdxT,
          ncclDataType_t kTokenDtype, typename WeightT, bool kCountedPayload = true>
__device__ __forceinline__ void combine_kernel_impl_cft_rm_lsa(const combine_kernel_args_t<WeightT>& p) {
    EP_DEVICE_ASSERT(p.numRanks > 0 && p.numRanks <= combine_smem::kMaxCftCombineRanks);
    constexpr int kElemBytes = kTokenDtype == ncclFloat32 ? 4 : 2;
    constexpr int kElemsPerInt4 = combine_smem::elements_per_int4(kElemBytes);
    constexpr int kSendUnrolls = combine_smem::send_unrolls(kHidden, kElemBytes);
    constexpr int kRecvUnrolls = combine_smem::recv_unrolls(kHidden, kElemBytes);
    EP_STATIC_ASSERT(kNumTopk > 0, "numTopk must be positive");
    EP_STATIC_ASSERT(kRecvUnrolls > 0, "hidden too wide: no LL combine receive group fits a CTA");
    EP_STATIC_ASSERT(kHidden % (combine_smem::kWarpSize * kRecvUnrolls * kElemsPerInt4) == 0,
                     "Partial tiles require universal combine");
    EP_STATIC_ASSERT(kSendUnrolls <= kNumMaxUnrolls && kRecvUnrolls <= kNumMaxUnrolls, "Invalid unrolls");
    EP_STATIC_ASSERT((kHidden / kElemsPerInt4) % kSendUnrolls == 0, "Invalid hidden");

    const int smId = __shfl_sync(0xffffffff, static_cast<int>(blockIdx.x), 0);
    const int numSms = __shfl_sync(0xffffffff, static_cast<int>(gridDim.x), 0);
    const int threadId = static_cast<int>(threadIdx.x);
    const int numThreads = __shfl_sync(0xffffffff, static_cast<int>(blockDim.x), 0);
    const int warpId = __shfl_sync(0xffffffff, threadId / 32, 0);
    const int laneId = get_lane_id();
    const int numLocalExperts = p.numExperts / p.numRanks;
    const int subWarpId = warpId % p.numWarpsPerGroup;
    const int responsibleExpertIdx = smId * p.numWarpGroups + warpId / p.numWarpsPerGroup;
    const auto* inTopkIdx = static_cast<const TopkIdxT*>(p.inTopkIdx);

    // The inbox, its byte counters and the byte targets of this combine are the parity copy of its LL epoch bank.
    // Every thread reads the epoch here, before the advance below, and every rank reads the same one for the same
    // combine, in a replay of a captured combine as well. CTA0 publishes the entry credit below, after clearing
    // both LL control banks, so the epoch selection does not (publishEntry false).
    const uint64_t epoch = selectLowLatencyEpoch(p.epochState, p.phases, smId, threadId, false);
    const cft_combine_args_t cft = cftCombineArgsOfBank(p.cft, static_cast<size_t>(epoch & 1U), p.numRanks);
    void* recvBuf = static_cast<uint8_t*>(cft.recvBase) + cft.dataBaseOff;
    extern __shared__ __align__(1024) uint8_t smemBuffer[];
    __shared__ uint32_t activeRankMaskShared[combine_smem::kCftActiveRankMaskWords];
    static_assert(sizeof(activeRankMaskShared) * 8 >= combine_smem::kMaxCftCombineRanks,
                  "CFT combine mask must cover every admitted rank");
    __shared__ ncclCftSmem cftTrackingSmem[32];
    // The rank-ready election flag lives in electLastCtaLsa; the model reserves it for both protocols.
    static_assert(sizeof(activeRankMaskShared) + sizeof(cftTrackingSmem) + sizeof(bool) ==
                      combine_smem::kCftRawStaticSmemBytes,
                  "CFT combine static shared buffers must match the host reservation model");

    bool isLastSenderCta = false;
    if (p.phases & LOW_LATENCY_SEND_PHASE) {
        if (smId == 0) {
            auto* base = static_cast<char*>(p.rdmaBuf) + p.recvFlagOff;
            for (int controlBank = 0; controlBank < 2; ++controlBank) {
                auto* control = reinterpret_cast<int*>(base + controlBank * p.signalSlotStride);
                for (int i = threadId; i < p.signalResetInts; i += numThreads) {
                    control[i] = 0;
                }
            }
            __syncthreads();
            publishLowLatencyEntry(p.epochState, epoch, threadId);
        }
        // Predecessor entry retires readers of the reused payload bank.
        // Other CTAs can send while CTA0 clears the separate LL controls:
        // every receiver still waits for all current entries before returning.
        for (int peer = threadId; peer < p.numRanks; peer += numThreads) {
            waitLowLatencyEntry(p.epochState, peer, epoch, p.timeoutCycles);
        }
        __syncthreads();
        combineSendTokensCft<kHidden, kNumTopk, kTokenDtype, kCountedPayload>(
            p, cft, recvBuf, smemBuffer, cftTrackingSmem, warpId, laneId, subWarpId,
            responsibleExpertIdx, numLocalExperts);
        if constexpr (!kCountedPayload) {
            // Join all issuing lanes after their report drains, per-lane
            // Fabric->Generic releases and self TMA publication. The last sender
            // acquires the census before publishing readiness for the whole rank.
            isLastSenderCta = electLastCtaLsa(warpId, numThreads / 32, laneId,
                p.combineSync, numSms, [&] {
                    publishCftPayloadReady(p.epochState, epoch, laneId);
                });
        }
    }
    if ((p.phases & LOW_LATENCY_RECV_PHASE) == 0) return;

    if constexpr (kCountedPayload) {
        waitForAllRanksFinishCft(threadId, numThreads, p.numCombinedTokens, kNumTopk,
            numLocalExperts, p.numRanks, p.currRank, kHidden * kElemBytes, inTopkIdx,
            cft, activeRankMaskShared, p.timeoutCycles, p.epochState, epoch);
        // The target-publication grid join converged every epoch snapshot.
        completeFullLowLatencyEpoch(p.epochState, p.phases, smId == 0, threadId);
    } else {
        waitForCftPayloadReady(threadId, numThreads, p.numRanks, activeRankMaskShared,
            p.timeoutCycles, p.epochState, epoch);
        // The sender census converged every epoch snapshot.
        completeFullLowLatencyEpoch(p.epochState, p.phases, isLastSenderCta, threadId);
    }
    // Each CTA acquired its payload and joined its receive threads; independent
    // output rows need no second grid-wide arrival barrier.
    combineRecvTokensCft<kHidden, kNumTopk, kTokenDtype>(
        inTopkIdx, recvBuf, p.outData, smemBuffer, activeRankMaskShared,
        smId, numSms, numThreads, warpId, laneId, p.numCombinedTokens, numLocalExperts);
    // Kernel completion retires all local readers before the next ordered
    // operation publishes an entry credit. Retire each issuer's output too.
    tma_store_wait_complete<0>();
}

} // namespace nccl_ep::ll
