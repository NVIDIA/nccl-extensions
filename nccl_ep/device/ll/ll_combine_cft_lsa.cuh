/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../ll_ep_adapter.cuh"
#include "../cft.cuh"
#include "ll_combine_lsa.cuh"

namespace nccl_ep::ll {

template <
    int kNumSendUnrolls,
    int kNumStages,
    int kNumPrefetch,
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
    int hiddenBf16Int4,
    TmaBuffersT tmaBuffers,
    FullBarriersT fullBarriers,
    uint32_t& tmaPhase,
    TmaLoadAndArriveT& tmaLoadAndArrive,
    int laneId,
    uint64_t timeoutCycles) {
    const int kNumIters = hiddenBf16Int4 / (32 * kNumSendUnrolls);
    constexpr int kNumTmaBytes = 32 * kNumSendUnrolls * sizeof(int4);

    // Prefetch
    if (laneId == 0) {
        tmaLoadAndArrive(0, srcDataInt4Ptr, kNumTmaBytes);
    }
    __syncwarp();

#pragma unroll
    for (int i = laneId * kNumSendUnrolls, iterIdx = 0; i < hiddenBf16Int4; i += 32 * kNumSendUnrolls, ++iterIdx) {
        // Load the next iteration
        const int& stageIdx = iterIdx % kNumStages;
        const int& nextStageIdx = (iterIdx + 1) % kNumStages;
        if (iterIdx + 1 < kNumIters and laneId == 0) {
            tma_store_wait<kNumStages - kNumPrefetch - 1>();
            const auto offsetInt4 = i + 32 * kNumSendUnrolls;
            tmaLoadAndArrive(nextStageIdx, srcDataInt4Ptr + offsetInt4, kNumTmaBytes);
        }
        __syncwarp();

        // Wait the current TMA arrival
        EP_STATIC_ASSERT(kNumStages < 32, "Too many stages");
        mbarrier_wait<true>(fullBarriers[stageIdx], tmaPhase, stageIdx);

        // BF16-family original values, unquantized, no LogFMT packing.
        if (laneId == 0) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
            if (dstRank == currRank) {
                tma_store_1d(tmaBuffers[stageIdx], selfDstPtr + i, kNumTmaBytes);
            } else {
                nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release,
                    nccl_ep::cft::ProxyType::Generic, nccl_ep::cft::ProxyType::Fabric,
                    nccl_ep::cft::FenceScope::Cta);
                fabric.putCounted(ncclCoopThread{}, cftArgs.peerLeIds[dstRank],
                    remoteDataOffset + static_cast<size_t>(i) * sizeof(int4),
                    remoteCounterOffset, tmaBuffers[stageIdx], kNumTmaBytes);
                fabric.submit(ncclCoopThread{});
                fabric.flushSmem(ncclCoopThread{});
                if (fabric.pendingTxCount >= (1u << 19)) {
                    if (!fabric.flush(ncclCoopThread{}, timeoutCycles)) trap();
                }
            }
#endif

        }
        __syncwarp();
    }

    // Flush all stores
    tma_store_wait<0>();
    __syncwarp();
}

// cftArgs and recvBuf address the parity copy of this combine (cftCombineArgsOfBank).
template <int kHidden, int kNumTopk, ncclDataType_t kTokenDtype, typename WeightT>
__device__ __forceinline__ void combineSendTokensCft(
    const combine_kernel_args_t<WeightT>& p, const cft_combine_args_t& cftArgs, void* recvBuf,
    uint8_t* smemBuffer, nccl_ep::cft::Smem* cftTrackingSmem,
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
        fabric.coop = ncclCoopThread{};
        fabric.smem = &cftTrackingSmem[warpId];
        fabric.txCount = 0;
        fabric.phaseParity = 0;
        fabric.pendingTxCount = 0;
        if (laneId == 0) fabric.init(ncclCoopThread{});
        __syncwarp();
#endif

        // Read # of tokens received from this rank and set it's source info
        const auto numRecvTokens = __shfl_sync(0xffffffff, __ldg(srcInfo + dstRank), 0);

        auto slotsPerToken = numTopk + 1; // token_id + topk_idx's
        // We have numRanks entries with per-rank count first, then the rest is (tokenId + numTopk) entries for each token
        const auto localSrcInfo = srcInfo + numRanks + dstRank * handleMaxTokens * slotsPerToken;

        // TMA stuffs
        constexpr int kNumTMABufferBytes = sizeof(int4) * kWarpSize * kNumSendUnrolls;
        constexpr int kNumStages = combine_smem::kNumStages;
        constexpr int kNumPrefetch = combine_smem::kNumTmaPrefetch;
        EP_STATIC_ASSERT(kNumStages == 3 and kNumPrefetch == 1, "Invalid stages");

        auto smemPtr =
            smemBuffer + warpId * (kNumStages * (kNumTMABufferBytes + combine_smem::kTmaBarrierAndPaddingBytes));
        uint32_t tmaPhase = 0;
        auto tmaBuffers = PatternVisitor([=](const int& i) {
            return reinterpret_cast<int4*>(
                smemPtr + i * (kNumTMABufferBytes + combine_smem::kTmaBarrierAndPaddingBytes));
        });
        auto fullBarriers = PatternVisitor([=](const int& i) {
            return reinterpret_cast<uint64_t*>(
                smemPtr + i * (kNumTMABufferBytes + combine_smem::kTmaBarrierAndPaddingBytes) + kNumTMABufferBytes);
        });
        EP_STATIC_ASSERT(kNumSendUnrolls * kNumStages <= 12, "TMA buffer size exceed limit");

        // Initialize m-barriers
        if (laneId < kNumStages) {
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

                processAndSendTokenCft<kNumSendUnrolls, kNumStages, kNumPrefetch>(
                    srcDataInt4Ptr,
                    selfDstPtr,
                    dstRank, currRank, cftRemoteDataOffset, cftRemoteCounterOffset, cftArgs, fabric,
                    hiddenBf16Int4,
                    tmaBuffers,
                    fullBarriers,
                    tmaPhase,
                    tmaLoadAndArrive,
                    laneId,
                    timeoutCycles);
            }
        }

#if NCCL_EP_CFT_DEVICE_SUPPORTED
        if (laneId == 0 && fabric.pendingTxCount != 0 &&
            !fabric.flush(ncclCoopThread{}, timeoutCycles)) {
            printf("Warning: NCCL EP CFT combine send timeout, rank %d, dst_rank %d\n", currRank, dstRank);
            trap();
        }
        __syncwarp();
#endif

        // Destroy m-barriers (per-warp, no cross-warp dependency -- each
        // warp owns its own m-barrier region via smemPtr's warpId offset
        // above, so no bar.sync is needed to gate this).
        if (laneId < kNumStages) {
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
        // Even a zero-payload rank must finish its control-bank clears
        // before a successor operation can publish into those banks.
        waitLowLatencyEntry(epochState, src, epoch + 1, timeoutCycles);
        if (src != currRank) {
            const ncclResult_t st = nccl_ep::cft::waitCounted(
                ncclCoopThread{}, cuda::memory_order_acquire, nccl_ep::cft::ProxyType::Generic,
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
          ncclDataType_t kTokenDtype, typename WeightT>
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
    __shared__ nccl_ep::cft::Smem cftTrackingSmem[32];
    static_assert(sizeof(activeRankMaskShared) + sizeof(cftTrackingSmem) == combine_smem::kCftRawStaticSmemBytes,
                  "CFT combine static shared buffers must match the host reservation model");

    if (p.phases & LOW_LATENCY_SEND_PHASE) {
        if (smId == 0) {
            auto* base = static_cast<char*>(p.rdmaBuf) + p.recvFlagOff;
            for (int controlBank = 0; controlBank < 2; ++controlBank) {
                auto* control = reinterpret_cast<int*>(base + controlBank * p.signalSlotStride);
                cleanNextRecvCntBufStrided(control, p.lsaSignalingCleanCount, threadId, numThreads);
            }
            __syncthreads();
            publishLowLatencyEntry(p.epochState, epoch, threadId);
        }
        // Before reusing bank n%2, every peer must have entered n-1,
        // hence retired the readers of n-2. The current local credit also
        // joins CTA0's clears before any sender can make its payload visible.
        if (threadId == 0) waitLowLatencyEntry(p.epochState, p.currRank, epoch + 1, p.timeoutCycles);
        for (int peer = threadId; peer < p.numRanks; peer += numThreads) {
            waitLowLatencyEntry(p.epochState, peer, epoch, p.timeoutCycles);
        }
        __syncthreads();
        combineSendTokensCft<kHidden, kNumTopk, kTokenDtype>(
            p, cft, recvBuf, smemBuffer, cftTrackingSmem, warpId, laneId, subWarpId,
            responsibleExpertIdx, numLocalExperts);
    }
    if ((p.phases & LOW_LATENCY_RECV_PHASE) == 0) return;

    waitForAllRanksFinishCft(
        threadId, numThreads, p.numCombinedTokens, kNumTopk, numLocalExperts, p.numRanks,
        p.currRank, kHidden * kElemBytes, inTopkIdx, cft, activeRankMaskShared, p.timeoutCycles,
        p.epochState, epoch);
    cg::this_grid().sync();
    completeFullLowLatencyEpoch(p.epochState, p.phases, smId == 0, threadId);
    combineRecvTokensCft<kHidden, kNumTopk, kTokenDtype>(
        inTopkIdx, recvBuf, p.outData, smemBuffer, activeRankMaskShared,
        smId, numSms, numThreads, warpId, laneId, p.numCombinedTokens, numLocalExperts);
    // Kernel completion retires all local readers before the next ordered
    // operation publishes an entry credit. Retire each issuer's output too.
    tma_store_wait_complete<0>();
}

} // namespace nccl_ep::ll
