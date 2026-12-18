/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include "common.hpp"

namespace nccl_ep {
namespace device_api {
namespace ll {

// Kernel families stored in the device plan. Zero means no selected family.
enum class LlDispatchAlgo : int32_t {
    kNone = 0,
    kGeneral = 1,
    k2SidedRmLsa = 2,
    k2SidedRmLsaTma = 3,
    kCftRmLsa = 4,
    kHierarchical = 5 // direct or relay delivery is selected within this family
};

enum class LlCombineKernel : int32_t {
    kNone = 0,
    kGeneral = 1,
    k2SidedRmLsa = 2,
    k1SidedRmLsa = 3,
    kAutoRmLsa = 4, // runnable family that selects one-sided or two-sided combine per wave
    k2SidedLamportRmLsa = 5,
    kCftRm = 6
};

// CFT addresses are resolved for one dispatch parity; offsets are bytes.
struct cft_dispatch_args_t {
    const uint32_t* peerLeIds;
    void*           recvBase;
    uint64_t        bytesCntrBaseOff;
    uint64_t        parityOff;
    size_t          srcRankRegionBytes;
    uint64_t*       recvByteCounters;
    uint64_t*       cumulByteExpect;
    uint64_t        outputOffset;
    uint64_t        scaleOutputOffset;
    size_t          countedBytes; // compact wire header and all direct payload planes
    int             recvRowsPerWarp;
    int             countedPayload;
    int             recvLanesPerRank;
    int             mixedSources;
    int             countCta;
    int             destSplit;
    int             lamportHdr;
    int             skipStaleFill; // compact CFT: unused expert-ID rows are unspecified; readers use valid counts
    int             lamportRepoison;
    int             recvSlices;
    int             hdrVolatile;   // relaxed counter wait with volatile header loads; requires separate payload visibility
    uint32_t        expertRankReciprocal;
    uint64_t* recvTailState;
};

// Both parities have the same layout. The first four byte offsets are
// relative to the Dispatch inbox, the last to the local Dispatch targets.
struct CountedCombineOffsets {
    size_t data;
    size_t counters;
    size_t completion_markers;
    size_t completion_counters;
    size_t targets;
};

// Arguments owned by the device API, independent of host launch adapters.
template <typename WeightT>
struct dispatch_kernel_args_t {
    const void* inData;
    const void* inScalesBuf;
    const void* inTopkIdx;
    const WeightT* inTopkWeights;
    int* rankMask;
    int* asyncErrorFlag;
    void* outDataBuf;
    void* outScalesBuf;
    int* outSrcInfo;
    int* outDstInfo;
    int* outWant1Sided;
    int* outRecvRankCounter;
    int64_t* outLayout;
    int* outCnt;
    WeightT* outRecvTopkWeights;
    int32_t* outRecvTopkIdx;
    void* rdmaBuf;
    size_t sendOff;
    size_t recvOff;
    size_t recvCntOff;
    size_t totalTokenOff;
    int* rankSentCnt;
    int* rankArrivedCnt;
    int* rankDone;
    int lsaSignalingCleanCount;
    int* recvStats;
    int64_t* waitStats;
    LowLatencyEpochState* epochState;
    size_t payloadSlotStride;
    size_t signalSlotStride;
    int numTokens;
    int scalesPerToken;
    int scaleBytesPerToken;
    int maxTokensPerRank;
    int numExperts;
    int currRank;
    int numRanks;
    int numAttnRanks;
    int numWarpGroups;
    int numWarpsPerGroup;
    bool roundScale;
    int combineLsaThreshold;
    ncclEpExpertIdKind_t recvTopkIdxKind;
    int phases;
    ncclDevComm* devComm;
    const ncclWindow_t* windows;
    unsigned signalsBase;
    uint64_t timeoutCycles;
    nccl_ep::LamportEpochState* lamportState;
    ncclWindow_t recvDataWindow;
    size_t recvDataOffset;
    ncclWindow_t rcvScalesWin;
    size_t rcvScalesOffs;
};

template <typename WeightT>
struct combine_kernel_args_t {
    const void* inData;
    const float* inGlobalScales;
    const int* srcInfo;
    const int* dstInfo;
    ncclWindow_t inDataWindow;
    size_t inDataWindowOffset;
    const int64_t* layoutRange;
    const void* inTopkIdx;
    const WeightT* topkWeights;
    int* rankMask;
    int* asyncErrorFlag;
    void* outData;
    void* rdmaBuf;
    size_t sendOff;
    size_t recvOff;
    size_t recvFlagOff;
    LamportView lamport;
    size_t readDoneOffBase;
    int* combineSync;
    int* want1SidedBuf;
    int lsaSignalingCleanCount;
    int64_t* waitStats;
    LowLatencyEpochState* epochState;
    size_t payloadSlotStride;
    size_t signalSlotStride;
    int numCombinedTokens;
    int hidden;
    int maxTokensPerRank;
    int numExperts;
    int currRank;
    int numRanks;
    int numAttnRanks;
    int numWarpGroups;
    int numWarpsPerGroup;
    int phases;
    bool zeroCopy;
    ncclDevComm* devComm;
    const ncclWindow_t* windows;
    unsigned signalsBase;
    uint64_t timeoutCycles;
};

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
