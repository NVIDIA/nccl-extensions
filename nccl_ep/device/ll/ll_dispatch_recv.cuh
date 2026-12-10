/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../device_primitives.cuh"
#include "ll_common.cuh"
#include "ll_dispatch_recipe.cuh"
#include "ll_lsa_primitives.cuh"

// Receive stage shared by the LL dispatch kernels. Each kernel establishes readiness of a source
// rank in its own way; what follows (record the token, copy its staged payload) is common.

namespace nccl_ep {

namespace ll {

// The receive code a kernel had of its own, which the shared receive reproduces for it:
// kGeneral (ll_ep.cuh): token record with the top-k entries before the first-local-entry ballot, forwarded scales
//   copied by a lane loop.
// kLsa (ll_dispatch_lsa.cuh): ballot first, forwarded scales by UNROLLED_WARP_COPY(1).
// kCftLsa (ll_dispatch_cft_lsa.cuh): ballot first, 64-bit slot offsets, forwarded scales by UNROLLED_WARP_COPY(2).
enum class RecvFlavor { kGeneral, kLsa, kCftLsa };

// One source rank's received tokens in staging and the share of them the calling warp records:
// tokens firstToken, firstToken + tokenStride, ... below numTokens.
// split: all headers, then all payloads (NVLink stores). Otherwise each payload follows its header.
struct DispatchRecvSource {
    int srcRank;
    int numTokens;
    int firstToken;
    int tokenStride;
    const uint8_t* base; // staging region of the source rank
    bool split;
    bool copyData;   // false: the token is already in the output
    bool copyScales; // false: the scales are already in the output, or the recipe has none
};

struct DispatchRecvGeometry {
    int numTopk;
    int numLocalExperts;
    int numRanks;
    int currRank;
    int numAttnRanks; // see recordRankMajorRecvTokenMetadata
    int maxTokensPerRank;
    int hiddenInt4;
    int hiddenBytes;
    int scaleBytes;
    size_t hdrBytes;
    size_t msgBytes; // header, data and scales of one staged token
};

template <typename WeightT>
struct DispatchRecvOutputs {
    int* srcInfo;
    int32_t* topkIdx;
    WeightT* topkWeights;
    void* data;
    void* scales;
    ncclEpExpertIdKind_t topkIdxKind;
};

// Copy the staged payload (data, then the recipe's scales) of token recvIdx of a source region into
// output slot tokenIdx. All 32 lanes of one warp call together. isNvlinkSrc: DispatchRecvSource::split.
template <ncclEpDispQuant_t kRecipe, typename ScaleT, RecvFlavor kFlavor>
__forceinline__ __device__ void copyRecvTokenData(
    const uint8_t* recvBufUint8,
    int recvIdx,
    int tokenIdx,
    int4* outDataInt4,
    uint8_t* outScales,
    int hiddenInt4,
    int hiddenBytes,
    int scaleBytes,
    int numBytesPerMsg,
    int dispatch_hdr_sz,
    int maxTokensPerRank,
    int laneId,
    bool isNvlinkSrc,
    bool copyData,
    bool copyScales) {
    const int payloadBytes = numBytesPerMsg - dispatch_hdr_sz;
    const uint8_t* recvPayloadPtr;
    if (isNvlinkSrc) {
        recvPayloadPtr = recvBufUint8 + maxTokensPerRank * dispatch_hdr_sz + recvIdx * payloadBytes;
    } else {
        recvPayloadPtr = recvBufUint8 + recvIdx * numBytesPerMsg + dispatch_hdr_sz;
    }

    const auto recvDataInt4 = reinterpret_cast<const int4*>(recvPayloadPtr);
    if (copyData) {
        // NOTES: only 2 load iterations for 7K hidden with 7 unrolls
        const auto outDataInt4Ptr = outDataInt4 + tokenIdx * hiddenInt4;
        UNROLLED_WARP_COPY(7, laneId, hiddenInt4, outDataInt4Ptr, recvDataInt4, ld_nc_global, st_na_global);
    }

    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
        if (!copyScales) {
            return;
        }
        // Forwarded scales are opaque 16-byte-aligned bytes.
        if constexpr (kFlavor == RecvFlavor::kLsa) {
            const int scaleInt4 = scaleBytes / static_cast<int>(sizeof(int4));
            const auto* recvScalesInt4 = reinterpret_cast<const int4*>(recvPayloadPtr + hiddenBytes);
            auto* outScalesInt4 = reinterpret_cast<int4*>(outScales + static_cast<size_t>(tokenIdx) * scaleBytes);
            UNROLLED_WARP_COPY(1, laneId, scaleInt4, outScalesInt4, recvScalesInt4, ld_nc_global, st_na_global);
        } else {
            const int scaleInt4 = scaleBytes / sizeof(int4);
            const auto recvScalesInt4 = reinterpret_cast<const int4*>(
                reinterpret_cast<const uint8_t*>(recvDataInt4) + hiddenBytes);
            auto outScalesInt4 = reinterpret_cast<int4*>(outScales + tokenIdx * scaleBytes);
            for (int scaleIdx = laneId; scaleIdx < scaleInt4; scaleIdx += 32) {
                st_na_global(outScalesInt4 + scaleIdx, ld_nc_global(recvScalesInt4 + scaleIdx));
            }
        }
    } else if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        if (!copyScales) {
            return;
        }
        using scale_t = typename DispatchRecipeDeviceTypes<kRecipe, ScaleT>::scale_t;
        const int numScales = scaleBytes / sizeof(scale_t);
        const auto recvScales = reinterpret_cast<const scale_t*>(
            reinterpret_cast<const uint8_t*>(recvDataInt4) + hiddenBytes);
        auto outScalesTyped = reinterpret_cast<scale_t*>(outScales) + tokenIdx * numScales;
        for (int scaleIdx = laneId; scaleIdx < numScales; scaleIdx += 32) {
            outScalesTyped[scaleIdx] = ld_nc_global(recvScales + scaleIdx);
        }
    }
}

// recvRankMajorTokens of the LSA-CFT kernel: 64-bit slot and token offsets.
template <ncclEpDispQuant_t kRecipe, typename WeightT>
__forceinline__ __device__ void recvRankMajorTokensCftLsa(
    const DispatchRecvSource& src,
    const DispatchRecvGeometry& geom,
    const DispatchRecvOutputs<WeightT>& out,
    int laneId) {
    const size_t hdrStride = src.split ? geom.hdrBytes : geom.msgBytes;
    const size_t hiddenInt4 = geom.hiddenInt4;
    const size_t scaleInt4 = geom.scaleBytes / sizeof(int4);
    for (int i = src.firstToken; i < src.numTokens; i += src.tokenStride) {
        const int slot = src.srcRank * geom.maxTokensPerRank + i;
        const auto* hdr = reinterpret_cast<const DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(
            src.base + static_cast<size_t>(i) * hdrStride);
        int* recvSrcInfo = out.srcInfo + geom.numRanks + static_cast<size_t>(slot) * (geom.numTopk + 1);
        recordRankMajorRecvTokenMetadata<true>(
            hdr, slot, geom.numTopk, geom.numLocalExperts, geom.currRank, geom.numAttnRanks, laneId, recvSrcInfo,
            out.topkIdx, out.topkWeights, out.topkIdxKind);
        const size_t payloadBytes = geom.msgBytes - geom.hdrBytes;
        const uint8_t* payloadSrc;
        if (src.split) {
            payloadSrc = src.base + static_cast<size_t>(geom.maxTokensPerRank) * geom.hdrBytes +
                static_cast<size_t>(i) * payloadBytes;
        } else {
            payloadSrc = src.base + static_cast<size_t>(i) * geom.msgBytes + geom.hdrBytes;
        }
        if (src.copyData) {
            const int4* from = reinterpret_cast<const int4*>(payloadSrc);
            int4* to = static_cast<int4*>(out.data) + static_cast<size_t>(slot) * hiddenInt4;
            UNROLLED_WARP_COPY(7, laneId, static_cast<int>(hiddenInt4), to, from, ld_nc_global, st_na_global);
        }
        if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
            if (src.copyScales) {
                const int4* from = reinterpret_cast<const int4*>(payloadSrc) + hiddenInt4;
                int4* to = static_cast<int4*>(out.scales) + static_cast<size_t>(slot) * scaleInt4;
                UNROLLED_WARP_COPY(2, laneId, static_cast<int>(scaleInt4), to, from, ld_nc_global, st_na_global);
            }
        }
    }
}

// Rank-major receive of one source rank: record every token of this warp's share and copy its
// staged payload. All 32 lanes of one warp call together, after the source is known to be ready.
// The wire layout is picked per token from the two constant strides: strides picked once per
// source stay in registers across the loop and push other values of the kernel to the stack.
template <ncclEpDispQuant_t kRecipe, typename ScaleT, RecvFlavor kFlavor, typename WeightT>
__forceinline__ __device__ void recvRankMajorTokens(
    const DispatchRecvSource& src,
    const DispatchRecvGeometry& geom,
    const DispatchRecvOutputs<WeightT>& out,
    int laneId) {
    if constexpr (kFlavor == RecvFlavor::kCftLsa) {
        recvRankMajorTokensCftLsa<kRecipe>(src, geom, out, laneId);
        return;
    }
    const auto recvSrcInfoBase = out.srcInfo + geom.numRanks;
    for (int i = src.firstToken; i < src.numTokens; i += src.tokenStride) {
        const auto recvHdrPtr = src.split ? (src.base + i * geom.hdrBytes) : (src.base + i * geom.msgBytes);
        const auto* hdr = reinterpret_cast<const DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(recvHdrPtr);
        const auto slotsPerToken = geom.numTopk + 1; // token id, then one entry per top-k
        const auto recvSrcInfo = recvSrcInfoBase + (src.srcRank * geom.maxTokensPerRank + i) * slotsPerToken;
        const int slot = src.srcRank * geom.maxTokensPerRank + i;
        recordRankMajorRecvTokenMetadata<kFlavor != RecvFlavor::kGeneral>(
            hdr, slot, geom.numTopk, geom.numLocalExperts, geom.currRank, geom.numAttnRanks, laneId, recvSrcInfo,
            out.topkIdx, out.topkWeights, out.topkIdxKind);
        if (src.copyData || src.copyScales) {
            copyRecvTokenData<kRecipe, ScaleT, kFlavor>(
                src.base, i, slot, static_cast<int4*>(out.data), static_cast<uint8_t*>(out.scales), geom.hiddenInt4,
                geom.hiddenBytes, geom.scaleBytes, geom.msgBytes, geom.hdrBytes, geom.maxTokensPerRank, laneId,
                src.split, src.copyData, src.copyScales);
        }
    }
}

} // namespace ll

} // namespace nccl_ep
