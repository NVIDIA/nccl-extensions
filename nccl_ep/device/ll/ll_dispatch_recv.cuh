/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../device_primitives.cuh"
#include "../ll_ep_adapter.cuh"
#include "ll_common.cuh"
#include "ll_dispatch_recipe.cuh"
#include "ll_lsa_primitives.cuh"

// Receive stage shared by the LL dispatch kernels. Each kernel establishes readiness of a source
// rank in its own way; what follows (record the token, copy its staged payload) is common.

namespace nccl_ep {

namespace ll {

// What the shared receive does differently per kernel:
// kGeneral (ll_ep.cuh): forwarded scales copied by a lane loop.
// kLsa (ll_dispatch_lsa.cuh): forwarded scales by UNROLLED_WARP_COPY(1).
// kCftLsa (ll_dispatch_cft_lsa.cuh): 64-bit slot offsets, forwarded scales by UNROLLED_WARP_COPY(2).
enum class RecvFlavor { kGeneral, kLsa, kCftLsa };

// One source rank's received tokens in staging and the share of them the calling warp records:
// items firstItem, firstItem + itemStride, ... An item is a token for rank-major (below numTokens)
// and a (token, top-k) pair for expert-major (see recvExpertMajorTokens).
// split: all headers, then all payloads (NVLink stores). Otherwise each payload follows its header.
struct DispatchRecvSource {
    int srcRank;
    int numTokens;
    int firstItem;
    int itemStride;
    // Expert-major: item token t stands for token tokenBase + t * tokenStride, and the share
    // covers the tokens below numTokens of that form.
    int tokenBase = 0;
    int tokenStride = 1;
    int firstSlot; // compact layouts: output slot of token 0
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
    int groupTokenCapacity;
    int handleMaxTokens;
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

// Compact layouts: NCCL_EP_LAYOUT_FLAT and compact rank-major (see LlFlatPlacement).
// State (ll_flat_state_ints), 64-bit words: the kAtomic cursor, a spare, a count and a first row per rank.
struct DispatchFlatOutput {
    int* state;
    void* outTotal; // recv_total_counter or nullptr
    bool outTotalIs64;
    int* outFirstRows; // src_rank_offsets or nullptr
    uint64_t timeoutCycles;
    int* asyncErrorFlag;
    int currRank;
};

template <typename WeightT>
__device__ __forceinline__ DispatchFlatOutput flatOutputOf(const dispatch_kernel_args_t<WeightT>& args) {
    return DispatchFlatOutput{
        args.flatState, args.outRecvTotal, args.outRecvTotalIs64, args.outRecvRankOffsets, args.timeoutCycles,
        args.asyncErrorFlag, args.currRank};
}

__device__ __forceinline__ uint64_t* flatCursor(int* flatState) {
    return reinterpret_cast<uint64_t*>(flatState);
}

__device__ __forceinline__ uint64_t* flatCountWords(int* flatState) {
    return reinterpret_cast<uint64_t*>(flatState + kLlFlatHeaderInts);
}

__device__ __forceinline__ uint64_t* flatBaseWords(int* flatState, int numRanks) {
    return flatCountWords(flatState) + numRanks;
}

// The first row of srcRank's block, for the caller. Called by one thread per source rank.
__device__ __forceinline__ void storeFlatFirstRow(const DispatchFlatOutput& flat, int srcRank, int firstRow) {
    if (flat.outFirstRows != nullptr) {
        flat.outFirstRows[srcRank] = firstRow;
    }
}

__device__ __forceinline__ void storeFlatTotal(const DispatchFlatOutput& flat, int total) {
    if (flat.outTotal == nullptr) {
        return;
    }
    if (flat.outTotalIs64) {
        *static_cast<int64_t*>(flat.outTotal) = total;
    } else {
        *static_cast<int*>(flat.outTotal) = total;
    }
}

// A placement wait ran out or a block does not fit: the calling warp records no row of srcRank.
__device__ __forceinline__ void reportFlatTimeout(const DispatchFlatOutput& flat, int srcRank) {
    printf("Warning: NCCL EP timeout for the flat dispatch placement, rank %d, src_rank %d\n", flat.currRank, srcRank);
    if (flat.asyncErrorFlag != nullptr) {
        atomicExch_system(flat.asyncErrorFlag, 1);
    }
}

// Poll a word until it equals `want`, which is never 0. Returns `want`, or 0 after twice timeoutCycles: the word
// follows a count wait bounded by timeoutCycles, which it must outlast.
__device__ __forceinline__ int awaitFlatWord(const DispatchFlatOutput& flat, const int* word, int want) {
    const auto startTime = clock64();
    while (true) {
        const int value = ld_acquire_global(word);
        if (value == want) {
            return value;
        }
        if (static_cast<uint64_t>(clock64() - startTime) > 2 * flat.timeoutCycles) {
            return 0;
        }
    }
}

// kPrefix block order: firstRank's block leads (-1: none does), the others follow in rank order.
__device__ __forceinline__ bool flatBlockPrecedes(int rank, int srcRank, int firstRank) {
    if (srcRank == firstRank) {
        return false;
    }
    return rank == firstRank || rank < srcRank;
}

// The source rank whose block is last in that order; it stores the total.
__device__ __forceinline__ int flatLastBlockRank(int numRanks, int firstRank) {
    if (firstRank == numRanks - 1 && numRanks > 1) {
        return numRanks - 2;
    }
    return numRanks - 1;
}

// kAtomic: reserve numRows rows for one source rank, in arrival order, and return the block's first row. Exactly
// one thread per source calls it in a dispatch (a source without rows too); the call that completes numSources
// reservations stores the total. firstRow: rows ahead of every reserved block. The cursor (rows in the low half,
// sources in the high half) is zeroed once per dispatch, in the SEND phase.
__device__ __forceinline__ int reserveFlatBlock(
    const DispatchFlatOutput& flat, int numRows, int firstRow, int numSources) {
    constexpr uint64_t kOneSource = 1ull << 32;
    const uint64_t prev =
        atomic_add_relaxed_global(flatCursor(flat.state), kOneSource | static_cast<uint64_t>(numRows));
    const int base = firstRow + static_cast<int>(prev & 0xffffffffull);
    if (static_cast<int>(prev >> 32) + 1 == numSources) {
        storeFlatTotal(flat, base + numRows);
    }
    return base;
}

// A non-zero stamp that differs between consecutive dispatches of a group.
__device__ __forceinline__ int flatGenerationOf(unsigned int epoch) {
    return static_cast<int>(epoch | 0x80000000u);
}

// Kernels whose warps of one source span CTAs (LSA store and TMA, LSA-CFT) publish a source's count and first row
// in words that carry the dispatch's stamp in their high half. A reader polls with relaxed loads until the stamp
// is this dispatch's: the words need no clearing between dispatches and no ordering with anything else. The stamp
// repeats when the epoch restarts, so ncclEpGroupFinishResize zeroes them.
__device__ __forceinline__ uint64_t stampFlatValue(int generation, int value) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(generation)) << 32) | static_cast<uint32_t>(value);
}

// The value of a stamped word once it carries `generation`, or -1 after twice timeoutCycles (see awaitFlatWord).
__device__ __forceinline__ int awaitFlatValue(const DispatchFlatOutput& flat, const uint64_t* word, int generation) {
    const auto startTime = clock64();
    while (true) {
        const uint64_t value = ld_relaxed_gpu_global(word);
        if (static_cast<int>(value >> 32) == generation) {
            return static_cast<int>(value & 0xffffffffull);
        }
        if (static_cast<uint64_t>(clock64() - startTime) > 2 * flat.timeoutCycles) {
            return -1;
        }
    }
}

// One row count and one first row for srcRank in every warp that receives it; all 32 lanes call together.
// numRows: the lead warp's count on entry (it publishes it), the agreed count on return; 0 when a wait timed out
// or the block does not fit, and the warp then records nothing. localCount(rank): the CTA's own count where it can
// trust it, else negative (take the published one). firstRank: a source already placed from row 0, or -1.
// Returns the first row. The counts are read by all lanes at once: these loads are not cached.
template <LlFlatPlacement kFlat, typename LocalCountFn>
__device__ __forceinline__ int agreeFlatBlock(
    const DispatchFlatOutput& flat,
    int generation,
    int srcRank,
    int numRanks,
    int capacity,
    int firstRank,
    int laneId,
    bool isLead,
    LocalCountFn localCount,
    int& numRows) {
    uint64_t* const counts = flatCountWords(flat.state);
    const auto countOf = [&](int rank) {
        const int count = localCount(rank);
        if (count >= 0) {
            return count;
        }
        return awaitFlatValue(flat, counts + rank, generation);
    };
    if constexpr (kFlat == LlFlatPlacement::kAtomic) {
        if (isLead && laneId == 0) {
            int base = -1;
            if (srcRank == firstRank) {
                // Joins the cursor with no rows of its own.
                reserveFlatBlock(flat, 0, numRows, numRanks);
                base = 0;
            } else {
                int firstRows = 0;
                if (firstRank >= 0) {
                    firstRows = countOf(firstRank);
                }
                if (firstRows >= 0) {
                    base = reserveFlatBlock(flat, numRows, firstRows, numRanks);
                }
            }
            if (base >= 0) {
                st_relaxed_gpu_global(flatBaseWords(flat.state, numRanks) + srcRank, stampFlatValue(generation, base));
            }
            st_relaxed_gpu_global(counts + srcRank, stampFlatValue(generation, numRows));
        }
    }
    int own = 0;
    int before = 0;
    bool laneLate = false;
    for (int rank = laneId; rank < numRanks; rank += 32) {
        const bool isOwn = rank == srcRank;
        const bool isBefore = kFlat != LlFlatPlacement::kAtomic && flatBlockPrecedes(rank, srcRank, firstRank);
        if (isOwn || isBefore) {
            int count = numRows;
            if (!(isOwn && isLead)) {
                count = countOf(rank);
            }
            if (count < 0) {
                laneLate = true;
            } else if (isOwn) {
                own = count;
            } else {
                before += count;
            }
        }
    }
    int firstSlot = 0;
    if constexpr (kFlat == LlFlatPlacement::kAtomic) {
        // On another lane than the own count, so that the two loads overlap.
        const int baseLane = (srcRank + 1) % 32;
        if (laneId == baseLane) {
            firstSlot = awaitFlatValue(flat, flatBaseWords(flat.state, numRanks) + srcRank, generation);
        }
        firstSlot = __shfl_sync(0xffffffff, firstSlot, baseLane);
    } else {
        firstSlot = warp_reduce_sum(before);
    }
    const int agreed = warp_reduce_sum(own);
    if constexpr (kFlat != LlFlatPlacement::kAtomic) {
        // Only warps that cannot trust their own counts read it: published behind this warp's own loads.
        if (isLead && laneId == 31) {
            st_relaxed_gpu_global(counts + srcRank, stampFlatValue(generation, numRows));
        }
    }
    const bool late =
        __any_sync(0xffffffff, laneLate) || firstSlot < 0 || firstSlot + agreed > capacity;
    if (late) {
        if (laneId == 0) {
            reportFlatTimeout(flat, srcRank);
        }
        numRows = 0;
        return 0;
    }
    if constexpr (kFlat != LlFlatPlacement::kAtomic) {
        if (isLead && laneId == 0 && srcRank == flatLastBlockRank(numRanks, firstRank)) {
            storeFlatTotal(flat, firstSlot + agreed);
        }
    }
    if (isLead && laneId == 0) {
        storeFlatFirstRow(flat, srcRank, firstSlot);
    }
    numRows = agreed;
    return firstSlot;
}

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
template <ncclEpDispQuant_t kRecipe, bool kPlaced, typename WeightT>
__forceinline__ __device__ void recvRankMajorTokensCftLsa(
    const DispatchRecvSource& src,
    const DispatchRecvGeometry& geom,
    const DispatchRecvOutputs<WeightT>& out,
    int laneId) {
    const size_t hdrStride = src.split ? geom.hdrBytes : geom.msgBytes;
    const size_t hiddenInt4 = geom.hiddenInt4;
    const size_t scaleInt4 = geom.scaleBytes / sizeof(int4);
    for (int i = src.firstItem; i < src.numTokens; i += src.itemStride) {
        const int srcSlot = src.srcRank * geom.handleMaxTokens + i;
        int slot = srcSlot;
        if constexpr (kPlaced) {
            slot = src.firstSlot + i;
        }
        const auto* hdr = reinterpret_cast<const DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(
            src.base + static_cast<size_t>(i) * hdrStride);
        int* recvSrcInfo = out.srcInfo + geom.numRanks + static_cast<size_t>(srcSlot) * (geom.numTopk + 1);
        recordRankMajorRecvTokenMetadata(
            hdr, slot, geom.numTopk, geom.numLocalExperts, geom.currRank, geom.numAttnRanks, laneId, recvSrcInfo,
            out.topkIdx, out.topkWeights, out.topkIdxKind);
        const size_t payloadBytes = geom.msgBytes - geom.hdrBytes;
        const uint8_t* payloadSrc;
        if (src.split) {
            payloadSrc = src.base + static_cast<size_t>(geom.groupTokenCapacity) * geom.hdrBytes +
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
template <ncclEpDispQuant_t kRecipe, typename ScaleT, RecvFlavor kFlavor, bool kPlaced, typename WeightT>
__forceinline__ __device__ void recvRankMajorTokens(
    const DispatchRecvSource& src,
    const DispatchRecvGeometry& geom,
    const DispatchRecvOutputs<WeightT>& out,
    int laneId) {
    if constexpr (kFlavor == RecvFlavor::kCftLsa) {
        recvRankMajorTokensCftLsa<kRecipe, kPlaced>(src, geom, out, laneId);
        return;
    }
    const auto recvSrcInfoBase = out.srcInfo + geom.numRanks;
    for (int i = src.firstItem; i < src.numTokens; i += src.itemStride) {
        const auto recvHdrPtr = src.split ? (src.base + i * geom.hdrBytes) : (src.base + i * geom.msgBytes);
        const auto* hdr = reinterpret_cast<const DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(recvHdrPtr);
        const auto slotsPerToken = geom.numTopk + 1; // token id, then one entry per top-k
        int slot = src.srcRank * geom.handleMaxTokens + i;
        const auto recvSrcInfo = recvSrcInfoBase + static_cast<size_t>(slot) * slotsPerToken;
        if constexpr (kPlaced) {
            slot = src.firstSlot + i;
        }
        recordRankMajorRecvTokenMetadata(
            hdr, slot, geom.numTopk, geom.numLocalExperts, geom.currRank, geom.numAttnRanks, laneId, recvSrcInfo,
            out.topkIdx, out.topkWeights, out.topkIdxKind);
        if (src.copyData || src.copyScales) {
            copyRecvTokenData<kRecipe, ScaleT, kFlavor>(
                src.base, i, slot, static_cast<int4*>(out.data), static_cast<uint8_t*>(out.scales), geom.hiddenInt4,
                geom.hiddenBytes, geom.scaleBytes, geom.msgBytes, geom.hdrBytes, geom.groupTokenCapacity, laneId,
                src.split, src.copyData, src.copyScales);
        }
    }
}

// Zero the expert-major slot allocators (see recvExpertMajorTokens). Called from the send phase
// by thread `offset` of `stride` grid threads, before any receive of the same dispatch.
__forceinline__ __device__ void resetExpertMajorSlotCounts(
    int* expertCnt, int numLocalExperts, int offset, int stride) {
    for (int i = offset; i < numLocalExperts; i += stride) {
        expertCnt[i] = 0;
    }
}

// Expert-major receive of one source rank: every (token, top-k) pair of this warp's share that
// targets a local expert takes the next slot of that expert (expertCnt) and gets a copy of the
// staged payload. Pairs firstItem, firstItem + itemStride, ... below numTokens * numTopk;
// pair i is top-k entry i % numTopk of token i / numTopk. kHdrLayout is the wire header layout.
// Staging only: the payload is always copied. Called like recvRankMajorTokens; kFlavor selects the
// forwarded-scale copy of copyRecvTokenData.
template <ncclEpDispQuant_t kRecipe, typename ScaleT, ncclEpLayout_t kHdrLayout, RecvFlavor kFlavor, typename WeightT>
__forceinline__ __device__ void recvExpertMajorTokens(
    const DispatchRecvSource& src,
    const DispatchRecvGeometry& geom,
    const DispatchRecvOutputs<WeightT>& out,
    int* expertCnt,
    int laneId) {
    const auto recvSrcInfoBase = out.srcInfo + geom.numRanks;
    const auto globalExpertStartIdx = (geom.currRank - geom.numAttnRanks) * geom.numLocalExperts;
    const int numItemTokens = max(0, (src.numTokens - src.tokenBase + src.tokenStride - 1) / src.tokenStride);
    for (int i = src.firstItem; i < numItemTokens * geom.numTopk; i += src.itemStride) {
        int tokenIdx = src.tokenBase + (i / geom.numTopk) * src.tokenStride;
        int topkIdx = i % geom.numTopk;
        const auto recvHdrPtr =
            src.split ? (src.base + tokenIdx * geom.hdrBytes) : (src.base + tokenIdx * geom.msgBytes);
        const auto* hdr = reinterpret_cast<const DispatchHdr<kHdrLayout>*>(recvHdrPtr);
        // srcInfo record of the token: token id, then one output slot (or -1) per top-k entry.
        const auto slotsPerToken = geom.numTopk + 1;
        const auto recvSrcInfo = recvSrcInfoBase + (src.srcRank * geom.handleMaxTokens + tokenIdx) * slotsPerToken;
        const auto recvSrcTopkInfo = recvSrcInfo + 1;
        if (laneId == 0 && topkIdx == 0) {
            recvSrcInfo[0] = hdr->token_id;
        }
        int localExpertIdx = hdr->rtr[topkIdx].expert_id - globalExpertStartIdx;
        if (localExpertIdx < 0 || localExpertIdx >= geom.numLocalExperts) {
            if (laneId == 0) {
                recvSrcTopkInfo[topkIdx] = -1;
            }
            continue;
        }
        // First slot of the local expert in the output.
        int outDataOffset = localExpertIdx * geom.numRanks * geom.handleMaxTokens;
        const auto outDataInt4 = reinterpret_cast<int4*>(
            static_cast<uint8_t*>(out.data) + static_cast<size_t>(outDataOffset) * geom.hiddenBytes);
        auto* outScales = static_cast<uint8_t*>(out.scales);
        if (geom.scaleBytes != 0) {
            outScales += static_cast<size_t>(outDataOffset) * geom.scaleBytes;
        }
        int recvTokenBeginIdx = 0;
        if (laneId == 0) {
            recvTokenBeginIdx = atomicAdd(expertCnt + localExpertIdx, 1);
            EP_DEVICE_ASSERT(recvTokenBeginIdx < geom.numRanks * geom.handleMaxTokens);
            recvSrcTopkInfo[topkIdx] = outDataOffset + recvTokenBeginIdx;
        }
        recvTokenBeginIdx = __shfl_sync(0xFFFFFFFF, recvTokenBeginIdx, 0);
        copyRecvTokenData<kRecipe, ScaleT, kFlavor>(
            src.base, tokenIdx, recvTokenBeginIdx, outDataInt4, outScales, geom.hiddenInt4, geom.hiddenBytes,
            geom.scaleBytes, geom.msgBytes, geom.hdrBytes, geom.groupTokenCapacity, laneId, src.split,
            /*copyData=*/true, /*copyScales=*/true);
    }
}

} // namespace ll

} // namespace nccl_ep
