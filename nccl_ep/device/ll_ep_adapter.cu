/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include "device/ll_ep_adapter.cuh"
#include "device/macros.cuh"
#include "common.hpp"
#include "jit/jit_runtime.hpp"
#include "jit/ll_dispatch_jit.cuh"
#include "jit/ll_combine_jit.cuh"
#include "jit/ll_clean_jit.cuh"
#include "quantization_recipe.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>

namespace nccl_ep {
namespace ll {

// Reuse the host/device sizing helper from common.hpp.
using ::nccl_ep::ceil_div;

bool ll_cft_zero_copy_supported(
    bool nvlinkOnly, ncclEpDispQuant_t recipe, ncclEpLayout_t layout,
    NcclEpDispatchLsaMode lsaMode, int hidden, ncclDataType_t tokenDtype, bool cftLsa) {
    return jit::ll_dispatch_cft_zero_copy_supported(
        nvlinkOnly, recipe, layout, lsaMode, hidden, tokenDtype, cftLsa);
}

bool ll_dispatch_launches_tma(
    bool nvlinkOnly, ncclEpDispQuant_t recipe, ncclEpLayout_t layout, NcclEpDispatchLsaMode lsaMode, int hidden,
    ncclDataType_t tokenDtype, int numAttnRanks, int scaleBytesPerToken, int numTopk, int maxDynamicSmem,
    int numRanks) {
    return jit::ll_dispatch_launch_algo(
               nvlinkOnly, recipe, layout, /*cftEnabled=*/false, lsaMode, hidden, tokenDtype, numAttnRanks,
               scaleBytesPerToken, numTopk, maxDynamicSmem, numRanks, /*cftLsa=*/true) ==
           jit::LlDispatchAlgo::k2SidedLsaTma;
}

namespace {

// NCCL_EP_DEBUG: say once that the ranks of this group can select the compact counted kernel.
void announce_compact_kernel(int currRank, int countedMaxTokens) {
    static std::atomic<bool> announced{false};
    if (!announced.exchange(true)) {
        std::fprintf(stderr, "[nccl_ep][ll_cft] rank %d: compact counted kernel enabled for sources with <= %d tokens "
                             "(also subject to the send-volume bound)\n",
                     currRank, countedMaxTokens);
    }
}

// NCCL_EP_DEBUG: the decision on Lamport headers (ll_lsa_cft_lamport_off_reason), whenever it changes.
void announce_lamport_hdr(int currRank, const char* offReason, int handleMaxTokens, int numRanks, int maxRecvCtas) {
    static std::atomic<const char*> announced{""};
    if (announced.exchange(offReason) == offReason) {
        return;
    }
    if (offReason != nullptr) {
        std::fprintf(stderr, "[nccl_ep][ll_cft] rank %d: Lamport header arrival off: %s (token bound %d)\n", currRank,
                     offReason, handleMaxTokens);
        return;
    }
    const int gridBound = ll_lsa_cft_lamport_grid_bound(handleMaxTokens, numRanks, maxRecvCtas);
    std::fprintf(stderr,
                 "[nccl_ep][ll_cft] rank %d: Lamport header arrival on (token bound %d, grid of at most %d blocks)\n",
                 currRank, handleMaxTokens, gridBound);
}

template <typename WeightT>
ncclResult_t cft_dispatch_smem_bytes(
    const DispatchParams<WeightT>& params, ncclEpDispQuant_t recipe, bool lsaCft, bool countedPayload,
    int numSms, int* smemBytes) {
    // Match the device's two-slot stage, peer IDs and destination scratch.
    const size_t wireHdrBytes = get_dispatch_hdr_sz(params.numTopk, params.layout);
    const int tileHdrBytes = static_cast<int>(lsaCft && countedPayload
        ? ll_lsa_cft_counted_tile_header_bytes(params.numTopk)
        : align<size_t>(wireHdrBytes, 128));
    if (lsaCft && countedPayload &&
        (tileHdrBytes == 0 || tileHdrBytes <
            ll_lsa_cft_counted_wire_header_bytes(params.numTopk) + 16 +
                params.numTopk * static_cast<int>(sizeof(int)) +
                2 * static_cast<int>(sizeof(int)))) {
        std::fprintf(stderr, "ncclEpDispatch: LL CFT compact counted kernel has no tile header for top-k %d\n",
                     params.numTopk);
        return ncclInvalidArgument;
    }
    // FWD hidden is already a physical packed-wire width. In particular,
    // token_row_bytes would halve fp4x2 a second time and underallocate staging.
    const size_t tokenBytes = jit::ll_dispatch_tma_input_bytes(params.tokenDtype, params.hidden);
    // QUANT_FWD carries an opaque scale row of scaleBytesPerToken bytes.
    const size_t scaleBytes = recipe == NCCL_EP_DISP_QUANT_FWD
        ? static_cast<size_t>(params.scaleBytesPerToken)
        : 0;
    const size_t payloadBytes = tokenBytes + scaleBytes;
    // The general kernel reserves two bytes per hidden element; the LSA
    // kernel stages the exact payload row.
    const size_t stagedBytes = lsaCft
        ? payloadBytes
        : static_cast<size_t>(params.hidden) * kCftElementBytes;
    const size_t tileBytes = stagedBytes + static_cast<size_t>(tileHdrBytes);
    const int ringDepth = lsaCft && countedPayload ? 1 : 2;
    if (tileBytes > static_cast<size_t>(INT_MAX) / ringDepth) {
        std::fprintf(stderr, "ncclEpDispatch: LL CFT staging tile of %zu bytes is too large\n", tileBytes);
        return ncclInvalidArgument;
    }
    int bytes = static_cast<int>(ringDepth * tileBytes);
    if (lsaCft && countedPayload) {
        // One counted CTA owns exactly one live token. Its only routing
        // workspace is a top-k list of packed (rank, slot) words.  The compact
        // tile's existing 2*top-k-word header padding holds that list together
        // with transport/control state, so it needs no second allocation.
        if (!ll_lsa_cft_inline_counted_shape(params.numTopk)) {
            std::fprintf(stderr, "ncclEpDispatch: LL CFT compact counted kernel does not take top-k %d\n",
                         params.numTopk);
            return ncclInvalidArgument;
        }
        // The count CTA keeps a counter and a peer pointer per rank where
        // the token CTAs stage their token; on a large team those can be
        // the larger of the two.
        bytes = ll_lsa_cft_compact_smem_bytes(bytes, params.numRanks);
    } else {
        bytes += static_cast<int>(align<size_t>(params.numRanks * sizeof(uint32_t), 16));
        bytes += kCftDestScratchBytes;
    }
    if (lsaCft) {
        // SEND routing scratch is indexed only by the tokens of this call, so
        // the per-CTA workspace follows the call's token count; receive
        // addressing keeps the maxTokensPerRank stride.
        const int tokensPerCta = ll_lsa_cft_tokens_per_cta(params.numTokens, numSms);
        if (tokensPerCta > kLlLsaCftMaxTokensPerCta || params.maxTokensPerRank >= (1 << kLlLsaCftCtaShift) ||
            (!countedPayload && 2 * numSms >= (1 << kLlLsaCftArrivalBits)) ||
            params.numRanks > kLlLsaCftMaxRanks) {
            std::fprintf(stderr,
                         "ncclEpDispatch: LL LSA-CFT limits exceeded (tokens/CTA %d > %d, max tokens %d, SMs %d, "
                         "ranks %d of at most %d); use staged output with NCCL_EP_LL_CFT_LSA=0\n",
                         tokensPerCta, kLlLsaCftMaxTokensPerCta, params.maxTokensPerRank, numSms, params.numRanks,
                         kLlLsaCftMaxRanks);
            return ncclInvalidArgument;
        }
        if (!countedPayload) {
            bytes += ll_lsa_cft_list_bytes(params.numTokens, numSms, params.numTopk);
        }
        bytes = static_cast<int>(align<size_t>(bytes, 16));
        // Compact counted rounds put each token's header alongside its payload
        // in the same submit.  A per-CTA header batch is useful only for the
        // large uncounted path, where helper warps build it concurrently.
        if (!countedPayload) {
            bytes += ll_lsa_cft_hdr_batch_bytes(
                params.numTokens, numSms, params.numTopk,
                static_cast<int>(get_dispatch_hdr_sz(params.numTopk, params.layout)));
        }
    }
    // The LSA-CFT kernel also has static shared memory: per-destination
    // routing state sized by its JIT rank template (LsaCftSmem) plus fixed
    // state, padded to the alignment of the dynamic array. The driver requires
    // static plus dynamic shared memory to fit the opt-in limit, so the
    // feasibility check includes the whole footprint; at EP512 the routing
    // state alone is 10 KB (one mask word) or 38 KB (eight words).
    const int staticBytes = lsaCft && !countedPayload
        ? ll_lsa_cft_static_smem_bytes(
              params.numRanks,
              ll_lsa_cft_mask_words(ll_lsa_cft_tokens_per_cta(params.numTokens, numSms)))
        : 0;
    if (bytes + staticBytes > params.maxDynamicSmem) {
        std::fprintf(stderr,
                     "ncclEpDispatch: LL CFT requires %d bytes of shared memory (%d dynamic + %d static for "
                     "%d ranks), device limit is %d bytes\n",
                     bytes + staticBytes, bytes, staticBytes, params.numRanks, params.maxDynamicSmem);
        return ncclInvalidArgument;
    }
    *smemBytes = bytes;
    return ncclSuccess;
}

// Launch geometry call_dispatch resolved before the LSA-CFT kernel choice.
struct LlDispatchGeometry {
    int numSms;
    int numWarpGroups;
    int numWarpsPerGroup;
    bool stageQuant;
    bool cftActive;
    bool lsaCftActive;
    bool compactSelectable;  // ll_lsa_cft_compact_selectable for the group
    // ll_lsa_cft_lamport_off_reason found nothing against Lamport headers: every rank runs the compact counted
    // kernel, sized for the handle's token bound.
    bool lamportHdr;
    int lamportRecvCtas;  // ll_lsa_cft_lamport_recv_ctas_bound, with lamportHdr
};

// Chooses between the compact counted and the general LSA-CFT kernel for
// this source (with Lamport headers: the compact counted kernel on every
// rank), completes the launch geometry and launches. allowCompact is
// false for the second attempt of a call whose compact grid did not fit the
// device (*compactNotResident, nothing launched).
template <typename WeightT>
ncclResult_t launch_dispatch(
    const DispatchParams<WeightT>& params, ncclEpDispQuant_t recipe, const DispatchKernelSpec& kernel_spec,
    dispatch_kernel_args_t<WeightT> args, const LlDispatchGeometry& geometry,
    bool allowCompact, bool* compactNotResident, cudaStream_t stream, bool nucs) {
    const LlCftDispatchSettings& settings = params.cftSettings;
    int numSms = geometry.numSms;
    int numWarpGroups = geometry.numWarpGroups;
    int numWarpsPerGroup = geometry.numWarpsPerGroup;
    int numWarps = numWarpGroups * numWarpsPerGroup;
    if (geometry.lsaCftActive) {
        // This source's choice: the compact counted kernel within the token
        // threshold and the volume bound, the general kernel otherwise.
        const size_t payloadBytes =
            jit::ll_dispatch_tma_input_bytes(params.tokenDtype, params.hidden) +
            (recipe == NCCL_EP_DISP_QUANT_FWD ? static_cast<size_t>(params.scaleBytesPerToken) : 0);
        const bool useCompact = geometry.lamportHdr ||
            ll_lsa_cft_use_compact_kernel(
                geometry.compactSelectable, params.numTokens, params.numTopk, params.numRanks,
                settings.countedMaxTokens, static_cast<long long>(payloadBytes), settings.countedMaxBytes);
        // Lamport headers: the launch is sized for the handle's token bound, so every rank and every call of the
        // handle has the same grid, and the token CTAs beyond this call's tokens are idle.
        const int gridTokens = geometry.lamportHdr ? args.handleMaxTokens : params.numTokens;
        LlCftCompactLaunch compact{};
        if (allowCompact && useCompact) {
            // The count CTA, one CTA per local token and destination split
            // part, receive-only CTAs up to a requested floor, and the
            // fill-only CTAs. The grid follows the batch, not the dispatch
            // SM budget, and may have more blocks than the device has SMs;
            // only the floor is bounded by an explicitly set budget.
            const bool rankOwnsExperts = params.numAttnRanks == 0 || params.currRank >= params.numAttnRanks;
            compact = ll_lsa_cft_compact_launch(
                gridTokens, params.numTopk, params.numRanks, args.handleMaxTokens,
                params.phases == (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE),
                settings.countCta, settings.destSplit, settings.tailFillCtas,
                params.cftUnusedTopkRowsFill != nullptr && rankOwnsExperts && params.outRecvTopkIdx != nullptr,
                settings.minCtas, params.explicitDispatchSms);
        }
        if (compact.compact) {
            // Lamport headers: the kernel receives in its own CTAs behind the grid (launch_ll_dispatch adds them),
            // so the launch has neither receive-only nor fill-only CTAs; the receive groups are spread over the
            // token CTAs as without a floor.
            const bool lamportHdr = geometry.lamportHdr;
            if (lamportHdr) {
                compact.recvOnlyCtas = 0;
                compact.tailFillCtas = 0;
                compact.numWarpGroups =
                    ll_lsa_cft_lamport_warp_groups(params.numRanks, compact.tokenCtas, geometry.lamportRecvCtas);
                compact.numWarpsPerGroup = ll_lsa_cft_compact_warps_per_group(compact.numWarpGroups);
                compact.numWarps = compact.numWarpGroups * compact.numWarpsPerGroup;
            }
            args.cft.countedPayload = 1;
            args.cft.countCta = compact.countCta ? 1 : 0;
            args.cft.destSplit = compact.destSplit;
            args.cft.recvOnlyCtas = compact.recvOnlyCtas;
            args.cft.tailFillCtas = compact.tailFillCtas;
            args.cft.lamportHdr = lamportHdr ? 1 : 0;
            args.cft.recvSlices = lamportHdr
                ? ll_lsa_cft_recv_slices(
                      gridTokens, params.numRanks, compact.numWarpGroups,
                      compact.numWarpsPerGroup * ll_lsa_cft_select_recv_rows_per_warp(
                          true, true, params.numTopk, ll_lsa_cft_default_recv_rows_per_warp(gridTokens)),
                      geometry.lamportRecvCtas)
                : 1;
            // One receive lane per source rank, packed into the warp groups
            // of the CTAs that receive.
            args.cft.recvLanesPerRank = 1;
            numSms = compact.tokenCtas;
            numWarpGroups = compact.numWarpGroups;
            numWarpsPerGroup = compact.numWarpsPerGroup;
        } else {
            // The expert mapping needs only ceil(E / groups) CTAs, but large
            // dispatches, forwarded or unquantized, are dominated by payload
            // movement. Let the remaining requested SMs share token sends and
            // receive-buffer copies; their expert groups are naturally out of
            // range and do no metadata work. Small rounds retain the compact
            // expert-derived launch.
            if (params.numTokens >= 4096) {
                numSms = std::max(numSms, params.numDeviceSms);
            }
            numWarpsPerGroup = ll_lsa_cft_choose_warps_per_group(
                numWarpsPerGroup, params.maxTokensPerRank, params.numExperts / params.numRanks);
        }
        numWarps = numWarpGroups * numWarpsPerGroup;
        args.numWarpGroups = numWarpGroups;
        args.numWarpsPerGroup = numWarpsPerGroup;
    }

    // The routing mask is indexed only by the tokens assigned to this CTA, so
    // its width follows the tokens per CTA of this call: 1, 2, 4 or 8 words.
    const int cftMaskWords = geometry.lsaCftActive
        ? ll_lsa_cft_mask_words(ll_lsa_cft_tokens_per_cta(params.numTokens, numSms))
        : 0;

    int cft_smem_bytes = 0;
    if (geometry.cftActive) {
        const ncclResult_t r = cft_dispatch_smem_bytes(
            params, recipe, geometry.lsaCftActive, args.cft.countedPayload != 0, numSms, &cft_smem_bytes);
        if (r != ncclSuccess) {
            return r;
        }
    }

    return jit::launch_ll_dispatch(
        params.hidden,
        params.deviceSm,
        params.layout,
        params.nvlinkOnly,
        params.topkIdxIsInt64,
        kernel_spec,
        params.tokenDtype,
        recipe,
        params.numTopk,
        numSms,
        numWarps,
        geometry.stageQuant,
        cft_smem_bytes,
        params.lsaMode,
        params.tmaQuantWarps,
        params.maxDynamicSmem,
        params.recordDstInfo,
        geometry.cftActive && params.cftZeroCopy,
        args,
        stream,
        nucs,
        params.dstInfoDisqualifiedOut,
        cftMaskWords,
        params.selectedAlgoOut,
        params.flatPlacement,
        params.flatKernelDefault,
        params.flatPlacementOut,
        params.pdl,
        params.cftLaunchOut,
        compactNotResident,
        settings.lsa,
        params.resolvedCftOut);
}

}  // namespace

// ============================================================================
// LL dispatch wrapper
//
//   - validates the workspace + numTopk/numExperts/numDeviceSms constraints
//   - chooses (numSms, numWarps) from the per-rank expert count
//   - packs the params + per-call flags into dispatch_kernel_args_t
//   - hands off to launch_ll_dispatch(), which JIT-compiles the kernel
//     specialised for (recipe, hidden, layout, nvlinkOnly)
// ============================================================================
template <typename WeightT>
ncclResult_t call_dispatch(
    const DispatchParams<WeightT>& params,
    ncclEpDispQuant_t recipe,
    cudaStream_t stream,
    bool nucs) {
    if (params.cftZeroCopy &&
        (params.cftPeerLeIds == nullptr || !ll_cft_zero_copy_supported(
            params.nvlinkOnly, recipe, params.layout, params.lsaMode, params.hidden, params.tokenDtype,
            params.cftSettings.lsa))) {
        std::fprintf(stderr, "ncclEpDispatch: CFT zero-copy requires the LSA dispatch kernel\n");
        return ncclInvalidUsage;
    }
    if (params.numTopk <= 0 || params.numTopk > MAX_NUM_TOPK) {
        std::fprintf(stderr, "ncclEpDispatch: LL top-k %d is outside [1, %d]\n", params.numTopk, MAX_NUM_TOPK);
        return ncclInvalidArgument;
    }
    int numWarpGroups = ceil_div(params.numExperts, params.numDeviceSms);
    int numWarpsPerGroup = combine_smem::kWarpSize / numWarpGroups;
    // Expert-major stages on the LSA kernels only; the general kernel keeps its geometry for that layout.
    const bool stageQuantLayout = params.layout == NCCL_EP_LAYOUT_RANK_MAJOR ||
        (params.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR &&
         jit::ll_dispatch_launch_algo(
             params.nvlinkOnly, recipe, params.layout, /*cftEnabled=*/false, params.lsaMode, params.hidden,
             params.tokenDtype, params.numAttnRanks, params.scaleBytesPerToken, params.numTopk,
             params.maxDynamicSmem, params.numRanks, params.cftSettings.lsa) != jit::LlDispatchAlgo::kDefault);
    const bool stageQuant = params.nvlinkOnly && stageQuantLayout &&
        recipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4 &&
        ll_dispatch_stage_quant(params.hidden, params.maxDynamicSmem);
    if (stageQuant) {
        // Shared quantization needs fewer forwarding warps than the direct
        // per-peer path. Keep at least two receive warps per expert group and
        // enough forwarding warps for every top-k slot plus the control warp.
        const int compactWarpsPerGroup = kLlDsFp8CompactWarps / numWarpGroups;
        if (compactWarpsPerGroup >= 2 &&
            compactWarpsPerGroup * numWarpGroups >= params.numTopk + kLlDispatchControlWarps) {
            numWarpsPerGroup = compactWarpsPerGroup;
        }
    }
    if (numWarpGroups <= 0 || numWarpsPerGroup <= 0) {
        return ncclInvalidUsage;
    }

    int numWarps = numWarpGroups * numWarpsPerGroup;
    // One warp group per expert sets the receive grid; sends share that grid.
    // Widening it may displace overlapped model work, so benchmark with that
    // work present before changing the grid.
    int numSms = llGeneralGridCtas(params.numExperts, params.numDeviceSms);
    if (params.numTopk + kLlDispatchControlWarps > numWarps) {
        std::fprintf(stderr, "ncclEpDispatch: LL top-k %d needs %d forwarding/control warps, geometry provides %d\n",
                     params.numTopk, params.numTopk + kLlDispatchControlWarps, numWarps);
        return ncclInvalidUsage;
    }

    dispatch_kernel_args_t<WeightT> args{};
    args.hier = params.hier;
    args.inData = params.inData;
    args.inScalesBuf = params.inScalesBuf;
    args.inTopkIdx = params.inTopkIdx;
    args.inTopkWeights = params.inTopkWeights;
    args.rankMask = params.rankMask;
    args.asyncErrorFlag = params.asyncErrorFlag;
    args.outDataBuf = params.outDataBuf;
    args.outScalesBuf = params.outScalesBuf;
    args.outSrcInfo = params.outSrcInfo;
    args.outDstInfo = params.outDstInfo;
    args.outWant1Sided = params.outWant1Sided;
    args.outRecvRankCounter = params.outRecvRankCounter;
    args.outLayout = params.outLayout;
    args.outCnt = params.outCnt;
    args.outRecvTopkWeights = params.outRecvTopkWeights;
    args.outRecvTopkIdx = params.outRecvTopkIdx;
    args.rdmaBuf = params.rdmaBuf;
    args.sendOff = params.sendOff;
    args.recvOff = params.recvOff;
    args.recvCntOff = params.recvCntOff;
    args.totalTokenOff = params.totalTokenOff;
    args.rankSentCnt = params.rankSentCnt;
    args.rankArrivedCnt = params.rankArrivedCnt;
    args.rankDone = params.rankDone;
    args.recvStats = params.recvStats;
    args.waitStats = params.waitStats;
    args.epochState = params.epochState;
    args.payloadSlotStride = params.payloadSlotStride;
    args.signalSlotStride = params.signalSlotStride;
    args.numTokens = params.numTokens;
    args.scalesPerToken = params.scalesPerToken;
    args.scaleBytesPerToken = params.scaleBytesPerToken;
    args.groupTokenCapacity = params.maxTokensPerRank;
    args.handleMaxTokens = params.recvTokensPerRank > 0 ? params.recvTokensPerRank : params.maxTokensPerRank;
    args.numExperts = params.numExperts;
    args.currRank = params.currRank;
    args.numRanks = params.numRanks;
    args.numAttnRanks = params.numAttnRanks;
    args.numWarpGroups = numWarpGroups;
    args.numWarpsPerGroup = numWarpsPerGroup;
    args.roundScale = params.roundScale;
    args.combineLsaThreshold = params.combineLsaThreshold;
    args.recvTopkIdxKind = params.recvTopkIdxKind;
    args.phases = params.phases;
    args.devComm = params.devComm;
    args.windows = params.windows;
    args.signalsBase = params.signalsBase;
    args.timeoutCycles = params.timeoutCycles;
    args.recvDataWindow = params.recvDataWindow;
    args.recvDataOffset = params.recvDataOffset;
    args.rcvScalesWin = params.rcvScalesWin;
    args.rcvScalesOffs = params.rcvScalesOffs;
    args.flatState = params.flatState;
    args.outRecvTotal = params.outRecvTotal;
    args.outRecvTotalIs64 = params.outRecvTotalIs64;
    args.outRecvRankOffsets = params.outRecvRankOffsets;
    // Group-selected Hierarchical precedes ordinary CFT/LSA kernel selection.
    if (params.hier.buffer != nullptr) {
        return jit::launch_ll_hier_dispatch(params, args, recipe, stream, nucs);
    }
    args.cft.peerLeIds          = params.cftPeerLeIds;
    args.cft.recvBase           = params.cftRecvBase;
    args.cft.bytesCntrBaseOff   = params.cftBytesCntrBaseOff;
    args.cft.parityOff          = params.cftParityOff;
    args.cft.parityStride       = params.cftParityStride;
    args.cft.hdrRegionOff       = params.cftParityOff;
    args.cft.srcRankRegionBytes = params.cftSrcRankRegionBytes;
    args.cft.recvByteCounters   = params.cftRecvByteCounters;
    args.cft.cumulByteExpect    = params.cftCumulByteExpect;
    args.cft.outputOffset       = params.cftOutputOffset;
    args.cft.scaleOutputOffset  = params.cftScaleOutputOffset;
    args.cft.countedPayload = 0;
    args.cft.unusedTopkRowsFill = params.cftUnusedTopkRowsFill;
    args.cft.recvLanesPerRank = params.numExperts / params.numRanks;
    args.cft.countCta = 0;
    args.cft.destSplit = 1;
    args.cft.recvOnlyCtas = 0;
    args.cft.tailFillCtas = 0;
    args.cft.expectedReturnRows = params.cftExpectedReturnRows;
    args.cft.returnRowsState = params.cftReturnRowsState;
    args.cft.returnRowsOwner = params.cftReturnRowsOwner;
    args.cft.lamportHdr = 0;
    args.cft.recvSlices = 1;

    DispatchKernelSpec kernel_spec;
    ncclResult_t r = resolveDispatchKernelSpec(
        recipe, params.tokenDtype, params.scaleDtype, &kernel_spec);
    if (r != ncclSuccess) {
        return r;
    }

    // Forwarded scales take CFT only on the LSA kernel, with token and scale
    // rows of a multiple of 16 bytes; everything else keeps the STORE path.
    // The selection must see the AFD split exactly as launch_ll_dispatch does.
    const auto cft_algo = jit::ll_dispatch_select_algo(
        params.nvlinkOnly, recipe, params.layout, /*cftEnabled=*/true, params.lsaMode,
        params.hidden, params.tokenDtype, params.numAttnRanks, params.cftSettings.lsa);
    const bool cft_forwarded = jit::ll_dispatch_cft_forward_supported(
        recipe, params.tokenDtype, params.hidden,
        params.scaleBytesPerToken > 0 ? static_cast<size_t>(params.scaleBytesPerToken) : 0,
        cft_algo);

    // Select the CFT JIT variant only for supported dispatch configurations.
    // QUANT_FWD reaches a CFT kernel only for the forwarded wire geometries admitted above
    // (cft_forwarded); every other forwarded-scales dispatch takes the non-CFT LSA (TMA/SIMT) kernels.
    const bool cft_active = (params.cftPeerLeIds != nullptr) &&
                            (recipe == NCCL_EP_DISP_QUANT_NONE || cft_forwarded) &&
                            (params.cftZeroCopy ||
                             (params.recvDataWindow == ncclWindow_t{} &&
                              params.rcvScalesWin == ncclWindow_t{})) &&
                            (params.rankMask == nullptr) &&
                            (params.tokenDtype != ncclFloat32);

    const bool lsa_cft_active = cft_active && cft_algo == jit::LlDispatchAlgo::kCftRmLsa;
    if (args.groupTokenCapacity <= 0 || args.numTokens < 0 || args.numTokens > args.groupTokenCapacity) {
        std::fprintf(stderr, "ncclEpDispatch: invalid LL capacity or source token count\n");
        return ncclInvalidArgument;
    }
    // Group-level: independent of this rank's token count, so every rank of
    // the dispatch reaches the same answer.
    const bool compactGroupShape = lsa_cft_active && ll_lsa_cft_compact_shape(
        params.numTopk, params.numExperts, params.numRanks, params.deviceSm, params.deviceSmCount);
    // Whether a rank of this group can select the compact counted kernel at
    // all, and whether its kernels are built for sources of either form
    // (NCCL_EP_LL_CFT_MIXED_SOURCES; unset: unless every rank always runs the
    // compact kernel). Without the latter a kernel receives from sources of
    // its own form only. The capacity, not this rank's token count, enters.
    const bool compactSelectable = lsa_cft_active && ll_lsa_cft_compact_selectable(
        compactGroupShape, params.cftZeroCopy, params.numTopk, params.cftSettings.countedMaxTokens);
    const long long cftMessageBytes = static_cast<long long>(
        jit::ll_dispatch_tma_input_bytes(params.tokenDtype, params.hidden) +
        (recipe == NCCL_EP_DISP_QUANT_FWD ? static_cast<size_t>(params.scaleBytesPerToken) : 0));
    // Lamport headers: decided from values every rank shares, so every rank of the call runs the Lamport kernel.
    const bool compactHandle = lsa_cft_active && ll_lsa_cft_compact_handle(
        compactSelectable, args.handleMaxTokens, params.numTopk, params.numRanks,
        params.cftSettings.countedMaxTokens, cftMessageBytes, params.cftSettings.countedMaxBytes);
    const int lamportRecvCtas = ll_lsa_cft_lamport_recv_ctas_bound(
        args.handleMaxTokens, params.numRanks,
        static_cast<int>(params.deviceSmCount) * kLlCftLamportBlocksPerSm);
    const bool hdrAreaFits = ll_lsa_cft_lamport_hdr_area_fits(
        args.handleMaxTokens, params.numTopk, params.cftLamportHdrStride);
    const char* const lamportOffReason = ll_lsa_cft_lamport_off_reason(
        params.cftSettings.lamportHdr, params.tokenBoundExplicit, compactHandle, params.numExperts,
        params.phases == (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE), lamportRecvCtas, hdrAreaFits);
    const bool lamportHdr = lsa_cft_active && lamportOffReason == nullptr;
    if (lamportHdr) {
        // Lamport headers travel in their own area of the group's receive buffer (ll_lsa_cft_lamport_hdr_area_fits).
        args.cft.recvBase = static_cast<uint8_t*>(params.cftRecvBase) + params.cftLamportHdrOff;
        args.cft.hdrRegionOff = params.cftParityOff + params.cftLamportHdrOff;
        args.cft.srcRankRegionBytes = params.cftLamportHdrStride;
    }
    // Every rank of a Lamport dispatch runs the Lamport kernel, so its kernels receive from their own form only.
    args.cft.mixedSources = lsa_cft_active && !lamportHdr && ll_lsa_cft_mixed_sources(
        compactGroupShape, params.cftZeroCopy, params.numTopk, params.cftSettings.countedMaxTokens,
        ll_lsa_cft_mixed_sources_requested(
            params.cftSettings.mixedSources, args.groupTokenCapacity, params.numTopk, params.numRanks,
            params.cftSettings.countedMaxTokens, cftMessageBytes, params.cftSettings.countedMaxBytes,
            params.cftSettings.minCtas, params.cftSettings.tailFillCtas)) ? 1 : 0;
    if (compactSelectable && params.debug) {
        announce_compact_kernel(params.currRank, params.cftSettings.countedMaxTokens);
    }
    if (lsa_cft_active && params.cftZeroCopy && params.debug) {
        announce_lamport_hdr(params.currRank, lamportOffReason, args.handleMaxTokens, params.numRanks,
                             lamportRecvCtas);
    }
    const LlDispatchGeometry geometry{
        numSms, numWarpGroups, numWarpsPerGroup, stageQuant, cft_active, lsa_cft_active, compactSelectable,
        lamportHdr, lamportRecvCtas};
    bool compactNotResident = false;
    r = launch_dispatch(params, recipe, kernel_spec, args, geometry, /*allowCompact=*/true, &compactNotResident,
                        stream, nucs);
    if (compactNotResident) {
        // The device does not hold the whole compact grid at once (see
        // launch_ll_dispatch; a Lamport launch fails there instead). Nothing
        // was launched, and this rank runs the general kernel for the call.
        // With mixed sources every peer accepts that. Without them its peers
        // do only when they run the general kernel as well, which holds when
        // every rank has this token count and device; a peer on the compact
        // kernel ends the dispatch with the error of
        // cftReportOtherKernelSource.
        r = launch_dispatch(params, recipe, kernel_spec, args, geometry, /*allowCompact=*/false, nullptr, stream,
                            nucs);
        // Recorded only when the general kernel was launched.
        if (r == ncclSuccess && params.cftLaunchOut != nullptr) {
            params.cftLaunchOut->compactNotResident = 1;
        }
    }
    return r;
}

// ============================================================================
// LL combine wrapper
//
// Resolves (numSms, numWarps), computes the dynamic SMEM budget, packs args,
// and hands off to launch_ll_combine() for JIT compile + launch.
// ============================================================================
// Launch shape of an LL combine kernel.
struct combine_launch_shape_t {
    int numCtas;          // grid size
    int ctasPerSm;        // launch bound of the compiled kernel
    int numWarpGroups;    // expert groups per CTA; 1 for the Lamport kernel
    int numWarpsPerGroup;
    int numWarps;         // per CTA
    int dynamicSmemBytes; // per CTA
};

// Lamport combine: see lamport_combine_shape.
template <typename WeightT>
static ncclResult_t lamport_launch_shape(const CombineParams<WeightT>& params, combine_launch_shape_t* out) {
    const lamport_combine_shape_t shape = lamport_combine_shape(
        params.numDeviceSms, params.numRanks, params.numCombinedTokens, params.hidden, params.tokenDtype,
        params.lamportCtaWarps, params.lamportCtasPerSm, params.maxDynamicSmem);
    if (!shape.feasible) {
        std::fprintf(
            stderr,
            "ncclEpCombine: no Lamport combine launch shape for combine_num_sms=%d, ranks=%d, hidden=%d, dtype=%d, "
            "shared memory limit %d bytes (NCCL_EP_COMBINE_LAMPORT_CTA_WARPS=%d, NCCL_EP_COMBINE_LAMPORT_CTAS_PER_SM=%d; "
            "needs at most %d warps per CTA, a CTA per rank, and the send rings of one CTA in shared memory)\n",
            params.numDeviceSms, params.numRanks, params.hidden, static_cast<int>(params.tokenDtype),
            params.maxDynamicSmem, params.lamportCtaWarps, params.lamportCtasPerSm, combine_smem::kWarpSize);
        return ncclInvalidArgument;
    }
    *out = combine_launch_shape_t{
        shape.num_ctas, shape.ctas_per_sm, 1, shape.num_warps, shape.num_warps, shape.dynamic_smem_bytes};
    return ncclSuccess;
}

// The other combine kernels: one CTA per SM, ceil(numExperts / numSMs) expert groups in each.
template <typename WeightT>
static ncclResult_t expert_launch_shape(
    const CombineParams<WeightT>& params, bool lsaLayout, int staticSmemBytes, combine_launch_shape_t* out) {
    const int numWarpGroups = ceil_div(params.numExperts, params.numDeviceSms);
    const int requestedWarpsPerGroup = combine_smem::kWarpSize / numWarpGroups;
    const int numRecvPerSm = ceil_div(params.numCombinedTokens, params.numDeviceSms);
    if (numWarpGroups <= 0 || requestedWarpsPerGroup <= 0 || numRecvPerSm < 0) {
        std::fprintf(
            stderr,
            "[nccl_ep] LL combine produced an invalid launch configuration: warp_groups=%d, "
            "requested_warps_per_group=%d, recv_per_sm=%d.\n",
            numWarpGroups, requestedWarpsPerGroup, numRecvPerSm);
        return ncclInvalidArgument;
    }
    // The LSA kernels' static __shared__ usage draws from the same per-block budget.
    const int maxDynamicSmem = params.maxDynamicSmem - staticSmemBytes;
    const combine_smem_config_t smemConfig = choose_combine_smem_config(
        params.hidden, params.tokenDtype, params.quantizationRecipe, numWarpGroups, requestedWarpsPerGroup, lsaLayout,
        maxDynamicSmem);
    if (!smemConfig.feasible) {
        const int elemBytes = params.tokenDtype == ncclFloat32 ? 4 : 2;
        std::fprintf(
            stderr,
            "[nccl_ep] LL combine shared memory cannot fit: hidden=%d, dtype=%d, warp_groups=%d, "
            "requested_warps_per_group=%d, limit=%d bytes (receive group needs %d decode warps + %d TMA warp "
            "at recv_unrolls=%d; the CTA has at most %d warps).\n",
            params.hidden, static_cast<int>(params.tokenDtype), numWarpGroups, requestedWarpsPerGroup, maxDynamicSmem,
            combine_smem::recv_decode_warps(params.hidden, elemBytes), combine_smem::kNumRecvTmaWarps,
            combine_smem::recv_unrolls(params.hidden, elemBytes), numWarpGroups * requestedWarpsPerGroup);
        return ncclInvalidArgument;
    }
    const int numCtas = std::max(llGeneralGridCtas(params.numExperts, params.numDeviceSms),
                                 llGeneralGridCtas(params.numCombinedTokens, params.numDeviceSms));
    *out = combine_launch_shape_t{
        numCtas, 1, numWarpGroups, smemConfig.num_warps_per_group, smemConfig.num_warps,
        smemConfig.dynamic_smem_bytes};
    return ncclSuccess;
}

template <typename WeightT>
ncclResult_t call_combine(const CombineParams<WeightT>& params, cudaStream_t stream, bool nucs) {
    if (params.numDeviceSms <= 0 || params.numExperts <= 0 || params.numCombinedTokens < 0) {
        std::fprintf(
            stderr,
            "[nccl_ep] LL combine requires positive device SMs and experts, and non-negative combined tokens: "
            "device_sms=%d, experts=%d, combined_tokens=%d.\n",
            params.numDeviceSms, params.numExperts, params.numCombinedTokens);
        return ncclInvalidArgument;
    }
    if (params.numTopk <= 0 || params.numTopk > MAX_NUM_TOPK || params.numTopk > combine_smem::kWarpSize) {
        std::fprintf(stderr, "ncclEpCombine: LL top-k %d is outside [1, %d]\n", params.numTopk, MAX_NUM_TOPK);
        return ncclInvalidArgument;
    }
    if (params.hidden <= 0) {
        std::fprintf(stderr, "[nccl_ep] LL combine requires a positive hidden size.\n");
        return ncclInvalidArgument;
    }
    // ncclEpCombine enforces whole NVFP4 send iterations, so the payload is even-sized and its padding fits the slot.
    const size_t rowBytes = params.quantizationRecipe == NCCL_EP_COMB_QUANT_NVFP4
        ? static_cast<size_t>(combine_wire::nvfp4_payload_bytes(params.hidden))
        : static_cast<size_t>(params.hidden) * ncclTypeSize(params.tokenDtype);
    if (rowBytes > params.maxTokenBytes) {
        std::fprintf(stderr, "[nccl_ep] LL combine row exceeds the group max_token_bytes bound.\n");
        return ncclInvalidArgument;
    }
    // call_combine is the sole place either eligibility question is evaluated and a request is
    // resolved to a kernel -- see ll_combine_select_kernel's doc comment. An enforced LSA kernel
    // falls back to kDefault silently when the call isn't LSA-eligible at all (NCCL_EP_COMBINE_LSA
    // only governs the pick within the LSA domain); kInvalid comes back only for an in-domain
    // request it still can't honor (e.g. 1-sided enforced but not oneSidedEligible).
    // The LSA combine kernels keep a CTA-local active-rank bitmask with a compile-time rank bound;
    // larger teams are outside the LSA domain and use the general kernel (kElastic masks out slots
    // past the LSA team, so its numRanks capacity may exceed kMaxLsaCombineRanks).
    const bool lsa_eligible = (params.elastic || params.numRanks <= combine_smem::kMaxLsaCombineRanks) &&
        jit::ll_combine_request_takes_layout(params.enforced, params.layout) &&
        jit::ll_combine_lsa_eligible(
            params.nvlinkOnly, params.quantizationRecipe, params.useLogFmt, params.layout, params.cftEnabled,
            params.hidden, params.tokenDtype, params.lsaMode, params.numAttnRanks, params.cftLsa);
    // oneSidedEligible implies lsaEligible by construction (AND-ed on top, never asserted
    // independently) -- see CombineParams::groupZeroCopyOn's doc comment for why these two extra
    // conditions live here rather than being precomputed by the caller.
    // The 1-sided kernel is rank-major only (ll_combine_request_takes_layout).
    const bool one_sided_eligible = lsa_eligible && params.layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
        !params.cftEnabled && params.tokenDtype == ncclBfloat16 &&
        params.groupZeroCopyOn && params.inDataWindow != ncclWindow_t{} && !params.dispatch1SidedDisqualified;
    // CFT combine reads fixed-stride source records. Flat dispatch packs them.
    const bool cft_eligible = !params.llFlat && ll_cft_combine_rank_count_supported(params.numRanks) &&
        jit::ll_combine_cft_eligible(params.quantizationRecipe, params.useLogFmt, params.layout,
            params.hidden, params.tokenDtype, params.numAttnRanks);
    const bool cft_enabled = cft_eligible && params.cftEnabled && params.cft.recvBase != nullptr;
    // cft_auto resolves from the call's step bound, the same on every rank, against the voted threshold.
    const LlCombineKernel combine_kernel = jit::ll_combine_select_kernel(
        params.enforced, lsa_eligible, one_sided_eligible, cft_enabled, params.maxTokensPerRank,
        params.cftReadyThreshold);
    if (combine_kernel == LlCombineKernel::kInvalid && params.llFlat) {
        std::fprintf(stderr, "ncclEpCombine: NCCL_EP_COMBINE_LSA=1sided does not support the flat and compact "
                             "rank-major outputs (the puller derives the remote rows from the rank-major layout)\n");
        return ncclInvalidArgument;
    }
    if (combine_kernel == LlCombineKernel::kInvalid) {
        std::fprintf(
            stderr,
            "[nccl_ep] LL combine: NCCL_EP_COMBINE_LSA enforced kernel %s could not be honored for this call "
            "(lsa_eligible=%d, one_sided_eligible=%d, bf16=%d, zero_copy=%d, windowed=%d, "
            "dispatch_universal=%d).\n",
            jit::ll_combine_kernel_name(params.enforced), static_cast<int>(lsa_eligible),
            static_cast<int>(one_sided_eligible), static_cast<int>(params.tokenDtype == ncclBfloat16),
            static_cast<int>(params.groupZeroCopyOn), static_cast<int>(params.inDataWindow != ncclWindow_t{}),
            static_cast<int>(params.dispatch1SidedDisqualified));
        return ncclInvalidArgument;
    }

    // An enforced LSA kernel is only honored where it can run (see ll_combine_select_kernel); say so once, on request.
    if (params.logFallback && combine_kernel == LlCombineKernel::kDefault &&
        params.enforced != LlCombineKernel::kNone && params.enforced != LlCombineKernel::kDefault) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            std::fprintf(
                stderr,
                "[nccl_ep] LL combine: the NCCL_EP_COMBINE_LSA kernel %s cannot run this call (nvlink_only=%d, "
                "layout=%d, quantized=%d, logfmt=%d, cft=%d, attn_ranks=%d, hidden=%d, ranks=%d); using the general "
                "combine kernel. Logged once per process.\n",
                jit::ll_combine_kernel_name(params.enforced), static_cast<int>(params.nvlinkOnly),
                static_cast<int>(params.layout),
                static_cast<int>(params.quantizationRecipe != NCCL_EP_COMB_QUANT_NONE),
                static_cast<int>(params.useLogFmt), static_cast<int>(params.cftEnabled), params.numAttnRanks,
                params.hidden, params.numRanks);
        }
    }
    if (params.logFallback && params.enforced == LlCombineKernel::kCftAuto && ll_combine_uses_cft(combine_kernel)) {
        static std::atomic<bool> logged[2]{};
        if (!logged[combine_kernel == LlCombineKernel::kCftRmReady ? 1 : 0].exchange(true)) {
            std::fprintf(
                stderr,
                "[nccl_ep] LL combine rank %d: cft_auto step bound %d -> %s (threshold %d). Logged once per process "
                "for each arrival protocol.\n",
                params.currRank, params.maxTokensPerRank, jit::ll_combine_kernel_name(combine_kernel),
                params.cftReadyThreshold);
        }
    }

    if (params.resolvedKernelOut != nullptr) {
        *params.resolvedKernelOut = static_cast<int>(combine_kernel);
    }
    const bool lsaCombineEligible = ll_combine_uses_lsa_smem_layout(combine_kernel);
    int staticSmemBytes = 0;
    if (ll_combine_uses_cft(combine_kernel)) {
        staticSmemBytes = combine_smem::kCftStaticSmemBytes;
    } else if (lsaCombineEligible) {
        staticSmemBytes = combine_smem::kLsaStaticSmemBytes;
    }
    combine_launch_shape_t shape{};
    ncclResult_t shapeResult = ncclSuccess;
    if (combine_kernel == LlCombineKernel::k2SidedLamportLsa) {
        shapeResult = lamport_launch_shape(params, &shape);
    } else {
        shapeResult = expert_launch_shape(params, lsaCombineEligible, staticSmemBytes, &shape);
    }
    if (shapeResult != ncclSuccess) {
        return shapeResult;
    }
    if (params.resolvedWarpsPerGroup != nullptr) {
        *params.resolvedWarpsPerGroup = shape.numWarpsPerGroup;
    }

    // combineSync is a dedicated, non-overlapping region computed once at
    // group-creation time (ncclEpCreateGroup) -- forwarded here as-is, never
    // derived via offset math.
    if (params.combineSync == nullptr) {
        std::fprintf(stderr, "[nccl_ep] LL combine requires a non-null combineSync workspace pointer.\n");
        return ncclInvalidArgument;
    }
    if (params.zeroCopy && params.useLogFmt) {
        std::fprintf(stderr, "[nccl_ep] LL combine does not support zero-copy with LogFMT.\n");
        return ncclInvalidArgument;
    }

    auto combineSync = params.combineSync;

    const int hidden = params.hidden;

    combine_kernel_args_t<WeightT> args{};
    args.inData = params.inData;
    args.inGlobalScales = params.inGlobalScales;
    args.srcInfo = params.srcInfo;
    args.dstInfo = params.dstInfo;
    args.inDataWindow = params.inDataWindow;
    args.inDataWindowOffset = params.inDataWindowOffset;
    args.layoutRange = params.layoutRange;
    args.inTopkIdx = params.inTopkIdx;
    args.topkWeights = params.topkWeights;
    args.rankMask = params.rankMask;
    args.asyncErrorFlag = params.asyncErrorFlag;
    args.outData = params.outData;
    args.rdmaBuf = params.rdmaBuf;
    args.sendOff = params.sendOff;
    args.recvOff = params.recvOff;
    args.recvFlagOff = params.recvFlagOff;
    args.lamport = params.lamport;
    args.readDoneOffBase = params.readDoneOffBase;
    args.combineSync = combineSync;
    args.want1SidedBuf = params.want1SidedBuf;
    args.signalResetInts = params.signalResetInts;
    args.waitStats = params.waitStats;
    args.epochState = params.epochState;
    args.payloadSlotStride = params.payloadSlotStride;
    args.signalSlotStride = params.signalSlotStride;
    args.numCombinedTokens = params.numCombinedTokens;
    args.hidden = hidden;
    args.handleMaxTokens = params.maxTokensPerRank;
    args.numExperts = params.numExperts;
    args.currRank = params.currRank;
    args.numRanks = params.numRanks;
    args.numAttnRanks = params.numAttnRanks;
    args.numWarpGroups = shape.numWarpGroups;
    args.numWarpsPerGroup = shape.numWarpsPerGroup;
    args.phases = params.phases;
    args.zeroCopy = params.zeroCopy;
    args.devComm = params.devComm;
    args.windows = params.windows;
    args.signalsBase = params.signalsBase;
    args.timeoutCycles = params.timeoutCycles;
    args.cft = params.cft;

    return jit::launch_ll_combine(
        params.useLogFmt,
        params.quantizationRecipe,
        params.deviceSm,
        hidden,
        params.layout,
        params.topkIdxIsInt64,
        params.tokenDtype,
        params.numTopk,
        shape.numCtas,
        shape.numWarps,
        shape.dynamicSmemBytes,
        combine_kernel,
        args,
        stream,
        nucs,
        shape.ctasPerSm,
        params.pdl,
        params.elastic);
}

// ============================================================================
// LL buffer-clean wrapper
// ============================================================================
ncclResult_t preload_clean_low_latency_buffer(unsigned int device_sm, bool nucs) {
    return jit::preload_ll_clean_low_latency_buffer(device_sm, nucs);
}

ncclResult_t
call_clean_low_latency_buffer(const CleanLowLatencyBufferParams& params, cudaStream_t stream, bool nucs) {
    clean_low_latency_buffer_kernel_args_t args{};
    args.clean_0 = params.clean_0;
    args.num_clean_int_0 = params.num_clean_int_0;
    args.clean_1 = params.clean_1;
    args.num_clean_int_1 = params.num_clean_int_1;
    args.rankMask = params.rankMask;
    args.syncBuffer = params.syncBuffer;
    args.syncWindow = params.syncWindow;
    args.devComm = params.devComm;
    args.barrierSignalBase = params.barrierSignalBase;
    args.timeoutCycles = params.timeoutCycles;
    args.lamport = params.lamport;

    return jit::launch_ll_clean_low_latency_buffer(args, params.deviceSm, stream, nucs);
}

ncclResult_t call_comm_barrier(const comm_barrier_kernel_args_t& args, cudaStream_t stream) {
    return jit::launch_ll_comm_barrier(args, stream);
}

template ncclResult_t call_dispatch<float>(
    const DispatchParams<float>&, ncclEpDispQuant_t, cudaStream_t, bool);
template ncclResult_t call_combine<float>(const CombineParams<float>&, cudaStream_t, bool);
template ncclResult_t call_dispatch<__nv_bfloat16>(
    const DispatchParams<__nv_bfloat16>&, ncclEpDispQuant_t, cudaStream_t, bool);
template ncclResult_t call_combine<__nv_bfloat16>(const CombineParams<__nv_bfloat16>&, cudaStream_t, bool);

} // namespace ll
} // namespace nccl_ep
