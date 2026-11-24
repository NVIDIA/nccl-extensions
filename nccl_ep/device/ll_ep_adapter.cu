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
    NcclEpDispatchLsaMode lsaMode, int hidden, ncclDataType_t tokenDtype) {
    return jit::ll_dispatch_cft_zero_copy_supported(
        nvlinkOnly, recipe, layout, lsaMode, hidden, tokenDtype);
}

namespace {

template <typename WeightT>
int cft_counted_payload(const DispatchParams<WeightT>& params) {
    const int maxTok = ll_lsa_cft_counted_max_tokens();
    // The compact counted kernel writes payload planes directly into caller
    // windows. Staged-output calls retain the general ordinary-put path. The
    // threshold must cover the per-rank capacity, so every rank of the group
    // selects the compact kernel whatever its own token count.
    const int countedPayload =
        (params.cftZeroCopy && ll_lsa_cft_inline_counted_shape(params.numTopk) &&
         maxTok > 0 && params.maxTokensPerRank <= maxTok && params.numTokens <= maxTok) ? 1 : 0;
    static bool announced = false;
    if (maxTok > 0 && !announced && std::getenv("NCCL_EP_DEBUG") != nullptr) {
        announced = true;
        std::fprintf(stderr, "[nccl_ep][ll_cft] rank %d: compact counted kernel enabled for groups with a capacity of <= %d tokens "
                             "per rank (also subject to the group shape and direct output windows)\n",
                     params.currRank, maxTok);
    }
    return countedPayload;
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
        return ncclInvalidArgument;
    }
    int bytes = static_cast<int>(ringDepth * tileBytes);
    if (lsaCft && countedPayload) {
        // One counted CTA owns exactly one live token. Its only routing
        // workspace is a top-k list of packed (rank, slot) words.  The compact
        // tile's existing 2*top-k-word header padding holds that list together
        // with transport/control state, so it needs no second allocation.
        if (!ll_lsa_cft_inline_counted_shape(params.numTopk)) {
            return ncclInvalidArgument;
        }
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
            params.nvlinkOnly, recipe, params.layout, params.lsaMode, params.hidden, params.tokenDtype))) {
        std::fprintf(stderr, "ncclEpDispatch: CFT zero-copy requires the LSA dispatch kernel\n");
        return ncclInvalidUsage;
    }
    if (params.numTopk <= 0 || params.numTopk > MAX_NUM_TOPK) {
        std::fprintf(stderr, "ncclEpDispatch: LL top-k %d is outside [1, %d]\n", params.numTopk, MAX_NUM_TOPK);
        return ncclInvalidArgument;
    }
    int numWarpGroups = ceil_div(params.numExperts, params.numDeviceSms);
    int numWarpsPerGroup = combine_smem::kWarpSize / numWarpGroups;
    const bool stageQuant = params.nvlinkOnly && params.layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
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
    int numSms = ceil_div(params.numExperts, numWarpGroups);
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
    args.lsaSignalingCleanCount = params.lsaSignalingCleanCount;
    args.recvStats = params.recvStats;
    args.waitStats = params.waitStats;
    args.epochState = params.epochState;
    args.payloadSlotStride = params.payloadSlotStride;
    args.signalSlotStride = params.signalSlotStride;
    args.numTokens = params.numTokens;
    args.scalesPerToken = params.scalesPerToken;
    args.scaleBytesPerToken = params.scaleBytesPerToken;
    args.maxTokensPerRank = params.maxTokensPerRank;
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
    // Group-selected Hierarchical precedes ordinary CFT/LSA kernel selection.
    if (params.hier.buffer != nullptr) {
        return jit::launch_ll_hier_dispatch(params, args, recipe, stream, nucs);
    }
    args.cft.peerLeIds          = params.cftPeerLeIds;
    args.cft.recvBase           = params.cftRecvBase;
    args.cft.bytesCntrBaseOff   = params.cftBytesCntrBaseOff;
    args.cft.parityOff          = params.cftParityOff;
    args.cft.srcRankRegionBytes = params.cftSrcRankRegionBytes;
    args.cft.recvByteCounters   = params.cftRecvByteCounters;
    args.cft.cumulByteExpect    = params.cftCumulByteExpect;
    args.cft.outputOffset       = params.cftOutputOffset;
    args.cft.scaleOutputOffset  = params.cftScaleOutputOffset;
    args.cft.countedPayload = cft_counted_payload(params);
    args.cft.recvLanesPerRank = params.numExperts / params.numRanks;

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
        params.hidden, params.tokenDtype, params.numAttnRanks);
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
    if (args.maxTokensPerRank <= 0 || args.numTokens < 0 || args.numTokens > args.maxTokensPerRank) {
        std::fprintf(stderr, "ncclEpDispatch: invalid LL capacity or source token count\n");
        return ncclInvalidArgument;
    }
    // Group-level: independent of this rank's token count, so every rank of
    // the dispatch reaches the same answer.
    const bool compactGroupShape = lsa_cft_active && ll_lsa_cft_compact_shape(
        params.numTopk, params.numExperts, params.numRanks, params.deviceSm, params.deviceSmCount);
    bool compactRecv = false;
    if (lsa_cft_active) {
        // Group-level as well: the capacity bounds every rank's token count.
        const bool compactShape = compactGroupShape &&
            params.numTokens >= 0 && params.maxTokensPerRank <= kLlCftCompactRecvMaxTokens;
        if (compactShape) {
            // Launch one 256-thread dispatch CTA per local token. A counted
            // launch may have more blocks than physical SMs (for example 256
            // blocks on 212 SMs); this does not increase the physical SM
            // budget or concurrent residency. An uncounted launch stays
            // capped by the caller's requested budget.
            // Pack the source-rank receivers into warp groups within those
            // CTAs instead of changing the token grid: one receive lane per
            // source rank.
            // The CTA has eight warps: counted send uses two issuer warps and
            // at least one independent clear/receive warp.
            const int resourceMatchedWarps = kLlCftCompactRecvWarps;
            const int recvLanesPerRank = 1;
            const int compactSms = std::max(
                1, args.cft.countedPayload != 0
                    ? params.numTokens
                    : std::min(params.numTokens, params.numDeviceSms));
            compactRecv = ll_lsa_cft_use_compact_counted_geometry(
                args.cft.countedPayload != 0, params.numTokens, compactSms) ||
                ll_lsa_cft_use_empty_counted_geometry(
                    args.cft.countedPayload != 0, params.numTokens, compactSms);
            if (compactRecv) {
                numSms = compactSms;
                numWarpGroups = ceil_div(params.numRanks * recvLanesPerRank, numSms);
                numWarpGroups = std::max(1, std::min(numWarpGroups, resourceMatchedWarps));
                numWarpsPerGroup = std::max(1, resourceMatchedWarps / numWarpGroups);
                args.cft.recvLanesPerRank = recvLanesPerRank;
            }
        }
        // The expert mapping needs only ceil(E / groups) CTAs, but large
        // dispatches, forwarded or unquantized, are dominated by payload
        // movement. Let the remaining requested SMs share token sends and
        // receive-buffer copies; their expert groups are naturally out of
        // range and do no metadata work. Small rounds retain the compact
        // expert-derived launch.
        if (!compactRecv && params.numTokens >= 4096) {
            numSms = std::max(numSms, params.numDeviceSms);
        }
        if (!compactRecv) {
            numWarpsPerGroup = ll_lsa_cft_choose_warps_per_group(
                numWarpsPerGroup, params.maxTokensPerRank, params.numExperts / params.numRanks);
        }
        numWarps = numWarpGroups * numWarpsPerGroup;
        args.numWarpGroups = numWarpGroups;
        args.numWarpsPerGroup = numWarpsPerGroup;
    }

    // Compact counted CTAs own exactly one live token. A launch that would
    // pack multiple tokens into a CTA falls back to the general two-stage
    // path instead of violating that transport/layout contract.
    if (args.cft.countedPayload != 0 &&
        (!compactRecv || (ll_lsa_cft_tokens_per_cta(params.numTokens, numSms) != 1 &&
                         !ll_lsa_cft_use_empty_counted_geometry(true, params.numTokens, numSms)))) {
        args.cft.countedPayload = 0;
    }

    // The routing mask is indexed only by the tokens assigned to this CTA, so
    // its width follows the tokens per CTA of this call: 1, 2, 4 or 8 words.
    const int cftMaskWords = lsa_cft_active
        ? ll_lsa_cft_mask_words(ll_lsa_cft_tokens_per_cta(params.numTokens, numSms))
        : 0;

    int cft_smem_bytes = 0;
    if (cft_active) {
        r = cft_dispatch_smem_bytes(
            params, recipe, lsa_cft_active, args.cft.countedPayload != 0, numSms, &cft_smem_bytes);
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
        stageQuant,
        cft_smem_bytes,
        params.lsaMode,
        params.tmaQuantWarps,
        params.maxDynamicSmem,
        params.recordDstInfo,
        cft_active && params.cftZeroCopy,
        args,
        stream,
        nucs,
        params.dstInfoDisqualifiedOut,
        cftMaskWords);
}

// ============================================================================
// LL combine wrapper
//
// Resolves (numSms, numWarps), computes the dynamic SMEM budget, packs args,
// and hands off to launch_ll_combine() for JIT compile + launch.
// ============================================================================
// Warps per CTA of the small-CTA Lamport combine: the smallest of 4 and 8 whose numExperts CTAs cover every 16-byte
// output vector, one per thread. 0 keeps the default shape.
template <typename WeightT>
static int lamport_auto_cta_warps(const CombineParams<WeightT>& params) {
    const int elemBytes = static_cast<int>(ncclTypeSize(params.tokenDtype));
    const int64_t vectors = static_cast<int64_t>(params.numCombinedTokens) * params.hidden * elemBytes / sizeof(int4);
    for (const int warps : {4, 8}) {
        if (static_cast<int64_t>(params.numExperts) * warps * combine_smem::kWarpSize >= vectors) {
            return warps;
        }
    }
    return 0;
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
    int numWarpGroups = ceil_div(params.numExperts, params.numDeviceSms);
    int requestedWarpsPerGroup = combine_smem::kWarpSize / numWarpGroups;
    const int numRecvPerSm = ceil_div(params.numCombinedTokens, params.numDeviceSms);
    if (numWarpGroups <= 0 || requestedWarpsPerGroup <= 0 || numRecvPerSm < 0) {
        std::fprintf(
            stderr,
            "[nccl_ep] LL combine produced an invalid launch configuration: warp_groups=%d, "
            "requested_warps_per_group=%d, recv_per_sm=%d.\n",
            numWarpGroups, requestedWarpsPerGroup, numRecvPerSm);
        return ncclInvalidArgument;
    }

    // Reserve room for the LSA combine kernel's static __shared__ usage,
    // which draws from the same per-block budget as the dynamic portion
    // sized below -- see choose_combine_smem_config's doc comment. Only the
    // LSA path declares that static usage, so only trim the budget when
    // this call is actually eligible for it.
    //
    // call_combine is the sole place either eligibility question is evaluated and a request is
    // resolved to a kernel -- see ll_combine_select_kernel's doc comment. An enforced LSA kernel
    // falls back to kDefault silently when the call isn't LSA-eligible at all (NCCL_EP_COMBINE_LSA
    // only governs the pick within the LSA domain); kInvalid comes back only for an in-domain
    // request it still can't honor (e.g. 1-sided enforced but not oneSidedEligible).
    // The LSA combine kernels keep a CTA-local active-rank bitmask with a compile-time rank bound;
    // larger teams are outside the LSA domain and use the general kernel.
    const bool lsa_eligible = params.numRanks <= combine_smem::kMaxLsaCombineRanks &&
        jit::ll_combine_lsa_eligible(
            params.nvlinkOnly, params.quantizationRecipe, params.useLogFmt, params.layout, params.cftEnabled,
            params.hidden, params.tokenDtype, params.lsaMode, params.numAttnRanks);
    // oneSidedEligible implies lsaEligible by construction (AND-ed on top, never asserted
    // independently) -- see CombineParams::groupZeroCopyOn's doc comment for why these two extra
    // conditions live here rather than being precomputed by the caller.
    const bool one_sided_eligible = lsa_eligible && !params.cftEnabled && params.tokenDtype == ncclBfloat16 &&
        params.groupZeroCopyOn && params.inDataWindow != ncclWindow_t{} && !params.dispatch1SidedDisqualified;
    const LlCombineKernel combine_kernel =
        jit::ll_combine_select_kernel(/*enforced_lsa=*/params.enforced, lsa_eligible, one_sided_eligible);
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
                "rank_major=%d, quantized=%d, logfmt=%d, cft=%d, attn_ranks=%d, hidden=%d, ranks=%d); using the general "
                "combine kernel. Logged once per process.\n",
                jit::ll_combine_kernel_name(params.enforced), static_cast<int>(params.nvlinkOnly),
                static_cast<int>(params.layout == NCCL_EP_LAYOUT_RANK_MAJOR),
                static_cast<int>(params.quantizationRecipe != NCCL_EP_COMB_QUANT_NONE),
                static_cast<int>(params.useLogFmt), static_cast<int>(params.cftEnabled), params.numAttnRanks,
                params.hidden, params.numRanks);
        }
    }

    int lamportCtaWarps = params.lamportCtaWarps;
    if (combine_kernel == LlCombineKernel::k2SidedLamportRmLsa && lamportCtaWarps < 0) {
        lamportCtaWarps = lamport_auto_cta_warps(params);
    }
    const bool lamportSmallCta = combine_kernel == LlCombineKernel::k2SidedLamportRmLsa && lamportCtaWarps > 0 &&
        lamportCtaWarps <= combine_smem::kWarpSize;
    if (lamportSmallCta) {
        // One warp group per CTA: numExperts CTAs, several per SM.
        numWarpGroups = 1;
        requestedWarpsPerGroup = lamportCtaWarps;
    }
    if (params.resolvedKernelOut != nullptr) {
        *params.resolvedKernelOut = static_cast<int>(combine_kernel);
    }
    const bool lsaCombineEligible = combine_kernel == LlCombineKernel::k2SidedRmLsa ||
        combine_kernel == LlCombineKernel::k1SidedRmLsa || combine_kernel == LlCombineKernel::kAutoRmLsa ||
        combine_kernel == LlCombineKernel::k2SidedLamportRmLsa;
    const int max_dynamic_smem_for_combine =
        params.maxDynamicSmem - (lsaCombineEligible ? combine_smem::kLsaStaticSmemBytes : 0);
    // The Lamport receive uses no shared memory: a small CTA needs only the send rings, not the receive-group fit.
    combine_smem_config_t smem_config{};
    if (lamportSmallCta) {
        const int small_cta_warps = numWarpGroups * requestedWarpsPerGroup;
        const int small_cta_smem = combine_smem::send_smem_bytes(
            params.hidden, static_cast<int>(ncclTypeSize(params.tokenDtype)), small_cta_warps, /*lsa_layout=*/true);
        smem_config = combine_smem_config_t{
            requestedWarpsPerGroup, small_cta_warps, 1, small_cta_smem, small_cta_smem <= max_dynamic_smem_for_combine};
    } else {
        smem_config = choose_combine_smem_config(
            params.hidden,
            params.tokenDtype,
            params.quantizationRecipe,
            numWarpGroups,
            requestedWarpsPerGroup,
            lsaCombineEligible,
            max_dynamic_smem_for_combine);
    }
    if (!smem_config.feasible) {
        const int elem_bytes = params.tokenDtype == ncclFloat32 ? 4 : 2;
        std::fprintf(
            stderr,
            "[nccl_ep] LL combine shared memory cannot fit: hidden=%d, dtype=%d, warp_groups=%d, "
            "requested_warps_per_group=%d, limit=%d bytes (receive group needs %d decode warps + %d TMA warp "
            "at recv_unrolls=%d; the CTA has at most %d warps).\n",
            params.hidden, static_cast<int>(params.tokenDtype), numWarpGroups, requestedWarpsPerGroup,
            max_dynamic_smem_for_combine, combine_smem::recv_decode_warps(params.hidden, elem_bytes),
            combine_smem::kNumRecvTmaWarps, combine_smem::recv_unrolls(params.hidden, elem_bytes),
            numWarpGroups * requestedWarpsPerGroup);
        return ncclInvalidArgument;
    }
    const int numWarpsPerGroup = smem_config.num_warps_per_group;
    const int numWarps = smem_config.num_warps;
    const int smem_size = smem_config.dynamic_smem_bytes;
    if (params.resolvedWarpsPerGroup != nullptr) *params.resolvedWarpsPerGroup = numWarpsPerGroup;
    const int numSms = std::max(
        ceil_div(params.numExperts, numWarpGroups),
        numRecvPerSm == 0 ? 1 : ceil_div(params.numCombinedTokens, numRecvPerSm));
    if (combine_kernel == LlCombineKernel::k2SidedLamportRmLsa && numSms < params.numRanks) {
        // numSms is the grid size, in CTAs. The balanced send needs a block of CTAs per destination rank.
        std::fprintf(
            stderr, "ncclEpCombine: the Lamport combine needs at least one CTA per rank (%d CTAs, %d ranks)\n", numSms,
            params.numRanks);
        return ncclInvalidArgument;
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
    args.lsaSignalingCleanCount = params.lsaSignalingCleanCount;
    args.waitStats = params.waitStats;
    args.epochState = params.epochState;
    args.payloadSlotStride = params.payloadSlotStride;
    args.signalSlotStride = params.signalSlotStride;
    args.numCombinedTokens = params.numCombinedTokens;
    args.hidden = hidden;
    args.maxTokensPerRank = params.maxTokensPerRank;
    args.numExperts = params.numExperts;
    args.currRank = params.currRank;
    args.numRanks = params.numRanks;
    args.numAttnRanks = params.numAttnRanks;
    args.numWarpGroups = numWarpGroups;
    args.numWarpsPerGroup = numWarpsPerGroup;
    args.phases = params.phases;
    args.zeroCopy = params.zeroCopy;
    args.devComm = params.devComm;
    args.windows = params.windows;
    args.signalsBase = params.signalsBase;
    args.timeoutCycles = params.timeoutCycles;

    return jit::launch_ll_combine(
        params.useLogFmt,
        params.quantizationRecipe,
        params.deviceSm,
        hidden,
        params.layout,
        params.topkIdxIsInt64,
        params.tokenDtype,
        params.numTopk,
        numSms,
        numWarps,
        smem_size,
        combine_kernel,
        args,
        stream,
        nucs,
        // Resident CTAs per SM: the launch bound of the compiled kernel.
        std::max(1, ceil_div(numSms, params.numDeviceSms)));
}

// ============================================================================
// LL buffer-clean wrapper
// ============================================================================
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

template ncclResult_t call_dispatch<float>(
    const DispatchParams<float>&, ncclEpDispQuant_t, cudaStream_t, bool);
template ncclResult_t call_combine<float>(const CombineParams<float>&, cudaStream_t, bool);
template ncclResult_t call_dispatch<__nv_bfloat16>(
    const DispatchParams<__nv_bfloat16>&, ncclEpDispQuant_t, cudaStream_t, bool);
template ncclResult_t call_combine<__nv_bfloat16>(const CombineParams<__nv_bfloat16>&, cudaStream_t, bool);

} // namespace ll
} // namespace nccl_ep
