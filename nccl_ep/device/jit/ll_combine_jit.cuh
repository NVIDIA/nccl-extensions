/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "device/ll_ep_adapter.cuh"
#include "device/jit/jit_runtime.hpp"
#include "device/jit/jit_source_literals.hpp"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <type_traits>

namespace nccl_ep {
namespace ll {
namespace jit {

constexpr const char* kLlCombineJitEntryName = "nccl_ep_jit_ll_combine_kernel";

// The inner-loop unroll factor is compile-time fixed; top-k is passed to the
// source generator so each handle receives an exact specialization.
constexpr int kLlCombineMaxUnrolls = 4;
static_assert(combine_smem::kMaxRecvUnrolls <= kLlCombineMaxUnrolls,
              "combine receive unrolls must stay within the kernels' kNumMaxUnrolls");

// Which device combine kernel implementation gets JIT-compiled -- see LlCombineKernel's doc
// comment in device/ll_ep_adapter.cuh for what each value means and which role(s) it's valid in.
// Chosen automatically per call by ll_combine_select_kernel() below -- callers never pick one
// directly.
//   kDefault:     the general kernel (every recipe/layout, RDMA/GIN capable). Selected whenever
//                 the call isn't LSA-only, its recipe/layout/LogFMT combination isn't eligible
//                 for the LSA-only kernel below, or "universal" was enforced regardless of
//                 eligibility.
//   k2SidedLsa: LSA-only kernel, rank-major or expert-major, that stages payload through
//                 RDMA buffers on both send and receive. Selected for every
//                 LSA-only, NONE-recipe call paired with a dispatch other than the general
//                 CFT kernel and a hidden size divisible by the receive tile.
//   k1SidedLsa: LSA-only rank-major kernel that pulls each token's result directly out of the
//                 owning rank's inData window instead of sending it back. Requires everything
//                 k2SidedLsa requires plus STORE transport, BF16 tokens and enforced "1sided".
//   kAutoLsa:   LSA-only rank-major wrapper that makes the 1-sided-vs-2-sided pick on-device, at
//                 kernel entry, from dispatch's already-decided want1SidedBuf (dispatch itself
//                 compares every active peer's count against combineLsaThreshold) -- no host
//                 round-trip needed. Requires everything k1SidedLsa requires except the enforced request;
//                 selected only when nothing was enforced.

// Whether a request may resolve to an LSA kernel on this layout. Rank-major: every request.
// Expert-major: every request but "1sided", which keeps the general kernel: the 1-sided kernel pulls
// a row whose position the puller computes, and an expert-major row is placed by its receiver.
inline bool ll_combine_request_takes_layout(LlCombineKernel enforced_lsa, ncclEpLayout_t layout) {
    if (layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        return true;
    }
    return layout == NCCL_EP_LAYOUT_EXPERT_MAJOR && enforced_lsa != LlCombineKernel::k1SidedLsa;
}

// The LSA-only eligibility check shared by both k2SidedLsa and (refined further by the caller,
// see ll_combine_select_kernel below) k1SidedLsa/kAutoLsa. Pulled out of selection so
// ncclEpCombine can evaluate it once, host-side, and pass the result down instead of selection
// re-deriving it from raw params -- that duplication is exactly what let the two diverge before.
// cftLsa: with CFT, whether dispatch may run the LSA-CFT kernel (LlCftDispatchSettings::lsa, NCCL_EP_LL_CFT_LSA).
inline bool ll_combine_lsa_eligible(
    bool nvlinkOnly, ncclEpCombQuant_t qrecipe, bool useLogFmt, ncclEpLayout_t layout,
    bool cftEnabled, int hidden, ncclDataType_t tokenDtype,
    NcclEpDispatchLsaMode lsaMode, int numAttnRanks = 0, bool cftLsa = true) {
    // Kept from the time the signal banks were wiped: the LSA combine then needed a dispatch kernel
    // that wiped the next bank, with CFT on only the LSA-CFT kernel, which is rank-major only
    // (ll_dispatch_select_algo). The cells carry epoch tags now (LlSignalWord), so the pairing is no
    // longer required; the selection is unchanged.
    const bool cftLsaLayout = layout != NCCL_EP_LAYOUT_EXPERT_MAJOR;
    const bool dispatchPairsWithLsaCombine = !cftEnabled ||
        (cftLsa && cftLsaLayout && lsaMode != NcclEpDispatchLsaMode::kUniversal);
    const int elemBytes = tokenDtype == ncclFloat32 ? 4 : 2;
    // Same hidden-dependent receive unroll the kernels instantiate (combine_smem::recv_unrolls);
    // 0 means no receive group fits a CTA, which the general path then reports as "cannot fit".
    const int recvUnrolls = hidden > 0 ? combine_smem::recv_unrolls(hidden, elemBytes) : 0;
    if (recvUnrolls == 0) return false;
    const int elemsPerTile = combine_smem::kWarpSize * recvUnrolls * combine_smem::elements_per_int4(elemBytes);
    return numAttnRanks == 0 && hidden % elemsPerTile == 0 && dispatchPairsWithLsaCombine && nvlinkOnly &&
        qrecipe == NCCL_EP_COMB_QUANT_NONE && !useLogFmt &&
        (layout == NCCL_EP_LAYOUT_RANK_MAJOR || layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
}

// CFT transports return rows independently of the dispatch family. AFD keeps
// main's universal path; the specialized routing assumes all ranks own experts.
inline bool ll_combine_cft_eligible(
    ncclEpCombQuant_t qrecipe, bool useLogFmt, ncclEpLayout_t layout,
    int hidden, ncclDataType_t tokenDtype, int numAttnRanks = 0) {
    return numAttnRanks == 0 && hidden > 0 &&
        ll_cft_combine_row_supported(static_cast<size_t>(hidden) * sizeof(uint16_t)) && hidden % 1024 == 0 &&
        combine_smem::recv_unrolls(hidden, 2) != 0 &&
        (tokenDtype == ncclBfloat16 || tokenDtype == ncclFloat16) &&
        qrecipe == NCCL_EP_COMB_QUANT_NONE && !useLogFmt && layout == NCCL_EP_LAYOUT_RANK_MAJOR;
}

// Picks the kernel for the given request, trusting the caller's own eligibility (see
// ll_combine_lsa_eligible above) rather than re-deriving it -- the sole place `enforced_lsa` is
// turned into a concrete resolved kernel. oneSidedEligible must already imply lsaEligible (see
// call_combine in device/ll_ep_adapter.cu, the only caller).
//
// Only explicit CFT requests select CFT, independently of the dispatch family.
// "cft_auto" (kCftAuto) resolves each call from cftStepTokens, a step bound that
// is the same on every rank: rank-ready (kCftRmReady) above cftReadyThreshold,
// counted (kCftRm) otherwise. Unset, "2sided" and all other existing requests
// retain their original selection policy and never select CFT.
// Otherwise an out-of-domain LSA request falls back to kDefault silently;
// kInvalid denotes an eligible LSA call whose requested protocol cannot run
// (e.g. "1sided" without oneSidedEligible).
inline LlCombineKernel ll_combine_select_kernel(
    LlCombineKernel enforced_lsa, bool lsaEligible, bool oneSidedEligible, bool cftCombineEnabled = false,
    int cftStepTokens = 0, int cftReadyThreshold = kLlCftAutoReadyThresholdDefault) {
    switch (enforced_lsa) {
        case LlCombineKernel::kDefault:
            return LlCombineKernel::kDefault;
        case LlCombineKernel::k1SidedLsa:
            if (!lsaEligible) return LlCombineKernel::kDefault;
            return oneSidedEligible ? LlCombineKernel::k1SidedLsa : LlCombineKernel::kInvalid;
        case LlCombineKernel::k2SidedLamportLsa:
            return lsaEligible ? LlCombineKernel::k2SidedLamportLsa : LlCombineKernel::kDefault;
        case LlCombineKernel::k2SidedLsa:
            return lsaEligible ? LlCombineKernel::k2SidedLsa : LlCombineKernel::kDefault;
        case LlCombineKernel::kNone:
            if (oneSidedEligible) return LlCombineKernel::kAutoLsa;
            return lsaEligible ? LlCombineKernel::k2SidedLsa : LlCombineKernel::kDefault;
        case LlCombineKernel::kCftRm:
        case LlCombineKernel::kCftRmReady:
            return cftCombineEnabled ? enforced_lsa : LlCombineKernel::kDefault;
        case LlCombineKernel::kCftAuto:
            if (!cftCombineEnabled) return LlCombineKernel::kDefault;
            return cftStepTokens > cftReadyThreshold ? LlCombineKernel::kCftRmReady : LlCombineKernel::kCftRm;
        case LlCombineKernel::kAutoLsa:
        case LlCombineKernel::kInvalid:
            break; // Never valid requests; fall through to the assert below.
    }
    EP_HOST_ASSERT(false && "ll_combine_select_kernel: enforced_lsa must be a request-valid value");
    return LlCombineKernel::kInvalid;
}

// For diagnostics: an LlCombineKernel value printed in an error message should read as a name,
// not an opaque int.
inline const char* ll_combine_kernel_name(LlCombineKernel kernel) {
    switch (kernel) {
        case LlCombineKernel::kNone: return "none";
        case LlCombineKernel::kDefault: return "kDefault";
        case LlCombineKernel::k2SidedLsa: return "k2SidedLsa";
        case LlCombineKernel::k1SidedLsa: return "k1SidedLsa";
        case LlCombineKernel::kAutoLsa: return "kAutoLsa";
        case LlCombineKernel::k2SidedLamportLsa: return "k2SidedLamportLsa";
        case LlCombineKernel::kCftRm: return "kCftRm";
        case LlCombineKernel::kCftRmReady: return "kCftRmReady";
        case LlCombineKernel::kCftAuto: return "kCftAuto";
        case LlCombineKernel::kInvalid: return "kInvalid";
    }
    return "<unknown LlCombineKernel>";
}

// Variant-name tag of the geometry the Lamport kernel is compiled for; empty for the other kernels.
inline std::string ll_combine_geometry_name_tag(
    LlCombineKernel kernel, int lamportCtas, int lamportRanks, int lamportLocalExperts) {
    if (kernel != LlCombineKernel::k2SidedLamportLsa) {
        return std::string();
    }
    return "_ctas" + std::to_string(lamportCtas) + "_r" + std::to_string(lamportRanks) + "_le" +
           std::to_string(lamportLocalExperts);
}

// Whether the Lamport kernel compiles for this geometry (its static asserts): whole warps up to one SM's worth, the
// same number of CTAs for every rank, at least one expert per rank.
constexpr bool lamport_combine_geometry_valid(int numCtas, int numWarps, int numRanks, int numLocalExperts) {
    return numWarps >= 1 && numWarps <= combine_smem::kWarpSize && numRanks >= 1 && numCtas >= numRanks &&
           numCtas % numRanks == 0 && numLocalExperts >= 1;
}

inline std::string ll_combine_jit_source(
    bool useLogFmt,
    const char* recipe_literal,
    int hidden,
    int num_topk,
    ncclEpLayout_t layout,
    bool topkIdxIsInt64,
    ncclDataType_t tokenDtype,
    LlCombineKernel kernel,
    ncclDataType_t weightDtype,
    int numThreads,  // launch bound: the launched block size
    int minBlocksPerSm,  // launch bound: resident CTAs per SM
    int lamportCtas,  // Lamport kernel only: the launched grid
    int lamportRanks,  // Lamport kernel only
    int lamportLocalExperts,  // Lamport kernel only: experts per rank
    bool lamportPdl,  // Lamport kernel only: it waits for the kernel before it (JitKernelVariant::programmatic)
    bool elastic = false) {  // LSA kernels only; see CombineParams::elastic
    // Callers must pass a resolved, concrete kernel -- never the sentinels ll_combine_select_kernel
    // returns for "not yet resolved" (kNone) or "enforcement unreachable" (kInvalid), nor the
    // kCftAuto request it resolves; see its doc comment.
    EP_HOST_ASSERT(kernel != LlCombineKernel::kInvalid && kernel != LlCombineKernel::kNone &&
                   kernel != LlCombineKernel::kCftAuto);
    const char* layout_literal = ::nccl_ep::jit::layout_literal(layout);
    const char* weight_type = ::nccl_ep::jit::routing_weight_type_literal(weightDtype);
    const char* topk_type = topkIdxIsInt64 ? "int64_t" : "int32_t";
    const char* token_dtype_literal = ::nccl_ep::jit::token_dtype_literal(tokenDtype);
    const char* elastic_literal = ::nccl_ep::jit::bool_literal(elastic);
    const bool cftCountedPayload = kernel != LlCombineKernel::kCftRmReady;
    std::ostringstream src;
    if (ll_combine_uses_cft(kernel)) src << "#include \"device/ll/ll_combine_cft_lsa.cuh\"\n";
    src << "#include \"device/ll_ep.cuh\"\n"
        << "#include \"device/ll_ep_adapter.cuh\"\n"
        << "\n"
        << "extern \"C\" __launch_bounds__(" << numThreads << ", " << minBlocksPerSm << ")\n"
        << "__global__ void " << kLlCombineJitEntryName << "(\n"
        << "    const __grid_constant__ nccl_ep::ll::combine_kernel_args_t<" << weight_type << "> p) {\n";
    switch (kernel) {
        case LlCombineKernel::kAutoLsa:
            // A real compiled function (ll/ll_combine_lsa.cuh), not string-generated logic -- see
            // its own doc comment for the on-device pick.
            src << "  nccl_ep::ll::combine_kernel_impl_auto_lsa<\n"
                << "      " << hidden << ",\n"
                << "      " << num_topk << ",\n"
                << "      " << kLlCombineMaxUnrolls << ",\n"
                << "      " << topk_type << ",\n"
                << "      " << token_dtype_literal << ",\n"
                << "      " << elastic_literal << ">(p);\n";
            break;
        case LlCombineKernel::k1SidedLsa:
            src << "  nccl_ep::ll::combine_kernel_impl_1sided_lsa<\n"
                << "      " << hidden << ",\n"
                << "      " << num_topk << ",\n"
                << "      " << kLlCombineMaxUnrolls << ",\n"
                << "      " << token_dtype_literal << ",\n"
                << "      " << elastic_literal << ">(\n"
                << "      p.inData, p.inDataWindow, p.inDataWindowOffset, p.dstInfo,\n"
                << "      p.rankMask, p.asyncErrorFlag,\n"
                << "      p.outData,\n"
                << "      p.rdmaBuf,\n"
                << "      p.recvFlagOff, p.combineSync,\n"
                << "      p.waitStats, p.epochState, p.payloadSlotStride, p.signalSlotStride,\n"
                << "      p.readDoneOffBase,\n"
                << "      p.numCombinedTokens, p.handleMaxTokens,\n"
                << "      p.numExperts, p.currRank, p.numRanks,\n"
                << "      p.numWarpGroups, p.numWarpsPerGroup,\n"
                << "      p.phases,\n"
                << "      p.devComm, p.windows, p.timeoutCycles);\n";
            break;
        case LlCombineKernel::k2SidedLsa:
            src << "  nccl_ep::ll::combine_kernel_impl_2sided_lsa<\n"
                << "      " << hidden << ",\n"
                << "      " << num_topk << ",\n"
                << "      " << kLlCombineMaxUnrolls << ",\n"
                << "      " << layout_literal << ",\n"
                << "      " << topk_type << ",\n"
                << "      " << token_dtype_literal << ",\n"
                << "      " << elastic_literal << ",\n"
                << "      " << weight_type << ">(\n"
                << "      p.inData, p.srcInfo,\n"
                << "      static_cast<const " << topk_type << "*>(p.inTopkIdx),\n"
                << "      p.topkWeights,\n"
                << "      p.rankMask, p.asyncErrorFlag,\n"
                << "      p.outData,\n"
                << "      p.rdmaBuf,\n"
                << "      p.sendOff, p.recvOff, p.recvFlagOff,\n"
                << "      p.combineSync,\n"
                << "      p.waitStats, p.epochState, p.payloadSlotStride, p.signalSlotStride,\n"
                << "      p.numCombinedTokens, p.handleMaxTokens,\n"
                << "      p.numExperts, p.currRank, p.numRanks,\n"
                << "      p.numWarpGroups, p.numWarpsPerGroup,\n"
                << "      p.phases, p.zeroCopy,\n"
                << "      p.devComm, p.windows, p.timeoutCycles);\n";
            break;
        case LlCombineKernel::k2SidedLamportLsa:
            src << "  nccl_ep::ll::combine_kernel_impl_2sided_lamport_lsa<\n"
                << "      " << hidden << ",\n"
                << "      " << num_topk << ",\n"
                << "      " << kLlCombineMaxUnrolls << ",\n"
                << "      " << layout_literal << ",\n"
                << "      " << topk_type << ",\n"
                << "      " << token_dtype_literal << ",\n"
                << "      " << weight_type << ",\n"
                << "      " << lamportCtas << ",\n"
                << "      " << numThreads / combine_smem::kWarpSize << ",\n"
                << "      " << lamportRanks << ",\n"
                << "      " << lamportLocalExperts << ",\n"
                << "      " << ::nccl_ep::jit::bool_literal(lamportPdl) << ">(\n"
                << "      p.inData, p.srcInfo,\n"
                << "      static_cast<const " << topk_type << "*>(p.inTopkIdx),\n"
                << "      p.topkWeights,\n"
                << "      p.rankMask, p.asyncErrorFlag,\n"
                << "      p.outData,\n"
                << "      p.rdmaBuf,\n"
                << "      p.combineSync, p.lamport, p.epochState,\n"
                << "      p.numCombinedTokens, p.handleMaxTokens,\n"
                << "      p.currRank,\n"
                << "      p.phases,\n"
                << "      p.devComm, p.windows, p.timeoutCycles);\n";
            break;
        case LlCombineKernel::kCftRm:
        case LlCombineKernel::kCftRmReady:
            src << "  nccl_ep::ll::combine_kernel_impl_cft_rm_lsa<\n"
                << "      " << hidden << ",\n"
                << "      " << num_topk << ",\n"
                << "      " << kLlCombineMaxUnrolls << ",\n"
                << "      " << topk_type << ",\n"
                << "      " << token_dtype_literal << ",\n"
                << "      " << weight_type << ", "
                << ::nccl_ep::jit::bool_literal(cftCountedPayload) << ">(p);\n";
            break;
        case LlCombineKernel::kDefault:
            src << "  nccl_ep::ll::combine_kernel_impl<\n"
                << "      " << weight_type << ",\n"
                << "      " << ::nccl_ep::jit::bool_literal(useLogFmt) << ",\n"
                << "      " << hidden << ",\n"
                << "      " << num_topk << ",\n"
                << "      " << kLlCombineMaxUnrolls << ",\n"
                << "      " << layout_literal << ",\n"
                << "      " << topk_type << ",\n"
                << "      " << token_dtype_literal << ", " << recipe_literal << ">(\n"
                << "      p.inData, p.inGlobalScales, p.srcInfo, p.layoutRange,\n"
                << "      static_cast<const " << topk_type << "*>(p.inTopkIdx),\n"
                << "      p.topkWeights,\n"
                << "      p.rankMask, p.asyncErrorFlag,\n"
                << "      p.outData,\n"
                << "      p.rdmaBuf,\n"
                << "      p.sendOff, p.recvOff, p.recvFlagOff,\n"
                << "      p.waitStats, p.epochState, p.payloadSlotStride, p.signalSlotStride,\n"
                << "      p.numCombinedTokens, p.hidden, p.handleMaxTokens,\n"
                << "      p.numExperts, p.currRank, p.numRanks,\n"
                << "      p.numAttnRanks,\n"
                << "      p.numWarpGroups, p.numWarpsPerGroup,\n"
                << "      p.phases, p.zeroCopy,\n"
                << "      p.devComm, p.windows, p.signalsBase, p.timeoutCycles);\n";
            break;
        case LlCombineKernel::kNone:
        case LlCombineKernel::kInvalid:
        case LlCombineKernel::kCftAuto:
            // Caught by the EP_HOST_ASSERT above; listed only so the switch covers every value.
            EP_HOST_ASSERT(false && "ll_combine_jit_source: kernel must be resolved and valid");
            break;
    }
    src << "}\n";
    return src.str();
}

// JitKernelVariant::runtime_key of a combine program, derived from the raw parameters so the warm-cache launch path
// never has to build the variant-name string. kernel must be resolved. The in-process fast cache keys on identity
// and runtime_key: kCftRm and kCftRmReady share the CFT family identity, so flag 128 alone keeps their programs
// apart when cft_auto alternates them in one process.
// elasticMask is the kernel's kElastic specialization (launch_ll_combine's elasticMask), not the group setting. The
// Lamport geometry is zero for the other kernels, as launch_ll_combine passes it, and lamportPdl (flag 256) is
// set only for a Lamport kernel launched as a programmatic dependent (NCCL_EP_LL_PDL).
inline std::uint64_t ll_combine_runtime_key(
    int hidden, ncclEpLayout_t layout, int num_topk, ncclEpCombQuant_t qrecipe, bool useLogFmt, bool topkIdxIsInt64,
    LlCombineKernel kernel, bool elasticMask, ncclDataType_t tokenDtype, ncclDataType_t weightDtype, int numWarps,
    int minBlocksPerSm, int lamportCtas, int lamportRanks, int lamportLocalExperts, bool lamportPdl) {
    const bool oneSidedLsa = kernel == LlCombineKernel::k1SidedLsa;
    const bool autoLsa = kernel == LlCombineKernel::kAutoLsa;
    const bool lamportLsa = kernel == LlCombineKernel::k2SidedLamportLsa;
    const bool cftRm = ll_combine_uses_cft(kernel);
    const bool cftCountedPayload = kernel != LlCombineKernel::kCftRmReady;
    std::uint64_t key = ::nccl_ep::jit::kRuntimeKeySeed;
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(hidden));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(layout));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(num_topk));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(qrecipe));
    key = ::nccl_ep::jit::runtime_key_mix(
        key, (useLogFmt ? 1u : 0u) | (topkIdxIsInt64 ? 2u : 0u) | (oneSidedLsa ? 4u : 0u) |
            (autoLsa ? 8u : 0u) | (lamportLsa ? 16u : 0u) | (elasticMask ? 32u : 0u) | (cftRm ? 64u : 0u) |
            (cftRm && !cftCountedPayload ? 128u : 0u) | (lamportPdl ? 256u : 0u));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(tokenDtype));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(weightDtype));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(numWarps));  // launch bound
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(minBlocksPerSm));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(lamportCtas));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(lamportRanks));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(lamportLocalExperts));
    return key;
}

template <typename WeightT>
inline ncclResult_t launch_ll_combine(
    bool useLogFmt,
    ncclEpCombQuant_t qrecipe,
    unsigned int device_sm,
    int hidden,
    ncclEpLayout_t layout,
    bool topkIdxIsInt64,
    ncclDataType_t tokenDtype,
    int num_topk,
    int numSms,
    int numWarps,
    int dynamic_smem_bytes,
    LlCombineKernel kernel,
    const combine_kernel_args_t<WeightT>& args,
    cudaStream_t stream,
    bool nucs,
    int minBlocksPerSm,
    bool pdl,  // NCCL_EP_LL_PDL; applies to the Lamport kernel
    bool elastic = false) {
    static_assert(std::is_same_v<WeightT, float> || std::is_same_v<WeightT, __nv_bfloat16>);
    constexpr ncclDataType_t weightDtype = std::is_same_v<WeightT, float> ? ncclFloat32 : ncclBfloat16;
    // kernel is resolved once by the caller (ll_combine_select_kernel, via call_combine) --
    // never re-derived here, so there's exactly one place eligibility is evaluated.
    const bool twoSidedLsa = kernel == LlCombineKernel::k2SidedLsa;
    const bool oneSidedLsa = kernel == LlCombineKernel::k1SidedLsa;
    const bool autoLsa = kernel == LlCombineKernel::kAutoLsa;
    const bool lamportLsa = kernel == LlCombineKernel::k2SidedLamportLsa;
    const bool cftRm = ll_combine_uses_cft(kernel);
    const bool cftCountedPayload = kernel != LlCombineKernel::kCftRmReady;
    const bool anyLsa = twoSidedLsa || oneSidedLsa || autoLsa || lamportLsa || cftRm;
    // Only the kernels with the CTA-local active-rank mask specialize on elasticity.
    const bool elasticMask = elastic && (twoSidedLsa || oneSidedLsa || autoLsa);
    const bool lamportPdl = lamportLsa && pdl;
    // The Lamport kernel is compiled for its grid, rank count and experts per rank. The grid follows from the warps
    // per CTA within a handle (lamport_combine_shape), so a handle compiles no more variants than its shapes.
    int lamportCtas = 0;
    int lamportRanks = 0;
    int lamportLocalExperts = 0;
    if (lamportLsa) {
        if (args.numRanks <= 0 ||
            !lamport_combine_geometry_valid(numSms, numWarps, args.numRanks, args.numExperts / args.numRanks)) {
            std::fprintf(
                stderr,
                "ncclEpCombine: no Lamport combine kernel for a grid of %d CTAs of %d warps, %d ranks and %d experts\n",
                numSms, numWarps, args.numRanks, args.numExperts);
            return ncclInvalidArgument;
        }
        lamportCtas = numSms;
        lamportRanks = args.numRanks;
        lamportLocalExperts = args.numExperts / args.numRanks;
    }

    const char* recipe_literal = anyLsa ? "" : ::nccl_ep::jit::combine_recipe_literal(qrecipe);
    if (!anyLsa && recipe_literal == nullptr) {
        std::fprintf(stderr, "ncclEpCombine: unsupported LL combine recipe %d\n", qrecipe);
        return ncclInvalidArgument;
    }
    static const int variant_identity_default = 0;
    static const int variant_identity_2sided_lsa = 0;
    static const int variant_identity_1sided_lsa = 0;
    static const int variant_identity_auto_lsa = 0;
    static const int variant_identity_lamport_lsa = 0;
    static const int variant_identity_cft_rm = 0;

    ::nccl_ep::jit::JitKernelVariant variant;
    variant.device_sm = static_cast<int>(device_sm);
    variant.propagate_cache_errors = true;
    variant.kernel_family = "ll_combine";
    variant.identity = &variant_identity_default;
    if (cftRm) {
        variant.kernel_family = "ll_combine_cft_rm";
        variant.identity = &variant_identity_cft_rm;
    } else if (oneSidedLsa) {
        variant.kernel_family = "ll_combine_1sided_lsa";
        variant.identity = &variant_identity_1sided_lsa;
    } else if (twoSidedLsa) {
        variant.kernel_family = "ll_combine_2sided_lsa";
        variant.identity = &variant_identity_2sided_lsa;
    } else if (lamportLsa) {
        variant.kernel_family = "ll_combine_2sided_lamport_lsa";
        variant.identity = &variant_identity_lamport_lsa;
    } else if (autoLsa) {
        variant.kernel_family = "ll_combine_auto_lsa";
        variant.identity = &variant_identity_auto_lsa;
    }
    variant.entry_name = kLlCombineJitEntryName;
    variant.runtime_key = ll_combine_runtime_key(
        hidden, layout, num_topk, qrecipe, useLogFmt, topkIdxIsInt64, kernel, elasticMask, tokenDtype, weightDtype,
        numWarps, minBlocksPerSm, lamportCtas, lamportRanks, lamportLocalExperts, lamportPdl);
    variant.num_blocks = numSms;
    // A whole number of warps: the Lamport receive polls and accumulates warp-collectively.
    variant.block_dim = numWarps * 32;
    variant.dynamic_smem_bytes = dynamic_smem_bytes;
    // Cross-check the static smem model against the loaded cubin.
    if (anyLsa) variant.expected_static_smem_bytes = cftRm
        ? combine_smem::kCftStaticSmemBytes : combine_smem::kLsaStaticSmemBytes;
    variant.nucs = nucs;
    if (qrecipe == NCCL_EP_COMB_QUANT_NVFP4) {
        // Recipe validation has already checked toolkit and device support.
        variant.min_sm = 100;
        variant.target_arch = host_device_fp4_target_arch(device_sm);
    }
    // Always cooperative: kDefault/2sided_lsa need it for their grid-wide
    // SEND/RECV sync.
    variant.cooperative = true;
    // A programmatic launch is plain (see launch_dispatch_pull_variant): check that the grid fits the device instead.
    // Assumes that work on other streams leaves room for the grid.
    variant.programmatic = lamportPdl;
    if (variant.programmatic) {
        variant.cooperative = false;
        variant.require_full_residency = true;
    }
    // Pair SMs into clusters of 2 when possible to share distributed SMEM.
    variant.cluster_dim_x = (numSms % 2 == 0) ? 2 : 1;

    std::string error;
    // Warm-cache fast path: launches without materializing variant_name/source.
    ::nccl_ep::jit::JitKernelStatus status = ::nccl_ep::jit::launch_jit_kernel_cached(
        variant, const_cast<combine_kernel_args_t<WeightT>*>(&args), 0, stream, &error);

    std::string variant_name;
    if (status == ::nccl_ep::jit::JitKernelStatus::kDisabled) {
        // Cache miss: build the name + source and take the compile/load path.
        std::string cpsTag;
        if (minBlocksPerSm > 1) {
            cpsTag = "_cps" + std::to_string(minBlocksPerSm);
        }
        std::ostringstream name;
        name << "ll_combine"
             << "_hdim" << hidden << ::nccl_ep::jit::layout_name_tag(layout)
             << "_weights" << static_cast<int>(weightDtype)
             << "_topk" << num_topk
             << (useLogFmt ? "_logfmt" : "")
             << (cftRm ? (cftCountedPayload ? "_cftrm_counted" : "_cftrm_ready") : "")
             << (twoSidedLsa ? "_2sidedlsa" : "")
             << (oneSidedLsa ? "_1sidedlsa" : "")
             << (autoLsa ? "_autolsa" : "")
             << (lamportLsa ? "_lamportlsa" : "")
             << cpsTag
             << ll_combine_geometry_name_tag(kernel, lamportCtas, lamportRanks, lamportLocalExperts)
             << (elasticMask ? "_elastic" : "")
             << (topkIdxIsInt64 ? "_topk64" : "_topk32")
             << ::nccl_ep::jit::token_dtype_name_tag(tokenDtype)
             << (anyLsa ? "" : ::nccl_ep::jit::combine_recipe_name_tag(qrecipe))
             << "_t" << numWarps * 32
             << (lamportPdl ? "_pdl" : "");
        variant_name = name.str();
        const std::string source = ll_combine_jit_source(
            useLogFmt, recipe_literal, hidden, num_topk, layout, topkIdxIsInt64, tokenDtype, kernel, weightDtype,
            numWarps * 32, minBlocksPerSm, lamportCtas, lamportRanks, lamportLocalExperts, lamportPdl, elasticMask);
        variant.variant_name = variant_name;
        variant.source = source;
        status = ::nccl_ep::jit::launch_jit_kernel(
            variant, const_cast<combine_kernel_args_t<WeightT>*>(&args), stream, &error);
    }

    if (status != ::nccl_ep::jit::JitKernelStatus::kLaunched) {
        std::fprintf(stderr, "[nccl_ep jit] LL combine JIT launch failure for %s: %s%s%s\n", variant_name.c_str(),
                     ::nccl_ep::jit::jit_kernel_status_name(status), error.empty() ? "" : ": ",
                     error.empty() ? "" : error.c_str());
        return ncclInternalError;
    }
    return ncclSuccess;
}

} // namespace jit
} // namespace ll
} // namespace nccl_ep
