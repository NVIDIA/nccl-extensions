/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "device/device_primitives.cuh"
#include "device/ll/ll_ep_smem.cuh"
#include "device/ll_ep_adapter.cuh"
#include "device/ll/ll_hier_delivery.cuh"
#include "device/jit/jit_runtime.hpp"
#include "device/jit/jit_source_literals.hpp"
#include "quantization_recipe.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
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

constexpr const char* kLlDispatchJitEntryName = "nccl_ep_jit_ll_dispatch_kernel";

// Selects which device dispatch kernel implementation gets JIT-compiled,
// chosen automatically per call by ll_dispatch_select_algo() below -- callers
// never pick a kernel directly.
//   kDefault:     the general kernel (every recipe/layout, RDMA/GIN capable).
//                 Also the CFT fallback: quantized recipes, partial tiles, expert-major,
//                 non-NVLink groups, and NCCL_EP_LL_CFT_LSA=0.
// The STORE LSA kernels below keep the rank-major wire for either output layout; expert-major
// output is placed from receive staging (no zero-copy, no one-sided combine metadata).
//   k2SidedLsaSimt: STORE LSA-only SIMT kernel, quantization: NONE, FWD or
//                 fused DS_FP8E3M4. Token and scale windows independently bypass
//                 receive staging, selected at runtime.
//   kCftRmLsa:    CFT LSA-only rank-major kernel, NONE or FWD. FWD token and
//                 scale rows are forwarded as opaque bytes (each a multiple of
//                 16 bytes); forwarded scales never use the general CFT kernel,
//                 which stays unpaired with the LSA combine. Warp 0 issues
//                 fabric puts. Sources issue ordinary puts and publish their
//                 counts after completion. Zero-copy output is a JIT
//                 specialization. NCCL_EP_LL_CFT_LSA=0 selects the general
//                 CFT kernel instead.
//   k2SidedLsaTma: TMA-pipelined SEND, NONE, FWD or fused DS_FP8E3M4, with the same
//                 direct-output contract, when CFT is disabled. DSFP8 quantizes
//                 once per token into the existing BF16 stage in place before
//                 issuing peer TMA stores.
enum class LlDispatchAlgo { kDefault, k2SidedLsaSimt, k2SidedLsaTma, kCftRmLsa };

// QUANT_FWD hidden is the physical tensor width, including packed FP4 bytes.
// token_row_bytes takes a logical width and would halve packed FP4 a second time.
// Match the device's kHidden * size_u8<kTokenDtype>() input-stage extent.
inline int ll_dispatch_tma_input_bytes(ncclDataType_t tokenDtype, int hidden) {
    return static_cast<int>(static_cast<size_t>(hidden) * ::nccl_ep::ncclTypeSize(tokenDtype));
}

// Picks the most performant kernel for the configuration; overridable via NCCL_EP_DISPATCH_LSA
// (lsaMode, see NcclEpDispatchLsaMode's doc comment in device/ll_ep_adapter.cuh).
// cftLsa: with CFT, whether the LSA-CFT kernel may be selected (LlCftDispatchSettings::lsa,
// NCCL_EP_LL_CFT_LSA).
inline LlDispatchAlgo ll_dispatch_select_algo(
    bool nvlinkOnly, ncclEpDispQuant_t recipe, ncclEpLayout_t layout, bool cftEnabled,
    NcclEpDispatchLsaMode lsaMode, int hidden, ncclDataType_t tokenDtype,
    int numAttnRanks = 0, bool cftLsa = true) {
    // Explicit override: NCCL_EP_DISPATCH_LSA=universal always forces the general kernel,
    // regardless of eligibility.
    if (lsaMode == NcclEpDispatchLsaMode::kUniversal) {
        return LlDispatchAlgo::kDefault;
    }

    // The STORE/TMA LSA kernels forward QUANT_FWD scales as an opaque trailing payload.
    const bool lsaRecipe = recipe == NCCL_EP_DISP_QUANT_NONE || recipe == NCCL_EP_DISP_QUANT_FWD ||
                           recipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4;
    const bool cftLsaRecipe = recipe == NCCL_EP_DISP_QUANT_NONE || recipe == NCCL_EP_DISP_QUANT_FWD;
    // All LSA paths require complete warp-sized input vector tiles.
    // Partial tiles use the universal kernel, including explicit SIMT/TMA modes.
    const size_t tokenBytes = ::nccl_ep::ncclTypeSize(tokenDtype);
    // A dtype without a wire size has no tile geometry; the host rejects such dtypes before dispatch.
    if (tokenBytes == 0) {
        return LlDispatchAlgo::kDefault;
    }
    const int elemsPerWarp = 32 * static_cast<int>(sizeof(int4)) / static_cast<int>(tokenBytes);
    // CFT: the LSA-CFT specialization unless NCCL_EP_LL_CFT_LSA=0; partial tiles
    // and other recipes keep the general CFT kernel.
    const bool cftUsesLsaKernel = !cftEnabled || (cftLsa && cftLsaRecipe);
    const bool lsaEligible = numAttnRanks == 0 && hidden > 0 && hidden % elemsPerWarp == 0 &&
        cftUsesLsaKernel && nvlinkOnly && (cftEnabled ? cftLsaRecipe : lsaRecipe) &&
        (layout == NCCL_EP_LAYOUT_RANK_MAJOR || (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR && !cftEnabled));

    // CFT owns a separate LSA kernel; both SIMT/TMA overrides retain that
    // selection. STORE keeps its existing SIMT/TMA choice.
    if (lsaEligible && cftEnabled) {
        return LlDispatchAlgo::kCftRmLsa;
    }
    // Prefer TMA for both supported STORE LSA recipes.
    if (lsaEligible && !cftEnabled && lsaMode == NcclEpDispatchLsaMode::kTma) {
        return LlDispatchAlgo::k2SidedLsaTma;
    }
    // Explicit SIMT selection uses the STORE SIMT kernel.
    if (lsaEligible) {
        return LlDispatchAlgo::k2SidedLsaSimt;
    }

    return LlDispatchAlgo::kDefault;
}

// Stage ring of the TMA kernel for a call. Resolved on the host from (hidden, dtype, scale row,
// maxDynamicSmem) only -- see ll/ll_ep_smem.cuh's dispatch_tma_smem namespace doc comment for why
// this must not depend on the call's token count.
inline dispatch_tma_smem::DispatchTmaSmemConfig ll_dispatch_tma_smem_config(
    int hidden, ncclDataType_t tokenDtype, ncclEpDispQuant_t recipe, int scaleBytesPerToken, int numTopk,
    int maxDynamicSmem, int numRanks) {
    // DSFP8 compacts in place; preserve the BF16 stage size and depth.
    // `hidden` is the physical width (fp4x2 rows are H/2 bytes); QUANT_FWD stages add the scale row.
    const int hiddenBytes = ll_dispatch_tma_input_bytes(tokenDtype, hidden) +
        (recipe == NCCL_EP_DISP_QUANT_FWD ? scaleBytesPerToken : 0);
    // The stage holds the wire header, rank-major for either output layout.
    const size_t dispatchHdrSz = get_dispatch_hdr_sz(numTopk, NCCL_EP_LAYOUT_RANK_MAJOR);
    // Reserve syncAndSendCounts's static __shared__ state out of the budget before sizing the
    // dynamic stage ring -- see dispatch_tma_smem::kStaticSmemBytes's doc comment; same split
    // call_combine already applies for combine_smem::kLsaStaticSmemBytes.
    return dispatch_tma_smem::choose_config(
        hiddenBytes, static_cast<int>(dispatchHdrSz), maxDynamicSmem - dispatch_tma_smem::kStaticSmemBytes,
        numRanks);
}

// The kernel a call launches: ll_dispatch_select_algo, except that a call whose TMA stage ring
// cannot fit takes the SIMT LSA kernel: same recipes, wire, buffer layout and direct output, no
// stage ring.
inline LlDispatchAlgo ll_dispatch_launch_algo(
    bool nvlinkOnly, ncclEpDispQuant_t recipe, ncclEpLayout_t layout, bool cftEnabled,
    NcclEpDispatchLsaMode lsaMode, int hidden, ncclDataType_t tokenDtype, int numAttnRanks,
    int scaleBytesPerToken, int numTopk, int maxDynamicSmem, int numRanks, bool cftLsa) {
    const LlDispatchAlgo algo = ll_dispatch_select_algo(
        nvlinkOnly, recipe, layout, cftEnabled, lsaMode, hidden, tokenDtype, numAttnRanks, cftLsa);
    if (algo == LlDispatchAlgo::k2SidedLsaTma &&
        !ll_dispatch_tma_smem_config(
             hidden, tokenDtype, recipe, scaleBytesPerToken, numTopk, maxDynamicSmem, numRanks).feasible) {
        return LlDispatchAlgo::k2SidedLsaSimt;
    }
    return algo;
}

// Says once per process that a TMA selection launched the SIMT kernel (ll_dispatch_launch_algo).
inline void ll_dispatch_log_simt_fallback(int hidden, int numTopk, int maxDynamicSmem) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(
            stderr,
            "[nccl_ep] LL dispatch: the TMA stage ring does not fit the shared memory of a block (hidden=%d, "
            "top-k=%d, limit=%d bytes); using the SIMT LSA kernel. Logged once per process.\n",
            hidden, numTopk, maxDynamicSmem);
    }
}

// LlFlatPlacement as a template argument of the dispatch kernels and as a variant-name tag.
inline const char* ll_flat_placement_literal(LlFlatPlacement flatPlacement) {
    switch (flatPlacement) {
    case LlFlatPlacement::kPrefix:
        return "nccl_ep::ll::LlFlatPlacement::kPrefix";
    case LlFlatPlacement::kAtomic:
        return "nccl_ep::ll::LlFlatPlacement::kAtomic";
    case LlFlatPlacement::kRankOrder:
        return "nccl_ep::ll::LlFlatPlacement::kRankOrder";
    default:
        return "nccl_ep::ll::LlFlatPlacement::kNone";
    }
}

inline const char* ll_flat_placement_name_tag(LlFlatPlacement flatPlacement) {
    switch (flatPlacement) {
    case LlFlatPlacement::kPrefix:
        return "_flatprefix";
    case LlFlatPlacement::kAtomic:
        return "_flatatomic";
    case LlFlatPlacement::kRankOrder:
        return "_rankorder";
    default:
        return "";
    }
}

// The placement a call compiles in. kernelDefault (NCCL_EP_LL_FLAT_PLACEMENT unset, flat only): atomic on the
// general kernel, where prefix waits for the counts of the preceding sources, and prefix on the LSA kernels.
// The STORE LSA kernels order the atomic cursor reset behind the wait for the rank's own count, which a rank
// masked on itself skips: with a rank mask they place by prefix, which has no per-call state to reset.
// kRankOrder is its own variant on the LSA-CFT kernel only: on the others kPrefix is the same code.
inline LlFlatPlacement ll_dispatch_flat_placement(
    LlFlatPlacement requested, bool kernelDefault, bool rankMask, LlDispatchAlgo algo) {
    if (requested == LlFlatPlacement::kRankOrder && algo != LlDispatchAlgo::kCftRmLsa) {
        return LlFlatPlacement::kPrefix;
    }
    const bool flat = requested == LlFlatPlacement::kPrefix || requested == LlFlatPlacement::kAtomic;
    if (kernelDefault && flat) {
        if (algo == LlDispatchAlgo::kDefault) {
            requested = LlFlatPlacement::kAtomic;
        } else {
            requested = LlFlatPlacement::kPrefix;
        }
    }
    if (requested == LlFlatPlacement::kAtomic && rankMask &&
        (algo == LlDispatchAlgo::k2SidedLsaSimt || algo == LlDispatchAlgo::k2SidedLsaTma)) {
        return LlFlatPlacement::kPrefix;
    }
    return requested;
}

// Says once per process that a requested atomic placement runs as prefix (ll_dispatch_flat_placement).
inline void ll_dispatch_log_flat_prefix_fallback() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(
            stderr,
            "[nccl_ep] LL dispatch: NCCL_EP_LL_FLAT_PLACEMENT=atomic is ignored on the LSA store and TMA kernels of a "
            "group with a rank mask; the flat LL output uses prefix. Logged once per process.\n");
    }
}

// Forwarded scales use CFT only on the LSA kernel: token and scale rows are
// opaque bytes, each a multiple of 16 bytes (TMA and fabric puts). Every other
// forwarded-scales dispatch keeps the STORE path. The general CFT kernel is
// excluded to keep its selection from before the signal cells carried epoch
// tags (the LSA combine pairing).
inline bool ll_dispatch_cft_forward_supported(
    ncclEpDispQuant_t recipe, ncclDataType_t tokenDtype, int hidden, size_t scaleBytesPerToken,
    LlDispatchAlgo cftAlgo) {
    return recipe == NCCL_EP_DISP_QUANT_FWD && cftAlgo == LlDispatchAlgo::kCftRmLsa &&
        ll_cft_forward_rows_supported(
            static_cast<size_t>(hidden > 0 ? hidden : 0) * ::nccl_ep::ncclTypeSize(tokenDtype),
            scaleBytesPerToken);
}

// Zero-copy CFT is implemented only by the LSA kernel. Keep public binding
// validation tied to the same selector used by cold and warm JIT launches.
inline bool ll_dispatch_cft_zero_copy_supported(
    bool nvlinkOnly, ncclEpDispQuant_t recipe, ncclEpLayout_t layout,
    NcclEpDispatchLsaMode lsaMode, int hidden, ncclDataType_t tokenDtype, bool cftLsa = true) {
    const bool payloadSupported =
        (recipe == NCCL_EP_DISP_QUANT_NONE &&
         (tokenDtype == ncclBfloat16 || tokenDtype == ncclFloat16)) ||
        recipe == NCCL_EP_DISP_QUANT_FWD;
    return payloadSupported &&
        ll_dispatch_select_algo(nvlinkOnly, recipe, layout, /*cftEnabled=*/true,
                                lsaMode, hidden, tokenDtype, /*numAttnRanks=*/0, cftLsa) ==
            LlDispatchAlgo::kCftRmLsa;
}

// Caller-owned int32 expert IDs need only scalar alignment. The vector tail
// stores are legal only when every row has the corresponding vector alignment.
inline bool ll_cft_scalar_id_tail_needed(int numTopk, const int32_t* outputIds) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(outputIds);
    // lsaCftFillStaleRows: 16-byte vectors when top-k is a multiple of four,
    // 8-byte vectors for another even top-k, scalars otherwise.
    return (numTopk % 4 == 0 && (address & 15u) != 0) ||
        (numTopk % 4 != 0 && numTopk % 2 == 0 && (address & 7u) != 0);
}

inline std::string ll_dispatch_jit_source(
    const DispatchKernelSpec& kernel_spec,
    int hidden,
    int num_topk,
    ncclEpLayout_t layout,
    bool nvlinkOnly,
    bool topkIdxIsInt64,
    ncclDataType_t tokenDtype,
    LlDispatchAlgo algo,
    bool compactQuant,
    bool stageQuant,
    bool cftEnabled,
    bool rankOwnsExperts,
    bool rankOwnsTokens,
    int numTmaStages,
    int numTmaQuantWarps,
    bool recordDstInfo,
    bool cftZeroCopy,
    bool cftCountedPayload,
    int cftNumWarps,
    int cftNumRanks,
    int cftNumLocalExperts,
    int cftNumWarpsPerGroup,
    int cftRecvLanesPerRank,
    int cftTinyNumSms,
    int cftPhases,
    int cftRecvTopkIdxKind,
    int cftRecvRowsPerWarp,
    int cftMaskWords,
    ncclDataType_t weightDtype,
    LlFlatPlacement flatPlacement,
    bool cftPdl,  // LSA-CFT only: the kernel waits for the kernel before it (JitKernelVariant::programmatic)
    bool cftLamportHdr,
    bool cftEmptyCounted = false,
    bool cftScalarIdTail = false,
    int cftTailFillCtas = 0,
    bool cftMixedSources = false,
    bool cftCountCta = false,
    int cftDestSplit = 1,
    int cftScaleBytes = 0,
    int cftRecvOnlyCtas = 0) {
    const char* flat_literal = ll_flat_placement_literal(flatPlacement);
    const char* layout_literal = ::nccl_ep::jit::layout_literal(layout);
    const char* weight_type = ::nccl_ep::jit::routing_weight_type_literal(weightDtype);
    const char* topk_type = topkIdxIsInt64 ? "int64_t" : "int32_t";
    const char* token_dtype_literal = ::nccl_ep::jit::token_dtype_literal(tokenDtype);

    int blockThreads = 1024;
    if (algo == LlDispatchAlgo::kCftRmLsa) {
        blockThreads = cftNumWarps * 32;
    } else if (compactQuant) {
        blockThreads = kLlDsFp8CompactWarps * 32;
    }

    // CFT LSA owns its header; other families use the umbrella include.
    std::ostringstream src;
    src << (algo == LlDispatchAlgo::kCftRmLsa
                ? "#include \"device/ll/ll_dispatch_cft_lsa.cuh\"\n"
                : "#include \"device/ll_ep.cuh\"\n")
        << "#include \"device/ll_ep_adapter.cuh\"\n"
        << "\n"
        << "extern \"C\" __launch_bounds__("
        << blockThreads
        << ", 1)\n"
        << "__global__ void " << kLlDispatchJitEntryName << "(\n"
        << "    const __grid_constant__ nccl_ep::ll::dispatch_kernel_args_t<" << weight_type << "> p) {\n";
    // Row cache of the CFT combine: one entry (rows and identity) per parity copy, kept by block 0 thread 0 of
    // every launch with a send phase. Any SEND retires the entries of its handle, including STORE and LSA-CFT.
    // A CFT kernel also writes the rows of its parity copy, the bank of its LL epoch, so it retires that entry
    // whoever owns it; eligible CFT families republish it after their dispatch body completes. The body may have
    // advanced the epoch by then, so the bank is read here. No advance of this kernel can precede this load:
    // block 0 thread 0 makes it, or takes part in the barrier or election ahead of it, in every kernel below.
    // A programmatic dependent (cftPdl) starts while the kernel before it may still run, and that kernel may
    // advance the epoch and read or write the row cache: the thread waits for it first, as the body does ahead
    // of its own epoch load. The second wait of that thread in the body returns at once.
    const bool cftWritesRows = cftEnabled || algo == LlDispatchAlgo::kCftRmLsa;
    if (cftWritesRows) {
        src << "  unsigned cftRowsBank = 0;\n"
            << "  if ((p.phases & LOW_LATENCY_SEND_PHASE) && blockIdx.x == 0 && threadIdx.x == 0 && p.cft.returnRowsState) {\n";
        if (cftPdl) {
            src << "    nccl_ep::grid_dependency_wait();\n";
        }
        src << "    cftRowsBank = static_cast<unsigned>(p.epochState->epoch & 1);\n"
            << "    p.cft.returnRowsState[cftRowsBank].owner = 0;\n"
            << "    if (p.cft.returnRowsState[cftRowsBank ^ 1].owner == p.cft.returnRowsOwner)\n"
            << "      p.cft.returnRowsState[cftRowsBank ^ 1].owner = 0;\n"
            << "  }\n";
    } else {
        src << "  if ((p.phases & LOW_LATENCY_SEND_PHASE) && blockIdx.x == 0 && threadIdx.x == 0 && p.cft.returnRowsState) {\n"
            << "    for (int bank = 0; bank < 2; ++bank)\n"
            << "      if (p.cft.returnRowsState[bank].owner == p.cft.returnRowsOwner)\n"
            << "        p.cft.returnRowsState[bank].owner = 0;\n"
            << "  }\n";
    }
    switch (algo) {
    case LlDispatchAlgo::k2SidedLsaTma:
        src << "  nccl_ep::ll::dispatch_kernel_impl_2sided_lsa_tma<\n"
            << "      " << weight_type << ",\n"
            << "      " << kernel_spec.recipe_source_literal << ",\n"
            << "      " << hidden << ",\n"
            << "      " << num_topk << ",\n"
            << "      " << numTmaStages << ",\n"
            << "      " << topk_type << ",\n"
            << "      " << token_dtype_literal << ",\n"
            << "      " << numTmaQuantWarps << ",\n"
            << "      " << ::nccl_ep::jit::bool_literal(recordDstInfo) << ",\n"
            << "      " << layout_literal << ",\n"
            << "      " << flat_literal << ">(p);\n";
        break;
    case LlDispatchAlgo::k2SidedLsaSimt:
        src << "  nccl_ep::ll::dispatch_kernel_impl_2sided_lsa_simt<\n"
            << "      " << weight_type << ",\n"
            << "      " << kernel_spec.recipe_source_literal << ",\n"
            << "      " << hidden << ",\n"
            << "      " << num_topk << ",\n"
            << "      " << topk_type << ",\n"
            << "      " << token_dtype_literal << ", " << (stageQuant ? "true" : "false") << ",\n"
            << "      " << ::nccl_ep::jit::bool_literal(recordDstInfo) << ",\n"
            << "      " << layout_literal << ",\n"
            << "      " << flat_literal << ">(p);\n";
        break;
    case LlDispatchAlgo::kCftRmLsa:
        src << "  nccl_ep::ll::dispatch_kernel_impl_cft_rm_lsa<\n"
            << "      " << weight_type << ",\n"
            << "      " << hidden << ",\n"
            << "      " << num_topk << ",\n"
            << "      " << topk_type << ",\n"
            << "      " << token_dtype_literal << ",\n"
            << "      " << ::nccl_ep::jit::bool_literal(cftZeroCopy) << ", "
            << ::nccl_ep::jit::bool_literal(cftCountedPayload);
        src << ", " << cftMaskWords
            << ", " << cftNumWarps
            << ", " << cftNumRanks
            << ", " << cftNumLocalExperts
            << ", " << cftNumWarpsPerGroup
            << ", " << cftRecvLanesPerRank
            << ", " << cftTinyNumSms
            << ", " << cftPhases
            << ", static_cast<ncclEpExpertIdKind_t>(" << cftRecvTopkIdxKind << ")"
            << ", " << cftRecvRowsPerWarp
            << ", " << flat_literal;
        // Trailing defaulted template arguments: emit only as far as needed, so
        // unchanged variants keep their original source text. PDL and then the Lamport headers are the last ones.
        if (cftEmptyCounted || cftScalarIdTail || cftTailFillCtas > 0 || cftMixedSources || cftCountCta ||
            cftScaleBytes > 0 || cftPdl || cftLamportHdr) {
            src << ", " << ::nccl_ep::jit::bool_literal(cftEmptyCounted);
        }
        if (cftScalarIdTail || cftTailFillCtas > 0 || cftMixedSources || cftCountCta || cftScaleBytes > 0 || cftPdl ||
            cftLamportHdr) {
            src << ", " << ::nccl_ep::jit::bool_literal(cftScalarIdTail);
        }
        if (cftTailFillCtas > 0 || cftMixedSources || cftCountCta || cftScaleBytes > 0 || cftPdl || cftLamportHdr) {
            src << ", " << cftTailFillCtas;
        }
        if (cftMixedSources || cftCountCta || cftScaleBytes > 0 || cftPdl || cftLamportHdr) {
            src << ", " << ::nccl_ep::jit::bool_literal(cftMixedSources);
        }
        if (cftCountCta || cftScaleBytes > 0 || cftPdl || cftLamportHdr) {
            src << ", " << ::nccl_ep::jit::bool_literal(cftCountCta);
        }
        if ((cftCountCta && cftDestSplit > 1) || cftScaleBytes > 0 || cftRecvOnlyCtas > 0 || cftPdl || cftLamportHdr) {
            src << ", " << cftDestSplit;
        }
        if (cftScaleBytes > 0 || cftRecvOnlyCtas > 0 || cftPdl || cftLamportHdr) {
            // Forwarded scales: the recipe and the caller's scale row in bytes.
            src << ", " << kernel_spec.recipe_source_literal << ", " << cftScaleBytes;
        }
        if (cftRecvOnlyCtas > 0 || cftPdl || cftLamportHdr) {
            src << ", " << cftRecvOnlyCtas;
        }
        if (cftPdl || cftLamportHdr) {
            src << ", " << ::nccl_ep::jit::bool_literal(cftPdl);
        }
        if (cftLamportHdr) {
            src << ", true";
        }
        src << ">(p);\n";
        break;
    case LlDispatchAlgo::kDefault:
        src << "  nccl_ep::ll::dispatch_kernel_impl<\n"
            << "      " << weight_type << ",\n"
            << "      " << kernel_spec.recipe_source_literal << ",\n"
            << "      " << hidden << ",\n"
            << "      " << num_topk << ",\n"
            << "      " << layout_literal << ",\n"
            << "      " << ::nccl_ep::jit::bool_literal(nvlinkOnly) << ",\n"
            << "      " << topk_type << ",\n"
            << "      " << token_dtype_literal << ",\n"
            << "      " << kernel_spec.scale_type_literal << ",\n"
            << "      " << ::nccl_ep::jit::bool_literal(cftEnabled) << ", "
            << ::nccl_ep::jit::bool_literal(stageQuant) << ", "
            << ::nccl_ep::jit::bool_literal(rankOwnsExperts) << ", "
            << ::nccl_ep::jit::bool_literal(rankOwnsTokens) << ", "
            << flat_literal << ">(p);\n";
        break;
    }
    if (cftEnabled && layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
        (algo == LlDispatchAlgo::kDefault || algo == LlDispatchAlgo::kCftRmLsa)) {
        // The next ordered kernel observes counts only after every dispatch CTA finishes.
        src << "  if ((p.phases & LOW_LATENCY_SEND_PHASE) && blockIdx.x == 0 && threadIdx.x == 0 && p.cft.returnRowsState) {\n"
            << "    p.cft.returnRowsState[cftRowsBank].numTokens = p.numTokens;\n"
            << "    p.cft.returnRowsState[cftRowsBank].owner = p.cft.returnRowsOwner;\n"
            << "  }\n";
    }
    src << "}\n";
    return src.str();
}

template <typename WeightT>
inline ncclResult_t launch_ll_dispatch(
    int hidden,
    unsigned int device_sm,
    ncclEpLayout_t layout,
    bool nvlinkOnly,
    bool topkIdxIsInt64,
    const DispatchKernelSpec& kernel_spec,
    ncclDataType_t tokenDtype,
    ncclEpDispQuant_t recipe,
    int num_topk,
    int numSms,
    int numWarps,
    bool stageQuant,
    int cft_smem_bytes,
    NcclEpDispatchLsaMode lsaMode,
    int tmaQuantWarps,
    int maxDynamicSmem,
    bool recordDstInfo,
    bool cftZeroCopy,
    const dispatch_kernel_args_t<WeightT>& args,
    cudaStream_t stream,
    bool nucs,
    bool* dstInfoDisqualifiedOut,
    int cftMaskWords,
    int* selectedAlgoOut,
    LlFlatPlacement flatPlacement,
    bool flatKernelDefault,
    int* flatPlacementOut,
    bool pdl,  // NCCL_EP_LL_PDL; applies to the LSA-CFT kernels
    LlCftDispatchLaunch* cftLaunchOut = nullptr,
    bool* cftCompactNotResidentOut = nullptr,
    bool cftLsa = true,
    bool* resolvedCftOut = nullptr) {
    static_assert(std::is_same_v<WeightT, float> || std::is_same_v<WeightT, __nv_bfloat16>);
    constexpr ncclDataType_t weightDtype = std::is_same_v<WeightT, float> ? ncclFloat32 : ncclBfloat16;
    const bool cftEnabled = cft_smem_bytes != 0;
    // The flat and compact rank-major outputs are staged and rank-major, on a rank that owns tokens and experts;
    // their 1-sided combine is rejected by ncclEpCombine.
    if (flatPlacement != LlFlatPlacement::kNone &&
        (layout != NCCL_EP_LAYOUT_RANK_MAJOR || args.numAttnRanks != 0 || recordDstInfo || cftZeroCopy ||
         args.recvDataWindow != ncclWindow_t{} || args.rcvScalesWin != ncclWindow_t{} || args.flatState == nullptr)) {
        std::fprintf(stderr, "ncclEpDispatch: the %s output needs a staged rank-major LL dispatch\n",
                     flatPlacement == LlFlatPlacement::kRankOrder ? "compact rank-major" : "flat");
        return ncclInvalidUsage;
    }
    const LlDispatchAlgo algo = ll_dispatch_launch_algo(
        nvlinkOnly, recipe, layout, cftEnabled, lsaMode, hidden, tokenDtype, args.numAttnRanks,
        args.scaleBytesPerToken, num_topk, maxDynamicSmem, args.numRanks, cftLsa);
    if (selectedAlgoOut != nullptr) {
        *selectedAlgoOut = static_cast<int>(algo);
    }
    // A STORE selection in TMA mode is the TMA kernel unless its stage ring cannot fit.
    if (algo == LlDispatchAlgo::k2SidedLsaSimt && lsaMode == NcclEpDispatchLsaMode::kTma) {
        ll_dispatch_log_simt_fallback(hidden, num_topk, maxDynamicSmem);
    }
    const bool atomicRequested = flatPlacement == LlFlatPlacement::kAtomic;
    flatPlacement = ll_dispatch_flat_placement(flatPlacement, flatKernelDefault, args.rankMask != nullptr, algo);
    if (atomicRequested && flatPlacement == LlFlatPlacement::kPrefix) {
        ll_dispatch_log_flat_prefix_fallback();
    }
    if (flatPlacementOut != nullptr) {
        *flatPlacementOut = static_cast<int>(flatPlacement);
    }
    // Only rank-major STORE LSA kernels record one-sided-combine metadata.
    // Preserve any disqualification already established by the caller.
    *dstInfoDisqualifiedOut = *dstInfoDisqualifiedOut || layout != NCCL_EP_LAYOUT_RANK_MAJOR ||
        (algo != LlDispatchAlgo::k2SidedLsaSimt && algo != LlDispatchAlgo::k2SidedLsaTma);
    const bool twoSidedLsaSimt = algo == LlDispatchAlgo::k2SidedLsaSimt;
    const bool cftRmLsa = algo == LlDispatchAlgo::kCftRmLsa;
    const int cftScaleBytes = cftRmLsa && recipe == NCCL_EP_DISP_QUANT_FWD ? args.scaleBytesPerToken : 0;
    const bool cftPdl = cftRmLsa && pdl;
    if (cftRmLsa && recipe == NCCL_EP_DISP_QUANT_FWD &&
        !ll_cft_forward_rows_supported(static_cast<size_t>(hidden) * ::nccl_ep::ncclTypeSize(tokenDtype),
                                       static_cast<size_t>(cftScaleBytes))) {
        std::fprintf(stderr, "[nccl_ep jit] CFT forwarded token and scale rows must be multiples of 16 bytes\n");
        return ncclInvalidArgument;
    }
    const bool twoSidedLsaTma = algo == LlDispatchAlgo::k2SidedLsaTma;
    const bool rankOwnsExperts = args.numAttnRanks == 0 || args.currRank >= args.numAttnRanks;
    const bool rankOwnsTokens = args.numAttnRanks == 0 || args.currRank < args.numAttnRanks;
    const bool tmaQuant = twoSidedLsaTma && recipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4;
    // Non-quantizing variants have no TMA quantization workers. Keep their
    // specialization independent of the DSFP8 TMA tuning knob.
    const int numTmaQuantWarps = tmaQuant ? tmaQuantWarps : 0;
    if (tmaQuant && (numTmaQuantWarps < dispatch_tma_smem::kMinQuantWarps ||
                     numTmaQuantWarps > dispatch_tma_smem::kMaxQuantWarps)) {
        std::fprintf(stderr, "[nccl_ep jit] LL TMA quantization worker count must be %d..%d (got %d).\n",
                     dispatch_tma_smem::kMinQuantWarps, dispatch_tma_smem::kMaxQuantWarps, numTmaQuantWarps);
        return ncclInvalidArgument;
    }
    const int requiredTmaWarps = dispatch_tma_smem::kControlWarps + numTmaQuantWarps +
                                dispatch_tma_smem::kCleanupWarps;
    if (tmaQuant && numWarps < requiredTmaWarps) {
        std::fprintf(stderr, "[nccl_ep jit] LL TMA quantization needs %d CTA warps (got %d).\n",
                     requiredTmaWarps, numWarps);
        return ncclInvalidArgument;
    }
    // General CFT zero-copy is separate from the LSA implementation. Reject
    // it before both cache paths, including receive-only continuations.
    if (cftZeroCopy && (!cftEnabled || !cftRmLsa)) {
        std::fprintf(stderr, "ncclEpDispatch: CFT zero-copy output needs the LSA-CFT dispatch kernel\n");
        return ncclInvalidUsage;
    }
    // Specialize the local sender; each received source still carries its own put form.
    const bool cftCountedPayload = cftRmLsa && args.cft.countedPayload != 0;
    // Lamport headers (call_dispatch decides, ll_lsa_cft_lamport_off_reason): the receive groups run in their own
    // CTAs behind the grid below, no fill-only CTAs are launched, and the grid is sized for the handle's token
    // bound: a source without tokens runs the same kernel.
    const bool cftLamportHdr = cftRmLsa && args.cft.lamportHdr != 0;
    if (cftLamportHdr && !(cftCountedPayload && cftZeroCopy && args.numTokens <= args.handleMaxTokens)) {
        std::fprintf(stderr,
                     "ncclEpDispatch: Lamport headers need the compact counted zero-copy kernel and at most %d tokens "
                     "(counted %d, zero-copy %d, %d tokens)\n",
                     args.handleMaxTokens, static_cast<int>(cftCountedPayload), static_cast<int>(cftZeroCopy),
                     args.numTokens);
        return ncclInvalidArgument;
    }
    const int cftGridTokens = cftLamportHdr ? args.handleMaxTokens : args.numTokens;
    const bool cftEmptyCounted = cftCountedPayload && !cftLamportHdr && args.numTokens == 0;
    // Only the compact counted kernel fills unused ID rows with vector stores
    // in its receive and tail-fill paths; the general kernel's send-phase pass
    // tests the output alignment at run time.
    const bool cftScalarIdTail = cftCountedPayload &&
        ll_cft_scalar_id_tail_needed(num_topk, args.outRecvTopkIdx);
    // A compact counted launch has the count CTA, one CTA per token and
    // destination split part (one control CTA for an empty source),
    // receive-only CTAs up to a requested floor, and fill-only CTAs for a
    // large unused tail of the caller's output extent.
    // call_dispatch chooses all of it with the launch grid
    // (ll_lsa_cft_compact_launch); check that choice against what the kernel
    // needs before building it.
    const bool cftCountCta = cftCountedPayload && args.cft.countCta != 0;
    const int cftDestSplit = cftCountedPayload ? args.cft.destSplit : 1;
    const int cftRecvOnlyCtas = cftCountedPayload ? args.cft.recvOnlyCtas : 0;
    const int cftTailFillCtas = cftCountedPayload && !cftLamportHdr ? args.cft.tailFillCtas : 0;
    if (cftCountedPayload) {
        const bool fullPhases = args.phases == (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
        const LlCftCompactLaunch launch{
            true, cftCountCta, cftDestSplit, numSms, cftRecvOnlyCtas, args.numWarpGroups, args.numWarpsPerGroup,
            numWarps, cftTailFillCtas, (cftCountCta ? 1 : 0) + numSms + cftRecvOnlyCtas + cftTailFillCtas};
        const char* reason = ll_lsa_cft_compact_launch_error(
            launch, cftGridTokens, args.numRanks, cft_smem_bytes, fullPhases);
        if (reason == nullptr && !cftZeroCopy) {
            reason = "the compact counted kernel needs zero-copy output";
        }
        if (reason == nullptr && cftTailFillCtas > 0 &&
            (args.cft.unusedTopkRowsFill == nullptr || args.outRecvTopkIdx == nullptr)) {
            reason = "fill-only CTAs need the ID output and the group's fill request state";
        }
        if (reason != nullptr) {
            std::fprintf(stderr,
                         "ncclEpDispatch: invalid compact LL CFT launch: %s (%d tokens, %d ranks, %d token CTAs, "
                         "%d warp groups x %d warps in a CTA of %d warps, count CTA %d, destination split %d, "
                         "%d receive-only CTAs, %d fill-only CTAs, %d bytes of shared memory, phases %d)\n",
                         reason, args.numTokens, args.numRanks, numSms, args.numWarpGroups, args.numWarpsPerGroup,
                         numWarps, static_cast<int>(cftCountCta), cftDestSplit, cftRecvOnlyCtas, cftTailFillCtas,
                         cft_smem_bytes, args.phases);
            return ncclInvalidArgument;
        }
    }
    int cftNumRanks = 0;
    int cftNumLocalExperts = 0;
    int cftNumWarpsPerGroup = 0;
    int cftRecvLanesPerRank = 0;
    if (cftRmLsa) {
        if (args.numRanks <= 0 || args.numExperts <= 0 || args.numExperts % args.numRanks != 0 ||
            args.numWarpGroups <= 0 || args.numWarpsPerGroup <= 0 ||
            args.numWarpGroups * args.numWarpsPerGroup != numWarps) {
            std::fprintf(stderr,
                         "ncclEpDispatch: invalid LL LSA-CFT geometry (ranks %d, experts %d, warp groups %d x %d warps, "
                         "%d warps in the block)\n",
                         args.numRanks, args.numExperts, args.numWarpGroups, args.numWarpsPerGroup, numWarps);
            return ncclInvalidArgument;
        }
        cftNumRanks = args.numRanks;
        cftNumLocalExperts = args.numExperts / args.numRanks;
        cftNumWarpsPerGroup = args.numWarpsPerGroup;
        cftRecvLanesPerRank = args.cft.recvLanesPerRank > 0
            ? args.cft.recvLanesPerRank
            : cftNumLocalExperts;
        if (cftRecvLanesPerRank <= 0 || cftRecvLanesPerRank > cftNumLocalExperts) {
            std::fprintf(stderr, "ncclEpDispatch: invalid LL LSA-CFT receive lanes per rank %d (local experts %d)\n",
                         cftRecvLanesPerRank, cftNumLocalExperts);
            return ncclInvalidArgument;
        }
    }
    // Burn the exact tiny counted grid into the JIT specialization.  Besides
    // compiling out the one-token/multi-token/large-round branches, this lets
    // the kernel replace per-destination slot atomics with a bounded routing
    // scan for the two- and four-token cases.  Larger grids keep one shared
    // runtime specialization rather than producing a cubin per batch size.
    // With Lamport headers the grid can exceed the tokens of the call: only a full batch takes the tiny grid.
    const int cftTinyNumSms = cftDestSplit > 1 || (cftLamportHdr && args.numTokens < numSms)
        ? 0
        : ll_lsa_cft_tiny_num_sms(cftCountedPayload, numSms, args.numRanks);
    const int cftPhases = cftRmLsa ? args.phases : 0;
    const int cftRecvTopkIdxKind = cftRmLsa
        ? static_cast<int>(args.recvTopkIdxKind)
        : 0;
    if (cftRmLsa &&
        (cftPhases <= 0 || cftPhases > (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE) ||
         (cftRecvTopkIdxKind != NCCL_EP_EXPERT_ID_LOCAL &&
          cftRecvTopkIdxKind != NCCL_EP_EXPERT_ID_GLOBAL))) {
        std::fprintf(stderr, "ncclEpDispatch: invalid LL LSA-CFT phases %d or receive expert ID kind %d\n",
                     cftPhases, cftRecvTopkIdxKind);
        return ncclInvalidArgument;
    }
    // Preserve the eight receive warps per source while optionally dividing
    // each warp into independent row groups. This increases row-level work
    // without reducing source parallelism or changing launch/resource geometry.
    const int cftRecvRowsPerWarp = ll_lsa_cft_select_recv_rows_per_warp(
        cftCountedPayload, cftZeroCopy, num_topk,
        ll_lsa_cft_default_recv_rows_per_warp(cftGridTokens));
    // A peer of this group may run the other LSA-CFT kernel in the same
    // operation (see ll_lsa_cft_mixed_sources); both receive paths then decode
    // each source's form.
    const bool cftMixedSources = cftRmLsa && cftZeroCopy && args.cft.mixedSources != 0;
    // Keep the compact thread limit with a one-block launch bound: repeated
    // single- and multi-node tuning did not favor the tighter register budget.
    const bool compactQuant = stageQuant && numWarps <= kLlDsFp8CompactWarps;

    // Validate before either cache path. Mask width never changes the grid,
    // warp grouping, launch bound or dynamic carve; it requires only that
    // every token owned by a CTA has a bit. Only the LSA-CFT kernel has a mask.
    if (cftRmLsa
            ? (ll_lsa_cft_mask_words(cftMaskWords * 64) != cftMaskWords ||
               args.numTokens < 0 || args.numTokens > args.groupTokenCapacity ||
               ll_lsa_cft_tokens_per_cta(args.numTokens, numSms) > cftMaskWords * 64)
            : cftMaskWords != 0) {
        std::fprintf(stderr, "ncclEpDispatch: invalid LL token mask width %d (LSA-CFT %d, %d tokens, %d CTAs)\n",
                     cftMaskWords, static_cast<int>(cftRmLsa), args.numTokens, numSms);
        return ncclInvalidArgument;
    }

    if ((twoSidedLsaTma || twoSidedLsaSimt) && recipe == NCCL_EP_DISP_QUANT_FWD &&
        (args.scaleBytesPerToken <= 0 || args.scaleBytesPerToken % sizeof(int4) != 0)) {
        std::fprintf(stderr, "ncclEpDispatch: LL forwarded scale row of %d bytes is not a positive multiple of %zu\n",
                     args.scaleBytesPerToken, sizeof(int4));
        return ncclInvalidArgument;
    }

    int numTmaStages = 0;
    int tmaDynamicSmemBytes = 0;
    if (twoSidedLsaTma) {
        const int maxDynamicSmemForTma = maxDynamicSmem - dispatch_tma_smem::kStaticSmemBytes;
        const auto smemConfig = ll_dispatch_tma_smem_config(
            hidden, tokenDtype, recipe, args.scaleBytesPerToken, num_topk, maxDynamicSmem, args.numRanks);
        // Not reached: ll_dispatch_launch_algo takes the SIMT kernel for a ring that cannot fit.
        if (!smemConfig.feasible) {
            std::fprintf(
                stderr,
                "[nccl_ep jit] LL dispatch TMA shared memory cannot fit: hidden=%d, dtype=%d, numRanks=%d, "
                "limit=%d bytes (device limit=%d bytes, %d reserved for static __shared__ state).\n",
                hidden, static_cast<int>(tokenDtype), args.numRanks, maxDynamicSmemForTma, maxDynamicSmem,
                dispatch_tma_smem::kStaticSmemBytes);
            return ncclInvalidArgument;
        }
        numTmaStages = smemConfig.num_stages;
        tmaDynamicSmemBytes = smemConfig.dynamic_smem_bytes;
    }

    static const int variant_identity_default = 0;
    static const int variant_identity_2sided_lsa_simt = 0;
    static const int variant_identity_2sided_lsa_tma = 0;
    static const int variant_identity_cft_rm_lsa = 0;

    ::nccl_ep::jit::JitKernelVariant variant;
    variant.device_sm = static_cast<int>(device_sm);
    variant.propagate_cache_errors = true;
    switch (algo) {
    case LlDispatchAlgo::k2SidedLsaTma:
        variant.kernel_family = "ll_dispatch_2sided_lsa_tma";
        variant.identity = &variant_identity_2sided_lsa_tma;
        break;
    case LlDispatchAlgo::k2SidedLsaSimt:
        variant.kernel_family = "ll_dispatch_2sided_lsa_simt";
        variant.identity = &variant_identity_2sided_lsa_simt;
        break;
    case LlDispatchAlgo::kCftRmLsa:
        variant.kernel_family = "ll_dispatch_cft_rm_lsa";
        variant.identity = &variant_identity_cft_rm_lsa;
        break;
    case LlDispatchAlgo::kDefault:
    default:
        variant.kernel_family = "ll_dispatch";
        variant.identity = &variant_identity_default;
        break;
    }
    variant.entry_name = kLlDispatchJitEntryName;
    // The family identity separates CFT LSA from STORE and general CFT.
    // Within each family, derive the key from raw parameters so the warm-cache
    // launch path never has to build the variant-name string.
    std::uint64_t key = ::nccl_ep::jit::kRuntimeKeySeed;
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(hidden));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(layout));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(num_topk));
    key = ::nccl_ep::jit::runtime_key_mix(key, kernel_spec.recipe_cache_tag);
    key = ::nccl_ep::jit::runtime_key_mix(key, kernel_spec.payload_cache_tag);
    key = ::nccl_ep::jit::runtime_key_mix(key, kernel_spec.scale_cache_tag);
    key = ::nccl_ep::jit::runtime_key_mix(
        key, (nvlinkOnly ? 1u : 0u) | (topkIdxIsInt64 ? 2u : 0u) | (cftEnabled ? 4u : 0u));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(tokenDtype));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(weightDtype));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(compactQuant));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(stageQuant));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(rankOwnsExperts));
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(rankOwnsTokens));
    key = ::nccl_ep::jit::runtime_key_mix(
        key, twoSidedLsaTma ? (1u | (static_cast<std::uint64_t>(numTmaStages) << 2)) : 0u);
    if (tmaQuant) {
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(numTmaQuantWarps));
    }
    if (twoSidedLsaTma && recipe == NCCL_EP_DISP_QUANT_FWD) {
        // Stage bytes (hence the dynamic smem carve) depend on the forwarded scale row size.
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(args.scaleBytesPerToken));
    }
    key = ::nccl_ep::jit::runtime_key_mix(key, recordDstInfo ? 1u : 0u);
    key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftZeroCopy));
    if (flatPlacement != LlFlatPlacement::kNone) {
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(flatPlacement));
    }
    if (cftRmLsa) {
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftCountedPayload));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(numWarps));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftNumRanks));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftNumLocalExperts));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftNumWarpsPerGroup));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftRecvLanesPerRank));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftTinyNumSms));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftPhases));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftRecvTopkIdxKind));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftRecvRowsPerWarp));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftMaskWords));
        key = ::nccl_ep::jit::runtime_key_mix(
            key, (cftEmptyCounted ? 2u : 0u) | (cftScalarIdTail ? 4u : 0u) | (cftPdl ? 8u : 0u));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftTailFillCtas));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftMixedSources));
        key = ::nccl_ep::jit::runtime_key_mix(
            key, static_cast<std::uint64_t>(cftCountCta) | (static_cast<std::uint64_t>(cftDestSplit) << 1));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftScaleBytes));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftRecvOnlyCtas));
        key = ::nccl_ep::jit::runtime_key_mix(key, static_cast<std::uint64_t>(cftLamportHdr));
    }
    variant.runtime_key = key;
    // Lamport headers: dedicated receive CTAs behind the count CTA, one warp
    // group per receive group (kCftRecvCtas in the kernel).
    int cftRecvCtas = 0;
    if (cftLamportHdr) {
        const int cftWarpGroups = numWarps / cftNumWarpsPerGroup;
        const int cftRecvSlices = args.cft.recvSlices > 0 ? args.cft.recvSlices : 1;
        cftRecvCtas = ll_lsa_cft_lamport_recv_ctas(cftNumRanks * cftRecvLanesPerRank, cftRecvSlices, cftWarpGroups);
    }
    variant.num_blocks = (cftCountCta ? 1 : 0) + numSms + cftRecvOnlyCtas + cftTailFillCtas + cftRecvCtas;
    variant.block_dim = numWarps * 32;
    // CFT staging and the TMA variant (mutually exclusive -- TMA is only ever selected when CFT is
    // disabled, see ll_dispatch_select_algo) use dynamic shared memory; store-only dispatch needs
    // none.
    variant.dynamic_smem_bytes = cftEnabled ? cft_smem_bytes : tmaDynamicSmemBytes;
    if (twoSidedLsaTma) {
        // Cross-check the static smem model against the loaded cubin.
        variant.expected_static_smem_bytes = dispatch_tma_smem::kStaticSmemBytes;
    }
    if (cftRmLsa && !cftCountedPayload) {
        // Same cross-check for the general LSA-CFT kernel; its footprint follows the rank and mask
        // templates. The compact counted kernel has no routing state and is not modelled here.
        variant.expected_static_smem_bytes =
            ll_lsa_cft_static_smem_bytes(cftNumRanks, cftMaskWords);
    }
    variant.nucs = nucs;
    if (cftRmLsa) {
        // The CFT LSA kernel coordinates CTAs with release/acquire atomics and a
        // last-CTA election. The general kernel's self receiver waits for
        // every CTA of the grid. In the compact kernel the token CTAs that
        // only send wait for nothing, but its other CTAs do wait: the count
        // CTA for every token CTA and every fill-only CTA, the token CTAs
        // that receive for the counts and the counted bytes of every
        // source, the fill-only CTAs for the counts or their requests. A
        // CTA that waits needs the CTAs it waits for on the device, so both
        // grids are checked against the blocks of the compiled kernel that
        // the device holds at once, and a launch that is not programmatic
        // is cooperative: the launch the driver provides for a grid whose
        // blocks have to be resident together. A compact grid that does
        // not fit is reported to the caller, which launches the general kernel instead
        // (cftCompactNotResidentOut). Neither kernel has distributed-SMEM
        // traffic, so the launch is not clustered.
        variant.cooperative = true;
        variant.cluster_dim_x = 1;
        variant.require_full_residency = true;
        // A programmatic launch is plain (see launch_dispatch_pull_variant); the residency check stays.
        // Assumes that work on other streams leaves room for the grid.
        variant.programmatic = cftPdl;
        if (variant.programmatic) {
            variant.cooperative = false;
        }
    } else {
        // Cooperative for the grid-wide SEND/RECV handoff; SMs pair into
        // clusters of two when possible to share distributed SMEM.
        variant.cooperative = true;
        variant.cluster_dim_x = (numSms % 2 == 0) ? 2 : 1;
    }

    std::string error;
    // Warm-cache fast path: launches without materializing variant_name/source.
    // sizeof = 0 means "kernel_param points to a single fixed-size arg struct".
    ::nccl_ep::jit::JitKernelStatus status = ::nccl_ep::jit::launch_jit_kernel_cached(
        variant, const_cast<dispatch_kernel_args_t<WeightT>*>(&args), 0, stream, &error);

    std::string variant_name;
    if (status == ::nccl_ep::jit::JitKernelStatus::kDisabled) {
        // Cache miss: build the name + source and take the compile/load path.
        std::ostringstream name;
        name << "ll_dispatch"
             << "_hdim" << hidden << ::nccl_ep::jit::layout_name_tag(layout)
             << "_topk" << num_topk
             << "_weights" << static_cast<int>(weightDtype)
             << "_recipe" << kernel_spec.recipe_cache_tag
             << "_payload" << kernel_spec.payload_cache_tag
             << "_scale" << kernel_spec.scale_cache_tag
             << (nvlinkOnly ? "_nvlinkonly" : "")
             << (twoSidedLsaSimt ? "_2sidedlsasimt" : "")
             << (cftRmLsa ? "_cftrmlsa" : "")
             << (twoSidedLsaTma ? "_2sidedlsatma" : "")
             << (twoSidedLsaTma ? ("_stages" + std::to_string(numTmaStages)) : "")
             << (tmaQuant ? ("_qwarps" + std::to_string(numTmaQuantWarps)) : "")
             << (cftEnabled ? "_cft" : "")
             << (compactQuant ? "_compact" : "")
             << (stageQuant ? "_staged" : "")
             << (rankOwnsExperts ? "_expertowner" : "_nonexpert")
             << (rankOwnsTokens ? "_tokenowner" : "_nontoken")
             << (topkIdxIsInt64 ? "_topk64" : "_topk32")
             << ::nccl_ep::jit::token_dtype_name_tag(tokenDtype)
             << (recordDstInfo ? "_dstinfo1s" : "");
        if (cftEmptyCounted) name << "_emptycounted";
        if (cftScalarIdTail) name << "_scalaridtail";
        if (cftTailFillCtas > 0) name << "_tailfill" << cftTailFillCtas;
        if (cftMixedSources) name << "_mixedsrc";
        if (cftCountCta) name << "_countcta";
        if (cftDestSplit > 1) name << "_split" << cftDestSplit;
        if (cftRecvOnlyCtas > 0) name << "_recv" << cftRecvOnlyCtas;
        if (cftLamportHdr) {
            name << "_lamporthdr";
        }
        if (cftZeroCopy) {
            name << "_zcopy";
        }
        if (cftRmLsa) {
            name << (cftCountedPayload ? "_counted" : "_uncounted");
            name << "_warps" << numWarps;
            name << "_ranks" << cftNumRanks
                 << "_le" << cftNumLocalExperts
                 << "_wpg" << cftNumWarpsPerGroup
                 << "_rlpr" << cftRecvLanesPerRank
                 << (cftTinyNumSms != 0 ? ("_tinygrid" + std::to_string(cftTinyNumSms)) : "")
                 << "_phases" << cftPhases
                 << "_outids" << cftRecvTopkIdxKind
                 << "_rowsperwarp" << cftRecvRowsPerWarp;
            if (cftScaleBytes > 0) {
                name << "_scalebytes" << cftScaleBytes;
            }
        }
        if (cftRmLsa) {
            name << "_maskw" << cftMaskWords;
        }
        name << ll_flat_placement_name_tag(flatPlacement);
        if (cftPdl) {
            name << "_pdl";
        }
        variant_name = name.str();
        const std::string source = ll_dispatch_jit_source(
            kernel_spec, hidden, num_topk, layout, nvlinkOnly, topkIdxIsInt64, tokenDtype, algo,
            compactQuant, stageQuant, cftEnabled, rankOwnsExperts, rankOwnsTokens,
            numTmaStages, numTmaQuantWarps, recordDstInfo,
            cftZeroCopy, cftCountedPayload, numWarps,
            cftNumRanks, cftNumLocalExperts, cftNumWarpsPerGroup,
            cftRecvLanesPerRank, cftTinyNumSms, cftPhases, cftRecvTopkIdxKind,
            cftRecvRowsPerWarp, cftMaskWords, weightDtype, flatPlacement, cftPdl, cftLamportHdr, cftEmptyCounted,
            cftScalarIdTail,
            cftTailFillCtas, cftMixedSources, cftCountCta, cftDestSplit, cftScaleBytes,
            cftRecvOnlyCtas);
        variant.variant_name = variant_name;
        variant.source = source;
        status = ::nccl_ep::jit::launch_jit_kernel(
            variant, const_cast<dispatch_kernel_args_t<WeightT>*>(&args), stream, &error);
    }

    if (status == ::nccl_ep::jit::JitKernelStatus::kInsufficientResidency && cftLamportHdr) {
        // Every rank of a Lamport dispatch runs this kernel: there is no other kernel to launch instead.
        std::fprintf(stderr,
                     "ncclEpDispatch: rank %d: the device does not hold the Lamport compact counted dispatch grid of "
                     "%d blocks at once (%s). Lower the handle's token bound or NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS, "
                     "or set NCCL_EP_LL_CFT_LAMPORT_HDR=0 on every rank\n",
                     args.currRank, variant.num_blocks, error.c_str());
        return ncclInvalidArgument;
    }
    if (status == ::nccl_ep::jit::JitKernelStatus::kInsufficientResidency && cftCountedPayload &&
        cftCompactNotResidentOut != nullptr) {
        // Nothing was launched. Say once why batches of this size leave the
        // compact kernel, and what that asks of the peers: kernels built for
        // sources of their own form accept this rank only when they run the
        // general kernel as well.
        static std::atomic<bool> announced{false};
        if (!announced.exchange(true)) {
            std::fprintf(stderr,
                         "[nccl_ep][ll_cft] rank %d: the compact counted dispatch kernel is not launched for %d tokens "
                         "(%s); this rank uses the general LSA-CFT kernel for such batches%s\n",
                         args.currRank, args.numTokens, error.c_str(),
                         cftMixedSources ? ""
                                         : "; the kernels of this group receive from their own form only, so "
                                           "every rank of such a dispatch has to run the general kernel "
                                           "(NCCL_EP_LL_CFT_MIXED_SOURCES=1 lifts that)");
        }
        *cftCompactNotResidentOut = true;
        return ncclInvalidUsage;
    }
    if (status != ::nccl_ep::jit::JitKernelStatus::kLaunched) {
        std::fprintf(stderr, "[nccl_ep jit] fatal LL dispatch JIT launch failure for %s: %s%s%s\n",
                     variant_name.c_str(), ::nccl_ep::jit::jit_kernel_status_name(status), error.empty() ? "" : ": ",
                     error.empty() ? "" : error.c_str());
        return ncclInternalError;
    }
    // Recorded only for a launch that happened: an attempt that was not
    // launched leaves the record of the last launch.
    if (cftLaunchOut != nullptr && cftRmLsa) {
        *cftLaunchOut = LlCftDispatchLaunch{
            cftCountedPayload ? 1 : 0, cftTailFillCtas, cftMixedSources ? 1 : 0, variant.num_blocks,
            cftCountCta ? 1 : 0, cftDestSplit, 0, cftRecvOnlyCtas, cftLamportHdr ? 1 : 0};
    }
    if (resolvedCftOut != nullptr) *resolvedCftOut = cftEnabled;
    return ncclSuccess;
}

// Each specialization stages, sends, receives and compacts in one launch.
// Launch specialization uses capacity; send mode is selected at execution.
template <typename WeightT>
inline ncclResult_t launch_ll_hier_dispatch(const DispatchParams<WeightT>& params, const dispatch_kernel_args_t<WeightT>& input,
                                            ncclEpDispQuant_t recipe, cudaStream_t stream, bool nucs) {
  if (params.flatPlacement != LlFlatPlacement::kNone) {
    fprintf(stderr, "ncclEpDispatch: the flat and compact rank-major outputs do not support the hierarchical "
                    "dispatch that NCCL_EP_LL_HIER_DISPATCH forces\n");
    return ncclInvalidUsage;
  }
  if (params.layout != NCCL_EP_LAYOUT_RANK_MAJOR ||
      recipe != NCCL_EP_DISP_QUANT_NONE ||
      params.tokenDtype != ncclBfloat16 ||
      params.hidden % ::nccl_ep::kBf16PerInt4 ||
      params.nvlinkOnly ||
      params.phases != (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE) ||
      params.recvDataWindow != ncclWindow_t{} ||
      params.rankMask ||
      params.numAttnRanks) {
    fprintf(stderr, "NCCL EP: fused dispatch requires full-phase unquantized BF16 rank-major "
                    "dispatch with multiple LSA domains and staged outputs\n");
    return ncclInvalidUsage;
  }
  static_assert(std::is_same_v<WeightT, float> || std::is_same_v<WeightT, __nv_bfloat16>);
  constexpr ncclDataType_t weightDtype = std::is_same_v<WeightT, float> ? ncclFloat32 : ncclBfloat16;
  *params.dstInfoDisqualifiedOut = true;
  auto args = input;
  const auto& resources = args.hier;
  const int numRdmaSendCtas = hierNumRdmaSendCtas(resources.numLogicalCtas);
  const bool roundRobinReceive = hierSelectRoundRobinReceive(params);
  const auto geometry = selectHierGeometry(resources.numLogicalCtas, params.maxTokensPerRank);
  static const int identities[2] = {};
  ::nccl_ep::jit::JitKernelVariant variant;
  variant.identity = &identities[int(roundRobinReceive)];
  variant.kernel_family = "ll_dispatch_hierarchical";
  variant.entry_name = "nccl_ep_jit_ll_dispatch_hierarchical";
  variant.device_sm = params.deviceSm;
  variant.num_blocks = geometry.blocks;
  variant.block_dim = geometry.threads;
  variant.cooperative = true;
  variant.require_full_residency = true;
  variant.cluster_dim_x = 1;
  variant.nucs = nucs;
  variant.propagate_cache_errors = true;
  uint64_t key = ::nccl_ep::jit::kRuntimeKeySeed;
  const int keyValues[] = {params.hidden, params.numTopk, int(params.topkIdxIsInt64), numRdmaSendCtas,
                           geometry.numRdmaRecvCtas, geometry.minCtasPerSm, geometry.threads,
                           int(roundRobinReceive), int(weightDtype)};
  for (int value : keyValues) {
    key = ::nccl_ep::jit::runtime_key_mix(key, value);
  }
  variant.runtime_key = key;
  std::string error;
  auto status = ::nccl_ep::jit::launch_jit_kernel_cached(variant, &args, 0, stream, &error);
  if (status == ::nccl_ep::jit::JitKernelStatus::kDisabled) {
    std::ostringstream name, source;
    const int indexBits = params.topkIdxIsInt64 ? std::numeric_limits<uint64_t>::digits :
                                                std::numeric_limits<uint32_t>::digits;
    name << "fused_w" << int(weightDtype) << "_h" << params.hidden << "_k" << params.numTopk << "_idx" << indexBits << "_s"
         << numRdmaSendCtas << "_r" << geometry.numRdmaRecvCtas << "_runtime_send"
         << "_min" << geometry.minCtasPerSm << "_threads" << geometry.threads
         << "_receive_" << (roundRobinReceive ? "round_robin" : "fixed");
    source << "#include \"device/ll/ll_dispatch_hier.cuh\"\n"
           << "extern \"C\" __global__ __launch_bounds__(" << geometry.threads << ", " << geometry.minCtasPerSm << ") void "
           << variant.entry_name << "(const __grid_constant__ nccl_ep::ll::dispatch_kernel_args_t<"
           << ::nccl_ep::jit::routing_weight_type_literal(weightDtype) << "> params) {\n"
           << "nccl_ep::ll::dispatch_kernel_impl_hier<" << params.hidden << "," << params.numTopk << ","
           << (params.topkIdxIsInt64 ? "int64_t" : "int32_t") << "," << numRdmaSendCtas << "," << geometry.numRdmaRecvCtas << ","
           << (roundRobinReceive ? "true" : "false") << ">(params);\n}\n";
    const std::string variantName = name.str();
    const std::string code = source.str();
    variant.variant_name = variantName;
    variant.source = code;
    status = ::nccl_ep::jit::launch_jit_kernel(variant, &args, stream, &error);
  }
  if (status != ::nccl_ep::jit::JitKernelStatus::kLaunched) {
    fprintf(stderr, "fused dispatch JIT failed: %s\n", error.c_str());
    return ncclInternalError;
  }
  return ncclSuccess;
}

} // namespace jit
} // namespace ll
} // namespace nccl_ep
