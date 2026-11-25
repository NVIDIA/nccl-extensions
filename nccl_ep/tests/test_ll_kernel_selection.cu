/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <cstdlib>
#include "nccl_ep.h"
#include "device/ll/ll_hier_delivery.cuh"
#include <cstddef>
#include <initializer_list>
#include <vector>
#include "device/jit/ll_dispatch_jit.cuh"
#include "device/jit/ll_combine_jit.cuh"

using namespace nccl_ep::ll;
using namespace nccl_ep::ll::jit;

TEST(LlHierPolicy, CapacityGeometryHonorsSmBudget) {
  EXPECT_EQ(hierLogicalCtas(148, 148), 384);
  EXPECT_EQ(hierLogicalCtas(32, 148), 32);
  EXPECT_EQ(hierLogicalCtas(80, 80), 240);
  for (int tokens : {0, 1, 4, 5, 8, 9, 16, 17, 32, 33}) {
    const bool direct = hierSelectDirect(hierDirectCutoff(384), tokens);
    const auto geometry = selectHierGeometry(384, tokens);
    EXPECT_EQ(direct, tokens <= 32);
    if (direct) {
      EXPECT_EQ(geometry.blocks, tokens == 0 || (tokens > 8 && tokens <= 16) ? 128 : 256);
      EXPECT_EQ(geometry.threads, tokens > 4 && tokens <= 16 ? 256 : 128);
    } else {
      EXPECT_EQ(geometry.blocks, 384);
      EXPECT_EQ(geometry.numRdmaRecvCtas, 256);
    }
  }
  EXPECT_EQ(selectHierGeometry(32, 1).blocks, 32);
}

TEST(LlHierPolicy, DirectRequiresSparseSourceCount) {
  EXPECT_EQ(hierDirectCutoff(32), 20);
  EXPECT_EQ(hierDirectCutoff(384), 32);
  for (int logicalCtas = 3; logicalCtas <= int(kHierMaxLogicalCtas); ++logicalCtas) {
    SCOPED_TRACE(logicalCtas);
    const int sendCtas = hierNumRdmaSendCtas(logicalCtas);
    const int cutoff = hierDirectCutoff(logicalCtas);
    EXPECT_LT(cutoff, sendCtas);
    for (int tokens : {cutoff, cutoff + 1, sendCtas - 1, sendCtas}) {
      SCOPED_TRACE(tokens);
      const bool direct = hierSelectDirect(cutoff, tokens);
      EXPECT_EQ(direct, tokens <= kHierDirectMaxTokens && tokens < sendCtas);
      const auto geometry = selectHierGeometry(logicalCtas, tokens);
      EXPECT_EQ(geometry.minCtasPerSm < kHierMinCtasPerSm, direct);
      if (direct) {
        EXPECT_LT(tokens, sendCtas);
      } else {
        EXPECT_EQ(geometry.blocks, logicalCtas);
        EXPECT_EQ(geometry.numRdmaRecvCtas, sendCtas);
      }
    }
  }
}

template <typename WeightT>
class LlHierReceivePolicy : public ::testing::Test {};
using LlHierWeightTypes = ::testing::Types<float, __nv_bfloat16>;
TYPED_TEST_SUITE(LlHierReceivePolicy, LlHierWeightTypes);

TYPED_TEST(LlHierReceivePolicy, ReceiveChoiceUsesCapacityAndTopologyOnly) {
  DispatchParams<TypeParam> params{};
  params.roundRobinReceiveSupported = true;
  params.hidden = 7168;
  params.numTopk = 8;
  params.deviceSm = 100;
  params.numRanks = 16;
  params.hier.numLogicalCtas = 384;
  params.maxTokensPerRank = 8192;
  params.tokenDtype = ncclBfloat16;
  params.layout = NCCL_EP_LAYOUT_RANK_MAJOR;
  for (int tokens : {-1, 0, 1, 16, 32, 33, 63, 64, 256, 8192, 8193}) {
    params.numTokens = tokens;
    EXPECT_TRUE(hierSelectRoundRobinReceive(params));
  }
  params.numTokens = 256;
  for (unsigned sm : {80u, 90u, 100u, 103u}) {
    params.deviceSm = sm;
    EXPECT_TRUE(hierSelectRoundRobinReceive(params));
  }
  for (int topk : {0, 1, 6, 7, 8, 32}) {
    params.numTopk = topk;
    EXPECT_EQ(hierSelectRoundRobinReceive(params), topk == 6 || topk == 8);
  }
  params.numTopk = 8;
  params.numRanks = 32;
  EXPECT_FALSE(hierSelectRoundRobinReceive(params));
  params.numRanks = 16;
  params.maxTokensPerRank = 8193;
  EXPECT_FALSE(hierSelectRoundRobinReceive(params));
  params.maxTokensPerRank = 63;
  EXPECT_FALSE(hierSelectRoundRobinReceive(params));
  params.maxTokensPerRank = 64;
  EXPECT_TRUE(hierSelectRoundRobinReceive(params));
  params.maxTokensPerRank = 512;
  params.roundRobinReceiveSupported = false;
  EXPECT_FALSE(hierSelectRoundRobinReceive(params));
  params.roundRobinReceiveSupported = true;
  params.hier.numLogicalCtas = 32;
  EXPECT_FALSE(hierSelectRoundRobinReceive(params));
}

TEST(LlKernelSelection, PartialDispatchTilesUseUniversalInBothModes) {
    struct Case {
        ncclEpDispQuant_t recipe;
        ncclDataType_t dtype;
    };
    // QUANT_FWD also forwards raw 8-bit and packed fp4 rows; a warp tile is 32 lanes * 16 bytes.
    const Case cases[] = {
        {NCCL_EP_DISP_QUANT_NONE, ncclBfloat16}, {NCCL_EP_DISP_QUANT_NONE, ncclFloat16},
        {NCCL_EP_DISP_QUANT_NONE, ncclFloat32}, {NCCL_EP_DISP_QUANT_FWD, ncclBfloat16},
        {NCCL_EP_DISP_QUANT_FWD, ncclFloat8e4m3}, {NCCL_EP_DISP_QUANT_FWD, ncclFloat8e5m2},
        {NCCL_EP_DISP_QUANT_FWD, ncclFloat4x2}};
    for (const auto& c : cases) {
        const int tile = 32 * static_cast<int>(sizeof(int4)) / static_cast<int>(::nccl_ep::ncclTypeSize(c.dtype));
        for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma}) {
            for (int hidden : {2880, tile - 16, tile + 16}) {
                EXPECT_EQ(ll_dispatch_select_algo(true, c.recipe,
                    NCCL_EP_LAYOUT_RANK_MAJOR, false, mode, hidden, c.dtype), LlDispatchAlgo::kDefault);
            }
            for (int hidden : {tile, 3072, 7168}) {
                EXPECT_EQ(ll_dispatch_select_algo(true, c.recipe,
                    NCCL_EP_LAYOUT_RANK_MAJOR, false, mode, hidden, c.dtype),
                    mode == NcclEpDispatchLsaMode::kTma ? LlDispatchAlgo::k2SidedRmLsaTma :
                                                        LlDispatchAlgo::k2SidedRmLsa);
            }
        }
    }
}

TEST(LlKernelSelection, DsFp8DispatchSupportsTmaAndSimt) {
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4,
        NCCL_EP_LAYOUT_RANK_MAJOR, false, NcclEpDispatchLsaMode::kTma, 7168, ncclBfloat16),
        LlDispatchAlgo::k2SidedRmLsaTma);
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4,
        NCCL_EP_LAYOUT_RANK_MAJOR, false, NcclEpDispatchLsaMode::kSimt, 7168, ncclBfloat16),
        LlDispatchAlgo::k2SidedRmLsa);
}

TEST(LlKernelSelection, DispatchPreservesOtherFallbacks) {
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4,
        NCCL_EP_LAYOUT_RANK_MAJOR, false, NcclEpDispatchLsaMode::kTma, 128, ncclBfloat16),
        LlDispatchAlgo::kDefault);
    // An unassigned dtype value has no wire size (ncclTypeSize == 0) and must not reach the tile division.
    const auto unassignedDtype = static_cast<ncclDataType_t>(15);
    EXPECT_EQ(::nccl_ep::ncclTypeSize(unassignedDtype), 0u);
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE,
        NCCL_EP_LAYOUT_RANK_MAJOR, false, NcclEpDispatchLsaMode::kTma, 7168, unassignedDtype),
        LlDispatchAlgo::kDefault);
    for (auto recipe : {NCCL_EP_DISP_QUANT_NONE, NCCL_EP_DISP_QUANT_FWD}) {
        EXPECT_EQ(ll_dispatch_select_algo(true, recipe,
            NCCL_EP_LAYOUT_EXPERT_MAJOR, false, NcclEpDispatchLsaMode::kTma, 7168, ncclBfloat16),
            LlDispatchAlgo::kDefault);
        for (bool nvlink : {false, true}) {
            for (bool cft : {false, true}) {
                EXPECT_EQ(ll_dispatch_select_algo(nvlink, recipe,
                    NCCL_EP_LAYOUT_RANK_MAJOR, cft, NcclEpDispatchLsaMode::kUniversal, 7168, ncclBfloat16),
                    LlDispatchAlgo::kDefault);
                if (!nvlink) {
                    EXPECT_EQ(ll_dispatch_select_algo(nvlink, recipe,
                        NCCL_EP_LAYOUT_RANK_MAJOR, cft, NcclEpDispatchLsaMode::kTma, 7168, ncclBfloat16),
                        LlDispatchAlgo::kDefault);
                }
            }
        }
    }
}

// Enforcing k2SidedRmLsa only reads lsaEligible, never oneSidedEligible -- pass false for the
// latter throughout, since these cases never exercise the 1-sided/auto paths. NCCL_EP_COMBINE_LSA
// only governs the pick within the LSA domain, so a call that isn't LSA-eligible at all falls back
// to kDefault silently rather than erroring -- see ll_combine_select_kernel's doc comment.

TEST(LlKernelSelection, DispatchJitBurnsInRankRoles) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &spec), ncclSuccess);

    const auto source_for = [&](bool rank_owns_experts, bool rank_owns_tokens) {
        return ll_dispatch_jit_source(
            spec, 2048, 2, NCCL_EP_LAYOUT_RANK_MAJOR, true, false,
            ncclBfloat16, LlDispatchAlgo::kDefault, false, false, false,
            rank_owns_experts, rank_owns_tokens, 0, 0, false, false, false,
            4, 0, 0, 0, 0, 0, 0, 0, 1, 0, ncclFloat32);
    };

    EXPECT_NE(source_for(true, true).find("false, false, true, true>(p);"), std::string::npos);
    EXPECT_NE(source_for(false, true).find("false, false, false, true>(p);"), std::string::npos);
    EXPECT_NE(source_for(true, false).find("false, false, true, false>(p);"), std::string::npos);
}

TEST(LlKernelSelection, CombineRequiresFullReceiveTiles) {
    for (auto dtype : {ncclBfloat16, ncclFloat16, ncclFloat32}) {
        const int tile = dtype == ncclFloat32 ? 256 : 512;
        for (int hidden : {2880, tile / 2, tile - 16, tile + 16}) {
            const bool eligible = ll_combine_lsa_eligible(
                true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, hidden, dtype,
                NcclEpDispatchLsaMode::kTma);
            EXPECT_EQ(
                ll_combine_select_kernel(LlCombineKernel::k2SidedRmLsa, eligible, false),
                LlCombineKernel::kDefault);
        }
        for (int hidden : {tile, 3072, 7168}) {
            const bool eligible = ll_combine_lsa_eligible(
                true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, hidden, dtype,
                NcclEpDispatchLsaMode::kTma);
            EXPECT_EQ(
                ll_combine_select_kernel(LlCombineKernel::k2SidedRmLsa, eligible, false),
                LlCombineKernel::k2SidedRmLsa);
        }
    }
    EXPECT_EQ(
        ll_combine_select_kernel(
            LlCombineKernel::k2SidedRmLsa,
            ll_combine_lsa_eligible(
                true, NCCL_EP_COMB_QUANT_NONE, true, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
                NcclEpDispatchLsaMode::kTma),
            false),
        LlCombineKernel::kDefault);
    EXPECT_EQ(
        ll_combine_select_kernel(
            LlCombineKernel::k2SidedRmLsa,
            ll_combine_lsa_eligible(
                true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, true, 7168, ncclBfloat16,
                NcclEpDispatchLsaMode::kTma),
            false),
        ll_cft_lsa_enabled() ? LlCombineKernel::k2SidedRmLsa : LlCombineKernel::kDefault);
    EXPECT_EQ(
        ll_combine_select_kernel(
            LlCombineKernel::k2SidedRmLsa,
            ll_combine_lsa_eligible(
                false, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
                NcclEpDispatchLsaMode::kTma),
            false),
        LlCombineKernel::kDefault);
}

// k1SidedRmLsa, unlike k2SidedRmLsa, still errors when the call IS LSA-eligible but 1-sided
// specifically isn't (oneSidedEligible=false) -- that's an in-domain request the enforcement can't
// honor, not an out-of-domain no-op. Falls back to kDefault only when not even LSA-eligible.
TEST(LlKernelSelection, OneSidedRequiresInDomainEligibility) {
    const bool lsa_eligible = ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
        NcclEpDispatchLsaMode::kTma);
    ASSERT_TRUE(lsa_eligible);
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k1SidedRmLsa, lsa_eligible, false),
        LlCombineKernel::kInvalid);
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k1SidedRmLsa, lsa_eligible, true),
        LlCombineKernel::k1SidedRmLsa);
    const bool not_lsa_eligible = ll_combine_lsa_eligible(
        false, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
        NcclEpDispatchLsaMode::kTma);
    ASSERT_FALSE(not_lsa_eligible);
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k1SidedRmLsa, not_lsa_eligible, false),
        LlCombineKernel::kDefault);
}

// The Lamport combine owns its own epoch state and leaves the LL epoch and every signalling bank to dispatch, so a
// Lamport request that the call cannot honor falls back to the default combine silently, like the 2-sided request: no
// error, and no dependence of the dispatch on the environment value.
TEST(LlKernelSelection, LamportFallsBackSilentlyWhenIneligible) {
    const bool eligible = ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
        NcclEpDispatchLsaMode::kTma);
    ASSERT_TRUE(eligible);
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k2SidedLamportRmLsa, eligible, false),
        LlCombineKernel::k2SidedLamportRmLsa);
    // One-sided eligibility is irrelevant to it.
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k2SidedLamportRmLsa, eligible, true),
        LlCombineKernel::k2SidedLamportRmLsa);

    struct Ineligible {
        bool nvlink_only;
        ncclEpCombQuant_t recipe;
        bool log_fmt;
        ncclEpLayout_t layout;
        int hidden;
        int attn_ranks;
    };
    const Ineligible cases[] = {
        {false, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, 7168, 0},     // not NVLink-only
        {true, NCCL_EP_COMB_QUANT_NONE, true, NCCL_EP_LAYOUT_RANK_MAJOR, 7168, 0},       // LogFMT
        {true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_EXPERT_MAJOR, 7168, 0},    // expert-major
        {true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, 2880, 0},      // partial tile
        {true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, 7168, 2},      // attention ranks
    };
    for (const auto& c : cases) {
        const bool not_eligible = ll_combine_lsa_eligible(
            c.nvlink_only, c.recipe, c.log_fmt, c.layout, false, c.hidden, ncclBfloat16, NcclEpDispatchLsaMode::kTma,
            c.attn_ranks);
        EXPECT_FALSE(not_eligible);
        EXPECT_EQ(
            ll_combine_select_kernel(LlCombineKernel::k2SidedLamportRmLsa, not_eligible, false),
            LlCombineKernel::kDefault);
    }
}

// run_tests.sh runs these checks with NCCL_EP_LL_CFT_LSA both enabled and disabled.
TEST(LlKernelSelection, CftDispatchSelection) {
    const auto expected = ll_cft_lsa_enabled() ? LlDispatchAlgo::kCftRmLsa : LlDispatchAlgo::kDefault;
    for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma}) {
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE,
            NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 7168, ncclBfloat16), expected);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE,
            NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 2880, ncclBfloat16), LlDispatchAlgo::kDefault);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4,
            NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 7168, ncclBfloat16), LlDispatchAlgo::kDefault);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 7168, ncclFloat8e4m3), expected);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 1024, ncclBfloat16), expected);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 2048, ncclFloat4x2), expected);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE,
            NCCL_EP_LAYOUT_EXPERT_MAJOR, true, mode, 7168, ncclBfloat16), LlDispatchAlgo::kDefault);
    }
}

TEST(LlKernelSelection, CftForwardAdmissionRequiresSelectedLsaKernel) {
    // Forwarded rows are opaque bytes; admission needs the LSA-CFT kernel and
    // token and scale rows of a nonzero multiple of 16 bytes.
    for (auto dtype : {ncclBfloat16, ncclFloat4x2, ncclFloat8e4m3, ncclFloat16}) {
        const int hidden = static_cast<int>(2048 / nccl_ep::ncclTypeSize(dtype));
        auto admitted = [&](bool nvlink, ncclEpLayout_t layout,
                            NcclEpDispatchLsaMode mode, int physicalHidden, size_t scaleBytes) {
            const auto algo = ll_dispatch_select_algo(
                nvlink, NCCL_EP_DISP_QUANT_FWD, layout, true, mode, physicalHidden, dtype);
            return ll_dispatch_cft_forward_supported(
                NCCL_EP_DISP_QUANT_FWD, dtype, physicalHidden, scaleBytes, algo);
        };
        for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma}) {
            // run_tests.sh repeats this under NCCL_EP_LL_CFT_LSA=0/1.
            for (size_t scaleBytes : {16u, 224u, 256u, 1024u}) {
                EXPECT_EQ(admitted(true, NCCL_EP_LAYOUT_RANK_MAJOR, mode, hidden, scaleBytes),
                          ll_cft_lsa_enabled());
            }
            EXPECT_FALSE(admitted(false, NCCL_EP_LAYOUT_RANK_MAJOR, mode, hidden, 256));
            EXPECT_FALSE(admitted(true, NCCL_EP_LAYOUT_EXPERT_MAJOR, mode, hidden, 256));
            // A 1920-byte token row is 16-byte aligned but not a full 512-byte
            // warp tile, so the LSA kernel is not selected and neither is CFT.
            EXPECT_FALSE(admitted(true, NCCL_EP_LAYOUT_RANK_MAJOR, mode,
                                  static_cast<int>(1920 / nccl_ep::ncclTypeSize(dtype)), 240));
            for (size_t scaleBytes : {0u, 8u, 56u, 240u + 4u}) {
                EXPECT_FALSE(admitted(true, NCCL_EP_LAYOUT_RANK_MAJOR, mode, hidden, scaleBytes));
            }
        }
        EXPECT_FALSE(admitted(true, NCCL_EP_LAYOUT_RANK_MAJOR,
                              NcclEpDispatchLsaMode::kUniversal, hidden, 256));
    }
}
TEST(LlKernelSelection, CftForwardNeverUsesTheGeneralCftKernel) {
    // The general CFT kernel does not wipe the next signal bank, which an LSA
    // combine after it relies on. Forwarded FP8 whose token row is not a full
    // LSA tile (hidden 7424 = 14.5 tiles of 512) therefore keeps STORE, even
    // though the BF16 combine of the same hidden would be LSA-eligible.
    for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma,
                      NcclEpDispatchLsaMode::kUniversal}) {
        const auto algo = ll_dispatch_select_algo(
            true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 7424, ncclFloat8e4m3);
        EXPECT_NE(algo, LlDispatchAlgo::kCftRmLsa);
        EXPECT_FALSE(ll_dispatch_cft_forward_supported(
            NCCL_EP_DISP_QUANT_FWD, ncclFloat8e4m3, 7424, 7424 / 32, algo));
    }
}
TEST(LlKernelSelection, CftCombineFollowsDispatchProtocol) {
    const bool eligible = ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR,
        true, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kTma);
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::kNone, eligible, false),
              ll_cft_lsa_enabled() ? LlCombineKernel::k2SidedRmLsa : LlCombineKernel::kDefault);
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::k1SidedRmLsa, eligible, false),
              ll_cft_lsa_enabled() ? LlCombineKernel::kInvalid : LlCombineKernel::kDefault);

    const bool generalCft = ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR,
        true, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kUniversal);
    EXPECT_FALSE(generalCft);
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::k2SidedRmLsa, generalCft, false),
              LlCombineKernel::kDefault);
    EXPECT_TRUE(ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR,
        false, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kUniversal));
}

TEST(LlKernelSelection, CftZeroCopyRequiresLsaAndSupportedPayload) {
    for (auto dtype : {ncclBfloat16, ncclFloat16}) {
        EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
            NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 7168, dtype), ll_cft_lsa_enabled());
    }
    EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 7168, ncclFloat32));
    EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kUniversal, 7168, ncclBfloat16));
    EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 2880, ncclBfloat16));
    EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 7168, ncclFloat8e4m3),
        ll_cft_lsa_enabled());
    EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 1024, ncclBfloat16),
        ll_cft_lsa_enabled());
    EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 2048, ncclFloat4x2),
        ll_cft_lsa_enabled());
}

TEST(LlKernelSelection, CftForwardRowsAreOpaqueBytes) {
    // GPT-OSS EP16, H=4096: the packed FP4 tensor (2048 fp4x2 bytes) and its
    // BF16 byte view (1024 elements) are the same 2048-byte token row.
    EXPECT_EQ(ll_dispatch_tma_input_bytes(ncclFloat4x2, 2048), 2048);
    EXPECT_EQ(ll_dispatch_tma_input_bytes(ncclBfloat16, 1024), 2048);
    // Any scale row of a multiple of 16 bytes: DeepSeek V3 (56 FP32 = 224 B),
    // MXFP8 (224 uint8), NVFP4 (256 uint8 at H=4096), others.
    for (size_t scaleBytes : {16u, 224u, 256u, 1024u}) {
        EXPECT_TRUE(ll_cft_forward_rows_supported(2048, scaleBytes));
        EXPECT_TRUE(ll_cft_forward_rows_supported(7168, scaleBytes));
    }
    for (size_t scaleBytes : {0u, 4u, 56u, 255u}) {
        EXPECT_FALSE(ll_cft_forward_rows_supported(2048, scaleBytes));
    }
    for (size_t tokenBytes : {0u, 8u, 2056u}) {
        EXPECT_FALSE(ll_cft_forward_rows_supported(tokenBytes, 256));
    }
}
TEST(LlKernelSelection, CftNvfp4ZeroCopyStillRequiresLsaAndFullTiles) {
    for (auto dtype : {ncclBfloat16, ncclFloat4x2}) {
        const int physicalHidden = dtype == ncclBfloat16 ? 1024 : 2048;
        EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(false, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, physicalHidden, dtype));
        EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_EXPERT_MAJOR, NcclEpDispatchLsaMode::kTma, physicalHidden, dtype));
        EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kUniversal, physicalHidden, dtype));
        EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, physicalHidden - 16, dtype));
    }
}

TEST(LlKernelSelection, ForwardedScalesUseTheCftLsaKernel) {
    // Without CFT, QUANT_FWD is forwarded by the STORE/TMA LSA kernels. With CFT enabled the LSA-CFT
    // kernel forwards it (any token dtype; rows are opaque bytes) when NCCL_EP_LL_CFT_LSA is on.
    // run_tests.sh repeats this under NCCL_EP_LL_CFT_LSA=0/1.
    const LlDispatchAlgo cftAlgo = ll_cft_lsa_enabled() ? LlDispatchAlgo::kCftRmLsa : LlDispatchAlgo::kDefault;
    for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma}) {
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, true, mode,
            4096, ncclBfloat16), cftAlgo);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, true, mode,
            4096, ncclFloat16), cftAlgo);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false, mode,
            4096, ncclBfloat16),
            mode == NcclEpDispatchLsaMode::kTma ? LlDispatchAlgo::k2SidedRmLsaTma : LlDispatchAlgo::k2SidedRmLsa);
    }
    EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR,
        NcclEpDispatchLsaMode::kTma, 4096, ncclBfloat16), ll_cft_lsa_enabled());
    EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR,
        NcclEpDispatchLsaMode::kTma, 4096, ncclFloat16), ll_cft_lsa_enabled());
}

TEST(LlKernelSelection, CftReceiveWarpsFollowCapacity) {
    EXPECT_EQ(ll_lsa_cft_choose_warps_per_group(16, 128, 96), 2);
    EXPECT_EQ(ll_lsa_cft_choose_warps_per_group(16, 256, 96), 4);
    EXPECT_EQ(ll_lsa_cft_choose_warps_per_group(16, 8192, 96), 16);
}

TEST(LlKernelSelection, CompactCftRequiresCountedOneTokenPerCta) {
    EXPECT_TRUE(ll_lsa_cft_use_compact_counted_geometry(true, 128, 128));
    EXPECT_TRUE(ll_lsa_cft_use_compact_counted_geometry(true, 256, 256));
    EXPECT_TRUE(ll_lsa_cft_use_compact_counted_geometry(true, 4096, 4096));
    EXPECT_FALSE(ll_lsa_cft_use_compact_counted_geometry(true, 256, 212));
    EXPECT_FALSE(ll_lsa_cft_use_compact_counted_geometry(false, 128, 128));
    EXPECT_FALSE(ll_lsa_cft_use_compact_counted_geometry(true, 128, 64));
}

TEST(LlKernelSelection, CountedRouteScratchFitsReservedTileHeader) {
    EXPECT_FALSE(ll_lsa_cft_inline_counted_shape(0));
    for (int topk = 1; topk <= kLlLsaCftCompactMaxTopk; ++topk) {
        EXPECT_TRUE(ll_lsa_cft_inline_counted_shape(topk)) << topk;
        const int wire = ll_lsa_cft_counted_wire_header_bytes(topk);
        // token index, top-k uint16 IDs padded to four bytes, top-k FP32 weights
        EXPECT_GE(wire, 4 + ((2 * topk + 3) & ~3) + 4 * topk) << topk;
        EXPECT_LT(wire, 4 + ((2 * topk + 3) & ~3) + 4 * topk + 16) << topk;
        EXPECT_EQ(wire % 16, 0) << topk;
        // ... followed by transport state, one packed destination per route and two control words
        EXPECT_GE(ll_lsa_cft_counted_tile_header_bytes(topk), wire + 16 + 4 * topk + 8) << topk;
        EXPECT_EQ(ll_lsa_cft_counted_tile_header_bytes(topk) % 16, 0) << topk;
        // never larger than the ordinary rank-major header
        EXPECT_LE(wire, static_cast<int>(get_dispatch_hdr_sz(topk, NCCL_EP_LAYOUT_RANK_MAJOR))) << topk;
    }
    EXPECT_FALSE(ll_lsa_cft_inline_counted_shape(kLlLsaCftCompactMaxTopk + 1));
    EXPECT_EQ(ll_lsa_cft_counted_wire_header_bytes(kLlLsaCftCompactMaxTopk + 1), 0);
    EXPECT_EQ(ll_lsa_cft_counted_tile_header_bytes(kLlLsaCftCompactMaxTopk + 1), 0);
    EXPECT_EQ(ll_lsa_cft_counted_wire_header_bytes(1), 16);
    EXPECT_EQ(ll_lsa_cft_counted_wire_header_bytes(4), 32);
    EXPECT_EQ(ll_lsa_cft_counted_wire_header_bytes(6), 48);
    EXPECT_EQ(ll_lsa_cft_counted_wire_header_bytes(7), 48);
    EXPECT_EQ(ll_lsa_cft_counted_wire_header_bytes(8), 64);
    EXPECT_EQ(ll_lsa_cft_counted_wire_header_bytes(16), 112);
    EXPECT_EQ(ll_lsa_cft_counted_tile_header_bytes(6), 96);
    EXPECT_EQ(ll_lsa_cft_counted_tile_header_bytes(7), 112);
    EXPECT_EQ(ll_lsa_cft_counted_tile_header_bytes(8), 128);
    EXPECT_EQ(ll_lsa_cft_counted_tile_header_bytes(16), 208);
}

TEST(LlKernelSelection, LsaCftRankAdmissionCovers512Ranks) {
    // A team of 512 ranks is admitted; the footprints at 8 ranks are unchanged.
    EXPECT_EQ(kLlLsaCftMaxRanks, 512);
    EXPECT_GE(combine_smem::kMaxLsaCombineRanks, kLlLsaCftMaxRanks);
    EXPECT_EQ(combine_smem::kActiveRankMaskWords, 16);
    EXPECT_EQ(combine_smem::kLsaRawStaticSmemBytes, 64);
    EXPECT_EQ(combine_smem::kLsaStaticSmemBytes, 1024);
    EXPECT_EQ(ll_lsa_cft_mask_words(1), 1);
    EXPECT_EQ(ll_lsa_cft_mask_words(64), 1);
    EXPECT_EQ(ll_lsa_cft_mask_words(65), 2);
    EXPECT_EQ(ll_lsa_cft_mask_words(128), 2);
    EXPECT_EQ(ll_lsa_cft_mask_words(129), 4);
    EXPECT_EQ(ll_lsa_cft_mask_words(256), 4);
    EXPECT_EQ(ll_lsa_cft_mask_words(257), 8);
    EXPECT_EQ(ll_lsa_cft_mask_words(512), 8);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(8, 1), 160);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(8, 2), 224);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(8, 4), 352);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(8, 8), 608);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(72, 1), 1440);   // former static footprint
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(72, 8), 5472);   // former static footprint
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(128, 1), 2560);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(512, 1), 10240);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(512, 8), 38912);
    EXPECT_EQ(ll_lsa_cft_routing_smem_bytes(9, 1), 184);     // 8-byte rounded
    // Whole static footprint: routing state plus 40 B of fixed state, padded to 128 B.
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(4, 1), 128);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(8, 1), 256);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(8, 2), 384);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(8, 4), 512);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(8, 8), 768);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(16, 1), 384);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(16, 8), 1280);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(128, 1), 2688);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(512, 2), 14464);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(512, 4), 22656);
    EXPECT_EQ(ll_lsa_cft_static_smem_bytes(512, 8), 39040);
    // The compact counted geometry shares the rank admission of the general
    // kernel: 384 experts at EP128 and 512 experts at EP512 are compact shapes.
    EXPECT_TRUE(ll_lsa_cft_compact_shape(6, 384, 64, 100, 148));
    EXPECT_TRUE(ll_lsa_cft_compact_shape(6, 384, 128, 100, 148));
    EXPECT_TRUE(ll_lsa_cft_compact_shape(16, 512, kLlLsaCftMaxRanks, 100, 148));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(16, 1024, 2 * kLlLsaCftMaxRanks, 100, 148));
    // The compact kernel is on by default for groups of up to 64 tokens per
    // rank; 0 turns it off.
    EXPECT_EQ(kLlLsaCftCountedMaxTokensDefault, 64);
    EXPECT_LE(kLlLsaCftCountedMaxTokensDefault, kLlCftCompactRecvMaxTokens);
}

TEST(LlKernelSelection, CompactShapeCoversTopkAndRanksNotOneModel) {
    // DeepSeek V3 (top-8, 256 experts), V4 (top-6, 384 experts), a top-16 model with 512 experts.
    for (int ranks : {8, 16, 32, 64, 128, 256}) {
        EXPECT_TRUE(ll_lsa_cft_compact_shape(8, 256, ranks, 100, 152)) << ranks;
        EXPECT_TRUE(ll_lsa_cft_compact_shape(16, 512, ranks, 100, 152)) << ranks;
    }
    for (int ranks : {8, 16, 24, 32, 48, 64, 96, 128}) {
        EXPECT_TRUE(ll_lsa_cft_compact_shape(6, 384, ranks, 107, 212)) << ranks;
    }
    for (int topk = 1; topk <= kLlLsaCftCompactMaxTopk; ++topk) {
        EXPECT_TRUE(ll_lsa_cft_compact_shape(topk, 256, 8, 100, 152)) << topk;
    }
    // Outside: top-k beyond the compact header, experts that do not shard
    // evenly, no ranks, teams beyond the LSA-CFT rank admission.
    EXPECT_FALSE(ll_lsa_cft_compact_shape(kLlLsaCftCompactMaxTopk + 1, 512, 16, 100, 152));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(0, 256, 8, 100, 152));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(6, 384, 72, 107, 212));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(8, 256, 0, 100, 152));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(8, 0, 8, 100, 152));
    EXPECT_TRUE(ll_lsa_cft_compact_shape(8, 288, 72, 100, 152));
    EXPECT_TRUE(ll_lsa_cft_compact_shape(8, 512, kLlLsaCftMaxRanks, 100, 152));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(8, 513, kLlLsaCftMaxRanks + 1, 100, 152));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(6, 384, 256, 107, 212));
}

TEST(LlKernelSelection, CompactCountedPayloadAndHeaderBytes) {
    // V4-Flash: 5120 MXFP8 bytes plus one E8M0 scale per 32 values.
    constexpr size_t payload = 5120 + 5120 / 32;
    EXPECT_EQ(payload, 5280u);
    EXPECT_EQ(payload + ll_lsa_cft_counted_wire_header_bytes(6), 5328u);
    EXPECT_EQ(payload + ll_lsa_cft_counted_tile_header_bytes(6), 5376u);
    // 16K-hidden NVFP4, top-16: 8192 packed bytes plus one uint8 scale per 16 values.
    constexpr size_t nvfp4 = 8192 + 2 * 8192 / 16;
    EXPECT_EQ(nvfp4, 9216u);
    EXPECT_EQ(nvfp4 + ll_lsa_cft_counted_wire_header_bytes(16), 9328u);
    EXPECT_EQ(nvfp4 + ll_lsa_cft_counted_tile_header_bytes(16), 9424u);
}

TEST(LlKernelSelection, CompactShapeUsesRuntimeSmCountOnBlackwell) {
    for (int sm : {100, 103, 107}) {
        for (int sm_count : {148, 152, 212}) {
            EXPECT_TRUE(ll_lsa_cft_compact_shape(8, 256, 8, sm, sm_count));
            EXPECT_TRUE(ll_lsa_cft_compact_shape(6, 384, 8, sm, sm_count));
            EXPECT_TRUE(ll_lsa_cft_compact_shape(6, 384, 64, sm, sm_count));
        }
    }
    for (int sm : {90, 101, 110}) {
        EXPECT_FALSE(ll_lsa_cft_compact_device_supported(sm, 152));
        EXPECT_FALSE(ll_lsa_cft_compact_shape(8, 256, 8, sm, 152));
    }
    EXPECT_FALSE(ll_lsa_cft_compact_device_supported(100, 0));
    EXPECT_FALSE(ll_lsa_cft_compact_device_supported(100, -1));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(8, 256, 8, 100, 0));
}

TEST(LlKernelSelection, TinyCountedSlotsStayWithinUint32RankMask) {
    EXPECT_EQ(ll_lsa_cft_tiny_num_sms(true, 1, 8), 1);
    EXPECT_EQ(ll_lsa_cft_tiny_num_sms(true, 4, 32), 4);
    EXPECT_EQ(ll_lsa_cft_tiny_num_sms(true, 1, 64), 0);
    EXPECT_EQ(ll_lsa_cft_tiny_num_sms(true, 4, 64), 0);
    EXPECT_EQ(ll_lsa_cft_tiny_num_sms(false, 4, 8), 0);
}

TEST(LlKernelSelection, CountedSelfUsesSinglePublisherArrival) {
    EXPECT_EQ(ll_lsa_cft_expected_arrivals(false, false, 212), 1u);
    EXPECT_EQ(ll_lsa_cft_expected_arrivals(false, true, 4096), 1u);
    EXPECT_EQ(ll_lsa_cft_expected_arrivals(true, true, 4096), 1u);
    EXPECT_EQ(ll_lsa_cft_expected_arrivals(true, false, 212), 424u);
}

TEST(LlKernelSelection, CountedRecvRowsPerWarpRequireEligibleGeometry) {
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 8, 4), 4);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 8, 8), 8);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 6, 8), 8);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 6, 2), 2);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 8, 1), 1);
    // Two top-k entries per lane: eight rows up to top-8, four up to top-16.
    EXPECT_EQ(ll_lsa_cft_max_recv_rows_per_warp(1), 8);
    EXPECT_EQ(ll_lsa_cft_max_recv_rows_per_warp(8), 8);
    EXPECT_EQ(ll_lsa_cft_max_recv_rows_per_warp(9), 4);
    EXPECT_EQ(ll_lsa_cft_max_recv_rows_per_warp(16), 4);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 9, 4), 4);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 9, 8), 4);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 16, 8), 4);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 16, 2), 2);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 16, 1), 1);
    for (int topk = 1; topk <= kLlLsaCftCompactMaxTopk; ++topk) {
        for (int requested : {1, 2, 4, 8}) {
            const int rows = ll_lsa_cft_select_recv_rows_per_warp(true, true, topk, requested);
            EXPECT_LE(topk, 2 * (32 / rows)) << topk << " " << requested;
        }
        // One top-k entry per lane for ordinary headers.
        EXPECT_LE(topk, 32 / ll_lsa_cft_ordinary_rows_per_warp(topk)) << topk;
    }
    EXPECT_EQ(ll_lsa_cft_ordinary_rows_per_warp(8), 4);
    EXPECT_EQ(ll_lsa_cft_ordinary_rows_per_warp(16), 2);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 8, 16), 1);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(false, true, 8, 4), 1);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, false, 8, 4), 1);
    EXPECT_EQ(ll_lsa_cft_select_recv_rows_per_warp(true, true, 8, 3), 1);
}

TEST(LlKernelSelection, CountedRecvRowsDefaultPolicyUsesMeasuredCrossovers) {
    EXPECT_EQ(ll_lsa_cft_default_recv_rows_per_warp(1), 1);
    EXPECT_EQ(ll_lsa_cft_default_recv_rows_per_warp(31), 1);
    EXPECT_EQ(ll_lsa_cft_default_recv_rows_per_warp(32), 4);
    EXPECT_EQ(ll_lsa_cft_default_recv_rows_per_warp(63), 4);
    EXPECT_EQ(ll_lsa_cft_default_recv_rows_per_warp(64), 8);
    EXPECT_EQ(ll_lsa_cft_default_recv_rows_per_warp(4096), 8);
}

TEST(LlKernelSelection, CountedDestinationDescriptorRoundTrips) {
    static_assert(kLlCftCountedDestRankMask >= static_cast<unsigned>(kLlLsaCftMaxRanks - 1),
                  "packed destination covers the admitted rank range");
    static_assert(kLlCftCountedDestSlotLimit >= (1u << kLlLsaCftCtaShift),
                  "packed destination covers the public slot range");
    for (unsigned rank : {0u, 7u, 71u, 255u, 511u, static_cast<unsigned>(kLlLsaCftMaxRanks - 1)}) {
        for (unsigned slot : {0u, 1u, 4095u, (1u << 20) - 1u}) {
            const unsigned packed = ll_lsa_cft_pack_counted_dest(rank, slot);
            EXPECT_EQ(ll_lsa_cft_counted_dest_rank(packed), static_cast<int>(rank));
            EXPECT_EQ(ll_lsa_cft_counted_dest_slot(packed), static_cast<int>(slot));
        }
    }
}

TEST(LlKernelSelection, UnitCountControlPacksEp8MaskBesideSelfSlot) {
    static_assert(kLlCftUnitCountRankLimit >= 8, "unit-count control must cover EP=8");
    for (unsigned selfSlotPlusOne : {0u, 1u, 4096u, (1u << 20) - 1u}) {
        for (unsigned destinationMask : {0u, 1u, 0x55u, 0xffu}) {
            const unsigned control = ll_lsa_cft_pack_unit_count_control(
                selfSlotPlusOne, destinationMask);
            EXPECT_EQ(
                ll_lsa_cft_unit_count_self_slot(control),
                static_cast<int>(selfSlotPlusOne) - 1);
            EXPECT_EQ(
                ll_lsa_cft_unit_count_destination_mask(control),
                destinationMask);
        }
    }
}

TEST(LlKernelSelection, CftGroupTopkBoundSizesExactHeaders) {
    EXPECT_EQ(cft_group_topk_bound(0), kLlMaxForwardingTopk);
    EXPECT_EQ(cft_group_topk_bound(6), 6);
    EXPECT_EQ(cft_group_topk_bound(8), 8);
    EXPECT_EQ(cft_group_topk_bound(MAX_NUM_TOPK), kLlMaxForwardingTopk);
    EXPECT_EQ(
        get_dispatch_hdr_sz(cft_group_topk_bound(6), NCCL_EP_LAYOUT_RANK_MAJOR),
        64u);
    EXPECT_EQ(
        get_dispatch_hdr_sz(cft_group_topk_bound(8), NCCL_EP_LAYOUT_RANK_MAJOR),
        80u);
}

TEST(LlKernelSelection, CftNvfp4Top16JitPreservesPhysicalViewsAndGenericGeometry) {
    // EP16 with 32 local experts and top-16: the general kernel's source for
    // this shape (the compact counted kernel takes it as well).
    EXPECT_TRUE(ll_lsa_cft_inline_counted_shape(16));
    EXPECT_EQ(cft_group_topk_bound(16), 16);
    EXPECT_EQ(get_dispatch_hdr_sz(cft_group_topk_bound(16), NCCL_EP_LAYOUT_RANK_MAJOR), 144u);
    for (auto dtype : {ncclBfloat16, ncclFloat4x2}) {
        const int physicalHidden = dtype == ncclBfloat16 ? 1024 : 2048;
        nccl_ep::DispatchKernelSpec spec{};
        ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
            NCCL_EP_DISP_QUANT_FWD, dtype, ncclUint8, &spec), ncclSuccess);
        // 2048 packed bytes per token: 256 uint8 scales (one per 16 values).
        const std::string source = ll_dispatch_jit_source(
            spec, physicalHidden, 16, NCCL_EP_LAYOUT_RANK_MAJOR, true, false, dtype,
            LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
            0, 0, false, true, false, 32, 16, 32, 1, 32, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE,
            NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32, false, false, 0, false, 256);
        EXPECT_NE(source.find("dispatch_kernel_impl_cft_rm_lsa<"), std::string::npos);
        EXPECT_NE(source.find(std::string(",\n      ") +
            std::to_string(physicalHidden) + ",\n      16,\n      int32_t,\n      " +
            (dtype == ncclBfloat16 ? "ncclBfloat16" : "ncclFloat4x2") + ",\n"), std::string::npos);
        EXPECT_NE(source.find(", NCCL_EP_DISP_QUANT_FWD, 256>(p);"), std::string::npos);
    }
}

TEST(LlKernelSelection, CftJitSeparatesSenderModes) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &spec), ncclSuccess);
    const std::string counted = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, false, true, 4, 8, 32, 1, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32);
    const std::string uncounted = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, false, false, 4, 8, 32, 1, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32);
    const std::string zeroCopy = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, true, false, 4, 8, 32, 1, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32);
    EXPECT_NE(counted, uncounted);
    EXPECT_NE(uncounted, zeroCopy);
    const std::string twoWords = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, false, false, 4, 8, 32, 1, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 2, ncclFloat32);
    EXPECT_NE(uncounted, twoWords);
    EXPECT_NE(counted.find("device/ll/ll_dispatch_cft_lsa.cuh"), std::string::npos);
    EXPECT_NE(counted.find("dispatch_kernel_impl_cft_rm_lsa<"), std::string::npos);
    EXPECT_NE(counted.find(", 1>(p);"), std::string::npos);
}

TEST(LlKernelSelection, CftJitAppendsRecipeAndScaleRowLast) {
    nccl_ep::DispatchKernelSpec noneSpec{};
    nccl_ep::DispatchKernelSpec fwdSpec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &noneSpec), ncclSuccess);
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_FWD, ncclFloat8e4m3, ncclFloat32, &fwdSpec), ncclSuccess);
    const auto sourceFor = [](const nccl_ep::DispatchKernelSpec& spec, ncclDataType_t dtype, int scaleBytes) {
        return ll_dispatch_jit_source(
            spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, false, dtype,
            LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
            0, 0, false, true, false, 32, 16, 32, 8, 32, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_LOCAL, 1, 8, ncclFloat32,
            false, false, 0, false, scaleBytes);
    };
    // Unquantized dispatch emits no recipe or scale arguments.
    const std::string none = sourceFor(noneSpec, ncclBfloat16, 0);
    EXPECT_NE(none.find(", 1>(p);"), std::string::npos);
    EXPECT_EQ(none.find("NCCL_EP_DISP_QUANT"), std::string::npos);
    // Forwarded scales append the recipe and the caller's scale row in bytes
    // after the defaulted empty-source, scalar-fill, fill-CTA and mixed arguments.
    const std::string v3 = sourceFor(fwdSpec, ncclFloat8e4m3, 224);
    EXPECT_NE(v3.find(", 1, false, false, 0, false, NCCL_EP_DISP_QUANT_FWD, 224>(p);"), std::string::npos);
    EXPECT_NE(sourceFor(fwdSpec, ncclFloat8e4m3, 256), v3);
}
TEST(LlKernelSelection, ForwardedScalesSelectLsaKernels) {
    // QUANT_FWD (pre-quantized tokens + caller scales) uses the LSA kernels like NONE; scales are forwarded as opaque bytes.
    for (int hidden : {2048, 4096, 7168}) {
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kTma, hidden, ncclBfloat16), LlDispatchAlgo::k2SidedRmLsaTma);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kSimt, hidden, ncclBfloat16), LlDispatchAlgo::k2SidedRmLsa);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kUniversal, hidden, ncclBfloat16), LlDispatchAlgo::kDefault);
    }
    // Not NVLink-only, expert-major, or partial tiles keep the general kernel.
    EXPECT_EQ(ll_dispatch_select_algo(false, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
        NcclEpDispatchLsaMode::kTma, 4096, ncclBfloat16), LlDispatchAlgo::kDefault);
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_EXPERT_MAJOR, false,
        NcclEpDispatchLsaMode::kTma, 4096, ncclBfloat16), LlDispatchAlgo::kDefault);
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
        NcclEpDispatchLsaMode::kTma, 2880, ncclBfloat16), LlDispatchAlgo::kDefault);
}

TEST(LlKernelSelection, ForwardedScalesNarrowWireDtypesNeedWiderTiles) {
    // 1-byte wire elements (fp8, packed fp4) move 16 bytes per lane, so a warp tile is 512 elements, not 256.
    for (auto dtype : {ncclFloat8e4m3, ncclFloat8e5m2, ncclFloat4x2}) {
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kTma, 256, dtype), LlDispatchAlgo::kDefault);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kTma, 512, dtype), LlDispatchAlgo::k2SidedRmLsaTma);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kSimt, 1024, dtype), LlDispatchAlgo::k2SidedRmLsa);
    }
    // 2-byte elements keep the 256-element tile; 4-byte elements need 128.
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
        NcclEpDispatchLsaMode::kTma, 256, ncclBfloat16), LlDispatchAlgo::k2SidedRmLsaTma);
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE, NCCL_EP_LAYOUT_RANK_MAJOR, false,
        NcclEpDispatchLsaMode::kTma, 128, ncclFloat32), LlDispatchAlgo::k2SidedRmLsaTma);
}

template <ncclDataType_t kDtype>
static void checkForwardedTmaStageExtent() {
    // Match the compiled device's physical input-row stride independently of
    // the host helper; FP4 tensor widths already count packed bytes.
    for (int hidden : {512, 7168}) {
        const int deviceInputBytes = hidden * nccl_ep::size_u8<kDtype>();
        EXPECT_EQ(ll_dispatch_tma_input_bytes(kDtype, hidden), deviceInputBytes);
        for (int scaleBytes : {16, 224}) {
            constexpr int headerBytes = 80;
            constexpr int ranks = 8;
            constexpr int smemLimit = 64 * 1024;
            const auto config = dispatch_tma_smem::choose_config(
                ll_dispatch_tma_input_bytes(kDtype, hidden) + scaleBytes,
                headerBytes, smemLimit, ranks);
            ASSERT_TRUE(config.feasible);
            const int deviceStageBytes = dispatch_tma_smem::per_stage_bytes(
                deviceInputBytes + scaleBytes, headerBytes);
            const int deviceCacheBegin = config.num_stages * deviceStageBytes;
            EXPECT_EQ(config.dynamic_smem_bytes,
                deviceCacheBegin + dispatch_tma_smem::rank_cache_bytes(ranks));
            EXPECT_LE(config.dynamic_smem_bytes, smemLimit);
        }
    }
}

TEST(LlKernelSelection, ForwardedTmaAllocationCoversPhysicalStageRingAndRankCache) {
    checkForwardedTmaStageExtent<ncclFloat4x2>();
    checkForwardedTmaStageExtent<ncclFloat8e4m3>();
    checkForwardedTmaStageExtent<ncclFloat8e5m2>();
    checkForwardedTmaStageExtent<ncclFloat16>();
    checkForwardedTmaStageExtent<ncclBfloat16>();
    checkForwardedTmaStageExtent<ncclFloat32>();
    EXPECT_EQ(ll_dispatch_tma_input_bytes(ncclBfloat16, 7168), 14336);
}

TEST(LlKernelSelection, EmptyCountedControlCtaDoesNotRelaxPositiveTokenGrid) {
    EXPECT_TRUE(ll_lsa_cft_use_empty_counted_geometry(true, 0, 1));
    EXPECT_FALSE(ll_lsa_cft_use_empty_counted_geometry(false, 0, 1));
    EXPECT_FALSE(ll_lsa_cft_use_empty_counted_geometry(true, 0, 2));
    EXPECT_FALSE(ll_lsa_cft_use_empty_counted_geometry(true, 1, 1));
    EXPECT_FALSE(ll_lsa_cft_use_compact_counted_geometry(true, 0, 1));
    for (int t : {1, 2, 4, 64, 4096}) {
        EXPECT_TRUE(ll_lsa_cft_use_compact_counted_geometry(true, t, t));
        EXPECT_FALSE(ll_lsa_cft_use_compact_counted_geometry(true, t, t + 1));
    }
}

TEST(LlKernelSelection, EmptyCountedJitHasDistinctCompileTimeControlPath) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_FWD, ncclFloat8e4m3, ncclUint8, &spec), ncclSuccess);
    const auto sourceFor = [&](bool empty) {
        return ll_dispatch_jit_source(
            spec, 7168, 6, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclFloat8e4m3,
            LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
            0, 0, false, true, true, 8, 8, 48, 1, 1, 1,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_LOCAL,
            1, 1, ncclFloat32, empty, false, 0, false, 224);
    };
    const auto positive = sourceFor(false), empty = sourceFor(true);
    EXPECT_NE(positive, empty);
    EXPECT_NE(positive.find(", 1, false, false, 0, false, NCCL_EP_DISP_QUANT_FWD, 224>(p);"), std::string::npos);
    EXPECT_NE(empty.find(", 1, true, false, 0, false, NCCL_EP_DISP_QUANT_FWD, 224>(p);"), std::string::npos);
}

TEST(LlKernelSelection, CftIdTailAlignmentUsesCallerBaseAndRowWidth) {
    for (uintptr_t base : {uintptr_t(0x10000), uintptr_t(0x10040)}) {
        for (uintptr_t offset : {uintptr_t(0), uintptr_t(4), uintptr_t(8), uintptr_t(12)}) {
            const auto* ids = reinterpret_cast<const int32_t*>(base + offset);
            // A top-k that is a multiple of four fills unused ID rows with
            // 16-byte vectors, another even top-k with 8-byte vectors.
            for (int topk : {4, 8, 12, 16, 28}) {
                EXPECT_EQ(ll_cft_scalar_id_tail_needed(topk, ids), offset != 0) << topk;
            }
            for (int topk : {2, 6, 10, 14}) {
                EXPECT_EQ(ll_cft_scalar_id_tail_needed(topk, ids), (offset & 7u) != 0) << topk;
            }
            // Odd top-k widths always use scalar unused-ID stores.
            for (int topk : {1, 3, 5, 7, 9, 15}) {
                EXPECT_FALSE(ll_cft_scalar_id_tail_needed(topk, ids)) << topk;
            }
        }
    }
}

TEST(LlKernelSelection, CftScalarIdTailPreservesAlignedSourceAndEmptyProtocol) {
    for (int topk : {6, 8}) for (bool empty : {false, true}) for (bool wideIds : {false, true}) {
        nccl_ep::DispatchKernelSpec spec{};
        ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(NCCL_EP_DISP_QUANT_FWD,
            ncclFloat8e4m3, topk == 8 ? ncclFloat32 : ncclUint8, &spec), ncclSuccess);
        const auto source = [&](bool scalar) {
            return ll_dispatch_jit_source(spec, 7168, topk, NCCL_EP_LAYOUT_RANK_MAJOR,
                true, wideIds, ncclFloat8e4m3, LlDispatchAlgo::kCftRmLsa,
                false, false, true, true, true, 0, 0, false,
                true, true, 8, 8, topk == 8 ? 32 : 48,
                empty ? 1 : 8, 1, 0,
                LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE,
                NCCL_EP_EXPERT_ID_GLOBAL, empty ? 1 : 8, 1, ncclFloat32,
                empty, scalar);
        };
        const std::string aligned = source(false);
        std::string scalar = source(true);
        EXPECT_NE(scalar, aligned);
        const std::string scalarSuffix = ", true>(p);";
        auto pos = scalar.rfind(scalarSuffix);
        ASSERT_NE(pos, std::string::npos);
        scalar.replace(pos, scalarSuffix.size(), ">(p);");
        if (!empty) {
            const std::string explicitNonempty = ", false>(p);";
            pos = scalar.rfind(explicitNonempty);
            ASSERT_NE(pos, std::string::npos);
            scalar.replace(pos, explicitNonempty.size(), ">(p);");
        }
        EXPECT_EQ(scalar, aligned);
        EXPECT_NE(aligned.find("__launch_bounds__(256, 1)"), std::string::npos);
    }
}

TEST(LlKernelSelection, TailFillCtasFollowUnusedOutputExtent) {
    // DeepSeek-V3 EP8, top-k 8: eight sources x 32 B per unused ID row.
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 1, 8, 1, -1), 64);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 64, 8, 64, -1), 63);  // 8 x 4032 rows x 32 B / 16 KiB
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 128, 8, 128, -1), 62);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 256, 8, 256, -1), 60);
    // Token plus fill CTAs stay within a grid of 320.
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 288, 8, 288, -1), 32);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 320, 8, 320, -1), 0);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 1024, 8, 1024, -1), 0);
    // 16 KiB per fill CTA; below 64 KiB the receive warps keep the fill.
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 512, 1, 8, 1, -1), 8);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 256, 1, 8, 1, -1), 0);
    // An extent sized to the batch has no tail.
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 16, 16, 8, 16, -1), 0);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 16, 16, 8, 16, 8), 0);
    // NCCL_EP_LL_CFT_TAIL_FILL_CTAS: 0 disables, n forces up to the bit budget.
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 1, 8, 1, 0), 0);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 1, 8, 1, 4), 4);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 256, 1, 8, 1, 2), 2);
    EXPECT_EQ(ll_lsa_cft_tail_fill_ctas(8, 4096, 1, 8, 1, 1000), kLlCftTailFillMaxCtas);
    static_assert(kLlCftTailFillMaxCtas <= 64, "one request bit per tail-fill CTA");
}

TEST(LlKernelSelection, MixedSourcesFollowTheGroupNotTheLocalTokenCount) {
    // Selectable compact kernel: a qualified shape, direct output windows, a
    // compact header shape and a positive threshold. Nothing here depends on
    // one rank's token count, so every rank of a dispatch agrees.
    EXPECT_TRUE(ll_lsa_cft_mixed_sources(true, true, 8, 256, true));
    EXPECT_TRUE(ll_lsa_cft_mixed_sources(true, true, 6, 1, true));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 8, 0, true));    // threshold 0: compact kernel off
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(false, true, 8, 256, true)); // not a compact shape
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, false, 8, 256, true)); // staged output
    EXPECT_TRUE(ll_lsa_cft_mixed_sources(true, true, 16, 256, true));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, kLlLsaCftCompactMaxTopk + 1, 256, true)); // no compact header
    static_assert(kLlLsaCftCountedMaxTokensDefault == 0 ||
                  ll_lsa_cft_mixed_sources(true, true, 8, kLlLsaCftCountedMaxTokensDefault, true));
    // Not requested (NCCL_EP_LL_CFT_MIXED_SOURCES unset): both kernels keep
    // their single-form receive path, whatever the shape and the threshold.
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 8, 256, false));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 16, 1, false));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 8, kLlLsaCftCountedMaxTokensDefault, false));
}

TEST(LlKernelSelection, WideReceiveNeverTriggersForAUniformBatch) {
    // Receive-group rows per iteration of the compact kernel at EP8: the
    // warps per source grow to eight at eight tokens, the rows per warp to
    // four at 32 tokens and eight at 64.
    const auto groupRows = [](int tokens) {
        const int groups = std::min(8, (8 + tokens - 1) / tokens);
        return (8 / groups) * ll_lsa_cft_default_recv_rows_per_warp(tokens);
    };
    for (int tokens = 1; tokens <= 1024; ++tokens) {
        EXPECT_FALSE(ll_lsa_cft_wide_recv(tokens, groupRows(tokens))) << tokens;
    }
    // A much larger source than this rank is handed to the tail-fill CTAs.
    EXPECT_TRUE(ll_lsa_cft_wide_recv(64, groupRows(1)));
    EXPECT_TRUE(ll_lsa_cft_wide_recv(4096, groupRows(2)));
    EXPECT_TRUE(ll_lsa_cft_wide_recv(4096, groupRows(64)));
    EXPECT_FALSE(ll_lsa_cft_wide_recv(16, groupRows(1)));
}

TEST(LlKernelSelection, MixedSourcesAppendOneTemplateArgumentToBothKernels) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(NCCL_EP_DISP_QUANT_FWD,
        ncclFloat8e4m3, ncclFloat32, &spec), ncclSuccess);
    const auto source = [&](bool counted, int fillCtas, bool mixed) {
        return ll_dispatch_jit_source(spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR,
            true, false, ncclFloat8e4m3, LlDispatchAlgo::kCftRmLsa,
            false, false, true, true, true, 0, 0, false,
            true, counted, counted ? 8 : 32, 8, 32,
            counted ? 1 : 8, counted ? 1 : 32, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE,
            NCCL_EP_EXPERT_ID_GLOBAL, 1, 1, ncclFloat32,
            false, false, fillCtas, mixed);
    };
    for (bool counted : {false, true}) {
        for (int fillCtas : {0, 64}) {
            if (!counted && fillCtas != 0) continue;
            const std::string base = source(counted, fillCtas, false);
            std::string mixed = source(counted, fillCtas, true);
            EXPECT_NE(mixed, base);
            const std::string suffix = fillCtas != 0
                ? ", true>(p);"
                : ", false, false, 0, true>(p);";
            const auto pos = mixed.rfind(suffix);
            ASSERT_NE(pos, std::string::npos);
            mixed.replace(pos, suffix.size(), ">(p);");
            EXPECT_EQ(mixed, base);
        }
    }
}

TEST(LlKernelSelection, TailFillCtasAppendOneTemplateArgument) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(NCCL_EP_DISP_QUANT_FWD,
        ncclFloat8e4m3, ncclFloat32, &spec), ncclSuccess);
    const auto source = [&](int fillCtas) {
        return ll_dispatch_jit_source(spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR,
            true, false, ncclFloat8e4m3, LlDispatchAlgo::kCftRmLsa,
            false, false, true, true, true, 0, 0, false,
            true, true, 8, 8, 32,
            1, 1, 1,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE,
            NCCL_EP_EXPERT_ID_GLOBAL, 1, 1, ncclFloat32,
            false, false, fillCtas);
    };
    const std::string base = source(0);
    std::string filled = source(64);
    EXPECT_NE(filled, base);
    const std::string suffix = ", false, false, 64>(p);";
    const auto pos = filled.rfind(suffix);
    ASSERT_NE(pos, std::string::npos);
    filled.replace(pos, suffix.size(), ">(p);");
    EXPECT_EQ(filled, base);
}

namespace {
using namespace nccl_ep::ll;

TEST(LlHierProtocol, SenderSelectionIsLocal) {
  EXPECT_TRUE(hierSelectDirect(1, 0));
  EXPECT_TRUE(hierSelectDirect(1, 1));
  EXPECT_FALSE(hierSelectDirect(1, 256));
  EXPECT_FALSE(hierSelectDirect(0, 1));
  // Peers may choose independently in the same dispatch generation.
  const int tokens[] = {0, 1, 2, 256};
  const bool expected[] = {true, true, false, false};
  for (int rank = 0; rank < 4; ++rank) {
    EXPECT_EQ(hierSelectDirect(1, tokens[rank]), expected[rank]);
  }
}

TEST(LlHierProtocol, CompactHeaderWrapsWithoutChangingDeliveryMode) {
  EXPECT_EQ(sizeof(HierDeliveryHeader), 8u);
  EXPECT_EQ(offsetof(HierDeliveryHeader, control), 4u);
  for (uint64_t epoch = 0; epoch < 256; ++epoch) {
    for (bool direct : {false, true}) {
      HierDeliveryHeader header{0xffU, hierPacketControl(epoch, direct)};
      EXPECT_EQ(hierDeliveryIsDirect(&header), direct);
      EXPECT_EQ(header.control & 15U, (epoch + 1) % 16);
      EXPECT_EQ(header.control & ~31U, 0U);
      EXPECT_EQ(header.control, hierPacketControl(epoch + 16, direct));
      // A label match is not a match of the final slot's full ready tag.
      EXPECT_NE(epoch + 1, epoch + 17);
    }
  }
}

TEST(LlHierProtocol, EntryMaskAddressesTwoNvl72Domains) {
  for (int rank = 0; rank < 144; ++rank) {
    // Entry one targets the second expert on any GPU, including GPU 143.
    // Entry zero is a disabled duplicate, so it cannot suppress entry one.
    const uint16_t experts[] = {uint16_t(rank * 2), uint16_t(rank * 2 + 1)};
    const HierDeliveryHeader header{2U, hierPacketControl(0, false)};
    EXPECT_FALSE(hierDeliveryEntryEnabled(&header, 0));
    ASSERT_TRUE(hierDeliveryEntryEnabled(&header, 1));
    EXPECT_EQ(experts[1] / 2, rank);
    EXPECT_FALSE(hierDeliveryEntryEnabled(&header, -1));
    EXPECT_FALSE(hierDeliveryEntryEnabled(&header, 32));
  }
  const HierDeliveryHeader last{uint32_t(1) << 31, 0};
  EXPECT_TRUE(hierDeliveryEntryEnabled(&last, 31));
}

TEST(LlHierProtocol, SparseRelayTerminalIncludesZeroAndRequiresSendCtaZero) {
  for (uint64_t epoch = 0; epoch < 64; ++epoch) {
    EXPECT_FALSE(hierDeliveryRelayComplete(0, epoch, 0));
    EXPECT_TRUE(hierDeliveryRelayComplete(epoch + 1, epoch, 17));
    for (int count : {0, 1, 17, 255}) {
      const auto relay = hierDeliveryCount(epoch, count, false);
      EXPECT_EQ(hierDeliveryDecode(relay, epoch), count);
      EXPECT_TRUE(hierDeliveryRelayComplete(relay, epoch, 0));
      EXPECT_FALSE(hierDeliveryRelayComplete(relay, epoch, 1));
      EXPECT_FALSE(hierDeliveryRelayComplete(relay, epoch + 2, 0));
      // Direct completions additionally require the strong full-generation
      // counter and cannot be consumed as ordinary relay terminals.
      EXPECT_FALSE(hierDeliveryRelayComplete(hierDeliveryCount(epoch, count, true), epoch, 0));
    }
  }
}

TEST(LlHierProtocol, StrongCountersSurviveSkippedDirectEpochsAndPackedEpochWrap) {
  uint64_t history[2] = {}, remote[2] = {};
  for (uint64_t epoch : {uint64_t(0), uint64_t(1), uint64_t(16), uint64_t(17), uint64_t(1) << 30,
                         (uint64_t(1) << 30) + 1, uint64_t(1) << 32, (uint64_t(1) << 32) + 1}) {
    const int bank = epoch & 1;
    const uint64_t tag = epoch + 1;
    remote[bank] += tag - history[bank];
    history[bank] = tag;
    EXPECT_EQ(remote[bank], tag);
  }
  const uint64_t old = hierDeliveryCount(0, 1, true);
  const uint64_t freshEpoch = uint64_t(1) << 30;
  EXPECT_EQ(old, hierDeliveryCount(freshEpoch, 1, true));
  EXPECT_EQ(hierDeliveryDecode(old, freshEpoch), 1);
  EXPECT_NE(uint64_t(1), freshEpoch + 1);  // stale strong counter must fail
}
TEST(LlHierProtocol, StridedPeersPreserveDenseContextOrdinals) {
  for (int domains : {2, 3, 4}) {
    for (int localSize : {1, 4, 8, 72}) {
      const int ranks = domains * localSize;
      for (int stride : {1, domains}) {
        for (int first = 0; first + (localSize - 1) * stride < ranks; ++first) {
          std::vector<bool> local(ranks, false);
          for (int i = 0; i < localSize; ++i) {
            local[first + i * stride] = true;
          }
          int ordinal = 0;
          for (int peer = 0; peer < ranks; ++peer) {
            if (!local[peer]) {
              EXPECT_EQ(hierRemotePeerOrdinal(peer, first, localSize, stride), ordinal);
              ++ordinal;
            }
          }
          EXPECT_EQ(ordinal, ranks - localSize);
          for (int numWarps : {1, 4, 8}) {
            std::vector<int> owners(ranks - localSize, 0);
            for (int warp = 0; warp < numWarps; ++warp) {
              for (int peer = warp; peer < ranks; peer += numWarps) {
                if (!local[peer]) {
                  const int index = hierRemotePeerOrdinal(peer, first, localSize, stride);
                  ASSERT_GE(index, 0);
                  ASSERT_LT(index, owners.size());
                  ++owners[index];
                }
              }
            }
            for (int count : owners) {
              EXPECT_EQ(count, 1);
            }
          }
        }
      }
    }
  }
}
}  // namespace
