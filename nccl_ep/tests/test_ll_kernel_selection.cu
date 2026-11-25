/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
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
            rank_owns_experts, rank_owns_tokens, 0, 0, false, false,
            4, 0, 0, 0, 0, 0, 0, ncclFloat32);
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

TEST(LlKernelSelection, CftJitSeparatesOutputModes) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &spec), ncclSuccess);
    const std::string staged = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, false, 4, 8, 32, 1,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 8, ncclFloat32);
    const std::string zeroCopy = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, true, 4, 8, 32, 1,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 8, ncclFloat32);
    EXPECT_NE(staged, zeroCopy);
    const std::string twoWords = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, false, 4, 8, 32, 1,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 2, ncclFloat32);
    EXPECT_NE(staged, twoWords);
    EXPECT_NE(staged.find("device/ll/ll_dispatch_cft_lsa.cuh"), std::string::npos);
    EXPECT_NE(staged.find("dispatch_kernel_impl_cft_rm_lsa<"), std::string::npos);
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
            0, 0, false, true, 32, 16, 32, 8,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_LOCAL, 8, ncclFloat32,
            scaleBytes);
    };
    // Unquantized dispatch emits no recipe or scale arguments.
    const std::string none = sourceFor(noneSpec, ncclBfloat16, 0);
    EXPECT_NE(none.find(")>(p);"), std::string::npos);
    EXPECT_EQ(none.find("NCCL_EP_DISP_QUANT"), std::string::npos);
    // Forwarded scales append the recipe and the caller's scale row in bytes.
    const std::string v3 = sourceFor(fwdSpec, ncclFloat8e4m3, 224);
    EXPECT_NE(v3.find("), NCCL_EP_DISP_QUANT_FWD, 224>(p);"), std::string::npos);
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
