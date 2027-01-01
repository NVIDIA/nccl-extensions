/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <climits>
#include <cstdlib>
#include "nccl_ep.h"
#include "device/ll/ll_hier_delivery.cuh"
#include <cstddef>
#include <initializer_list>
#include <vector>
#include "device/jit/ll_dispatch_jit.cuh"
#include "device/jit/ll_combine_jit.cuh"
#include "../nccl_ep_test_internal.h"  // ncclEp_test_getLlCftDispatchSettings
#include <set>
#include <string>
#include <utility>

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
                    mode == NcclEpDispatchLsaMode::kTma ? LlDispatchAlgo::k2SidedLsaTma :
                                                        LlDispatchAlgo::k2SidedLsaSimt);
            }
        }
    }
}

TEST(LlKernelSelection, DsFp8DispatchSupportsTmaAndSimt) {
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4,
        NCCL_EP_LAYOUT_RANK_MAJOR, false, NcclEpDispatchLsaMode::kTma, 7168, ncclBfloat16),
        LlDispatchAlgo::k2SidedLsaTma);
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4,
        NCCL_EP_LAYOUT_RANK_MAJOR, false, NcclEpDispatchLsaMode::kSimt, 7168, ncclBfloat16),
        LlDispatchAlgo::k2SidedLsaSimt);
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

// Enforcing k2SidedLsa only reads lsaEligible, never oneSidedEligible -- pass false for the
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
            4, 0, 0, 0, 0, 0, 0, 0, 1, 0, ncclFloat32, LlFlatPlacement::kNone, false, false);
    };

    EXPECT_NE(source_for(true, true).find("false, false, true, true, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
    EXPECT_NE(source_for(false, true).find("false, false, false, true, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
    EXPECT_NE(source_for(true, false).find("false, false, true, false, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
}

// Every dispatch kernel takes the placement as an explicit template argument: kNone for the other layouts.
TEST(LlKernelSelection, DispatchJitPassesFlatPlacement) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &spec), ncclSuccess);

    const auto source_for = [&](LlDispatchAlgo algo, LlFlatPlacement placement) {
        const bool cft = algo == LlDispatchAlgo::kCftRmLsa;
        return ll_dispatch_jit_source(
            spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, false, ncclBfloat16, algo, false, false, cft,
            true, true, 2, 0, false, false, false, 32, 4, 96, 4, 96, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_LOCAL, 1, 1, ncclFloat32, placement, false, false);
    };

    for (const LlDispatchAlgo algo : {LlDispatchAlgo::kDefault, LlDispatchAlgo::k2SidedLsaSimt,
                                      LlDispatchAlgo::k2SidedLsaTma, LlDispatchAlgo::kCftRmLsa}) {
        const std::string none = source_for(algo, LlFlatPlacement::kNone);
        const std::string prefix = source_for(algo, LlFlatPlacement::kPrefix);
        const std::string atomic = source_for(algo, LlFlatPlacement::kAtomic);
        const std::string ordered = source_for(algo, LlFlatPlacement::kRankOrder);
        EXPECT_NE(ordered.find("nccl_ep::ll::LlFlatPlacement::kRankOrder"), std::string::npos);
        EXPECT_NE(none.find("nccl_ep::ll::LlFlatPlacement::kNone"), std::string::npos);
        EXPECT_NE(prefix.find("nccl_ep::ll::LlFlatPlacement::kPrefix"), std::string::npos);
        EXPECT_NE(atomic.find("nccl_ep::ll::LlFlatPlacement::kAtomic"), std::string::npos);
        EXPECT_EQ(prefix.find("LlFlatPlacement::kNone"), std::string::npos);
    }
    // The LSA-CFT kernel takes it after the receive rows per warp, ahead of its defaulted arguments.
    EXPECT_NE(source_for(LlDispatchAlgo::kCftRmLsa, LlFlatPlacement::kPrefix)
                  .find(", 1, nccl_ep::ll::LlFlatPlacement::kPrefix>(p);"),
              std::string::npos);
}

// Without a requested placement a flat output is atomic on the general kernel and prefix on the LSA kernels;
// kNone is not touched. The rank order of a compact rank-major output is prefix except on the LSA-CFT kernel.
TEST(LlKernelSelection, FlatPlacementDefaultFollowsTheKernel) {
    for (const LlDispatchAlgo algo : {LlDispatchAlgo::kDefault, LlDispatchAlgo::k2SidedLsaSimt,
                                      LlDispatchAlgo::k2SidedLsaTma, LlDispatchAlgo::kCftRmLsa}) {
        LlFlatPlacement expected = LlFlatPlacement::kPrefix;
        if (algo == LlDispatchAlgo::kDefault) {
            expected = LlFlatPlacement::kAtomic;
        }
        for (const bool rankMask : {false, true}) {
            EXPECT_EQ(ll_dispatch_flat_placement(LlFlatPlacement::kPrefix, true, rankMask, algo), expected);
            EXPECT_EQ(ll_dispatch_flat_placement(LlFlatPlacement::kNone, true, rankMask, algo),
                      LlFlatPlacement::kNone);
            LlFlatPlacement ordered = LlFlatPlacement::kPrefix;
            if (algo == LlDispatchAlgo::kCftRmLsa) {
                ordered = LlFlatPlacement::kRankOrder;
            }
            for (const bool kernelDefault : {false, true}) {
                EXPECT_EQ(ll_dispatch_flat_placement(LlFlatPlacement::kRankOrder, kernelDefault, rankMask, algo),
                          ordered);
            }
        }
    }
}

// With a rank mask the STORE LSA kernels place a flat output by prefix; nothing else changes the placement.
TEST(LlKernelSelection, FlatAtomicFallsBackToPrefixWithRankMask) {
    for (const LlDispatchAlgo algo : {LlDispatchAlgo::kDefault, LlDispatchAlgo::k2SidedLsaSimt,
                                      LlDispatchAlgo::k2SidedLsaTma, LlDispatchAlgo::kCftRmLsa}) {
        const bool store_lsa = algo == LlDispatchAlgo::k2SidedLsaSimt || algo == LlDispatchAlgo::k2SidedLsaTma;
        EXPECT_EQ(ll_dispatch_flat_placement(LlFlatPlacement::kAtomic, false, true, algo),
                  store_lsa ? LlFlatPlacement::kPrefix : LlFlatPlacement::kAtomic);
        EXPECT_EQ(ll_dispatch_flat_placement(LlFlatPlacement::kAtomic, false, false, algo),
                  LlFlatPlacement::kAtomic);
        for (const LlFlatPlacement placement : {LlFlatPlacement::kNone, LlFlatPlacement::kPrefix}) {
            EXPECT_EQ(ll_dispatch_flat_placement(placement, false, true, algo), placement);
        }
    }
}

TEST(LlKernelSelection, CombineRequiresFullReceiveTiles) {
    for (auto dtype : {ncclBfloat16, ncclFloat16, ncclFloat32}) {
        const int tile = dtype == ncclFloat32 ? 256 : 512;
        for (int hidden : {2880, tile / 2, tile - 16, tile + 16}) {
            const bool eligible = ll_combine_lsa_eligible(
                true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, hidden, dtype,
                NcclEpDispatchLsaMode::kTma);
            EXPECT_EQ(
                ll_combine_select_kernel(LlCombineKernel::k2SidedLsa, eligible, false),
                LlCombineKernel::kDefault);
        }
        for (int hidden : {tile, 3072, 7168}) {
            const bool eligible = ll_combine_lsa_eligible(
                true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, hidden, dtype,
                NcclEpDispatchLsaMode::kTma);
            EXPECT_EQ(
                ll_combine_select_kernel(LlCombineKernel::k2SidedLsa, eligible, false),
                LlCombineKernel::k2SidedLsa);
        }
    }
    EXPECT_EQ(
        ll_combine_select_kernel(
            LlCombineKernel::k2SidedLsa,
            ll_combine_lsa_eligible(
                true, NCCL_EP_COMB_QUANT_NONE, true, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
                NcclEpDispatchLsaMode::kTma),
            false),
        LlCombineKernel::kDefault);
    // With CFT, the LSA combine follows the LSA-CFT dispatch kernel (NCCL_EP_LL_CFT_LSA).
    for (bool cftLsa : {true, false}) {
        EXPECT_EQ(
            ll_combine_select_kernel(
                LlCombineKernel::k2SidedLsa,
                ll_combine_lsa_eligible(
                    true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, true, 7168, ncclBfloat16,
                    NcclEpDispatchLsaMode::kTma, 0, cftLsa),
                false),
            cftLsa ? LlCombineKernel::k2SidedLsa : LlCombineKernel::kDefault);
    }
    EXPECT_EQ(
        ll_combine_select_kernel(
            LlCombineKernel::k2SidedLsa,
            ll_combine_lsa_eligible(
                false, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
                NcclEpDispatchLsaMode::kTma),
            false),
        LlCombineKernel::kDefault);
}

// k1SidedLsa, unlike k2SidedLsa, still errors when the call IS LSA-eligible but 1-sided
// specifically isn't (oneSidedEligible=false) -- that's an in-domain request the enforcement can't
// honor, not an out-of-domain no-op. Falls back to kDefault only when not even LSA-eligible.
TEST(LlKernelSelection, OneSidedRequiresInDomainEligibility) {
    const bool lsa_eligible = ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
        NcclEpDispatchLsaMode::kTma);
    ASSERT_TRUE(lsa_eligible);
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k1SidedLsa, lsa_eligible, false),
        LlCombineKernel::kInvalid);
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k1SidedLsa, lsa_eligible, true),
        LlCombineKernel::k1SidedLsa);
    const bool not_lsa_eligible = ll_combine_lsa_eligible(
        false, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, false, 7168, ncclBfloat16,
        NcclEpDispatchLsaMode::kTma);
    ASSERT_FALSE(not_lsa_eligible);
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k1SidedLsa, not_lsa_eligible, false),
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
        ll_combine_select_kernel(LlCombineKernel::k2SidedLamportLsa, eligible, false),
        LlCombineKernel::k2SidedLamportLsa);
    // One-sided eligibility is irrelevant to it.
    EXPECT_EQ(
        ll_combine_select_kernel(LlCombineKernel::k2SidedLamportLsa, eligible, true),
        LlCombineKernel::k2SidedLamportLsa);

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
        {true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, 2880, 0},      // partial tile
        {true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR, 7168, 2},      // attention ranks
    };
    for (const auto& c : cases) {
        const bool not_eligible = ll_combine_lsa_eligible(
            c.nvlink_only, c.recipe, c.log_fmt, c.layout, false, c.hidden, ncclBfloat16, NcclEpDispatchLsaMode::kTma,
            c.attn_ranks);
        EXPECT_FALSE(not_eligible);
        EXPECT_EQ(
            ll_combine_select_kernel(LlCombineKernel::k2SidedLamportLsa, not_eligible, false),
            LlCombineKernel::kDefault);
    }
}

// The selectors take the LSA-CFT switch (NCCL_EP_LL_CFT_LSA, LlCftDispatchSettings::lsa) as an
// argument; these checks cover both values.
TEST(LlKernelSelection, CftDispatchSelection) {
    for (bool cftLsa : {true, false}) {
        const auto expected = cftLsa ? LlDispatchAlgo::kCftRmLsa : LlDispatchAlgo::kDefault;
        for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma}) {
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE,
                NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 7168, ncclBfloat16, 0, cftLsa), expected);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE,
                NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 2880, ncclBfloat16, 0, cftLsa), LlDispatchAlgo::kDefault);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4,
                NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 7168, ncclBfloat16, 0, cftLsa), LlDispatchAlgo::kDefault);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD,
                NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 7168, ncclFloat8e4m3, 0, cftLsa), expected);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD,
                NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 1024, ncclBfloat16, 0, cftLsa), expected);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD,
                NCCL_EP_LAYOUT_RANK_MAJOR, true, mode, 2048, ncclFloat4x2, 0, cftLsa), expected);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE,
                NCCL_EP_LAYOUT_EXPERT_MAJOR, true, mode, 7168, ncclBfloat16, 0, cftLsa), LlDispatchAlgo::kDefault);
        }
        // Without CFT the switch changes nothing.
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kTma, 7168, ncclBfloat16, 0, cftLsa), LlDispatchAlgo::k2SidedLsaTma);
    }
    // The argument defaults to the default of the variable: on.
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE, NCCL_EP_LAYOUT_RANK_MAJOR, true,
        NcclEpDispatchLsaMode::kTma, 7168, ncclBfloat16), LlDispatchAlgo::kCftRmLsa);
}

// Expert-major follows the rank-major selection rule on the STORE path: the LSA kernels place it from
// receive staging. Under CFT it keeps the general kernel.
TEST(LlKernelSelection, ExpertMajorDispatchSelectsLikeRankMajor) {
    const auto modes = {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma, NcclEpDispatchLsaMode::kUniversal};
    for (auto recipe : {NCCL_EP_DISP_QUANT_NONE, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_DISP_QUANT_DS_FP8E3M4}) {
        for (auto mode : modes) {
            for (bool nvlink : {false, true}) {
                for (bool cft : {false, true}) {
                    for (int hidden : {7168, 2880}) {
                        auto expected = ll_dispatch_select_algo(
                            nvlink, recipe, NCCL_EP_LAYOUT_RANK_MAJOR, cft, mode, hidden, ncclBfloat16);
                        if (cft) {
                            expected = LlDispatchAlgo::kDefault;
                        }
                        EXPECT_EQ(ll_dispatch_select_algo(nvlink, recipe, NCCL_EP_LAYOUT_EXPERT_MAJOR, cft, mode,
                                                          hidden, ncclBfloat16),
                                  expected);
                    }
                }
            }
        }
    }
    // A call whose TMA stage ring cannot fit takes the SIMT LSA kernel, in either layout and for every LSA recipe.
    const auto launchAlgo = [](ncclEpLayout_t layout, int maxDynamicSmem) {
        return ll_dispatch_launch_algo(true, NCCL_EP_DISP_QUANT_NONE, layout, false, NcclEpDispatchLsaMode::kTma,
                                       7168, ncclBfloat16, 0, 0, 6, maxDynamicSmem, 4, true);
    };
    EXPECT_EQ(launchAlgo(NCCL_EP_LAYOUT_EXPERT_MAJOR, 1024 * 1024), LlDispatchAlgo::k2SidedLsaTma);
    EXPECT_EQ(launchAlgo(NCCL_EP_LAYOUT_EXPERT_MAJOR, 4096), LlDispatchAlgo::k2SidedLsaSimt);
    EXPECT_EQ(launchAlgo(NCCL_EP_LAYOUT_RANK_MAJOR, 1024 * 1024), LlDispatchAlgo::k2SidedLsaTma);
    EXPECT_EQ(launchAlgo(NCCL_EP_LAYOUT_RANK_MAJOR, 4096), LlDispatchAlgo::k2SidedLsaSimt);
    for (auto layout : {NCCL_EP_LAYOUT_RANK_MAJOR, NCCL_EP_LAYOUT_EXPERT_MAJOR}) {
        EXPECT_EQ(ll_dispatch_launch_algo(true, NCCL_EP_DISP_QUANT_DS_FP8E3M4, layout, false,
                                          NcclEpDispatchLsaMode::kTma, 7168, ncclBfloat16, 0, 0, 6, 4096, 4, true),
                  LlDispatchAlgo::k2SidedLsaSimt);
        EXPECT_EQ(ll_dispatch_launch_algo(true, NCCL_EP_DISP_QUANT_FWD, layout, false,
                                          NcclEpDispatchLsaMode::kTma, 7168, ncclFloat8e4m3, 0, 224, 6, 4096, 4, true),
                  LlDispatchAlgo::k2SidedLsaSimt);
        // Other selections are not touched: the misfit matters to a TMA selection only.
        EXPECT_EQ(ll_dispatch_launch_algo(true, NCCL_EP_DISP_QUANT_NONE, layout, false,
                                          NcclEpDispatchLsaMode::kUniversal, 7168, ncclBfloat16, 0, 0, 6, 4096, 4, true),
                  LlDispatchAlgo::kDefault);
    }
}

// Expert-major combines on the LSA kernels where rank-major does, except the 1-sided one: unset and "2sided"
// take the 2-sided kernel, "lamport" the Lamport kernel, "1sided" the general kernel without an error. Under
// CFT its dispatch runs general CFT, so the combine keeps the general kernel.
TEST(LlKernelSelection, ExpertMajorCombineSelection) {
    const ncclEpLayout_t em = NCCL_EP_LAYOUT_EXPERT_MAJOR;
    const auto eligible = [&](bool cft, NcclEpDispatchLsaMode mode) {
        return ll_combine_lsa_eligible(true, NCCL_EP_COMB_QUANT_NONE, false, em, cft, 7168, ncclBfloat16, mode);
    };
    // As call_combine resolves a request: 1-sided is never eligible for expert-major.
    const auto resolve = [&](LlCombineKernel request, bool cft, NcclEpDispatchLsaMode mode) {
        const bool lsa = ll_combine_request_takes_layout(request, em) && eligible(cft, mode);
        return ll_combine_select_kernel(request, lsa, /*oneSidedEligible=*/false);
    };
    for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma, NcclEpDispatchLsaMode::kUniversal}) {
        EXPECT_TRUE(eligible(false, mode));
        EXPECT_EQ(resolve(LlCombineKernel::kNone, false, mode), LlCombineKernel::k2SidedLsa);
        EXPECT_EQ(resolve(LlCombineKernel::k2SidedLsa, false, mode), LlCombineKernel::k2SidedLsa);
        EXPECT_EQ(resolve(LlCombineKernel::k2SidedLamportLsa, false, mode), LlCombineKernel::k2SidedLamportLsa);
        EXPECT_EQ(resolve(LlCombineKernel::k1SidedLsa, false, mode), LlCombineKernel::kDefault);
        EXPECT_EQ(resolve(LlCombineKernel::kDefault, false, mode), LlCombineKernel::kDefault);
    }
    for (auto request : {LlCombineKernel::kNone, LlCombineKernel::kDefault, LlCombineKernel::k2SidedLsa,
                         LlCombineKernel::k1SidedLsa, LlCombineKernel::k2SidedLamportLsa}) {
        EXPECT_TRUE(ll_combine_request_takes_layout(request, NCCL_EP_LAYOUT_RANK_MAJOR));
        EXPECT_EQ(ll_combine_request_takes_layout(request, em), request != LlCombineKernel::k1SidedLsa);
    }
    for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma, NcclEpDispatchLsaMode::kUniversal}) {
        EXPECT_FALSE(eligible(true, mode));
        for (auto request : {LlCombineKernel::kNone, LlCombineKernel::k2SidedLsa,
                             LlCombineKernel::k2SidedLamportLsa}) {
            EXPECT_EQ(resolve(request, true, mode), LlCombineKernel::kDefault);
        }
    }
    // The other limits hold as for rank-major.
    EXPECT_FALSE(ll_combine_lsa_eligible(
        false, NCCL_EP_COMB_QUANT_NONE, false, em, false, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kTma));
    EXPECT_FALSE(ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NVFP4, false, em, false, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kTma));
    EXPECT_FALSE(ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, true, em, false, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kTma));
    EXPECT_FALSE(ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, em, false, 2880, ncclBfloat16, NcclEpDispatchLsaMode::kTma));
    EXPECT_FALSE(ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, em, false, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kTma, 2));
}

// The 2-sided and the Lamport LSA combine take the layout, the weight type and the weights; the 1-sided and
// auto kernels are rank-major.
TEST(LlKernelSelection, LsaCombineJitSourceNamesTheLayout) {
    const auto sourceFor = [](ncclEpLayout_t layout, LlCombineKernel kernel, ncclDataType_t weightDtype) {
        return ll_combine_jit_source(
            false, "", 7168, 6, layout, false, ncclBfloat16, kernel, weightDtype, 512, 1, 144, 8, 32, false, false);
    };
    for (auto kernel : {LlCombineKernel::k2SidedLsa, LlCombineKernel::k2SidedLamportLsa}) {
        const std::string em = sourceFor(NCCL_EP_LAYOUT_EXPERT_MAJOR, kernel, ncclBfloat16);
        const std::string rm = sourceFor(NCCL_EP_LAYOUT_RANK_MAJOR, kernel, ncclFloat32);
        EXPECT_NE(em.find("NCCL_EP_LAYOUT_EXPERT_MAJOR,"), std::string::npos);
        EXPECT_EQ(em.find("NCCL_EP_LAYOUT_RANK_MAJOR"), std::string::npos);
        EXPECT_NE(rm.find("NCCL_EP_LAYOUT_RANK_MAJOR,"), std::string::npos);
        EXPECT_EQ(rm.find("NCCL_EP_LAYOUT_EXPERT_MAJOR"), std::string::npos);
        EXPECT_NE(em.find("p.topkWeights,"), std::string::npos);
        EXPECT_NE(rm.find("p.topkWeights,"), std::string::npos);
    }
    for (auto kernel : {LlCombineKernel::k1SidedLsa, LlCombineKernel::kAutoLsa}) {
        EXPECT_EQ(sourceFor(NCCL_EP_LAYOUT_RANK_MAJOR, kernel, ncclFloat32).find("NCCL_EP_LAYOUT_"),
                  std::string::npos);
    }
}

// The STORE LSA kernels take the output layout as a template argument, ahead of the compact placement.
TEST(LlKernelSelection, ExpertMajorJitSourceNamesTheLayout) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &spec), ncclSuccess);
    const auto sourceFor = [&](ncclEpLayout_t layout, LlDispatchAlgo algo, bool cft) {
        return ll_dispatch_jit_source(
            spec, 7168, 8, layout, true, false, ncclBfloat16, algo, false, false, cft, true, true,
            2, 0, false, false, false, 32, 8, 32, 8, 32, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_LOCAL, 1, 1, ncclFloat32,
            LlFlatPlacement::kNone, false, false);
    };
    for (auto algo : {LlDispatchAlgo::k2SidedLsaSimt, LlDispatchAlgo::k2SidedLsaTma}) {
        EXPECT_NE(sourceFor(NCCL_EP_LAYOUT_EXPERT_MAJOR, algo, false).find(
            "false,\n      NCCL_EP_LAYOUT_EXPERT_MAJOR,\n      nccl_ep::ll::LlFlatPlacement::kNone>(p);"),
            std::string::npos);
        EXPECT_NE(sourceFor(NCCL_EP_LAYOUT_RANK_MAJOR, algo, false).find(
            "false,\n      NCCL_EP_LAYOUT_RANK_MAJOR,\n      nccl_ep::ll::LlFlatPlacement::kNone>(p);"),
            std::string::npos);
    }
    EXPECT_NE(sourceFor(NCCL_EP_LAYOUT_RANK_MAJOR, LlDispatchAlgo::kCftRmLsa, true).find(
        ", 1, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
}

TEST(LlKernelSelection, CftForwardAdmissionRequiresSelectedLsaKernel) {
    // Forwarded rows are opaque bytes; admission needs the LSA-CFT kernel and
    // token and scale rows of a nonzero multiple of 16 bytes.
    for (auto dtype : {ncclBfloat16, ncclFloat4x2, ncclFloat8e4m3, ncclFloat16}) {
        const int hidden = static_cast<int>(2048 / nccl_ep::ncclTypeSize(dtype));
        auto admitted = [&](bool nvlink, ncclEpLayout_t layout,
                            NcclEpDispatchLsaMode mode, int physicalHidden, size_t scaleBytes,
                            bool cftLsa = true) {
            const auto algo = ll_dispatch_select_algo(
                nvlink, NCCL_EP_DISP_QUANT_FWD, layout, true, mode, physicalHidden, dtype, 0, cftLsa);
            return ll_dispatch_cft_forward_supported(
                NCCL_EP_DISP_QUANT_FWD, dtype, physicalHidden, scaleBytes, algo);
        };
        for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma}) {
            for (size_t scaleBytes : {16u, 224u, 256u, 1024u}) {
                EXPECT_TRUE(admitted(true, NCCL_EP_LAYOUT_RANK_MAJOR, mode, hidden, scaleBytes));
                // NCCL_EP_LL_CFT_LSA=0: no LSA-CFT kernel, so no forwarded CFT.
                EXPECT_FALSE(admitted(true, NCCL_EP_LAYOUT_RANK_MAJOR, mode, hidden, scaleBytes, false));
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
    for (bool cftLsa : {true, false}) {
        const bool eligible = ll_combine_lsa_eligible(
            true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR,
            true, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kTma, 0, cftLsa);
        EXPECT_EQ(eligible, cftLsa);
        EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::kNone, eligible, false),
                  cftLsa ? LlCombineKernel::k2SidedLsa : LlCombineKernel::kDefault);
        EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::k1SidedLsa, eligible, false),
                  cftLsa ? LlCombineKernel::kInvalid : LlCombineKernel::kDefault);
    }

    const bool generalCft = ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR,
        true, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kUniversal);
    EXPECT_FALSE(generalCft);
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::k2SidedLsa, generalCft, false),
              LlCombineKernel::kDefault);
    EXPECT_TRUE(ll_combine_lsa_eligible(
        true, NCCL_EP_COMB_QUANT_NONE, false, NCCL_EP_LAYOUT_RANK_MAJOR,
        false, 7168, ncclBfloat16, NcclEpDispatchLsaMode::kUniversal));
}

TEST(LlKernelSelection, CftZeroCopyRequiresLsaAndSupportedPayload) {
    for (bool cftLsa : {true, false}) {
        for (auto dtype : {ncclBfloat16, ncclFloat16}) {
            EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
                NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 7168, dtype, cftLsa), cftLsa);
        }
        EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 7168, ncclFloat8e4m3, cftLsa), cftLsa);
        EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 1024, ncclBfloat16, cftLsa), cftLsa);
        EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD,
            NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 2048, ncclFloat4x2, cftLsa), cftLsa);
    }
    EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 7168, ncclFloat32));
    EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kUniversal, 7168, ncclBfloat16));
    EXPECT_FALSE(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_NONE,
        NCCL_EP_LAYOUT_RANK_MAJOR, NcclEpDispatchLsaMode::kTma, 2880, ncclBfloat16));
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
    for (bool cftLsa : {true, false}) {
        const LlDispatchAlgo cftAlgo = cftLsa ? LlDispatchAlgo::kCftRmLsa : LlDispatchAlgo::kDefault;
        for (auto mode : {NcclEpDispatchLsaMode::kSimt, NcclEpDispatchLsaMode::kTma}) {
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, true, mode,
                4096, ncclBfloat16, 0, cftLsa), cftAlgo);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, true, mode,
                4096, ncclFloat16, 0, cftLsa), cftAlgo);
            EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false, mode,
                4096, ncclBfloat16, 0, cftLsa),
                mode == NcclEpDispatchLsaMode::kTma ? LlDispatchAlgo::k2SidedLsaTma : LlDispatchAlgo::k2SidedLsaSimt);
        }
        EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR,
            NcclEpDispatchLsaMode::kTma, 4096, ncclBfloat16, cftLsa), cftLsa);
        EXPECT_EQ(ll_dispatch_cft_zero_copy_supported(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR,
            NcclEpDispatchLsaMode::kTma, 4096, ncclFloat16, cftLsa), cftLsa);
    }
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
    // The compact header carries an expert ID in 16 bits and a masked entry
    // as 0xffff, so 65535 experts are the most.
    EXPECT_EQ(kLlLsaCftCompactMaxExperts, 65535);
    EXPECT_TRUE(ll_lsa_cft_compact_shape(8, 65535, 1, 100, 152));
    EXPECT_TRUE(ll_lsa_cft_compact_shape(8, 65528, 8, 100, 152));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(8, 65536, 8, 100, 152));
    EXPECT_FALSE(ll_lsa_cft_compact_shape(8, 131072, 8, 100, 152));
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

TEST(LlKernelSelection, CompactGridFloorAddsReceiveOnlyCtas) {
    // Off unless a floor is requested (NCCL_EP_LL_CFT_MIN_CTAS).
    EXPECT_EQ(LlCftDispatchSettings{}.minCtas, 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 8, 0, 0), 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 512, 0, 0), 0);
    // A floor of 8: that many CTAs receive.
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 8, 8, 0), 7);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 2, 8, 8, 0), 6);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 4, 16, 8, 0), 4);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 8, 16, 8, 0), 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 64, 8, 8, 0), 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 64, 8, 0), 7);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 8, 4, 0), 3);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 6, 8, 4, 0), 0);
    // At most the rank count: on 4 ranks a floor of 8 is a floor of 4.
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 4, 8, 0), 3);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 2, 2, 8, 0), 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 8, 100, 0), 7);
    // At most an explicitly set dispatch SM budget.
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 2, 8, 8, 4), 2);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 2, 8, 8, 2), 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 64, 32, 12), 11);
    // At most kLlCftRecvOnlyMaxCtas of them.
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 512, 100, 0), kLlCftRecvOnlyMaxCtas);
    // They need the count CTA, a token and a peer.
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(false, 1, 8, 8, 0), 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 0, 8, 8, 0), 0);
    EXPECT_EQ(ll_lsa_cft_recv_only_ctas(true, 1, 1, 8, 0), 0);
    // Receive groups per CTA: a power of two that gives every source a group, at most one per warp.
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(8, 8, 8), 1);
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(8, 6, 8), 2);
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(8, 3, 8), 4);
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(16, 8, 8), 2);
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(64, 8, 8), 8);
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(128, 8, 8), 8);
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(128, 16, 8), 8);
    EXPECT_EQ(ll_lsa_cft_recv_warp_groups(8, 1, 8), 8);
    // Example: NCCL_EP_DISPATCH_SMS=4, 8 ranks, top-8, one token.
    // Without a floor the grid is the count CTA and two token CTAs; a floor
    // of 8 under that budget adds two receive-only CTAs, not six.
    const LlCftCompactLaunch plain = ll_lsa_cft_compact_launch(1, 8, 8, 64, true, true, -1, -1, true, 0, 4);
    EXPECT_EQ(plain.recvOnlyCtas, 0);
    EXPECT_EQ(plain.numBlocks, 3);
    const LlCftCompactLaunch budget = ll_lsa_cft_compact_launch(1, 8, 8, 64, true, true, -1, -1, true, 8, 4);
    EXPECT_EQ(budget.tokenCtas, 2);
    EXPECT_EQ(budget.recvOnlyCtas, 2);
    EXPECT_EQ(budget.numBlocks, 5);
    EXPECT_EQ(budget.numWarpGroups, 2);
    EXPECT_EQ(budget.numWarps, 8);
    EXPECT_EQ(ll_lsa_cft_compact_launch_error(budget, 1, 8, 7392, true), nullptr);
    const LlCftCompactLaunch unbounded = ll_lsa_cft_compact_launch(1, 8, 8, 64, true, true, -1, -1, true, 8, 0);
    EXPECT_EQ(unbounded.recvOnlyCtas, 6);
    EXPECT_EQ(unbounded.numBlocks, 9);
    EXPECT_EQ(unbounded.numWarpGroups, 1);
    // No count CTA, no receive-only CTAs.
    EXPECT_EQ(ll_lsa_cft_compact_launch(1, 8, 8, 64, true, false, -1, -1, true, 8, 0).recvOnlyCtas, 0);
    LlCftCompactLaunch bad = unbounded;
    bad.countCta = false;
    bad.destSplit = 1;
    bad.tokenCtas = 1;
    bad.numBlocks = 1 + bad.recvOnlyCtas + bad.tailFillCtas;
    EXPECT_NE(ll_lsa_cft_compact_launch_error(bad, 1, 8, 7392, true), nullptr);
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
            NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32, LlFlatPlacement::kNone, false, false, false, false, 0, false, false, 1, 256);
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
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32, LlFlatPlacement::kNone, false, false);
    const std::string uncounted = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, false, false, 4, 8, 32, 1, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32, LlFlatPlacement::kNone, false, false);
    const std::string zeroCopy = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, true, false, 4, 8, 32, 1, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32, LlFlatPlacement::kNone, false, false);
    EXPECT_NE(counted, uncounted);
    EXPECT_NE(uncounted, zeroCopy);
    const std::string twoWords = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, false, false, 4, 8, 32, 1, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 2, ncclFloat32, LlFlatPlacement::kNone, false, false);
    EXPECT_NE(uncounted, twoWords);
    EXPECT_NE(counted.find("device/ll/ll_dispatch_cft_lsa.cuh"), std::string::npos);
    EXPECT_NE(counted.find("dispatch_kernel_impl_cft_rm_lsa<"), std::string::npos);
    EXPECT_NE(counted.find(", 1, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
}

// NCCL_EP_LL_PDL: the LSA-CFT dispatch and the Lamport combine take the flag as their last template argument.
TEST(LlKernelSelection, PdlIsTheLastTemplateArgument) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &spec), ncclSuccess);
    const auto dispatch = [&](bool pdl) {
        return ll_dispatch_jit_source(
            spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
            LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
            0, 0, false, false, true, 4, 8, 32, 1, 1, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32,
            LlFlatPlacement::kNone, pdl, false);
    };
    EXPECT_NE(dispatch(false).find(", 1, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
    EXPECT_NE(dispatch(true).find(
                  std::string(", 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, false, false, 1, ") +
                  spec.recipe_source_literal + ", 0, 0, true>(p);"),
              std::string::npos);
    const auto combine = [](LlCombineKernel kernel, bool pdl) {
        return ll_combine_jit_source(
            false, "", 7168, 6, NCCL_EP_LAYOUT_RANK_MAJOR, false, ncclBfloat16, kernel, ncclFloat32, 512, 1, 144, 8, 32,
            pdl, false);
    };
    EXPECT_NE(combine(LlCombineKernel::k2SidedLamportLsa, true).find(",\n      true>(\n"), std::string::npos);
    EXPECT_NE(combine(LlCombineKernel::k2SidedLamportLsa, false).find(",\n      false>(\n"), std::string::npos);
    EXPECT_EQ(combine(LlCombineKernel::k2SidedLsa, true), combine(LlCombineKernel::k2SidedLsa, false));
}

// NCCL_EP_LL_CFT_LAMPORT_HDR: the LSA-CFT dispatch takes the flag behind the PDL flag, as its last template argument.
TEST(LlKernelSelection, LamportHdrFollowsPdlInTheTemplateArguments) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, ncclFloat32, &spec), ncclSuccess);
    const auto dispatch = [&](bool pdl, bool lamportHdr) {
        return ll_dispatch_jit_source(
            spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, true, ncclBfloat16,
            LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
            0, 0, false, true, true, 4, 8, 32, 1, 1, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 1, 8, ncclFloat32,
            LlFlatPlacement::kNone, pdl, lamportHdr);
    };
    const std::string upToPdl =
        std::string(", 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, false, false, 1, ") +
        spec.recipe_source_literal + ", 0, 0, ";
    EXPECT_NE(dispatch(false, false).find(", 1, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
    EXPECT_NE(dispatch(true, false).find(upToPdl + "true>(p);"), std::string::npos);
    EXPECT_NE(dispatch(false, true).find(upToPdl + "false, true>(p);"), std::string::npos);
    EXPECT_NE(dispatch(true, true).find(upToPdl + "true, true>(p);"), std::string::npos);
}

// The Lamport combine takes its grid, warps per CTA, ranks and experts per rank as template arguments, ahead of the
// PDL flag, and reads neither the rank nor the expert count from the kernel arguments.
TEST(LlKernelSelection, LamportCombineJitSourceCarriesTheLaunchGeometry) {
    const auto sourceFor = [](LlCombineKernel kernel, int numCtas) {
        return ll_combine_jit_source(
            false, "", 7168, 6, NCCL_EP_LAYOUT_RANK_MAJOR, false, ncclBfloat16, kernel, ncclFloat32, 512, 1, numCtas, 8,
            32, false, false);
    };
    const std::string lamport = sourceFor(LlCombineKernel::k2SidedLamportLsa, 144);
    EXPECT_NE(lamport.find(",\n      144,\n      16,\n      8,\n      32,\n      false>(\n"), std::string::npos);
    EXPECT_EQ(lamport.find("p.numRanks"), std::string::npos);
    EXPECT_EQ(lamport.find("p.numExperts"), std::string::npos);
    EXPECT_NE(lamport, sourceFor(LlCombineKernel::k2SidedLamportLsa, 152));
    EXPECT_EQ(sourceFor(LlCombineKernel::k2SidedLsa, 144), sourceFor(LlCombineKernel::k2SidedLsa, 152));
}

// Only the Lamport kernel carries the geometry tag in its variant name.
TEST(LlKernelSelection, LamportCombineGeometryNameTag) {
    EXPECT_EQ(ll_combine_geometry_name_tag(LlCombineKernel::k2SidedLamportLsa, 592, 8, 32), "_ctas592_r8_le32");
    EXPECT_NE(ll_combine_geometry_name_tag(LlCombineKernel::k2SidedLamportLsa, 592, 8, 32),
              ll_combine_geometry_name_tag(LlCombineKernel::k2SidedLamportLsa, 592, 4, 64));
    EXPECT_EQ(ll_combine_geometry_name_tag(LlCombineKernel::k2SidedLsa, 148, 8, 32), "");
}

// The geometries launch_ll_combine accepts are the ones the kernel's static asserts accept.
TEST(LlKernelSelection, LamportCombineGeometryCheck) {
    static_assert(lamport_combine_geometry_valid(592, 4, 8, 32));
    static_assert(lamport_combine_geometry_valid(148, 32, 4, 1));
    static_assert(!lamport_combine_geometry_valid(148, 32, 8, 32));  // not a multiple of the ranks
    static_assert(!lamport_combine_geometry_valid(4, 4, 8, 32));  // fewer CTAs than ranks
    static_assert(!lamport_combine_geometry_valid(592, 0, 8, 32));
    static_assert(!lamport_combine_geometry_valid(592, 33, 8, 32));
    static_assert(!lamport_combine_geometry_valid(592, 4, 0, 32));
    static_assert(!lamport_combine_geometry_valid(592, 4, 8, 0));
    // Every shape of a handle passes, and a token sweep meets at most three grids.
    constexpr int kSmem = 227 * 1024;
    for (const int ranks : {4, 8, 32}) {
        std::set<int> grids;
        for (int tokens = 1; tokens <= 256; ++tokens) {
            const lamport_combine_shape_t shape =
                lamport_combine_shape(148, ranks, tokens, 7168, ncclBfloat16, -1, 0, kSmem);
            ASSERT_TRUE(shape.feasible);
            EXPECT_TRUE(lamport_combine_geometry_valid(shape.num_ctas, shape.num_warps, ranks, 32));
            grids.insert(shape.num_ctas * 64 + shape.num_warps);
        }
        EXPECT_LE(grids.size(), 3u);
    }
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
            LlFlatPlacement::kNone, false, false, false, false, 0, false, false, 1, scaleBytes);
    };
    // Unquantized dispatch emits no recipe or scale arguments.
    const std::string none = sourceFor(noneSpec, ncclBfloat16, 0);
    EXPECT_NE(none.find(", 1, nccl_ep::ll::LlFlatPlacement::kNone>(p);"), std::string::npos);
    EXPECT_EQ(none.find("NCCL_EP_DISP_QUANT"), std::string::npos);
    // Forwarded scales append the recipe and the caller's scale row in bytes
    // after the defaulted empty-source, scalar-fill, fill-CTA, mixed, count-CTA and
    // split arguments.
    const std::string v3 = sourceFor(fwdSpec, ncclFloat8e4m3, 224);
    EXPECT_NE(v3.find(", 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, false, false, 1, "
                      "NCCL_EP_DISP_QUANT_FWD, 224>(p);"),
              std::string::npos);
    EXPECT_NE(sourceFor(fwdSpec, ncclFloat8e4m3, 256), v3);
}
TEST(LlKernelSelection, ForwardedScalesSelectLsaKernels) {
    // QUANT_FWD (pre-quantized tokens + caller scales) uses the LSA kernels like NONE; scales are forwarded as opaque bytes.
    for (int hidden : {2048, 4096, 7168}) {
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kTma, hidden, ncclBfloat16), LlDispatchAlgo::k2SidedLsaTma);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kSimt, hidden, ncclBfloat16), LlDispatchAlgo::k2SidedLsaSimt);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kUniversal, hidden, ncclBfloat16), LlDispatchAlgo::kDefault);
    }
    // Not NVLink-only or partial tiles keep the general kernel.
    EXPECT_EQ(ll_dispatch_select_algo(false, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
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
            NcclEpDispatchLsaMode::kTma, 512, dtype), LlDispatchAlgo::k2SidedLsaTma);
        EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
            NcclEpDispatchLsaMode::kSimt, 1024, dtype), LlDispatchAlgo::k2SidedLsaSimt);
    }
    // 2-byte elements keep the 256-element tile; 4-byte elements need 128.
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_FWD, NCCL_EP_LAYOUT_RANK_MAJOR, false,
        NcclEpDispatchLsaMode::kTma, 256, ncclBfloat16), LlDispatchAlgo::k2SidedLsaTma);
    EXPECT_EQ(ll_dispatch_select_algo(true, NCCL_EP_DISP_QUANT_NONE, NCCL_EP_LAYOUT_RANK_MAJOR, false,
        NcclEpDispatchLsaMode::kTma, 128, ncclFloat32), LlDispatchAlgo::k2SidedLsaTma);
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
            1, 1, ncclFloat32, LlFlatPlacement::kNone, false, false, empty, false, 0, false, false, 1, 224);
    };
    const auto positive = sourceFor(false), empty = sourceFor(true);
    EXPECT_NE(positive, empty);
    EXPECT_NE(positive.find(", 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, false, false, 1, "
                            "NCCL_EP_DISP_QUANT_FWD, 224>(p);"),
              std::string::npos);
    EXPECT_NE(empty.find(", 1, nccl_ep::ll::LlFlatPlacement::kNone, true, false, 0, false, false, 1, "
                         "NCCL_EP_DISP_QUANT_FWD, 224>(p);"),
              std::string::npos);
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
                NCCL_EP_EXPERT_ID_GLOBAL, empty ? 1 : 8, 1, ncclFloat32, LlFlatPlacement::kNone, false, false,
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
    // The count CTA is part of the grid of 320: 288 tokens and the count CTA
    // leave room for 31 fill-only CTAs, 319 tokens for none.
    const LlCftCompactLaunch nearCap = ll_lsa_cft_compact_launch(288, 8, 8, 4096, true, true, -1, -1, true, 0, 0);
    EXPECT_TRUE(nearCap.countCta);
    EXPECT_EQ(nearCap.tailFillCtas, 31);
    EXPECT_EQ(nearCap.numBlocks, 320);
    const LlCftCompactLaunch atCap = ll_lsa_cft_compact_launch(319, 8, 8, 4096, true, true, -1, -1, true, 0, 0);
    EXPECT_TRUE(atCap.countCta);
    EXPECT_EQ(atCap.tailFillCtas, 0);
    EXPECT_EQ(atCap.numBlocks, 320);
    EXPECT_EQ(ll_lsa_cft_compact_launch(288, 8, 8, 4096, true, false, -1, -1, true, 0, 0).tailFillCtas, 32);
}

// With NCCL_EP_LL_CFT_MIXED_SOURCES unset the kernels are built for sources
// of their own form only when no rank of the group can leave the compact
// kernel; the answer follows the capacity, never a rank's own token count.
TEST(LlKernelSelection, MixedSourcesAreAutomaticUnlessEveryRankIsAlwaysCompact) {
    // Capacity within the default threshold, the send-volume bound and the
    // grid every device holds: every rank is compact in every dispatch.
    EXPECT_TRUE(ll_lsa_cft_always_compact(64, 8, 8, 64, 7392, -1, 0, -1));
    EXPECT_TRUE(ll_lsa_cft_always_compact(1, 6, 16, 64, 7392, -1, 0, -1));
    EXPECT_TRUE(ll_lsa_cft_always_compact(32, 16, 16, 64, 9216, -1, 0, -1));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources_requested(-1, 64, 8, 8, 64, 7392, -1, 0, -1));
    // A capacity above the threshold: a rank can be on either side.
    EXPECT_FALSE(ll_lsa_cft_always_compact(65, 8, 8, 64, 7392, -1, 0, -1));
    EXPECT_FALSE(ll_lsa_cft_always_compact(4096, 8, 8, 64, 7392, -1, 0, -1));
    EXPECT_TRUE(ll_lsa_cft_mixed_sources_requested(-1, 4096, 8, 8, 64, 7392, -1, 0, -1));
    // A full batch above the send-volume bound: 64 tokens of a 32 KiB row at
    // top-16 on 16 ranks send about 19 MiB, above the 16 MiB of that team,
    // and that rank runs the general kernel while a rank with 32 tokens
    // stays compact. A fixed bound and no bound enter the same way.
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(64, 16, 16, 32768, -1));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(32, 16, 16, 32768, -1));
    EXPECT_FALSE(ll_lsa_cft_always_compact(64, 16, 16, 64, 32768, -1, 0, -1));
    EXPECT_TRUE(ll_lsa_cft_mixed_sources_requested(-1, 64, 16, 16, 64, 32768, -1, 0, -1));
    EXPECT_TRUE(ll_lsa_cft_always_compact(64, 16, 16, 64, 32768, 0, 0, -1));
    EXPECT_FALSE(ll_lsa_cft_always_compact(64, 8, 8, 64, 7392, 1ll << 20, 0, -1));
    // A raised threshold with a capacity whose grid a device may not hold at
    // once: the residency fallback can move a rank to the general kernel.
    EXPECT_EQ(kLlCftSingleFormMaxGrid, 129);
    EXPECT_TRUE(ll_lsa_cft_always_compact(64, 8, 8, 256, 512, -1, 0, -1));
    EXPECT_FALSE(ll_lsa_cft_always_compact(65, 8, 8, 256, 512, -1, 0, -1));
    EXPECT_FALSE(ll_lsa_cft_always_compact(256, 8, 8, 256, 512, -1, 0, -1));
    // A receive floor can add up to 32 receive-only CTAs to the grid.
    EXPECT_TRUE(ll_lsa_cft_always_compact(32, 8, 8, 64, 7392, -1, 8, -1));
    EXPECT_FALSE(ll_lsa_cft_always_compact(33, 8, 8, 64, 7392, -1, 8, -1));
    // A rank with fewer tokens than the capacity can launch more blocks than a
    // full batch: 16 tokens with a split of 4 are 64 token CTAs. With the
    // automatic fill-only CTAs the grid stays within the bound (at most two
    // per unused row). Forced ones (NCCL_EP_LL_CFT_TAIL_FILL_CTAS=n) come on
    // top of the 64 token CTAs, so with a floor at most 32 of them fit.
    EXPECT_EQ(ll_lsa_cft_token_and_fill_ctas_bound(32, -1), 96);
    EXPECT_EQ(ll_lsa_cft_token_and_fill_ctas_bound(64, -1), 128);
    EXPECT_EQ(ll_lsa_cft_token_and_fill_ctas_bound(8, 64), 96);
    EXPECT_EQ(ll_lsa_cft_token_and_fill_ctas_bound(32, 64), 128);
    EXPECT_EQ(ll_lsa_cft_compact_launch(16, 16, 160, 32, true, true, -1, 64, true, 160, 0).numBlocks, 161);
    EXPECT_TRUE(ll_lsa_cft_always_compact(32, 16, 160, 64, 7392, -1, 160, 32));
    EXPECT_FALSE(ll_lsa_cft_always_compact(32, 16, 160, 64, 7392, -1, 160, 33));
    EXPECT_FALSE(ll_lsa_cft_always_compact(32, 16, 160, 64, 7392, -1, 160, 64));
    EXPECT_TRUE(ll_lsa_cft_mixed_sources_requested(-1, 32, 16, 160, 64, 7392, -1, 160, 64));
    EXPECT_TRUE(ll_lsa_cft_always_compact(8, 16, 160, 64, 7392, -1, 160, 64));
    // Without a floor forced fill-only CTAs change nothing: 64 + 1 + 64.
    EXPECT_TRUE(ll_lsa_cft_always_compact(64, 8, 8, 64, 7392, -1, 0, 64));
    // Fill-only CTAs off count like the automatic ones.
    EXPECT_TRUE(ll_lsa_cft_always_compact(32, 8, 8, 64, 7392, -1, 8, 0));
    EXPECT_FALSE(ll_lsa_cft_always_compact(33, 8, 8, 64, 7392, -1, 8, 0));
    // Threshold 0: no rank is compact; mixed sources are then not built
    // either (ll_lsa_cft_mixed_sources), so the request does not matter.
    EXPECT_FALSE(ll_lsa_cft_always_compact(64, 8, 8, 0, 7392, -1, 0, -1));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(
        true, true, 8, 0, ll_lsa_cft_mixed_sources_requested(-1, 64, 8, 8, 0, 7392, -1, 0, -1)));
    // The variable overrides the rule in both directions.
    EXPECT_TRUE(ll_lsa_cft_mixed_sources_requested(1, 64, 8, 8, 64, 7392, -1, 0, -1));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources_requested(0, 4096, 8, 8, 64, 7392, -1, 0, -1));
    // The largest grid of an always-compact group stays within the bound for
    // every token count of a rank, with the launcher's own choice of split,
    // receive-only and fill-only CTAs, and with every setting that enters the
    // launch: the fill request, the split request and the SM budget.
    long long groups = 0, launches = 0;
    int largest = 0;
    for (int ranks : {2, 5, 8, 16, 160, 256, 512}) {
        for (int topk : {1, 4, 6, 8, 16}) {
            for (int floor : {0, 8, 96, 512}) {
                for (int fill : {-1, 0, 16, 32, 33, 64, 1000}) {
                    for (int capacity = 1; capacity <= 130; ++capacity) {
                        if (!ll_lsa_cft_always_compact(capacity, topk, ranks, 256, 512, -1, floor, fill)) {
                            continue;
                        }
                        ++groups;
                        for (int split : {-1, 2}) {
                            for (int smBudget : {0, 4}) {
                                for (int tokens = 0; tokens <= capacity; ++tokens) {
                                    const LlCftCompactLaunch launch = ll_lsa_cft_compact_launch(
                                        tokens, topk, ranks, capacity, true, true, split, fill, true, floor,
                                        smBudget);
                                    ++launches;
                                    largest = std::max(largest, launch.numBlocks);
                                    ASSERT_LE(launch.numBlocks, kLlCftSingleFormMaxGrid)
                                        << ranks << " ranks top-" << topk << " capacity " << capacity << " tokens "
                                        << tokens << " floor " << floor << " fill " << fill << " split " << split
                                        << " SM budget " << smBudget;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // The bound is reached, so the limits of the rule are not loose.
    EXPECT_EQ(largest, kLlCftSingleFormMaxGrid);
    EXPECT_GT(groups, 0);
    EXPECT_GT(launches, groups);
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
    // Switched off (NCCL_EP_LL_CFT_MIXED_SOURCES=0): both kernels keep their
    // single-form receive path, whatever the shape and the threshold.
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 8, 256, false));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 16, 1, false));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 8, kLlLsaCftCountedMaxTokensDefault, false));
    // The compact kernel stays selectable for the group without the request:
    // a rank's choice between the kernels does not depend on it.
    EXPECT_TRUE(ll_lsa_cft_compact_selectable(true, true, 8, 256));
    EXPECT_TRUE(ll_lsa_cft_compact_selectable(true, true, 16, 1));
    EXPECT_FALSE(ll_lsa_cft_compact_selectable(true, true, 8, 0));
    EXPECT_FALSE(ll_lsa_cft_compact_selectable(false, true, 8, 256));
    EXPECT_FALSE(ll_lsa_cft_compact_selectable(true, false, 8, 256));
    EXPECT_FALSE(ll_lsa_cft_compact_selectable(true, true, kLlLsaCftCompactMaxTopk + 1, 256));
    static_assert(kLlLsaCftCountedMaxTokensDefault == 0 ||
                  ll_lsa_cft_compact_selectable(true, true, 8, kLlLsaCftCountedMaxTokensDefault));
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(
        ll_lsa_cft_compact_selectable(true, true, 8, kLlLsaCftCountedMaxTokensDefault), 1, 8, 8,
        kLlLsaCftCountedMaxTokensDefault, 7392, -1));
}

// A handle with an explicit token bound within the threshold and the volume bound stays on the compact counted
// kernel for every token count of a rank.
TEST(LlKernelSelection, ExplicitTokenBoundKeepsEveryRankCompact) {
    constexpr long long kAuto = -1;
    EXPECT_TRUE(ll_lsa_cft_compact_handle(true, 64, 8, 8, 64, 7392, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_handle(true, 1, 6, 16, 64, 7392, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_handle(true, 256, 8, 8, 256, 7392, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_handle(true, 65, 8, 8, 64, 7392, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_handle(true, 4096, 8, 8, 64, 7392, kAuto));
    // The volume bound applies to a full batch of the bound.
    EXPECT_FALSE(ll_lsa_cft_compact_handle(true, 512, 8, 8, 512, 7392, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_handle(true, 512, 8, 8, 512, 7392, 0));
    // Not selectable for the group, threshold 0, no bound.
    EXPECT_FALSE(ll_lsa_cft_compact_handle(false, 8, 8, 8, 64, 7392, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_handle(true, 8, 8, 8, 0, 7392, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_handle(true, 0, 8, 8, 64, 7392, kAuto));
    // Every token count within the bound is within the per-rank rule as well.
    for (int bound : {1, 7, 64, 256}) {
        ASSERT_TRUE(ll_lsa_cft_compact_handle(true, bound, 8, 8, 256, 7392, kAuto)) << bound;
        for (int tokens = 0; tokens <= bound; ++tokens) {
            ASSERT_TRUE(ll_lsa_cft_use_compact_kernel(true, tokens, 8, 8, 256, 7392, kAuto)) << tokens;
        }
    }
}

TEST(LlKernelSelection, LamportHeaderAreaHoldsTheTokenBoundOfEveryTopk) {
    // A source's part of the area holds rows of the handle's own compact header: 48 B at top-6, 64 at top-8,
    // 112 at top-16.
    const size_t stride = 64 * 112;  // 64 rows at the group top-k bound of 16
    EXPECT_TRUE(ll_lsa_cft_lamport_hdr_area_fits(64, 16, stride));
    EXPECT_FALSE(ll_lsa_cft_lamport_hdr_area_fits(65, 16, stride));
    EXPECT_TRUE(ll_lsa_cft_lamport_hdr_area_fits(112, 8, stride));
    EXPECT_FALSE(ll_lsa_cft_lamport_hdr_area_fits(113, 8, stride));
    EXPECT_TRUE(ll_lsa_cft_lamport_hdr_area_fits(149, 6, stride));
    EXPECT_FALSE(ll_lsa_cft_lamport_hdr_area_fits(150, 6, stride));
    EXPECT_FALSE(ll_lsa_cft_lamport_hdr_area_fits(1, 8, 0));    // the group has no area
    EXPECT_FALSE(ll_lsa_cft_lamport_hdr_area_fits(0, 8, stride));
    EXPECT_FALSE(ll_lsa_cft_lamport_hdr_area_fits(1, 17, stride));  // no compact header for this top-k
}

TEST(LlKernelSelection, LamportHeaderRowsRespectTheDeviceBudget) {
    constexpr int kBlocks = 148 * kLlCftLamportBlocksPerSm;
    constexpr int kRanks = 64;
    constexpr size_t rows = ll_lsa_cft_lamport_hdr_rows(4096, 4096, kRanks, kBlocks);
    EXPECT_EQ(rows, 139u);
    const size_t stride = nccl_ep::align<size_t>(rows * ll_lsa_cft_counted_wire_header_bytes(8), 256);
    EXPECT_EQ(stride, 8960u);
    EXPECT_TRUE(ll_lsa_cft_lamport_hdr_area_fits(139, 8, stride));
    EXPECT_TRUE(ll_lsa_cft_lamport_hdr_area_fits(64, 6, stride));
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(139, kRanks, kBlocks), 8);
    // Alignment leaves room for one extra row, but the grid must still reject that bound.
    EXPECT_TRUE(ll_lsa_cft_lamport_hdr_area_fits(140, 8, stride));
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(140, kRanks, kBlocks), -1);
    EXPECT_EQ(ll_lsa_cft_lamport_hdr_rows(4096, 4096, 65, kBlocks), 138u);  // ninth receive CTA
    EXPECT_EQ(ll_lsa_cft_lamport_hdr_rows(4096, 64, kRanks, kBlocks), 64u);
    EXPECT_EQ(ll_lsa_cft_lamport_hdr_rows(32, 4096, kRanks, kBlocks), 32u);
    EXPECT_EQ(ll_lsa_cft_lamport_hdr_rows(4096, 0, kRanks, kBlocks), 0u);
    EXPECT_EQ(ll_lsa_cft_lamport_hdr_rows(4096, 4096, kRanks, 8), 0u);
    EXPECT_EQ(ll_lsa_cft_lamport_hdr_rows(8192, 8192, kRanks, 8192), static_cast<size_t>(kLlCftCompactRecvMaxTokens));
}

TEST(LlKernelSelection, LamportHeadersAreOnWhereverTheDispatchQualifies) {
    // requested, explicit bound, compact handle, experts, full phases, receive CTA bound, header area fits.
    EXPECT_EQ(ll_lsa_cft_lamport_off_reason(true, true, true, 384, true, 0, true), nullptr);
    EXPECT_EQ(ll_lsa_cft_lamport_off_reason(true, true, true, kLlLsaCftLamportMaxExperts, true, 16, true), nullptr);
    EXPECT_NE(ll_lsa_cft_lamport_off_reason(false, true, true, 384, true, 0, true), nullptr);  // switched off
    // No max_num_tokens on the handle update: the kernel choice stays per rank, without Lamport headers.
    EXPECT_NE(ll_lsa_cft_lamport_off_reason(true, false, true, 384, true, 0, true), nullptr);
    EXPECT_NE(ll_lsa_cft_lamport_off_reason(true, true, false, 384, true, 0, true), nullptr);  // bound too large
    EXPECT_NE(ll_lsa_cft_lamport_off_reason(true, true, true, kLlLsaCftLamportMaxExperts + 1, true, 0, true),
              nullptr);
    EXPECT_NE(ll_lsa_cft_lamport_off_reason(true, true, true, 384, false, 0, true), nullptr);  // send_only
    EXPECT_NE(ll_lsa_cft_lamport_off_reason(true, true, true, 384, true, -1, true), nullptr);  // grid
    EXPECT_NE(ll_lsa_cft_lamport_off_reason(true, true, true, 384, true, 0, false), nullptr);  // no header area
    // The compact shape admits one expert more than Lamport headers: id + 1 has to stay below 0xffff.
    static_assert(kLlLsaCftLamportMaxExperts + 1 == kLlLsaCftCompactMaxExperts);
    static_assert(kLlLsaCftLamportMaxExperts < 0xffff);
    // The reasons name the switch and the missing bound.
    EXPECT_NE(std::string(ll_lsa_cft_lamport_off_reason(false, false, false, 1 << 20, false, -1, false))
                  .find("NCCL_EP_LL_CFT_LAMPORT_HDR"),
              std::string::npos);
    EXPECT_NE(std::string(ll_lsa_cft_lamport_off_reason(true, false, false, 1 << 20, false, -1, false))
                  .find("max_num_tokens"),
              std::string::npos);
    EXPECT_EQ(ll_lsa_cft_lamport_grid_bound(75, 4, 0), 151);
    EXPECT_EQ(ll_lsa_cft_lamport_grid_bound(76, 4, 0), 153);
    EXPECT_EQ(ll_lsa_cft_lamport_grid_bound(1, 512, 0), 69);
}

// The receive CTAs of a Lamport launch follow the batch while that grid fits the blocks a device holds for certain
// (one per SM), and are as many as fit beyond; Lamport headers end where one receive CTA per eight ranks no longer
// fits beside the token CTAs.
TEST(LlKernelSelection, LamportReceiveCtasFollowTheBatchWhileTheGridFits) {
    constexpr int kSms = 152;
    static_assert(kLlCftLamportBlocksPerSm == 1);
    // Automatic: the batch-sized grid (1 + 2 * bound from 16 tokens) up to a bound of 75, the rest of the device beyond.
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(1, 4, kSms), 0);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(64, 4, kSms), 0);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(75, 4, kSms), 0);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(76, 4, kSms), 75);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(100, 4, kSms), 51);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(128, 16, kSms), 23);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(135, 64, kSms), 16);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(150, 4, kSms), 1);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(151, 4, kSms), -1);
    // One receive CTA per eight source ranks at least.
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(143, 64, kSms), 8);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(144, 64, kSms), -1);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(256, 4, kSms), -1);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(256, 4, 2 * kSms), 47);
    // Whatever the rule returns, the grid of the handle is within the device.
    for (int ranks : {2, 4, 8, 16, 32, 64, 128, 256, kLlLsaCftMaxRanks}) {
        const size_t reservedRows = ll_lsa_cft_lamport_hdr_rows(300, 300, ranks, kSms);
        for (int bound = 1; bound <= 300; ++bound) {
            const int recvCtas = ll_lsa_cft_lamport_recv_ctas_bound(bound, ranks, kSms);
            if (recvCtas >= 0) {
                ASSERT_LE(static_cast<size_t>(bound), reservedRows) << ranks << " ranks";
                ASSERT_LE(ll_lsa_cft_lamport_grid_bound(bound, ranks, recvCtas), kSms)
                    << ranks << " ranks, bound " << bound;
            } else {
                ASSERT_GT(ll_lsa_cft_lamport_grid_bound(bound, ranks, 1), kSms) << ranks << " ranks, bound " << bound;
            }
        }
    }
    // The default threshold on a device of kLlCftSingleFormMaxGrid SMs: the batch-sized grid at every rank count
    // the compact receive warps cover.
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas_bound(kLlLsaCftCountedMaxTokensDefault, 512, kLlCftSingleFormMaxGrid), 0);
}

// The grid of a Lamport launch: count CTA, token CTAs, receive CTAs. No launch of a handle exceeds
// ll_lsa_cft_lamport_grid_bound, and with the default threshold that is within the grid every device holds.
TEST(LlKernelSelection, LamportGridStaysWithinItsBound) {
    for (int maxRecvCtas : {0, 1, 8, 16, 32, 47}) {
        for (int ranks : {2, 4, 8, 16, 32, 64, 128, 144, 256, kLlLsaCftMaxRanks}) {
            for (int topk : {1, 6, 8, 16}) {
                for (int bound : {1, 2, 3, 8, 16, 17, 32, 33, 64, 100, 256}) {
                    const int gridBound = ll_lsa_cft_lamport_grid_bound(bound, ranks, maxRecvCtas);
                    if (bound <= kLlLsaCftCountedMaxTokensDefault && maxRecvCtas <= 64) {
                        ASSERT_LE(gridBound, kLlCftSingleFormMaxGrid) << ranks << " ranks, bound " << bound;
                    }
                    const int rowsPerWarp = ll_lsa_cft_select_recv_rows_per_warp(
                        true, true, topk, ll_lsa_cft_default_recv_rows_per_warp(bound));
                    for (int tokens : {1, bound / 2 + 1, bound}) {
                        for (bool countCta : {true, false}) {
                            const LlCftCompactLaunch launch = ll_lsa_cft_compact_launch(
                                tokens, topk, ranks, bound, true, countCta, -1, 0, false, 0, 0);
                            const int warpGroups = ll_lsa_cft_lamport_warp_groups(ranks, launch.tokenCtas, maxRecvCtas);
                            const int slices = ll_lsa_cft_recv_slices(
                                tokens, ranks, warpGroups, ll_lsa_cft_compact_warps_per_group(warpGroups) * rowsPerWarp,
                                maxRecvCtas);
                            ASSERT_GE(slices, 1);
                            const int recvCtas = ll_lsa_cft_lamport_recv_ctas(ranks, slices, warpGroups);
                            // Every source has a receive group in slice 0.
                            ASSERT_GE(static_cast<long long>(recvCtas) * warpGroups, ranks);
                            ASSERT_LE((launch.countCta ? 1 : 0) + launch.tokenCtas + recvCtas, gridBound)
                                << ranks << " ranks, top-" << topk << ", bound " << bound << ", " << tokens
                                << " tokens, count CTA " << countCta << ", at most " << maxRecvCtas << " receive CTAs";
                        }
                    }
                }
            }
        }
    }
    // One receive CTA per group of rows, max(ranks, tokens) receive CTAs in all.
    EXPECT_EQ(ll_lsa_cft_recv_slices(64, 8, 1, 64, 0), 8);
    EXPECT_EQ(ll_lsa_cft_recv_slices(4, 8, 2, 4, 0), 1);
    EXPECT_EQ(ll_lsa_cft_recv_slices(1, 512, 8, 1, 0), 1);
    // The largest product of receive groups and slices a launch can have.
    EXPECT_EQ(ll_lsa_cft_recv_slices(kLlCftCompactRecvMaxTokens, 2, 1, 64, 0), kLlCftCompactRecvMaxTokens / 2);
    EXPECT_EQ(ll_lsa_cft_lamport_recv_ctas(2, kLlCftCompactRecvMaxTokens / 2, 1), kLlCftCompactRecvMaxTokens);
    // A bound on the receive CTAs: slices for one pass over a full batch, within the bound; the sources are packed.
    EXPECT_EQ(ll_lsa_cft_recv_slices(256, 4, 1, 64, 32), 4);
    EXPECT_EQ(ll_lsa_cft_recv_slices(256, 16, 1, 64, 32), 2);
    EXPECT_EQ(ll_lsa_cft_recv_slices(8, 4, 1, 8, 32), 1);
    EXPECT_EQ(ll_lsa_cft_lamport_warp_groups(64, 256, 32), 2);
    EXPECT_EQ(ll_lsa_cft_lamport_warp_groups(64, 256, 0), 1);
    EXPECT_EQ(ll_lsa_cft_lamport_grid_bound(256, 4, 32), 289);
    EXPECT_EQ(ll_lsa_cft_lamport_grid_bound(256, 4, 0), 513);
}

TEST(LlKernelSelection, CompactKernelStopsAtTheVolumeBound) {
    constexpr long long kAuto = -1;  // LlCftDispatchSettings::countedMaxBytes unset: the bound of the rank count
    EXPECT_EQ(LlCftDispatchSettings{}.countedMaxBytes, kAuto);
    // 9216-byte NVFP4 rows, top-16: 256 tokens fit on 8 ranks and 128 on 16
    // ranks; 320 and 192 do not.
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(64, 16, 8, 9216, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(256, 16, 8, 9216, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(320, 16, 8, 9216, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(128, 16, 16, 9216, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(192, 16, 16, 9216, kAuto));
    // DeepSeek V3 rows (7392 bytes, top-8, 8 ranks): 256 tokens fit, 512 do not.
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(256, 8, 8, 7392, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(512, 8, 8, 7392, kAuto));
    // V4-Flash rows (5280 bytes, top-6): 256 tokens fit.
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(256, 6, 8, 5280, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(0, 8, 8, 7392, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(1, 16, 64, 65536, kAuto));
    EXPECT_EQ(ll_lsa_cft_estimated_send_bytes(8, 8, 1, 7392), 0);
    // Seven remote ranks at most on eight ranks.
    EXPECT_LE(ll_lsa_cft_estimated_send_bytes(1, 32, 8, 1000), 7000);
    EXPECT_GT(ll_lsa_cft_estimated_send_bytes(1, 32, 8, 1000), 6800);
    // The bound is 1 MiB per rank and 16 MiB up to 16 ranks.
    EXPECT_EQ(ll_lsa_cft_compact_max_bytes(8), kLlLsaCftCompactMaxBytes);
    EXPECT_EQ(ll_lsa_cft_compact_max_bytes(16), kLlLsaCftCompactMaxBytes);
    EXPECT_EQ(ll_lsa_cft_compact_max_bytes(32), 32ll * 1024 * 1024);
    EXPECT_EQ(ll_lsa_cft_compact_max_bytes(64), 64ll * 1024 * 1024);
    EXPECT_EQ(ll_lsa_cft_compact_max_bytes(kLlLsaCftMaxRanks), 512ll * 1024 * 1024);
    // 64 ranks, the same NVFP4 rows: 512 tokens (63 MiB) fit, 544 do not.
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(256, 16, 64, 9216, kAuto));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(512, 16, 64, 9216, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(544, 16, 64, 9216, kAuto));
    // 32 ranks: 256 tokens (28 MiB) fit, 384 (42 MiB) do not.
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(256, 16, 32, 9216, kAuto));
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(384, 16, 32, 9216, kAuto));
    // A fixed bound (NCCL_EP_LL_CFT_COUNTED_MAX_MB) replaces the rank rule.
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(256, 16, 64, 9216, kLlLsaCftCompactMaxBytes));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(1024, 16, 64, 9216, 128ll * 1024 * 1024));
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(320, 16, 8, 9216, 64ll * 1024 * 1024));
    // The bound the group vote compares: unset and the same value set explicitly agree, 0 is no bound.
    EXPECT_EQ(ll_lsa_cft_compact_volume_bound(8, kAuto), ll_lsa_cft_compact_volume_bound(8, kLlLsaCftCompactMaxBytes));
    EXPECT_EQ(ll_lsa_cft_compact_volume_bound(64, kAuto), 64ll * 1024 * 1024);
    EXPECT_NE(ll_lsa_cft_compact_volume_bound(64, kAuto), ll_lsa_cft_compact_volume_bound(64, kLlLsaCftCompactMaxBytes));
    EXPECT_EQ(ll_lsa_cft_compact_volume_bound(8, 1024), 1024);
    EXPECT_EQ(ll_lsa_cft_compact_volume_bound(8, 0), 0);
    // 0 switches the bound off.
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(4096, 16, 512, 65536, 0));
}

TEST(LlKernelSelection, CountCtaAndDestinationSplitFollowTheLaunchShape) {
    // A counted launch with tokens has the count CTA for every team size:
    // it needs a counter and a peer pointer per rank (16 bytes) in the CTA's
    // dynamic shared memory, which the launch sizes for them.
    EXPECT_EQ(kLlCftCountCtaBytesPerRank, 16);
    EXPECT_TRUE(ll_lsa_cft_use_count_cta(true, 1, 8, 7392));
    EXPECT_TRUE(ll_lsa_cft_use_count_cta(true, 256, 72, 7392));
    EXPECT_TRUE(ll_lsa_cft_use_count_cta(true, 8, 225, 7392));
    EXPECT_TRUE(ll_lsa_cft_use_count_cta(true, 8, kLlLsaCftMaxRanks, 8192));
    EXPECT_FALSE(ll_lsa_cft_use_count_cta(false, 8, 8, 7392));   // general kernel
    EXPECT_FALSE(ll_lsa_cft_use_count_cta(true, 0, 8, 7392));    // empty source
    EXPECT_FALSE(ll_lsa_cft_use_count_cta(true, 8, 72, 256));    // shared memory smaller than the counters and pointers
    EXPECT_EQ(ll_lsa_cft_count_cta_smem_bytes(72), 1152);
    EXPECT_EQ(ll_lsa_cft_count_cta_smem_bytes(kLlLsaCftMaxRanks), 8192);
    EXPECT_EQ(ll_lsa_cft_compact_smem_bytes(16384 + 128, kLlLsaCftMaxRanks), 16384 + 128);  // the tile
    EXPECT_EQ(ll_lsa_cft_compact_smem_bytes(7392 + 128, kLlLsaCftMaxRanks), 8192);          // the counters and pointers
    // The grid has `split` CTAs per token.
    EXPECT_TRUE(ll_lsa_cft_use_compact_counted_geometry(true, 8, 8));
    EXPECT_TRUE(ll_lsa_cft_use_compact_counted_geometry(true, 8, 32, 4));
    EXPECT_FALSE(ll_lsa_cft_use_compact_counted_geometry(true, 8, 32, 2));
    EXPECT_FALSE(ll_lsa_cft_use_compact_counted_geometry(true, 8, 8, 0));
    // Split: the largest of 4, 2, 1 with at least two destinations per CTA
    // and at most kLlCftDestSplitMaxTokenCtas token CTAs.
    EXPECT_EQ(kLlCftDestSplitMaxTokenCtas, 64);
    EXPECT_EQ(ll_lsa_cft_dest_split(1, 16, 16, -1), 4);    // 15 remote destinations
    EXPECT_EQ(ll_lsa_cft_dest_split(16, 16, 16, -1), 4);
    EXPECT_EQ(ll_lsa_cft_dest_split(17, 16, 16, -1), 2);
    EXPECT_EQ(ll_lsa_cft_dest_split(32, 16, 16, -1), 2);
    EXPECT_EQ(ll_lsa_cft_dest_split(33, 16, 16, -1), 1);
    EXPECT_EQ(ll_lsa_cft_dest_split(1, 8, 8, -1), 2);      // 7 remote destinations
    EXPECT_EQ(ll_lsa_cft_dest_split(1, 8, 64, -1), 4);
    EXPECT_EQ(ll_lsa_cft_dest_split(1, 6, 8, -1), 2);
    EXPECT_EQ(ll_lsa_cft_dest_split(1, 3, 8, -1), 1);
    EXPECT_EQ(ll_lsa_cft_dest_split(1, 16, 16, 1), 1);     // off
    EXPECT_EQ(ll_lsa_cft_dest_split(1, 16, 16, 2), 2);     // upper bound
    EXPECT_EQ(ll_lsa_cft_dest_split(0, 16, 16, -1), 1);
    for (int tokens : {1, 2, 7, 16, 32, 64, 256}) {
        for (int topk : {1, 6, 8, 16}) {
            for (int ranks : {2, 8, 16, 64}) {
                const int split = ll_lsa_cft_dest_split(tokens, topk, ranks, -1);
                EXPECT_TRUE(split == 1 || split == 2 || split == 4);
                EXPECT_TRUE(split == 1 || tokens * split <= kLlCftDestSplitMaxTokenCtas);
                EXPECT_TRUE(split == 1 || std::min(topk, ranks - 1) >= 2 * split);
            }
        }
    }
}

TEST(LlKernelSelection, CountCtaDoesNotDependOnTheWarpsOfTheLaunch) {
    // 144 ranks, top-8, 8 tokens. A split of 4 makes 32 token CTAs with five
    // receive groups each, so a CTA of five warps. The count CTA runs in a
    // block of that size as well.
    EXPECT_EQ(ll_lsa_cft_dest_split(8, 8, 144, -1), 4);
    EXPECT_EQ(ll_lsa_cft_compact_warp_groups(144, 32), 5);
    EXPECT_EQ(ll_lsa_cft_compact_warps_per_group(5), 1);
    const LlCftCompactLaunch split4 = ll_lsa_cft_compact_launch(8, 8, 144, 64, true, true, -1, -1, true, 0, 0);
    EXPECT_TRUE(split4.compact);
    EXPECT_TRUE(split4.countCta);
    EXPECT_EQ(split4.destSplit, 4);
    EXPECT_EQ(split4.tokenCtas, 32);
    EXPECT_EQ(split4.numWarpGroups, 5);
    EXPECT_EQ(split4.numWarps, 5);
    EXPECT_EQ(split4.numBlocks, 1 + 32 + split4.tailFillCtas);
    EXPECT_EQ(ll_lsa_cft_compact_launch_error(split4, 8, 144, 7392, true), nullptr);
    // 144 ranks, 33 tokens: no split (66 token CTAs would exceed 64), five
    // groups and five warps, and the count CTA.
    const LlCftCompactLaunch warps5 = ll_lsa_cft_compact_launch(33, 8, 144, 64, true, true, -1, -1, true, 0, 0);
    EXPECT_TRUE(warps5.countCta);
    EXPECT_EQ(warps5.destSplit, 1);
    EXPECT_EQ(warps5.tokenCtas, 33);
    EXPECT_EQ(warps5.numWarps, 5);
    EXPECT_EQ(warps5.numBlocks, 1 + 33 + warps5.tailFillCtas);
    EXPECT_EQ(ll_lsa_cft_compact_launch_error(warps5, 33, 144, 7392, true), nullptr);
    // Every team size up to the LSA-CFT limit, with the split of the shape.
    for (int ranks : {2, 8, 128, 129, 160, 224, 225, 256, 462, 463, 511, kLlLsaCftMaxRanks}) {
        const LlCftCompactLaunch launch =
            ll_lsa_cft_compact_launch(8, 8, ranks, 64, true, true, -1, -1, true, 0, 0);
        EXPECT_TRUE(launch.countCta) << ranks;
        EXPECT_EQ(launch.destSplit, ll_lsa_cft_dest_split(8, 8, ranks, -1)) << ranks;
        EXPECT_EQ(ll_lsa_cft_compact_launch_error(
                      launch, 8, ranks, ll_lsa_cft_compact_smem_bytes(7392 + 128, ranks), true), nullptr) << ranks;
    }
    // The launcher still refuses a count CTA whose counters and pointers do
    // not fit the shared memory it is given.
    const LlCftCompactLaunch large =
        ll_lsa_cft_compact_launch(8, 8, kLlLsaCftMaxRanks, 64, true, true, -1, -1, true, 0, 0);
    EXPECT_NE(ll_lsa_cft_compact_launch_error(large, 8, kLlLsaCftMaxRanks, 8191, true), nullptr);
    // Switched off, or one phase of a split call: neither count CTA nor split.
    const LlCftCompactLaunch off = ll_lsa_cft_compact_launch(8, 16, 16, 64, true, false, -1, -1, true, 0, 0);
    EXPECT_FALSE(off.countCta);
    EXPECT_EQ(off.destSplit, 1);
    EXPECT_EQ(off.numBlocks, 8);
    const LlCftCompactLaunch sendOnly = ll_lsa_cft_compact_launch(8, 16, 16, 4096, false, true, -1, -1, true, 8, 0);
    EXPECT_FALSE(sendOnly.countCta);
    EXPECT_EQ(sendOnly.recvOnlyCtas, 0);
    EXPECT_EQ(sendOnly.tailFillCtas, 0);
    EXPECT_EQ(sendOnly.numBlocks, 8);
    // An empty source runs one control CTA and its fill-only CTAs.
    const LlCftCompactLaunch empty = ll_lsa_cft_compact_launch(0, 8, 8, 4096, true, true, -1, -1, true, 8, 0);
    EXPECT_TRUE(empty.compact);
    EXPECT_FALSE(empty.countCta);
    EXPECT_EQ(empty.tokenCtas, 1);
    EXPECT_EQ(empty.recvOnlyCtas, 0);
    EXPECT_EQ(empty.tailFillCtas, 64);
    EXPECT_EQ(empty.numBlocks, 65);
    EXPECT_EQ(ll_lsa_cft_compact_launch_error(empty, 0, 8, 7392, true), nullptr);
}

// Every compact launch call_dispatch can make has to pass the checks of
// launch_ll_dispatch: a launch it refuses fails on the affected ranks only,
// and their peers wait for them until the timeout. The expectations restate
// the rules of docs/plc/ll-cft-compact-dispatch.
TEST(LlKernelSelection, CompactLaunchPassesTheLauncherChecksForEveryShape) {
    long long launches = 0, countCtaLaunches = 0, countCtaLaunchesAbove224 = 0, counterSizedLaunches = 0;
    long long splitLaunches = 0, oddWarpCountCtaLaunches = 0, recvOnlyLaunches = 0;
    int failures = 0;
    const auto fail = [&](const char* what, int ranks, int topk, int tokens, int capacity, int payload, int floor,
                          int budget, const LlCftCompactLaunch& launch) {
        if (++failures <= 20) {
            ADD_FAILURE() << what << ": ranks " << ranks << " top-k " << topk << " tokens " << tokens
                          << " capacity " << capacity << " payload " << payload << " floor " << floor << " budget "
                          << budget << " -> count CTA " << launch.countCta << " split " << launch.destSplit
                          << " token CTAs " << launch.tokenCtas << " receive-only " << launch.recvOnlyCtas
                          << " warps " << launch.numWarpGroups << " x " << launch.numWarpsPerGroup << " = "
                          << launch.numWarps << " fill " << launch.tailFillCtas << " blocks " << launch.numBlocks;
        }
    };
    std::vector<int> tokenCounts;
    for (int tokens = 0; tokens <= kLlLsaCftCountedMaxTokensDefault; ++tokens) tokenCounts.push_back(tokens);
    for (int tokens : {65, 100, 128, 200, 256, 257, 320, 1024}) tokenCounts.push_back(tokens);  // a raised threshold
    // Receive-only floor and explicit SM budget: off (the default), a floor
    // of 8 with and without a budget of 4, and a floor above the cap.
    struct Floor {
        int minCtas;
        int smBudget;
    };
    for (int ranks = 2; ranks <= kLlLsaCftMaxRanks; ++ranks) {
        for (int topk : {1, 2, 4, 6, 8, 16}) {
            const int dests = std::min(topk, ranks - 1);
            // 256-byte rows: from about 25 ranks on the count CTA's counters
            // and peer pointers, not the staging tile, set the shared memory
            // of the launch; with 7392-byte rows from about 470 ranks on.
            for (int payload : {256, 7392, 16384}) {
                const int tile = payload + ll_lsa_cft_counted_tile_header_bytes(topk);
                const int smem = ll_lsa_cft_compact_smem_bytes(tile, ranks);
                for (int tokens : tokenCounts) {
                    for (int capacity : {tokens, 64, 1024, 4096}) {
                        if (capacity < tokens || capacity < 1) continue;
                        for (const Floor& f : {Floor{0, 0}, Floor{8, 0}, Floor{8, 4}, Floor{100, 0}}) {
                            const LlCftCompactLaunch launch = ll_lsa_cft_compact_launch(
                                tokens, topk, ranks, capacity, true, true, -1, -1, true, f.minCtas, f.smBudget);
                            ++launches;
                            countCtaLaunches += launch.countCta;
                            countCtaLaunchesAbove224 += launch.countCta && ranks > 224;
                            oddWarpCountCtaLaunches += launch.countCta && launch.numWarps < 8;
                            counterSizedLaunches += launch.countCta && smem > tile;
                            splitLaunches += launch.destSplit > 1;
                            recvOnlyLaunches += launch.recvOnlyCtas > 0;
                            const int split = launch.destSplit;
                            const int tokenCtas = std::max(tokens, 1) * split;
                            if (!launch.compact ||
                                ll_lsa_cft_compact_launch_error(launch, tokens, ranks, smem, true) != nullptr) {
                                fail("refused by the launcher", ranks, topk, tokens, capacity, payload, f.minCtas,
                                     f.smBudget, launch);
                                continue;
                            }
                            // Count CTA: whenever the source has a token,
                            // whatever the team size and the warps of the
                            // CTA, with 16 bytes per rank in the shared
                            // memory of the launch.
                            const bool wantCountCta = tokens >= 1;
                            if (launch.countCta != wantCountCta || (launch.countCta && smem < 16 * ranks)) {
                                fail("count CTA", ranks, topk, tokens, capacity, payload, f.minCtas, f.smBudget,
                                     launch);
                            }
                            // Split: the largest of 4, 2, 1 with at most 64
                            // token CTAs and two destinations per CTA; it
                            // needs the count CTA.
                            int wantSplit = 1;
                            for (int larger : {4, 2}) {
                                if (wantCountCta && tokens * larger <= 64 && dests >= 2 * larger) {
                                    wantSplit = larger;
                                    break;
                                }
                            }
                            if (split != wantSplit || launch.tokenCtas != tokenCtas) {
                                fail("split or token CTAs", ranks, topk, tokens, capacity, payload, f.minCtas,
                                     f.smBudget, launch);
                            }
                            // Receive-only CTAs: up to the floor, which is at
                            // most the rank count and the budget; at most 32;
                            // only with the count CTA.
                            int floor = std::min(f.minCtas, ranks);
                            if (f.smBudget > 0) floor = std::min(floor, f.smBudget);
                            const int wantRecvOnly =
                                wantCountCta ? std::min(32, std::max(0, floor - tokenCtas)) : 0;
                            if (launch.recvOnlyCtas != wantRecvOnly) {
                                fail("receive-only CTAs", ranks, topk, tokens, capacity, payload, f.minCtas,
                                     f.smBudget, launch);
                            }
                            // Warps: ceil(ranks / token CTAs) groups, at most
                            // eight, without receive-only CTAs; with them the
                            // smallest power of two of groups that covers the
                            // ranks, so a CTA of eight warps.
                            int groups = std::min(8, std::max(1, (ranks + tokenCtas - 1) / tokenCtas));
                            if (wantRecvOnly > 0) {
                                groups = 1;
                                while (groups < 8 && groups * (tokenCtas + wantRecvOnly) < ranks) groups *= 2;
                            }
                            if (launch.numWarpGroups != groups || launch.numWarpsPerGroup != 8 / groups ||
                                launch.numWarps != groups * (8 / groups)) {
                                fail("warps", ranks, topk, tokens, capacity, payload, f.minCtas, f.smBudget, launch);
                            }
                            // Fill-only CTAs: at most 64, and none beyond a
                            // grid of 320 blocks, the count CTA and the
                            // receive-only CTAs included.
                            if (launch.tailFillCtas < 0 || launch.tailFillCtas > 64 ||
                                (launch.tailFillCtas > 0 && launch.numBlocks > 320) ||
                                launch.numBlocks != (launch.countCta ? 1 : 0) + tokenCtas + launch.recvOnlyCtas +
                                    launch.tailFillCtas) {
                                fail("fill-only CTAs or blocks", ranks, topk, tokens, capacity, payload, f.minCtas,
                                     f.smBudget, launch);
                            }
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(failures, 0);
    // The sweep reaches the count CTA in CTAs of five to seven warps and on
    // teams above 224 ranks, a split, receive-only CTAs, and launches whose
    // shared memory is sized by the count CTA's counters and pointers.
    EXPECT_GT(launches, 4000000);
    EXPECT_GT(countCtaLaunches, 0);
    EXPECT_GT(countCtaLaunchesAbove224, 0);
    EXPECT_GT(oddWarpCountCtaLaunches, 0);
    EXPECT_GT(splitLaunches, 0);
    EXPECT_GT(recvOnlyLaunches, 0);
    EXPECT_GT(counterSizedLaunches, 0);
    RecordProperty("launches", std::to_string(launches));
    RecordProperty("count_cta_launches", std::to_string(countCtaLaunches));
    RecordProperty("count_cta_launches_above_224_ranks", std::to_string(countCtaLaunchesAbove224));
    RecordProperty("receive_only_launches", std::to_string(recvOnlyLaunches));
}

// The environment overrides and the one-phase launches of the same sweep, on
// fewer shapes.
TEST(LlKernelSelection, CompactLaunchOverridesPassTheLauncherChecks) {
    int failures = 0;
    for (int ranks : {2, 3, 5, 7, 8, 16, 32, 33, 64, 72, 128, 129, 144, 160, 161, 192, 193, 224, 225, 256, 512}) {
        for (int topk : {1, 6, 8, 16}) {
            for (int tokens : {0, 1, 2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256}) {
                for (int capacity : {64, 4096}) {
                    if (capacity < tokens) continue;
                    for (int phases = 1; phases <= 3; ++phases) {
                        for (int countCta = 0; countCta <= 1; ++countCta) {
                            for (int splitRequest : {-1, 1, 2, 4}) {
                                for (int fillRequest : {-1, 0, 1, 8, 64, 1000}) {
                                  for (int minCtas : {0, 8}) {
                                    const bool full = phases == 3;
                                    const LlCftCompactLaunch launch = ll_lsa_cft_compact_launch(
                                        tokens, topk, ranks, capacity, full, countCta != 0, splitRequest,
                                        fillRequest, true, minCtas, 0);
                                    const int tile = ll_lsa_cft_compact_smem_bytes(
                                        7392 + ll_lsa_cft_counted_tile_header_bytes(topk), ranks);
                                    const char* error =
                                        ll_lsa_cft_compact_launch_error(launch, tokens, ranks, tile, full);
                                    const bool ok = launch.compact && error == nullptr &&
                                        (countCta != 0 || !launch.countCta) && (full || !launch.countCta) &&
                                        (full || launch.tailFillCtas == 0) &&
                                        (splitRequest != 1 || launch.destSplit == 1) &&
                                        (splitRequest != 2 || launch.destSplit <= 2) &&
                                        (fillRequest != 0 || launch.tailFillCtas == 0) &&
                                        (fillRequest <= 0 || launch.tailFillCtas <= std::min(fillRequest, 64)) &&
                                        (minCtas != 0 || launch.recvOnlyCtas == 0) &&
                                        (launch.countCta || launch.recvOnlyCtas == 0) &&
                                        launch.numBlocks == std::max(tokens, 1) * launch.destSplit +
                                            (launch.countCta ? 1 : 0) + launch.recvOnlyCtas + launch.tailFillCtas;
                                    if (!ok && ++failures <= 20) {
                                        ADD_FAILURE() << (error != nullptr ? error : "override not honored")
                                                      << ": ranks " << ranks << " top-k " << topk << " tokens " << tokens
                                                      << " capacity " << capacity << " phases " << phases
                                                      << " count CTA request " << countCta << " split request "
                                                      << splitRequest << " fill request " << fillRequest
                                                      << " floor " << minCtas;
                                    }
                                  }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(failures, 0);
}

TEST(LlKernelSelection, EachSourceChoosesTheCompactKernelFromItsOwnBatch) {
    constexpr long long kAuto = -1;  // the volume bound of the rank count
    // 7392-byte DeepSeek V3 messages, top-8, 8 ranks, default threshold.
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, 0, 8, 8, 64, 7392, kAuto));
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, 64, 8, 8, 64, 7392, kAuto));
    EXPECT_FALSE(ll_lsa_cft_use_compact_kernel(true, 65, 8, 8, 64, 7392, kAuto));   // above the threshold
    EXPECT_FALSE(ll_lsa_cft_use_compact_kernel(false, 1, 8, 8, 64, 7392, kAuto));   // not selectable for the group
    EXPECT_FALSE(ll_lsa_cft_use_compact_kernel(true, 1, 8, 8, 0, 7392, kAuto));     // threshold 0
    // A raised threshold stops at the volume bound (16 MiB on 8 ranks: 256
    // tokens are 8.3 MiB, 512 are 16.6 MiB) and at the receive bound.
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, 256, 8, 8, 512, 7392, kAuto));
    EXPECT_FALSE(ll_lsa_cft_use_compact_kernel(true, 512, 8, 8, 512, 7392, kAuto));
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, 512, 8, 8, 512, 7392, 0));      // bound off
    EXPECT_FALSE(ll_lsa_cft_use_compact_kernel(true, 256, 8, 8, 512, 7392, 6ll * 1024 * 1024));  // fixed bound
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, kLlCftCompactRecvMaxTokens, 8, 8, 1 << 20, 16, kAuto));
    EXPECT_FALSE(ll_lsa_cft_use_compact_kernel(true, kLlCftCompactRecvMaxTokens + 1, 8, 8, 1 << 20, 16, kAuto));
    // 9216-byte NVFP4 rows, top-16, 64 tokens: within the bound on 8, 16 and
    // 64 ranks (the bound grows with the team).
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, 64, 16, 16, 64, 9216, kAuto));
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, 64, 16, 64, 64, 9216, kAuto));
}

namespace {

const char* const kLlCftTuningVariables[] = {
    "NCCL_EP_LL_CFT_LSA", "NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "NCCL_EP_LL_CFT_MIXED_SOURCES",
    "NCCL_EP_LL_CFT_TAIL_FILL_CTAS", "NCCL_EP_LL_CFT_COUNT_CTA", "NCCL_EP_LL_CFT_DEST_SPLIT",
    "NCCL_EP_LL_CFT_COUNTED_MAX_MB", "NCCL_EP_LL_CFT_MIN_CTAS"};

// The LSA-CFT dispatch settings a group would get with exactly the given
// tuning variables in the environment, and what the environment module
// printed while it parsed them. The caller's environment is restored.
struct LlCftEnvResult {
    LlCftDispatchSettings settings;
    std::string warnings;
};
LlCftEnvResult llCftSettingsFor(std::initializer_list<std::pair<const char*, const char*>> assignments) {
    std::vector<std::pair<const char*, std::string>> saved;
    for (const char* name : kLlCftTuningVariables) {
        if (const char* previous = getenv(name)) saved.emplace_back(name, previous);
        unsetenv(name);
    }
    for (const auto& assignment : assignments) setenv(assignment.first, assignment.second, 1);
    LlCftEnvResult result;
    int lsa = -1, countCta = -1, mixedSources = -1;
    testing::internal::CaptureStderr();
    ncclEp_test_getLlCftDispatchSettings(
        &lsa, &result.settings.countedMaxTokens, &result.settings.tailFillCtas, &countCta, &result.settings.destSplit,
        &mixedSources, &result.settings.countedMaxBytes, &result.settings.minCtas);
    result.warnings = testing::internal::GetCapturedStderr();
    result.settings.lsa = lsa == 1;
    result.settings.countCta = countCta == 1;
    result.settings.mixedSources = mixedSources;
    EXPECT_TRUE((lsa == 0 || lsa == 1) && (countCta == 0 || countCta == 1) &&
                (mixedSources == -1 || mixedSources == 0 || mixedSources == 1));
    for (const char* name : kLlCftTuningVariables) unsetenv(name);
    for (const auto& variable : saved) setenv(variable.first, variable.second.c_str(), 1);
    return result;
}

}  // namespace

TEST(LlCftSettings, DefaultsWhenTheEnvironmentIsUnset) {
    const LlCftEnvResult unset = llCftSettingsFor({});
    EXPECT_TRUE(unset.settings.lsa);
    EXPECT_EQ(unset.settings.countedMaxTokens, kLlLsaCftCountedMaxTokensDefault);
    EXPECT_EQ(unset.settings.countedMaxTokens, 64);
    EXPECT_EQ(unset.settings.mixedSources, -1);  // automatic: mixed unless every rank is always compact
    EXPECT_EQ(unset.settings.tailFillCtas, -1);
    EXPECT_TRUE(unset.settings.countCta);
    EXPECT_EQ(unset.settings.destSplit, -1);
    EXPECT_EQ(unset.settings.countedMaxBytes, -1);  // the send-volume bound of the rank count
    EXPECT_EQ(unset.settings.minCtas, 0);           // opt-in: no receive-only CTAs by default
    EXPECT_EQ(unset.warnings.find("NCCL_EP_LL_CFT"), std::string::npos);
    // A default-constructed settings object is the unset environment.
    const LlCftDispatchSettings defaults;
    EXPECT_EQ(defaults.lsa, unset.settings.lsa);
    EXPECT_EQ(defaults.countedMaxTokens, unset.settings.countedMaxTokens);
    EXPECT_EQ(defaults.mixedSources, unset.settings.mixedSources);
    EXPECT_EQ(defaults.tailFillCtas, unset.settings.tailFillCtas);
    EXPECT_EQ(defaults.countCta, unset.settings.countCta);
    EXPECT_EQ(defaults.destSplit, unset.settings.destSplit);
    EXPECT_EQ(defaults.countedMaxBytes, unset.settings.countedMaxBytes);
    EXPECT_EQ(defaults.minCtas, unset.settings.minCtas);
    // An empty value is an unset one.
    const LlCftEnvResult empty = llCftSettingsFor(
        {{"NCCL_EP_LL_CFT_COUNT_CTA", ""}, {"NCCL_EP_LL_CFT_DEST_SPLIT", ""}, {"NCCL_EP_LL_CFT_MIXED_SOURCES", ""}});
    EXPECT_EQ(empty.settings.mixedSources, -1);
    EXPECT_TRUE(empty.settings.countCta);
    EXPECT_EQ(empty.settings.destSplit, -1);
    EXPECT_TRUE(empty.warnings.empty());
}

TEST(LlCftSettings, ZeroSwitchesEachFeatureOff) {
    const LlCftEnvResult off = llCftSettingsFor({
        {"NCCL_EP_LL_CFT_LSA", "0"}, {"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "0"},
        {"NCCL_EP_LL_CFT_TAIL_FILL_CTAS", "0"}, {"NCCL_EP_LL_CFT_COUNT_CTA", "0"},
        {"NCCL_EP_LL_CFT_DEST_SPLIT", "0"}, {"NCCL_EP_LL_CFT_MIXED_SOURCES", "0"},
        {"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "0"}, {"NCCL_EP_LL_CFT_MIN_CTAS", "0"}});
    EXPECT_FALSE(off.settings.lsa);
    EXPECT_EQ(off.settings.mixedSources, 0);
    EXPECT_EQ(off.settings.countedMaxTokens, 0);
    EXPECT_EQ(off.settings.tailFillCtas, 0);
    EXPECT_FALSE(off.settings.countCta);
    EXPECT_EQ(off.settings.destSplit, 1);  // one CTA per token
    EXPECT_EQ(off.settings.countedMaxBytes, 0);  // no send-volume bound
    EXPECT_EQ(off.settings.minCtas, 0);
    EXPECT_TRUE(off.warnings.empty()) << off.warnings;
    // What the settings switch off: no compact kernel for the group, and a
    // compact launch without count CTA, split and fill-only CTAs.
    EXPECT_FALSE(ll_lsa_cft_compact_selectable(true, true, 8, off.settings.countedMaxTokens));
    EXPECT_FALSE(ll_lsa_cft_mixed_sources(true, true, 8, off.settings.countedMaxTokens, true));
    const LlCftCompactLaunch launch = ll_lsa_cft_compact_launch(
        8, 16, 16, 4096, true, off.settings.countCta, off.settings.destSplit, off.settings.tailFillCtas, true,
        off.settings.minCtas, 0);
    EXPECT_FALSE(launch.countCta);
    EXPECT_EQ(launch.destSplit, 1);
    EXPECT_EQ(launch.recvOnlyCtas, 0);
    EXPECT_EQ(launch.tailFillCtas, 0);
    EXPECT_EQ(launch.numBlocks, 8);
    // Without the volume bound a source stays on the compact kernel at any size.
    EXPECT_TRUE(ll_lsa_cft_use_compact_kernel(true, 4096, 16, 8, 4096, 9216, off.settings.countedMaxBytes));
    EXPECT_FALSE(ll_lsa_cft_use_compact_kernel(true, 4096, 16, 8, 4096, 9216, LlCftDispatchSettings{}.countedMaxBytes));
    // The flags take the spellings of every other flag of the module.
    for (const char* value : {"off", "OFF", "false", "False"}) {
        const LlCftEnvResult spelled = llCftSettingsFor(
            {{"NCCL_EP_LL_CFT_COUNT_CTA", value}, {"NCCL_EP_LL_CFT_LSA", value}, {"NCCL_EP_LL_CFT_MIXED_SOURCES", value}});
        EXPECT_FALSE(spelled.settings.countCta) << value;
        EXPECT_FALSE(spelled.settings.lsa) << value;
        EXPECT_EQ(spelled.settings.mixedSources, 0) << value;
        EXPECT_TRUE(spelled.warnings.empty()) << spelled.warnings;
    }
    for (const char* value : {"1", "on", "true", "TRUE"}) {
        const LlCftEnvResult spelled = llCftSettingsFor(
            {{"NCCL_EP_LL_CFT_COUNT_CTA", value}, {"NCCL_EP_LL_CFT_LSA", value}, {"NCCL_EP_LL_CFT_MIXED_SOURCES", value}});
        EXPECT_TRUE(spelled.settings.countCta) << value;
        EXPECT_TRUE(spelled.settings.lsa) << value;
        EXPECT_EQ(spelled.settings.mixedSources, 1) << value;
        // Requested, and selectable for the group: both kernels take either form.
        EXPECT_TRUE(ll_lsa_cft_mixed_sources(
            true, true, 8, spelled.settings.countedMaxTokens,
            ll_lsa_cft_mixed_sources_requested(
                spelled.settings.mixedSources, 64, 8, 8, spelled.settings.countedMaxTokens, 7392, -1, 0, -1)))
            << value;
        EXPECT_TRUE(spelled.warnings.empty()) << spelled.warnings;
    }
}

TEST(LlCftSettings, ValuesReachTheLaunch) {
    const LlCftEnvResult set = llCftSettingsFor({
        {"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "256"}, {"NCCL_EP_LL_CFT_TAIL_FILL_CTAS", "8"},
        {"NCCL_EP_LL_CFT_DEST_SPLIT", "2"}, {"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "64"},
        {"NCCL_EP_LL_CFT_MIN_CTAS", "8"}});
    EXPECT_EQ(set.settings.countedMaxTokens, 256);
    EXPECT_EQ(set.settings.tailFillCtas, 8);
    EXPECT_EQ(set.settings.destSplit, 2);
    EXPECT_EQ(set.settings.countedMaxBytes, 64ll * 1024 * 1024);
    EXPECT_EQ(set.settings.minCtas, 8);
    EXPECT_TRUE(set.settings.countCta);
    EXPECT_EQ(set.settings.mixedSources, -1);  // a raised threshold leaves it automatic
    EXPECT_TRUE(set.warnings.empty()) << set.warnings;
    // 16 ranks, top-16, 8 tokens: a split of 4 by default, 2 with the bound.
    const LlCftCompactLaunch launch = ll_lsa_cft_compact_launch(
        8, 16, 16, 4096, true, set.settings.countCta, set.settings.destSplit, set.settings.tailFillCtas, true,
        set.settings.minCtas, 0);
    EXPECT_TRUE(launch.countCta);
    EXPECT_EQ(launch.destSplit, 2);
    EXPECT_EQ(launch.recvOnlyCtas, 0);  // 16 token CTAs are above the floor of 8
    EXPECT_EQ(launch.tailFillCtas, 8);
    EXPECT_EQ(launch.numBlocks, 1 + 16 + 8);
    EXPECT_EQ(ll_lsa_cft_compact_launch(8, 16, 16, 4096, true, true, -1, -1, true, 0, 0).destSplit, 4);
    // One token: four token CTAs, and four receive-only CTAs up to the floor.
    const LlCftCompactLaunch oneToken = ll_lsa_cft_compact_launch(
        1, 16, 16, 4096, true, set.settings.countCta, -1, 0, true, set.settings.minCtas, 0);
    EXPECT_EQ(oneToken.tokenCtas, 4);
    EXPECT_EQ(oneToken.recvOnlyCtas, 4);
    EXPECT_EQ(oneToken.numBlocks, 1 + 4 + 4);
    // 320 tokens of 9216-byte top-16 rows on 8 ranks: 20 MiB, above the
    // automatic bound and within the fixed one.
    EXPECT_TRUE(ll_lsa_cft_compact_volume_ok(320, 16, 8, 9216, set.settings.countedMaxBytes));
    EXPECT_FALSE(ll_lsa_cft_compact_volume_ok(320, 16, 8, 9216, LlCftDispatchSettings{}.countedMaxBytes));
    // The largest size the module takes, in bytes without overflow.
    EXPECT_EQ(llCftSettingsFor({{"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "1048576"}}).settings.countedMaxBytes, 1ll << 40);
    for (const char* value : {"1", "2", "4"}) {
        EXPECT_EQ(llCftSettingsFor({{"NCCL_EP_LL_CFT_DEST_SPLIT", value}}).settings.destSplit, atoi(value));
    }
    // More fill-only CTAs than the launch can have: accepted, the launch caps them.
    const LlCftEnvResult many = llCftSettingsFor({{"NCCL_EP_LL_CFT_TAIL_FILL_CTAS", "1000"}});
    EXPECT_EQ(many.settings.tailFillCtas, 1000);
    EXPECT_TRUE(many.warnings.empty()) << many.warnings;
    EXPECT_EQ(ll_lsa_cft_compact_launch(1, 8, 8, 4096, true, true, -1, many.settings.tailFillCtas, true, 0, 0)
                  .tailFillCtas, kLlCftTailFillMaxCtas);
}

TEST(LlCftSettings, InvalidValuesKeepTheDefaultAndWarn) {
    struct Case {
        const char* name;
        const char* value;
    };
    // Each of these used to be read with its own rule: "off" left the count
    // CTA on, "abc" switched the fill-only CTAs off, 0, 3 and 8 meant an
    // automatic split.
    for (const Case& c : {Case{"NCCL_EP_LL_CFT_LSA", "2"}, Case{"NCCL_EP_LL_CFT_LSA", "no"},
                          Case{"NCCL_EP_LL_CFT_COUNT_CTA", "disable"}, Case{"NCCL_EP_LL_CFT_COUNT_CTA", "00"},
                          Case{"NCCL_EP_LL_CFT_MIXED_SOURCES", "2"}, Case{"NCCL_EP_LL_CFT_MIXED_SOURCES", "yes"},
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "abc"}, Case{"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "-1"},
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "64tokens"},
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "99999999999999999999"},
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "4294967296"},
                          Case{"NCCL_EP_LL_CFT_TAIL_FILL_CTAS", "abc"}, Case{"NCCL_EP_LL_CFT_TAIL_FILL_CTAS", "-4"},
                          Case{"NCCL_EP_LL_CFT_TAIL_FILL_CTAS", "1.5"},
                          Case{"NCCL_EP_LL_CFT_DEST_SPLIT", "3"}, Case{"NCCL_EP_LL_CFT_DEST_SPLIT", "8"},
                          Case{"NCCL_EP_LL_CFT_DEST_SPLIT", "auto"}, Case{"NCCL_EP_LL_CFT_DEST_SPLIT", "-1"},
                          // These two were read with atoll and atoi: "abc" and -1 meant automatic.
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "abc"}, Case{"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "-1"},
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "16MiB"},
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "1048577"},
                          Case{"NCCL_EP_LL_CFT_COUNTED_MAX_MB", "99999999999999999999"},
                          Case{"NCCL_EP_LL_CFT_MIN_CTAS", "abc"}, Case{"NCCL_EP_LL_CFT_MIN_CTAS", "-1"},
                          Case{"NCCL_EP_LL_CFT_MIN_CTAS", "8ctas"}, Case{"NCCL_EP_LL_CFT_MIN_CTAS", "4294967296"}}) {
        SCOPED_TRACE(std::string(c.name) + "=" + c.value);
        const LlCftEnvResult result = llCftSettingsFor({{c.name, c.value}});
        EXPECT_TRUE(result.settings.lsa);
        EXPECT_EQ(result.settings.countedMaxTokens, kLlLsaCftCountedMaxTokensDefault);
        EXPECT_EQ(result.settings.mixedSources, -1);
        EXPECT_EQ(result.settings.tailFillCtas, -1);
        EXPECT_TRUE(result.settings.countCta);
        EXPECT_EQ(result.settings.destSplit, -1);
        EXPECT_EQ(result.settings.countedMaxBytes, -1);
        EXPECT_EQ(result.settings.minCtas, 0);
        // One warning that names the variable and the value.
        EXPECT_NE(result.warnings.find(std::string(c.name) + "=" + c.value + " ignored"), std::string::npos)
            << result.warnings;
    }
}

TEST(LlKernelSelection, CountCtaAndSplitAppendTemplateArguments) {
    nccl_ep::DispatchKernelSpec spec{};
    ASSERT_EQ(nccl_ep::resolveDispatchKernelSpec(
        NCCL_EP_DISP_QUANT_FWD, ncclFloat8e4m3, ncclFloat32, &spec), ncclSuccess);
    const auto source = [&](bool countCta, int split, bool mixed = true) {
        return ll_dispatch_jit_source(
            spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, false, ncclFloat8e4m3,
            LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
            0, 0, false, true, true, 8, 8, 32, 8, 1, 0,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 8, 1, ncclFloat32,
            LlFlatPlacement::kNone, false, false, false, false, 64, mixed, countCta, split);
    };
    const std::string plain = source(false, 1);
    const std::string counted = source(true, 1);
    const std::string split = source(true, 4);
    EXPECT_NE(plain.find(", 8, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 64, true>(p);"), std::string::npos);
    EXPECT_NE(counted.find(", 8, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 64, true, true>(p);"), std::string::npos);
    EXPECT_NE(split.find(", 8, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 64, true, true, 4>(p);"), std::string::npos);
    // The default: kernels for sources of their own form. The count CTA and
    // the split still reach their positions behind the mixed-sources argument.
    EXPECT_NE(source(false, 1, false).find(", 8, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 64>(p);"), std::string::npos);
    EXPECT_NE(source(true, 1, false).find(", 8, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 64, false, true>(p);"), std::string::npos);
    EXPECT_NE(source(true, 4, false).find(", 8, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 64, false, true, 4>(p);"), std::string::npos);
    // Receive-only CTAs are the last argument, behind the recipe and the
    // scale row, which are written out for them.
    const std::string recvOnly = ll_dispatch_jit_source(
        spec, 7168, 8, NCCL_EP_LAYOUT_RANK_MAJOR, true, false, ncclFloat8e4m3,
        LlDispatchAlgo::kCftRmLsa, false, false, true, true, true,
        0, 0, false, true, true, 8, 8, 32, 8, 1, 0,
        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_GLOBAL, 8, 1, ncclFloat32,
        LlFlatPlacement::kNone, false, false, false, false, 64, false, true, 2, 112, 6);
    EXPECT_NE(recvOnly.find(std::string(", 8, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 64, false, true, 2, ") +
                            spec.recipe_source_literal + ", 112, 6>(p);"),
              std::string::npos);
    EXPECT_EQ(source(true, 2, false).find(", 6>(p);"), std::string::npos);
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
            NCCL_EP_EXPERT_ID_GLOBAL, 1, 1, ncclFloat32, LlFlatPlacement::kNone, false, false,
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
            NCCL_EP_EXPERT_ID_GLOBAL, 1, 1, ncclFloat32, LlFlatPlacement::kNone, false, false,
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

TEST(LlKernelSelection, CftCombineKeepsResolvedKernelPolicy) {
    using Kernel = LlCombineKernel;
    const struct { Kernel request; Kernel selected; } cases[] = {
        {Kernel::kNone, Kernel::k2SidedLsa},
        {Kernel::k2SidedLsa, Kernel::k2SidedLsa},
        {Kernel::kDefault, Kernel::kDefault},
        {Kernel::k1SidedLsa, Kernel::kInvalid},
        {Kernel::k2SidedLamportLsa, Kernel::k2SidedLamportLsa},
    };
    for (const auto& test : cases) {
        for (bool available : {false, true}) {
            EXPECT_EQ(ll_combine_select_kernel(test.request, true, false, available), test.selected);
            EXPECT_EQ(ll_combine_select_kernel(test.request, false, false, available), Kernel::kDefault);
        }
    }
    for (bool available : {false, true}) {
        EXPECT_EQ(ll_combine_select_kernel(Kernel::kNone, true, true, available), Kernel::kAutoLsa);
        EXPECT_EQ(ll_combine_select_kernel(Kernel::k1SidedLsa, true, true, available), Kernel::k1SidedLsa);
        EXPECT_EQ(ll_combine_select_kernel(Kernel::k2SidedLsa, true, true, available), Kernel::k2SidedLsa);
        EXPECT_EQ(ll_combine_select_kernel(Kernel::k2SidedLamportLsa, true, true, available), Kernel::k2SidedLamportLsa);
        EXPECT_EQ(ll_combine_select_kernel(Kernel::kDefault, true, true, available), Kernel::kDefault);
        for (bool lsa : {false, true}) {
            for (auto request : {Kernel::kCftRm, Kernel::kCftRmReady}) {
                EXPECT_EQ(ll_combine_select_kernel(request, lsa, false, available),
                    available ? request : Kernel::kDefault);
            }
        }
    }
    // A cft_auto step bound and threshold leave every other request's kernel as above: unset and
    // "2sided" never take CFT, whatever the bound.
    for (auto request : {Kernel::kNone, Kernel::k2SidedLsa, Kernel::kDefault, Kernel::k1SidedLsa,
             Kernel::k2SidedLamportLsa, Kernel::kCftRm, Kernel::kCftRmReady}) {
        for (bool lsa : {false, true}) {
            for (bool oneSided : {false, true}) {
                for (bool available : {false, true}) {
                    for (int bound : {1, 129, 8192}) {
                        EXPECT_EQ(ll_combine_select_kernel(request, lsa, oneSided, available, bound, 128),
                                  ll_combine_select_kernel(request, lsa, oneSided, available));
                    }
                }
            }
        }
    }
}

TEST(LlKernelSelection, CftAutoResolvesFromStepBound) {
    using Kernel = LlCombineKernel;
    EXPECT_FALSE(ll_combine_uses_cft(Kernel::kCftAuto));
    EXPECT_TRUE(ll_combine_requests_cft(Kernel::kCftAuto));
    for (int threshold : {0, 64, 128}) {
        SCOPED_TRACE(threshold);
        for (int bound : {1, threshold, threshold + 1, 8192}) {
            if (bound < 1) continue; // A step bound is positive.
            SCOPED_TRACE(bound);
            for (bool lsa : {false, true}) {
                // Rank-ready strictly above the threshold, counted at and below it.
                EXPECT_EQ(ll_combine_select_kernel(Kernel::kCftAuto, lsa, false, true, bound, threshold),
                          bound > threshold ? Kernel::kCftRmReady : Kernel::kCftRm);
                EXPECT_EQ(ll_combine_select_kernel(Kernel::kCftAuto, lsa, false, false, bound, threshold),
                          Kernel::kDefault);
                // The bound selects nothing for the other requests.
                EXPECT_EQ(ll_combine_select_kernel(Kernel::kNone, lsa, false, true, bound, threshold),
                          lsa ? Kernel::k2SidedLsa : Kernel::kDefault);
                EXPECT_EQ(ll_combine_select_kernel(Kernel::k2SidedLsa, lsa, false, true, bound, threshold),
                          lsa ? Kernel::k2SidedLsa : Kernel::kDefault);
                EXPECT_EQ(ll_combine_select_kernel(Kernel::kCftRm, lsa, false, true, bound, threshold),
                          Kernel::kCftRm);
                EXPECT_EQ(ll_combine_select_kernel(Kernel::kCftRmReady, lsa, false, true, bound, threshold),
                          Kernel::kCftRmReady);
            }
        }
    }
}

TEST(LlKernelSelection, CftCombineEligibility) {
    const auto eligible = [](int hidden, ncclDataType_t dtype, bool logFmt = false, int attnRanks = 0) {
        return ll_combine_cft_eligible(NCCL_EP_COMB_QUANT_NONE, logFmt,
            NCCL_EP_LAYOUT_RANK_MAJOR, hidden, dtype, attnRanks);
    };
    EXPECT_TRUE(eligible(1024, ncclBfloat16));
    EXPECT_TRUE(eligible(7168, ncclFloat16));
    EXPECT_FALSE(eligible(2880, ncclBfloat16));
    EXPECT_FALSE(eligible(1024, ncclFloat32));
    EXPECT_FALSE(eligible(1024, ncclBfloat16, true));
    EXPECT_FALSE(eligible(1024, ncclBfloat16, false, 1));
}

TEST(LlKernelSelection, CftCombineReservationFollowsRequest) {
    using Kernel = LlCombineKernel;
    for (auto request : {Kernel::kNone, Kernel::k2SidedLsa, Kernel::k1SidedLsa,
             Kernel::k2SidedLamportLsa, Kernel::kDefault, Kernel::kCftRm, Kernel::kCftRmReady, Kernel::kCftAuto}) {
        EXPECT_FALSE(ll_combine_can_select_cft(request, 2047));
        EXPECT_EQ(ll_combine_can_select_cft(request, 2048), ll_combine_requests_cft(request));
    }
}

static CombineParams<float> cftCombineParams() {
    CombineParams<float> params{};
    params.numDeviceSms = 128;
    params.maxDynamicSmem = 200000;
    params.numExperts = 32;
    params.numRanks = 4;
    params.numTopk = 4;
    params.hidden = 1024;
    params.layout = NCCL_EP_LAYOUT_RANK_MAJOR;
    params.cftEnabled = true;
    params.enforced = LlCombineKernel::kCftRm;
    params.maxTokenBytes = 2048;
    params.cft.recvBase = reinterpret_cast<void*>(uintptr_t{16});
    return params;
}

TEST(LlKernelSelection, CftCombineSelectionAcrossRankBoundary) {
    for (int ranks : {128, 129, 256, 512, 513, 1024}) {
        for (auto mode : {NcclEpDispatchLsaMode::kTma, NcclEpDispatchLsaMode::kUniversal}) {
            auto params = cftCombineParams();
            params.numRanks = ranks;
            params.numExperts = ranks * 2;
            params.nvlinkOnly = true;
            params.lsaMode = mode;
            int resolved = -1;
            params.resolvedKernelOut = &resolved;
            // Missing workspace stops after selection, before a device launch.
            EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
            const auto expected = ranks <= 512 ? LlCombineKernel::kCftRm : LlCombineKernel::kDefault;
            EXPECT_EQ(resolved, static_cast<int>(expected));
        }
    }
}

TEST(LlKernelSelection, CftAutoCallCombineUsesStepBound) {
    const auto resolve = [](int bound, int ranks) {
        auto params = cftCombineParams();
        params.enforced = LlCombineKernel::kCftAuto;
        params.nvlinkOnly = true;
        params.cftReadyThreshold = 128;
        params.maxTokensPerRank = bound;
        params.numRanks = ranks;
        // Two local experts, as in CftCombineSelectionAcrossRankBoundary, keep the 513-rank launch shape valid.
        params.numExperts = ranks * 2;
        int resolved = -1;
        params.resolvedKernelOut = &resolved;
        // Missing workspace stops after selection, before a device launch.
        EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
        return resolved;
    };
    for (int bound : {1, 128, 129, 4096}) {
        SCOPED_TRACE(bound);
        const auto expected = bound > 128 ? LlCombineKernel::kCftRmReady : LlCombineKernel::kCftRm;
        EXPECT_EQ(resolve(bound, 4), static_cast<int>(expected));
    }
    // Beyond the CFT rank bound cft_auto falls back like the explicit requests.
    EXPECT_EQ(resolve(1, 513), static_cast<int>(LlCombineKernel::kDefault));
    EXPECT_EQ(resolve(4096, 513), static_cast<int>(LlCombineKernel::kDefault));
}

TEST(LlKernelSelection, CftCombineRuntimeKeysSeparateProtocols) {
    // cft_auto runs both programs in one process. They share the CFT family identity, so the in-process cache, keyed
    // on identity and runtime key, tells them apart only if their runtime keys differ.
    const auto key = [](LlCombineKernel kernel) {
        return ll_combine_runtime_key(7168, NCCL_EP_LAYOUT_RANK_MAJOR, 8, NCCL_EP_COMB_QUANT_NONE,
            /*useLogFmt=*/false, /*topkIdxIsInt64=*/true, kernel, /*elasticMask=*/false, ncclBfloat16, ncclFloat32,
            /*numWarps=*/8, /*minBlocksPerSm=*/1, /*lamportCtas=*/0, /*lamportRanks=*/0, /*lamportLocalExperts=*/0,
            /*lamportPdl=*/false);
    };
    EXPECT_NE(key(LlCombineKernel::kCftRm), key(LlCombineKernel::kCftRmReady));
}

TEST(LlKernelSelection, CftCombineAvoidsLogFmtScratchAtSmemBoundary) {
    // Exactly fits 32 send warps with three (2048-byte tile + 16-byte barrier) stages.
    constexpr int dynamicBudget = 32 * 3 * (2048 + 16);
    const auto cft = choose_combine_smem_config(7168, ncclBfloat16, NCCL_EP_COMB_QUANT_NONE,
        4, 8, ll_combine_uses_lsa_smem_layout(LlCombineKernel::kCftRm), dynamicBudget);
    const auto general = choose_combine_smem_config(7168, ncclBfloat16, NCCL_EP_COMB_QUANT_NONE,
        4, 8, ll_combine_uses_lsa_smem_layout(LlCombineKernel::kDefault), dynamicBudget);
    ASSERT_TRUE(cft.feasible);
    ASSERT_TRUE(general.feasible);
    EXPECT_EQ(cft.num_warps_per_group, 8);
    EXPECT_EQ(cft.dynamic_smem_bytes, dynamicBudget);
    EXPECT_LT(general.num_warps_per_group, cft.num_warps_per_group);
}

TEST(LlKernelSelection, CftCombineJitSourceUsesDedicatedTransport) {
    const auto source = ll_combine_jit_source(false, "", 7168, 8,
        NCCL_EP_LAYOUT_RANK_MAJOR, true, ncclBfloat16, LlCombineKernel::kCftRm, ncclFloat32, 256, 1, 0, 0, 0, false);
    EXPECT_NE(source.find("device/ll/ll_combine_cft_lsa.cuh"), std::string::npos);
    EXPECT_NE(source.find("combine_kernel_impl_cft_rm_lsa<"), std::string::npos);
    EXPECT_NE(source.find("float, true>(p)"), std::string::npos);
    const auto ready = ll_combine_jit_source(false, "", 7168, 8,
        NCCL_EP_LAYOUT_RANK_MAJOR, true, ncclBfloat16, LlCombineKernel::kCftRmReady,
        ncclFloat32, 256, 1, 0, 0, 0, false);
    EXPECT_NE(ready.find("float, false>(p)"), std::string::npos);
    EXPECT_NE(source, ready); // Disk-cache programs distinguish arrival protocols.
    EXPECT_TRUE(ll_combine_uses_lsa_smem_layout(LlCombineKernel::kCftRmReady));
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::kCftRmReady, false, false, true),
        LlCombineKernel::kCftRmReady);
    for (auto request : {LlCombineKernel::kNone, LlCombineKernel::k2SidedLsa,
             LlCombineKernel::k1SidedLsa, LlCombineKernel::k2SidedLamportLsa}) {
        EXPECT_EQ(ll_combine_select_kernel(request, false, false, true), LlCombineKernel::kDefault);
    }
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::kNone, true, true, true), LlCombineKernel::kAutoLsa);
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::k2SidedLsa, true, false, true), LlCombineKernel::k2SidedLsa);
    EXPECT_EQ(ll_combine_select_kernel(LlCombineKernel::kDefault, false, false, true),
        LlCombineKernel::kDefault);
    EXPECT_EQ(source.find("combine_kernel_impl_2sided_lsa<"), std::string::npos);
}

TEST(LlKernelSelection, CombineRejectsOversizedUnquantizedRowsBeforeSelection) {
    const struct { ncclDataType_t dtype; int hidden; } rows[] = {
        {ncclBfloat16, 1536}, {ncclBfloat16, 2048}, {ncclFloat32, 1024},
    };
    for (bool cft : {false, true}) {
        for (auto request : {LlCombineKernel::kNone, LlCombineKernel::kDefault,
                 LlCombineKernel::k2SidedLsa, LlCombineKernel::kCftRm}) {
            for (const auto& row : rows) {
                auto params = cftCombineParams();
                params.cftEnabled = cft;
                params.enforced = request;
                params.tokenDtype = row.dtype;
                params.hidden = row.hidden;
                int resolved = -1;
                params.resolvedKernelOut = &resolved;
                EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
                EXPECT_EQ(resolved, -1);
            }
        }
    }
}

TEST(LlKernelSelection, CftCombineNvfp4FallbackUsesWireBudget) {
    // Pin the unpadded payload so a change to the sizing helper cannot move the test boundary.
    const struct { int hidden; int payloadBytes; } rows[] = {{1024, 580}, {2048, 1156}};
    for (bool cft : {false, true}) {
        for (const auto& row : rows) {
            SCOPED_TRACE(row.hidden);
            for (int delta : {-1, 0, 12}) {
                SCOPED_TRACE(delta);
                auto params = cftCombineParams();
                params.cftEnabled = cft;
                params.hidden = row.hidden;
                params.quantizationRecipe = NCCL_EP_COMB_QUANT_NVFP4;
                params.maxTokenBytes = row.payloadBytes + delta;
                ASSERT_LT(params.maxTokenBytes, static_cast<size_t>(row.hidden) * sizeof(uint16_t));
                int resolved = -1;
                params.resolvedKernelOut = &resolved;
                EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
                // Valid budgets reach selection; missing workspace prevents launch.
                const int expected = delta < 0 ? -1 : static_cast<int>(LlCombineKernel::kDefault);
                EXPECT_EQ(resolved, expected);
            }
        }
    }
}

TEST(LlKernelSelection, CftCombineRequiresEnabledGroupAndStorage) {
    auto params = cftCombineParams();
    int resolved = -1;
    params.resolvedKernelOut = &resolved;
    params.lsaMode = NcclEpDispatchLsaMode::kUniversal;
    // A missing workspace also lets us assert the positive selection without launching.
    EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
    EXPECT_EQ(resolved, static_cast<int>(LlCombineKernel::kCftRm));

    void* const inbox = params.cft.recvBase;
    params.cft.recvBase = nullptr;
    resolved = -1;
    EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
    EXPECT_EQ(resolved, static_cast<int>(LlCombineKernel::kDefault));

    params.cftEnabled = false;
    params.cft.recvBase = inbox;
    resolved = -1;
    EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
    EXPECT_EQ(resolved, static_cast<int>(LlCombineKernel::kDefault));
}

TEST(LlKernelSelection, CftCombineFallsBackForPackedRankMajorRecords) {
    auto params = cftCombineParams();
    // Both flat and compact rank-major handles use this flag in call_combine.
    params.llFlat = true;
    int resolved = -1;
    params.resolvedKernelOut = &resolved;
    // The missing workspace prevents a launch after selection.
    EXPECT_EQ(call_combine(params, nullptr, false), ncclInvalidArgument);
    EXPECT_EQ(resolved, static_cast<int>(LlCombineKernel::kDefault));
}

TEST(LlKernelSelection, CftReturnRowsCacheIdentity) {
    cft_return_rows_state_t state{7, 257, 0};
    EXPECT_TRUE(cft_return_rows_valid(&state, 7, 257));
    EXPECT_FALSE(cft_return_rows_valid(&state, 8, 257));
    EXPECT_FALSE(cft_return_rows_valid(&state, 7, 256));
    EXPECT_FALSE(cft_return_rows_valid(nullptr, 7, 257));
    state.owner = 0;
    EXPECT_FALSE(cft_return_rows_valid(&state, 0, 257));
    state = {7, 0, 0};
    EXPECT_TRUE(cft_return_rows_valid(&state, 7, 0));
}

TEST(LlKernelSelection, CftCombineGroupRankBound) {
    EXPECT_FALSE(ll_cft_combine_rank_count_supported(0));
    EXPECT_TRUE(ll_cft_combine_rank_count_supported(1));
    EXPECT_TRUE(ll_cft_combine_rank_count_supported(512));
    EXPECT_FALSE(ll_cft_combine_rank_count_supported(513));
}
