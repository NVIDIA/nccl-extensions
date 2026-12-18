/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Unit tests for ncclEpCreateHandle output layout and combine round-trip:
 *   NCCL_EP_LAYOUT_RANK_MAJOR    — tokens grouped by source GPU rank
 *   NCCL_EP_LAYOUT_EXPERT_MAJOR — tokens grouped by local expert
 *
 * Tests (OutputLayoutTest fixture — top-k=1, each token targets one expert):
 *   FlatLayout           — dispatch output slot order (rank-major)
 *   ExpertMajorLayout        — dispatch output slot order (expert-major)
 *   ExpertMajorWithAlignment — dispatch output with per-expert zone alignment
 *   CombineFlat          — dispatch + identity expert + combine recovers original values (rank-major)
 *   CombineExpertMajor       — dispatch + identity expert + combine recovers original values (expert-major)
 *   DispatchMeta             — expert_token_counts_padded and expert_token_offsets
 *   EagerRecvSizeFromLayoutInfo — query-then-allocate through the public recv_total_counter
 *                              readback only (FLAT and EM, EM also with alignment padding past the
 *                              raw recv budget)
 *   FusedDispatchRecvTotalEM — fused count mode: recv_total_counter + per-expert counts/offsets
 *                              and dispatched slot content (count-mode only)
 *
 * Tests (TopK2MixedRoutingTest fixture — top-k=2, mixed same-rank and cross-rank routing):
 *   FlatLayout              — correct recv counts and no duplication for same-rank pairs
 *   ExpertMajorNoAlign          — E1 duplicated from E0 for same-rank pairs; both zones distinct for cross-rank
 *   ExpertMajorAlignZeroPadding — E1 duplicated+padded for same-rank pairs; E1 filled for cross-rank
 *   ExpertMajorDupTokens        — slot-by-slot equality of E0/E1 zones for same-rank pairs (expanded em_s2d entries)
 *
 * Tests (LlFlatFixture, an LL group: NCCL_EP_LAYOUT_FLAT and compact rank-major, per dispatch kernel and placement):
 *   DispatchCombine      : live rows [0, N), contiguous per source; recv_total_counter; -1 tail; combine round trip
 *   FullBlocksAndNoRows  : every block full on one rank, no row on the others
 *   MaskedSource         : a masked source contributes no rows
 *   SelfMaskedRank       : a rank masked on itself only still receives its peers compact
 *   LateSource           : a source that never arrives: the others time out and keep their rows compact
 *   DispatchAfterResize  : an elastic group shrinks after one dispatch and dispatches again
 *   Rejects*             : output window, zero_copy=ON group, bad counter or shape, scale output shapes,
 *                          1-sided combine, AFD group
 *
 * Setup: 4 ranks (LSA team size must be a multiple of 4), 8 experts total
 *        (experts_per_rank = 2).
 *   Rank 0 hosts E0 (local 0), E1 (local 1)
 *   Rank 1 hosts E2 (local 0), E3 (local 1)
 *   Rank 2 hosts E4 (local 0), E5 (local 1)
 *   Rank 3 hosts E6 (local 0), E7 (local 1)
 *
 * Token values: rank r, local token i → value = r*kNumTokens + i + 1
 *
 * OutputLayoutTest routing (top-k=1): expert_for_token(i) = (g_rank * kNumTokens + i) % kNumExperts
 *   → experts 0-3 receive tokens from ranks 0,2; experts 4-7 from ranks 1,3.
 *   Each local expert receives exactly 2 tokens (from 2 different source ranks).
 *
 *   Rank 0: T0=1, T1=2, T2=3, T3=4    routing: T0→E0, T1→E1, T2→E2, T3→E3
 *   Rank 1: T0=5, T1=6, T2=7, T3=8    routing: T0→E4, T1→E5, T2→E6, T3→E7
 *   Rank 2: T0=9, T1=10, T2=11, T3=12 routing: T0→E0, T1→E1, T2→E2, T3→E3
 *   Rank 3: T0=13,T1=14, T2=15, T3=16 routing: T0→E4, T1→E5, T2→E6, T3→E7
 *
 *   Rank 0 dispatch output (hosts E0,E1 ← ranks 0,2):
 *     rank-major:     slots [0,1]={1,2}   slots [2,3]={9,10}
 *     Expert-major:  slots [0,1]={1,9}   slots [2,3]={2,10}
 *     +alignment=4:  slots [0..3]={1,9,pad,pad}  slots [4..7]={2,10,pad,pad}
 *
 * TopK2MixedRoutingTest routing (top-k=2, fixed for all source ranks):
 *   T0 → E0 (rank 0) AND E1 (rank 0)  ← same-rank pair: both local experts of rank 0
 *   T1 → E2 (rank 1) AND E3 (rank 1)  ← same-rank pair: both local experts of rank 1
 *   T2 → E4 (rank 2) AND E6 (rank 3)  ← cross-rank pair: one expert on each of ranks 2,3
 *   T3 → E5 (rank 2) AND E7 (rank 3)  ← cross-rank pair: one expert on each of ranks 2,3
 *
 *   All 4 source ranks send T_i identically.
 *   Ranks 0,1 receive 4 tokens (T_{g_rank} from each source, rank-major only).
 *   Ranks 2,3 receive 8 tokens (T2 and T3 from each source, one token per local expert).
 *
 *   Same-rank pair behavior (ranks 0,1) — rank 0 shown:
 *     rank-major:             slots [0..3] = {1,5,9,13}  (no slot duplication; 4 recv)
 *     Expert-major no-align: E0 zone [0..3] = {1,5,9,13}, E1 zone [4..7] = {1,5,9,13} (2 entries per token in em_s2d; 8 recv)
 *     Expert-major align=4:  E0 zone [0..3] = {1,5,9,13}, E1 zone [4..7] = {1,5,9,13} (2 entries per token in em_s2d; 8 recv)
 *
 *   Cross-rank pair behavior (ranks 2,3) — rank 2 shown (E4=local-E0, E5=local-E1):
 *     rank-major:             slots [0..7] = {3,4,7,8,11,12,15,16} (T2 and T3, grouped by source)
 *     Expert-major no-align: E0 zone = {3,7,11,15} (T2→E4), E1 zone = {4,8,12,16} (T3→E5)
 *     Expert-major align=4:  same zones, each padded to 4 (already exactly 4 tokens)
 *
 * Build:  make -C contrib/nccl_ep/tests [BUILDDIR=...]
 * Run:    bash contrib/nccl_ep/tests/run_tests.sh 4
 */

#include "test_common.h"
#include "../nccl_ep_test_internal.h"
#include "../nccl_ep_cft.h"
#include "device/jit/ll_combine_jit.cuh"
#include "device/jit/ll_dispatch_jit.cuh"
#include <algorithm>
#include <climits>
#include <memory>
#include <set>
#include <string>
#include <thread>

static float bf16_val(nv_bfloat16 v) {
    return __bfloat162float(v);
}

// Values (r * kNumTokens + i + 1) this rank receives under the OutputLayoutTest routing, in
// source-rank order: for local expert e, or for every local expert when e < 0.
static std::vector<float> expected_recv_values(int e = -1) {
    const int E_local = kNumExperts / g_nranks;
    std::vector<float> v;
    for (int r = 0; r < g_nranks; ++r) {
        for (int i = 0; i < kNumTokens; ++i) {
            const int expert = (r * kNumTokens + i) % kNumExperts;
            if (e < 0 ? expert / E_local == g_rank : expert == g_rank * E_local + e) {
                v.push_back(static_cast<float>(r * kNumTokens + i + 1));
            }
        }
    }
    return v;
}

// ── Test fixture ──────────────────────────────────────────────────────────────

class OutputLayoutTest : public EpTestBase {
protected:
    // All ranks run dispatch then combine (identity expert: dispatch output → combine input).
    // With topk=1 weight=1.0 and identity expert, combine output[i] == original token value.
    // Returns per-token first-hidden-element for the kNumTokens combined output tokens.
    std::vector<float> run_dispatch_combine(ncclEpHandle_t handle, bool expert_major) {
        std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
        for (int i = 0; i < kNumTokens; ++i) {
            float v = static_cast<float>(g_rank * kNumTokens + i + 1);
            for (int hh = 0; hh < kHidden; ++hh) {
                h_tok[i * kHidden + hh] = __float2bfloat16(v);
            }
        }

        nv_bfloat16 *d_tok, *d_recv, *d_out;
        float* d_weights;
        float* d_recv_w;
        int64_t* d_recv_idx;
        EXPECT_EQ(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv, kMaxRecvSlots * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_out, kNumTokens * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_weights, kNumTokens * kTopK * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv_w, kMaxRecvSlots * kTopK * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv_idx, kMaxRecvSlots * kTopK * sizeof(int64_t)), cudaSuccess);
        EXPECT_EQ(cudaMemset(d_recv, 0, kMaxRecvSlots * kHidden * sizeof(nv_bfloat16)), cudaSuccess);

        std::vector<float> h_w(kNumTokens * kTopK, 1.0f);
        EXPECT_EQ(
            cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
        EXPECT_EQ(
            cudaMemcpy(d_weights, h_w.data(), kNumTokens * kTopK * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);

        ncclEpTensor_t *t_tok, *t_recv, *t_out, *t_w, *t_recv_w, *t_recv_idx;
        EXPECT_EQ(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden), ncclSuccess);
        EXPECT_EQ(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, kMaxRecvSlots, kHidden), ncclSuccess);
        EXPECT_EQ(epTensorCreate(&t_out, 2, ncclBfloat16, d_out, kNumTokens, kHidden), ncclSuccess);
        EXPECT_EQ(epTensorCreate(&t_w, 2, ncclFloat32, d_weights, kNumTokens, kTopK), ncclSuccess);
        // EM: recv_topk_weights is 1D [N]; FLAT: 2D [N, top_k] paired with recv_topk_idx.
        if (expert_major) {
            EXPECT_EQ(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, kMaxRecvSlots), ncclSuccess);
            t_recv_idx = nullptr;
        } else {
            EXPECT_EQ(epTensorCreate(&t_recv_w, 2, ncclFloat32, d_recv_w, kMaxRecvSlots, kTopK), ncclSuccess);
            EXPECT_EQ(epTensorCreate(&t_recv_idx, 2, ncclInt64, d_recv_idx, kMaxRecvSlots, kTopK), ncclSuccess);
        }

        ncclEpDispatchInputs_t d_in_s = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out_s = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in_s.tokens = t_tok;
        d_in_s.topk_weights = t_w;
        d_out_s.tokens = t_recv;
        d_out_s.topk_weights = t_recv_w;
        if (!expert_major) d_out_s.topk_idx = t_recv_idx;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(handle, &d_in_s, &d_out_s, nullptr, &dcfg, g_stream), ncclSuccess);
        EXPECT_EQ(ncclEpComplete(handle, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        ncclEpCombineInputs_t c_in_s = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t c_out_s = NCCL_EP_COMBINE_OUTPUTS_INIT;
        c_in_s.tokens = t_recv;
        c_out_s.tokens = t_out;
        EXPECT_EQ(ncclEpCombine(handle, &c_in_s, &c_out_s, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        std::vector<nv_bfloat16> h_out(kNumTokens * kHidden);
        EXPECT_EQ(
            cudaMemcpy(h_out.data(), d_out, kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);

        ncclEpTensorDestroy(t_tok);
        ncclEpTensorDestroy(t_recv);
        ncclEpTensorDestroy(t_out);
        ncclEpTensorDestroy(t_w);
        ncclEpTensorDestroy(t_recv_w);
        if (t_recv_idx) ncclEpTensorDestroy(t_recv_idx);
        cudaFree(d_tok);
        cudaFree(d_recv);
        cudaFree(d_out);
        cudaFree(d_weights);
        cudaFree(d_recv_w);
        cudaFree(d_recv_idx);

        std::vector<float> vals(kNumTokens);
        for (int i = 0; i < kNumTokens; ++i) vals[i] = bf16_val(h_out[i * kHidden]);
        return vals;
    }

    // All ranks run dispatch; returns per-slot first-hidden-element value for this rank.
    // Pass dispatch_layout to wire per-expert counts / recv_total_counter at dispatch time;
    // nullptr leaves layout_info unset.
    std::vector<float> run_dispatch(ncclEpHandle_t handle, int num_recv, bool expert_major,
                                    const ncclEpLayoutInfo_t* dispatch_layout = nullptr) {
        std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
        for (int i = 0; i < kNumTokens; ++i) {
            float v = static_cast<float>(g_rank * kNumTokens + i + 1);
            for (int hh = 0; hh < kHidden; ++hh) {
                h_tok[i * kHidden + hh] = __float2bfloat16(v);
            }
        }

        nv_bfloat16 *d_tok, *d_recv;
        float* d_weights;
        float* d_recv_w;
        int64_t* d_recv_idx;
        EXPECT_EQ(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv, kMaxRecvSlots * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMemset(d_recv, 0, kMaxRecvSlots * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_weights, kNumTokens * kTopK * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv_w, kMaxRecvSlots * kTopK * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv_idx, kMaxRecvSlots * kTopK * sizeof(int64_t)), cudaSuccess);

        std::vector<float> h_w(kNumTokens * kTopK, 1.0f);
        EXPECT_EQ(
            cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
        EXPECT_EQ(
            cudaMemcpy(d_weights, h_w.data(), kNumTokens * kTopK * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);

        ncclEpTensor_t *t_tok, *t_recv, *t_w, *t_recv_w, *t_recv_idx;
        EXPECT_EQ(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden), ncclSuccess);
        EXPECT_EQ(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, kMaxRecvSlots, kHidden), ncclSuccess);
        EXPECT_EQ(epTensorCreate(&t_w, 2, ncclFloat32, d_weights, kNumTokens, kTopK), ncclSuccess);
        if (expert_major) {
            EXPECT_EQ(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, kMaxRecvSlots), ncclSuccess);
            t_recv_idx = nullptr;
        } else {
            EXPECT_EQ(epTensorCreate(&t_recv_w, 2, ncclFloat32, d_recv_w, kMaxRecvSlots, kTopK), ncclSuccess);
            EXPECT_EQ(epTensorCreate(&t_recv_idx, 2, ncclInt64, d_recv_idx, kMaxRecvSlots, kTopK), ncclSuccess);
        }

        ncclEpDispatchInputs_t d_in_s = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out_s = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in_s.tokens = t_tok;
        d_in_s.topk_weights = t_w;
        d_out_s.tokens = t_recv;
        d_out_s.topk_weights = t_recv_w;
        if (!expert_major) d_out_s.topk_idx = t_recv_idx;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(handle, &d_in_s, &d_out_s, dispatch_layout, &dcfg, g_stream), ncclSuccess);
        EXPECT_EQ(ncclEpComplete(handle, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        std::vector<nv_bfloat16> h_recv(num_recv * kHidden);
        EXPECT_EQ(
            cudaMemcpy(h_recv.data(), d_recv, num_recv * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);

        ncclEpTensorDestroy(t_tok);
        ncclEpTensorDestroy(t_recv);
        ncclEpTensorDestroy(t_w);
        ncclEpTensorDestroy(t_recv_w);
        if (t_recv_idx) ncclEpTensorDestroy(t_recv_idx);
        cudaFree(d_tok);
        cudaFree(d_recv);
        cudaFree(d_weights);
        cudaFree(d_recv_w);
        cudaFree(d_recv_idx);

        std::vector<float> vals(num_recv);
        for (int s = 0; s < num_recv; ++s) vals[s] = bf16_val(h_recv[s * kHidden]);
        return vals;
    }
};

// ── Test: rank-major layout ────────────────────────────────────────────────────

TEST_F(OutputLayoutTest, FlatLayout) {
    ncclEpHandle_t h = make_handle(nullptr);
    ASSERT_NE(h, nullptr);

    // Each rank sends 2 tokens to this rank's experts (1 per expert × 2 experts).
    // Total received = 2 ranks × 2 tokens = 4.
    // Fused count mode publishes the FLAT recv count inside dispatch, so it is only readable
    // afterwards; scan and unfused count wire it at UpdateHandle time. The routing is fixed, so
    // under fused count dispatch into the known 4 slots and check the published count after.
    unsigned int num_recv = 4;
    if (!ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
        EXPECT_EQ(num_recv, 4u);
    }

    auto slots = run_dispatch(h, static_cast<int>(num_recv), /*expert_major=*/false);
    if (ht_count_fused_active(h)) {
        unsigned int published = 0;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &published));
        EXPECT_EQ(published, 4u) << "FLAT recv count published by fused dispatch";
    }

    // rank-major: tokens grouped by contributing rank, lower-numbered rank first.
    EXPECT_EQ(slots, expected_recv_values());
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: expert-major layout (no alignment) ──────────────────────────────────

TEST_F(OutputLayoutTest, ExpertMajorLayout) {
    ncclEpHandle_t h = make_handle_em(nullptr);
    ASSERT_NE(h, nullptr);
    if (ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        GTEST_SKIP() << "fused metadata publishes the EM recv count during dispatch";
    }

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(num_recv, 4u);

    auto slots = run_dispatch(h, static_cast<int>(num_recv), /*expert_major=*/true);

    // Expert-major: local expert 0 tokens first, then local expert 1 tokens, and so on.
    size_t zone_start = 0;
    for (int e = 0; e < kNumExperts / g_nranks; ++e) {
        const auto want = expected_recv_values(e);
        std::set<float> got(slots.begin() + zone_start, slots.begin() + zone_start + want.size());
        EXPECT_EQ(got, std::set<float>(want.begin(), want.end())) << "rank " << g_rank << " local expert " << e;
        zone_start += want.size();
    }
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: expert-major + alignment ───────────────────────────────────────────

TEST_F(OutputLayoutTest, ExpertMajorWithAlignment) {
    constexpr size_t kAlign = 4;  // each expert zone padded to 4 tokens

    ncclEpHandleConfig_t cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    cfg.dispatch_output_per_expert_alignment = kAlign;

    ncclEpHandle_t h = make_handle_em(&cfg);
    ASSERT_NE(h, nullptr);
    if (ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        GTEST_SKIP() << "fused metadata publishes the EM recv count during dispatch";
    }

    // GetNumRecvTokens must return the padded total: each local expert's tokens padded to 4.
    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(num_recv, kNumExperts / g_nranks * static_cast<unsigned>(kAlign)) << "Padded total: local experts × 4";

    auto slots = run_dispatch(h, static_cast<int>(num_recv), /*expert_major=*/true);

    // Local expert e zone = slots [e * 4, e * 4 + 3]
    for (int e = 0; e < kNumExperts / g_nranks; ++e) {
        std::set<float> zone;
        for (size_t s = e * kAlign; s < (e + 1) * kAlign; ++s)
            if (slots[s] != 0.f) zone.insert(slots[s]);
        const auto want = expected_recv_values(e);
        EXPECT_EQ(zone, std::set<float>(want.begin(), want.end())) << "rank " << g_rank << " local expert " << e;
    }
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: combine round-trip (rank-major) ─────────────────────────────────────
// dispatch + identity expert + combine must recover the original token values.

TEST_F(OutputLayoutTest, CombineFlat) {
    ncclEpHandle_t h = make_handle(nullptr);
    ASSERT_NE(h, nullptr);

    // Fused count mode publishes the recv count inside dispatch (see RankMajorLayout).
    if (!ht_count_fused_active(h)) {
        unsigned int num_recv = 0;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
        EXPECT_EQ(num_recv, 4u);
    }

    auto combined = run_dispatch_combine(h, /*expert_major=*/false);
    unsigned int published = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &published));
    EXPECT_EQ(published, 4u) << "FLAT recv count after dispatch";

    for (int i = 0; i < kNumTokens; ++i) {
        float expected = static_cast<float>(g_rank * kNumTokens + i + 1);
        EXPECT_NEAR(combined[i], expected, 0.5f) << "rank " << g_rank << " token " << i;
    }
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: combine round-trip (expert-major, no alignment) ─────────────────────
// Expert-major changes dispatch output slot order; combine uses the remapped
// S2D to route expert outputs back correctly — result identical to rank-major.

TEST_F(OutputLayoutTest, CombineExpertMajor) {
    ncclEpHandle_t h = make_handle_em(nullptr);
    ASSERT_NE(h, nullptr);
    if (ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        GTEST_SKIP() << "fused metadata publishes the EM recv count during dispatch";
    }

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(num_recv, 4u);

    auto combined = run_dispatch_combine(h, /*expert_major=*/true);

    for (int i = 0; i < kNumTokens; ++i) {
        float expected = static_cast<float>(g_rank * kNumTokens + i + 1);
        EXPECT_NEAR(combined[i], expected, 0.5f) << "rank " << g_rank << " token " << i;
    }
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: dispatch meta — offsets and padded counts ───────────────────────────

TEST_F(OutputLayoutTest, DispatchMeta) {
    // Providing layout_info takes the unfused path, which writes per-expert counts and
    // offsets at UpdateHandle in both count and scan mode.
    constexpr size_t kAlign = 4;
    const int E_local = kNumExperts / g_nranks;  // local experts per rank = 2

    ncclEpHandleConfig_t cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    cfg.dispatch_output_per_expert_alignment = kAlign;

    int64_t *d_off, *d_cnt;
    CUDA_ASSERT(cudaMalloc(&d_off, E_local * sizeof(int64_t)));
    CUDA_ASSERT(cudaMalloc(&d_cnt, E_local * sizeof(int64_t)));

    ncclEpTensor_t *t_off, *t_cnt;
    NCCL_ASSERT(epTensorCreate(&t_off, 1, ncclInt64, d_off, E_local));
    NCCL_ASSERT(epTensorCreate(&t_cnt, 1, ncclInt64, d_cnt, E_local));

    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    layout.expert_counters = t_cnt;
    layout.expert_offsets = t_off;
    ncclEpHandle_t h = make_handle_em(&cfg, &layout);
    ASSERT_NE(h, nullptr);

    std::vector<int64_t> h_off(E_local), h_cnt(E_local);
    CUDA_ASSERT(cudaMemcpy(h_off.data(), d_off, E_local * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(h_cnt.data(), d_cnt, E_local * sizeof(int64_t), cudaMemcpyDeviceToHost));

    // Each local expert receives one token from half of the ranks, padded to 4.
    for (int e = 0; e < E_local; ++e) {
        EXPECT_EQ(h_cnt[e], static_cast<int64_t>(kAlign)) << "local E" << e << ": tokens padded to 4";
        EXPECT_EQ(h_off[e], e * static_cast<int64_t>(kAlign)) << "local E" << e << " starts at slot " << e * kAlign;
    }

    ncclEpTensorDestroy(t_off);
    ncclEpTensorDestroy(t_cnt);
    cudaFree(d_off);
    cudaFree(d_cnt);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: RECV_TOTAL_COUNTER_DEVICE — scalar padded total recv tokens ────────
// EM: padded total = num_local_experts * align; must equal getNumRecvTokens.

TEST_F(OutputLayoutTest, TotalCounterDeviceEM) {
    // Providing layout_info takes the unfused path, which writes the padded recv total
    // at UpdateHandle in both count and scan mode.
    constexpr size_t kAlign = 4;
    const int E_local = kNumExperts / g_nranks;

    ncclEpHandleConfig_t cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    cfg.dispatch_output_per_expert_alignment = kAlign;

    int64_t* d_total;
    CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int64_t)));
    CUDA_ASSERT(cudaMemset(d_total, 0, sizeof(int64_t)));

    // EM requires expert_counters (per validation); pair total counter with it.
    int64_t* d_cnt;
    CUDA_ASSERT(cudaMalloc(&d_cnt, E_local * sizeof(int64_t)));

    ncclEpTensor_t *t_total, *t_cnt;
    NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt64, d_total, 1));
    NCCL_ASSERT(epTensorCreate(&t_cnt, 1, ncclInt64, d_cnt, E_local));

    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    layout.recv_total_counter = t_total;
    layout.expert_counters = t_cnt;
    ncclEpHandle_t h = make_handle_em(&cfg, &layout);
    ASSERT_NE(h, nullptr);

    int64_t h_total = 0;
    CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(int64_t), cudaMemcpyDeviceToHost));

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(static_cast<unsigned int>(h_total), num_recv)
        << "RECV_TOTAL_COUNTER_DEVICE must match getNumRecvTokens (EM padded)";
    EXPECT_EQ(h_total, static_cast<int64_t>(E_local) * static_cast<int64_t>(kAlign))
        << "EM padded total = num_local_experts * align";

    ncclEpTensorDestroy(t_total);
    ncclEpTensorDestroy(t_cnt);
    cudaFree(d_total);
    cudaFree(d_cnt);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// FLAT: unpadded total = sum of per-expert recv counts (kNumTokens for our routing).
TEST_F(OutputLayoutTest, TotalCounterDeviceFLAT) {
    int32_t* d_total;
    CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_total, 0, sizeof(int32_t)));

    ncclEpTensor_t* t_total;
    NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt32, d_total, 1));

    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    layout.recv_total_counter = t_total;
    ncclEpHandle_t h = make_handle(nullptr, &layout);
    ASSERT_NE(h, nullptr);

    int32_t h_total = 0;
    CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(int32_t), cudaMemcpyDeviceToHost));

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(static_cast<unsigned int>(h_total), num_recv)
        << "FLAT RECV_TOTAL_COUNTER_DEVICE must match getNumRecvTokens (unpadded)";
    EXPECT_EQ(h_total, 4) << "FLAT total: 2 ranks × 2 tokens per local expert × no padding = 4";

    ncclEpTensorDestroy(t_total);
    cudaFree(d_total);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// FLAT: expert_counters alone (no recv_total_counter) must still be written at handle time.
// Count mode routes the Flat caller tensor separately from EM's, so it has to select the
// unfused exchange on its own; a poison fill catches the tensor being left untouched.
TEST_F(OutputLayoutTest, ExpertCountersDeviceFLAT) {
    if (ht_pull_push_active()) {
        GTEST_SKIP() << "FLAT expert counters apply only to the count/scan paths";
    }
    const int E_local = kNumExperts / g_nranks;  // 2
    int32_t* d_cnt;
    CUDA_ASSERT(cudaMalloc(&d_cnt, E_local * sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_cnt, 0xA5, E_local * sizeof(int32_t)));

    ncclEpTensor_t* t_cnt;
    NCCL_ASSERT(epTensorCreate(&t_cnt, 1, ncclInt32, d_cnt, E_local));

    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    layout.expert_counters = t_cnt;
    ncclEpHandle_t h = make_handle(nullptr, &layout);
    ASSERT_NE(h, nullptr);
    CUDA_ASSERT(cudaDeviceSynchronize());

    std::vector<int32_t> h_cnt(E_local);
    CUDA_ASSERT(cudaMemcpy(h_cnt.data(), d_cnt, E_local * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int e = 0; e < E_local; ++e) {
        EXPECT_EQ(h_cnt[e], static_cast<int32_t>(expected_recv_values(e).size()))
            << "FLAT expert_counters[" << e << "]: 1 token per contributing rank";
    }

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(num_recv, 4u) << "expert_counters selects the unfused exchange, so the count is valid here";

    ncclEpTensorDestroy(t_cnt);
    cudaFree(d_cnt);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: fused count-mode dispatch writes recv_total_counter + per-expert counts ──
TEST_F(OutputLayoutTest, FusedDispatchRecvTotalEM) {
    // The fused dispatch layout is published only by count mode; scan, nvlink/local-dup, and
    // pull-push wire the recv layout elsewhere, so this test applies to count mode only.
    if (ht_ag_scan_mode_active() ||
        ht_em_nvlink_dup_active() ||
        ht_em_local_dup_active() ||
        ht_pull_push_active()) {
        GTEST_SKIP() << "fused dispatch layout applies only in count mode";
    }
    constexpr size_t kAlign = 4;
    const int E_local = kNumExperts / g_nranks;  // 2

    ncclEpHandleConfig_t cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    cfg.dispatch_output_per_expert_alignment = kAlign;
    // No layout_info at UpdateHandle keeps the fused meta path (the dispatch publishes the layout).
    ncclEpHandle_t h = make_handle_em(&cfg);
    ASSERT_NE(h, nullptr);

    int64_t *d_total, *d_cnt, *d_off;
    CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int64_t)));
    CUDA_ASSERT(cudaMalloc(&d_cnt, E_local * sizeof(int64_t)));
    CUDA_ASSERT(cudaMalloc(&d_off, E_local * sizeof(int64_t)));
    CUDA_ASSERT(cudaMemset(d_total, 0, sizeof(int64_t)));
    CUDA_ASSERT(cudaMemset(d_cnt, 0, E_local * sizeof(int64_t)));
    CUDA_ASSERT(cudaMemset(d_off, 0, E_local * sizeof(int64_t)));

    ncclEpTensor_t *t_total, *t_cnt, *t_off;
    NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt64, d_total, 1));
    NCCL_ASSERT(epTensorCreate(&t_cnt, 1, ncclInt64, d_cnt, E_local));
    NCCL_ASSERT(epTensorCreate(&t_off, 1, ncclInt64, d_off, E_local));

    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    layout.recv_total_counter = t_total;
    layout.expert_counters = t_cnt;
    layout.expert_offsets = t_off;

    // Each local expert receives 2 tokens (1 per contributing rank), padded to kAlign;
    // pre-drop padded total = num_local_experts * kAlign.
    const int expected_total = E_local * static_cast<int>(kAlign);
    auto slots = run_dispatch(h, expected_total, /*expert_major=*/true, &layout);

    // Slot content, not just counts/offsets: same routing/alignment as ExpertMajorWithAlignment
    // (local expert e zone = slots [e * 4, e * 4 + 3], zero entries are padding).
    for (int e = 0; e < kNumExperts / g_nranks; ++e) {
        std::set<float> zone;
        for (size_t s = e * kAlign; s < (e + 1) * kAlign; ++s)
            if (slots[s] != 0.f) zone.insert(slots[s]);
        const auto want = expected_recv_values(e);
        EXPECT_EQ(zone, std::set<float>(want.begin(), want.end())) << "rank " << g_rank << " local expert " << e;
    }

    int64_t h_total = 0;
    std::vector<int64_t> h_cnt(E_local), h_off(E_local);
    CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(h_cnt.data(), d_cnt, E_local * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(h_off.data(), d_off, E_local * sizeof(int64_t), cudaMemcpyDeviceToHost));

    EXPECT_EQ(h_total, static_cast<int64_t>(expected_total))
        << "fused dispatch must write the pre-drop padded recv total";
    // Offsets are the running prefix of the padded per-expert counts (fused publish).
    int64_t sum = 0;
    for (int e = 0; e < E_local; ++e) {
        EXPECT_EQ(h_cnt[e], static_cast<int64_t>(kAlign))
            << "local expert " << e << " padded count";
        EXPECT_EQ(h_off[e], sum)
            << "local expert " << e << " offset must equal the padded prefix";
        sum += h_cnt[e];
    }
    EXPECT_EQ(sum, h_total)
        << "recv_total_counter must equal the sum of padded per-expert counts";

    ncclEpTensorDestroy(t_total);
    ncclEpTensorDestroy(t_cnt);
    ncclEpTensorDestroy(t_off);
    cudaFree(d_total);
    cudaFree(d_cnt);
    cudaFree(d_off);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// A standalone int32 recv_total_counter (no expert_counters/expert_offsets) at
// fused dispatch time must not be rejected against a wrongly-defaulted int64
// expectation -- caller_out_is_int64 must be inferred from recv_total_counter
// itself when it is the only optional output given.
TEST_F(OutputLayoutTest, FusedDispatchRecvTotalInt32Standalone) {
    if (ht_ag_scan_mode_active() ||
        ht_em_nvlink_dup_active() ||
        ht_em_local_dup_active() ||
        ht_pull_push_active()) {
        GTEST_SKIP() << "fused dispatch layout applies only in count mode";
    }
    ncclEpHandle_t h = make_handle_em(nullptr);
    ASSERT_NE(h, nullptr);

    int32_t* d_total;
    CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_total, 0, sizeof(int32_t)));
    ncclEpTensor_t* t_total;
    NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt32, d_total, 1));

    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    layout.recv_total_counter = t_total;

    // Count mode defers the EM recv count to post-dispatch (see ExpertMajorLayout), so use the
    // fixture's known no-alignment total: 2 local experts x 2 tokens each = 4 (same as
    // ExpertMajorLayout's num_recv).
    constexpr int kExpectedTotal = 4;
    run_dispatch(h, kExpectedTotal, /*expert_major=*/true, &layout);

    int32_t h_total = 0;
    CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_total, kExpectedTotal)
        << "standalone int32 recv_total_counter must be written, not rejected";

    ncclEpTensorDestroy(t_total);
    cudaFree(d_total);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// Eager mode (max_recv_tokens_per_rank = NCCL_EP_AUTO): dispatch succeeds with
// recv buffers sized to the actual recv count for both FLAT and EM layouts, and
// rejects undersized recv buffers before any kernel writes caller memory.

TEST_F(OutputLayoutTest, EagerRecvSize) {
    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank = NCCL_EP_AUTO;
    gcfg.num_channels = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank = NCCL_EP_AUTO; // eager mode
    gcfg.num_topk = kTopK;
    ncclEpGroup_t eager_group = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&eager_group, g_comm, &gcfg));

    auto run = [&](bool em, const ncclEpHandleConfig_t* hcfg) {
        ncclEpHandle_t h = nullptr;
        NCCL_ASSERT(ncclEpCreateHandle(
            &h,
            eager_group,
            em ? NCCL_EP_LAYOUT_EXPERT_MAJOR : NCCL_EP_LAYOUT_FLAT,
            em ? topk_idx_em_ : topk_idx_,
            nullptr,
            hcfg,
            g_stream));
        ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
        unsigned int num_recv = 0;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
        ASSERT_GT(num_recv, 1u);
        // Eager EM pull-push runs the unfused count exchange, not scan, unless scan is forced.
        if (em && ht_pull_push_active()) {
            EXPECT_EQ(ncclEpHandle_test_getMetadataMode(h),
                      ht_ag_scan_mode_active() ? NCCL_EP_TEST_META_SCAN : NCCL_EP_TEST_META_UNFUSED);
        }

        nv_bfloat16 *d_tok, *d_recv;
        float *d_weights, *d_recv_w;
        int64_t* d_recv_idx = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_recv, num_recv * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_weights, kNumTokens * kTopK * sizeof(float)));
        CUDA_ASSERT(cudaMalloc(&d_recv_w, num_recv * (em ? 1 : kTopK) * sizeof(float)));
        if (!em) CUDA_ASSERT(cudaMalloc(&d_recv_idx, num_recv * kTopK * sizeof(int64_t)));

        std::vector<float> h_w(kNumTokens * kTopK, 1.0f);
        CUDA_ASSERT(cudaMemcpy(d_weights, h_w.data(), kNumTokens * kTopK * sizeof(float), cudaMemcpyHostToDevice));

        ncclEpTensor_t *t_tok, *t_recv, *t_w, *t_recv_w, *t_recv_idx = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
        NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, num_recv, kHidden));
        NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_weights, kNumTokens, kTopK));
        if (em) {
            NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, num_recv));
        } else {
            NCCL_ASSERT(epTensorCreate(&t_recv_w, 2, ncclFloat32, d_recv_w, num_recv, kTopK));
            NCCL_ASSERT(epTensorCreate(&t_recv_idx, 2, ncclInt64, d_recv_idx, num_recv, kTopK));
        }

        ncclEpDispatchInputs_t d_in_s = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out_s = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in_s.tokens = t_tok;
        d_in_s.topk_weights = t_w;
        d_out_s.tokens = t_recv;
        d_out_s.topk_weights = t_recv_w;
        d_out_s.topk_idx = t_recv_idx;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(h, &d_in_s, &d_out_s, nullptr, &dcfg, g_stream), ncclSuccess);
        EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        // Undersized recv buffer: FLAT rejects on host before any kernel launch. The EM path is
        // sync-free (no per-dispatch D2H), so undersize is not host-rejected there.
        if (!em) {
            ncclEpTensor_t* t_recv_small = nullptr;
            NCCL_ASSERT(epTensorCreate(&t_recv_small, 2, ncclBfloat16, d_recv, num_recv - 1, kHidden));
            d_out_s.tokens = t_recv_small;
            EXPECT_EQ(ncclEpDispatch(h, &d_in_s, &d_out_s, nullptr, &dcfg, g_stream), ncclInvalidArgument);
            ncclEpTensorDestroy(t_recv_small);
        }

        ncclEpTensorDestroy(t_tok);
        ncclEpTensorDestroy(t_recv);
        ncclEpTensorDestroy(t_w);
        ncclEpTensorDestroy(t_recv_w);
        if (t_recv_idx) ncclEpTensorDestroy(t_recv_idx);
        cudaFree(d_tok);
        cudaFree(d_recv);
        cudaFree(d_weights);
        cudaFree(d_recv_w);
        if (d_recv_idx) cudaFree(d_recv_idx);
        NCCL_ASSERT(ncclEpHandleDestroy(h));
    };

    run(/*em=*/false, nullptr);
    run(/*em=*/true, nullptr);

    // EM zone padding: the queried recv total includes padding, so eager
    // sizing covers alignment (padded total fits the eager bound here).
    ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
    hcfg.dispatch_output_per_expert_alignment = 8;
    run(/*em=*/true, &hcfg);

    NCCL_ASSERT(ncclEpGroupDestroy(eager_group));
}

// Query-then-allocate through the public API only. EagerRecvSize above obtains the recv
// count from ncclEpHandle_test_getNumRecvTokens, which callers cannot reach; this exercises
// the sequence the docs actually describe: supply ncclEpLayoutInfo_t::recv_total_counter at
// handle time, read it back on the host, size the dispatch outputs to it, dispatch.
// Covers FLAT and EM -- for EM the counter reports the padded total.
TEST_F(OutputLayoutTest, EagerRecvSizeFromLayoutInfo) {
    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank = NCCL_EP_AUTO;
    gcfg.num_channels = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank = NCCL_EP_AUTO; // eager mode
    gcfg.num_topk = kTopK;
    ncclEpGroup_t eager_group = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&eager_group, g_comm, &gcfg));

    // The group's raw recv budget: nRanks * max_dispatch_tokens_per_rank * num_topk.
    const int raw_bound = g_nranks * kNumTokens * kTopK;
    const int E_local = kNumExperts / g_nranks;

    // Fixture routing: token i of rank r goes to expert (r * kNumTokens + i) % kNumExperts and carries payload
    // r * kNumTokens + i + 1. Per-expert routed counts and this rank's local experts' payloads follow from it.
    std::vector<size_t> routed(kNumExperts, 0);
    std::vector<std::set<float>> payloads(E_local);
    for (int r = 0; r < g_nranks; ++r) {
        for (int i = 0; i < kNumTokens; ++i) {
            const int e = (r * kNumTokens + i) % kNumExperts;
            ++routed[e];
            if (e / E_local == g_rank) {
                payloads[e % E_local].insert(static_cast<float>(r * kNumTokens + i + 1));
            }
        }
    }
    size_t max_routed = 0;
    for (const size_t n : routed) {
        max_routed = n > max_routed ? n : max_routed;
    }

    // Aligned EM runs (hcfg alignment > 1) also read back the per-expert counts and offsets, and check the
    // delivered zones: live rows then zero padding, every zone starting at its aligned offset.
    auto run = [&](bool em, const ncclEpHandleConfig_t* hcfg) {
        const size_t align = em && hcfg ? hcfg->dispatch_output_per_expert_alignment : 0;
        int32_t* d_total = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int32_t)));
        CUDA_ASSERT(cudaMemset(d_total, 0, sizeof(int32_t)));
        ncclEpTensor_t* t_total = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt32, d_total, 1));

        ncclEpLayoutInfo_t li = NCCL_EP_LAYOUT_INFO_INIT;
        li.recv_total_counter = t_total;
        // Counts then offsets share one buffer, set to -1 so a missing write (offset 0 included) is caught.
        int32_t* d_cnt_off = nullptr;
        ncclEpTensor_t *t_cnt = nullptr, *t_off = nullptr;
        if (align > 1) {
            CUDA_ASSERT(cudaMalloc(&d_cnt_off, 2 * E_local * sizeof(int32_t)));
            CUDA_ASSERT(cudaMemset(d_cnt_off, 0xff, 2 * E_local * sizeof(int32_t)));
            NCCL_ASSERT(epTensorCreate(&t_cnt, 1, ncclInt32, d_cnt_off, E_local));
            NCCL_ASSERT(epTensorCreate(&t_off, 1, ncclInt32, d_cnt_off + E_local, E_local));
            li.expert_counters = t_cnt;
            li.expert_offsets = t_off;
        }

        ncclEpHandle_t h = nullptr;
        NCCL_ASSERT(ncclEpCreateHandle(
            &h,
            eager_group,
            em ? NCCL_EP_LAYOUT_EXPERT_MAJOR : NCCL_EP_LAYOUT_FLAT,
            em ? topk_idx_em_ : topk_idx_,
            &li,
            hcfg,
            g_stream));
        ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        // The public readback is the only thing that may size the buffers below.
        int32_t h_total = 0;
        CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
        ASSERT_GT(h_total, 1) << "recv_total_counter must report a usable recv count";
        const unsigned int num_recv = static_cast<unsigned int>(h_total);

        // Cross-check only: the internal accessor must agree with the public counter.
        unsigned int num_recv_internal = 0;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv_internal));
        EXPECT_EQ(num_recv, num_recv_internal)
            << "Rank " << g_rank << ": recv_total_counter and the internal recv count disagree"
            << (em ? " (EM: counter must report the padded total)" : "");

        nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
        float *d_weights = nullptr, *d_recv_w = nullptr;
        int64_t* d_recv_idx = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_recv, num_recv * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_weights, kNumTokens * kTopK * sizeof(float)));
        CUDA_ASSERT(cudaMalloc(&d_recv_w, num_recv * (em ? 1 : kTopK) * sizeof(float)));
        if (!em) CUDA_ASSERT(cudaMalloc(&d_recv_idx, num_recv * kTopK * sizeof(int64_t)));
        std::vector<float> h_w(kNumTokens * kTopK, 1.0f);
        CUDA_ASSERT(cudaMemcpy(d_weights, h_w.data(), kNumTokens * kTopK * sizeof(float), cudaMemcpyHostToDevice));
        // Distinct payloads (token i on this rank carries g_rank * kNumTokens + i + 1) and a nonzero fill of
        // the recv rows, so only rows the dispatch writes can match the checks below.
        std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
        for (int i = 0; i < kNumTokens; ++i) {
            const float v = static_cast<float>(g_rank * kNumTokens + i + 1);
            for (int hh = 0; hh < kHidden; ++hh) {
                h_tok[i * kHidden + hh] = __float2bfloat16(v);
            }
        }
        CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_ASSERT(cudaMemset(d_recv, 0x7f, num_recv * kHidden * sizeof(nv_bfloat16)));

        ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr, *t_w = nullptr, *t_recv_w = nullptr,
                       *t_recv_idx = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
        NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, num_recv, kHidden));
        NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_weights, kNumTokens, kTopK));
        if (em) {
            NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, num_recv));
        } else {
            NCCL_ASSERT(epTensorCreate(&t_recv_w, 2, ncclFloat32, d_recv_w, num_recv, kTopK));
            NCCL_ASSERT(epTensorCreate(&t_recv_idx, 2, ncclInt64, d_recv_idx, num_recv, kTopK));
        }

        ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in.tokens = t_tok;
        d_in.topk_weights = t_w;
        d_out.tokens = t_recv;
        d_out.topk_weights = t_recv_w;
        d_out.topk_idx = t_recv_idx;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;

        EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess)
            << "Rank " << g_rank << ": outputs sized from recv_total_counter must be accepted";
        EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        if (align > 1) {
            // Each local expert's zone holds its live rows, then padding up to the alignment.
            std::vector<size_t> zone_start(E_local + 1, 0);
            for (int z = 0; z < E_local; ++z) {
                zone_start[z + 1] = zone_start[z] + (payloads[z].size() + align - 1) / align * align;
            }
            // Fatal: the row checks below index every zone row.
            ASSERT_EQ(num_recv, zone_start[E_local]) << "Rank " << g_rank << ": padded total";
            EXPECT_GT(h_total, raw_bound) << "Rank " << g_rank << ": the padded count must exceed the raw recv budget";
            std::vector<int32_t> h_cnt_off(2 * E_local);
            CUDA_ASSERT(cudaMemcpy(
                h_cnt_off.data(), d_cnt_off, h_cnt_off.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::vector<nv_bfloat16> h_recv(num_recv * kHidden);
            CUDA_ASSERT(cudaMemcpy(h_recv.data(), d_recv, h_recv.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
            for (int z = 0; z < E_local; ++z) {
                const size_t live_end = zone_start[z] + payloads[z].size();
                EXPECT_EQ(h_cnt_off[z], static_cast<int32_t>(zone_start[z + 1] - zone_start[z]))
                    << "Rank " << g_rank << ": expert " << z << " padded count";
                EXPECT_EQ(h_cnt_off[E_local + z], static_cast<int32_t>(zone_start[z]))
                    << "Rank " << g_rank << ": expert " << z << " offset";
                std::set<float> live;
                for (size_t r = zone_start[z]; r < live_end; ++r) {
                    const float v = bf16_val(h_recv[r * kHidden]);
                    live.insert(v);
                    for (int hh = 0; hh < kHidden; ++hh) {
                        EXPECT_EQ(bf16_val(h_recv[r * kHidden + hh]), v)
                            << "Rank " << g_rank << ": row " << r << " col " << hh;
                    }
                }
                EXPECT_EQ(live, payloads[z]) << "Rank " << g_rank << ": expert " << z << " live rows";
                for (size_t r = live_end; r < zone_start[z + 1]; ++r) {
                    for (int hh = 0; hh < kHidden; ++hh) {
                        EXPECT_EQ(bf16_val(h_recv[r * kHidden + hh]), 0.f)
                            << "Rank " << g_rank << ": pad row " << r << " col " << hh;
                    }
                }
            }
        }

        // One row short of the published count must be rejected on the host (FLAT only; the EM
        // path is sync-free, so it does not host-reject undersize).
        if (!em) {
            ncclEpTensor_t* t_recv_small = nullptr;
            NCCL_ASSERT(epTensorCreate(&t_recv_small, 2, ncclBfloat16, d_recv, num_recv - 1, kHidden));
            d_out.tokens = t_recv_small;
            EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclInvalidArgument)
                << "Rank " << g_rank << ": a buffer below recv_total_counter must be rejected";
            ncclEpTensorDestroy(t_recv_small);
        }

        ncclEpTensorDestroy(t_tok);
        ncclEpTensorDestroy(t_recv);
        ncclEpTensorDestroy(t_w);
        ncclEpTensorDestroy(t_recv_w);
        if (t_recv_idx) ncclEpTensorDestroy(t_recv_idx);
        cudaFree(d_tok);
        cudaFree(d_recv);
        cudaFree(d_weights);
        cudaFree(d_recv_w);
        if (d_recv_idx) cudaFree(d_recv_idx);
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        ncclEpTensorDestroy(t_total);
        cudaFree(d_total);
        if (t_cnt) {
            ncclEpTensorDestroy(t_cnt);
        }
        if (t_off) {
            ncclEpTensorDestroy(t_off);
        }
        cudaFree(d_cnt_off);
    };

    run(/*em=*/false, nullptr);
    run(/*em=*/true, nullptr);

    // The dup modes stage padded rows internally, inside the raw budget.
    if (!ht_em_nvlink_dup_active() && !ht_em_local_dup_active()) {
        // Padded zones past the raw budget: the smallest power-of-two alignment that holds every expert's rows and
        // puts the padded total above the budget, so only the padded eager bound covers the layout.
        size_t wide_align = 1;
        while (wide_align < max_routed || E_local * wide_align <= static_cast<size_t>(raw_bound)) {
            wide_align <<= 1;
        }
        ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
        hcfg.dispatch_output_per_expert_alignment = wide_align;
        run(/*em=*/true, &hcfg);

        // A padded eager bound beyond a signed 32-bit row count is rejected at handle creation.
        size_t huge_align = 1;
        while (raw_bound + E_local * static_cast<int64_t>(huge_align - 1) <= INT_MAX) {
            huge_align <<= 1;
        }
        hcfg.dispatch_output_per_expert_alignment = huge_align;
        ncclEpHandle_t h = nullptr;
        EXPECT_EQ(
            ncclEpCreateHandle(&h, eager_group, NCCL_EP_LAYOUT_EXPERT_MAJOR, topk_idx_em_, nullptr, &hcfg, g_stream),
            ncclInvalidArgument);
        EXPECT_EQ(h, nullptr);
    }

    NCCL_ASSERT(ncclEpGroupDestroy(eager_group));
}

// Eager zero-recv: a rank that receives ZERO tokens is a legal routing outcome
// (skewed router), and eager mode then sizes its recv outputs to 0 rows — empty
// descriptors with data == nullptr. Every leg of the fwd/bwd round trip must
// accept them: the rank still participates in the collectives, its kernels are
// count-bounded no-ops. Also verifies the emptiness-consistency rejects: token
// and weight tensors of the same recv set must agree on emptiness, and the
// reject fires on the host BEFORE any collective kernel launches (uniform
// ncclInvalidArgument on every rank, no wedged group).
//
// Routing: every token on every rank → expert 0 (hosted on rank 0), top-k 1.
// Rank 0 receives g_nranks * kNumTokens tokens; all other ranks receive zero.
TEST_F(OutputLayoutTest, EagerZeroRecv) {
    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank = NCCL_EP_AUTO;
    gcfg.num_channels = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank = NCCL_EP_AUTO; // eager mode
    gcfg.num_topk = kTopK;
    ncclEpGroup_t eager_group = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&eager_group, g_comm, &gcfg));

    // Skewed routing: all tokens → expert 0.
    int64_t h_idx[kNumTokens];
    for (int i = 0; i < kNumTokens; ++i) h_idx[i] = 0;
    int64_t* d_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_idx, sizeof(h_idx)));
    CUDA_ASSERT(cudaMemcpy(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice));
    ncclEpTensor_t* t_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_idx, 2, ncclInt64, d_idx, kNumTokens, kTopK));

    // Distinct, exactly-representable per-token payloads and weights:
    // token (r, i): value = r*kNumTokens + i + 1, weight = r*kNumTokens + i + 0.5.
    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    std::vector<float> h_w(kNumTokens * kTopK);
    for (int i = 0; i < kNumTokens; ++i) {
        const float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
        h_w[i] = static_cast<float>(g_rank * kNumTokens + i) + 0.5f;
    }
    nv_bfloat16* d_tok = nullptr;
    float* d_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w, kNumTokens * kTopK * sizeof(float)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(), kNumTokens * kTopK * sizeof(float), cudaMemcpyHostToDevice));
    ncclEpTensor_t *t_tok = nullptr, *t_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_w, kNumTokens, kTopK));

    // Expected multisets on rank 0 (every rank's tokens land there).
    std::multiset<float> expected_vals, expected_ws;
    for (int r = 0; r < g_nranks; ++r)
        for (int i = 0; i < kNumTokens; ++i) {
            expected_vals.insert(static_cast<float>(r * kNumTokens + i + 1));
            expected_ws.insert(static_cast<float>(r * kNumTokens + i) + 0.5f);
        }

    // ── EM (expert-major local-permute — the path with the zero-recv gaps) ──
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpCreateHandle(
        &h, eager_group, NCCL_EP_LAYOUT_EXPERT_MAJOR, t_idx, nullptr, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    unsigned int num_recv = ~0u;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    const unsigned int want_recv = (g_rank == 0) ? static_cast<unsigned int>(g_nranks * kNumTokens) : 0u;
    EXPECT_EQ(num_recv, want_recv) << "Rank " << g_rank << ": skewed-routing recv count";
    const bool zero_recv = (num_recv == 0);

    // Recv outputs sized to the actual recv total: real buffers on rank 0,
    // present-but-EMPTY descriptors (0 rows, data == nullptr — what a 0-byte
    // torch allocation hands the library) on the zero-recv ranks.
    nv_bfloat16* d_recv = nullptr;
    float* d_recv_w = nullptr;
    if (!zero_recv) {
        CUDA_ASSERT(cudaMalloc(&d_recv, num_recv * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_recv_w, num_recv * sizeof(float)));
        CUDA_ASSERT(cudaMemset(d_recv, 0, num_recv * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMemset(d_recv_w, 0, num_recv * sizeof(float)));
    }
    ncclEpTensor_t *t_recv = nullptr, *t_recv_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, num_recv, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, num_recv));

    // 1) FWD dispatch with empty recv descriptors on the zero-recv ranks.
    {
        ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in.tokens = t_tok;
        d_in.topk_weights = t_w;
        d_out.tokens = t_recv;
        d_out.topk_weights = t_recv_w;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess)
            << "Rank " << g_rank << ": zero-recv FWD dispatch must accept empty recv outputs";
        EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        if (!zero_recv) {
            std::vector<nv_bfloat16> h_recv(num_recv * kHidden);
            std::vector<float> h_recv_w(num_recv);
            CUDA_ASSERT(cudaMemcpy(
                h_recv.data(), d_recv, num_recv * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_ASSERT(cudaMemcpy(h_recv_w.data(), d_recv_w, num_recv * sizeof(float), cudaMemcpyDeviceToHost));
            std::multiset<float> got_vals, got_ws;
            for (unsigned int s = 0; s < num_recv; ++s) {
                got_vals.insert(__bfloat162float(h_recv[s * kHidden]));
                got_ws.insert(h_recv_w[s]);
            }
            EXPECT_EQ(got_vals, expected_vals) << "Rank 0: recv payload must be every sender's tokens";
            EXPECT_EQ(got_ws, expected_ws) << "Rank 0: recv weights must be every sender's weights";
        }
    }

    // 2) FWD emptiness-mismatch → uniform host-side reject BEFORE any kernel:
    //    rank 0 pairs its real recv_x with an EMPTY weights descriptor; the
    //    zero-recv ranks pair their empty recv_x with a 1-row weights buffer.
    {
        float* d_w1 = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_w1, sizeof(float)));
        ncclEpTensor_t *t_w_bad = nullptr;
        if (zero_recv) {
            NCCL_ASSERT(epTensorCreate(&t_w_bad, 1, ncclFloat32, d_w1, 1));
        } else {
            NCCL_ASSERT(epTensorCreate(&t_w_bad, 1, ncclFloat32, nullptr, 0));
        }
        ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in.tokens = t_tok;
        d_in.topk_weights = t_w;
        d_out.tokens = t_recv;
        d_out.topk_weights = t_w_bad;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclInvalidArgument)
            << "Rank " << g_rank << ": recv token/weight emptiness mismatch must be rejected";
        ncclEpTensorDestroy(t_w_bad);
        cudaFree(d_w1);
    }

    // 3) BWD combine (= dispatch backward): grads flow expert-side → token
    //    owners. Zero-recv ranks contribute EMPTY inputs yet receive their own
    //    tokens' grads back (participate-as-receiver). Identity grads: feed the
    //    FWD recv outputs straight back in.
    nv_bfloat16* d_comb_x = nullptr;
    float* d_comb_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_comb_x, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_comb_w, kNumTokens * kTopK * sizeof(float)));
    CUDA_ASSERT(cudaMemset(d_comb_w, 0, kNumTokens * kTopK * sizeof(float)));
    ncclEpTensor_t *t_comb_x = nullptr, *t_comb_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_comb_x, 2, ncclBfloat16, d_comb_x, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_comb_w, 2, ncclFloat32, d_comb_w, kNumTokens, kTopK));
    {
        ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
        c_in.tokens = t_recv;
        c_in.topk_weights = t_recv_w; // 1D for EM
        c_out.tokens = t_comb_x;
        c_out.topk_weights = t_comb_w;
        ncclEpCombineConfig_t ccfg = NCCL_EP_COMBINE_CONFIG_INIT;
        ccfg.pass_direction = NCCL_EP_BWD_PASS;
        EXPECT_EQ(ncclEpCombine(h, &c_in, &c_out, &ccfg, g_stream), ncclSuccess)
            << "Rank " << g_rank << ": zero-recv BWD combine must accept empty grad inputs";
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        std::vector<float> h_comb_w(kNumTokens * kTopK);
        CUDA_ASSERT(cudaMemcpy(
            h_comb_w.data(), d_comb_w, kNumTokens * kTopK * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < kNumTokens; ++i) {
            EXPECT_NEAR(h_comb_w[i], h_w[i], 1e-4f)
                << "Rank " << g_rank << " token " << i << ": weight grad must round-trip";
        }
    }

    // 4) BWD emptiness-mismatch → uniform host-side reject (pre-kernel).
    {
        float* d_w1 = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_w1, sizeof(float)));
        ncclEpTensor_t* t_w_bad = nullptr;
        if (zero_recv) {
            NCCL_ASSERT(epTensorCreate(&t_w_bad, 1, ncclFloat32, d_w1, 1));
        } else {
            NCCL_ASSERT(epTensorCreate(&t_w_bad, 1, ncclFloat32, nullptr, 0));
        }
        ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
        c_in.tokens = t_recv;
        c_in.topk_weights = t_w_bad;
        c_out.tokens = t_comb_x;
        c_out.topk_weights = t_comb_w;
        ncclEpCombineConfig_t ccfg = NCCL_EP_COMBINE_CONFIG_INIT;
        ccfg.pass_direction = NCCL_EP_BWD_PASS;
        EXPECT_EQ(ncclEpCombine(h, &c_in, &c_out, &ccfg, g_stream), ncclInvalidArgument)
            << "Rank " << g_rank << ": grad token/weight emptiness mismatch must be rejected";
        ncclEpTensorDestroy(t_w_bad);
        cudaFree(d_w1);
    }

    // 5) BWD dispatch (= combine backward): full grad input on every rank,
    //    EMPTY grad_expert_out output on the zero-recv ranks. Already-safe leg;
    //    pinned here so a refactor breaking the both-null convention fails a test.
    {
        std::vector<nv_bfloat16> h_tok2(kNumTokens * kHidden);
        for (int i = 0; i < kNumTokens; ++i) {
            const float v = 100.0f + static_cast<float>(g_rank * kNumTokens + i);
            for (int hh = 0; hh < kHidden; ++hh) h_tok2[i * kHidden + hh] = __float2bfloat16(v);
        }
        nv_bfloat16* d_tok2 = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_tok2, kNumTokens * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMemcpy(
            d_tok2, h_tok2.data(), kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
        ncclEpTensor_t *t_tok2 = nullptr, *t_recv2 = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_tok2, 2, ncclBfloat16, d_tok2, kNumTokens, kHidden));
        NCCL_ASSERT(epTensorCreate(&t_recv2, 2, ncclBfloat16, d_recv, num_recv, kHidden));

        ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in.tokens = t_tok2;
        d_out.tokens = t_recv2;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        dcfg.pass_direction = NCCL_EP_BWD_PASS;
        EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess)
            << "Rank " << g_rank << ": zero-recv BWD dispatch must accept an empty grad output";
        EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        if (!zero_recv) {
            std::vector<nv_bfloat16> h_recv2(num_recv * kHidden);
            CUDA_ASSERT(cudaMemcpy(
                h_recv2.data(), d_recv, num_recv * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
            std::multiset<float> got, want;
            for (unsigned int s = 0; s < num_recv; ++s) got.insert(__bfloat162float(h_recv2[s * kHidden]));
            for (int r = 0; r < g_nranks; ++r)
                for (int i = 0; i < kNumTokens; ++i) want.insert(100.0f + static_cast<float>(r * kNumTokens + i));
            EXPECT_EQ(got, want) << "Rank 0: BWD dispatch payload must be every sender's grads";
        }
        ncclEpTensorDestroy(t_tok2);
        ncclEpTensorDestroy(t_recv2);
        cudaFree(d_tok2);
    }
    NCCL_ASSERT(ncclEpHandleDestroy(h));

    // ── FLAT layout: same zero-recv round trip through the non-permute path
    //    (covers the dense_to_sparse_prob zero-grid guard: recv_copy_rows == 0).
    {
        ncclEpHandle_t hf = nullptr;
        NCCL_ASSERT(ncclEpCreateHandle(
            &hf, eager_group, NCCL_EP_LAYOUT_FLAT, t_idx, nullptr, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        unsigned int num_recv_f = ~0u;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(hf, &num_recv_f));
        EXPECT_EQ(num_recv_f, want_recv) << "Rank " << g_rank << ": FLAT skewed-routing recv count";

        nv_bfloat16* d_recv_f = nullptr;
        float* d_recv_wf = nullptr;
        int64_t* d_recv_if = nullptr;
        if (num_recv_f > 0) {
            CUDA_ASSERT(cudaMalloc(&d_recv_f, num_recv_f * kHidden * sizeof(nv_bfloat16)));
            CUDA_ASSERT(cudaMalloc(&d_recv_wf, num_recv_f * kTopK * sizeof(float)));
            CUDA_ASSERT(cudaMalloc(&d_recv_if, num_recv_f * kTopK * sizeof(int64_t)));
        }
        ncclEpTensor_t *t_recv_f = nullptr, *t_recv_wf = nullptr, *t_recv_if = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_recv_f, 2, ncclBfloat16, d_recv_f, num_recv_f, kHidden));
        NCCL_ASSERT(epTensorCreate(&t_recv_wf, 2, ncclFloat32, d_recv_wf, num_recv_f, kTopK));
        NCCL_ASSERT(epTensorCreate(&t_recv_if, 2, ncclInt64, d_recv_if, num_recv_f, kTopK));

        ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in.tokens = t_tok;
        d_in.topk_weights = t_w;
        d_out.tokens = t_recv_f;
        d_out.topk_weights = t_recv_wf;
        d_out.topk_idx = t_recv_if;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(hf, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess)
            << "Rank " << g_rank << ": FLAT zero-recv FWD dispatch must accept empty recv outputs";
        EXPECT_EQ(ncclEpComplete(hf, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        if (num_recv_f > 0) {
            std::vector<nv_bfloat16> h_recv_f(num_recv_f * kHidden);
            CUDA_ASSERT(cudaMemcpy(
                h_recv_f.data(), d_recv_f, num_recv_f * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
            std::multiset<float> got;
            for (unsigned int s = 0; s < num_recv_f; ++s) got.insert(__bfloat162float(h_recv_f[s * kHidden]));
            EXPECT_EQ(got, expected_vals) << "Rank 0: FLAT recv payload must be every sender's tokens";
        }

        ncclEpTensorDestroy(t_recv_f);
        ncclEpTensorDestroy(t_recv_wf);
        ncclEpTensorDestroy(t_recv_if);
        if (d_recv_f) cudaFree(d_recv_f);
        if (d_recv_wf) cudaFree(d_recv_wf);
        if (d_recv_if) cudaFree(d_recv_if);
        NCCL_ASSERT(ncclEpHandleDestroy(hf));
    }

    ncclEpTensorDestroy(t_comb_x);
    ncclEpTensorDestroy(t_comb_w);
    cudaFree(d_comb_x);
    cudaFree(d_comb_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_recv_w);
    if (d_recv) cudaFree(d_recv);
    if (d_recv_w) cudaFree(d_recv_w);
    ncclEpTensorDestroy(t_tok);
    ncclEpTensorDestroy(t_w);
    cudaFree(d_tok);
    cudaFree(d_w);
    ncclEpTensorDestroy(t_idx);
    cudaFree(d_idx);
    NCCL_ASSERT(ncclEpGroupDestroy(eager_group));
}

// Eager zero-recv forward combine round trip. Skewed routing (token i -> the first
// top_k experts): the ranks hosting them receive every rank's tokens, all
// others receive zero. Recv tokens are per-slot weighted by the dispatched
// recv_topk_weights before combine (the MoE combine input), so the value round trip
// depends on the forwarded weights. Weights sum to 1 per token, so each rank's
// combined[i] must equal its own source token. Under pull dispatch + push combine
// (NCCL_EP_HT_PULL_PUSH) a zero-recv rank is still a source, so its input weights
// must reach the receiver.
static void run_eager_zero_recv_fwd_combine(int top_k) {
    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank = NCCL_EP_AUTO;
    gcfg.num_channels = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank = NCCL_EP_AUTO; // eager mode
    gcfg.num_topk = top_k;
    ncclEpGroup_t eager_group = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&eager_group, g_comm, &gcfg));

    // Skewed routing: token i -> experts {0..top_k-1}.
    std::vector<int64_t> h_idx(kNumTokens * top_k);
    for (int i = 0; i < kNumTokens; ++i)
        for (int k = 0; k < top_k; ++k) h_idx[i * top_k + k] = k;
    int64_t* d_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_idx, h_idx.size() * sizeof(int64_t)));
    CUDA_ASSERT(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    ncclEpTensor_t* t_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_idx, 2, ncclInt64, d_idx, kNumTokens, top_k));

    // Distinct, exactly-representable per-token payloads; weights sum to 1 per token
    // so the identity round trip recovers the source token value exactly.
    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    for (int i = 0; i < kNumTokens; ++i) {
        const float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
    }
    std::vector<float> h_w(kNumTokens * top_k, 1.0f / static_cast<float>(top_k));
    nv_bfloat16* d_tok = nullptr;
    float* d_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w, kNumTokens * top_k * sizeof(float)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(), kNumTokens * top_k * sizeof(float), cudaMemcpyHostToDevice));
    ncclEpTensor_t *t_tok = nullptr, *t_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_w, kNumTokens, top_k));

    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpCreateHandle(
        &h, eager_group, NCCL_EP_LAYOUT_EXPERT_MAJOR, t_idx, nullptr, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    unsigned int num_recv = ~0u;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    const bool hosts_routed_expert = g_rank * (kNumExperts / g_nranks) < top_k;
    if (hosts_routed_expert) EXPECT_GT(num_recv, 0u) << "Rank " << g_rank << " must receive every sender's tokens";
    else EXPECT_EQ(num_recv, 0u) << "Rank " << g_rank << " must receive zero tokens";
    const bool zero_recv = (num_recv == 0);

    // Recv outputs: real buffers on the receiving ranks, empty descriptors (0 rows,
    // data == nullptr) on the zero-recv ranks.
    nv_bfloat16* d_recv = nullptr;
    float* d_recv_w = nullptr;
    if (!zero_recv) {
        CUDA_ASSERT(cudaMalloc(&d_recv, num_recv * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_recv_w, num_recv * sizeof(float)));
        CUDA_ASSERT(cudaMemset(d_recv, 0, num_recv * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMemset(d_recv_w, 0, num_recv * sizeof(float)));
    }
    ncclEpTensor_t *t_recv = nullptr, *t_recv_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, num_recv, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, num_recv));

    // FWD dispatch.
    {
        ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in.tokens = t_tok;
        d_in.topk_weights = t_w;
        d_out.tokens = t_recv;
        d_out.topk_weights = t_recv_w;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess);
        EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    }

    // Weight the recv tokens by the dispatched recv_topk_weights (identity expert),
    // mirroring the MoE combine input. Only the receiving ranks have recv rows here.
    if (!zero_recv) {
        std::vector<nv_bfloat16> h_recv(num_recv * kHidden);
        std::vector<float> h_recv_w(num_recv);
        CUDA_ASSERT(cudaMemcpy(h_recv.data(), d_recv, num_recv * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(h_recv_w.data(), d_recv_w, num_recv * sizeof(float), cudaMemcpyDeviceToHost));
        for (unsigned int s = 0; s < num_recv; ++s)
            for (int hh = 0; hh < kHidden; ++hh)
                h_recv[s * kHidden + hh] =
                    __float2bfloat16(__bfloat162float(h_recv[s * kHidden + hh]) * h_recv_w[s]);
        CUDA_ASSERT(cudaMemcpy(d_recv, h_recv.data(), num_recv * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    }

    // FWD combine: feed the weighted recv tokens (empty on zero-recv ranks) back;
    // every rank must recover its own kNumTokens source values.
    nv_bfloat16* d_out_x = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_out_x, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_out_x, 0, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    ncclEpTensor_t* t_out_x = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_out_x, 2, ncclBfloat16, d_out_x, kNumTokens, kHidden));
    {
        ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
        c_in.tokens = t_recv;
        c_out.tokens = t_out_x;
        EXPECT_EQ(ncclEpCombine(h, &c_in, &c_out, nullptr, g_stream), ncclSuccess)
            << "Rank " << g_rank << ": zero-recv FWD combine must accept empty combine inputs";
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    }

    std::vector<nv_bfloat16> h_out(kNumTokens * kHidden);
    CUDA_ASSERT(cudaMemcpy(h_out.data(), d_out_x, kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int i = 0; i < kNumTokens; ++i) {
        const float expected = static_cast<float>(g_rank * kNumTokens + i + 1);
        EXPECT_NEAR(bf16_val(h_out[i * kHidden]), expected, 1e-2f)
            << "Rank " << g_rank << " token " << i << ": FWD combine must round-trip the source token";
    }

    ncclEpTensorDestroy(t_out_x);
    cudaFree(d_out_x);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_recv_w);
    if (d_recv) cudaFree(d_recv);
    if (d_recv_w) cudaFree(d_recv_w);
    ncclEpTensorDestroy(t_tok);
    ncclEpTensorDestroy(t_w);
    cudaFree(d_tok);
    cudaFree(d_w);
    ncclEpTensorDestroy(t_idx);
    cudaFree(d_idx);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
    NCCL_ASSERT(ncclEpGroupDestroy(eager_group));
}

TEST_F(OutputLayoutTest, EagerZeroRecvForwardCombine) {
    run_eager_zero_recv_fwd_combine(/*top_k=*/1);
}

TEST_F(OutputLayoutTest, EagerZeroRecvForwardCombineTopK2) {
    run_eager_zero_recv_fwd_combine(/*top_k=*/2);
}

// ── TopK2MixedRoutingTest fixture ─────────────────────────────────────────────
// top-k=2 with a fixed routing mixing same-rank pairs (T0/T1) and cross-rank
// pairs (T2/T3):
//   T0 → E0, E1  (both rank 0 — same-rank pair)
//   T1 → E2, E3  (both rank 1 — same-rank pair)
//   T2 → E4, E6  (rank 2 and rank 3 — cross-rank pair)
//   T3 → E5, E7  (rank 2 and rank 3 — cross-rank pair)
//
// The fixture's groups have 2 experts per rank, so expert e is on rank e / 2 at any rank count.
// Receives (all N source ranks use identical routing):
//   Ranks 0,1: N tokens (T_{g_rank} from each source; same-rank pair → no duplication)
//   Ranks 2,3: 2N tokens (T2 and T3 from each source; one token per local expert)
//   Other ranks: none

static constexpr int kTopK2 = 2;

class TopK2MixedRoutingTest : public ::testing::Test {
protected:
    ncclEpTensor_t* topk_idx2_ = nullptr;
    ncclEpTensor_t* topk_idx2_em_ = nullptr;
    int64_t* d_topk2_ = nullptr;
    ncclEpGroup_t pair_group_ = nullptr;
    ncclEpGroup_t pair_group_em_ = nullptr;
    int recv_slots_ = 0;

    void SetUp() override {
        recv_slots_ = g_nranks * kNumTokens * kTopK2;
        ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
        gcfg.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
        gcfg.num_experts = 2 * g_nranks;
        gcfg.max_dispatch_tokens_per_rank = kNumTokens;
        gcfg.max_token_bytes = kHidden * sizeof(nv_bfloat16);
        gcfg.rdma_buffer_size = NCCL_EP_AUTO;
        gcfg.num_qp_per_rank = NCCL_EP_AUTO;
        gcfg.num_channels = NCCL_EP_AUTO;
        gcfg.max_recv_tokens_per_rank = static_cast<unsigned int>(recv_slots_);
        NCCL_ASSERT(ncclEpCreateGroup(&pair_group_, g_comm, &gcfg));
        NCCL_ASSERT(ncclEpCreateGroup(&pair_group_em_, g_comm, &gcfg));
        CUDA_ASSERT(cudaMalloc(&d_topk2_, kNumTokens * kTopK2 * sizeof(int64_t)));
        const int64_t routing[kNumTokens * kTopK2] = {
            0,
            1,  // T0 → E0 (rank 0 local-E0), E1 (rank 0 local-E1)  — same-rank pair
            2,
            3,  // T1 → E2 (rank 1 local-E0), E3 (rank 1 local-E1)  — same-rank pair
            4,
            6,  // T2 → E4 (rank 2 local-E0), E6 (rank 3 local-E0)  — cross-rank pair
            5,
            7,  // T3 → E5 (rank 2 local-E1), E7 (rank 3 local-E1)  — cross-rank pair
        };
        CUDA_ASSERT(cudaMemcpy(d_topk2_, routing, sizeof(routing), cudaMemcpyHostToDevice));
        NCCL_ASSERT(epTensorCreate(&topk_idx2_, 2, ncclInt64, d_topk2_, kNumTokens, kTopK2));
        NCCL_ASSERT(epTensorCreate(&topk_idx2_em_, 2, ncclInt64, d_topk2_, kNumTokens, kTopK2));
    }

    void TearDown() override {
        if (topk_idx2_em_) ncclEpTensorDestroy(topk_idx2_em_);
        if (topk_idx2_) ncclEpTensorDestroy(topk_idx2_);
        if (d_topk2_) cudaFree(d_topk2_);
        if (pair_group_em_) ncclEpGroupDestroy(pair_group_em_);
        if (pair_group_) ncclEpGroupDestroy(pair_group_);
    }

    // Tokens each local expert of this rank receives: one from every source on ranks 0-3.
    static unsigned int zone_tokens() { return g_rank <= 3 ? static_cast<unsigned int>(g_nranks) : 0u; }

    static unsigned int aligned(unsigned int n, unsigned int align) { return (n + align - 1) / align * align; }

    ncclEpHandle_t make_handle2(const ncclEpHandleConfig_t* cfg, const ncclEpLayoutInfo_t* layout_info = nullptr) {
        ncclEpHandle_t h = nullptr;
        EXPECT_EQ(
            ncclEpCreateHandle(&h, pair_group_, NCCL_EP_LAYOUT_FLAT, topk_idx2_, layout_info, cfg, g_stream),
            ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
        return h;
    }

    ncclEpHandle_t make_handle2_em(const ncclEpHandleConfig_t* cfg, const ncclEpLayoutInfo_t* layout_info = nullptr) {
        ncclEpHandle_t h = nullptr;
        EXPECT_EQ(
            ncclEpCreateHandle(
                &h,
                pair_group_em_,
                NCCL_EP_LAYOUT_EXPERT_MAJOR,
                topk_idx2_em_,
                layout_info,
                cfg,
                g_stream),
            ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
        return h;
    }

    std::vector<float> run_dispatch2(ncclEpHandle_t handle, int num_recv, bool expert_major) {
        std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
        for (int i = 0; i < kNumTokens; ++i) {
            float v = static_cast<float>(g_rank * kNumTokens + i + 1);
            for (int hh = 0; hh < kHidden; ++hh) {
                h_tok[i * kHidden + hh] = __float2bfloat16(v);
            }
        }

        nv_bfloat16 *d_tok, *d_recv;
        float* d_weights;
        float* d_recv_w;
        int64_t* d_recv_idx;
        EXPECT_EQ(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv, recv_slots_ * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMemset(d_recv, 0, recv_slots_ * kHidden * sizeof(nv_bfloat16)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_weights, kNumTokens * kTopK2 * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv_w, recv_slots_ * kTopK2 * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_recv_idx, recv_slots_ * kTopK2 * sizeof(int64_t)), cudaSuccess);

        EXPECT_EQ(
            cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
        std::vector<float> h_w(kNumTokens * kTopK2, 1.0f);
        EXPECT_EQ(
            cudaMemcpy(d_weights, h_w.data(), kNumTokens * kTopK2 * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);

        ncclEpTensor_t *t_tok, *t_recv, *t_w, *t_recv_w, *t_recv_idx;
        EXPECT_EQ(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden), ncclSuccess);
        EXPECT_EQ(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, recv_slots_, kHidden), ncclSuccess);
        EXPECT_EQ(epTensorCreate(&t_w, 2, ncclFloat32, d_weights, kNumTokens, kTopK2), ncclSuccess);
        if (expert_major) {
            EXPECT_EQ(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, recv_slots_), ncclSuccess);
            t_recv_idx = nullptr;
        } else {
            EXPECT_EQ(epTensorCreate(&t_recv_w, 2, ncclFloat32, d_recv_w, recv_slots_, kTopK2), ncclSuccess);
            EXPECT_EQ(epTensorCreate(&t_recv_idx, 2, ncclInt64, d_recv_idx, recv_slots_, kTopK2), ncclSuccess);
        }

        ncclEpDispatchInputs_t d_in_s = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t d_out_s = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        d_in_s.tokens = t_tok;
        d_in_s.topk_weights = t_w;
        d_out_s.tokens = t_recv;
        d_out_s.topk_weights = t_recv_w;
        if (!expert_major) d_out_s.topk_idx = t_recv_idx;
        ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
        EXPECT_EQ(ncclEpDispatch(handle, &d_in_s, &d_out_s, nullptr, &dcfg, g_stream), ncclSuccess);
        EXPECT_EQ(ncclEpComplete(handle, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);

        std::vector<nv_bfloat16> h_recv(num_recv * kHidden);
        EXPECT_EQ(
            cudaMemcpy(h_recv.data(), d_recv, num_recv * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);

        ncclEpTensorDestroy(t_tok);
        ncclEpTensorDestroy(t_recv);
        ncclEpTensorDestroy(t_w);
        ncclEpTensorDestroy(t_recv_w);
        if (t_recv_idx) ncclEpTensorDestroy(t_recv_idx);
        cudaFree(d_tok);
        cudaFree(d_recv);
        cudaFree(d_weights);
        cudaFree(d_recv_w);
        cudaFree(d_recv_idx);

        std::vector<float> vals(num_recv);
        for (int s = 0; s < num_recv; ++s) vals[s] = bf16_val(h_recv[s * kHidden]);
        return vals;
    }

    // Full set of token values this rank expects to receive.
    // Ranks 0,1: T_{g_rank} from each source rank (same-rank pair, no duplication).
    // Ranks 2,3: T2 and T3 from each source rank (cross-rank pair). Other ranks: none.
    std::set<float> expected_recv_set() const {
        std::set<float> s;
        if (g_rank > 3) return s;
        if (g_rank <= 1) {
            for (int src = 0; src < g_nranks; ++src) s.insert(static_cast<float>(src * kNumTokens + g_rank + 1));
        } else {
            for (int src = 0; src < g_nranks; ++src) {
                s.insert(static_cast<float>(src * kNumTokens + 3)); // T2
                s.insert(static_cast<float>(src * kNumTokens + 4)); // T3
            }
        }
        return s;
    }

    // Expected non-zero tokens in local-E0 zone (expert-major).
    // Ranks 0,1: T_{g_rank} only (break-on-first-match).
    // Ranks 2,3: T2 values (E4/E6 are both local-E0 on their respective ranks).
    std::set<float> expected_e0_zone() const {
        if (g_rank > 3) return {};
        int tok_idx = (g_rank <= 1) ? g_rank : 2; // T_{g_rank} or T2
        std::set<float> s;
        for (int src = 0; src < g_nranks; ++src) s.insert(static_cast<float>(src * kNumTokens + tok_idx + 1));
        return s;
    }

    // Expected tokens in local-E1 zone (expert-major, duplication active).
    // Ranks 0,1: same as E0 zone (em_s2d carries one entry per (rank, expert) so dispatch writes both zones).
    // Ranks 2,3: T3 values (E5/E7 are both local-E1 on their respective ranks).
    std::set<float> expected_e1_zone() const {
        if (g_rank > 3) return {};
        if (g_rank <= 1) return expected_e0_zone(); // E1 receives the same source tokens as E0 via em_s2d
        std::set<float> s;
        for (int src = 0; src < g_nranks; ++src) s.insert(static_cast<float>(src * kNumTokens + 4)); // T3
        return s;
    }
};

// ── Test: rank-major — correct recv counts; no duplication for same-rank pairs ─

TEST_F(TopK2MixedRoutingTest, FlatLayout) {
    ncclEpHandle_t h = make_handle2(nullptr);
    ASSERT_NE(h, nullptr);

    // Same-rank pair (ranks 0,1): token sent once despite 2 local experts targeted.
    // Cross-rank pair (ranks 2,3): T2 and T3 each from every source.
    const unsigned int expected = (g_rank <= 1) ? zone_tokens() : 2u * zone_tokens();
    // Fused count mode publishes the FLAT recv count inside dispatch, so it is only readable
    // afterwards; scan and unfused count wire it at UpdateHandle time. The routing is fixed, so
    // under fused count dispatch into the known slot count and check the published count after.
    unsigned int num_recv = expected;
    if (!ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
        EXPECT_EQ(num_recv, expected);
    }

    auto slots = run_dispatch2(h, static_cast<int>(num_recv), /*expert_major=*/false);
    if (ht_count_fused_active(h)) {
        unsigned int published = 0;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &published));
        EXPECT_EQ(published, expected) << "FLAT recv count published by fused dispatch";
    }
    std::set<float> got(slots.begin(), slots.end());
    EXPECT_EQ(got, expected_recv_set());
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: expert-major no-align — E1 duplicated from E0 for same-rank pairs ────

TEST_F(TopK2MixedRoutingTest, ExpertMajorNoAlign) {
    ncclEpHandle_t h = make_handle2_em(nullptr);
    ASSERT_NE(h, nullptr);
    if (ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        GTEST_SKIP() << "fused metadata publishes the EM recv count during dispatch";
    }

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    // Same-rank pair: dispatch writes both E0 and E1 zones (em_s2d has 2 entries per token).
    // Cross-rank pair: one zone per local expert.
    EXPECT_EQ(num_recv, 2u * zone_tokens());

    auto slots = run_dispatch2(h, static_cast<int>(num_recv), /*expert_major=*/true);
    // E0 and E1 zones both present; set union = expected_recv_set().
    std::set<float> got(slots.begin(), slots.end());
    EXPECT_EQ(got, expected_recv_set());
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: expert-major + align=4 — dispatch writes both zones; padding zeros trailing slots ─
// Same-rank pair (ranks 0,1): em_s2d carries one entry per (rank, expert) so dispatch writes both zones; no padding needed
//   (actual_counts[1]=4 == alignment, pad=0).
// Cross-rank pair (ranks 2,3): both zones filled with distinct tokens (no padding needed).

TEST_F(TopK2MixedRoutingTest, ExpertMajorAlignZeroPadding) {
    constexpr unsigned int kAlign = 4;

    ncclEpHandleConfig_t cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    cfg.dispatch_output_per_expert_alignment = kAlign;

    ncclEpHandle_t h = make_handle2_em(&cfg);
    ASSERT_NE(h, nullptr);
    if (ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        GTEST_SKIP() << "fused metadata publishes the EM recv count during dispatch";
    }

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    const unsigned int zone = aligned(zone_tokens(), kAlign);
    EXPECT_EQ(num_recv, 2u * zone) << "2 local experts × aligned zone";

    auto slots = run_dispatch2(h, static_cast<int>(num_recv), /*expert_major=*/true);

    std::set<float> e0_got, e1_got;
    for (size_t s = 0; s < zone; ++s)
        if (slots[s] != 0.f) e0_got.insert(slots[s]);
    for (size_t s = zone; s < 2 * zone; ++s)
        if (slots[s] != 0.f) e1_got.insert(slots[s]);

    EXPECT_EQ(e0_got, expected_e0_zone());
    // E1 zone: dispatch writes the same source token into both expert zones for same-rank pairs; cross-rank gets real E1 tokens.
    EXPECT_EQ(e1_got, expected_e1_zone());

    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: same-rank dup — slot-by-slot E0/E1 equality for same-rank pairs ────
// Uses no alignment so zone boundaries are clean (E0 then E1, zone_tokens() slots each).
// Same-rank pair (ranks 0,1): every E1 slot must equal its matching E0 slot.
// Cross-rank pair (ranks 2,3): E0 and E1 slots are distinct token values.

TEST_F(TopK2MixedRoutingTest, ExpertMajorDupTokens) {
    ncclEpHandle_t h = make_handle2_em(nullptr);
    ASSERT_NE(h, nullptr);
    if (ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        GTEST_SKIP() << "fused metadata publishes the EM recv count during dispatch";
    }

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    const int zone = static_cast<int>(zone_tokens());
    EXPECT_EQ(num_recv, 2u * zone_tokens()) << "2 experts × zone_tokens() slots";

    auto slots = run_dispatch2(h, static_cast<int>(num_recv), /*expert_major=*/true);
    if (g_rank <= 1) {
        // Same-rank pair: dispatch must have written identical values into E1.
        for (int i = 0; i < zone; ++i)
            EXPECT_EQ(slots[i], slots[i + zone])
                << "E0[" << i << "]=" << slots[i] << " != E1[" << i << "]=" << slots[i + zone];
    } else {
        // Cross-rank pair: E0 and E1 carry different token indices (T2 vs T3).
        std::set<float> e0_vals(slots.begin(), slots.begin() + zone);
        std::set<float> e1_vals(slots.begin() + zone, slots.end());
        // E0 ∩ E1 must be empty (T2 values ≠ T3 values).
        std::set<float> intersection;
        for (auto v : e0_vals)
            if (e1_vals.count(v)) intersection.insert(v);
        EXPECT_TRUE(intersection.empty()) << "E0 and E1 zones share values for cross-rank pair (should be disjoint)";
        EXPECT_EQ(e0_vals, expected_e0_zone());
        EXPECT_EQ(e1_vals, expected_e1_zone());
    }

    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// ── Test: expert-major + align=8 — verify padding slots are zero-initialized ──
// Alignment is twice the real tokens per zone, so on ranks 0-3 each zone has as many padding
// slots as real tokens, and they must be all-zero (every hidden element = 0x0000).

TEST_F(TopK2MixedRoutingTest, ExpertMajorAlignZeroPadVerified) {
    const unsigned int align = 2u * static_cast<unsigned int>(g_nranks);

    ncclEpHandleConfig_t cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    cfg.dispatch_output_per_expert_alignment = align;

    ncclEpHandle_t h = make_handle2_em(&cfg);
    ASSERT_NE(h, nullptr);
    if (ht_count_fused_active(h)) {
        NCCL_ASSERT(ncclEpHandleDestroy(h));
        GTEST_SKIP() << "fused metadata publishes the EM recv count during dispatch";
    }

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    const unsigned int zone = aligned(zone_tokens(), align);
    EXPECT_EQ(num_recv, 2u * zone) << "2 local experts × aligned zone";

    // Run dispatch and read back the full recv buffer (all hidden elements).
    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    for (int i = 0; i < kNumTokens; ++i) {
        float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
    }

    nv_bfloat16 *d_tok, *d_recv;
    float* d_weights;
    float* d_recv_w;
    // Fill recv buffer with 0xDE pattern so we can detect un-zeroed padding.
    CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv, recv_slots_ * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_recv, 0xDE, recv_slots_ * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_weights, kNumTokens * kTopK2 * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w, recv_slots_ * sizeof(float)));

    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    std::vector<float> h_w(kNumTokens * kTopK2, 1.0f);
    CUDA_ASSERT(cudaMemcpy(d_weights, h_w.data(), kNumTokens * kTopK2 * sizeof(float), cudaMemcpyHostToDevice));

    ncclEpTensor_t *t_tok, *t_recv, *t_w, *t_recv_w;
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, recv_slots_, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_weights, kNumTokens, kTopK2));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, recv_slots_));

    ncclEpDispatchInputs_t d_in_s = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out_s = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in_s.tokens = t_tok;
    d_in_s.topk_weights = t_w;
    d_out_s.tokens = t_recv;
    d_out_s.topk_weights = t_recv_w;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    NCCL_ASSERT(ncclEpDispatch(h, &d_in_s, &d_out_s, nullptr, &dcfg, g_stream));
    NCCL_ASSERT(ncclEpComplete(h, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));

    std::vector<nv_bfloat16> h_recv(num_recv * kHidden);
    CUDA_ASSERT(cudaMemcpy(h_recv.data(), d_recv, num_recv * kHidden * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));

    ncclEpTensorDestroy(t_tok);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv_w);
    cudaFree(d_tok);
    cudaFree(d_recv);
    cudaFree(d_weights);
    cudaFree(d_recv_w);

    // Each zone: zone_tokens() real tokens, then padding.
    // Identify real vs padding by checking first hidden element (real tokens have non-zero values).
    int pad_errors = 0;
    for (int z = 0; z < 2; ++z) {
        size_t zone_start = z * zone;
        int real_count = 0;
        for (size_t s = zone_start; s < zone_start + zone; ++s) {
            float v = __bfloat162float(h_recv[s * kHidden]);
            if (v != 0.f) {
                real_count++;
                continue;
            }
            // This is a padding slot — verify ALL hidden elements are zero.
            for (int hh = 0; hh < kHidden; ++hh) {
                uint16_t raw;
                memcpy(&raw, &h_recv[s * kHidden + hh], sizeof(raw));
                if (raw != 0) {
                    if (pad_errors < 5)
                        printf("[Rank %d] zone %d slot %zu h=%d: expected 0x0000, got 0x%04x\n", g_rank, z, s, hh,
                               raw);
                    pad_errors++;
                }
            }
        }
        EXPECT_EQ(real_count, static_cast<int>(zone_tokens())) << "rank " << g_rank << " zone " << z;
    }
    EXPECT_EQ(pad_errors, 0) << "rank " << g_rank << ": " << pad_errors << " non-zero elements in padding slots";

    // Also verify the real tokens are correct.
    std::set<float> e0_got, e1_got;
    for (size_t s = 0; s < zone; ++s) {
        float v = __bfloat162float(h_recv[s * kHidden]);
        if (v != 0.f) e0_got.insert(v);
    }
    for (size_t s = zone; s < 2 * zone; ++s) {
        float v = __bfloat162float(h_recv[s * kHidden]);
        if (v != 0.f) e1_got.insert(v);
    }
    EXPECT_EQ(e0_got, expected_e0_zone());
    EXPECT_EQ(e1_got, expected_e1_zone());

    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// -- LL flat layout: rank-major tensors, the rows of the source ranks back to back --------------
// In round n, token t of rank r goes to ranks (r + t + n) % R and (r + 2t + 1 + 2n) % R, which may coincide, and
// rank R - 1 - n % R sends nothing. Rows hold r * kLlFlatMaxTokens + t + 1. In round kLlFlatFunnelRound every rank
// sends kLlFlatMaxTokens tokens to rank 0: every block is full there and the other ranks get no row.

namespace {

constexpr int kLlFlatMaxTokens = 8;
constexpr int kLlFlatHidden = 512;  // a full tile of the LSA dispatch and combine kernels
constexpr int kLlFlatTopK = 2;
constexpr int kLlFlatExpertsPerRank = 2;
constexpr int kLlFlatScales = 4;  // FP32 scales per row: a 16-byte scale row, as DS-FP8 makes for kLlFlatHidden
constexpr int kLlFlatFunnelRound = 1000;
constexpr size_t kLlFlatElasticBufferBytes = size_t{16} << 20;  // rdma_buffer_size of a group in elasticity mode

struct LlFlatCase {
    const char* dispatch_lsa;  // NCCL_EP_DISPATCH_LSA
    const char* placement;     // NCCL_EP_LL_FLAT_PLACEMENT, nullptr: unset
    const char* combine_lsa;   // NCCL_EP_COMBINE_LSA, nullptr: unset
    const char* cft;           // NCCL_EP_LL_CFT, nullptr: unset
    // Compact rank-major (dispatch_output_compact on a rank-major handle) instead of NCCL_EP_LAYOUT_FLAT: the
    // blocks are in rank order whatever the placement variable says.
    bool rank_order;
};

constexpr LlFlatCase kLlFlatTmaPrefix = {"tma", "prefix", nullptr, nullptr, false};
constexpr LlFlatCase kLlRankOrderTma = {"tma", "atomic", nullptr, nullptr, true};

constexpr LlFlatCase kLlFlatCases[] = {
    kLlFlatTmaPrefix,
    {"tma", "atomic", "lamport", nullptr, false},
    {"simt", "prefix", "2sided", nullptr, false},
    {"simt", "atomic", nullptr, nullptr, false},
    {"universal", "prefix", "universal", nullptr, false},
    {"universal", "atomic", "universal", nullptr, false},
    kLlRankOrderTma,
    {"simt", "prefix", "2sided", nullptr, true},
    {"universal", "atomic", "universal", nullptr, true},
};

// CFT groups: the LSA-CFT kernel, or the general CFT kernel in a process started with NCCL_EP_LL_CFT_LSA=0 (the
// variable is read once per process; run_tests.sh runs these cases both ways).
constexpr LlFlatCase kLlFlatCftCases[] = {
    {"tma", "prefix", nullptr, "1", false},
    {"tma", "atomic", nullptr, "1", false},
    {"tma", "prefix", nullptr, "1", true},
};

// Whether every rank's platform supports CFT (the library's own probe). A collective: every rank calls it at
// the same point.
bool ll_cft_available() {
    static int available = -1;
    if (available >= 0) {
        return available != 0;
    }
    int device = 0;
    EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
    ncclEpCftPlatformFacts facts;
    nccl_ep_cft_platform_query(g_comm, device, &facts);
    const int local = nccl_ep_cft_platform_judge(facts, ncclEpCftPlatformFloors{}).failed == 0;
    int* d_word = nullptr;
    EXPECT_EQ(cudaMalloc(&d_word, sizeof(int)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_word, &local, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(ncclAllReduce(d_word, d_word, 1, ncclInt32, ncclMin, g_comm, g_stream), ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(&available, d_word, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaFree(d_word), cudaSuccess);
    return available != 0;
}

bool ll_general_cft_requested() {
    const char* cft_lsa = getenv("NCCL_EP_LL_CFT_LSA");
    return cft_lsa != nullptr && strcmp(cft_lsa, "0") == 0;
}

// Host-side barrier of the ranks: a collective that returns once every rank has issued it.
void ll_rank_barrier() {
    int* d_word = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_word, sizeof(int)));
    CUDA_ASSERT(cudaMemset(d_word, 0, sizeof(int)));
    NCCL_ASSERT(ncclAllReduce(d_word, d_word, 1, ncclInt32, ncclSum, g_comm, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    CUDA_ASSERT(cudaFree(d_word));
}

// ncclEpMaskClean on every rank with nothing in flight, the error flag cleared, and the ranks in step again.
void ll_mask_clean(ncclEpGroup_t group) {
    ll_rank_barrier();
    NCCL_ASSERT(ncclEpMaskClean(group, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    NCCL_ASSERT(ncclEpErrorClear(group));
    ll_rank_barrier();
}

class LlFlatFixture : public ::testing::Test {
protected:
    std::vector<std::unique_ptr<ScopedEnvVar>> env_;
    ncclEpGroup_t group_ = nullptr;
    ncclEpHandle_t handle_ = nullptr;
    LlFlatCase case_ = kLlFlatTmaPrefix;
    bool enable_mask_ = false;
    // The last dispatch raised the async error: its total and offsets are undefined.
    bool async_error_ = false;
    bool rank_order_ = false;
    // Row width of the next calls: kLlFlatHidden, or a partial tile, which takes the general kernels.
    int hidden_ = kLlFlatHidden;
    // A rank-major handle on the same group and the same buffers (create_rank_major).
    ncclEpHandle_t rm_handle_ = nullptr;
    ncclEpTensor_t *t_rm_weights_ = nullptr, *t_rm_idx_ = nullptr;
    int round_ = 0;
    // Shifts every destination of the round; the row counts the ranks send stay those of the round.
    int route_ = 0;
    int num_tokens_ = 0;
    // Bytes of a forwarded scale row the group's token-byte limit leaves room for; set before create().
    size_t scale_row_bytes_ = 0;
    // NCCL_EP_DETERMINISTIC of the group, nullptr: unset; set before create().
    const char* deterministic_ = nullptr;
    // The comm of a group in elasticity mode, nullptr: g_comm and no elasticity; set before create().
    ncclComm_t elastic_comm_ = nullptr;
    // The routing targets the first num_dst_ranks_ ranks, 0: every rank.
    int num_dst_ranks_ = 0;
    int32_t *d_topk_ = nullptr, *d_recv_idx_ = nullptr, *d_counters_ = nullptr, *d_offsets_ = nullptr;
    int64_t* d_total_ = nullptr;
    nv_bfloat16 *d_tokens_ = nullptr, *d_recv_tokens_ = nullptr, *d_combined_ = nullptr;
    float *d_weights_ = nullptr, *d_recv_weights_ = nullptr;
    ncclEpTensor_t *t_topk_ = nullptr, *t_tokens_ = nullptr, *t_weights_ = nullptr;
    // The outputs are [ranks * capacity, width]; the rank-major shape of the same memory is refused.
    ncclEpTensor_t *t_recv_tokens_ = nullptr, *t_recv_weights_ = nullptr, *t_recv_idx_ = nullptr;
    ncclEpTensor_t* t_recv_tokens_3d_ = nullptr;
    ncclEpTensor_t *t_counters_ = nullptr, *t_total_ = nullptr, *t_combined_ = nullptr, *t_offsets_ = nullptr;
    // The offsets descriptor of one dispatch call, see dispatch().
    ncclEpTensor_t call_offsets_ = NCCL_EP_TENSOR_INIT;
    size_t call_offsets_sizes_[1] = {0};

    int num_tokens_of(int rank) const {
        if (round_ == kLlFlatFunnelRound) {
            return kLlFlatMaxTokens;
        }
        if (rank == g_nranks - 1 - round_ % g_nranks) {
            return 0;
        }
        return 2 + 2 * ((rank + round_) % 3);
    }
    int dst_rank_of(int rank, int token, int k) const {
        if (round_ == kLlFlatFunnelRound) {
            return 0;
        }
        const int ranks = num_dst_ranks_ > 0 ? num_dst_ranks_ : g_nranks;
        if (k == 0) {
            return (rank + token + round_ + route_) % ranks;
        }
        return (rank + 2 * token + 1 + 2 * round_ + route_) % ranks;
    }
    int expert_of(int rank, int token, int k) const {
        return dst_rank_of(rank, token, k) * kLlFlatExpertsPerRank + ((token + k) & 1);
    }
    static float token_value(int rank, int token) {
        return static_cast<float>(rank * kLlFlatMaxTokens + token + 1);
    }
    static float weight_of(int rank, int token, int k) {
        return static_cast<float>(1 + rank * 17 + token * 5 + k) / 64.0f;
    }
    static size_t num_slots() {
        return static_cast<size_t>(g_nranks) * kLlFlatMaxTokens;
    }

    // Creates the group with the kernel selection of the case in the environment for the life of the group.
    // Leaves group_ null when a CFT case meets a platform without CFT.
    void create_group(const LlFlatCase& c, bool enable_mask, ncclEpZeroCopyMode_t zero_copy) {
        if (c.cft != nullptr && !ll_cft_available()) {
            return;
        }
        enable_mask_ = enable_mask;
        env_.emplace_back(new ScopedEnvVar("NCCL_EP_DISPATCH_LSA", c.dispatch_lsa));
        env_.emplace_back(new ScopedEnvVar("NCCL_EP_LL_FLAT_PLACEMENT", c.placement));
        env_.emplace_back(new ScopedEnvVar("NCCL_EP_DETERMINISTIC", deterministic_));
        env_.emplace_back(new ScopedEnvVar("NCCL_EP_COMBINE_LSA", c.combine_lsa));
        env_.emplace_back(new ScopedEnvVar("NCCL_EP_LL_CFT", c.cft));
        case_ = c;
        ncclEpGroupConfig_t group_cfg = NCCL_EP_GROUP_CONFIG_INIT;
        group_cfg.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
        group_cfg.num_experts = static_cast<unsigned int>(g_nranks * kLlFlatExpertsPerRank);
        group_cfg.max_dispatch_tokens_per_rank = kLlFlatMaxTokens;
        group_cfg.max_recv_tokens_per_rank = static_cast<unsigned int>(num_slots());
        group_cfg.max_token_bytes = kLlFlatHidden * sizeof(nv_bfloat16) + scale_row_bytes_;
        group_cfg.rdma_buffer_size = NCCL_EP_AUTO;
        group_cfg.num_qp_per_rank = 1;
        group_cfg.num_channels = NCCL_EP_AUTO;
        group_cfg.enable_mask = enable_mask;
        group_cfg.zero_copy = zero_copy;
        ncclComm_t comm = g_comm;
        if (elastic_comm_ != nullptr) {
            comm = elastic_comm_;
            group_cfg.elasticity_mode = NCCL_EP_ELASTICITY_ON;
            group_cfg.max_num_ranks = static_cast<unsigned int>(g_nranks);
            group_cfg.rdma_buffer_size = kLlFlatElasticBufferBytes;
        }
        NCCL_ASSERT(ncclEpCreateGroup(&group_, comm, &group_cfg));
    }

    // create_group and a flat handle on it.
    void create(const LlFlatCase& c, bool enable_mask, ncclEpZeroCopyMode_t zero_copy) {
        create_group(c, enable_mask, zero_copy);
        if (group_ == nullptr) {
            return;
        }
        set_round(0);
        rank_order_ = c.rank_order;
        if (rank_order_) {
            ncclEpHandleConfig_t handle_cfg = NCCL_EP_HANDLE_CONFIG_INIT;
            handle_cfg.dispatch_output_compact = 1;
            NCCL_ASSERT(ncclEpCreateHandle(
                &handle_, group_, NCCL_EP_LAYOUT_RANK_MAJOR, t_topk_, nullptr, &handle_cfg, g_stream));
        } else {
            NCCL_ASSERT(
                ncclEpCreateHandle(&handle_, group_, NCCL_EP_LAYOUT_FLAT, t_topk_, nullptr, nullptr, g_stream));
        }
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    }

    // The dispatch kernel the case selects for rows of hidden_ elements.
    nccl_ep::ll::jit::LlDispatchAlgo expected_dispatch_algo() const {
        using nccl_ep::ll::jit::LlDispatchAlgo;
        if (hidden_ != kLlFlatHidden) {
            return LlDispatchAlgo::kDefault;
        }
        if (case_.cft != nullptr) {
            return ll_general_cft_requested() ? LlDispatchAlgo::kDefault : LlDispatchAlgo::kCftRmLsa;
        }
        const std::string lsa = case_.dispatch_lsa;
        if (lsa == "tma") {
            return LlDispatchAlgo::k2SidedLsaTma;
        }
        if (lsa == "simt") {
            return LlDispatchAlgo::k2SidedLsaSimt;
        }
        return LlDispatchAlgo::kDefault;
    }

    // The placement dispatch compiles in: see ll_flat_placement in nccl_ep_env.h and ll_dispatch_flat_placement.
    nccl_ep::ll::LlFlatPlacement expected_flat_placement() const {
        using nccl_ep::ll::LlFlatPlacement;
        using nccl_ep::ll::jit::LlDispatchAlgo;
        const LlDispatchAlgo algo = expected_dispatch_algo();
        if (rank_order_) {
            // Its own variant on the LSA-CFT kernel only.
            if (algo == LlDispatchAlgo::kCftRmLsa) {
                return LlFlatPlacement::kRankOrder;
            }
            return LlFlatPlacement::kPrefix;
        }
        if (deterministic_ != nullptr) {
            return LlFlatPlacement::kPrefix;
        }
        if (case_.placement == nullptr) {
            if (algo == LlDispatchAlgo::kDefault) {
                return LlFlatPlacement::kAtomic;
            }
            return LlFlatPlacement::kPrefix;
        }
        if (std::string(case_.placement) != "atomic") {
            return LlFlatPlacement::kPrefix;
        }
        const bool store_lsa = algo == LlDispatchAlgo::k2SidedLsaSimt || algo == LlDispatchAlgo::k2SidedLsaTma;
        if (enable_mask_ && store_lsa) {
            return LlFlatPlacement::kPrefix;
        }
        return LlFlatPlacement::kAtomic;
    }

    // The combine kernel NCCL_EP_COMBINE_LSA of the case resolves to: an LSA kernel needs a full tile and, in a
    // CFT group, the LSA-CFT dispatch.
    nccl_ep::ll::LlCombineKernel expected_combine_kernel() const {
        using nccl_ep::ll::LlCombineKernel;
        const std::string request = case_.combine_lsa == nullptr ? "" : case_.combine_lsa;
        const bool general_cft = case_.cft != nullptr && ll_general_cft_requested();
        if (hidden_ != kLlFlatHidden || general_cft || request == "universal") {
            return LlCombineKernel::kDefault;
        }
        if (request == "lamport") {
            return LlCombineKernel::k2SidedLamportLsa;
        }
        return LlCombineKernel::k2SidedLsa;
    }

    // Write this rank's tokens and routing of round_ and route_ to the device.
    void load_inputs() {
        std::vector<int32_t> topk(kLlFlatMaxTokens * kLlFlatTopK, 0);
        std::vector<float> weights(kLlFlatMaxTokens * kLlFlatTopK, 0.0f);
        std::vector<nv_bfloat16> tokens(kLlFlatMaxTokens * kLlFlatHidden, __float2bfloat16(0.0f));
        for (int token = 0; token < num_tokens_; ++token) {
            for (int k = 0; k < kLlFlatTopK; ++k) {
                topk[token * kLlFlatTopK + k] = expert_of(g_rank, token, k);
                weights[token * kLlFlatTopK + k] = weight_of(g_rank, token, k);
            }
            std::fill_n(tokens.begin() + token * hidden_, hidden_, __float2bfloat16(token_value(g_rank, token)));
        }
        CUDA_ASSERT(cudaMemcpy(d_topk_, topk.data(), topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_ASSERT(cudaMemcpy(d_weights_, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_ASSERT(
            cudaMemcpy(d_tokens_, tokens.data(), tokens.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    }

    // Load this rank's tokens and routing of `round`; with a handle, bind the routing to it.
    void set_round(int round) {
        round_ = round;
        num_tokens_ = num_tokens_of(g_rank);
        load_inputs();
        for (auto* tensor : {t_topk_, t_tokens_, t_weights_, t_combined_}) {
            tensor->sizes[0] = static_cast<size_t>(num_tokens_);
        }
        if (handle_ != nullptr) {
            NCCL_ASSERT(ncclEpUpdateHandle(handle_, t_topk_, nullptr, g_stream));
            CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        }
        if (rm_handle_ != nullptr) {
            NCCL_ASSERT(ncclEpUpdateHandle(rm_handle_, t_topk_, nullptr, g_stream));
            CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        }
    }

    // Rows of `hidden` elements for the calls that follow.
    void set_hidden(int hidden) {
        hidden_ = hidden;
        for (auto* tensor : {t_tokens_, t_combined_, t_recv_tokens_}) {
            tensor->sizes[1] = static_cast<size_t>(hidden);
        }
        t_recv_tokens_3d_->sizes[2] = static_cast<size_t>(hidden);
    }

    // A rank-major handle on the group, with 3D views of the flat handle's output buffers.
    void create_rank_major() {
        NCCL_ASSERT(epTensorCreate(
            &t_rm_weights_, 3, ncclFloat32, d_recv_weights_, g_nranks, kLlFlatMaxTokens, kLlFlatTopK));
        NCCL_ASSERT(epTensorCreate(&t_rm_idx_, 3, ncclInt32, d_recv_idx_, g_nranks, kLlFlatMaxTokens, kLlFlatTopK));
        NCCL_ASSERT(
            ncclEpCreateHandle(&rm_handle_, group_, NCCL_EP_LAYOUT_RANK_MAJOR, t_topk_, nullptr, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    }

    // One rank-major dispatch and combine with the routing of `round` on the same group: the combine returns each
    // token times its number of distinct destinations, as for the flat handle.
    void run_rank_major_round(int round) {
        set_round(round);
        prepare_outputs();
        ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
        inputs.tokens = t_tokens_;
        inputs.topk_weights = t_weights_;
        outputs.tokens = t_recv_tokens_3d_;
        outputs.topk_weights = t_rm_weights_;
        outputs.topk_idx = t_rm_idx_;
        NCCL_ASSERT(ncclEpDispatch(rm_handle_, &inputs, &outputs, &layout_info, nullptr, g_stream));
        NCCL_ASSERT(ncclEpComplete(rm_handle_, nullptr, g_stream));
        ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
        combine_inputs.tokens = t_recv_tokens_3d_;
        combine_outputs.tokens = t_combined_;
        NCCL_ASSERT(ncclEpCombine(rm_handle_, &combine_inputs, &combine_outputs, nullptr, g_stream));
        NCCL_ASSERT(ncclEpComplete(rm_handle_, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        check_combine(/*masked_rank=*/-1);
    }

    // One dispatch of `round` with a scale-carrying recipe on the rank-major handle and one on the compact
    // handle: the block of every source holds the same (token row, scale row) pairs in both outputs, so the
    // compact handle writes a token's data and scales to the same placed row.
    void run_scales_round(int round, ncclEpDispQuant_t recipe) {
        const bool forward = recipe == NCCL_EP_DISP_QUANT_FWD;
        // Forwarded BF16 rows keep their bytes; DS-FP8 makes one byte per element.
        const ncclDataType_t out_dtype = forward ? ncclBfloat16 : ncclFloat8e4m3;
        const size_t token_bytes = kLlFlatHidden * (forward ? sizeof(nv_bfloat16) : sizeof(uint8_t));
        const size_t scale_bytes = kLlFlatScales * sizeof(float);
        set_round(round);

        std::vector<float> scales(kLlFlatMaxTokens * kLlFlatScales);
        for (size_t i = 0; i < scales.size(); ++i) {
            scales[i] = static_cast<float>(1 + g_rank * 1000 + i);
        }
        float* d_scales = nullptr;
        uint8_t* d_out_tokens[2] = {nullptr, nullptr};
        uint8_t* d_out_scales[2] = {nullptr, nullptr};
        CUDA_ASSERT(cudaMalloc(&d_scales, scales.size() * sizeof(float)));
        CUDA_ASSERT(cudaMemcpy(d_scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int i = 0; i < 2; ++i) {
            CUDA_ASSERT(cudaMalloc(&d_out_tokens[i], num_slots() * token_bytes));
            CUDA_ASSERT(cudaMalloc(&d_out_scales[i], num_slots() * scale_bytes));
            CUDA_ASSERT(cudaMemset(d_out_tokens[i], 0, num_slots() * token_bytes));
            CUDA_ASSERT(cudaMemset(d_out_scales[i], 0, num_slots() * scale_bytes));
        }
        ncclEpTensor_t *t_scales = nullptr, *t_rm_tokens = nullptr, *t_rm_scales = nullptr;
        ncclEpTensor_t *t_out_tokens = nullptr, *t_out_scales = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_scales, 2, ncclFloat32, d_scales, kLlFlatMaxTokens, kLlFlatScales));
        t_scales->sizes[0] = static_cast<size_t>(num_tokens_);
        NCCL_ASSERT(epTensorCreate(
            &t_rm_tokens, 3, out_dtype, d_out_tokens[0], g_nranks, kLlFlatMaxTokens, kLlFlatHidden));
        NCCL_ASSERT(epTensorCreate(
            &t_rm_scales, 3, ncclFloat32, d_out_scales[0], g_nranks, kLlFlatMaxTokens, kLlFlatScales));
        NCCL_ASSERT(epTensorCreate(&t_out_tokens, 2, out_dtype, d_out_tokens[1], num_slots(), kLlFlatHidden));
        NCCL_ASSERT(epTensorCreate(&t_out_scales, 2, ncclFloat32, d_out_scales[1], num_slots(), kLlFlatScales));

        ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchConfig_t config = NCCL_EP_DISPATCH_CONFIG_INIT;
        inputs.tokens = t_tokens_;
        inputs.topk_weights = t_weights_;
        if (forward) {
            inputs.scales = t_scales;
        }
        config.quant_recipe = recipe;
        prepare_outputs();
        {
            ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
            ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
            outputs.tokens = t_rm_tokens;
            outputs.scales = t_rm_scales;
            outputs.topk_weights = t_rm_weights_;
            outputs.topk_idx = t_rm_idx_;
            NCCL_ASSERT(ncclEpDispatch(rm_handle_, &inputs, &outputs, &layout_info, &config, g_stream));
            NCCL_ASSERT(ncclEpComplete(rm_handle_, nullptr, g_stream));
            CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        }
        {
            ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
            ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
            outputs.tokens = t_out_tokens;
            outputs.scales = t_out_scales;
            outputs.topk_weights = t_recv_weights_;
            outputs.topk_idx = t_recv_idx_;
            layout_info.src_rank_counters = t_counters_;
            layout_info.src_rank_offsets = t_offsets_;
            NCCL_ASSERT(ncclEpDispatch(handle_, &inputs, &outputs, &layout_info, &config, g_stream));
            NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
            CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        }

        std::vector<uint8_t> tokens[2], out_scales[2];
        for (int i = 0; i < 2; ++i) {
            tokens[i].resize(num_slots() * token_bytes);
            out_scales[i].resize(num_slots() * scale_bytes);
            CUDA_ASSERT(cudaMemcpy(tokens[i].data(), d_out_tokens[i], tokens[i].size(), cudaMemcpyDeviceToHost));
            CUDA_ASSERT(
                cudaMemcpy(out_scales[i].data(), d_out_scales[i], out_scales[i].size(), cudaMemcpyDeviceToHost));
        }
        std::vector<int32_t> counters(g_nranks), offsets(g_nranks);
        CUDA_ASSERT(
            cudaMemcpy(counters.data(), d_counters_, counters.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(
            cudaMemcpy(offsets.data(), d_offsets_, offsets.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        // A row's token bytes followed by its scale bytes.
        const auto row_of = [&](int which, size_t row) {
            std::string bytes(reinterpret_cast<const char*>(tokens[which].data() + row * token_bytes), token_bytes);
            bytes.append(reinterpret_cast<const char*>(out_scales[which].data() + row * scale_bytes), scale_bytes);
            return bytes;
        };
        const std::string no_scales(scale_bytes, '\0');
        int live = 0;
        for (int src = 0; src < g_nranks; ++src) {
            ASSERT_GE(counters[src], 0) << "source rank " << src;
            ASSERT_LE(counters[src], kLlFlatMaxTokens) << "source rank " << src;
            if (counters[src] == 0) {
                continue;
            }
            ASSERT_GE(offsets[src], 0) << "source rank " << src;
            ASSERT_LE(static_cast<size_t>(offsets[src] + counters[src]), num_slots()) << "source rank " << src;
            std::multiset<std::string> rank_major, compact;
            for (int i = 0; i < counters[src]; ++i) {
                rank_major.insert(row_of(0, static_cast<size_t>(src) * kLlFlatMaxTokens + i));
                compact.insert(row_of(1, static_cast<size_t>(offsets[src]) + i));
            }
            EXPECT_TRUE(rank_major == compact) << "token and scale rows of source rank " << src;
            for (const std::string& row : compact) {
                EXPECT_NE(row.substr(token_bytes), no_scales) << "a row of source rank " << src << " has no scales";
            }
            live += counters[src];
        }
        EXPECT_GT(live, 0);

        for (auto* tensor : {t_scales, t_rm_tokens, t_rm_scales, t_out_tokens, t_out_scales}) {
            ncclEpTensorDestroy(tensor);
        }
        cudaFree(d_scales);
        for (int i = 0; i < 2; ++i) {
            cudaFree(d_out_tokens[i]);
            cudaFree(d_out_scales[i]);
        }
    }

    void SetUp() override {
        CUDA_ASSERT(cudaMalloc(&d_topk_, kLlFlatMaxTokens * kLlFlatTopK * sizeof(int32_t)));
        CUDA_ASSERT(cudaMalloc(&d_weights_, kLlFlatMaxTokens * kLlFlatTopK * sizeof(float)));
        CUDA_ASSERT(cudaMalloc(&d_tokens_, kLlFlatMaxTokens * kLlFlatHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_combined_, kLlFlatMaxTokens * kLlFlatHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_recv_tokens_, num_slots() * kLlFlatHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_recv_weights_, num_slots() * kLlFlatTopK * sizeof(float)));
        CUDA_ASSERT(cudaMalloc(&d_recv_idx_, num_slots() * kLlFlatTopK * sizeof(int32_t)));
        CUDA_ASSERT(cudaMalloc(&d_counters_, g_nranks * sizeof(int32_t)));
        CUDA_ASSERT(cudaMalloc(&d_total_, sizeof(int64_t)));
        CUDA_ASSERT(cudaMalloc(&d_offsets_, g_nranks * sizeof(int32_t)));

        NCCL_ASSERT(epTensorCreate(&t_topk_, 2, ncclInt32, d_topk_, kLlFlatMaxTokens, kLlFlatTopK));
        NCCL_ASSERT(epTensorCreate(&t_tokens_, 2, ncclBfloat16, d_tokens_, kLlFlatMaxTokens, kLlFlatHidden));
        NCCL_ASSERT(epTensorCreate(&t_weights_, 2, ncclFloat32, d_weights_, kLlFlatMaxTokens, kLlFlatTopK));
        NCCL_ASSERT(epTensorCreate(&t_combined_, 2, ncclBfloat16, d_combined_, kLlFlatMaxTokens, kLlFlatHidden));
        NCCL_ASSERT(epTensorCreate(&t_recv_tokens_, 2, ncclBfloat16, d_recv_tokens_, num_slots(), kLlFlatHidden));
        NCCL_ASSERT(epTensorCreate(&t_recv_weights_, 2, ncclFloat32, d_recv_weights_, num_slots(), kLlFlatTopK));
        NCCL_ASSERT(epTensorCreate(&t_recv_idx_, 2, ncclInt32, d_recv_idx_, num_slots(), kLlFlatTopK));
        NCCL_ASSERT(epTensorCreate(
            &t_recv_tokens_3d_, 3, ncclBfloat16, d_recv_tokens_, g_nranks, kLlFlatMaxTokens, kLlFlatHidden));
        NCCL_ASSERT(epTensorCreate(&t_counters_, 1, ncclInt32, d_counters_, g_nranks));
        NCCL_ASSERT(epTensorCreate(&t_total_, 1, ncclInt32, d_total_, 1));
        NCCL_ASSERT(epTensorCreate(&t_offsets_, 1, ncclInt32, d_offsets_, g_nranks));
    }

    void TearDown() override {
        if (handle_) {
            ncclEpHandleDestroy(handle_);
        }
        if (rm_handle_) {
            ncclEpHandleDestroy(rm_handle_);
        }
        for (auto* tensor : {t_topk_, t_tokens_, t_weights_, t_recv_tokens_, t_recv_weights_, t_recv_idx_,
                             t_recv_tokens_3d_, t_counters_, t_total_, t_combined_, t_rm_weights_, t_rm_idx_,
                             t_offsets_}) {
            if (tensor) {
                ncclEpTensorDestroy(tensor);
            }
        }
        for (void* buffer : {static_cast<void*>(d_topk_), static_cast<void*>(d_recv_idx_),
                             static_cast<void*>(d_counters_), static_cast<void*>(d_total_),
                             static_cast<void*>(d_offsets_),
                             static_cast<void*>(d_tokens_), static_cast<void*>(d_recv_tokens_),
                             static_cast<void*>(d_combined_), static_cast<void*>(d_weights_),
                             static_cast<void*>(d_recv_weights_)}) {
            if (buffer) {
                cudaFree(buffer);
            }
        }
        if (group_) {
            ncclEpGroupDestroy(group_);
        }
        env_.clear();
    }

    // with_layout_info: pass the counters.
    ncclResult_t dispatch(bool send_only, bool with_layout_info) {
        ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
        inputs.tokens = t_tokens_;
        inputs.topk_weights = t_weights_;
        outputs.tokens = t_recv_tokens_;
        outputs.topk_weights = t_recv_weights_;
        outputs.topk_idx = t_recv_idx_;
        layout_info.src_rank_counters = t_counters_;
        layout_info.recv_total_counter = t_total_;
        // The offsets descriptor is valid during the call only: a split dispatch must not read it again at
        // completion.
        call_offsets_sizes_[0] = t_offsets_->sizes[0];
        call_offsets_.ndim = 1;
        call_offsets_.datatype = t_offsets_->datatype;
        call_offsets_.data = d_offsets_;
        call_offsets_.sizes = call_offsets_sizes_;
        layout_info.src_rank_offsets = &call_offsets_;
        ncclEpDispatchConfig_t config = NCCL_EP_DISPATCH_CONFIG_INIT;
        config.send_only = send_only;
        const ncclResult_t result = ncclEpDispatch(
            handle_, &inputs, &outputs, with_layout_info ? &layout_info : nullptr, &config, g_stream);
        call_offsets_.data = nullptr;
        return result;
    }

    void prepare_outputs() {
        CUDA_ASSERT(cudaMemset(d_recv_idx_, 0x5a, num_slots() * kLlFlatTopK * sizeof(int32_t)));
        CUDA_ASSERT(cudaMemset(d_recv_tokens_, 0, num_slots() * kLlFlatHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMemset(d_recv_weights_, 0x5a, num_slots() * kLlFlatTopK * sizeof(float)));
        CUDA_ASSERT(cudaMemset(d_combined_, 0x5a, kLlFlatMaxTokens * kLlFlatHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMemset(d_counters_, 0xa5, g_nranks * sizeof(int32_t)));
        CUDA_ASSERT(cudaMemset(d_total_, 0xa5, sizeof(int64_t)));
        CUDA_ASSERT(cudaMemset(d_offsets_, 0xa5, g_nranks * sizeof(int32_t)));
    }

    // One dispatch and combine with the routing of `round`: check the output rows, combine them unchanged and
    // check the sums.
    void run_round(int round, bool send_only, bool with_layout_info, ncclDataType_t total_dtype) {
        set_round(round);
        t_total_->datatype = total_dtype;
        prepare_outputs();
        NCCL_ASSERT(dispatch(send_only, with_layout_info));
        EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchAlgo(group_), static_cast<int>(expected_dispatch_algo()));
        EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchFlatPlacement(group_),
                  static_cast<int>(expected_flat_placement()));
        NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        check_dispatch(with_layout_info, total_dtype, /*masked_rank=*/-1, /*check_ids=*/true);
        combine(/*masked_rank=*/-1);
    }

    // Combine the dispatched rows unchanged and check the sums.
    void combine(int masked_rank) {
        ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
        combine_inputs.tokens = t_recv_tokens_;
        combine_outputs.tokens = t_combined_;
        NCCL_ASSERT(ncclEpCombine(handle_, &combine_inputs, &combine_outputs, nullptr, g_stream));
        EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(group_), static_cast<int>(expected_combine_kernel()));
        NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        check_combine(masked_rank);
    }

    // masked_rank: a source that contributes no rows here (masked or late), or -1. check_ids: also check topk_idx.
    void check_dispatch(bool with_layout_info, ncclDataType_t total_dtype, int masked_rank, bool check_ids) {
        std::vector<nv_bfloat16> tokens(num_slots() * hidden_);
        std::vector<float> weights(num_slots() * kLlFlatTopK);
        std::vector<int32_t> idx(num_slots() * kLlFlatTopK);
        std::vector<int32_t> counters(g_nranks);
        std::vector<int32_t> offsets(g_nranks);
        int64_t total = 0;
        CUDA_ASSERT(
            cudaMemcpy(offsets.data(), d_offsets_, offsets.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(
            tokens.data(), d_recv_tokens_, tokens.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(
            cudaMemcpy(weights.data(), d_recv_weights_, weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(idx.data(), d_recv_idx_, idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(
            cudaMemcpy(counters.data(), d_counters_, counters.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (total_dtype == ncclInt64) {
            CUDA_ASSERT(cudaMemcpy(&total, d_total_, sizeof(int64_t), cudaMemcpyDeviceToHost));
        } else {
            // An int32 total leaves the upper half of the eight poisoned bytes alone.
            int32_t total32[2] = {0, 0};
            CUDA_ASSERT(cudaMemcpy(total32, d_total_, sizeof(total32), cudaMemcpyDeviceToHost));
            total = total32[0];
            EXPECT_EQ(total32[1], static_cast<int32_t>(0xa5a5a5a5u)) << "bytes past an int32 recv_total_counter";
        }

        // The tokens each source routes here.
        std::vector<std::set<int>> expected(g_nranks);
        int64_t live = 0;
        for (int src = 0; src < g_nranks; ++src) {
            if (src == masked_rank) {
                continue;
            }
            for (int token = 0; token < num_tokens_of(src); ++token) {
                if (dst_rank_of(src, token, 0) == g_rank || dst_rank_of(src, token, 1) == g_rank) {
                    expected[src].insert(token);
                }
            }
            live += static_cast<int64_t>(expected[src].size());
        }
        if (with_layout_info) {
            for (int src = 0; src < g_nranks; ++src) {
                EXPECT_EQ(counters[src], static_cast<int>(expected[src].size())) << "source rank " << src;
            }
            ASSERT_EQ(total, live) << "recv_total_counter";
        }
        if (with_layout_info && rank_order_) {
            // src_rank_offsets is the prefix sum of the counters, an empty or masked source included.
            int prefix = 0;
            for (int src = 0; src < g_nranks; ++src) {
                EXPECT_EQ(offsets[src], prefix) << "src_rank_offsets of source rank " << src;
                prefix += static_cast<int>(expected[src].size());
            }
        }

        if (with_layout_info && !rank_order_ && !async_error_) {
            // Flat: the offset of a source without rows, a masked one included, is a row in [0, total].
            for (int src = 0; src < g_nranks; ++src) {
                if (expected[src].empty()) {
                    EXPECT_GE(offsets[src], 0) << "src_rank_offsets of empty source rank " << src;
                    EXPECT_LE(offsets[src], live) << "src_rank_offsets of empty source rank " << src;
                }
            }
        }

        // Rows [0, total): each source's rows are contiguous, in any block order. kPrefix places the blocks in
        // ascending source rank, on the LSA-CFT kernel behind the rank's own block: kAtomic would not keep that.
        const bool prefix_order = expected_flat_placement() == nccl_ep::ll::LlFlatPlacement::kPrefix;
        const bool self_first = expected_dispatch_algo() == nccl_ep::ll::jit::LlDispatchAlgo::kCftRmLsa;
        int last_block = -2;
        std::vector<std::set<int>> found(g_nranks);
        std::vector<bool> closed(g_nranks, false);
        int current = -1;
        int row_mismatches = 0;
        for (int64_t row = 0; row < live; ++row) {
            const int value = static_cast<int>(bf16_val(tokens[row * hidden_]));
            ASSERT_GE(value, 1) << "row " << row;
            const int src = (value - 1) / kLlFlatMaxTokens;
            const int token = (value - 1) % kLlFlatMaxTokens;
            ASSERT_LT(src, g_nranks) << "row " << row;
            if (src != current) {
                if (current >= 0) {
                    closed[current] = true;
                }
                ASSERT_FALSE(closed[src]) << "rows of source rank " << src << " are not contiguous, row " << row;
                if (prefix_order) {
                    int block = src;
                    if (self_first && src == g_rank) {
                        block = -1;
                    }
                    EXPECT_GT(block, last_block) << "prefix placed the block of source rank " << src
                                                 << " behind a later one, row " << row;
                    last_block = block;
                }
                if (rank_order_) {
                    EXPECT_GT(src, current) << "the block of source rank " << src << " follows a higher rank, row "
                                            << row;
                } else if (with_layout_info) {
                    EXPECT_EQ(offsets[src], row) << "src_rank_offsets of source rank " << src;
                }
                current = src;
            }
            EXPECT_EQ(expected[src].count(token), 1u) << "row " << row << " holds token " << token << " of rank " << src;
            EXPECT_TRUE(found[src].insert(token).second) << "row " << row << " repeats token " << token;
            for (int h = 0; h < hidden_; ++h) {
                row_mismatches += bf16_val(tokens[row * hidden_ + h]) != static_cast<float>(value);
            }
            for (int k = 0; k < kLlFlatTopK; ++k) {
                const int expert = expert_of(src, token, k);
                int expected_idx = -1;
                if (expert / kLlFlatExpertsPerRank == g_rank) {
                    expected_idx = expert % kLlFlatExpertsPerRank;
                }
                if (check_ids) {
                    EXPECT_EQ(idx[row * kLlFlatTopK + k], expected_idx) << "row " << row << " topk " << k;
                }
                EXPECT_EQ(weights[row * kLlFlatTopK + k], weight_of(src, token, k)) << "row " << row << " topk " << k;
            }
        }
        EXPECT_EQ(row_mismatches, 0) << "token rows with mixed values";
        for (int src = 0; src < g_nranks; ++src) {
            EXPECT_EQ(found[src], expected[src]) << "source rank " << src;
        }
        int stale = 0;
        for (size_t i = static_cast<size_t>(live) * kLlFlatTopK; i < idx.size(); ++i) {
            stale += idx[i] != -1;
        }
        if (check_ids) {
            EXPECT_EQ(stale, 0) << "topk_idx entries past the live rows that are not -1";
        }
    }

    // Each destination rank returns the row it received: the token times its number of distinct destinations,
    // without masked_rank (-1: none).
    void check_combine(int masked_rank) {
        std::vector<nv_bfloat16> combined(static_cast<size_t>(num_tokens_) * hidden_);
        if (combined.empty()) {
            return;
        }
        CUDA_ASSERT(cudaMemcpy(
            combined.data(), d_combined_, combined.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
        int mismatches = 0;
        for (int token = 0; token < num_tokens_; ++token) {
            std::set<int> destinations = {dst_rank_of(g_rank, token, 0), dst_rank_of(g_rank, token, 1)};
            destinations.erase(masked_rank);
            const float expected_value = token_value(g_rank, token) * static_cast<float>(destinations.size());
            for (int h = 0; h < hidden_; ++h) {
                mismatches += bf16_val(combined[token * hidden_ + h]) != expected_value;
            }
        }
        EXPECT_EQ(mismatches, 0) << "combined elements that differ from the dispatched tokens";
    }
};

class LlFlatLayoutTest : public LlFlatFixture, public ::testing::WithParamInterface<LlFlatCase> {};

// Rows [0, N) hold exactly the tokens routed to the rank, N is reported, the rest of topk_idx is -1 and combine
// returns the tokens. Four rounds on one handle, each with its own routing so that placement state left by the
// previous call would show: int32 and int64 totals, a split-phase dispatch, no layout_info.
TEST_P(LlFlatLayoutTest, DispatchCombine) {
    create(GetParam(), /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    if (group_ == nullptr) {
        GTEST_SKIP() << "no CFT on this platform";
    }
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    if (g_rank == 0 && GetParam().cft != nullptr) {
        const bool lsa_cft = ncclEpGroup_test_getLastLlDispatchAlgo(group_) ==
            static_cast<int>(nccl_ep::ll::jit::LlDispatchAlgo::kCftRmLsa);
        printf("[   INFO   ] CFT dispatch kernel: %s\n", lsa_cft ? "LSA-CFT" : "general CFT");
    }
    run_round(1, /*send_only=*/false, /*with_layout_info=*/true, ncclInt64);
    run_round(2, /*send_only=*/true, /*with_layout_info=*/true, ncclInt32);
    if (rank_order_) {
        // Compact rank-major requires src_rank_counters.
        set_round(3);
        EXPECT_EQ(dispatch(/*send_only=*/false, /*with_layout_info=*/false), ncclInvalidArgument);
    } else {
        run_round(3, /*send_only=*/false, /*with_layout_info=*/false, ncclInt32);
    }
}

// The bounds of the output between two ordinary rounds: every block full on rank 0, where N is the capacity, and
// N = 0 on the other ranks.
TEST_P(LlFlatLayoutTest, FullBlocksAndNoRows) {
    create(GetParam(), /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    if (group_ == nullptr) {
        GTEST_SKIP() << "no CFT on this platform";
    }
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    run_round(kLlFlatFunnelRound, /*send_only=*/false, /*with_layout_info=*/true, ncclInt64);
    run_round(1, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
}

// A source that every rank has masked contributes no rows and leaves the rows of the others compact. The masked
// rank dispatches too, to keep the ranks in step; it gets no data, so only the other ranks check their output
// and combine it.
TEST_P(LlFlatLayoutTest, MaskedSource) {
    constexpr int kMasked = 1;
    if (GetParam().cft != nullptr || g_nranks < 3) {
        GTEST_SKIP() << "CFT kernels run without a rank mask; needs three ranks";
    }
    create(GetParam(), /*enable_mask=*/true, NCCL_EP_ZERO_COPY_AUTO);
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);

    std::vector<int> mask(g_nranks, 1);
    mask[kMasked] = 0;
    NCCL_ASSERT(ncclEpMaskUpdate(group_, mask.data(), g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    if (g_rank == kMasked) {
        // About half a second: this rank waits for counts nobody sends it.
        NCCL_ASSERT(ncclEpGroup_test_setTimeoutCycles(group_, 1000000000ull));
    }
    set_round(1);
    prepare_outputs();
    NCCL_ASSERT(dispatch(/*send_only=*/false, /*with_layout_info=*/true));
    NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    if (g_rank != kMasked) {
        check_dispatch(/*with_layout_info=*/true, ncclInt32, kMasked, /*check_ids=*/true);
        combine(kMasked);
    }
}

// A rank masked on itself only: its peers keep sending to it. It receives every source but itself, compact, and
// reports the total; the peers are not affected. With a rank mask the LSA store and TMA kernels place by prefix.
// On the LSA store kernels a self-masked rank does not order its topk_idx fill before the live rows (rank-major
// neither), so the IDs are checked there on the universal kernel only.
TEST_P(LlFlatLayoutTest, SelfMaskedRank) {
    constexpr int kMasked = 1;
    if (GetParam().cft != nullptr || g_nranks < 3) {
        GTEST_SKIP() << "CFT kernels run without a rank mask; needs three ranks";
    }
    create(GetParam(), /*enable_mask=*/true, NCCL_EP_ZERO_COPY_AUTO);
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);

    if (g_rank == kMasked) {
        std::vector<int> mask(g_nranks, 1);
        mask[kMasked] = 0;
        NCCL_ASSERT(ncclEpMaskUpdate(group_, mask.data(), g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    }
    set_round(1);
    prepare_outputs();
    NCCL_ASSERT(dispatch(/*send_only=*/false, /*with_layout_info=*/true));
    NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    if (g_rank == kMasked) {
        const bool universal = std::string(GetParam().dispatch_lsa) == "universal";
        check_dispatch(/*with_layout_info=*/true, ncclInt32, kMasked, /*check_ids=*/universal);
    } else {
        check_dispatch(/*with_layout_info=*/true, ncclInt32, /*masked_rank=*/-1, /*check_ids=*/true);
    }
}

// A source that never dispatches: the others time out on it, raise the async error and still deliver the rows
// of every other source compact, with a total that matches the counters.
TEST_P(LlFlatLayoutTest, LateSource) {
    constexpr int kLate = 1;
    if (GetParam().cft != nullptr || g_nranks < 3) {
        GTEST_SKIP() << "CFT kernels run without a rank mask; needs three ranks";
    }
    create(GetParam(), /*enable_mask=*/true, NCCL_EP_ZERO_COPY_AUTO);
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);

    set_round(1);
    if (g_rank == kLate) {
        // Stay until the others have stopped writing to this rank.
        std::this_thread::sleep_for(std::chrono::seconds(4));
        return;
    }
    // About one second.
    NCCL_ASSERT(ncclEpGroup_test_setTimeoutCycles(group_, 2000000000ull));
    prepare_outputs();
    NCCL_ASSERT(dispatch(/*send_only=*/false, /*with_layout_info=*/true));
    NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    async_error_ = true;
    check_dispatch(/*with_layout_info=*/true, ncclInt32, kLate, /*check_ids=*/true);
    int async_error = 0;
    NCCL_ASSERT(ncclEpGetAsyncError(group_, &async_error));
    EXPECT_EQ(async_error, 1);
}

// One handle whose calls alternate between the general kernels (a row that is not a full tile) and the kernels
// of the case: the general dispatch stores plain count and first-row words where the LSA kernels store stamped
// ones, and neither may take the other's.
TEST_P(LlFlatLayoutTest, AlternatesWithGeneralKernel) {
    constexpr int kPartialHidden = 496;
    if (GetParam().cft != nullptr || std::string(GetParam().dispatch_lsa) == "universal") {
        GTEST_SKIP() << "needs a STORE LSA kernel";
    }
    create(GetParam(), /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    for (int round = 0; round < 6; ++round) {
        // Rounds 1, 2 and 5 take the general kernels: both orders of a change, and two calls in a row.
        if (round == 1 || round == 2 || round == 5) {
            set_hidden(kPartialHidden);
        } else {
            set_hidden(kLlFlatHidden);
        }
        run_round(round, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
        if (HasFatalFailure()) {
            return;
        }
    }
}

// Dispatch and combine captured in a CUDA graph after a warm-up round and replayed into cleared outputs: the
// placement generation comes from the device epoch, so every replay places and returns its rows. The graph reads
// the routing from the device, so each replay gets its own: words left by the replay before it would show.
TEST_P(LlFlatLayoutTest, GraphReplay) {
    create(GetParam(), /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    if (group_ == nullptr) {
        GTEST_SKIP() << "no CFT on this platform";
    }
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    if (HasFatalFailure()) {
        return;
    }
    set_round(1);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed));
    NCCL_ASSERT(dispatch(/*send_only=*/false, /*with_layout_info=*/true));
    ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    combine_inputs.tokens = t_recv_tokens_;
    combine_outputs.tokens = t_combined_;
    NCCL_ASSERT(ncclEpCombine(handle_, &combine_inputs, &combine_outputs, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
    CUDA_ASSERT(cudaGraphInstantiate(&graph_exec, graph, 0));
    for (int replay = 0; replay < 4 && !HasFatalFailure(); ++replay) {
        route_ = replay;
        load_inputs();
        prepare_outputs();
        CUDA_ASSERT(cudaGraphLaunch(graph_exec, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        check_dispatch(/*with_layout_info=*/true, ncclInt32, /*masked_rank=*/-1, /*check_ids=*/true);
        check_combine(/*masked_rank=*/-1);
    }
    CUDA_ASSERT(cudaGraphExecDestroy(graph_exec));
    CUDA_ASSERT(cudaGraphDestroy(graph));
}

// A flat and a rank-major handle of one group, alternating: the rank-major calls leave the placement state alone
// and the flat calls find it as they left it.
TEST_P(LlFlatLayoutTest, AlternatesWithRankMajor) {
    create(GetParam(), /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    if (group_ == nullptr) {
        GTEST_SKIP() << "no CFT on this platform";
    }
    create_rank_major();
    for (int round = 0; round < 4 && !HasFatalFailure(); ++round) {
        run_round(round, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
        if (HasFatalFailure()) {
            return;
        }
        run_rank_major_round(round);
    }
}

// ncclEpMaskClean between rounds, with nothing masked: it zeroes the signal and the read-done ints of both banks,
// and the flat and the rank-major handle of the group must go on from there.
TEST_P(LlFlatLayoutTest, MaskCleanThenRounds) {
    if (GetParam().cft != nullptr) {
        GTEST_SKIP() << "CFT kernels run without a rank mask";
    }
    create(GetParam(), /*enable_mask=*/true, NCCL_EP_ZERO_COPY_AUTO);
    create_rank_major();
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    run_rank_major_round(1);
    if (HasFatalFailure()) {
        return;
    }
    ll_mask_clean(group_);
    for (int round = 2; round < 5 && !HasFatalFailure(); ++round) {
        run_round(round, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
        if (HasFatalFailure()) {
            return;
        }
        run_rank_major_round(round);
    }
}

// The same after a round in which every rank had masked one source: that rank dispatches too (it gets nothing
// and times out), nobody combines, and after the clean every rank is back.
TEST_P(LlFlatLayoutTest, MaskCleanAfterMaskedSource) {
    constexpr int kMasked = 1;
    if (GetParam().cft != nullptr || g_nranks < 3) {
        GTEST_SKIP() << "CFT kernels run without a rank mask; needs three ranks";
    }
    create(GetParam(), /*enable_mask=*/true, NCCL_EP_ZERO_COPY_AUTO);
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    if (HasFatalFailure()) {
        return;
    }
    std::vector<int> mask(g_nranks, 1);
    mask[kMasked] = 0;
    NCCL_ASSERT(ncclEpMaskUpdate(group_, mask.data(), g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    const unsigned long long default_cycles = ncclEpGroup_test_getTimeoutCycles(group_);
    if (g_rank == kMasked) {
        // About half a second: this rank waits for counts nobody sends it.
        NCCL_ASSERT(ncclEpGroup_test_setTimeoutCycles(group_, 1000000000ull));
    }
    set_round(1);
    prepare_outputs();
    NCCL_ASSERT(dispatch(/*send_only=*/false, /*with_layout_info=*/true));
    NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    if (g_rank != kMasked) {
        check_dispatch(/*with_layout_info=*/true, ncclInt32, kMasked, /*check_ids=*/true);
    }
    NCCL_ASSERT(ncclEpGroup_test_setTimeoutCycles(group_, default_cycles));
    ll_mask_clean(group_);
    for (int round = 2; round < 5 && !HasFatalFailure(); ++round) {
        run_round(round, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    }
}

// Forwarded scales and DS-FP8 on the compact outputs. In a CFT group forwarded scales take the LSA-CFT kernel
// only and DS-FP8 does not take it.
TEST_P(LlFlatLayoutTest, ScalesFollowTheRows) {
    const bool cft = GetParam().cft != nullptr;
    if (cft && ll_general_cft_requested()) {
        GTEST_SKIP() << "forwarded scales do not run on the general CFT kernel";
    }
    scale_row_bytes_ = kLlFlatScales * sizeof(float);
    create(GetParam(), /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    if (group_ == nullptr) {
        GTEST_SKIP() << "no CFT on this platform";
    }
    create_rank_major();
    run_scales_round(0, NCCL_EP_DISP_QUANT_FWD);
    EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchAlgo(group_), static_cast<int>(expected_dispatch_algo()));
    if (HasFatalFailure() || cft) {
        return;
    }
    run_scales_round(1, NCCL_EP_DISP_QUANT_DS_FP8E3M4);
    EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchAlgo(group_), static_cast<int>(expected_dispatch_algo()));
}

INSTANTIATE_TEST_SUITE_P(Kernels, LlFlatLayoutTest, ::testing::ValuesIn(kLlFlatCases));
INSTANTIATE_TEST_SUITE_P(CftKernels, LlFlatLayoutTest, ::testing::ValuesIn(kLlFlatCftCases));

// The placement of a flat handle without NCCL_EP_LL_FLAT_PLACEMENT, and under NCCL_EP_DETERMINISTIC: run_round
// asserts the recorded placement against expected_flat_placement.
struct LlFlatPlacementCase {
    LlFlatCase kernel;
    const char* deterministic; // NCCL_EP_DETERMINISTIC, nullptr: unset
};

class LlFlatPlacementTest : public LlFlatFixture, public ::testing::WithParamInterface<LlFlatPlacementCase> {};

TEST_P(LlFlatPlacementTest, DispatchCombine) {
    deterministic_ = GetParam().deterministic;
    create(GetParam().kernel, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    if (group_ == nullptr) {
        GTEST_SKIP() << "no CFT on this platform";
    }
    for (int round = 0; round < 3; round++) {
        run_round(round, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    }
}

constexpr LlFlatPlacementCase kLlFlatPlacementCases[] = {
    {{"tma", nullptr, nullptr, nullptr, false}, nullptr},
    {{"simt", nullptr, "2sided", nullptr, false}, nullptr},
    {{"universal", nullptr, "universal", nullptr, false}, nullptr},
    {{"tma", nullptr, nullptr, nullptr, false}, "1"},
    {{"universal", nullptr, "universal", nullptr, false}, "1"},
    {{"universal", "atomic", "universal", nullptr, false}, "1"},
    {{"tma", "atomic", nullptr, nullptr, false}, "1"},
};

// See kLlFlatCftCases: the general CFT kernel takes atomic, the LSA-CFT kernel prefix.
constexpr LlFlatPlacementCase kLlFlatPlacementCftCases[] = {
    {{"tma", nullptr, nullptr, "1", false}, nullptr},
    {{"tma", nullptr, nullptr, "1", false}, "1"},
};

INSTANTIATE_TEST_SUITE_P(Kernels, LlFlatPlacementTest, ::testing::ValuesIn(kLlFlatPlacementCases));
INSTANTIATE_TEST_SUITE_P(CftKernels, LlFlatPlacementTest, ::testing::ValuesIn(kLlFlatPlacementCftCases));

// The LL flat layout is staged: an output window is refused.
TEST_F(LlFlatFixture, RejectsOutputWindow) {
    create(kLlFlatTmaPrefix, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    const size_t bytes = num_slots() * kLlFlatHidden * sizeof(nv_bfloat16);
    void* storage = nullptr;
    ncclWindow_t window{};
    NCCL_ASSERT(ncclMemAlloc(&storage, bytes));
    NCCL_ASSERT(ncclCommWindowRegister(g_comm, storage, bytes, &window, NCCL_WIN_COLL_SYMMETRIC));
    void* const staged = t_recv_tokens_->data;
    t_recv_tokens_->data = storage;
    t_recv_tokens_->win_hdl = window;
    t_recv_tokens_->win_offset = 0;
    EXPECT_EQ(dispatch(/*send_only=*/false, /*with_layout_info=*/true), ncclInvalidUsage);
    t_recv_tokens_->data = staged;
    t_recv_tokens_->win_hdl = ncclWindow_t{};
    NCCL_ASSERT(ncclCommWindowDeregister(g_comm, window));
    NCCL_ASSERT(ncclMemFree(storage));
}

// So is a window on the scale output of a dispatch that forwards scales.
TEST_F(LlFlatFixture, RejectsScalesOutputWindow) {
    scale_row_bytes_ = kLlFlatScales * sizeof(float);
    create(kLlFlatTmaPrefix, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    const size_t bytes = num_slots() * kLlFlatScales * sizeof(float);
    float* d_scales = nullptr;
    void* storage = nullptr;
    ncclWindow_t window{};
    CUDA_ASSERT(cudaMalloc(&d_scales, kLlFlatMaxTokens * kLlFlatScales * sizeof(float)));
    NCCL_ASSERT(ncclMemAlloc(&storage, bytes));
    NCCL_ASSERT(ncclCommWindowRegister(g_comm, storage, bytes, &window, NCCL_WIN_COLL_SYMMETRIC));
    ncclEpTensor_t *t_scales = nullptr, *t_out_scales = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_scales, 2, ncclFloat32, d_scales, kLlFlatMaxTokens, kLlFlatScales));
    t_scales->sizes[0] = static_cast<size_t>(num_tokens_);
    NCCL_ASSERT(epTensorCreate(&t_out_scales, 2, ncclFloat32, storage, num_slots(), kLlFlatScales));
    t_out_scales->win_hdl = window;
    t_out_scales->win_offset = 0;

    ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    ncclEpDispatchConfig_t config = NCCL_EP_DISPATCH_CONFIG_INIT;
    inputs.tokens = t_tokens_;
    inputs.topk_weights = t_weights_;
    inputs.scales = t_scales;
    outputs.tokens = t_recv_tokens_;
    outputs.scales = t_out_scales;
    outputs.topk_weights = t_recv_weights_;
    outputs.topk_idx = t_recv_idx_;
    config.quant_recipe = NCCL_EP_DISP_QUANT_FWD;
    EXPECT_EQ(ncclEpDispatch(handle_, &inputs, &outputs, nullptr, &config, g_stream), ncclInvalidUsage);

    ncclEpTensorDestroy(t_scales);
    ncclEpTensorDestroy(t_out_scales);
    NCCL_ASSERT(ncclCommWindowDeregister(g_comm, window));
    NCCL_ASSERT(ncclMemFree(storage));
    cudaFree(d_scales);
}

// The scale-carrying recipes refuse the rank-major shape of an output and name the 2D one.
TEST_F(LlFlatFixture, RejectsRankMajorScaleShapes) {
    scale_row_bytes_ = kLlFlatScales * sizeof(float);
    create(kLlFlatTmaPrefix, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    float *d_scales = nullptr, *d_out_scales = nullptr;
    uint8_t* d_out_fp8 = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_scales, kLlFlatMaxTokens * kLlFlatScales * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_out_scales, num_slots() * kLlFlatScales * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_out_fp8, num_slots() * kLlFlatHidden));
    ncclEpTensor_t *t_scales = nullptr, *t_out_scales = nullptr, *t_out_scales_3d = nullptr;
    ncclEpTensor_t *t_out_fp8 = nullptr, *t_out_fp8_3d = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_scales, 2, ncclFloat32, d_scales, kLlFlatMaxTokens, kLlFlatScales));
    t_scales->sizes[0] = static_cast<size_t>(num_tokens_);
    NCCL_ASSERT(epTensorCreate(&t_out_scales, 2, ncclFloat32, d_out_scales, num_slots(), kLlFlatScales));
    NCCL_ASSERT(epTensorCreate(
        &t_out_scales_3d, 3, ncclFloat32, d_out_scales, g_nranks, kLlFlatMaxTokens, kLlFlatScales));
    NCCL_ASSERT(epTensorCreate(&t_out_fp8, 2, ncclFloat8e4m3, d_out_fp8, num_slots(), kLlFlatHidden));
    NCCL_ASSERT(
        epTensorCreate(&t_out_fp8_3d, 3, ncclFloat8e4m3, d_out_fp8, g_nranks, kLlFlatMaxTokens, kLlFlatHidden));

    // One dispatch with the recipe and the two outputs: refused with a message that holds `needle`.
    const auto expect_refused = [&](ncclEpDispQuant_t recipe, ncclEpTensor_t* out_tokens,
                                    ncclEpTensor_t* out_scales, const char* needle) {
        ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        ncclEpDispatchConfig_t config = NCCL_EP_DISPATCH_CONFIG_INIT;
        inputs.tokens = t_tokens_;
        inputs.topk_weights = t_weights_;
        if (recipe == NCCL_EP_DISP_QUANT_FWD) {
            inputs.scales = t_scales;
        }
        outputs.tokens = out_tokens;
        outputs.scales = out_scales;
        outputs.topk_weights = t_recv_weights_;
        outputs.topk_idx = t_recv_idx_;
        config.quant_recipe = recipe;
        ::testing::internal::CaptureStderr();
        const ncclResult_t result = ncclEpDispatch(handle_, &inputs, &outputs, nullptr, &config, g_stream);
        const std::string err = ::testing::internal::GetCapturedStderr();
        EXPECT_EQ(result, ncclInvalidArgument) << needle;
        EXPECT_NE(err.find(needle), std::string::npos) << err;
    };
    expect_refused(NCCL_EP_DISP_QUANT_FWD, t_recv_tokens_3d_, t_out_scales, "LL outputs->tokens must be 3D, or 2D");
    expect_refused(NCCL_EP_DISP_QUANT_FWD, t_recv_tokens_, t_out_scales_3d, "LL outputs->scales must be 3D, or 2D");
    expect_refused(NCCL_EP_DISP_QUANT_DS_FP8E3M4, t_out_fp8_3d, t_out_scales,
                   "DS_FP8E3M4 outputs->tokens must match the selected layout");
    expect_refused(NCCL_EP_DISP_QUANT_DS_FP8E3M4, t_out_fp8, t_out_scales_3d,
                   "DS_FP8E3M4 outputs->scales must be FP32 matching the selected layout");

    for (auto* tensor : {t_scales, t_out_scales, t_out_scales_3d, t_out_fp8, t_out_fp8_3d}) {
        ncclEpTensorDestroy(tensor);
    }
    cudaFree(d_scales);
    cudaFree(d_out_scales);
    cudaFree(d_out_fp8);
}

// A group that requires zero-copy takes no flat handle.
TEST_F(LlFlatFixture, RejectsZeroCopyGroup) {
    create_group(kLlFlatTmaPrefix, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_ON);
    ASSERT_NE(group_, nullptr);
    EXPECT_EQ(ncclEpInitHandle(&handle_, group_, NCCL_EP_LAYOUT_FLAT, nullptr, kLlFlatTopK, nullptr),
              ncclInvalidUsage);
    EXPECT_EQ(handle_, nullptr);
    // Nor a compact rank-major one.
    ncclEpHandleConfig_t handle_cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    handle_cfg.dispatch_output_compact = 1;
    EXPECT_EQ(ncclEpInitHandle(&handle_, group_, NCCL_EP_LAYOUT_RANK_MAJOR, &handle_cfg, kLlFlatTopK, nullptr),
              ncclInvalidUsage);
    EXPECT_EQ(handle_, nullptr);
}

TEST_F(LlFlatFixture, RejectsBadTotalCounterAndShape) {
    create(kLlFlatTmaPrefix, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    t_total_->datatype = ncclFloat32;
    EXPECT_EQ(dispatch(/*send_only=*/false, /*with_layout_info=*/true), ncclInvalidArgument);
    t_total_->datatype = ncclInt32;
    // The rank-major shape of the same memory, for dispatch and for combine.
    std::swap(t_recv_tokens_, t_recv_tokens_3d_);
    EXPECT_EQ(dispatch(/*send_only=*/false, /*with_layout_info=*/true), ncclInvalidArgument);
    ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    combine_inputs.tokens = t_recv_tokens_;
    combine_outputs.tokens = t_combined_;
    EXPECT_EQ(ncclEpCombine(handle_, &combine_inputs, &combine_outputs, nullptr, g_stream), ncclInvalidArgument);
    std::swap(t_recv_tokens_, t_recv_tokens_3d_);
}

// The 1-sided pull combine derives remote rows from the rank-major layout: refused for a flat handle.
TEST_F(LlFlatFixture, RejectsOneSidedCombine) {
    create(LlFlatCase{"tma", "prefix", "1sided", nullptr, false}, /*enable_mask=*/false,
           NCCL_EP_ZERO_COPY_AUTO);
    ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    combine_inputs.tokens = t_recv_tokens_;
    combine_outputs.tokens = t_combined_;
    EXPECT_EQ(ncclEpCombine(handle_, &combine_inputs, &combine_outputs, nullptr, g_stream), ncclInvalidArgument);
}

// Where the 1-sided combine would not run at all (here a row that is not a full tile), the request falls back
// to the general kernel for a flat handle as it does for a rank-major one.
TEST_F(LlFlatFixture, OneSidedRequestFallsBackOffTheLsaDomain) {
    create(LlFlatCase{"tma", "prefix", "1sided", nullptr, false}, /*enable_mask=*/false,
           NCCL_EP_ZERO_COPY_AUTO);
    set_hidden(496);
    run_round(0, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
    run_round(1, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);
}

// The placement words carry a stamp of the dispatch epoch, which a resize restarts: the first dispatch after it
// must not take the words of the first dispatch before it. The last rank leaves after one dispatch that gave
// every other rank rows of it; the others shrink the group and dispatch among themselves.
TEST_F(LlFlatFixture, DispatchAfterResize) {
    if (g_nranks < 3) {
        GTEST_SKIP() << "needs two survivors and a leaver";
    }
    // A pinned team size that does not divide the survivors splits them into several LSA teams, and the resize
    // would then also change the kernel family, which is not what this test is about.
    const char* const pinned_team = getenv("NCCL_LSA_TEAM_SIZE");
    if (pinned_team != nullptr && atoi(pinned_team) > 0 && (g_nranks - 1) % atoi(pinned_team) != 0) {
        GTEST_SKIP() << "NCCL_LSA_TEAM_SIZE=" << pinned_team << " does not divide the survivors";
    }
    // The test owns its comms: the group moves from comm_a to comm_b.
    ncclComm_t comm_a = nullptr;
    NCCL_ASSERT(ncclCommSplit(g_comm, 0, g_rank, &comm_a, nullptr));
    elastic_comm_ = comm_a;
    create(kLlFlatTmaPrefix, /*enable_mask=*/true, NCCL_EP_ZERO_COPY_AUTO);
    // Round 1: in round 0 the last rank sends nothing.
    run_round(1, /*send_only=*/false, /*with_layout_info=*/true, ncclInt32);

    const int leaver = g_nranks - 1;
    const bool leaving = g_rank == leaver;
    ncclComm_t comm_b = nullptr;
    NCCL_ASSERT(ncclCommSplit(g_comm, leaving ? NCCL_SPLIT_NOCOLOR : 0, g_rank, &comm_b, nullptr));
    if (leaving) {
        NCCL_ASSERT(ncclEpGroupLeave(group_, nullptr, g_stream));
    } else {
        NCCL_ASSERT(ncclEpGroupPrepareResize(group_, comm_b, nullptr));
        NCCL_ASSERT(ncclEpGroupFinishResize(group_, nullptr, g_stream));
        num_dst_ranks_ = leaver;
        set_round(2);
        prepare_outputs();
        NCCL_ASSERT(dispatch(/*send_only=*/false, /*with_layout_info=*/true));
        NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        check_dispatch(/*with_layout_info=*/true, ncclInt32, leaver, /*check_ids=*/true);
        combine(leaver);
    }
    // The handle and the group go before their comms.
    NCCL_ASSERT(ncclEpHandleDestroy(handle_));
    handle_ = nullptr;
    NCCL_ASSERT(ncclEpGroupDestroy(group_));
    group_ = nullptr;
    NCCL_ASSERT(ncclCommDestroy(comm_a));
    if (!leaving) {
        NCCL_ASSERT(ncclCommDestroy(comm_b));
    }
}

// An attention-FFN split group takes rank-major handles with fixed blocks only.
TEST(LlFlatAfd, RejectsFlatHandle) {
    if (g_nranks < 4 || g_nranks % 2 != 0) {
        GTEST_SKIP() << "needs an even number of at least four ranks";
    }
    ncclEpGroupConfig_t group_cfg = NCCL_EP_GROUP_CONFIG_INIT;
    group_cfg.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    group_cfg.num_attn_ranks = static_cast<unsigned int>(g_nranks / 2);
    group_cfg.num_experts = static_cast<unsigned int>(g_nranks / 2 * 4);  // AFD needs more experts than ranks
    group_cfg.max_dispatch_tokens_per_rank = kLlFlatMaxTokens;
    group_cfg.max_recv_tokens_per_rank = static_cast<unsigned int>(g_nranks * kLlFlatMaxTokens);
    group_cfg.max_token_bytes = kLlFlatHidden * sizeof(nv_bfloat16);
    group_cfg.rdma_buffer_size = NCCL_EP_AUTO;
    group_cfg.num_qp_per_rank = 1;
    group_cfg.num_channels = NCCL_EP_AUTO;
    ncclEpGroup_t group = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&group, g_comm, &group_cfg));
    ncclEpHandle_t handle = nullptr;
    EXPECT_EQ(ncclEpInitHandle(&handle, group, NCCL_EP_LAYOUT_FLAT, nullptr, kLlFlatTopK, nullptr), ncclInvalidUsage);
    EXPECT_EQ(handle, nullptr);
    // Nor a compact rank-major one.
    ncclEpHandleConfig_t handle_cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    handle_cfg.dispatch_output_compact = 1;
    EXPECT_EQ(ncclEpInitHandle(&handle, group, NCCL_EP_LAYOUT_RANK_MAJOR, &handle_cfg, kLlFlatTopK, nullptr),
              ncclInvalidArgument);
    EXPECT_EQ(handle, nullptr);
    NCCL_ASSERT(ncclEpGroupDestroy(group));
}

// dispatch_output_compact is for LL rank-major handles only.
TEST_F(LlFlatFixture, RejectsCompactOnOtherLayouts) {
    create(kLlFlatTmaPrefix, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    ncclEpHandleConfig_t handle_cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    handle_cfg.dispatch_output_compact = 1;
    for (const ncclEpLayout_t layout : {NCCL_EP_LAYOUT_EXPERT_MAJOR, NCCL_EP_LAYOUT_FLAT}) {
        ncclEpHandle_t handle = nullptr;
        EXPECT_EQ(ncclEpInitHandle(&handle, group_, layout, &handle_cfg, kLlFlatTopK, nullptr), ncclInvalidArgument);
        EXPECT_EQ(handle, nullptr);
    }
}

// src_rank_offsets must hold one int32 per rank.
TEST_F(LlFlatFixture, RejectsShortOffsets) {
    create(kLlRankOrderTma, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    t_offsets_->sizes[0] = static_cast<size_t>(g_nranks - 1);
    EXPECT_EQ(dispatch(/*send_only=*/false, /*with_layout_info=*/true), ncclInvalidArgument);
    // Nor more: the shape rule of src_rank_counters.
    t_offsets_->sizes[0] = static_cast<size_t>(g_nranks + 1);
    EXPECT_EQ(dispatch(/*send_only=*/false, /*with_layout_info=*/true), ncclInvalidArgument);
    t_offsets_->sizes[0] = static_cast<size_t>(g_nranks);
    t_offsets_->datatype = ncclInt64;
    EXPECT_EQ(dispatch(/*send_only=*/false, /*with_layout_info=*/true), ncclInvalidArgument);
    t_offsets_->datatype = ncclInt32;
}

// A handle config of the size before dispatch_output_compact: the flag is not read. A flat handle would refuse it.
TEST_F(LlFlatFixture, OldSizeHandleConfigIgnoresCompact) {
    create(kLlFlatTmaPrefix, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    ncclEpHandleConfig_t handle_cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    handle_cfg.size = NCCL_EP_HANDLE_CONFIG_V1_SIZE;
    handle_cfg.dispatch_output_compact = 1;
    ncclEpHandle_t handle = nullptr;
    EXPECT_EQ(ncclEpInitHandle(&handle, group_, NCCL_EP_LAYOUT_FLAT, &handle_cfg, kLlFlatTopK, nullptr), ncclSuccess);
    if (handle != nullptr) {
        NCCL_ASSERT(ncclEpHandleDestroy(handle));
    }
}

// A layout info of the size before src_rank_offsets: dispatch does not read the field and leaves the tensor alone.
TEST_F(LlFlatFixture, OldSizeLayoutInfoIgnoresOffsets) {
    create(kLlRankOrderTma, /*enable_mask=*/false, NCCL_EP_ZERO_COPY_AUTO);
    set_round(0);
    prepare_outputs();
    ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    inputs.tokens = t_tokens_;
    inputs.topk_weights = t_weights_;
    outputs.tokens = t_recv_tokens_;
    outputs.topk_weights = t_recv_weights_;
    outputs.topk_idx = t_recv_idx_;
    layout_info.size = NCCL_EP_LAYOUT_INFO_V2_SIZE;
    layout_info.src_rank_counters = t_counters_;
    layout_info.src_rank_offsets = t_offsets_;
    NCCL_ASSERT(ncclEpDispatch(handle_, &inputs, &outputs, &layout_info, nullptr, g_stream));
    NCCL_ASSERT(ncclEpComplete(handle_, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    std::vector<int32_t> offsets(g_nranks);
    CUDA_ASSERT(cudaMemcpy(offsets.data(), d_offsets_, offsets.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int src = 0; src < g_nranks; ++src) {
        EXPECT_EQ(offsets[src], static_cast<int32_t>(0xa5a5a5a5u)) << "src_rank_offsets of source rank " << src;
    }
    // Complete the round on every rank.
    combine(/*masked_rank=*/-1);
}

}  // namespace

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    if (!ep_bootstrap(argc, argv, "te_ep_layout_uid")) return 0;
    int ret = RUN_ALL_TESTS();
    ep_teardown();
    return ret;
}
