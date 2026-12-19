/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tests for the HT recv-overflow policy (ncclEpGroupConfig_t::overflow_policy).
 *
 * Default policy (NCCL_EP_OVERFLOW_AUTO, resolving to TRAP) device-traps when a rank receives
 * more tokens than max_recv_tokens_per_rank. NCCL_EP_OVERFLOW_DROP instead drops
 * the overflowing tokens and lets dispatch + combine continue without a hard
 * error, reporting the true (pre-drop) recv total via recv_total_counter.
 *
 * Recipe (4 ranks, FLAT layout):
 *   - Build a group with overflow_policy = NCCL_EP_OVERFLOW_DROP and a recv
 *     budget (kDropRecvBudget) smaller than the worst-case incoming load.
 *   - Route every token on every rank to global expert 0 (rank 0, local 0), so
 *     rank 0 receives nranks * kNumTokens tokens — far above the budget — while
 *     the other ranks receive none.
 *   - ncclEpUpdateHandle must NOT trap; recv_total_counter on rank 0 reports the
 *     true total, and the internal recv count is clamped to the budget.
 *   - A full dispatch -> complete -> combine cycle must complete with cudaSuccess.
 *
 * The FAIL path is intentionally not exercised here: a device __trap() aborts the
 * whole process, which cannot be asserted in-process.
 */

#include "test_common.h"
#include "../nccl_ep_test_internal.h"
#include "nccl_ep/common.hpp"

#include <cmath>
#include <numeric>
#include <set>

// Recv budget for the drop group. Must be >= max_dispatch_tokens_per_rank
// (kNumTokens) per ncclEpCreateGroup's HT constraint. Chosen below the
// all-to-expert-0 load (g_nranks * kNumTokens) so the test forces an overflow
// whenever run with >= 3 ranks (run_tests.sh uses 4).
static constexpr unsigned int kDropRecvBudget = 8;

// Drop-policy group, created collectively in main() on g_comm.
static ncclEpGroup_t g_ep_group_drop = nullptr;
// Expert-major drop-policy group forced onto the non-permute (nvlink_dup) EM path,
// so the EM scan owns the s2d and must clear the combine gate itself. Created in
// main() with NCCL_EP_HT_EM_NVLINK_DUP=1.
static ncclEpGroup_t g_ep_group_em_drop = nullptr;

class HtOverflowDropTest : public ::testing::Test {
protected:
    int64_t*        d_topk_ = nullptr;   // [kNumTokens, kTopK], all routed to expert 0
    ncclEpTensor_t* t_topk_ = nullptr;

    void SetUp() override {
        CUDA_ASSERT(cudaMalloc(&d_topk_, kNumTokens * kTopK * sizeof(int64_t)));
        int64_t h[kNumTokens * kTopK] = {0};  // every token -> global expert 0
        CUDA_ASSERT(cudaMemcpy(d_topk_, h, sizeof(h), cudaMemcpyHostToDevice));
        NCCL_ASSERT(epTensorCreate(&t_topk_, 2, ncclInt64, d_topk_, kNumTokens, kTopK));
    }

    void TearDown() override {
        if (t_topk_) ncclEpTensorDestroy(t_topk_);
        if (d_topk_) cudaFree(d_topk_);
    }
};

// Dispatch + combine continue (no trap / no CUDA error) when a rank overflows
// its recv budget under NCCL_EP_OVERFLOW_DROP, and the drop is accounted for.
TEST_F(HtOverflowDropTest, DispatchCombineContinueOnOverflow) {
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, g_ep_group_drop, NCCL_EP_LAYOUT_FLAT,
                                 /*config=*/nullptr, kTopK, /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);

    // recv_total_counter: true (pre-drop) per-rank recv total, written by the
    // scan at handle update, or fused metadata at dispatch.
    int32_t* d_recv_total = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_recv_total, sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_recv_total, 0, sizeof(int32_t)));
    ncclEpTensor_t* t_recv_total = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_recv_total, 1, ncclInt32, d_recv_total, 1));

    // expert_counters: Flat per-expert hit counts (see ncclEpLayoutInfo_t). Poisoned so an
    // unwritten tensor cannot pass.
    const int E_local = kNumExperts / g_nranks;
    int32_t* d_expert_cnt = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_expert_cnt, E_local * sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_expert_cnt, 0xA5, E_local * sizeof(int32_t)));
    ncclEpTensor_t* t_expert_cnt = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_expert_cnt, 1, ncclInt32, d_expert_cnt, E_local));

    ncclEpLayoutInfo_t li = NCCL_EP_LAYOUT_INFO_INIT;
    li.recv_total_counter = t_recv_total;
    li.expert_counters = t_expert_cnt;

    // Use the same case for scan and fused metadata, without duplicating the test.
    const bool fused = ht_pull_push_active() && !ht_em_local_dup_active() && !ht_em_nvlink_dup_active() &&
                       !ht_ag_scan_mode_active() && !ht_count_unfused_active() &&
                       ncclEpHandle_test_getNRanksPerNode(h) == g_nranks;
    NCCL_ASSERT(ncclEpUpdateHandle(h, t_topk_, fused ? nullptr : &li, g_stream));
    EXPECT_EQ(ht_count_fused_active(h), fused);
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": ncclEpUpdateHandle trapped on recv overflow; "
           "NCCL_EP_OVERFLOW_DROP should drop tokens instead of __trap().";

    // All tokens route to global expert 0 (rank 0). Rank 0 receives every token;
    // all other ranks receive none.
    const int32_t expected_true_total = (g_rank == 0) ? (g_nranks * kNumTokens) : 0;
    // Verify the test actually forces an overflow on rank 0.
    if (g_rank == 0) {
        ASSERT_GT(expected_true_total, static_cast<int32_t>(kDropRecvBudget))
            << "Test misconfigured: recv budget must be below total arriving tokens.";
    }
    const int32_t expected_kept =
        (static_cast<unsigned>(expected_true_total) > kDropRecvBudget)
            ? static_cast<int32_t>(kDropRecvBudget)
            : expected_true_total;

    if (!fused) {
        int32_t h_recv_total = -1;
        CUDA_ASSERT(cudaMemcpy(&h_recv_total, d_recv_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
        EXPECT_EQ(h_recv_total, expected_true_total)
            << "Rank " << g_rank << ": recv_total_counter should report the true "
               "pre-drop recv total so callers can detect dropped tokens.";

        // Internal recv count is clamped to the budget (overflow tokens dropped).
        unsigned int num_recv = 0;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
        EXPECT_EQ(num_recv, static_cast<unsigned int>(expected_kept))
            << "Rank " << g_rank << ": internal recv count must be clamped to "
               "max_recv_tokens_per_rank on overflow.";

    }

    // Every token hits local expert 0 of rank 0 only. The handle-time Flat count is pre-drop on
    // every path (see ncclEpLayoutInfo_t::expert_counters); the dispatch-time count is delivered.
    auto expect_expert_counts = [&](int32_t expected_e0, const char* stage) {
        std::vector<int32_t> h_cnt(E_local);
        CUDA_ASSERT(cudaMemcpy(h_cnt.data(), d_expert_cnt, E_local * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int e = 0; e < E_local; ++e) {
            const int32_t expected = (g_rank == 0 && e == 0) ? expected_e0 : 0;
            EXPECT_EQ(h_cnt[e], expected)
                << "Rank " << g_rank << " local expert " << e << " expert_counters at " << stage;
        }
    };
    if (!fused) {
        expect_expert_counts(expected_true_total, "UpdateHandle");
        CUDA_ASSERT(cudaMemset(d_expert_cnt, 0xA5, E_local * sizeof(int32_t)));
    }

    // ── Forward dispatch ──────────────────────────────────────────────────────
    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    for (int i = 0; i < kNumTokens; ++i) {
        float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
    }
    std::vector<float> h_w(kNumTokens * kTopK, 1.0f);

    nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
    float       *d_w = nullptr, *d_recv_w = nullptr;
    int64_t     *d_recv_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok,      kNumTokens       * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv,     kDropRecvBudget  * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_recv, 0,   kDropRecvBudget  * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w,        kNumTokens       * kTopK   * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w,   kDropRecvBudget  * kTopK   * sizeof(float)));
    CUDA_ASSERT(cudaMemset(d_recv_w, 0, kDropRecvBudget  * kTopK   * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_idx, kDropRecvBudget  * kTopK   * sizeof(int64_t)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(),
                           kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(),
                           kNumTokens * kTopK * sizeof(float), cudaMemcpyHostToDevice));

    ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr,
                   *t_w = nullptr, *t_recv_w = nullptr, *t_recv_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok,      2, ncclBfloat16, d_tok,      kNumTokens,      kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv,     2, ncclBfloat16, d_recv,     kDropRecvBudget, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w,        2, ncclFloat32,  d_w,        kNumTokens,      kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w,   2, ncclFloat32,  d_recv_w,   kDropRecvBudget, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_idx, 2, ncclInt64,    d_recv_idx, kDropRecvBudget, kTopK));

    ncclEpDispatchInputs_t  d_in  = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens        = t_tok;
    d_in.topk_weights  = t_w;
    d_out.tokens       = t_recv;
    d_out.topk_weights = t_recv_w;
    d_out.topk_idx     = t_recv_idx;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;

    // Dispatch-time layout_info: the count path recounts the delivered (post-drop) per-expert
    // hits from the kept LERM rows; other paths leave the tensor untouched.
    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, &li, &dcfg, g_stream), ncclSuccess);
    EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": dispatch must complete cleanly after dropping "
           "overflow tokens (got CUDA error "
        << cudaGetErrorName(cudaGetLastError()) << ").";
    if (fused || ht_count_mode_active(h)) {
        expect_expert_counts(expected_kept, "dispatch");
    }

    int32_t h_recv_total = -1;
    CUDA_ASSERT(cudaMemcpy(&h_recv_total, d_recv_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_recv_total, expected_true_total)
        << "Rank " << g_rank << ": recv_total_counter should report the true "
           "pre-drop recv total so callers can detect dropped tokens.";

    // Internal recv count is clamped to the budget (overflow tokens dropped).
    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(num_recv, static_cast<unsigned int>(expected_kept))
        << "Rank " << g_rank << ": internal recv count must be clamped to "
           "max_recv_tokens_per_rank on overflow.";

    // ── Forward combine (round-trip back to the senders) ──────────────────────
    nv_bfloat16* d_combined = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_combined, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_combined, 0, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    ncclEpTensor_t* t_combined = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_combined, 2, ncclBfloat16, d_combined, kNumTokens, kHidden));

    ncclEpCombineInputs_t  c_in  = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
    c_in.tokens   = t_recv;       // expert outputs (identity here)
    c_out.tokens  = t_combined;
    ncclEpCombineConfig_t ccfg = NCCL_EP_COMBINE_CONFIG_INIT;

    EXPECT_EQ(ncclEpCombine(h, &c_in, &c_out, &ccfg, g_stream), ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": combine must complete cleanly after a dropping "
           "dispatch (got CUDA error "
        << cudaGetErrorName(cudaGetLastError()) << ").";

    // Rank-major DROP retains a prefix of source rows. Checking every output
    // catches stale staging reads for dropped tokens as well as missing survivors.
    std::vector<nv_bfloat16> combined(kNumTokens * kHidden);
    CUDA_ASSERT(cudaMemcpy(combined.data(), d_combined,
                           combined.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int t = 0; t < kNumTokens; ++t) {
        const int source_row = g_rank * kNumTokens + t;
        const float expected = source_row < static_cast<int>(kDropRecvBudget)
                                   ? static_cast<float>(source_row + 1) : 0.0f;
        for (int d = 0; d < kHidden; ++d) {
            EXPECT_EQ(__bfloat162float(combined[t * kHidden + d]), expected)
                << "source rank " << g_rank << " token " << t << " column " << d;
        }
    }

    // ── Cleanup ───────────────────────────────────────────────────────────────
    ncclEpTensorDestroy(t_combined);
    cudaFree(d_combined);
    ncclEpTensorDestroy(t_recv_idx);
    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    cudaFree(d_recv_idx);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    cudaFree(d_recv);
    cudaFree(d_tok);
    ncclEpTensorDestroy(t_expert_cnt);
    cudaFree(d_expert_cnt);
    ncclEpTensorDestroy(t_recv_total);
    cudaFree(d_recv_total);
    (void)ncclEpHandleDestroy(h);
}

// Fused count path under a real overflow: no layout info at UpdateHandle, so the dispatch MAP
// warps build the maps and publish the pre-drop total, and the LERM recount reports the
// delivered (post-drop) per-expert hits. Replayed from a CUDA graph so the captured memset
// before the recount is exercised too.
TEST_F(HtOverflowDropTest, FlatFusedDropRecount) {
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, g_ep_group_drop, NCCL_EP_LAYOUT_FLAT,
                                 /*config=*/nullptr, kTopK, /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);
    NCCL_ASSERT(ncclEpUpdateHandle(h, t_topk_, nullptr, g_stream));
    if (!ht_count_fused_active(h)) {
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        (void)ncclEpHandleDestroy(h);
        GTEST_SKIP() << "fused count mode only";
    }
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));

    const int E_local = kNumExperts / g_nranks;
    const int32_t expected_true_total = (g_rank == 0) ? (g_nranks * kNumTokens) : 0;
    const int32_t expected_kept =
        (static_cast<unsigned>(expected_true_total) > kDropRecvBudget)
            ? static_cast<int32_t>(kDropRecvBudget)
            : expected_true_total;
    if (g_rank == 0) {
        ASSERT_GT(expected_true_total, static_cast<int32_t>(kDropRecvBudget));
    }

    int32_t* d_total = nullptr;
    int32_t* d_cnt = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int32_t)));
    CUDA_ASSERT(cudaMalloc(&d_cnt, E_local * sizeof(int32_t)));
    ncclEpTensor_t* t_total = nullptr;
    ncclEpTensor_t* t_cnt = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt32, d_total, 1));
    NCCL_ASSERT(epTensorCreate(&t_cnt, 1, ncclInt32, d_cnt, E_local));
    ncclEpLayoutInfo_t li = NCCL_EP_LAYOUT_INFO_INIT;
    li.recv_total_counter = t_total;
    li.expert_counters = t_cnt;

    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden, __float2bfloat16(1.0f));
    std::vector<float> h_w(kNumTokens * kTopK, 1.0f);
    nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
    float *d_w = nullptr, *d_recv_w = nullptr;
    int64_t* d_recv_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv, kDropRecvBudget * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w, kNumTokens * kTopK * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w, kDropRecvBudget * kTopK * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_idx, kDropRecvBudget * kTopK * sizeof(int64_t)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr, *t_w = nullptr, *t_recv_w = nullptr, *t_recv_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, kDropRecvBudget, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_w, kNumTokens, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 2, ncclFloat32, d_recv_w, kDropRecvBudget, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_idx, 2, ncclInt64, d_recv_idx, kDropRecvBudget, kTopK));

    ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens = t_tok;
    d_in.topk_weights = t_w;
    d_out.tokens = t_recv;
    d_out.topk_weights = t_recv_w;
    d_out.topk_idx = t_recv_idx;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;

    auto poison = [&]() {
        CUDA_ASSERT(cudaMemset(d_total, 0xA5, sizeof(int32_t)));
        CUDA_ASSERT(cudaMemset(d_cnt, 0xA5, E_local * sizeof(int32_t)));
    };
    auto expect_published = [&](const char* stage) {
        int32_t h_total = -1;
        std::vector<int32_t> h_cnt(E_local);
        CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(h_cnt.data(), d_cnt, E_local * sizeof(int32_t), cudaMemcpyDeviceToHost));
        EXPECT_EQ(h_total, expected_true_total) << "Rank " << g_rank << " pre-drop total at " << stage;
        for (int e = 0; e < E_local; ++e) {
            const int32_t expected = (g_rank == 0 && e == 0) ? expected_kept : 0;
            EXPECT_EQ(h_cnt[e], expected) << "Rank " << g_rank << " local expert " << e << " delivered at " << stage;
        }
        unsigned int num_recv = 0;
        NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
        EXPECT_EQ(num_recv, static_cast<unsigned int>(expected_kept)) << "Rank " << g_rank << " at " << stage;
    };

    poison();
    NCCL_ASSERT(ncclEpDispatch(h, &d_in, &d_out, &li, &dcfg, g_stream));
    NCCL_ASSERT(ncclEpComplete(h, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    expect_published("first dispatch");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed));
    NCCL_ASSERT(ncclEpDispatch(h, &d_in, &d_out, &li, &dcfg, g_stream));
    NCCL_ASSERT(ncclEpComplete(h, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
    CUDA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
        poison();
        CUDA_ASSERT(cudaGraphLaunch(exec, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        expect_published(replay == 0 ? "first replay" : "second replay");
    }
    CUDA_ASSERT(cudaGraphExecDestroy(exec));
    CUDA_ASSERT(cudaGraphDestroy(graph));

    ncclEpTensorDestroy(t_recv_idx);
    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    ncclEpTensorDestroy(t_cnt);
    ncclEpTensorDestroy(t_total);
    cudaFree(d_recv_idx);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    cudaFree(d_recv);
    cudaFree(d_tok);
    cudaFree(d_cnt);
    cudaFree(d_total);
    NCCL_ASSERT(ncclEpHandleDestroy(h));
}

// The dispatch output (recv_x) must be at least max_recv_tokens_per_rank rows;
// an undersized buffer is rejected with ncclInvalidArgument before any kernel runs.
TEST_F(HtOverflowDropTest, UndersizedRecvOutputRejected) {
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, g_ep_group_drop, NCCL_EP_LAYOUT_FLAT,
                                 /*config=*/nullptr, kTopK, /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);
    NCCL_ASSERT(ncclEpUpdateHandle(h, t_topk_, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));

    // recv_x with one fewer row than the budget.
    const unsigned int undersized = kDropRecvBudget - 1;
    nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
    float       *d_w = nullptr, *d_recv_w = nullptr;
    int64_t     *d_recv_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok,      kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv,     undersized * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w,        kNumTokens * kTopK   * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w,   undersized * kTopK   * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_idx, undersized * kTopK   * sizeof(int64_t)));

    ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr,
                   *t_w = nullptr, *t_recv_w = nullptr, *t_recv_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok,      2, ncclBfloat16, d_tok,      kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv,     2, ncclBfloat16, d_recv,     undersized, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w,        2, ncclFloat32,  d_w,        kNumTokens, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w,   2, ncclFloat32,  d_recv_w,   undersized, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_idx, 2, ncclInt64,    d_recv_idx, undersized, kTopK));

    ncclEpDispatchInputs_t  d_in  = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens        = t_tok;
    d_in.topk_weights  = t_w;
    d_out.tokens       = t_recv;
    d_out.topk_weights = t_recv_w;
    d_out.topk_idx     = t_recv_idx;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;

    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclInvalidArgument)
        << "Rank " << g_rank << ": dispatch must reject a recv_x smaller than "
           "max_recv_tokens_per_rank.";

    ncclEpTensorDestroy(t_recv_idx);
    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    cudaFree(d_recv_idx);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    cudaFree(d_recv);
    cudaFree(d_tok);
    (void)ncclEpHandleDestroy(h);
}

// EM path: an undersized recv_x is rejected with ncclInvalidArgument (same host-side
// validation as FLAT; confirms the check is not gated on overflow_policy).
TEST_F(HtOverflowDropTest, EmUndersizedRecvOutputRejected) {
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, g_ep_group_em_drop, NCCL_EP_LAYOUT_EXPERT_MAJOR,
                                 /*config=*/nullptr, kTopK, /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);
    NCCL_ASSERT(ncclEpUpdateHandle(h, t_topk_, nullptr, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));

    const unsigned int undersized = kDropRecvBudget - 1;
    const size_t recv_bytes = static_cast<size_t>(undersized) * kHidden * sizeof(nv_bfloat16);
    nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
    float       *d_w = nullptr, *d_recv_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok,      kNumTokens * kHidden * sizeof(nv_bfloat16)));
    NCCL_ASSERT(ncclMemAlloc(reinterpret_cast<void**>(&d_recv), recv_bytes));
    CUDA_ASSERT(cudaMalloc(&d_w,        kNumTokens * kTopK   * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w,   undersized           * sizeof(float)));

    ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr, *t_w = nullptr, *t_recv_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok,    2, ncclBfloat16, d_tok,    kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv,   2, ncclBfloat16, /*data=*/nullptr, undersized, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w,      2, ncclFloat32,  d_w,      kNumTokens, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32,  d_recv_w, undersized));

    ncclWindow_t recv_win{};
    NCCL_ASSERT(ncclCommWindowRegister(g_comm, d_recv, recv_bytes, &recv_win, NCCL_WIN_COLL_SYMMETRIC));
    t_recv->win_hdl    = recv_win;
    t_recv->win_offset = 0;

    ncclEpDispatchInputs_t  d_in  = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens       = t_tok;
    d_in.topk_weights = t_w;
    d_out.tokens      = t_recv;
    d_out.topk_weights = t_recv_w;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;

    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclInvalidArgument)
        << "Rank " << g_rank << ": EM dispatch must reject a recv_x smaller than "
           "max_recv_tokens_per_rank.";

    (void)ncclCommWindowDeregister(g_comm, recv_win);
    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    ncclMemFree(d_recv);
    cudaFree(d_tok);
    (void)ncclEpHandleDestroy(h);
}

// EM path: an expert_offsets tensor shorter than num_local_experts is rejected at UpdateHandle, and a
// longer one is accepted without a total entry.
TEST_F(HtOverflowDropTest, EmExpertOffsetsLengthValidated) {
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, g_ep_group_em_drop, NCCL_EP_LAYOUT_EXPERT_MAJOR,
                                 /*config=*/nullptr, kTopK, /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);

    const int E_local = kNumExperts / g_nranks;
    ASSERT_GT(E_local, 1);
    int32_t* d_off = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_off, (E_local + 2) * sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_off, -1, (E_local + 2) * sizeof(int32_t)));

    ncclEpTensor_t* t_short = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_short, 1, ncclInt32, d_off, E_local - 1));
    ncclEpLayoutInfo_t li = NCCL_EP_LAYOUT_INFO_INIT;
    li.expert_offsets = t_short;
    EXPECT_EQ(ncclEpUpdateHandle(h, t_topk_, &li, g_stream), ncclInvalidArgument)
        << "Rank " << g_rank << ": expert_offsets with fewer than num_local_experts entries must be rejected.";

    ncclEpTensor_t* t_long = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_long, 1, ncclInt32, d_off, E_local + 2));
    li.expert_offsets = t_long;
    NCCL_ASSERT(ncclEpUpdateHandle(h, t_topk_, &li, g_stream));
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    int32_t h_off[2] = {-1, -1};
    CUDA_ASSERT(cudaMemcpy(h_off, d_off + E_local, sizeof(h_off), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_off[0], -1) << "Rank " << g_rank << ": no total entry for a longer tensor.";
    EXPECT_EQ(h_off[1], -1);

    ncclEpTensorDestroy(t_long);
    ncclEpTensorDestroy(t_short);
    cudaFree(d_off);
    (void)ncclEpHandleDestroy(h);
}

// Same overflow recipe on the non-permute expert-major path (nvlink_dup, zero_copy):
// the EM scan writes the authoritative s2d and must clear rdma_to_attn_map for any
// send token whose every local-expert slot was dropped, so combine's producer and
// consumer skip it in lockstep instead of deadlocking. recv slots index the
// window-backed recv buffer directly, so a slot past the budget is dropped rather
// than written out of bounds.
TEST_F(HtOverflowDropTest, EmDispatchCombineContinueOnOverflow) {
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, g_ep_group_em_drop, NCCL_EP_LAYOUT_EXPERT_MAJOR,
                                 /*config=*/nullptr, kTopK, /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);

    int32_t* d_recv_total = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_recv_total, sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_recv_total, 0, sizeof(int32_t)));
    ncclEpTensor_t* t_recv_total = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_recv_total, 1, ncclInt32, d_recv_total, 1));

    const int E_local = kNumExperts / g_nranks;
    int32_t* d_off = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_off, (E_local + 1) * sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_off, -1, (E_local + 1) * sizeof(int32_t)));
    ncclEpTensor_t* t_off = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_off, 1, ncclInt32, d_off, E_local + 1));

    ncclEpLayoutInfo_t li = NCCL_EP_LAYOUT_INFO_INIT;
    li.recv_total_counter = t_recv_total;
    li.expert_offsets = t_off;

    NCCL_ASSERT(ncclEpUpdateHandle(h, t_topk_, &li, g_stream));
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": EM ncclEpUpdateHandle trapped on recv overflow.";

    // All tokens route to global expert 0 (rank 0, local expert 0). Rank 0's local
    // expert 0 receives every token; the EM padded total (align=1) equals that load.
    const int32_t expected_true_total = (g_rank == 0) ? (g_nranks * kNumTokens) : 0;
    // Verify the test actually forces an overflow on rank 0.
    if (g_rank == 0) {
        ASSERT_GT(expected_true_total, static_cast<int32_t>(kDropRecvBudget))
            << "Test misconfigured: recv budget must be below total arriving tokens.";
    }
    const int32_t expected_kept =
        (static_cast<unsigned>(expected_true_total) > kDropRecvBudget)
            ? static_cast<int32_t>(kDropRecvBudget)
            : expected_true_total;

    int32_t h_recv_total = -1;
    CUDA_ASSERT(cudaMemcpy(&h_recv_total, d_recv_total, sizeof(int32_t), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_recv_total, expected_true_total)
        << "Rank " << g_rank << ": EM recv_total_counter should report the true "
           "pre-drop recv total.";
    int32_t h_off_total = -1;
    CUDA_ASSERT(cudaMemcpy(&h_off_total, d_off + E_local, sizeof(int32_t), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_off_total, expected_kept) << "Rank " << g_rank << ": expert_offsets total entry";

    unsigned int num_recv = 0;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(num_recv, static_cast<unsigned int>(expected_kept))
        << "Rank " << g_rank << ": EM internal recv count must be clamped to the budget.";

    // ── Forward dispatch (expert-major: 1-D recv weights, no topk_idx).
    // recv buffer is a symmetric window (zero_copy requires window-backed recv_x).
    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    for (int i = 0; i < kNumTokens; ++i) {
        float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
    }
    std::vector<float> h_w(kNumTokens * kTopK, 1.0f);

    const size_t recv_bytes = static_cast<size_t>(kDropRecvBudget) * kHidden * sizeof(nv_bfloat16);
    nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
    float       *d_w = nullptr, *d_recv_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok,      kNumTokens      * kHidden * sizeof(nv_bfloat16)));
    NCCL_ASSERT(ncclMemAlloc(reinterpret_cast<void**>(&d_recv), recv_bytes));
    CUDA_ASSERT(cudaMemset(d_recv, 0,   recv_bytes));
    CUDA_ASSERT(cudaMalloc(&d_w,        kNumTokens      * kTopK   * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w,   kDropRecvBudget          * sizeof(float)));
    CUDA_ASSERT(cudaMemset(d_recv_w, 0, kDropRecvBudget          * sizeof(float)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(),
                           kNumTokens * kHidden * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(),
                           kNumTokens * kTopK * sizeof(float), cudaMemcpyHostToDevice));

    ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr, *t_w = nullptr, *t_recv_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok,    2, ncclBfloat16, d_tok,    kNumTokens,      kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv,   2, ncclBfloat16, /*data=*/nullptr, kDropRecvBudget, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w,      2, ncclFloat32,  d_w,      kNumTokens,      kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32,  d_recv_w, kDropRecvBudget));

    // Window-register the recv buffer; the same window backs dispatch output and
    // combine input.
    ncclWindow_t recv_win{};
    NCCL_ASSERT(ncclCommWindowRegister(g_comm, d_recv, recv_bytes, &recv_win, NCCL_WIN_COLL_SYMMETRIC));
    t_recv->win_hdl    = recv_win;
    t_recv->win_offset = 0;

    ncclEpDispatchInputs_t  d_in  = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens        = t_tok;
    d_in.topk_weights  = t_w;
    d_out.tokens       = t_recv;
    d_out.topk_weights = t_recv_w;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;

    // Separate sentinel-filled offsets so a missing dispatch-time write is not hidden by UpdateHandle.
    int32_t* d_disp_off = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_disp_off, (E_local + 1) * sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_disp_off, -1, (E_local + 1) * sizeof(int32_t)));
    ncclEpTensor_t* t_disp_off = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_disp_off, 1, ncclInt32, d_disp_off, E_local + 1));
    ncclEpLayoutInfo_t disp_li = NCCL_EP_LAYOUT_INFO_INIT;
    disp_li.expert_offsets = t_disp_off;

    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, &disp_li, &dcfg, g_stream), ncclSuccess);
    EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": EM dispatch must complete cleanly after dropping "
           "overflow tokens (got CUDA error "
        << cudaGetErrorName(cudaGetLastError()) << ").";
    if (ht_count_mode_active(h)) {
        int32_t h_disp_total = -1;
        CUDA_ASSERT(cudaMemcpy(&h_disp_total, d_disp_off + E_local, sizeof(int32_t), cudaMemcpyDeviceToHost));
        EXPECT_EQ(h_disp_total, expected_kept) << "Rank " << g_rank << ": dispatch-time expert_offsets total entry";
    }

    // ── Forward combine (round-trip back to the senders) ──────────────────────
    nv_bfloat16* d_combined = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_combined, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_combined, 0, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    ncclEpTensor_t* t_combined = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_combined, 2, ncclBfloat16, d_combined, kNumTokens, kHidden));

    ncclEpCombineInputs_t  c_in  = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
    c_in.tokens  = t_recv;       // expert outputs (identity here), window-backed
    c_out.tokens = t_combined;
    ncclEpCombineConfig_t ccfg = NCCL_EP_COMBINE_CONFIG_INIT;

    EXPECT_EQ(ncclEpCombine(h, &c_in, &c_out, &ccfg, g_stream), ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": EM combine must complete cleanly (no deadlock) after a "
           "dropping dispatch (got CUDA error "
        << cudaGetErrorName(cudaGetLastError()) << ").";

    // ── Cleanup ───────────────────────────────────────────────────────────────
    ncclEpTensorDestroy(t_combined);
    cudaFree(d_combined);
    (void)ncclCommWindowDeregister(g_comm, recv_win);
    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    ncclMemFree(d_recv);
    cudaFree(d_tok);
    ncclEpTensorDestroy(t_disp_off);
    cudaFree(d_disp_off);
    ncclEpTensorDestroy(t_off);
    cudaFree(d_off);
    ncclEpTensorDestroy(t_recv_total);
    cudaFree(d_recv_total);
    (void)ncclEpHandleDestroy(h);
}

// EM local-permute + alignment overflow: the padding-driven overrun from the OOB
// report (per-expert alignment padding pushes the padded total past capacity while
// the raw FLAT total still fits). The scan must emit -1 for over-capacity EM slots
// so the permute kernel never writes past the caller buffers (canary-verified),
// published counts/offsets must describe exactly the retained zones, and
// recv_total_counter must still report the true pre-drop padded requirement.
//
// Geometry (4 ranks, 8 experts => 2 local experts on rank 0, top-k 1, align 16,
// capacity 16): every rank routes token i -> global expert i%2, so rank 0 gets
// requested per-expert counts [8, 8] -> padded [16, 16] = 32 > 16, while the raw
// FLAT total is exactly 16 (no FLAT drop). Expert 0 keeps its full zone [0, 16)
// with 8 real rows; expert 1's zone is clamped away and all 8 of its assignments
// (em slots 16..23) must be dropped -- pre-fix these were the OOB writes.
TEST_F(HtOverflowDropTest, EmLocalPermuteAlignedDropNoOob) {
    // Wrong world size is a launch error, not an environment limitation.
    if (g_nranks != 4) {
        GTEST_SKIP() << "requires exactly 4 ranks (8 experts -> 2 per rank), got " << g_nranks;
    }
    constexpr unsigned int kCap = 16;       // recv capacity; multiple of kAlign
    constexpr int kAlign = 16;              // per-expert zone alignment
    constexpr unsigned int kSlack = 64;     // canary rows past the caller buffer
    constexpr int kEpr = 2;                 // local experts on each rank

    // Dedicated non-zero-copy drop group (=> HT EM mode resolves to local-permute).
    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm                    = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts                  = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes              = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size             = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank              = NCCL_EP_AUTO;
    gcfg.num_channels                 = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank     = kCap;
    gcfg.overflow_policy              = NCCL_EP_OVERFLOW_DROP;
    ncclEpGroup_t grp = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&grp, g_comm, &gcfg));

    ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
    hcfg.dispatch_output_per_expert_alignment = kAlign;
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, grp, NCCL_EP_LAYOUT_EXPERT_MAJOR, &hcfg, kTopK,
                                 /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);

    // token i -> global expert i%2 (both hosted on rank 0).
    int64_t h_idx[kNumTokens * kTopK];
    for (int i = 0; i < kNumTokens; ++i) h_idx[i] = i % 2;
    int64_t* d_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_idx, sizeof(h_idx)));
    CUDA_ASSERT(cudaMemcpy(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice));
    ncclEpTensor_t* t_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_idx, 2, ncclInt64, d_idx, kNumTokens, kTopK));

    // Published-layout outputs: padded per-expert counts, padded offsets, true total.
    int32_t *d_cnt = nullptr, *d_off = nullptr, *d_total = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_cnt, kEpr * sizeof(int32_t)));
    CUDA_ASSERT(cudaMalloc(&d_off, (kEpr + 1) * sizeof(int32_t)));
    CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_cnt, -1, kEpr * sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_off, -1, (kEpr + 1) * sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_total, 0, sizeof(int32_t)));
    ncclEpTensor_t *t_cnt = nullptr, *t_off = nullptr, *t_total = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_cnt, 1, ncclInt32, d_cnt, kEpr));
    NCCL_ASSERT(epTensorCreate(&t_off, 1, ncclInt32, d_off, kEpr + 1));
    NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt32, d_total, 1));

    ncclEpLayoutInfo_t li = NCCL_EP_LAYOUT_INFO_INIT;
    li.expert_counters = t_cnt;
    li.expert_offsets = t_off;
    li.recv_total_counter = t_total;

    NCCL_ASSERT(ncclEpUpdateHandle(h, t_idx, &li, g_stream));
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": UpdateHandle trapped on padding-driven overflow";

    // Published layout: retained zones only; counter reports the pre-drop total.
    int32_t h_cnt[kEpr], h_off[kEpr + 1], h_total = -1;
    CUDA_ASSERT(cudaMemcpy(h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(h_off, d_off, sizeof(h_off), cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(h_total), cudaMemcpyDeviceToHost));
    if (g_rank == 0) {
        EXPECT_EQ(h_total, 32) << "true pre-drop padded requirement (2 x align(8,16))";
        EXPECT_EQ(h_cnt[0], 16) << "expert 0 keeps its full padded zone";
        EXPECT_EQ(h_cnt[1], 0) << "expert 1's zone is clamped away";
        EXPECT_EQ(h_off[0], 0);
        EXPECT_EQ(h_off[1], 16) << "expert 1's base clamps to capacity";
        EXPECT_EQ(h_off[2], 16) << "total entry clamps to capacity";
    } else {
        EXPECT_EQ(h_total, 0);
        EXPECT_EQ(h_cnt[0], 0);
        EXPECT_EQ(h_cnt[1], 0);
        EXPECT_EQ(h_off[2], 0);
    }
    unsigned int num_recv = ~0u;
    NCCL_ASSERT(ncclEpHandle_test_getNumRecvTokens(h, &num_recv));
    EXPECT_EQ(num_recv, (g_rank == 0) ? kCap : 0u);

    // Caller buffers with canary slack: rows [kCap, kCap+kSlack) must survive.
    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    std::vector<float> h_w(kNumTokens * kTopK);
    for (int i = 0; i < kNumTokens; ++i) {
        const float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
        h_w[i] = static_cast<float>(g_rank * kNumTokens + i) + 0.5f;
    }
    const size_t recv_rows_alloc = kCap + kSlack;
    nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
    float *d_w = nullptr, *d_recv_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w, kNumTokens * kTopK * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w, recv_rows_alloc * sizeof(float)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16),
                           cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(), kNumTokens * kTopK * sizeof(float),
                           cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemset(d_recv, 0xAB, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_recv_w, 0xAB, recv_rows_alloc * sizeof(float)));

    ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr, *t_w = nullptr, *t_recv_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, kCap, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_w, kNumTokens, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, kCap));

    ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens = t_tok;
    d_in.topk_weights = t_w;
    d_out.tokens = t_recv;
    d_out.topk_weights = t_recv_w;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess);
    EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": dispatch with dropped EM slots must not fault";

    // Readback: rank 0's retained zone has the 8 expert-0 tokens then zero pad;
    // canary rows past the caller buffer are untouched on every rank.
    {
        std::vector<nv_bfloat16> h_recv(recv_rows_alloc * kHidden);
        std::vector<float> h_recv_w(recv_rows_alloc);
        CUDA_ASSERT(cudaMemcpy(h_recv.data(), d_recv,
                               recv_rows_alloc * kHidden * sizeof(nv_bfloat16),
                               cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(h_recv_w.data(), d_recv_w, recv_rows_alloc * sizeof(float),
                               cudaMemcpyDeviceToHost));

        if (g_rank == 0) {
            std::multiset<float> got_vals, got_ws, want_vals, want_ws;
            for (int s = 0; s < 8; ++s) {
                got_vals.insert(__bfloat162float(h_recv[s * kHidden]));
                got_ws.insert(h_recv_w[s]);
            }
            for (int r = 0; r < g_nranks; ++r)
                for (int i = 0; i < kNumTokens; i += 2) {  // expert-0 assignments
                    want_vals.insert(static_cast<float>(r * kNumTokens + i + 1));
                    want_ws.insert(static_cast<float>(r * kNumTokens + i) + 0.5f);
                }
            EXPECT_EQ(got_vals, want_vals) << "retained zone must hold the expert-0 tokens";
            EXPECT_EQ(got_ws, want_ws) << "retained zone weights must match their tokens";
            for (unsigned int s = 8; s < kCap; ++s) {
                EXPECT_EQ(__bfloat162float(h_recv[s * kHidden]), 0.0f) << "pad row " << s;
                EXPECT_EQ(h_recv_w[s], 0.0f) << "pad weight " << s;
            }
        }
        // Canary: any nonzero-vs-0xAB mismatch past the caller buffer is an OOB write.
        const uint8_t* recv_bytes = reinterpret_cast<const uint8_t*>(h_recv.data());
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(h_recv_w.data());
        size_t tok_bad = 0, w_bad = 0;
        for (size_t b = kCap * kHidden * sizeof(nv_bfloat16);
             b < recv_rows_alloc * kHidden * sizeof(nv_bfloat16); ++b) {
            if (recv_bytes[b] != 0xAB) ++tok_bad;
        }
        for (size_t b = kCap * sizeof(float); b < recv_rows_alloc * sizeof(float); ++b) {
            if (w_bytes[b] != 0xAB) ++w_bad;
        }
        EXPECT_EQ(tok_bad, 0u) << "Rank " << g_rank
                               << ": OOB write past recv_tokens (bytes clobbered)";
        EXPECT_EQ(w_bad, 0u) << "Rank " << g_rank
                             << ": OOB write past recv_topk_weights (bytes clobbered)";
    }

    // Combine (identity expert): dropped assignments contribute zero, so token i
    // returns its own value when i is even (expert 0, retained) and 0 when i is
    // odd (expert 1, dropped). Also exercises the reduce over -1 map entries.
    {
        nv_bfloat16* d_out_tok = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_out_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMemset(d_out_tok, 0xCD, kNumTokens * kHidden * sizeof(nv_bfloat16)));
        ncclEpTensor_t* t_out_tok = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_out_tok, 2, ncclBfloat16, d_out_tok, kNumTokens, kHidden));

        ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
        c_in.tokens = t_recv;
        c_out.tokens = t_out_tok;
        EXPECT_EQ(ncclEpCombine(h, &c_in, &c_out, /*config=*/nullptr, g_stream), ncclSuccess);
        ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
            << "Rank " << g_rank << ": combine after a dropped dispatch must not fault";

        std::vector<nv_bfloat16> h_out(kNumTokens * kHidden);
        CUDA_ASSERT(cudaMemcpy(h_out.data(), d_out_tok, kNumTokens * kHidden * sizeof(nv_bfloat16),
                               cudaMemcpyDeviceToHost));
        for (int i = 0; i < kNumTokens; ++i) {
            const float expected =
                (i % 2 == 0) ? static_cast<float>(g_rank * kNumTokens + i + 1) : 0.0f;
            EXPECT_EQ(__bfloat162float(h_out[i * kHidden]), expected)
                << "Rank " << g_rank << " token " << i
                << ": retained assignment round-trips, dropped assignment is zero";
        }
        ncclEpTensorDestroy(t_out_tok);
        cudaFree(d_out_tok);
    }

    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    cudaFree(d_recv);
    cudaFree(d_tok);
    ncclEpTensorDestroy(t_total);
    ncclEpTensorDestroy(t_off);
    ncclEpTensorDestroy(t_cnt);
    cudaFree(d_total);
    cudaFree(d_off);
    cudaFree(d_cnt);
    ncclEpTensorDestroy(t_idx);
    cudaFree(d_idx);
    (void)ncclEpHandleDestroy(h);
    NCCL_ASSERT(ncclEpGroupDestroy(grp));
}

// EM local-permute DEEP FLAT overflow: the raw (unpadded) recv count itself
// exceeds capacity, so FLAT-dropped tokens leave holes inside the published
// per-expert row counts ("phantom rows") that neither the permute copy nor the
// pad warp covers — the drop-mode zero-init must turn them into zero rows.
//
// Geometry (4 ranks, 8 experts => 2 local experts on rank 0, top-k 1, align 4,
// capacity 8): every rank routes tokens 0,1 -> expert 0 and tokens 2,3 ->
// expert 1 (both on rank 0). Rank 0's raw FLAT total is 16 > 8, so only ranks
// 0-1's tokens survive the FLAT drop. Expert 0's zone [0, 8) publishes 8 rows
// (clamped requested) but only 4 are delivered (r0t0, r0t1, r1t0, r1t1) —
// rows 4..7 are phantom and must read back zero. Expert 1's zone is clamped
// away; ranks 2-3 are fully dropped and must combine back zeros.
TEST_F(HtOverflowDropTest, EmLocalPermuteDeepFlatOverflowPhantomRowsZeroed) {
    // Wrong world size is a launch error, not an environment limitation.
    if (g_nranks != 4) {
        GTEST_SKIP() << "requires exactly 4 ranks (8 experts -> 2 per rank), got " << g_nranks;
    }
    constexpr unsigned int kCap = 8;
    constexpr int kAlign = 4;
    constexpr unsigned int kSlack = 64;
    constexpr int kEpr = 2;

    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm                    = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts                  = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes              = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size             = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank              = NCCL_EP_AUTO;
    gcfg.num_channels                 = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank     = kCap;
    gcfg.overflow_policy              = NCCL_EP_OVERFLOW_DROP;
    ncclEpGroup_t grp = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&grp, g_comm, &gcfg));

    ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
    hcfg.dispatch_output_per_expert_alignment = kAlign;
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, grp, NCCL_EP_LAYOUT_EXPERT_MAJOR, &hcfg, kTopK,
                                 /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);

    // tokens 0,1 -> expert 0; tokens 2,3 -> expert 1.
    int64_t h_idx[kNumTokens * kTopK];
    for (int i = 0; i < kNumTokens; ++i) h_idx[i] = (i < 2) ? 0 : 1;
    int64_t* d_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_idx, sizeof(h_idx)));
    CUDA_ASSERT(cudaMemcpy(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice));
    ncclEpTensor_t* t_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_idx, 2, ncclInt64, d_idx, kNumTokens, kTopK));

    int32_t* d_total = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_total, sizeof(int32_t)));
    CUDA_ASSERT(cudaMemset(d_total, 0, sizeof(int32_t)));
    ncclEpTensor_t* t_total = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_total, 1, ncclInt32, d_total, 1));
    ncclEpLayoutInfo_t li = NCCL_EP_LAYOUT_INFO_INIT;
    li.recv_total_counter = t_total;

    NCCL_ASSERT(ncclEpUpdateHandle(h, t_idx, &li, g_stream));
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": UpdateHandle trapped on deep FLAT overflow";

    int32_t h_total = -1;
    CUDA_ASSERT(cudaMemcpy(&h_total, d_total, sizeof(h_total), cudaMemcpyDeviceToHost));
    EXPECT_EQ(h_total, (g_rank == 0) ? 16 : 0)
        << "true pre-drop padded requirement (align(8,4) + align(8,4))";

    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    std::vector<float> h_w(kNumTokens * kTopK);
    for (int i = 0; i < kNumTokens; ++i) {
        const float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
        h_w[i] = static_cast<float>(g_rank * kNumTokens + i) + 0.5f;
    }
    const size_t recv_rows_alloc = kCap + kSlack;
    nv_bfloat16 *d_tok = nullptr, *d_recv = nullptr;
    float *d_w = nullptr, *d_recv_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w, kNumTokens * kTopK * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w, recv_rows_alloc * sizeof(float)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16),
                           cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(), kNumTokens * kTopK * sizeof(float),
                           cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemset(d_recv, 0xAB, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_recv_w, 0xAB, recv_rows_alloc * sizeof(float)));

    // Declare the recv descriptors LARGER than capacity (the API allows slack):
    // rows [kCap, kCap + kDeclSlack) are caller-owned, inside the canary region,
    // and must never be written — not by the kernels and not by the drop-mode
    // zero-init (which must bound itself to the configured capacity).
    constexpr unsigned int kDeclSlack = 4;
    static_assert(kDeclSlack <= kSlack, "declared slack must stay inside the canary region");
    ncclEpTensor_t *t_tok = nullptr, *t_recv = nullptr, *t_w = nullptr, *t_recv_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, d_recv, kCap + kDeclSlack, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_w, kNumTokens, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, kCap + kDeclSlack));

    ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens = t_tok;
    d_in.topk_weights = t_w;
    d_out.tokens = t_recv;
    d_out.topk_weights = t_recv_w;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    int32_t* d_signal = nullptr;
    ncclEpSignal_t signal = NCCL_EP_SIGNAL_INIT;
    // Pull dispatch with fused sync only, with scan or fused maps; the fused path counts the dropped rows in its
    // last block.
    const int signal_tiles = nccl_ep::ceil_div<int>(static_cast<int>(kCap + kDeclSlack), kAlign);
    if (ht_pull_push_active() && !env_flag_active("NCCL_EP_HT_UNFUSED_SYNC")) {
        CUDA_ASSERT(cudaMalloc(&d_signal, signal_tiles * sizeof(int32_t)));
        CUDA_ASSERT(cudaMemset(d_signal, 0xFF, signal_tiles * sizeof(int32_t)));
        signal.tile_rows = kAlign;
        NCCL_ASSERT(epTensorCreate(&signal.signal, 1, ncclInt32, d_signal, signal_tiles));
        d_out.dispatch_signal = &signal;
    }
    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess);
    EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": deep-FLAT-overflow dispatch must not fault";

    if (d_signal) {
        const int tiles = g_rank == 0 ? kCap / kAlign : 0;
        std::vector<int32_t> flags(signal_tiles), expected(signal_tiles, -1);
        CUDA_ASSERT(cudaMemcpy(flags.data(), d_signal, signal_tiles * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::iota(expected.begin(), expected.begin() + tiles, 0);
        EXPECT_EQ(flags, expected) << "phantom rows must also complete their tiles; later flags stay -1";
        ncclEpTensorDestroy(signal.signal);
        cudaFree(d_signal);
    }

    {
        std::vector<nv_bfloat16> h_recv(recv_rows_alloc * kHidden);
        std::vector<float> h_recv_w(recv_rows_alloc);
        CUDA_ASSERT(cudaMemcpy(h_recv.data(), d_recv,
                               recv_rows_alloc * kHidden * sizeof(nv_bfloat16),
                               cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(h_recv_w.data(), d_recv_w, recv_rows_alloc * sizeof(float),
                               cudaMemcpyDeviceToHost));

        if (g_rank == 0) {
            // Delivered: the FLAT-retained expert-0 assignments (ranks 0-1, tokens 0-1).
            std::multiset<float> got_vals, got_ws, want_vals, want_ws;
            for (int s = 0; s < 4; ++s) {
                got_vals.insert(__bfloat162float(h_recv[s * kHidden]));
                got_ws.insert(h_recv_w[s]);
            }
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 2; ++i) {
                    want_vals.insert(static_cast<float>(r * kNumTokens + i + 1));
                    want_ws.insert(static_cast<float>(r * kNumTokens + i) + 0.5f);
                }
            EXPECT_EQ(got_vals, want_vals) << "delivered rows must be the retained expert-0 tokens";
            EXPECT_EQ(got_ws, want_ws) << "delivered weights must match their tokens";
            // Phantom rows: published count 8 covers them, nothing writes them —
            // the drop-mode zero-init must have cleared the 0xAB canary fill.
            for (unsigned int s = 4; s < kCap; ++s) {
                EXPECT_EQ(__bfloat162float(h_recv[s * kHidden]), 0.0f) << "phantom row " << s;
                EXPECT_EQ(h_recv_w[s], 0.0f) << "phantom weight " << s;
            }
        }
        const uint8_t* recv_bytes = reinterpret_cast<const uint8_t*>(h_recv.data());
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(h_recv_w.data());
        size_t tok_bad = 0, w_bad = 0;
        for (size_t b = kCap * kHidden * sizeof(nv_bfloat16);
             b < recv_rows_alloc * kHidden * sizeof(nv_bfloat16); ++b) {
            if (recv_bytes[b] != 0xAB) ++tok_bad;
        }
        for (size_t b = kCap * sizeof(float); b < recv_rows_alloc * sizeof(float); ++b) {
            if (w_bytes[b] != 0xAB) ++w_bad;
        }
        EXPECT_EQ(tok_bad, 0u) << "Rank " << g_rank << ": OOB write past recv_tokens";
        EXPECT_EQ(w_bad, 0u) << "Rank " << g_rank << ": OOB write past recv_topk_weights";
    }

    // Combine (identity): ranks 0-1 get tokens 0,1 back and zeros for 2,3 (em
    // dropped); ranks 2-3 were fully FLAT-dropped, their combine gate is cleared,
    // so the preset zeros must remain untouched.
    {
        nv_bfloat16* d_out_tok = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_out_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMemset(d_out_tok, 0, kNumTokens * kHidden * sizeof(nv_bfloat16)));
        ncclEpTensor_t* t_out_tok = nullptr;
        NCCL_ASSERT(epTensorCreate(&t_out_tok, 2, ncclBfloat16, d_out_tok, kNumTokens, kHidden));

        ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
        c_in.tokens = t_recv;
        c_out.tokens = t_out_tok;
        EXPECT_EQ(ncclEpCombine(h, &c_in, &c_out, /*config=*/nullptr, g_stream), ncclSuccess);
        ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
            << "Rank " << g_rank << ": combine after deep FLAT overflow must not fault";

        std::vector<nv_bfloat16> h_out(kNumTokens * kHidden);
        CUDA_ASSERT(cudaMemcpy(h_out.data(), d_out_tok, kNumTokens * kHidden * sizeof(nv_bfloat16),
                               cudaMemcpyDeviceToHost));
        for (int i = 0; i < kNumTokens; ++i) {
            const float expected = (g_rank < 2 && i < 2)
                ? static_cast<float>(g_rank * kNumTokens + i + 1) : 0.0f;
            EXPECT_EQ(__bfloat162float(h_out[i * kHidden]), expected)
                << "Rank " << g_rank << " token " << i;
        }
        ncclEpTensorDestroy(t_out_tok);
        cudaFree(d_out_tok);
    }

    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    cudaFree(d_recv);
    cudaFree(d_tok);
    ncclEpTensorDestroy(t_total);
    cudaFree(d_total);
    ncclEpTensorDestroy(t_idx);
    cudaFree(d_idx);
    (void)ncclEpHandleDestroy(h);
    NCCL_ASSERT(ncclEpGroupDestroy(grp));
}

// Same deep-FLAT-overflow geometry as EmLocalPermuteDeepFlatOverflowPhantomRowsZeroed,
// but the backward dispatch pass writes into a FRESH buffer instead of reusing forward's
// (the normal case for a real caller: backward's gradient buffer is a distinct allocation).
// Backward never reruns publish_outputs, so its own pad warp depends entirely on
// forward's in-place per_expert_counts_active[e] correction reaching it.
TEST_F(HtOverflowDropTest, EmLocalPermuteDeepFlatOverflowBackwardPhantomRowsZeroed) {
    if (g_nranks != 4) {
        GTEST_SKIP() << "zone geometry below assumes 4 ranks (8 experts -> 2 per rank)";
    }
    constexpr unsigned int kCap = 8;
    constexpr int kAlign = 4;
    constexpr unsigned int kSlack = 64;

    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm                    = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts                  = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes              = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size             = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank              = NCCL_EP_AUTO;
    gcfg.num_channels                 = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank     = kCap;
    gcfg.overflow_policy              = NCCL_EP_OVERFLOW_DROP;
    ncclEpGroup_t grp = nullptr;
    NCCL_ASSERT(ncclEpCreateGroup(&grp, g_comm, &gcfg));

    ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
    hcfg.dispatch_output_per_expert_alignment = kAlign;
    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpInitHandle(&h, grp, NCCL_EP_LAYOUT_EXPERT_MAJOR, &hcfg, kTopK,
                                 /*handle_mem=*/nullptr));
    ASSERT_NE(h, nullptr);

    // tokens 0,1 -> expert 0; tokens 2,3 -> expert 1 (same as the forward-only test).
    int64_t h_idx[kNumTokens * kTopK];
    for (int i = 0; i < kNumTokens; ++i) h_idx[i] = (i < 2) ? 0 : 1;
    int64_t* d_idx = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_idx, sizeof(h_idx)));
    CUDA_ASSERT(cudaMemcpy(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice));
    ncclEpTensor_t* t_idx = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_idx, 2, ncclInt64, d_idx, kNumTokens, kTopK));

    NCCL_ASSERT(ncclEpUpdateHandle(h, t_idx, /*layout_info=*/nullptr, g_stream));
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": UpdateHandle trapped on deep FLAT overflow";

    std::vector<nv_bfloat16> h_tok(kNumTokens * kHidden);
    std::vector<float> h_w(kNumTokens * kTopK);
    for (int i = 0; i < kNumTokens; ++i) {
        const float v = static_cast<float>(g_rank * kNumTokens + i + 1);
        for (int hh = 0; hh < kHidden; ++hh) h_tok[i * kHidden + hh] = __float2bfloat16(v);
        h_w[i] = static_cast<float>(g_rank * kNumTokens + i) + 0.5f;
    }
    const size_t recv_rows_alloc = kCap + kSlack;
    nv_bfloat16 *d_tok = nullptr, *d_recv_fwd = nullptr, *d_recv_bwd = nullptr;
    float *d_w = nullptr, *d_recv_w = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_tok, kNumTokens * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv_fwd, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_recv_bwd, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&d_w, kNumTokens * kTopK * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&d_recv_w, recv_rows_alloc * sizeof(float)));
    CUDA_ASSERT(cudaMemcpy(d_tok, h_tok.data(), kNumTokens * kHidden * sizeof(nv_bfloat16),
                           cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(d_w, h_w.data(), kNumTokens * kTopK * sizeof(float),
                           cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemset(d_recv_fwd, 0xAB, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(d_recv_w, 0xAB, recv_rows_alloc * sizeof(float)));

    ncclEpTensor_t *t_tok = nullptr, *t_recv_fwd = nullptr, *t_w = nullptr, *t_recv_w = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, d_tok, kNumTokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_recv_fwd, 2, ncclBfloat16, d_recv_fwd, kCap, kHidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, d_w, kNumTokens, kTopK));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, d_recv_w, kCap));

    // Forward dispatch: establishes flat2em_slot_map and corrects
    // per_expert_counts_active[e] in place for the phantom-row gap.
    ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens = t_tok;
    d_in.topk_weights = t_w;
    d_out.tokens = t_recv_fwd;
    d_out.topk_weights = t_recv_w;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess);
    EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": forward deep-FLAT-overflow dispatch must not fault";

    // Backward dispatch: fresh, never-touched-by-forward buffer, canary-filled first.
    // Drops topk_weights/topk_idx per the backward contract (token transport only).
    CUDA_ASSERT(cudaMemset(d_recv_bwd, 0xAB, recv_rows_alloc * kHidden * sizeof(nv_bfloat16)));
    ncclEpTensor_t* t_recv_bwd = nullptr;
    NCCL_ASSERT(epTensorCreate(&t_recv_bwd, 2, ncclBfloat16, d_recv_bwd, kCap, kHidden));
    d_in.topk_weights = nullptr;
    d_out.topk_weights = nullptr;
    d_out.tokens = t_recv_bwd;
    dcfg.pass_direction = NCCL_EP_BWD_PASS;
    EXPECT_EQ(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream), ncclSuccess);
    EXPECT_EQ(ncclEpComplete(h, nullptr, g_stream), ncclSuccess);
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess)
        << "Rank " << g_rank << ": backward deep-FLAT-overflow dispatch must not fault";

    {
        std::vector<nv_bfloat16> h_recv(recv_rows_alloc * kHidden);
        CUDA_ASSERT(cudaMemcpy(h_recv.data(), d_recv_bwd,
                               recv_rows_alloc * kHidden * sizeof(nv_bfloat16),
                               cudaMemcpyDeviceToHost));
        if (g_rank == 0) {
            std::multiset<float> got_vals, want_vals;
            for (int s = 0; s < 4; ++s) got_vals.insert(__bfloat162float(h_recv[s * kHidden]));
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 2; ++i) want_vals.insert(static_cast<float>(r * kNumTokens + i + 1));
            EXPECT_EQ(got_vals, want_vals)
                << "backward's own buffer must hold the same retained expert-0 tokens";
            // The regression check: without the in-place per_expert_counts_active fix,
            // these rows would still hold the 0xAB canary in this fresh buffer.
            for (unsigned int s = 4; s < kCap; ++s) {
                EXPECT_EQ(__bfloat162float(h_recv[s * kHidden]), 0.0f)
                    << "backward phantom row " << s << " must be zeroed, not canary";
            }
        }
        const uint8_t* recv_bytes = reinterpret_cast<const uint8_t*>(h_recv.data());
        size_t tok_bad = 0;
        for (size_t b = kCap * kHidden * sizeof(nv_bfloat16);
             b < recv_rows_alloc * kHidden * sizeof(nv_bfloat16); ++b) {
            if (recv_bytes[b] != 0xAB) ++tok_bad;
        }
        EXPECT_EQ(tok_bad, 0u) << "Rank " << g_rank << ": OOB write past backward recv_tokens";
    }

    ncclEpTensorDestroy(t_recv_bwd);
    cudaFree(d_recv_bwd);
    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_recv_fwd);
    ncclEpTensorDestroy(t_tok);
    cudaFree(d_recv_w);
    cudaFree(d_w);
    cudaFree(d_recv_fwd);
    cudaFree(d_tok);
    ncclEpTensorDestroy(t_idx);
    cudaFree(d_idx);
    (void)ncclEpHandleDestroy(h);
    NCCL_ASSERT(ncclEpGroupDestroy(grp));
}

// -- pull-push combine under expert-major drop --

// A dropped pair, or a token whose recv slot overflowed, is never pushed and must read as zero, not stale data.
static constexpr int kPpTopK = 2;
static constexpr int kPpMaxTopK = 4;

struct PpDropOut {
    float x[kNumTokens];             // combined_x[t][0]
    float w[kNumTokens * kPpMaxTopK];  // combined_topk_weights
    int recv_pairs;                  // (token, expert) pairs this rank received from the dispatch
};

static float pp_weight(int round, int rank, int token, int k) {
    return static_cast<float>(100 * round + 10 * rank + token) + 0.25f * static_cast<float>(k);
}

static float pp_token_value(float scale, int rank, int token) {
    return scale * static_cast<float>(rank * kNumTokens + token + 1);
}

// Row width of the pull-push drop rounds.
static int pp_hidden = kHidden;

struct PpDropBufs {
    int64_t* idx;
    nv_bfloat16 *tok, *recv, *comb_x;
    float *w, *recv_w, *comb_w;
};

// Allocate one round's device buffers: routing, token values and weights in, outputs zeroed.
static void pp_drop_upload(PpDropBufs* b, const int64_t* routing, int round, float scale, unsigned int budget,
                           int top_k) {
    CUDA_ASSERT(cudaMalloc(&b->idx, kNumTokens * top_k * sizeof(int64_t)));
    CUDA_ASSERT(cudaMalloc(&b->tok, kNumTokens * pp_hidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&b->recv, budget * pp_hidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&b->comb_x, kNumTokens * pp_hidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMalloc(&b->w, kNumTokens * top_k * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&b->recv_w, budget * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&b->comb_w, kNumTokens * top_k * sizeof(float)));
    CUDA_ASSERT(cudaMemcpy(b->idx, routing, kNumTokens * top_k * sizeof(int64_t), cudaMemcpyHostToDevice));

    std::vector<nv_bfloat16> h_tok(kNumTokens * pp_hidden);
    std::vector<float> h_w(kNumTokens * top_k);
    for (int i = 0; i < kNumTokens; ++i) {
        for (int hh = 0; hh < pp_hidden; ++hh) {
            h_tok[i * pp_hidden + hh] = __float2bfloat16(pp_token_value(scale, g_rank, i));
        }
        for (int k = 0; k < top_k; ++k) {
            h_w[i * top_k + k] = pp_weight(round, g_rank, i, k);
        }
    }
    CUDA_ASSERT(cudaMemcpy(b->tok, h_tok.data(), h_tok.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemcpy(b->w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_ASSERT(cudaMemset(b->recv, 0, budget * pp_hidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(b->recv_w, 0, budget * sizeof(float)));
    CUDA_ASSERT(cudaMemset(b->comb_x, 0, kNumTokens * pp_hidden * sizeof(nv_bfloat16)));
    CUDA_ASSERT(cudaMemset(b->comb_w, 0, kNumTokens * top_k * sizeof(float)));
}

static void pp_drop_free(PpDropBufs* b) {
    cudaFree(b->comb_w);
    cudaFree(b->recv_w);
    cudaFree(b->w);
    cudaFree(b->comb_x);
    cudaFree(b->recv);
    cudaFree(b->tok);
    cudaFree(b->idx);
}

// Copy back each token's combined value (NaN when its columns differ), the combined weights and the
// delivered-pair count.
static void pp_drop_download(const PpDropBufs& b, unsigned int budget, int top_k, PpDropOut* out) {
    std::vector<nv_bfloat16> h_x(kNumTokens * pp_hidden);
    CUDA_ASSERT(cudaMemcpy(h_x.data(), b.comb_x, h_x.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_ASSERT(cudaMemcpy(out->w, b.comb_w, kNumTokens * top_k * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> h_recv_w(budget);
    CUDA_ASSERT(cudaMemcpy(h_recv_w.data(), b.recv_w, budget * sizeof(float), cudaMemcpyDeviceToHost));
    out->recv_pairs = 0;
    for (const float rw : h_recv_w) {
        out->recv_pairs += (rw != 0.0f) ? 1 : 0;  // every weight is nonzero, so this counts delivered pairs
    }
    for (int i = 0; i < kNumTokens; ++i) {
        out->x[i] = __bfloat162float(h_x[i * pp_hidden]);
        for (int hh = 1; hh < pp_hidden; ++hh) {
            if (__bfloat162float(h_x[i * pp_hidden + hh]) != out->x[i]) {
                out->x[i] = std::nanf("");
            }
        }
    }
}

// One forward dispatch + combine (backward when asked, identity expert) on a fresh handle.
static void pp_drop_round(ncclEpGroup_t grp, const int64_t* routing, int round, float scale,
                          unsigned int budget, int top_k, bool backward, PpDropOut* out) {
    PpDropBufs b;
    pp_drop_upload(&b, routing, round, scale, budget, top_k);

    ncclEpTensor_t *t_idx, *t_tok, *t_recv, *t_comb_x, *t_w, *t_recv_w, *t_comb_w;
    NCCL_ASSERT(epTensorCreate(&t_idx, 2, ncclInt64, b.idx, kNumTokens, top_k));
    NCCL_ASSERT(epTensorCreate(&t_tok, 2, ncclBfloat16, b.tok, kNumTokens, pp_hidden));
    NCCL_ASSERT(epTensorCreate(&t_recv, 2, ncclBfloat16, b.recv, budget, pp_hidden));
    NCCL_ASSERT(epTensorCreate(&t_comb_x, 2, ncclBfloat16, b.comb_x, kNumTokens, pp_hidden));
    NCCL_ASSERT(epTensorCreate(&t_w, 2, ncclFloat32, b.w, kNumTokens, top_k));
    NCCL_ASSERT(epTensorCreate(&t_recv_w, 1, ncclFloat32, b.recv_w, budget));
    NCCL_ASSERT(epTensorCreate(&t_comb_w, 2, ncclFloat32, b.comb_w, kNumTokens, top_k));

    ncclEpHandle_t h = nullptr;
    NCCL_ASSERT(ncclEpCreateHandle(&h, grp, NCCL_EP_LAYOUT_EXPERT_MAJOR, t_idx, nullptr, nullptr, g_stream));
    ASSERT_NE(h, nullptr);

    ncclEpDispatchInputs_t d_in = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t d_out = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    d_in.tokens = t_tok;
    d_in.topk_weights = t_w;
    d_out.tokens = t_recv;
    d_out.topk_weights = t_recv_w;
    ncclEpDispatchConfig_t dcfg = NCCL_EP_DISPATCH_CONFIG_INIT;
    NCCL_ASSERT(ncclEpDispatch(h, &d_in, &d_out, nullptr, &dcfg, g_stream));
    NCCL_ASSERT(ncclEpComplete(h, nullptr, g_stream));

    ncclEpCombineInputs_t c_in = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t c_out = NCCL_EP_COMBINE_OUTPUTS_INIT;
    c_in.tokens = t_recv;
    c_in.topk_weights = backward ? t_recv_w : nullptr;
    c_out.tokens = t_comb_x;
    c_out.topk_weights = backward ? t_comb_w : nullptr;
    ncclEpCombineConfig_t ccfg = NCCL_EP_COMBINE_CONFIG_INIT;
    if (backward) {
        ccfg.pass_direction = NCCL_EP_BWD_PASS;
    }
    NCCL_ASSERT(ncclEpCombine(h, &c_in, &c_out, &ccfg, g_stream));
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess) << "Rank " << g_rank << ": drop round faulted";
    pp_drop_download(b, budget, top_k, out);

    NCCL_ASSERT(ncclEpHandleDestroy(h));
    ncclEpTensorDestroy(t_comb_w);
    ncclEpTensorDestroy(t_recv_w);
    ncclEpTensorDestroy(t_w);
    ncclEpTensorDestroy(t_comb_x);
    ncclEpTensorDestroy(t_recv);
    ncclEpTensorDestroy(t_tok);
    ncclEpTensorDestroy(t_idx);
    pp_drop_free(&b);
}

// Sum of `local` over all ranks.
static void pp_sum_over_ranks(int local, int* total) {
    int* d_val = nullptr;
    CUDA_ASSERT(cudaMalloc(&d_val, sizeof(int)));
    CUDA_ASSERT(cudaMemcpy(d_val, &local, sizeof(int), cudaMemcpyHostToDevice));
    NCCL_ASSERT(ncclAllReduce(d_val, d_val, 1, ncclInt32, ncclSum, g_comm, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    CUDA_ASSERT(cudaMemcpy(total, d_val, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_val);
}

static void pp_drop_group(ncclEpGroup_t* grp, unsigned int budget, int top_k) {
    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm                    = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts                  = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes              = pp_hidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size             = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank              = NCCL_EP_AUTO;
    gcfg.num_channels                 = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank     = budget;
    gcfg.overflow_policy              = NCCL_EP_OVERFLOW_DROP;
    gcfg.num_topk                     = top_k;
    gcfg.ht_flow                      = NCCL_EP_HT_FLOW_PULL_PUSH;
    NCCL_ASSERT(ncclEpCreateGroup(grp, g_comm, &gcfg));
}

// Poison rounds fill every rank-0 staging row, then all tokens route to experts 0 and 1 under a dropping
// budget: a delivered pair returns its token and weight, anything else exactly zero.
static void run_pull_push_drop(unsigned int budget, bool all_delivered, bool backward) {
    if (g_nranks != 4) {
        GTEST_SKIP() << "routing below assumes 4 ranks (8 experts -> 2 per rank)";
    }
    ncclEpGroup_t grp = nullptr;
    pp_drop_group(&grp, budget, kPpTopK);

    PpDropOut out;
    for (int p = 0; p < 2; ++p) {
        int64_t routing[kNumTokens * kPpTopK];
        for (int i = 0; i < kNumTokens; ++i) {
            const int64_t first = ((i < kNumTokens / 2) == (p == 0)) ? 0 : 2;
            routing[i * kPpTopK] = first;
            routing[i * kPpTopK + 1] = first + 1;
        }
        pp_drop_round(grp, routing, p + 1, /*scale=*/8.0f, budget, kPpTopK, backward, &out);
    }

    int64_t routing[kNumTokens * kPpTopK];
    for (int i = 0; i < kNumTokens; ++i) {
        routing[i * kPpTopK] = 0;
        routing[i * kPpTopK + 1] = 1;
    }
    pp_drop_round(grp, routing, /*round=*/3, /*scale=*/1.0f, budget, kPpTopK, backward, &out);
    if (g_rank == 0) {
        // Every token routes two experts to rank 0: a drop happened and something was delivered.
        EXPECT_GT(out.recv_pairs, 0);
        EXPECT_LT(out.recv_pairs, kPpTopK * g_nranks * kNumTokens);
    }

    int zero_rows = 0;
    for (int i = 0; i < kNumTokens; ++i) {
        const float want_x = pp_token_value(1.0f, g_rank, i);
        const float want_w0 = pp_weight(3, g_rank, i, 0);
        if (all_delivered) {
            EXPECT_EQ(out.x[i], want_x) << "Rank " << g_rank << " token " << i;
        }
        const bool delivered = out.x[i] == want_x;
        zero_rows += (out.x[i] == 0.0f) ? 1 : 0;
        EXPECT_TRUE(delivered || out.x[i] == 0.0f)
            << "Rank " << g_rank << " token " << i << ": combined row " << out.x[i] << " is stale";
        if (!backward) {
            continue;
        }
        EXPECT_EQ(out.w[i * kPpTopK], delivered ? want_w0 : 0.0f)
            << "Rank " << g_rank << " token " << i << ": kept expert weight grad";
        EXPECT_EQ(out.w[i * kPpTopK + 1], 0.0f)
            << "Rank " << g_rank << " token " << i << ": dropped expert weight grad is stale";
    }
    if (!all_delivered) {
        // The budget cannot hold every token, so some token on some rank is dropped entirely (zero row).
        int total_zero_rows = 0;
        pp_sum_over_ranks(zero_rows, &total_zero_rows);
        EXPECT_GT(total_zero_rows, 0);
    }
    NCCL_ASSERT(ncclEpGroupDestroy(grp));
}

// Budget holds every token: only expert 1 (past the EM budget) is dropped from a kept recv slot.
TEST_F(HtOverflowDropTest, PullPushCombineDroppedExpertReadsZero) {
    run_pull_push_drop(/*budget=*/4 * kNumTokens, /*all_delivered=*/true, /*backward=*/true);
}

// Budget below the token count: recv slots overflow as well, so whole tokens are never pushed.
TEST_F(HtOverflowDropTest, PullPushCombineDroppedTokenReadsZero) {
    run_pull_push_drop(/*budget=*/2 * kNumTokens, /*all_delivered=*/false, /*backward=*/true);
}

// Same without the backward pass (no prob pad): only the pushed rows can go stale.
TEST_F(HtOverflowDropTest, PullPushCombineForwardDroppedTokenReadsZero) {
    run_pull_push_drop(/*budget=*/2 * kNumTokens, /*all_delivered=*/false, /*backward=*/false);
}

// Four experts per token on two ranks, rank 0 over budget and rank 1 (or 2) not: the dropped pair must read
// zero while the other ranks' copies and weights, including top-k positions beyond 2, come through.
static void run_pull_push_topk4_drop() {
    if (g_nranks != 4) {
        GTEST_SKIP() << "routing below assumes 4 ranks (8 experts -> 2 per rank)";
    }
    constexpr int kTopK4 = 4;
    const unsigned int budget = 4 * kNumTokens;
    ncclEpGroup_t grp = nullptr;
    pp_drop_group(&grp, budget, kTopK4);
    PpDropOut out;
    int64_t routing[kNumTokens * kTopK4];
    for (int p = 0; p < 2; ++p) {
        for (int i = 0; i < kNumTokens; ++i) {
            const int64_t first = ((i < kNumTokens / 2) == (p == 0)) ? 0 : 4;
            for (int k = 0; k < kTopK4; ++k) {
                routing[i * kTopK4 + k] = first + k;
            }
        }
        pp_drop_round(grp, routing, p + 1, /*scale=*/8.0f, budget, kTopK4, /*backward=*/true, &out);
    }
    for (int i = 0; i < kNumTokens; ++i) {
        const int64_t second = (i % 2 == 0) ? 2 : 4;
        const int64_t experts[kTopK4] = {0, 1, second, second + 1};
        for (int k = 0; k < kTopK4; ++k) {
            routing[i * kTopK4 + k] = experts[k];
        }
    }
    pp_drop_round(grp, routing, /*round=*/3, /*scale=*/1.0f, budget, kTopK4, /*backward=*/true, &out);

    // Rank 0 gets 2 pairs from every token (over budget); ranks 1 and 2 get exactly their budget.
    if (g_rank == 0) {
        EXPECT_GT(out.recv_pairs, 0);
        EXPECT_LT(out.recv_pairs, 2 * g_nranks * kNumTokens);
    } else if (g_rank <= 2) {
        EXPECT_EQ(out.recv_pairs, 2 * g_nranks * kNumTokens / 2);
    }
    // Expert 0 fills rank 0's budget, so expert 1 is dropped everywhere; the other rank's two copies are kept.
    for (int i = 0; i < kNumTokens; ++i) {
        EXPECT_EQ(out.x[i], 3.0f * pp_token_value(1.0f, g_rank, i)) << "Rank " << g_rank << " token " << i;
        const float want_w[kTopK4] = {pp_weight(3, g_rank, i, 0), 0.0f, pp_weight(3, g_rank, i, 2),
                                      pp_weight(3, g_rank, i, 3)};
        for (int k = 0; k < kTopK4; ++k) {
            EXPECT_EQ(out.w[i * kTopK4 + k], want_w[k]) << "Rank " << g_rank << " token " << i << " k " << k;
        }
    }
    NCCL_ASSERT(ncclEpGroupDestroy(grp));
}

TEST_F(HtOverflowDropTest, PullPushCombineTopK4DropsOneRankOnly) {
    run_pull_push_topk4_drop();
}

// The same over 4096-element rows in one-tile chunks: below 8 ranks the push stores each chunk directly.
TEST_F(HtOverflowDropTest, PullPushCombineTopK4DropsOneRankOnlyChunked) {
    ScopedEnvVar chunk("NCCL_EP_HT_COMBINE_PUSH_CHUNK_SIZE", "1024");
    pp_hidden = 4096;
    run_pull_push_topk4_drop();
    pp_hidden = kHidden;
}

// ── main ────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    if (!ep_bootstrap(argc, argv, "te_ep_ht_overflow_drop_uid")) return 0;

    // Drop-policy group on the shared communicator. Collective across ranks.
    ncclEpGroupConfig_t gcfg = NCCL_EP_GROUP_CONFIG_INIT;
    gcfg.algorithm                    = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    gcfg.num_experts                  = kNumExperts;
    gcfg.max_dispatch_tokens_per_rank = kNumTokens;
    gcfg.max_token_bytes              = kHidden * sizeof(nv_bfloat16);
    gcfg.rdma_buffer_size             = NCCL_EP_AUTO;
    gcfg.num_qp_per_rank              = NCCL_EP_AUTO;
    gcfg.num_channels                 = NCCL_EP_AUTO;
    gcfg.max_recv_tokens_per_rank     = kDropRecvBudget;
    gcfg.overflow_policy              = NCCL_EP_OVERFLOW_DROP;
    if (ncclEpCreateGroup(&g_ep_group_drop, g_comm, &gcfg) != ncclSuccess) {
        fprintf(stderr, "Rank %d: ncclEpCreateGroup (drop) failed.\n", g_rank);
        ep_teardown();
        return 1;
    }

    // Expert-major drop group on the non-permute (nvlink_dup) EM path. zero_copy=ON
    // auto-selects nvlink_dup for lsa>1 and, unlike the library-staged path, lets
    // max_recv_tokens stay below the worst-case load (recv slots index the user
    // window directly), so an overflow can actually occur and be dropped.
    ncclEpGroupConfig_t gcfg_em = gcfg;
    gcfg_em.zero_copy = NCCL_EP_ZERO_COPY_ON;
    ncclResult_t em_ret = ncclEpCreateGroup(&g_ep_group_em_drop, g_comm, &gcfg_em);
    if (em_ret != ncclSuccess) {
        fprintf(stderr, "Rank %d: ncclEpCreateGroup (EM drop) failed.\n", g_rank);
        ncclEpGroupDestroy(g_ep_group_drop);
        ep_teardown();
        return 1;
    }

    int ret = RUN_ALL_TESTS();

    ncclEpGroupDestroy(g_ep_group_em_drop);
    ncclEpGroupDestroy(g_ep_group_drop);
    ep_teardown();
    return ret;
}
