/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// LL with an explicit num_qp_per_rank below MAX_LL_GIN_CTX_PER_COMM. Dispatch and combine key
// their GIN context on the local expert and the mask-aware clean barrier keys it on the rank, so
// these cases give a rank more local experts than contexts, and the group more ranks than
// contexts. Every source routes to every expert, so each context id the kernels can pick is used.
// P2P is disabled so that peers on the same node are reached over GIN too: a P2P peer is written
// with stores and never selects a context.

#include "test_common.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace {

constexpr int kBudgetMaxTokens = 8;
constexpr int kBudgetHidden = 256;
constexpr int kBudgetMaxTopk = 4;
constexpr int kBudgetRounds = 3;
// The clean barrier waits this long for a peer before masking it.
constexpr uint64_t kCleanTimeoutNs = 5ull * 1000 * 1000 * 1000;

struct ContextBudgetCase {
    int experts_per_rank;
    int num_qp_per_rank;
    bool enable_mask;
};

constexpr ContextBudgetCase kCases[] = {
    {8, 4, false}, // More local experts than contexts.
    {8, 4, true},
    {4, 2, false}, // More local experts and (from 3 ranks) more ranks than contexts.
    {4, 2, true},
    {2, 2, true},  // As many local experts as contexts; more ranks than contexts from 3 ranks.
};

class LlGinContextBudgetTest : public ::testing::TestWithParam<ContextBudgetCase> {
protected:
    ncclEpGroup_t group_ = nullptr;
    ncclEpHandle_t rank_handle_ = nullptr;
    ncclEpHandle_t expert_handle_ = nullptr;
    int num_experts_ = 0;
    int topk_ = 0;
    std::vector<int32_t> h_topk_;

    int32_t* d_topk_ = nullptr;
    nv_bfloat16 *d_tokens_ = nullptr, *d_recv_tokens_ = nullptr, *d_expert_recv_ = nullptr, *d_combined_ = nullptr;
    float *d_weights_ = nullptr, *d_recv_weights_ = nullptr;
    int32_t *d_recv_idx_ = nullptr, *d_src_counts_ = nullptr, *d_expert_counts_ = nullptr;
    int32_t* d_barrier_ = nullptr;
    ncclEpTensor_t *t_topk_ = nullptr, *t_tokens_ = nullptr, *t_weights_ = nullptr;
    ncclEpTensor_t *t_recv_tokens_ = nullptr, *t_recv_weights_ = nullptr, *t_recv_idx_ = nullptr;
    ncclEpTensor_t *t_src_counts_ = nullptr, *t_expert_recv_ = nullptr, *t_expert_counts_ = nullptr;
    ncclEpTensor_t* t_combined_ = nullptr;

    const ContextBudgetCase& test_case() const {
        return GetParam();
    }

    int expert_for(int src_rank, int token, int k) const {
        return ((src_rank * kBudgetMaxTokens + token) * topk_ + k) % num_experts_;
    }

    float token_value(int src_rank, int token) const {
        return static_cast<float>(src_rank * kBudgetMaxTokens + token + 1);
    }

    void SetUp() override {
        const auto& config = test_case();
        num_experts_ = g_nranks * config.experts_per_rank;
        topk_ = std::min(kBudgetMaxTopk, num_experts_);

        ncclEpGroupConfig_t group_cfg = NCCL_EP_GROUP_CONFIG_INIT;
        group_cfg.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
        group_cfg.num_experts = static_cast<unsigned int>(num_experts_);
        group_cfg.max_dispatch_tokens_per_rank = kBudgetMaxTokens;
        group_cfg.max_recv_tokens_per_rank = static_cast<unsigned int>(g_nranks * kBudgetMaxTokens);
        group_cfg.max_token_bytes = kBudgetHidden * sizeof(nv_bfloat16);
        group_cfg.rdma_buffer_size = NCCL_EP_AUTO;
        group_cfg.num_qp_per_rank = static_cast<unsigned int>(config.num_qp_per_rank);
        group_cfg.num_channels = NCCL_EP_AUTO;
        group_cfg.enable_mask = config.enable_mask;
        NCCL_ASSERT(ncclEpCreateGroup(&group_, g_comm, &group_cfg));

        h_topk_.resize(kBudgetMaxTokens * topk_);
        for (int token = 0; token < kBudgetMaxTokens; ++token) {
            for (int k = 0; k < topk_; ++k) {
                h_topk_[token * topk_ + k] = expert_for(g_rank, token, k);
            }
        }
        CUDA_ASSERT(cudaMalloc(&d_topk_, h_topk_.size() * sizeof(int32_t)));
        CUDA_ASSERT(cudaMemcpy(d_topk_, h_topk_.data(), h_topk_.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        NCCL_ASSERT(epTensorCreate(&t_topk_, 2, ncclInt32, d_topk_, kBudgetMaxTokens, topk_));
        NCCL_ASSERT(ncclEpCreateHandle(
            &rank_handle_, group_, NCCL_EP_LAYOUT_RANK_MAJOR, t_topk_, nullptr, nullptr, g_stream));
        NCCL_ASSERT(ncclEpCreateHandle(
            &expert_handle_, group_, NCCL_EP_LAYOUT_EXPERT_MAJOR, t_topk_, nullptr, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));

        std::vector<nv_bfloat16> h_tokens(kBudgetMaxTokens * kBudgetHidden);
        for (int token = 0; token < kBudgetMaxTokens; ++token) {
            std::fill_n(
                h_tokens.begin() + token * kBudgetHidden, kBudgetHidden, __float2bfloat16(token_value(g_rank, token)));
        }
        const std::vector<float> h_weights(h_topk_.size(), 1.0f);
        const size_t slots = static_cast<size_t>(g_nranks) * kBudgetMaxTokens;
        CUDA_ASSERT(cudaMalloc(&d_tokens_, h_tokens.size() * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_weights_, h_weights.size() * sizeof(float)));
        CUDA_ASSERT(cudaMemcpy(d_tokens_, h_tokens.data(), h_tokens.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_ASSERT(cudaMemcpy(d_weights_, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_ASSERT(cudaMalloc(&d_recv_tokens_, slots * kBudgetHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_recv_weights_, slots * topk_ * sizeof(float)));
        CUDA_ASSERT(cudaMalloc(&d_recv_idx_, slots * topk_ * sizeof(int32_t)));
        CUDA_ASSERT(cudaMalloc(&d_src_counts_, g_nranks * sizeof(int32_t)));
        CUDA_ASSERT(cudaMalloc(&d_expert_recv_, config.experts_per_rank * slots * kBudgetHidden * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_expert_counts_, config.experts_per_rank * sizeof(int32_t)));
        CUDA_ASSERT(cudaMalloc(&d_combined_, h_tokens.size() * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_barrier_, sizeof(int32_t)));

        NCCL_ASSERT(epTensorCreate(&t_tokens_, 2, ncclBfloat16, d_tokens_, kBudgetMaxTokens, kBudgetHidden));
        NCCL_ASSERT(epTensorCreate(&t_weights_, 2, ncclFloat32, d_weights_, kBudgetMaxTokens, topk_));
        NCCL_ASSERT(epTensorCreate(
            &t_recv_tokens_, 3, ncclBfloat16, d_recv_tokens_, g_nranks, kBudgetMaxTokens, kBudgetHidden));
        NCCL_ASSERT(epTensorCreate(&t_recv_weights_, 3, ncclFloat32, d_recv_weights_, g_nranks, kBudgetMaxTokens, topk_));
        NCCL_ASSERT(epTensorCreate(&t_recv_idx_, 3, ncclInt32, d_recv_idx_, g_nranks, kBudgetMaxTokens, topk_));
        NCCL_ASSERT(epTensorCreate(&t_src_counts_, 1, ncclInt32, d_src_counts_, g_nranks));
        NCCL_ASSERT(epTensorCreate(
            &t_expert_recv_, 3, ncclBfloat16, d_expert_recv_, config.experts_per_rank, slots, kBudgetHidden));
        NCCL_ASSERT(epTensorCreate(&t_expert_counts_, 1, ncclInt32, d_expert_counts_, config.experts_per_rank));
        NCCL_ASSERT(epTensorCreate(&t_combined_, 2, ncclBfloat16, d_combined_, kBudgetMaxTokens, kBudgetHidden));
    }

    void TearDown() override {
        for (auto* tensor : {t_combined_, t_expert_counts_, t_expert_recv_, t_src_counts_, t_recv_idx_,
                             t_recv_weights_, t_recv_tokens_, t_weights_, t_tokens_}) {
            if (tensor) ncclEpTensorDestroy(tensor);
        }
        if (expert_handle_) ncclEpHandleDestroy(expert_handle_);
        if (rank_handle_) ncclEpHandleDestroy(rank_handle_);
        if (t_topk_) ncclEpTensorDestroy(t_topk_);
        for (void* ptr : std::initializer_list<void*>{d_barrier_, d_combined_, d_expert_counts_, d_expert_recv_,
                                                      d_src_counts_, d_recv_idx_, d_recv_weights_, d_recv_tokens_,
                                                      d_weights_, d_tokens_, d_topk_}) {
            if (ptr) cudaFree(ptr);
        }
        if (group_) ncclEpGroupDestroy(group_);
    }

    void world_barrier() {
        NCCL_ASSERT(ncclAllReduce(d_barrier_, d_barrier_, 1, ncclInt32, ncclSum, g_comm, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    }

    // A context the peer never signals on leaves the wait to time out, which masks that peer.
    void expect_no_rank_masked() {
        if (!test_case().enable_mask) return;
        int async_error = -1;
        NCCL_ASSERT(ncclEpGetAsyncError(group_, &async_error));
        EXPECT_EQ(async_error, 0);
        std::vector<int> mask(g_nranks, -1);
        int* d_mask = nullptr;
        CUDA_ASSERT(cudaMalloc(&d_mask, g_nranks * sizeof(int)));
        NCCL_ASSERT(ncclEpMaskQuery(group_, d_mask, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        CUDA_ASSERT(cudaMemcpy(mask.data(), d_mask, g_nranks * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaFree(d_mask));
        for (int r = 0; r < g_nranks; ++r) {
            EXPECT_EQ(mask[r], 1) << "rank " << r << " masked";
        }
    }

    void run_rank_major() {
        CUDA_ASSERT(cudaMemsetAsync(d_src_counts_, 0xa5, g_nranks * sizeof(int32_t), g_stream));
        ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
        inputs.tokens = t_tokens_;
        inputs.topk_weights = t_weights_;
        outputs.tokens = t_recv_tokens_;
        outputs.topk_weights = t_recv_weights_;
        outputs.topk_idx = t_recv_idx_;
        layout.src_rank_counters = t_src_counts_;
        NCCL_ASSERT(ncclEpDispatch(rank_handle_, &inputs, &outputs, &layout, nullptr, g_stream));
        NCCL_ASSERT(ncclEpComplete(rank_handle_, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));

        const size_t slots = static_cast<size_t>(g_nranks) * kBudgetMaxTokens;
        std::vector<int32_t> counts(g_nranks), recv_idx(slots * topk_);
        std::vector<nv_bfloat16> recv_tokens(slots * kBudgetHidden);
        CUDA_ASSERT(cudaMemcpy(counts.data(), d_src_counts_, counts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(recv_idx.data(), d_recv_idx_, recv_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(
            recv_tokens.data(), d_recv_tokens_, recv_tokens.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));

        const int epr = test_case().experts_per_rank;
        for (int src = 0; src < g_nranks; ++src) {
            std::vector<int> expected_tokens;
            for (int token = 0; token < kBudgetMaxTokens; ++token) {
                for (int k = 0; k < topk_; ++k) {
                    if (expert_for(src, token, k) / epr == g_rank) {
                        expected_tokens.push_back(token);
                        break;
                    }
                }
            }
            ASSERT_EQ(counts[src], static_cast<int>(expected_tokens.size())) << "source rank " << src;
            std::vector<int> seen;
            for (int slot = 0; slot < counts[src]; ++slot) {
                const size_t row = static_cast<size_t>(src) * kBudgetMaxTokens + slot;
                const float value = __bfloat162float(recv_tokens[row * kBudgetHidden]);
                const int token = static_cast<int>(value) - src * kBudgetMaxTokens - 1;
                ASSERT_GE(token, 0) << "source rank " << src << " slot " << slot;
                ASSERT_LT(token, kBudgetMaxTokens) << "source rank " << src << " slot " << slot;
                for (int h = 0; h < kBudgetHidden; ++h) {
                    ASSERT_EQ(__bfloat162float(recv_tokens[row * kBudgetHidden + h]), value)
                        << "source rank " << src << " slot " << slot << " h " << h;
                }
                for (int k = 0; k < topk_; ++k) {
                    const int expert = expert_for(src, token, k);
                    EXPECT_EQ(recv_idx[row * topk_ + k], expert / epr == g_rank ? expert % epr : -1)
                        << "source rank " << src << " token " << token << " k " << k;
                }
                seen.push_back(token);
            }
            std::sort(seen.begin(), seen.end());
            EXPECT_EQ(seen, expected_tokens) << "source rank " << src;
        }
    }

    void run_expert_major() {
        const int epr = test_case().experts_per_rank;
        CUDA_ASSERT(cudaMemsetAsync(d_expert_counts_, 0, epr * sizeof(int32_t), g_stream));
        CUDA_ASSERT(cudaMemsetAsync(d_combined_, 0, kBudgetMaxTokens * kBudgetHidden * sizeof(nv_bfloat16), g_stream));
        ncclEpDispatchInputs_t dispatch_inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t dispatch_outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
        dispatch_inputs.tokens = t_tokens_;
        dispatch_outputs.tokens = t_expert_recv_;
        layout.expert_counters = t_expert_counts_;
        NCCL_ASSERT(ncclEpDispatch(expert_handle_, &dispatch_inputs, &dispatch_outputs, &layout, nullptr, g_stream));
        NCCL_ASSERT(ncclEpComplete(expert_handle_, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));

        const size_t slots = static_cast<size_t>(g_nranks) * kBudgetMaxTokens;
        std::vector<int32_t> counts(epr);
        std::vector<nv_bfloat16> expert_recv(epr * slots * kBudgetHidden);
        CUDA_ASSERT(cudaMemcpy(counts.data(), d_expert_counts_, counts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(
            expert_recv.data(), d_expert_recv_, expert_recv.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int e = 0; e < epr; ++e) {
            std::vector<float> expected;
            for (int src = 0; src < g_nranks; ++src) {
                for (int token = 0; token < kBudgetMaxTokens; ++token) {
                    for (int k = 0; k < topk_; ++k) {
                        if (expert_for(src, token, k) == g_rank * epr + e) expected.push_back(token_value(src, token));
                    }
                }
            }
            ASSERT_EQ(counts[e], static_cast<int>(expected.size())) << "local expert " << e;
            std::vector<float> received;
            for (int slot = 0; slot < counts[e]; ++slot) {
                const size_t row = static_cast<size_t>(e) * slots + slot;
                const float value = __bfloat162float(expert_recv[row * kBudgetHidden]);
                for (int h = 0; h < kBudgetHidden; ++h) {
                    ASSERT_EQ(__bfloat162float(expert_recv[row * kBudgetHidden + h]), value)
                        << "local expert " << e << " slot " << slot << " h " << h;
                }
                received.push_back(value);
            }
            std::sort(expected.begin(), expected.end());
            std::sort(received.begin(), received.end());
            EXPECT_EQ(received, expected) << "local expert " << e;
        }

        ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
        combine_inputs.tokens = t_expert_recv_;
        combine_outputs.tokens = t_combined_;
        combine_outputs.topk_weights = t_weights_;
        NCCL_ASSERT(ncclEpCombine(expert_handle_, &combine_inputs, &combine_outputs, nullptr, g_stream));
        NCCL_ASSERT(ncclEpComplete(expert_handle_, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));

        std::vector<nv_bfloat16> combined(kBudgetMaxTokens * kBudgetHidden);
        CUDA_ASSERT(cudaMemcpy(combined.data(), d_combined_, combined.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int token = 0; token < kBudgetMaxTokens; ++token) {
            const float expected = __bfloat162float(__float2bfloat16(topk_ * token_value(g_rank, token)));
            for (int h = 0; h < kBudgetHidden; ++h) {
                ASSERT_EQ(__bfloat162float(combined[token * kBudgetHidden + h]), expected)
                    << "token " << token << " h " << h;
            }
        }
    }
};

TEST_P(LlGinContextBudgetTest, RankMajorDispatch) {
    for (int round = 0; round < kBudgetRounds; ++round) {
        ASSERT_NO_FATAL_FAILURE(run_rank_major()) << "round " << round;
        expect_no_rank_masked();
    }
}

TEST_P(LlGinContextBudgetTest, ExpertMajorDispatchCombine) {
    for (int round = 0; round < kBudgetRounds; ++round) {
        ASSERT_NO_FATAL_FAILURE(run_expert_major()) << "round " << round;
        expect_no_rank_masked();
    }
}

// Every rank waits for its peers' clean-barrier signals on the context keyed by its own rank.
// If the senders signal on a different context, the wait runs to the timeout.
TEST_P(LlGinContextBudgetTest, MaskCleanBarrier) {
    if (!test_case().enable_mask) GTEST_SKIP() << "needs enable_mask";
    ASSERT_NO_FATAL_FAILURE(run_expert_major());
    NCCL_ASSERT(ncclEpMaskClean(group_, g_stream));
    NCCL_ASSERT(ncclEpErrorClear(group_));
    NCCL_ASSERT(ncclEpGroupSetTimeout(group_, kCleanTimeoutNs));
    for (int round = 0; round < kBudgetRounds; ++round) {
        ASSERT_NO_FATAL_FAILURE(world_barrier());
        const auto start = std::chrono::steady_clock::now();
        NCCL_ASSERT(ncclEpMaskClean(group_, g_stream));
        const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
        EXPECT_LT(static_cast<uint64_t>(elapsed_ns), kCleanTimeoutNs / 2) << "round " << round;
        ASSERT_NO_FATAL_FAILURE(run_expert_major()) << "round " << round;
        expect_no_rank_masked();
    }
    NCCL_ASSERT(ncclEpGroupSetTimeout(group_, 0));
}

INSTANTIATE_TEST_SUITE_P(
    Budgets,
    LlGinContextBudgetTest,
    ::testing::ValuesIn(kCases),
    [](const ::testing::TestParamInfo<ContextBudgetCase>& info) {
        return "Experts" + std::to_string(info.param.experts_per_rank) + "Ctx" +
            std::to_string(info.param.num_qp_per_rank) + (info.param.enable_mask ? "Mask" : "");
    });

} // namespace

int main(int argc, char* argv[]) {
    // Read by ncclCommInitRank in ep_bootstrap.
    setenv("NCCL_P2P_DISABLE", "1", 1);
    if (!ep_bootstrap(argc, argv, "nccl_ep_ll_gin_context_budget_uid")) return 0;
    const int ret = RUN_ALL_TESTS();
    ep_teardown();
    return ret;
}
