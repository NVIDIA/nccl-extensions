/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Public-struct ABI tests:
 *   - initializers populate the public size/magic/version prefix
 *   - larger future objects are accepted and their unknown tail is ignored
 *   - undersized and wrong-type objects are rejected
 */

#include "test_common.h"
#include <algorithm>
#include <deque>
#include <nccl_device.h>
#include <sys/mman.h>
#include <unistd.h>
#include "nccl_ep/common.hpp"
#include "ht_sm_policy.hpp"

// These checks freeze every public-struct field offset in the 64-bit NCCL EP
// ABI. They do not need to run: compilation catches incompatible layout
// changes. When appending a field, add its offset and update only that
// structure's expected size; existing offsets must not change.
void ncclEpTensor_backwards_compat_test() {
    static_assert(offsetof(ncclEpTensor_t, size) == 0);
    static_assert(offsetof(ncclEpTensor_t, magic) == 4);
    static_assert(offsetof(ncclEpTensor_t, ndim) == 8);
    static_assert(offsetof(ncclEpTensor_t, datatype) == 12);
    static_assert(offsetof(ncclEpTensor_t, data) == 16);
    static_assert(offsetof(ncclEpTensor_t, win_hdl) == 24);
    static_assert(offsetof(ncclEpTensor_t, win_offset) == 32);
    static_assert(offsetof(ncclEpTensor_t, sizes) == 40);
    static_assert(sizeof(ncclEpTensor_t) == 48);
}

void ncclEpTensorAllocConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpTensorAllocConfig_t, size) == 0);
    static_assert(offsetof(ncclEpTensorAllocConfig_t, magic) == 4);
    static_assert(sizeof(ncclEpTensorAllocConfig_t) == 8);
}

void ncclEpAllocConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpAllocConfig_t, alloc_fn) == 0);
    static_assert(offsetof(ncclEpAllocConfig_t, free_fn) == 8);
    static_assert(offsetof(ncclEpAllocConfig_t, context) == 16);
    static_assert(sizeof(ncclEpAllocConfig_t) == 24);
}

void ncclEpGroupConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpGroupConfig_t, size) == 0);
    static_assert(offsetof(ncclEpGroupConfig_t, magic) == 4);
    static_assert(offsetof(ncclEpGroupConfig_t, version) == 8);
    static_assert(offsetof(ncclEpGroupConfig_t, algorithm) == 12);
    static_assert(offsetof(ncclEpGroupConfig_t, num_experts) == 16);
    static_assert(
        offsetof(ncclEpGroupConfig_t, max_dispatch_tokens_per_rank) == 20);
    static_assert(
        offsetof(ncclEpGroupConfig_t, max_recv_tokens_per_rank) == 24);
    static_assert(offsetof(ncclEpGroupConfig_t, max_token_bytes) == 28);
    static_assert(offsetof(ncclEpGroupConfig_t, rdma_buffer_size) == 32);
    static_assert(offsetof(ncclEpGroupConfig_t, num_qp_per_rank) == 40);
    static_assert(offsetof(ncclEpGroupConfig_t, num_channels) == 44);
    static_assert(offsetof(ncclEpGroupConfig_t, max_num_sms) == 48);
    static_assert(offsetof(ncclEpGroupConfig_t, alloc) == 56);
    static_assert(offsetof(ncclEpGroupConfig_t, alloc.alloc_fn) == 56);
    static_assert(offsetof(ncclEpGroupConfig_t, alloc.free_fn) == 64);
    static_assert(offsetof(ncclEpGroupConfig_t, alloc.context) == 72);
    static_assert(offsetof(ncclEpGroupConfig_t, enable_mask) == 80);
    static_assert(offsetof(ncclEpGroupConfig_t, timeout_ns) == 88);
    static_assert(offsetof(ncclEpGroupConfig_t, zero_copy) == 96);
    static_assert(offsetof(ncclEpGroupConfig_t, overflow_policy) == 100);
    static_assert(offsetof(ncclEpGroupConfig_t, num_topk) == 104);
    static_assert(offsetof(ncclEpGroupConfig_t, padding_v2) == 108);
    static_assert(offsetof(ncclEpGroupConfig_t, dispatch_num_sms) == 112);
    static_assert(offsetof(ncclEpGroupConfig_t, combine_num_sms) == 116);
    static_assert(offsetof(ncclEpGroupConfig_t, ht_flow) == 120);
    static_assert(offsetof(ncclEpGroupConfig_t, meta_exchange_policy) == 124);
    static_assert(offsetof(ncclEpGroupConfig_t, num_attn_ranks) == 128);
    static_assert(offsetof(ncclEpGroupConfig_t, padding_v4) == 132);
    static_assert(offsetof(ncclEpGroupConfig_t, dispatch_bwd_num_sms) == 136);
    static_assert(offsetof(ncclEpGroupConfig_t, combine_bwd_num_sms) == 140);
    static_assert(offsetof(ncclEpGroupConfig_t, max_num_ranks) == 144);
    static_assert(offsetof(ncclEpGroupConfig_t, elasticity_mode) == 148);
    static_assert(sizeof(ncclEpGroupConfig_t) == 152);
}

void ncclEpLayoutInfo_backwards_compat_test() {
    static_assert(offsetof(ncclEpLayoutInfo_t, size) == 0);
    static_assert(offsetof(ncclEpLayoutInfo_t, magic) == 4);
    static_assert(offsetof(ncclEpLayoutInfo_t, expert_counters) == 8);
    static_assert(offsetof(ncclEpLayoutInfo_t, src_rank_counters) == 16);
    static_assert(offsetof(ncclEpLayoutInfo_t, expert_offsets) == 24);
    static_assert(offsetof(ncclEpLayoutInfo_t, recv_total_counter) == 32);
    static_assert(offsetof(ncclEpLayoutInfo_t, recv_topk_idx_kind) == 40);
    static_assert(offsetof(ncclEpLayoutInfo_t, padding_v2) == 44);
    static_assert(offsetof(ncclEpLayoutInfo_t, src_rank_offsets) == 48);
    static_assert(sizeof(ncclEpLayoutInfo_t) == 56);
}

void ncclEpDispatchInputs_backwards_compat_test() {
    static_assert(offsetof(ncclEpDispatchInputs_t, size) == 0);
    static_assert(offsetof(ncclEpDispatchInputs_t, magic) == 4);
    static_assert(offsetof(ncclEpDispatchInputs_t, tokens) == 8);
    static_assert(offsetof(ncclEpDispatchInputs_t, topk_weights) == 16);
    static_assert(offsetof(ncclEpDispatchInputs_t, scales) == 24);
    static_assert(sizeof(ncclEpDispatchInputs_t) == 32);
}

void ncclEpSignal_backwards_compat_test() {
    static_assert(offsetof(ncclEpSignal_t, size) == 0);
    static_assert(offsetof(ncclEpSignal_t, magic) == 4);
    static_assert(offsetof(ncclEpSignal_t, tile_rows) == 8);
    static_assert(offsetof(ncclEpSignal_t, tile_cols) == 12);
    static_assert(offsetof(ncclEpSignal_t, signal) == 16);
    static_assert(sizeof(ncclEpSignal_t) == 24);
}

void ncclEpDispatchOutputs_backwards_compat_test() {
    static_assert(offsetof(ncclEpDispatchOutputs_t, size) == 0);
    static_assert(offsetof(ncclEpDispatchOutputs_t, magic) == 4);
    static_assert(offsetof(ncclEpDispatchOutputs_t, tokens) == 8);
    static_assert(offsetof(ncclEpDispatchOutputs_t, topk_weights) == 16);
    static_assert(offsetof(ncclEpDispatchOutputs_t, scales) == 24);
    static_assert(offsetof(ncclEpDispatchOutputs_t, topk_idx) == 32);
    static_assert(offsetof(ncclEpDispatchOutputs_t, dispatch_signal) == 40);
    static_assert(sizeof(ncclEpDispatchOutputs_t) == 48);
}

void ncclEpCombineInputs_backwards_compat_test() {
    static_assert(offsetof(ncclEpCombineInputs_t, size) == 0);
    static_assert(offsetof(ncclEpCombineInputs_t, magic) == 4);
    static_assert(offsetof(ncclEpCombineInputs_t, tokens) == 8);
    static_assert(offsetof(ncclEpCombineInputs_t, topk_weights) == 16);
    static_assert(offsetof(ncclEpCombineInputs_t, scales) == 24);
    static_assert(offsetof(ncclEpCombineInputs_t, combine_signal) == 32);
    static_assert(sizeof(ncclEpCombineInputs_t) == 40);
}

void ncclEpCombineOutputs_backwards_compat_test() {
    static_assert(offsetof(ncclEpCombineOutputs_t, size) == 0);
    static_assert(offsetof(ncclEpCombineOutputs_t, magic) == 4);
    static_assert(offsetof(ncclEpCombineOutputs_t, tokens) == 8);
    static_assert(offsetof(ncclEpCombineOutputs_t, topk_weights) == 16);
    static_assert(sizeof(ncclEpCombineOutputs_t) == 24);
}

void ncclEpHandleConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpHandleConfig_t, size) == 0);
    static_assert(offsetof(ncclEpHandleConfig_t, magic) == 4);
    static_assert(
        offsetof(
            ncclEpHandleConfig_t,
            dispatch_output_per_expert_alignment) == 8);
    static_assert(offsetof(ncclEpHandleConfig_t, dispatch_output_compact) == 16);
    static_assert(offsetof(ncclEpHandleConfig_t, padding_v2) == 20);
    static_assert(sizeof(ncclEpHandleConfig_t) == 24);
}

void ncclEpHandleUpdateConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpHandleUpdateConfig_t, size) == 0);
    static_assert(offsetof(ncclEpHandleUpdateConfig_t, magic) == 4);
    static_assert(offsetof(ncclEpHandleUpdateConfig_t, max_num_tokens) == 8);
    static_assert(sizeof(ncclEpHandleUpdateConfig_t) == 12);
}

void ncclEpHandleState_backwards_compat_test() {
    static_assert(offsetof(ncclEpHandleState_t, size) == 0);
    static_assert(offsetof(ncclEpHandleState_t, magic) == 4);
    static_assert(offsetof(ncclEpHandleState_t, num_tokens) == 8);
    static_assert(offsetof(ncclEpHandleState_t, num_topk) == 12);
    static_assert(offsetof(ncclEpHandleState_t, topk_idx_datatype) == 16);
    static_assert(sizeof(ncclEpHandleState_t) == 20);
}

void ncclEpDispatchConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpDispatchConfig_t, size) == 0);
    static_assert(offsetof(ncclEpDispatchConfig_t, magic) == 4);
    static_assert(offsetof(ncclEpDispatchConfig_t, send_only) == 8);
    static_assert(offsetof(ncclEpDispatchConfig_t, round_scales) == 12);
    static_assert(offsetof(ncclEpDispatchConfig_t, pass_direction) == 16);
    static_assert(
        offsetof(ncclEpDispatchConfig_t, quant_recipe) == 20);
    static_assert(sizeof(ncclEpDispatchConfig_t) == 24);
}

void ncclEpCombineConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpCombineConfig_t, size) == 0);
    static_assert(offsetof(ncclEpCombineConfig_t, magic) == 4);
    static_assert(offsetof(ncclEpCombineConfig_t, send_only) == 8);
    static_assert(offsetof(ncclEpCombineConfig_t, pass_direction) == 12);
    static_assert(
        offsetof(ncclEpCombineConfig_t, quant_recipe) == 16);
    static_assert(sizeof(ncclEpCombineConfig_t) == 20);
}

void ncclEpCompleteConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpCompleteConfig_t, size) == 0);
    static_assert(offsetof(ncclEpCompleteConfig_t, magic) == 4);
    static_assert(sizeof(ncclEpCompleteConfig_t) == 8);
}

void ncclEpGroupPrepareResizeConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpGroupPrepareResizeConfig_t, size) == 0);
    static_assert(offsetof(ncclEpGroupPrepareResizeConfig_t, magic) == 4);
    static_assert(sizeof(ncclEpGroupPrepareResizeConfig_t) == 8);
}

void ncclEpGroupFinishResizeConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpGroupFinishResizeConfig_t, size) == 0);
    static_assert(offsetof(ncclEpGroupFinishResizeConfig_t, magic) == 4);
    static_assert(sizeof(ncclEpGroupFinishResizeConfig_t) == 8);
}

void ncclEpGroupLeaveConfig_backwards_compat_test() {
    static_assert(offsetof(ncclEpGroupLeaveConfig_t, size) == 0);
    static_assert(offsetof(ncclEpGroupLeaveConfig_t, magic) == 4);
    static_assert(sizeof(ncclEpGroupLeaveConfig_t) == 8);
}

class PublicStructAbiRuntimeTest : public EpTestBase {};

static ncclEpGroupConfig_t htFlowTestConfig() {
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    config.num_experts = kNumExperts;
    config.num_topk = kTopK;
    config.max_dispatch_tokens_per_rank = kNumTokens;
    config.max_recv_tokens_per_rank = kMaxRecvSlots;
    config.max_token_bytes = kHidden * sizeof(nv_bfloat16);
    return config;
}

template <typename T>
static void expectPublicStructPrefix(
    const T& value,
    unsigned int expected_size,
    unsigned int expected_magic) {
    EXPECT_EQ(value.size, expected_size);
    EXPECT_EQ(value.magic, expected_magic);
}

TEST(PublicStructAbiTest, InitializersPopulatePrefix) {
    ncclEpTensor_t tensor = NCCL_EP_TENSOR_INIT;
    expectPublicStructPrefix(tensor, NCCL_EP_TENSOR_SIZE, NCCL_EP_TENSOR_MAGIC);

    ncclEpTensorAllocConfig_t tensor_alloc = NCCL_EP_TENSOR_ALLOC_CONFIG_INIT;
    ncclEpGroupConfig_t group = NCCL_EP_GROUP_CONFIG_INIT;
    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    ncclEpDispatchInputs_t dispatch_inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t dispatch_outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    ncclEpSignal_t signal = NCCL_EP_SIGNAL_INIT;
    ncclEpHandleConfig_t handle = NCCL_EP_HANDLE_CONFIG_INIT;
    ncclEpHandleState_t handle_state = NCCL_EP_HANDLE_STATE_INIT;
    ncclEpDispatchConfig_t dispatch = NCCL_EP_DISPATCH_CONFIG_INIT;
    ncclEpCombineConfig_t combine = NCCL_EP_COMBINE_CONFIG_INIT;
    ncclEpCompleteConfig_t complete = NCCL_EP_COMPLETE_CONFIG_INIT;
    ncclEpGroupPrepareResizeConfig_t prepare_resize = NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_INIT;
    ncclEpGroupFinishResizeConfig_t finish_resize = NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_INIT;
    ncclEpGroupLeaveConfig_t leave = NCCL_EP_GROUP_LEAVE_CONFIG_INIT;

    expectPublicStructPrefix(
        tensor_alloc, NCCL_EP_TENSOR_ALLOC_CONFIG_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(group, NCCL_EP_GROUP_CONFIG_SIZE, NCCL_EP_MAGIC);
    EXPECT_EQ(group.version, NCCL_EP_API_VERSION);
    expectPublicStructPrefix(layout, NCCL_EP_LAYOUT_INFO_SIZE, NCCL_EP_MAGIC);
    EXPECT_EQ(group.dispatch_num_sms, NCCL_EP_AUTO);
    EXPECT_EQ(group.combine_num_sms, NCCL_EP_AUTO);
    EXPECT_EQ(group.ht_flow, NCCL_EP_HT_FLOW_AUTO);
    EXPECT_EQ(group.meta_exchange_policy, NCCL_EP_META_EXCHANGE_AUTO);
    EXPECT_EQ(group.num_attn_ranks, 0u);
    EXPECT_EQ(group.elasticity_mode, NCCL_EP_ELASTICITY_OFF);
    EXPECT_EQ(group.max_num_ranks, 0u);
    expectPublicStructPrefix(
        dispatch_inputs, NCCL_EP_DISPATCH_INPUTS_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(
        dispatch_outputs, NCCL_EP_DISPATCH_OUTPUTS_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(
        combine_inputs, NCCL_EP_COMBINE_INPUTS_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(
        combine_outputs, NCCL_EP_COMBINE_OUTPUTS_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(signal, NCCL_EP_SIGNAL_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(handle, NCCL_EP_HANDLE_CONFIG_SIZE, NCCL_EP_MAGIC);
    ncclEpHandleUpdateConfig_t update = NCCL_EP_HANDLE_UPDATE_CONFIG_INIT;
    expectPublicStructPrefix(update, NCCL_EP_HANDLE_UPDATE_CONFIG_SIZE, NCCL_EP_MAGIC);
    EXPECT_EQ(update.max_num_tokens, NCCL_EP_AUTO);
    expectPublicStructPrefix(
        handle_state, NCCL_EP_HANDLE_STATE_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(
        dispatch, NCCL_EP_DISPATCH_CONFIG_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(
        combine, NCCL_EP_COMBINE_CONFIG_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(
        complete, NCCL_EP_COMPLETE_CONFIG_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(prepare_resize, NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(finish_resize, NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_SIZE, NCCL_EP_MAGIC);
    expectPublicStructPrefix(leave, NCCL_EP_GROUP_LEAVE_CONFIG_SIZE, NCCL_EP_MAGIC);
}

TEST(PublicStructAbiTest, TensorAllocConfigSizeCompatibility) {
    // Simulate a future caller: the known V1 prefix reports a larger object
    // and carries an unknown tail. The library must accept and ignore it.
    struct FutureTensorAllocConfig {
        ncclEpTensorAllocConfig_t v1;
        uint64_t future_field;
    } future = {NCCL_EP_TENSOR_ALLOC_CONFIG_INIT, 0x12345678u};
    future.v1.size = sizeof(future);

    const size_t dims[1] = {1};
    ncclEpTensor_t* allocated = nullptr;
    EXPECT_EQ(
        ncclEpTensorAlloc(&allocated, 1, ncclUint8, dims, &future.v1),
        ncclSuccess);
    ASSERT_NE(allocated, nullptr);
    EXPECT_EQ(ncclEpTensorDestroy(allocated), ncclSuccess);

    ncclEpTensorAllocConfig_t too_small = NCCL_EP_TENSOR_ALLOC_CONFIG_INIT;
    too_small.size = NCCL_EP_TENSOR_ALLOC_CONFIG_V1_SIZE - 1;
    allocated = nullptr;
    EXPECT_EQ(
        ncclEpTensorAlloc(&allocated, 1, ncclUint8, dims, &too_small),
        ncclInvalidArgument);
    EXPECT_EQ(allocated, nullptr);

    ncclEpTensorAllocConfig_t wrong_magic = NCCL_EP_TENSOR_ALLOC_CONFIG_INIT;
    wrong_magic.magic ^= 1u;
    EXPECT_EQ(
        ncclEpTensorAlloc(&allocated, 1, ncclUint8, dims, &wrong_magic),
        ncclInvalidArgument);
    EXPECT_EQ(allocated, nullptr);
}

TEST_F(PublicStructAbiRuntimeTest, HtFlowRejectsInvalidAndLlSelections) {
    ncclEpGroup_t group = nullptr;
    ncclEpGroupConfig_t config = htFlowTestConfig();
    config.ht_flow = static_cast<ncclEpHtFlow_t>(NCCL_EP_HT_FLOW_PULL_PUSH + 1);
    EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidArgument);
    EXPECT_EQ(group, nullptr);

    config.ht_flow = NCCL_EP_HT_FLOW_AUTO;
    config.meta_exchange_policy = static_cast<ncclEpMetaExchangePolicy_t>(
        NCCL_EP_META_EXCHANGE_FORCE_SCAN + 1);
    EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidArgument);
    EXPECT_EQ(group, nullptr);

    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.meta_exchange_policy = NCCL_EP_META_EXCHANGE_AUTO;
    config.ht_flow = NCCL_EP_HT_FLOW_PUSH_PULL;
    EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidUsage);
    EXPECT_EQ(group, nullptr);

    config.ht_flow = NCCL_EP_HT_FLOW_AUTO;
    config.meta_exchange_policy = NCCL_EP_META_EXCHANGE_FORCE_SCAN;
    EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidUsage);
    EXPECT_EQ(group, nullptr);
}

static ncclEpGroupConfig_t elasticTestConfig() {
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.num_experts = 2 * g_nranks;
    config.max_dispatch_tokens_per_rank = kNumTokens;
    config.max_recv_tokens_per_rank = NCCL_EP_AUTO;
    config.max_token_bytes = kHidden * sizeof(nv_bfloat16);
    config.rdma_buffer_size = 1ul << 20;
    config.enable_mask = 1;
    config.elasticity_mode = NCCL_EP_ELASTICITY_ON;
    config.max_num_ranks = g_nranks;
    return config;
}

TEST_F(PublicStructAbiRuntimeTest, ElasticityRejectsIncompleteConfig) {
    const ncclEpGroupConfig_t valid = elasticTestConfig();

    auto expect_rejected = [&](const ncclEpGroupConfig_t& config) {
        ncclEpGroup_t group = nullptr;
        EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidUsage);
        EXPECT_EQ(group, nullptr);
    };

    ncclEpGroupConfig_t config = valid;
    config.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
    expect_rejected(config);

    config = valid;
    config.enable_mask = 0;
    expect_rejected(config);

    config = valid;
    config.rdma_buffer_size = NCCL_EP_AUTO;
    expect_rejected(config);

    if (g_nranks % 2 == 0) {
        config = valid;
        config.num_attn_ranks = g_nranks / 2;
        expect_rejected(config);
    }

    config = valid;
    config.zero_copy = NCCL_EP_ZERO_COPY_ON;
    expect_rejected(config);

    config = valid;
    config.max_num_ranks = 0;
    expect_rejected(config);

    config = valid;
    config.max_num_ranks = g_nranks - 1;
    expect_rejected(config);

    if (g_nranks > 1) {
        config = valid;
        config.num_experts = 2 * g_nranks + 1;
        expect_rejected(config);
    }

    {
        ScopedEnvVar combine_lsa_env("NCCL_EP_COMBINE_LSA", "lamport");
        config = valid;
        config.num_topk = 0;
        expect_rejected(config);
    }

    config = valid;
    config.elasticity_mode = static_cast<ncclEpElasticityMode_t>(NCCL_EP_ELASTICITY_ON + 1);
    ncclEpGroup_t group = nullptr;
    EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidArgument);
    EXPECT_EQ(group, nullptr);
}

TEST_F(PublicStructAbiRuntimeTest, MembershipCallsRejectInvalidUsage) {
    // g_ep_group is not in elasticity mode.
    EXPECT_EQ(ncclEpGroupPrepareResize(g_ep_group, g_comm, nullptr), ncclInvalidUsage);
    EXPECT_EQ(ncclEpGroupFinishResize(g_ep_group, nullptr, g_stream), ncclInvalidUsage);
    EXPECT_EQ(ncclEpGroupLeave(g_ep_group, nullptr, g_stream), ncclInvalidUsage);
    EXPECT_EQ(ncclEpGroupPrepareResize(nullptr, g_comm, nullptr), ncclInvalidArgument);
    EXPECT_EQ(ncclEpGroupPrepareResize(g_ep_group, nullptr, nullptr), ncclInvalidArgument);
    EXPECT_EQ(ncclEpGroupFinishResize(nullptr, nullptr, g_stream), ncclInvalidArgument);
    EXPECT_EQ(ncclEpGroupLeave(nullptr, nullptr, g_stream), ncclInvalidArgument);

    ncclEpGroupPrepareResizeConfig_t prepare_resize_bad_size = NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_INIT;
    prepare_resize_bad_size.size = NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_V1_SIZE - 1;
    EXPECT_EQ(ncclEpGroupPrepareResize(g_ep_group, g_comm, &prepare_resize_bad_size), ncclInvalidArgument);
    ncclEpGroupPrepareResizeConfig_t prepare_resize_bad_magic = NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_INIT;
    prepare_resize_bad_magic.magic ^= 1u;
    EXPECT_EQ(ncclEpGroupPrepareResize(g_ep_group, g_comm, &prepare_resize_bad_magic), ncclInvalidArgument);

    ncclEpGroupFinishResizeConfig_t finish_resize_bad_size = NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_INIT;
    finish_resize_bad_size.size = NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_V1_SIZE - 1;
    EXPECT_EQ(ncclEpGroupFinishResize(g_ep_group, &finish_resize_bad_size, g_stream), ncclInvalidArgument);
    ncclEpGroupFinishResizeConfig_t finish_resize_bad_magic = NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_INIT;
    finish_resize_bad_magic.magic ^= 1u;
    EXPECT_EQ(ncclEpGroupFinishResize(g_ep_group, &finish_resize_bad_magic, g_stream), ncclInvalidArgument);

    ncclEpGroupLeaveConfig_t leave_bad_size = NCCL_EP_GROUP_LEAVE_CONFIG_INIT;
    leave_bad_size.size = NCCL_EP_GROUP_LEAVE_CONFIG_V1_SIZE - 1;
    EXPECT_EQ(ncclEpGroupLeave(g_ep_group, &leave_bad_size, g_stream), ncclInvalidArgument);
    ncclEpGroupLeaveConfig_t leave_bad_magic = NCCL_EP_GROUP_LEAVE_CONFIG_INIT;
    leave_bad_magic.magic ^= 1u;
    EXPECT_EQ(ncclEpGroupLeave(g_ep_group, &leave_bad_magic, g_stream), ncclInvalidArgument);

    ncclEpGroup_t joined = reinterpret_cast<ncclEpGroup_t>(0x1);
    EXPECT_EQ(ncclEpGroupJoin(&joined, nullptr, nullptr), ncclInvalidArgument);
    EXPECT_EQ(joined, nullptr);

    ncclEpGroupConfig_t config = elasticTestConfig();
    config.elasticity_mode = NCCL_EP_ELASTICITY_OFF;
    joined = reinterpret_cast<ncclEpGroup_t>(0x1);
    EXPECT_EQ(ncclEpGroupJoin(&joined, g_comm, &config), ncclInvalidUsage);
    EXPECT_EQ(joined, nullptr);
}

static void expectMaskPrefix(ncclEpGroup_t group, int max_num_ranks, int active) {
    int* d_mask = nullptr;
    ASSERT_EQ(cudaMalloc(&d_mask, max_num_ranks * sizeof(int)), cudaSuccess);
    ASSERT_EQ(ncclEpMaskQuery(group, d_mask, g_stream), ncclSuccess);
    std::vector<int> mask(max_num_ranks, -1);
    ASSERT_EQ(cudaMemcpyAsync(mask.data(), d_mask, max_num_ranks * sizeof(int), cudaMemcpyDeviceToHost, g_stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    cudaFree(d_mask);
    for (int r = 0; r < max_num_ranks; ++r) {
        EXPECT_EQ(mask[r], r < active ? 1 : 0) << "slot " << r;
    }
}

// Comms are split from g_comm so the test owns them and can destroy the old one
// after commit, as the elastic lifecycle does.
TEST_F(PublicStructAbiRuntimeTest, MembershipPrepareFinishResize) {
    ncclComm_t comm_a = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, 0, g_rank, &comm_a, nullptr), ncclSuccess);
    const ncclEpGroupConfig_t config = elasticTestConfig();
    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, comm_a, &config), ncclSuccess);
    expectMaskPrefix(group, g_nranks, g_nranks);

    EXPECT_EQ(ncclEpGroupPrepareResize(group, comm_a, nullptr), ncclInvalidUsage);

    // With nothing staged, commit resets in place and turns on every rank of the comm.
    std::vector<int> off_mask(g_nranks, 1);
    off_mask[g_nranks - 1] = 0;
    ASSERT_EQ(ncclEpMaskUpdate(group, off_mask.data(), g_stream), ncclSuccess);
    ASSERT_EQ(ncclEpGroupFinishResize(group, nullptr, g_stream), ncclSuccess);
    expectMaskPrefix(group, g_nranks, g_nranks);

    ncclComm_t comm_b = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, 0, g_rank, &comm_b, nullptr), ncclSuccess);
    ncclEpGroupPrepareResizeConfig_t prepare_resize_bad_magic = NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_INIT;
    prepare_resize_bad_magic.magic ^= 1u;
    EXPECT_EQ(ncclEpGroupPrepareResize(group, comm_b, &prepare_resize_bad_magic), ncclInvalidArgument);
    const ncclEpGroupPrepareResizeConfig_t prepare_resize_config = NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_INIT;
    ASSERT_EQ(ncclEpGroupPrepareResize(group, comm_b, &prepare_resize_config), ncclSuccess);
    EXPECT_EQ(ncclEpGroupPrepareResize(group, comm_b, nullptr), ncclInvalidUsage);
    ncclEpGroupFinishResizeConfig_t finish_resize_bad_magic = NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_INIT;
    finish_resize_bad_magic.magic ^= 1u;
    EXPECT_EQ(ncclEpGroupFinishResize(group, &finish_resize_bad_magic, g_stream), ncclInvalidArgument);
    const ncclEpGroupFinishResizeConfig_t finish_resize_config = NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_INIT;
    ASSERT_EQ(ncclEpGroupFinishResize(group, &finish_resize_config, g_stream), ncclSuccess);
    expectMaskPrefix(group, g_nranks, g_nranks);

    // The group now runs on comm_b, so comm_a can go first. Destroy fences over comm_b.
    ASSERT_EQ(ncclCommDestroy(comm_a), ncclSuccess);
    ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    ASSERT_EQ(ncclCommDestroy(comm_b), ncclSuccess);
}

// Leave retires the group without switching or resetting it.
TEST_F(PublicStructAbiRuntimeTest, MembershipLeaveKeepsState) {
    ncclComm_t comm_a = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, 0, g_rank, &comm_a, nullptr), ncclSuccess);
    const ncclEpGroupConfig_t config = elasticTestConfig();
    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, comm_a, &config), ncclSuccess);

    std::vector<int> off_mask(g_nranks, 1);
    off_mask[g_nranks - 1] = 0;
    ASSERT_EQ(ncclEpMaskUpdate(group, off_mask.data(), g_stream), ncclSuccess);
    ncclEpGroupLeaveConfig_t leave_bad_magic = NCCL_EP_GROUP_LEAVE_CONFIG_INIT;
    leave_bad_magic.magic ^= 1u;
    EXPECT_EQ(ncclEpGroupLeave(group, &leave_bad_magic, g_stream), ncclInvalidArgument);
    const ncclEpGroupLeaveConfig_t leave_config = NCCL_EP_GROUP_LEAVE_CONFIG_INIT;
    ASSERT_EQ(ncclEpGroupLeave(group, &leave_config, g_stream), ncclSuccess);
    expectMaskPrefix(group, g_nranks, g_nranks - 1);

    EXPECT_EQ(ncclEpGroupPrepareResize(group, g_comm, nullptr), ncclInvalidUsage);
    EXPECT_EQ(ncclEpGroupFinishResize(group, nullptr, g_stream), ncclInvalidUsage);
    EXPECT_EQ(ncclEpGroupLeave(group, nullptr, g_stream), ncclInvalidUsage);
    expectMaskPrefix(group, g_nranks, g_nranks - 1);

    ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    ASSERT_EQ(ncclCommDestroy(comm_a), ncclSuccess);
}

static void hostBarrier() {
    int* d_value = nullptr;
    ASSERT_EQ(cudaMalloc(&d_value, sizeof(int)), cudaSuccess);
    ASSERT_EQ(ncclAllReduce(d_value, d_value, 1, ncclInt, ncclSum, g_comm, g_stream), ncclSuccess);
    ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    cudaFree(d_value);
}

static void expectGroupRetired(ncclEpGroup_t group) {
    EXPECT_EQ(ncclEpGroupFinishResize(group, nullptr, g_stream), ncclInvalidUsage);
    EXPECT_EQ(ncclEpGroupPrepareResize(group, g_comm, nullptr), ncclInvalidUsage);
    EXPECT_EQ(ncclEpGroupLeave(group, nullptr, g_stream), ncclInvalidUsage);
}

// Shrinks the group by its last rank. The leaver joins the survivors' device barrier over comm_a from leave.
TEST_F(PublicStructAbiRuntimeTest, MembershipShrinkWithBarrier) {
    if (g_nranks < 2) GTEST_SKIP() << "needs a survivor and a leaver";
    ncclComm_t comm_a = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, 0, g_rank, &comm_a, nullptr), ncclSuccess);
    const ncclEpGroupConfig_t config = elasticTestConfig();
    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, comm_a, &config), ncclSuccess);

    const bool leaving = g_rank == g_nranks - 1;
    ncclComm_t comm_b = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, leaving ? NCCL_SPLIT_NOCOLOR : 0, g_rank, &comm_b, nullptr), ncclSuccess);

    if (leaving) {
        ASSERT_EQ(ncclEpGroupLeave(group, nullptr, g_stream), ncclSuccess);
        ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
        ASSERT_EQ(ncclCommDestroy(comm_a), ncclSuccess);
    } else {
        ASSERT_EQ(ncclEpGroupPrepareResize(group, comm_b, nullptr), ncclSuccess);
        ASSERT_EQ(ncclEpGroupFinishResize(group, nullptr, g_stream), ncclSuccess);
        expectMaskPrefix(group, g_nranks, g_nranks - 1);
        ASSERT_EQ(ncclCommDestroy(comm_a), ncclSuccess);
        ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
        ASSERT_EQ(ncclCommDestroy(comm_b), ncclSuccess);
    }
}

// Runs the comm_a barrier alone on either the survivors (via FinishResize) or the leaver (via Leave) with a
// short timeout. The timed-out side retires and destroys its group locally before the other side does.
static void shrinkWithBarrierTimeout(bool leaver_times_out) {
    ncclComm_t comm_a = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, 0, g_rank, &comm_a, nullptr), ncclSuccess);
    ncclEpGroupConfig_t config = elasticTestConfig();
    config.timeout_ns = 200000000ull;
    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, comm_a, &config), ncclSuccess);

    const bool leaving = g_rank == g_nranks - 1;
    ncclComm_t comm_b = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, leaving ? NCCL_SPLIT_NOCOLOR : 0, g_rank, &comm_b, nullptr), ncclSuccess);
    if (!leaving) ASSERT_EQ(ncclEpGroupPrepareResize(group, comm_b, nullptr), ncclSuccess);

    const bool timed_out_side = leaving == leaver_times_out;
    if (timed_out_side) {
        if (leaving) {
            EXPECT_EQ(ncclEpGroupLeave(group, nullptr, g_stream), ncclTimeout);
        } else {
            EXPECT_EQ(ncclEpGroupFinishResize(group, nullptr, g_stream), ncclTimeout);
        }
        expectGroupRetired(group);
    }
    hostBarrier();
    if (!timed_out_side) {
        const ncclResult_t res = ncclEpGroupLeave(group, nullptr, g_stream);
        EXPECT_TRUE(res == ncclSuccess || res == ncclTimeout);
        expectGroupRetired(group);
    }
    hostBarrier();

    // Destroy on the timed-out side first while the other ranks wait, proving destroy skips ncclBarrier.
    if (timed_out_side) {
        ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    }
    hostBarrier();
    if (!timed_out_side) {
        ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    }

    ASSERT_EQ(ncclCommDestroy(comm_a), ncclSuccess);
    if (!leaving) {
        ASSERT_EQ(ncclCommDestroy(comm_b), ncclSuccess);
    }
}

// A survivor's pre-switch barrier timeout returns ncclTimeout, retires the group, and lets destroy run locally.
TEST_F(PublicStructAbiRuntimeTest, MembershipFinishResizeBarrierTimeout) {
    if (g_nranks < 2) GTEST_SKIP() << "needs a survivor and a leaver";
    shrinkWithBarrierTimeout(false);
}

// Survivors pass the pre-switch barrier over comm_a, switch to comm_b, release comm_a, and time out in the
// post-switch barrier over comm_b because the joiner withholds FinishResize. They retire and destroy locally.
TEST_F(PublicStructAbiRuntimeTest, MembershipFinishResizePostSwitchBarrierTimeout) {
    if (g_nranks < 2) GTEST_SKIP() << "needs a survivor and a joiner";
    const bool joining = g_rank == g_nranks - 1;
    ncclComm_t comm_a = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, joining ? NCCL_SPLIT_NOCOLOR : 0, g_rank, &comm_a, nullptr), ncclSuccess);
    ncclComm_t comm_b = nullptr;
    ASSERT_EQ(ncclCommSplit(g_comm, 0, g_rank, &comm_b, nullptr), ncclSuccess);

    ncclEpGroupConfig_t config = elasticTestConfig();
    config.timeout_ns = 200000000ull;
    ncclEpGroup_t group = nullptr;
    if (joining) {
        ASSERT_EQ(ncclEpGroupJoin(&group, comm_b, &config), ncclSuccess);
    } else {
        ASSERT_EQ(ncclEpCreateGroup(&group, comm_a, &config), ncclSuccess);
        ASSERT_EQ(ncclEpGroupPrepareResize(group, comm_b, nullptr), ncclSuccess);
    }

    if (!joining) {
        EXPECT_EQ(ncclEpGroupFinishResize(group, nullptr, g_stream), ncclTimeout);
        expectGroupRetired(group);
    }
    hostBarrier();
    if (joining) {
        const ncclResult_t res = ncclEpGroupLeave(group, nullptr, g_stream);
        EXPECT_TRUE(res == ncclSuccess || res == ncclTimeout);
        expectGroupRetired(group);
    }
    hostBarrier();

    // Destroy on survivors first while the joiner waits, proving destroy skips ncclBarrier on comm_b.
    if (!joining) {
        ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    }
    hostBarrier();
    if (joining) {
        ASSERT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    }

    if (!joining) {
        ASSERT_EQ(ncclCommDestroy(comm_a), ncclSuccess);
    }
    ASSERT_EQ(ncclCommDestroy(comm_b), ncclSuccess);
}

// A leaver's barrier timeout returns ncclTimeout, retires the group, and lets destroy run locally.
TEST_F(PublicStructAbiRuntimeTest, MembershipLeaveBarrierTimeout) {
    if (g_nranks < 2) GTEST_SKIP() << "needs a survivor and a leaver";
    shrinkWithBarrierTimeout(true);
}

TEST_F(PublicStructAbiRuntimeTest, HtDefaultsAndOverridesApplyPerHandleLayout) {
    ScopedEnvVar comm_env("NCCL_EP_COMM_SMS", nullptr);
    ScopedEnvVar dispatch_env("NCCL_EP_DISPATCH_SMS", nullptr);
    ScopedEnvVar combine_env("NCCL_EP_COMBINE_SMS", nullptr);
    ScopedEnvVar chunk_env("NCCL_EP_TOKENS_PER_CHUNK", nullptr);
    ScopedEnvVar dispatch_chunk_env("NCCL_EP_DISPATCH_TOKENS_PER_CHUNK", nullptr);
    int device = 0;
    cudaDeviceProp prop{};
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaGetDeviceProperties(&prop, device), cudaSuccess);
    const unsigned int device_sm = static_cast<unsigned int>(prop.major * 10 + prop.minor);
    struct SmCase {
        unsigned int shared_config, dispatch_config, combine_config;
        const char* shared_env;
        const char* dispatch_env;
        const char* combine_env;
        unsigned int expected_dispatch, expected_combine;
        unsigned int max_dispatch_tokens;
    };
    // Zero expected values select the architecture/layout default.
    const SmCase cases[] = {
        {0, 0, 0, nullptr, nullptr, nullptr, 0, 0, kNumTokens},
        {20, 0, 0, nullptr, nullptr, nullptr, 20, 20, kNumTokens},
        {0, 18, 0, nullptr, nullptr, nullptr, 18, 0, kNumTokens},
        {0, 0, 0, "22", nullptr, nullptr, 22, 22, kNumTokens},
        {0, 0, 0, nullptr, nullptr, "12", 0, 12, kNumTokens},
        {0, 0, 0, "0", "0", nullptr, 0, 0, kNumTokens},
        {20, 18, 19, "22", "12", nullptr, 12, 22, kNumTokens},
        {0, 0, 0, nullptr, nullptr, nullptr, 0, 0, 8191},
        {0, 0, 0, nullptr, nullptr, nullptr, 0, 0, 8192},
        {20, 0, 0, nullptr, nullptr, nullptr, 20, 20, 8192},
        {0, 18, 0, nullptr, nullptr, nullptr, 18, 0, 8192},
        {0, 0, 0, nullptr, nullptr, "12", 0, 12, 8192},
    };
    for (const auto& test_case : cases) {
        ScopedEnvVar shared_override("NCCL_EP_COMM_SMS", test_case.shared_env);
        ScopedEnvVar dispatch_override("NCCL_EP_DISPATCH_SMS", test_case.dispatch_env);
        ScopedEnvVar combine_override("NCCL_EP_COMBINE_SMS", test_case.combine_env);
        ncclEpGroupConfig_t config = htFlowTestConfig();
        config.max_num_sms = test_case.shared_config;
        config.max_dispatch_tokens_per_rank = test_case.max_dispatch_tokens;
        config.max_recv_tokens_per_rank =
            std::max(config.max_recv_tokens_per_rank, test_case.max_dispatch_tokens);
        config.dispatch_num_sms = test_case.dispatch_config;
        config.combine_num_sms = test_case.combine_config;
        ncclEpGroup_t group = nullptr;
        ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
        // AUTO budgets follow the table of this architecture, NCCL_EP_HT_GIN_PROTOCOL and the resolved flow.
        const nccl_ep::HtSmDefaults defaults =
            nccl_ep::ht_sm_defaults(device_sm, ht_group_unordered_sm_table(group));
        for (auto layout : {NCCL_EP_LAYOUT_FLAT, NCCL_EP_LAYOUT_EXPERT_MAJOR}) {
            SCOPED_TRACE(::testing::Message() << "layout=" << layout
                         << " shared=" << test_case.shared_config << " dispatch=" << test_case.dispatch_config);
            const bool flat = layout == NCCL_EP_LAYOUT_FLAT;
            const unsigned int fallback = flat ? defaults.flat_dispatch : defaults.expert_major_dispatch;
            const unsigned int expected_d = test_case.expected_dispatch ? test_case.expected_dispatch : fallback;
            const unsigned int combine_fallback = flat
                ? nccl_ep::ht_flat_combine_default_sms(defaults, test_case.max_dispatch_tokens)
                : defaults.expert_major_combine;
            const unsigned int expected_c = test_case.expected_combine ? test_case.expected_combine : combine_fallback;
            ncclEpHandle_t handle = nullptr;
            ASSERT_EQ(ncclEpCreateHandle(&handle, group, layout, topk_idx_, nullptr, nullptr, g_stream), ncclSuccess);
            ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
            unsigned int dispatch_sms = 0, combine_sms = 0;
            ncclEpHandle_test_getSmBudgets(handle, NCCL_EP_FWD_PASS, &dispatch_sms, &combine_sms);
            EXPECT_EQ(dispatch_sms, expected_d);
            EXPECT_EQ(combine_sms, expected_c);
            const int expected_chunk = ncclTeamLsa(g_comm).nRanks == g_nranks
                ? static_cast<int>(nccl_ep::align(4 * expected_d, 32u)) : 64;
            EXPECT_EQ(ncclEpHandle_test_getCombineTokensPerChunk(handle), expected_chunk);
            EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
        }
        EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    }
}

TEST_F(PublicStructAbiRuntimeTest, BackwardSmBudgets) {
    const char* const kSmEnv[] = {"NCCL_EP_COMM_SMS", "NCCL_EP_DISPATCH_SMS", "NCCL_EP_COMBINE_SMS",
                                  "NCCL_EP_DISPATCH_BWD_SMS", "NCCL_EP_COMBINE_BWD_SMS"};
    std::deque<ScopedEnvVar> cleared;
    for (const char* name : kSmEnv) {
        cleared.emplace_back(name, nullptr);
    }
    {
        ScopedEnvVar chunk_env("NCCL_EP_TOKENS_PER_CHUNK", nullptr);
        ScopedEnvVar dispatch_chunk_env("NCCL_EP_DISPATCH_TOKENS_PER_CHUNK", nullptr);
        struct BwdCase {
            unsigned int shared_config, dispatch_config, combine_config, dispatch_bwd_config, combine_bwd_config;
            const char* env[5];  // kSmEnv values
            // Zero expects the forward budget of the same layout.
            unsigned int expected_dispatch_bwd, expected_combine_bwd;
        };
        const BwdCase cases[] = {
            // Explicit backward fields below and above forward.
            {0, 20, 24, 8, 40, {}, 8, 40},
            // A forward operation variable reaches backward only through AUTO.
            {0, 0, 0, 40, 0, {nullptr, "12"}, 40, 0},
            // Backward variables apply last; NCCL_EP_COMM_SMS applies to explicit backward fields.
            {0, 20, 24, 8, 0, {nullptr, nullptr, nullptr, "30"}, 30, 0},
            {0, 20, 24, 8, 40, {"22"}, 22, 22},
            // AUTO inherits the resolved forward budget, NCCL_EP_COMM_SMS included.
            {0, 20, 24, 0, 0, {"22"}, 22, 22},
            {20, 0, 0, 0, 0, {"22"}, 22, 22},
            // Invalid backward variables are ignored.
            {0, 0, 0, 0, 0, {nullptr, nullptr, nullptr, "0", "0"}, 0, 0},
        };
        for (const auto& test_case : cases) {
            std::deque<ScopedEnvVar> overrides;
            for (int i = 0; i < 5; ++i) {
                overrides.emplace_back(kSmEnv[i], test_case.env[i]);
            }
            ncclEpGroupConfig_t config = htFlowTestConfig();
            config.max_num_sms = test_case.shared_config;
            config.dispatch_num_sms = test_case.dispatch_config;
            config.combine_num_sms = test_case.combine_config;
            config.dispatch_bwd_num_sms = test_case.dispatch_bwd_config;
            config.combine_bwd_num_sms = test_case.combine_bwd_config;
            ncclEpGroup_t group = nullptr;
            ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
            for (auto layout : {NCCL_EP_LAYOUT_FLAT, NCCL_EP_LAYOUT_EXPERT_MAJOR}) {
                SCOPED_TRACE(::testing::Message() << "layout=" << layout << " dispatch_bwd="
                             << test_case.dispatch_bwd_config << " combine_bwd=" << test_case.combine_bwd_config);
                ncclEpHandle_t handle = nullptr;
                ASSERT_EQ(ncclEpCreateHandle(&handle, group, layout, topk_idx_, nullptr, nullptr, g_stream), ncclSuccess);
                ASSERT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
                unsigned int fwd_dispatch = 0, fwd_combine = 0, bwd_dispatch = 0, bwd_combine = 0;
                ncclEpHandle_test_getSmBudgets(handle, NCCL_EP_FWD_PASS, &fwd_dispatch, &fwd_combine);
                ncclEpHandle_test_getSmBudgets(handle, NCCL_EP_BWD_PASS, &bwd_dispatch, &bwd_combine);
                // Backward settings leave an explicit forward budget unchanged.
                if (test_case.dispatch_config != 0 && test_case.env[0] == nullptr) {
                    EXPECT_EQ(fwd_dispatch, test_case.dispatch_config);
                    EXPECT_EQ(fwd_combine, test_case.combine_config);
                }
                EXPECT_EQ(bwd_dispatch, test_case.expected_dispatch_bwd ? test_case.expected_dispatch_bwd : fwd_dispatch);
                EXPECT_EQ(bwd_combine, test_case.expected_combine_bwd ? test_case.expected_combine_bwd : fwd_combine);
                // The shared chunk layout follows the forward dispatch budget.
                const int expected_chunk = ncclTeamLsa(g_comm).nRanks == g_nranks
                    ? static_cast<int>(nccl_ep::align(4 * fwd_dispatch, 32u)) : 64;
                EXPECT_EQ(ncclEpHandle_test_getCombineTokensPerChunk(handle), expected_chunk);
                EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
            }
            EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
        }
    }
    {
        // Legacy-sized configs end at a guard page, so any read past their size faults.
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        for (unsigned int size : {NCCL_EP_GROUP_CONFIG_V4_SIZE, NCCL_EP_GROUP_CONFIG_V3_SIZE}) {
            SCOPED_TRACE(::testing::Message() << "size=" << size);
            ncclEpGroupConfig_t config = htFlowTestConfig();
            config.size = size;
            config.dispatch_num_sms = 20;
            config.combine_num_sms = 24;
            config.dispatch_bwd_num_sms = 8;
            config.combine_bwd_num_sms = 40;
            char* map = static_cast<char*>(
                mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            ASSERT_NE(map, MAP_FAILED);
            ASSERT_EQ(mprotect(map + page, page, PROT_NONE), 0);
            auto* legacy = reinterpret_cast<ncclEpGroupConfig_t*>(map + page - size);
            memcpy(legacy, &config, size);
            ncclEpGroup_t group = nullptr;
            ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, legacy), ncclSuccess);
            unsigned int bwd_dispatch = 0, bwd_combine = 0;
            ncclEpGroup_test_getSmBudgets(group, NCCL_EP_BWD_PASS, &bwd_dispatch, &bwd_combine);
            EXPECT_EQ(bwd_dispatch, 20u);
            EXPECT_EQ(bwd_combine, 24u);
            EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
            EXPECT_EQ(munmap(map, 2 * page), 0);
        }
    }
    ncclEpGroup_t group = nullptr;
    ncclEpGroupConfig_t config = htFlowTestConfig();

    int device = 0;
    cudaDeviceProp prop{};
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaGetDeviceProperties(&prop, device), cudaSuccess);
    const unsigned int above_device = static_cast<unsigned int>(prop.multiProcessorCount) + 1;
    // One rank with an out-of-range backward budget fails group creation on every rank.
    if (g_rank == 0) {
        config.dispatch_bwd_num_sms = above_device;
    }
    EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidUsage);
    EXPECT_EQ(group, nullptr);

    if (g_nranks < 2) {
        GTEST_SKIP() << "rank mismatch needs at least two ranks";
    }

    // Every rank sees the mismatch and fails group creation.
    config = htFlowTestConfig();
    config.combine_bwd_num_sms = 8 + static_cast<unsigned int>(g_rank % 2);
    EXPECT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclInvalidUsage);
    EXPECT_EQ(group, nullptr);
}

TEST_F(PublicStructAbiRuntimeTest, AutoFlowDefaultsToPullPushForBothLayouts) {
    ScopedEnvVar flow_env("NCCL_EP_HT_PULL_PUSH", nullptr);
    ScopedEnvVar local_dup_env("NCCL_EP_HT_EM_LOCAL_DUP", nullptr);
    ScopedEnvVar nvlink_dup_env("NCCL_EP_HT_EM_NVLINK_DUP", nullptr);
    ncclEpGroupConfig_t config = htFlowTestConfig();
    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
    const bool single_lsa = ncclTeamLsa(g_comm).nRanks == g_nranks;
    EXPECT_EQ(ncclEpGroup_test_getHtFlow(group),
              single_lsa ? NCCL_EP_HT_FLOW_PULL_PUSH : NCCL_EP_HT_FLOW_PUSH_PULL);
    for (auto layout : {NCCL_EP_LAYOUT_FLAT, NCCL_EP_LAYOUT_EXPERT_MAJOR}) {
        ncclEpHandle_t handle = nullptr;
        EXPECT_EQ(ncclEpCreateHandle(&handle, group, layout, topk_idx_, nullptr, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
        if (handle != nullptr) {
            EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
        }
    }
    EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
}

TEST_F(PublicStructAbiRuntimeTest, AutoFlowRespectsKnownTopkLimit) {
    ScopedEnvVar flow_env("NCCL_EP_HT_PULL_PUSH", nullptr);
    ScopedEnvVar local_dup_env("NCCL_EP_HT_EM_LOCAL_DUP", nullptr);
    ScopedEnvVar nvlink_dup_env("NCCL_EP_HT_EM_NVLINK_DUP", nullptr);
    constexpr int topk = 64;
    std::vector<int64_t> ids(kNumTokens * topk);
    for (int token = 0; token < kNumTokens; ++token) {
        for (int k = 0; k < topk; ++k) {
            ids[token * topk + k] = k;
        }
    }
    int64_t* device_ids = nullptr;
    ASSERT_EQ(cudaMalloc(&device_ids, ids.size() * sizeof(int64_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_ids, ids.data(), ids.size() * sizeof(int64_t), cudaMemcpyHostToDevice), cudaSuccess);
    for (unsigned int bound : {0u, 32u, static_cast<unsigned int>(topk)}) {
        ncclEpGroupConfig_t config = htFlowTestConfig();
        config.num_experts = topk * g_nranks;
        config.num_topk = bound;
        config.max_recv_tokens_per_rank = g_nranks * kNumTokens * topk;
        ncclEpGroup_t group = nullptr;
        ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
        const bool pull = bound == 32 && ncclTeamLsa(g_comm).nRanks == g_nranks;
        EXPECT_EQ(ncclEpGroup_test_getHtFlow(group),
                  pull ? NCCL_EP_HT_FLOW_PULL_PUSH : NCCL_EP_HT_FLOW_PUSH_PULL);
        ncclEpTensor_t* bounded_indices = nullptr;
        ASSERT_EQ(epTensorCreate(&bounded_indices, 2, ncclInt64, device_ids,
                                 kNumTokens, bound == 32 ? 32 : topk), ncclSuccess);
        ncclEpHandle_t handle = nullptr;
        EXPECT_EQ(ncclEpCreateHandle(&handle, group, NCCL_EP_LAYOUT_EXPERT_MAJOR,
                                    bounded_indices, nullptr, nullptr, g_stream), ncclSuccess);
        EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
        if (handle != nullptr) {
            EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
        }
        EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
        EXPECT_EQ(ncclEpTensorDestroy(bounded_indices), ncclSuccess);
    }
    EXPECT_EQ(cudaFree(device_ids), cudaSuccess);
}

// Expert-Major dup staging takes one slot per (token, distinct local expert), so a handle needs
// nRanks * max_dispatch_tokens_per_rank * min(num_topk, local experts) recv slots, not the num_topk fan-out.
TEST_F(PublicStructAbiRuntimeTest, DupStagingBoundCountsLocalExperts) {
    if (g_nranks < 2) GTEST_SKIP() << "4 local experts on one rank are fewer than top-k 8";
    constexpr int topk = 8;
    for (const char* dup_env : {"NCCL_EP_HT_EM_LOCAL_DUP", "NCCL_EP_HT_EM_NVLINK_DUP"}) {
        ScopedEnvVar local_dup_env("NCCL_EP_HT_EM_LOCAL_DUP", nullptr);
        ScopedEnvVar nvlink_dup_env("NCCL_EP_HT_EM_NVLINK_DUP", nullptr);
        ScopedEnvVar dup_on(dup_env, "1");
        for (int local_experts : {4, 8, 16}) {
            SCOPED_TRACE(::testing::Message() << dup_env << " local_experts=" << local_experts);
            const unsigned int needed =
                static_cast<unsigned int>(g_nranks) * kNumTokens * std::min(topk, local_experts);
            for (unsigned int budget : {needed, needed - 1}) {
                ncclEpGroupConfig_t config = htFlowTestConfig();
                config.ht_flow = NCCL_EP_HT_FLOW_PUSH_PULL;
                config.num_experts = local_experts * g_nranks;
                config.num_topk = topk;
                config.max_recv_tokens_per_rank = budget;
                ncclEpGroup_t group = nullptr;
                ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
                ncclEpHandle_t handle = nullptr;
                EXPECT_EQ(ncclEpInitHandle(&handle, group, NCCL_EP_LAYOUT_EXPERT_MAJOR, nullptr, topk, nullptr),
                          budget == needed ? ncclSuccess : ncclInvalidUsage)
                    << "budget=" << budget;
                if (handle != nullptr) {
                    EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
                }
                EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
            }
        }
    }
}

TEST_F(PublicStructAbiRuntimeTest, AutoFlowHonorsPushPullEnvironmentOverride) {
    ScopedEnvVar flow_env("NCCL_EP_HT_PULL_PUSH", "0");
    ncclEpGroupConfig_t config = htFlowTestConfig();
    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
    EXPECT_EQ(ncclEpGroup_test_getHtFlow(group), NCCL_EP_HT_FLOW_PUSH_PULL);
    EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
}

// Under UNORDERED only push-pull takes the UNORDERED SM table; pull-push runs no unordered kernels.
TEST_F(PublicStructAbiRuntimeTest, SmTableFollowsProtocolAndFlow) {
    ScopedEnvVar comm_env("NCCL_EP_COMM_SMS", nullptr);
    ScopedEnvVar dispatch_env("NCCL_EP_DISPATCH_SMS", nullptr);
    ScopedEnvVar combine_env("NCCL_EP_COMBINE_SMS", nullptr);
    int device = 0;
    cudaDeviceProp prop{};
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaGetDeviceProperties(&prop, device), cudaSuccess);
    const unsigned int device_sm = static_cast<unsigned int>(prop.major * 10 + prop.minor);
    std::vector<ncclEpHtFlow_t> flows = {NCCL_EP_HT_FLOW_PUSH_PULL};
    if (ncclTeamLsa(g_comm).nRanks == g_nranks) flows.push_back(NCCL_EP_HT_FLOW_PULL_PUSH);
    for (ncclEpHtFlow_t flow : flows) {
        SCOPED_TRACE(::testing::Message() << "flow=" << flow);
        ncclEpGroupConfig_t config = htFlowTestConfig();
        config.ht_flow = flow;
        ncclEpGroup_t group = nullptr;
        ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
        const nccl_ep::HtSmDefaults defaults =
            nccl_ep::ht_sm_defaults(device_sm, ht_gin_unordered_active() && flow == NCCL_EP_HT_FLOW_PUSH_PULL);
        unsigned int dispatch_sms = 0, combine_sms = 0;
        ncclEpGroup_test_getSmBudgets(group, NCCL_EP_FWD_PASS, &dispatch_sms, &combine_sms);
        EXPECT_EQ(dispatch_sms, defaults.expert_major_dispatch);
        EXPECT_EQ(combine_sms, defaults.expert_major_combine);
        EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
    }
}

TEST_F(PublicStructAbiRuntimeTest, ExplicitPushPullOverridesEnvironment) {
    ScopedEnvVar pull_push_env("NCCL_EP_HT_PULL_PUSH", "1");
    ncclEpGroupConfig_t config = htFlowTestConfig();
    config.ht_flow = NCCL_EP_HT_FLOW_PUSH_PULL;

    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
    EXPECT_EQ(ncclEpGroup_test_getHtFlow(group), NCCL_EP_HT_FLOW_PUSH_PULL);

    ncclEpHandle_t handle = nullptr;
    EXPECT_EQ(
        ncclEpCreateHandle(
            &handle, group, NCCL_EP_LAYOUT_FLAT, topk_idx_, nullptr, nullptr, g_stream),
        ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    if (handle != nullptr) EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
    EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
}

TEST_F(PublicStructAbiRuntimeTest, ExplicitMetaPolicyOverridesLegacyEnvironment) {
    ScopedEnvVar scan_env("NCCL_EP_HT_AG_SCAN_MODE", "1");
    ScopedEnvVar unfused_env("NCCL_EP_HT_COUNT_UNFUSED", "1");
    ncclEpGroupConfig_t config = htFlowTestConfig();
    config.ht_flow = NCCL_EP_HT_FLOW_PUSH_PULL;
    config.meta_exchange_policy = NCCL_EP_META_EXCHANGE_REQUIRE_FUSED;

    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);

    ncclEpHandle_t handle = nullptr;
    EXPECT_EQ(
        ncclEpCreateHandle(
            &handle, group, NCCL_EP_LAYOUT_EXPERT_MAJOR, topk_idx_em_, nullptr, nullptr, g_stream),
        ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    if (handle != nullptr) EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
    EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
}

TEST_F(PublicStructAbiRuntimeTest, ExplicitPullPushSupportsFlatLayout) {
    ScopedEnvVar pull_push_env("NCCL_EP_HT_PULL_PUSH", "0");
    ncclEpGroupConfig_t config = htFlowTestConfig();
    config.ht_flow = NCCL_EP_HT_FLOW_PULL_PUSH;

    ncclEpGroup_t group = nullptr;
    ASSERT_EQ(ncclEpCreateGroup(&group, g_comm, &config), ncclSuccess);
    EXPECT_EQ(ncclEpGroup_test_getHtFlow(group), NCCL_EP_HT_FLOW_PULL_PUSH);

    ncclEpHandle_t handle = nullptr;
    EXPECT_EQ(
        ncclEpCreateHandle(
            &handle, group, NCCL_EP_LAYOUT_FLAT, topk_idx_, nullptr, nullptr, g_stream),
        ncclSuccess);
    EXPECT_EQ(cudaStreamSynchronize(g_stream), cudaSuccess);
    if (handle != nullptr) {
        EXPECT_EQ(ncclEpHandleDestroy(handle), ncclSuccess);
    }
    EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
}

TEST_F(
    PublicStructAbiRuntimeTest,
    CreateHandleRejectsUndersizedLayoutBeforeAllocation) {
    ncclEpLayoutInfo_t invalid_layout = NCCL_EP_LAYOUT_INFO_INIT;
    invalid_layout.size = NCCL_EP_LAYOUT_INFO_V1_SIZE - 1;

    ncclEpHandle_t handle = nullptr;
    EXPECT_EQ(
        ncclEpCreateHandle(
            &handle,
            g_ep_group,
            NCCL_EP_LAYOUT_FLAT,
            topk_idx_,
            &invalid_layout,
            nullptr,
            g_stream),
        ncclInvalidArgument);
    EXPECT_EQ(handle, nullptr);
}

int main(int argc, char* argv[]) {
    if (!ep_bootstrap(argc, argv, "te_ep_public_struct_abi_uid")) return 0;
    int ret = RUN_ALL_TESTS();
    ep_teardown();
    return ret;
}
