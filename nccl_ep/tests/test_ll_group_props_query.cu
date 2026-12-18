/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * LL group creation when one rank cannot read the communicator properties.
 *
 * The read is local, so only that rank sees the failure. It must reach the other
 * ranks through the first gather of group creation, together with each rank's
 * Device API verdict: a rank that returned on its own, for either reason, would
 * leave its peers waiting in a later collective. The link wraps
 * ncclCommQueryProperties for the static libnccl_ep, so the cases need no hook in
 * the library and last for every read of a rank.
 */

#include "test_common.h"

#include <nccl_device.h>

enum class QueryMode { kReal, kFail, kNoDeviceApi };
static QueryMode g_query_mode = QueryMode::kReal;

extern "C" ncclResult_t __real_ncclCommQueryProperties(ncclComm_t comm, ncclCommProperties_t* props);
extern "C" ncclResult_t __wrap_ncclCommQueryProperties(ncclComm_t comm, ncclCommProperties_t* props) {
    if (g_query_mode == QueryMode::kFail) return ncclInvalidArgument;
    const ncclResult_t ret = __real_ncclCommQueryProperties(comm, props);
    if (ret == ncclSuccess && g_query_mode == QueryMode::kNoDeviceApi) props->deviceApiSupport = false;
    return ret;
}

namespace {

constexpr int kLlHidden = 512;
constexpr int kFailingRank = 1;

ncclResult_t create_ll_group(ncclEpGroup_t* group) {
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.num_experts = kNumExperts;
    config.max_dispatch_tokens_per_rank = kNumTokens;
    config.max_token_bytes = kLlHidden * sizeof(nv_bfloat16);
    config.rdma_buffer_size = NCCL_EP_AUTO;
    config.num_qp_per_rank = NCCL_EP_AUTO;
    config.num_channels = NCCL_EP_AUTO;
    return ncclEpCreateGroup(group, g_comm, &config);
}

// Creates a group with this rank's reads in the given mode. A hang here is the defect.
ncclResult_t create_with(QueryMode mode, ncclEpGroup_t* group) {
    g_query_mode = mode;
    const ncclResult_t ret = create_ll_group(group);
    g_query_mode = QueryMode::kReal;
    return ret;
}

// Every rank gets the failing rank's result and no group.
TEST(LlGroupPropsQuery, FailedReadOnOneRankRejectsOnEveryRank) {
    ncclEpGroup_t group = nullptr;
    EXPECT_EQ(create_with(g_rank == kFailingRank ? QueryMode::kFail : QueryMode::kReal, &group), ncclInvalidArgument);
    EXPECT_EQ(group, nullptr);
}

// The other ranks would return on their own for the missing Device API while the failing
// rank, which cannot know that verdict, went on into the next collective.
TEST(LlGroupPropsQuery, FailedReadWithNoDeviceApiOnTheOtherRanksRejectsOnEveryRank) {
    ncclEpGroup_t group = nullptr;
    EXPECT_EQ(create_with(g_rank == kFailingRank ? QueryMode::kFail : QueryMode::kNoDeviceApi, &group),
              ncclInvalidArgument);
    EXPECT_EQ(group, nullptr);
}

// One rank without the Device API verdict of the others: the same rejection on every rank.
TEST(LlGroupPropsQuery, NoDeviceApiOnOneRankRejectsOnEveryRank) {
    ncclEpGroup_t group = nullptr;
    EXPECT_EQ(create_with(g_rank == kFailingRank ? QueryMode::kNoDeviceApi : QueryMode::kReal, &group),
              ncclInvalidUsage);
    EXPECT_EQ(group, nullptr);
}

// The rejections left the ranks in step: the same communicator still creates a group.
TEST(LlGroupPropsQuery, GroupCreationWorksAfterTheRejection) {
    ncclEpGroup_t group = nullptr;
    NCCL_ASSERT(create_ll_group(&group));
    ASSERT_NE(group, nullptr);
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
}

} // namespace

int main(int argc, char* argv[]) {
    ep_parse_args(argc, argv, "te_ep_uid_ll_group_props_query");
    ::testing::InitGoogleTest(&argc, argv);
    if (g_nranks <= kFailingRank) {
        fprintf(stderr, "FATAL: at least %d ranks required, got %d\n", kFailingRank + 1, g_nranks);
        return EXIT_FAILURE;
    }

    int device_count = 0;
    int major = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0 ||
        cudaSetDevice(g_rank % device_count) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, g_rank % device_count) != cudaSuccess) {
        fprintf(stderr, "Rank %d: CUDA device setup failed\n", g_rank);
        return EXIT_FAILURE;
    }
    if (major < 9) {
        if (g_rank == 0) printf("SKIP: SM_90+ required (this device is SM_%d0)\n", major);
        return EXIT_SUCCESS;
    }

    ncclUniqueId uid{};
    exchange_uid(&uid);
    if (::testing::Test::HasFailure()) return EXIT_FAILURE;
    const ncclResult_t comm_ret = ncclCommInitRank(&g_comm, g_nranks, uid, g_rank);
    if (comm_ret != ncclSuccess) {
        fprintf(stderr, "Rank %d: ncclCommInitRank failed (err=%d)\n", g_rank, comm_ret);
        return EXIT_FAILURE;
    }
    if (cudaStreamCreate(&g_stream) != cudaSuccess) {
        fprintf(stderr, "Rank %d: cudaStreamCreate failed\n", g_rank);
        return EXIT_FAILURE;
    }

    const int result = RUN_ALL_TESTS();
    cudaStreamDestroy(g_stream);
    ncclCommDestroy(g_comm);
    if (g_rank == 0) remove(g_uid_file.c_str());
    return result;
}
