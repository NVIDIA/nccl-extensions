/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_common.h"
#include "../nccl_ep_cft.h"
#include <tuple>

// Exercise allocation independently of combine selection and kernel launch.
class CftCombineStorage : public ::testing::TestWithParam<std::tuple<int, int, bool>> {};

TEST_P(CftCombineStorage, LayoutInitializationAndRelease) {
    const char* enabled = std::getenv("NCCL_EP_LL_CFT");
    if (enabled == nullptr || std::string(enabled) != "1") {
        GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1 on a supported NVLink domain";
    }
    const auto [capacity, topk, zero_copy] = GetParam();
    int device = 0;
    CUDA_ASSERT(cudaGetDevice(&device));
    struct Storage {
        ncclEpLlCftBuffers buffers;
        int device;
        ~Storage() { nccl_ep_cft_destroy(&buffers, device); }
    } storage{{}, device};
    auto& buffers = storage.buffers;
    constexpr size_t row_bytes = 2048;
    NCCL_ASSERT(nccl_ep_cft_init(&buffers, g_comm, g_rank, g_nranks, device,
        /*num_local_experts=*/8, /*num_topk=*/4, capacity, row_bytes, zero_copy,
        topk, "NCCL_EP_LL_CFT", false, g_stream));
    ASSERT_TRUE(buffers.initialized);
    ASSERT_NE(buffers.recv_base, nullptr);
    EXPECT_EQ(buffers.parity_stride % 256, 0u);
    const uint64_t dispatch_end = buffers.byte_cntr_base_off + static_cast<uint64_t>(g_nranks) * 256;
    EXPECT_EQ(buffers.combine_slot_capacity, static_cast<size_t>(capacity) * topk);
    if (topk == 0) {
        EXPECT_EQ(buffers.parity_stride, dispatch_end);
        EXPECT_EQ(buffers.combine_data_base_off, 0u);
        EXPECT_EQ(buffers.combine_byte_cntr_base_off, 0u);
        EXPECT_EQ(buffers.combine_completion_marker_off, 0u);
        EXPECT_EQ(buffers.combine_completion_counter_off, 0u);
        EXPECT_EQ(buffers.combine_cumul_byte_expect_dev, nullptr);
        EXPECT_EQ(buffers.combine_completion_epoch_dev, nullptr);
        EXPECT_EQ(buffers.recv_buffer_size,
            ((2 * dispatch_end + NCCL_WIN_REQUIRED_ALIGNMENT - 1) / NCCL_WIN_REQUIRED_ALIGNMENT) *
                NCCL_WIN_REQUIRED_ALIGNMENT);
    } else {
        EXPECT_EQ(buffers.combine_data_base_off, dispatch_end);
        const uint64_t payload_end = buffers.combine_data_base_off + buffers.combine_slot_capacity * row_bytes;
        EXPECT_GE(buffers.combine_byte_cntr_base_off, payload_end);
        EXPECT_EQ(buffers.combine_byte_cntr_base_off % 256, 0u);
        EXPECT_GE(buffers.parity_stride,
            buffers.combine_byte_cntr_base_off + static_cast<uint64_t>(g_nranks) * 256);
        EXPECT_EQ(buffers.combine_completion_marker_off, 2 * buffers.parity_stride);
        EXPECT_GE(buffers.combine_completion_counter_off,
            buffers.combine_completion_marker_off + static_cast<uint64_t>(g_nranks) * 16);
        EXPECT_EQ(buffers.combine_completion_counter_off % 256, 0u);
        EXPECT_GE(buffers.recv_buffer_size,
            buffers.combine_completion_counter_off + static_cast<uint64_t>(g_nranks) * 256);
        EXPECT_EQ(buffers.combine_cumul_slots_per_parity, static_cast<size_t>(g_nranks));
        std::vector<uint64_t> targets(2 * g_nranks, ~uint64_t{0});
        CUDA_ASSERT(cudaMemcpy(targets.data(), buffers.combine_cumul_byte_expect_dev,
            targets.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (auto target : targets) EXPECT_EQ(target, 0u);
        uint64_t epoch = ~uint64_t{0};
        CUDA_ASSERT(cudaMemcpy(&epoch, buffers.combine_completion_epoch_dev, sizeof(epoch), cudaMemcpyDeviceToHost));
        EXPECT_EQ(epoch, 0u);
        // Check both arrival banks and the completion tail, including padding.
        for (uint64_t offset : {buffers.combine_byte_cntr_base_off,
                 buffers.parity_stride + buffers.combine_byte_cntr_base_off,
                 buffers.combine_completion_counter_off}) {
            std::vector<uint8_t> counters(g_nranks * 256, 0xff);
            CUDA_ASSERT(cudaMemcpy(counters.data(), static_cast<char*>(buffers.recv_base) + offset,
                counters.size(), cudaMemcpyDeviceToHost));
            for (auto byte : counters) EXPECT_EQ(byte, 0);
        }
    }
    NCCL_ASSERT(nccl_ep_cft_destroy(&buffers, device));
    EXPECT_FALSE(buffers.initialized);
    EXPECT_EQ(buffers.recv_base, nullptr);
    EXPECT_EQ(buffers.combine_slot_capacity, 0u);
    EXPECT_EQ(buffers.combine_data_base_off, 0u);
    EXPECT_EQ(buffers.combine_cumul_byte_expect_dev, nullptr);
    EXPECT_EQ(buffers.combine_completion_epoch_dev, nullptr);
    NCCL_ASSERT(nccl_ep_cft_destroy(&buffers, device));
}

INSTANTIATE_TEST_SUITE_P(Bounds, CftCombineStorage,
    ::testing::Combine(::testing::Values(1, 257), ::testing::Values(0, 1, 32), ::testing::Bool()));

TEST(CftCombineStorageOverflow, RejectsWrappedLayoutCollectively) {
    const char* enabled = std::getenv("NCCL_EP_LL_CFT");
    if (enabled == nullptr || std::string(enabled) != "1") {
        GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1 on a supported NVLink domain";
    }
    int device = 0;
    CUDA_ASSERT(cudaGetDevice(&device));
    ncclEpLlCftBuffers baseline;
    NCCL_ASSERT(nccl_ep_cft_init(&baseline, g_comm, g_rank, g_nranks, device,
        8, 4, 1, 2048, true, 0, "NCCL_EP_LL_CFT", false, g_stream));
    const size_t dispatch_end = baseline.byte_cntr_base_off + static_cast<size_t>(g_nranks) * 256;
    NCCL_ASSERT(nccl_ep_cft_destroy(&baseline, device));
    struct SizeCase { size_t capacity, row_bytes; int topk; };
    const SizeCase cases[] = {
        {SIZE_MAX / 32 + 1, 2048, 32},               // Slot-count multiplication.
        {1, SIZE_MAX / 32 + 1, 32},                  // Payload multiplication.
        {1, SIZE_MAX - dispatch_end + 1, 1},         // Payload-end addition.
        {1, SIZE_MAX - dispatch_end - 63, 1},        // 256-byte alignment.
    };
    for (const auto& test : cases) for (bool rank_zero_only : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "capacity=" << test.capacity << " row=" << test.row_bytes
            << " topk=" << test.topk << " rank_zero_only=" << rank_zero_only);
        const bool overflow = !rank_zero_only || g_rank == 0;
        ncclEpLlCftBuffers buffers;
        EXPECT_EQ(nccl_ep_cft_init(&buffers, g_comm, g_rank, g_nranks, device,
            8, 4, overflow ? test.capacity : 1, overflow ? test.row_bytes : 2048,
            true, test.topk, "NCCL_EP_LL_CFT", false, g_stream), ncclInvalidUsage);
        EXPECT_FALSE(buffers.initialized);
        EXPECT_EQ(buffers.recv_base, nullptr);
        EXPECT_EQ(buffers.combine_slot_capacity, 0u);
        EXPECT_EQ(buffers.combine_cumul_byte_expect_dev, nullptr);
        EXPECT_EQ(buffers.combine_completion_epoch_dev, nullptr);
        NCCL_ASSERT(nccl_ep_cft_destroy(&buffers, device));
    }
}

int main(int argc, char* argv[]) {
    if (!ep_bootstrap(argc, argv, "te_ep_cft_storage_uid")) return 0;
    const int result = RUN_ALL_TESTS();
    ep_teardown();
    return result;
}
