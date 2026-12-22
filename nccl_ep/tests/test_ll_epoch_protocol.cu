/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more information.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <limits>

#include "common.hpp"
#include "ll_zero_copy_windows.h"
#include "device/ll/ll_hier_delivery.cuh"
#include "device/ll/ll_dispatch_cft_lsa.cuh"
#include "device/ll_ep_adapter.cuh"

namespace {

// Host only, no GPU: the byte-range test behind ncclEpCombine's warning about a combine output that overlaps an LL
// zero-copy dispatch output window (ll_zero_copy_windows.h). Ranges are half-open, and a null or empty range
// overlaps nothing.

// Whether a and b overlap, checked to be the same as whether b and a do.
bool rangesOverlapBothWays(nccl_ep::ll::ByteRange a, nccl_ep::ll::ByteRange b) {
    const bool overlap = nccl_ep::ll::byteRangesOverlap(a, b);
    EXPECT_EQ(nccl_ep::ll::byteRangesOverlap(b, a), overlap)
        << "overlap must not depend on the argument order: {" << a.begin << ", " << a.bytes << "} and {" << b.begin
        << ", " << b.bytes << "}";
    return overlap;
}

TEST(LlZeroCopyWindowOverlap, HalfOpenByteRanges) {
    alignas(16) static char buf[256];
    const nccl_ep::ll::ByteRange window{buf + 64, 64};  // bytes [64, 128)
    EXPECT_FALSE(rangesOverlapBothWays(window, {buf + 160, 32}));  // disjoint
    EXPECT_FALSE(rangesOverlapBothWays(window, {buf, 64}));        // adjacent: ends where the window begins
    EXPECT_FALSE(rangesOverlapBothWays(window, {buf + 128, 64}));  // adjacent: begins where the window ends
    EXPECT_TRUE(rangesOverlapBothWays(window, window));            // identical
    EXPECT_TRUE(rangesOverlapBothWays(window, {buf + 80, 16}));    // contained
    EXPECT_TRUE(rangesOverlapBothWays(window, {buf, 256}));        // containing
    EXPECT_TRUE(rangesOverlapBothWays(window, {buf + 32, 33}));    // partial: only the window's first byte
    EXPECT_TRUE(rangesOverlapBothWays(window, {buf + 127, 32}));   // partial: only the window's last byte
    EXPECT_FALSE(rangesOverlapBothWays(window, {buf + 80, 0}));    // empty, even inside the window
    EXPECT_FALSE(rangesOverlapBothWays({buf + 64, 0}, {buf + 64, 0}));
    EXPECT_FALSE(rangesOverlapBothWays(window, {nullptr, 256}));   // null: a pointer that could not be resolved
    // Null is no range, not address 0: as addresses, [0, 256) would hold [16, 32).
    EXPECT_FALSE(rangesOverlapBothWays({nullptr, 256}, {reinterpret_cast<const void*>(16), 16}));
    EXPECT_FALSE(rangesOverlapBothWays({}, {}));
}

// A range can end at the top of the address space, where begin + bytes would wrap to zero.
TEST(LlZeroCopyWindowOverlap, RangeEndingAtTheTopOfTheAddressSpace) {
    const uintptr_t top = std::numeric_limits<uintptr_t>::max();
    const nccl_ep::ll::ByteRange last16{reinterpret_cast<const void*>(top - 15), 16};
    EXPECT_TRUE(rangesOverlapBothWays(last16, {reinterpret_cast<const void*>(top), 1}));
    EXPECT_TRUE(rangesOverlapBothWays(last16, {reinterpret_cast<const void*>(top - 31), 17}));
    EXPECT_FALSE(rangesOverlapBothWays(last16, {reinterpret_cast<const void*>(top - 31), 16}));
}

// The window the warning names: the token window first, then the scale window, which a dispatch can also select
// alone; none for an output between them, for an output whose pointer could not be resolved, or after a dispatch
// without output windows cleared them.
TEST(LlZeroCopyWindowOverlap, NamesTheOverlappedWindow) {
    alignas(16) static char buf[256];
    nccl_ep::ll::ZeroCopyWindows windows;
    windows.token = {buf, 128};
    windows.scale = {buf + 192, 64};
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {buf + 64, 16}), &windows.token);
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {buf + 200, 16}), &windows.scale);
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {buf + 120, 100}), &windows.token);
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {buf + 128, 64}), nullptr);
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {nullptr, 256}), nullptr);
    windows.token = {};  // the scale window alone: the tokens went through library staging buffers
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {buf + 200, 16}), &windows.scale);
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {buf + 64, 16}), nullptr);
    windows = {};
    EXPECT_EQ(nccl_ep::ll::zeroCopyWindowOverlapping(windows, {buf, 256}), nullptr);
}

using nccl_ep::LowLatencyEpochState;

struct EpochObservation {
    unsigned int bank;
    LowLatencyEpochState state;
};

// PR tier: one GPU, bounded CTA-local stress; no communicator or timing assertion.
__global__ void reuseHierControl(unsigned int* failures) {
  __shared__ uint64_t scratch;
  for (unsigned int generation = 0; generation < 512; ++generation) {
    if (threadIdx.x >= 32 && (generation & 1) == 0) {
      __nanosleep(100);
    }
    const uint64_t expected = (uint64_t(generation) << 32) | (generation & 1);
    const uint64_t observed = nccl_ep::ll::hierBroadcastControl(ncclCoopCta(), scratch, expected);
    if (threadIdx.x >= 32 && (generation & 1) != 0) {
      __nanosleep(100);
    }
    if (observed != expected) {
      atomicAdd(failures, 1U);
    }
  }
}

__global__ void fullOperation(LowLatencyEpochState* state, EpochObservation* observation) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    constexpr int phases = LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE;
    observation->bank = nccl_ep::ll::selectLowLatencyEpoch(state, phases, 0, 0) & 1U;
    nccl_ep::ll::completeFullLowLatencyEpoch(state, phases, 0, 0);
    observation->state = *state;
}

__global__ void sendOnly(LowLatencyEpochState* state, EpochObservation* observation) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    observation->bank = nccl_ep::ll::selectLowLatencyEpoch(state, LOW_LATENCY_SEND_PHASE, 0, 0) & 1U;
    observation->state = *state;
}

__global__ void recvOnly(LowLatencyEpochState* state, EpochObservation* observation) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    observation->bank = nccl_ep::ll::selectLowLatencyEpoch(state, LOW_LATENCY_RECV_PHASE, 0, 0) & 1U;
    observation->state = *state;
}


// The join of the compact counted dispatch without a count CTA (joinSendPairBarrier): warp 1 only arrives, warp 0
// advances the epoch after the join. Warp 1 is delayed BEFORE it loads the epoch, so a join that did not cover
// it would let warp 0 advance first and warp 1 would read the next epoch (the other parity bank).
constexpr int kJoinWarps = 4;
__global__ void joinEpochRace(LowLatencyEpochState* state, uint64_t* seen, unsigned int* failures) {
    const int warpId = threadIdx.x / 32;
    for (int round = 0; round < 64; ++round) {
        if (warpId == 1) __nanosleep(20000);
        const uint64_t epoch = state->epoch;
        seen[warpId] = epoch;
        nccl_ep::ll::joinSendPairBarrier<kJoinWarps>(warpId);
        if (warpId == 0 && threadIdx.x == 0) {
            nccl_ep::ll::completeFullLowLatencyEpochImpl(
                state, LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, true);
        }
        __syncthreads();
        if ((threadIdx.x % 32) == 0 && seen[warpId] + 1 != state->epoch) atomicAdd(failures, 1U);
        __syncthreads();
    }
}

class LlEpochProtocolTest : public ::testing::Test {
protected:
    void SetUp() override {
        int deviceCount = 0;
        ASSERT_EQ(cudaGetDeviceCount(&deviceCount), cudaSuccess);
        if (deviceCount == 0) GTEST_SKIP() << "No CUDA device available";
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&state_, sizeof(*state_)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&observation_, sizeof(*observation_)), cudaSuccess);
    }

    void TearDown() override {
        if (observation_) cudaFree(observation_);
        if (state_) cudaFree(state_);
    }

    LowLatencyEpochState* state_ = nullptr;
    EpochObservation* observation_ = nullptr;
};

TEST_F(LlEpochProtocolTest, FullOperationAdvancesTheLiveEpoch) {
    const LowLatencyEpochState initial{7, 0, 0};
    ASSERT_EQ(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice), cudaSuccess);
    fullOperation<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EpochObservation result{};
    ASSERT_EQ(cudaMemcpy(&result, observation_, sizeof(result), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(result.bank, 1u);
    EXPECT_EQ(result.state.epoch, 8u);
    EXPECT_EQ(result.state.send_in_flight, 0u);
}

TEST_F(LlEpochProtocolTest, SharedEpochCrossesThe32BitBoundary) {
    const uint64_t last32BitEpoch = std::numeric_limits<uint32_t>::max();
    const LowLatencyEpochState initial{last32BitEpoch, 0, 0};
    ASSERT_EQ(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice), cudaSuccess);
    fullOperation<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EpochObservation result{};
    ASSERT_EQ(cudaMemcpy(&result, observation_, sizeof(result), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(result.bank, 1U);
    EXPECT_EQ(result.state.epoch, last32BitEpoch + 1);
    sendOnly<<<1, 1>>>(state_, observation_);
    recvOnly<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&result, observation_, sizeof(result), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(result.bank, 0U);
    EXPECT_EQ(result.state.epoch, last32BitEpoch + 2);
    EXPECT_EQ(result.state.pending_epoch, last32BitEpoch + 1);
    EXPECT_EQ(result.state.send_in_flight, 0U);
}

TEST_F(LlEpochProtocolTest, HierControlReadersFinishBeforeReuse) {
  auto* failures = reinterpret_cast<unsigned int*>(state_);
  ASSERT_EQ(cudaMemset(failures, 0, sizeof(*failures)), cudaSuccess);
  reuseHierControl<<<32, 128>>>(failures);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  unsigned int observed = 0;
  ASSERT_EQ(cudaMemcpy(&observed, failures, sizeof(observed), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(observed, 0U);
}

TEST_F(LlEpochProtocolTest, SplitOperationKeepsOneBankUntilRecvCompletes) {
    const LowLatencyEpochState initial{10, 0, 0};
    ASSERT_EQ(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice), cudaSuccess);
    sendOnly<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EpochObservation sent{};
    ASSERT_EQ(cudaMemcpy(&sent, observation_, sizeof(sent), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(sent.bank, 0u);
    EXPECT_EQ(sent.state.epoch, 10u);
    EXPECT_EQ(sent.state.pending_epoch, 10u);
    EXPECT_EQ(sent.state.send_in_flight, 1u);

    ASSERT_EQ(cudaMemcpy(state_, &sent.state, sizeof(sent.state), cudaMemcpyHostToDevice), cudaSuccess);
    recvOnly<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EpochObservation received{};
    ASSERT_EQ(cudaMemcpy(&received, observation_, sizeof(received), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(received.bank, sent.bank);
    EXPECT_EQ(received.state.epoch, 11u);
    EXPECT_EQ(received.state.send_in_flight, 0u);
}

TEST_F(LlEpochProtocolTest, EpochRolloverPreservesDoubleBufferParity) {
    const LowLatencyEpochState initial{std::numeric_limits<uint64_t>::max(), 0, 0};
    ASSERT_EQ(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice), cudaSuccess);
    fullOperation<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EpochObservation full{};
    ASSERT_EQ(cudaMemcpy(&full, observation_, sizeof(full), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(full.bank, 1u);
    EXPECT_EQ(full.state.epoch, 0u);

    ASSERT_EQ(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice), cudaSuccess);
    sendOnly<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EpochObservation sent{};
    ASSERT_EQ(cudaMemcpy(&sent, observation_, sizeof(sent), cudaMemcpyDeviceToHost), cudaSuccess);
    recvOnly<<<1, 1>>>(state_, observation_);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EpochObservation received{};
    ASSERT_EQ(cudaMemcpy(&received, observation_, sizeof(received), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(sent.bank, 1u);
    EXPECT_EQ(received.bank, sent.bank);
    EXPECT_EQ(received.state.epoch, 0u);
}


TEST_F(LlEpochProtocolTest, DelayedWarpLoadsTheEpochBeforeItAdvances) {
    const LowLatencyEpochState initial{0, 0, 0};
    ASSERT_EQ(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice), cudaSuccess);
    uint64_t* seen = nullptr;
    unsigned int* failures = nullptr;
    ASSERT_EQ(cudaMalloc(&seen, kJoinWarps * sizeof(uint64_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&failures, sizeof(unsigned int)), cudaSuccess);
    ASSERT_EQ(cudaMemset(failures, 0, sizeof(unsigned int)), cudaSuccess);
    joinEpochRace<<<1, kJoinWarps * 32>>>(state_, seen, failures);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    unsigned int bad = 1;
    ASSERT_EQ(cudaMemcpy(&bad, failures, sizeof(bad), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(bad, 0u);
    cudaFree(seen);
    cudaFree(failures);
}

// Banks of a kernel without CFT stay null; valid arguments resolve to the copy of the bank (host side, no GPU).
TEST(LlCftBankArguments, DisabledArgumentsStayNullInBothBanks) {
    const nccl_ep::ll::cft_dispatch_args_t none{};
    const nccl_ep::ll::cft_combine_args_t cnone{};
    for (size_t bank = 0; bank < 2; ++bank) {
        const auto d = nccl_ep::ll::cftDispatchArgsOfBank(none, bank, 8, 32);
        EXPECT_EQ(d.cumulByteExpect, nullptr);
        EXPECT_EQ(d.recvBase, nullptr);
        EXPECT_EQ(d.recvByteCounters, nullptr);
        EXPECT_EQ(d.expectedReturnRows, nullptr);
        const auto c = nccl_ep::ll::cftCombineArgsOfBank(cnone, bank, 8);
        EXPECT_EQ(c.cumulByteExpect, nullptr);
        EXPECT_EQ(c.recvBase, nullptr);
    }
}

TEST(LlCftBankArguments, ValidArgumentsResolveToTheBankCopy) {
    alignas(16) static uint8_t recv[4096];
    static uint64_t counters[512], expect[2 * 8 * 32], rows[2 * 8];
    nccl_ep::ll::cft_dispatch_args_t a{};
    a.recvBase = recv;
    a.recvByteCounters = counters;
    a.cumulByteExpect = expect;
    a.expectedReturnRows = reinterpret_cast<int*>(rows);
    a.parityStride = 1024;
    a.parityOff = 64;
    for (size_t bank = 0; bank < 2; ++bank) {
        const auto d = nccl_ep::ll::cftDispatchArgsOfBank(a, bank, 8, 32);
        EXPECT_EQ(static_cast<uint8_t*>(d.recvBase), recv + bank * 1024);
        EXPECT_EQ(d.parityOff, 64u + bank * 1024);
        EXPECT_EQ(reinterpret_cast<uint8_t*>(d.recvByteCounters),
                  reinterpret_cast<uint8_t*>(counters) + bank * 1024);
        EXPECT_EQ(d.cumulByteExpect, expect + bank * 8 * 32);
        EXPECT_EQ(d.expectedReturnRows, reinterpret_cast<int*>(rows) + bank * 8);
    }
}

} // namespace
