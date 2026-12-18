/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#define NCCL_EP_CUTE_LL_DISPATCH_ALGOS \
    (NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA) | NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT))
#ifndef NCCL_EP_DEV_COMBINE_ALGOS
#define NCCL_EP_DEV_COMBINE_ALGOS NCCL_EP_DEV_BIT(NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT)
#endif
#include "../examples/device_api_round_trip.cuh"

namespace {
using namespace ep_device_example;
using Exchange = RoundTrip<7168, 8, 256>;

// Ordered Lamport consumes the application rows at Return. Give each source
// and wave a distinct payload so a stale row cannot pass the reuse check.
void checkOrderedReuse(Exchange& round, Exchange& other) {
    std::vector<__nv_bfloat16> values(Exchange::kElements);
    for (int wave = 0; wave < 16; ++wave) {
        // Exercise both banks of one handle before alternating handles.
        const bool single_destination = wave >= 8 && wave % 2 == 1;
        auto& current = single_destination ? other : round;
        const auto tag = [wave](int source) { return 1.f + wave * kRanks + source; };
        std::fill(values.begin(), values.end(), __float2bfloat16(tag(current.rank)));
        check(cudaMemcpyAsync(current.input.data, values.data(), Exchange::kBytes, cudaMemcpyHostToDevice,
                              current.stream), "set ordered payload");
        current.dispatchDevice();
        // Rank 1 receives no rows on the second handle. Only read live stripes.
        if (!single_destination || current.rank == 0) {
            for (int source = 0; source < kRanks; ++source) {
                const auto* stripe = static_cast<const unsigned char*>(current.received.data) +
                    source * Exchange::kWindowBytes;
                check(cudaMemcpyAsync(values.data(), stripe, Exchange::kHidden * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToHost, current.stream), "read ordered row");
                check(cudaStreamSynchronize(current.stream), "finish reading before Return");
                require(std::all_of(values.begin(), values.begin() + Exchange::kHidden,
                                    [&](auto value) { return __bfloat162float(value) == tag(source); }),
                        "unexpected direct receive row before Return");
            }
        }
        current.combineDevice();
        const size_t elements = current.token_shape[0] * Exchange::kHidden;
        check(cudaMemcpyAsync(values.data(), current.output.data, elements * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, current.stream), "read ordered result");
        check(cudaStreamSynchronize(current.stream), "finish ordered reuse");
        current.checkDeviceStatus();
        const float expected = tag(current.rank) * (single_destination ? 1 : kRanks);
        require(std::all_of(values.begin(), values.begin() + elements,
                            [expected](auto value) { return __bfloat162float(value) == expected; }),
                "unexpected combined payload after direct reuse");
    }
}

void checkDelayedReader(Exchange& round, Exchange& other, std::atomic<int>& submitted) {
    const int rank = round.rank;
    // All tokens visit both ranks. The first live row in this source stripe
    // must keep the old payload until the local application releases it.
    const auto* peer = static_cast<const unsigned char*>(round.received.data) + (1 - rank) * Exchange::kWindowBytes;
    std::vector<unsigned char> row(Exchange::kHidden * sizeof(__nv_bfloat16));
    const auto check_row = [&](unsigned char expected, const char* failure) {
        check(cudaMemcpyAsync(row.data(), peer, row.size(), cudaMemcpyDeviceToHost, round.stream), "read live row");
        check(cudaStreamSynchronize(round.stream), "finish reading live row");
        require(std::all_of(row.begin(), row.end(), [expected](unsigned char byte) { return byte == expected; }),
                failure);
    };
    for (int i = 0; i < 8; ++i) {
        const bool delayed = rank == (i & 1);
        check(cudaMemsetAsync(round.input.data, 0x3f, Exchange::kWindowBytes, round.stream), "set first payload");
        round.dispatchDevice();
        round.launch<NCCL_EP_DEV_RETURN>(round.info.return_ctas);
        round.launch<NCCL_EP_DEV_COMBINE>(round.info.combine_ctas);
        if (delayed) {
            check(cudaStreamSynchronize(round.stream), "finish delayed rank's Combine");
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (submitted.load(std::memory_order_acquire) < i && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            require(submitted.load(std::memory_order_acquire) == i, "peer did not submit the next Dispatch");
            // Give an unprotected writer time to reach the registered row.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            check_row(0x3f, "direct receive row overwritten before ReleaseMetadata");
        }
        round.launch<NCCL_EP_DEV_RELEASE>(1);
        check(cudaMemsetAsync(round.input.data, 0x3e, Exchange::kWindowBytes, round.stream), "change payload");
        auto& next = i < 4 ? round : other;
        next.dispatchDevice();
        if (delayed) {
            check_row(0x3e, "direct receive row was not replaced on reuse");
        } else {
            submitted.store(i, std::memory_order_release);
        }
        next.combineDevice();
        check(cudaStreamSynchronize(round.stream), "finish direct reuse");
        round.checkDeviceStatus();
    }
}

void runRank(ncclComm_t comm, int rank, bool mixed, std::atomic<int>& submitted) {
    check(cudaSetDevice(rank), "select CUDA device");
    Exchange round{comm, rank};
    const bool compact = !mixed || rank == 0;
    round.route_shape[0] = round.token_shape[0] = compact ? kTokens / 2 : kTokens;
    // Keep two independent sets of double-buffered banks live on this group.
    constexpr size_t bytes_per_handle = 16UL << 20;
    round.setup(NCCL_EP_AUTO, 2 * bytes_per_handle);
    round.prepareDevice();
    require((round.info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT) == compact,
            "unexpected direct CFT sender");
    round.prepareSeparateLaunches();

    // Borrow the registered rows, stream and status buffer, but give the
    // second handle independent wave state. A peer may reuse these rows
    // through either handle immediately after release.
    Exchange other{comm, rank};
    other.stream = round.stream;
    other.group = round.group;
    other.token_shape[0] = round.token_shape[0];
    other.input = round.input;
    other.received = round.received;
    other.output = round.output;
    other.weights = round.weights;
    other.recv_idx = round.recv_idx;
    other.recv_weight = round.recv_weight;
    other.first_error = round.first_error;
    other.routing = round.routing;
    if constexpr (kOrderedLamport) {
        // Route both sources exclusively to rank 0 on this handle. Keep the
        // first handle's routing buffer and shared windows intact.
        std::vector<int32_t> routes(Exchange::kRouteEntries);
        for (size_t i = 0; i < routes.size(); ++i) {
            routes[i] = i % (Exchange::kExperts / kRanks);
        }
        const size_t bytes = routes.size() * sizeof(*other.routes);
        check(cudaMalloc(&other.routes, bytes), "allocate asymmetric routes");
        check(cudaMemcpy(other.routes, routes.data(), bytes, cudaMemcpyHostToDevice), "copy asymmetric routes");
        other.routing = tensor(other.routes, ncclInt32, round.route_shape);
    }
    check(ncclEpCreateHandle(&other.parent, round.group, NCCL_EP_LAYOUT_RANK_MAJOR, &other.routing,
                             nullptr, nullptr, round.stream), "create second routing handle");
    other.prepareDevice();
    other.prepareSeparateLaunches();

    if constexpr (kOrderedLamport) {
        checkOrderedReuse(round, other);
    } else {
        checkDelayedReader(round, other, submitted);
    }
    check(ncclEpHandleDestroy(other.parent), "destroy second routing handle");
    if constexpr (kOrderedLamport) {
        check(cudaFree(other.routes), "free asymmetric routes");
    }
    round.release();
}
} // namespace

int main() {
    static_assert(kLamportCombine || kCftCombine);
    require(setenv("NCCL_EP_LL_CFT", "1", 1) == 0 &&
                setenv("NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", "16", 1) == 0 &&
                setenv("NCCL_EP_DISPATCH_LSA", "tma", 1) == 0 && setenv("NCCL_EP_COMBINE_LSA", kCombineName, 1) == 0,
            "configure direct CFT reuse");
    ncclComm_t comms[kRanks]{};
    check(ncclCommInitAll(comms, kRanks, nullptr), "initialize two CFT ranks");
    for (bool mixed : {false, true}) {
        std::atomic<int> submitted{-1};
        std::thread peer([&] { runRank(comms[1], 1, mixed, submitted); });
        runRank(comms[0], 0, mixed, submitted);
        peer.join();
    }
    for (auto comm : comms) {
        check(ncclCommDestroy(comm), "destroy NCCL communicator");
    }
    std::printf("Direct CFT %s passed with compact and mixed senders (%s Combine)\n",
                kOrderedLamport ? "ordered reuse" : "delayed readers", kCombineName);
}
