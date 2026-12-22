/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>

#include <cooperative_groups.h>

#include "device_api_round_trip.cuh"

namespace {
using namespace ep_device_example;
constexpr int kHidden = 4096;
constexpr int kTopK = 1;
using ExampleRoundTrip = RoundTrip<kHidden, kTopK, kRanks>;

template <int Threads>
__global__ __launch_bounds__(Threads, 1) void dispatchCombineRoundTrip(
    const ncclEpDevHandle_t* handle, ncclEpDevHandleInfo_t plan, __nv_bfloat16* rows, int* first_error) {
    const auto grid = cooperative_groups::this_grid();
    const ncclEpDevWorker_t worker{static_cast<int>(blockIdx.x)};

    // Null buffer arguments use the windows bound during preparation.
    if (blockIdx.x < plan.dispatch_ctas) {
        const auto sent = ncclEpDevDispatch<kHidden, kTopK, int32_t, true>(handle, nullptr, nullptr, worker);
        recordDeviceError<NCCL_EP_DEV_DISPATCH>(first_error, sent);
    }
    grid.sync(); // All Dispatch workers must finish before Recv.
    if (blockIdx.x < plan.recv_ctas) {
        const auto received = ncclEpDevRecv<kHidden, kTopK, int32_t, true>(handle, nullptr, worker);
        recordDeviceError<NCCL_EP_DEV_RECV>(first_error, received);
    }
    grid.sync(); // Publish all received rows and worker statuses to the grid.
    if (first_error[0] != ncclSuccess) {
        return;
    }

    // All tokens route to the other rank. Double that rank's rows in place.
    for (size_t i = grid.thread_rank(); i < ExampleRoundTrip::kElements; i += grid.size()) {
        rows[i] = __float2bfloat16(2.f * __bfloat162float(rows[i]));
    }
    grid.sync(); // Return reads rows written by other CTAs.

    if (blockIdx.x < plan.return_ctas) {
        const auto returned = ncclEpDevReturn<kHidden, kTopK, int32_t>(handle, nullptr, worker);
        recordDeviceError<NCCL_EP_DEV_RETURN>(first_error, returned);
    }
    if (blockIdx.x < plan.combine_ctas) {
        const auto combined = ncclEpDevCombine<kHidden, kTopK, int32_t>(handle, nullptr, worker);
        recordDeviceError<NCCL_EP_DEV_COMBINE>(first_error, combined);
    }
    grid.sync(); // One CTA can retire the wave after all consumers finish.
    if (blockIdx.x == 0 && first_error[1] == ncclSuccess) {
        const auto released = ncclEpDevReleaseMetadata(handle);
        recordDeviceError<NCCL_EP_DEV_RELEASE>(first_error, released);
    }
}

void runRank(ncclComm_t comm, int rank) {
    check(cudaSetDevice(rank), "select CUDA device");
    ExampleRoundTrip round{comm, rank};
    round.setup();
    round.prepareDevice();

    const auto& plan = round.info;
    const unsigned ctas = std::max({plan.dispatch_ctas, plan.recv_ctas, plan.return_ctas, plan.combine_ctas});
    const auto kernel = kernelForThreads(plan.threads_per_cta, dispatchCombineRoundTrip<128>,
                                         dispatchCombineRoundTrip<512>, dispatchCombineRoundTrip<1024>);
    prepareCooperativeKernel(kernel, ctas, plan.threads_per_cta, plan.shared_memory_bytes, 1);
    auto* rows = static_cast<__nv_bfloat16*>(round.received.data) + (1 - rank) * ExampleRoundTrip::kElements;
    void* args[]{&round.device, &round.info, &rows, &round.first_error};
    check(cudaLaunchCooperativeKernel(kernel, ctas, plan.threads_per_cta, args, plan.shared_memory_bytes, round.stream),
          "launch device exchange");

    auto status = cudaStreamQuery(round.stream);
    while (status == cudaErrorNotReady) {
        round.checkDeviceAsyncError();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        status = cudaStreamQuery(round.stream);
    }
    check(status, "finish device round trip");
    round.checkDeviceStatus();
    round.validate(2.f);
    round.release();
}
} // namespace

int main() {
    // This example compiles only the Universal STORE specialization.
    require(setenv("NCCL_EP_DISPATCH_LSA", "universal", 0) == 0 &&
                setenv("NCCL_EP_COMBINE_LSA", "universal", 0) == 0,
            "Select Universal STORE before creating the group");
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "enumerate CUDA devices");
    require(devices >= kRanks, "The device API example needs two visible GPUs");
    ncclComm_t comms[kRanks]{};
    check(ncclCommInitAll(comms, kRanks, nullptr), "initialize NCCL");
    std::thread peer(runRank, comms[1], 1);
    runRank(comms[0], 0);
    peer.join();
    for (auto comm : comms) {
        check(ncclCommDestroy(comm), "destroy NCCL communicator");
    }
    std::puts("CUDA C++ Device API round trip passed");
}
