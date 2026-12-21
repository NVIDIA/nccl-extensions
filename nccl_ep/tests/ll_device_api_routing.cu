/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include <algorithm>
#include <thread>
#include "../examples/device_api_round_trip.cuh"

namespace {
using namespace ep_device_example;
using Exchange = RoundTrip<4096, 1, kRanks>;

// The first exchange goes to the peer, the second to self. Only the expected
// source stripe is transformed. A cached peer route would return unscaled data.
__global__ void changeRoutes(const ncclEpDevHandle_t* handle, int rank, int32_t* routes,
                             __nv_bfloat16* received, int* errors) {
    constexpr int kWidth = Exchange::kHidden;
    for (int wave = 0; wave < 2; ++wave) {
        if (wave == 1 && threadIdx.x < kTokens) {
            routes[threadIdx.x] = rank;
        }
        __syncthreads();
        const auto sent = ncclEpDevDispatch<kWidth, 1, int32_t, true>(handle, nullptr, nullptr);
        recordDeviceError<NCCL_EP_DEV_DISPATCH>(errors, sent);
        __syncthreads();
        const auto recv = ncclEpDevRecv<kWidth, 1, int32_t, true>(handle, nullptr);
        recordDeviceError<NCCL_EP_DEV_RECV>(errors, recv);
        __syncthreads();
        if (errors[0] != ncclSuccess) {
            return;
        }
        const int source = wave == 0 ? 1 - rank : rank;
        auto* rows = received + source * Exchange::kElements;
        for (size_t i = threadIdx.x; i < Exchange::kElements; i += blockDim.x) {
            rows[i] = __float2bfloat16(__bfloat162float(rows[i]) * (wave == 0 ? 2.f : 4.f));
        }
        __syncthreads();
        const auto returned = ncclEpDevReturn<kWidth, 1, int32_t>(handle, nullptr);
        recordDeviceError<NCCL_EP_DEV_RETURN>(errors, returned);
        __syncthreads();
        const auto combined = ncclEpDevCombine<kWidth, 1, int32_t>(handle, nullptr);
        recordDeviceError<NCCL_EP_DEV_COMBINE>(errors, combined);
        __syncthreads();
        if (errors[1] != ncclSuccess) {
            return;
        }
        const auto released = ncclEpDevReleaseMetadata(handle);
        recordDeviceError<NCCL_EP_DEV_RELEASE>(errors, released);
        __syncthreads();
        if (errors[1] != ncclSuccess) {
            return;
        }
    }
}

void runRank(ncclComm_t comm, int rank) {
    check(cudaSetDevice(rank), "select CUDA device");
    Exchange round{comm, rank};
    round.setup();
    ncclEpDevHandleConfig_t config = NCCL_EP_DEV_HANDLE_CONFIG_INIT;
    config.threads_per_cta = 256;
    round.prepareDevice(config);

    // Host launches cannot share the Device protocol's signal and payload banks.
    ncclEpDispatchInputs_t input = NCCL_EP_DISPATCH_INPUTS_INIT;
    input.tokens = &round.input_tokens;
    input.topk_weights = &round.routing_weights;
    ncclEpDispatchOutputs_t output = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    output.tokens = &round.recv_tokens;
    output.topk_idx = &round.recv_idx;
    output.topk_weights = &round.recv_weight;
    require(ncclEpDispatch(round.parent, &input, &output, nullptr, nullptr, round.stream) == ncclInvalidUsage,
            "Host Dispatch must reject a Device group");

    // Destroying the parent must return its slice without replacing the group window.
    const auto binding = [&] {
        ncclEpDevHandle_t descriptor{};
        nccl_ep::device_api::ll::StoreBinding store{};
        check(cudaMemcpy(&descriptor, round.device, sizeof(descriptor), cudaMemcpyDeviceToHost), "read descriptor");
        check(cudaMemcpy(&store, descriptor.store, sizeof(store), cudaMemcpyDeviceToHost), "read workspace binding");
        return store;
    };
    const auto first = binding();
    check(ncclEpHandleDestroy(round.parent), "release first routing handle");
    check(ncclEpCreateHandle(&round.parent, round.group, NCCL_EP_LAYOUT_RANK_MAJOR, &round.routing,
                             nullptr, nullptr, round.stream), "recreate routing handle");
    round.prepareDevice(config);
    const auto second = binding();
    require(first.window == second.window && first.workspace == second.workspace &&
                first.workspace_layout.dispatch_receive.offset_bytes == second.workspace_layout.dispatch_receive.offset_bytes,
            "preparing the same shape must reuse the group window and released slice");

    const auto shared = round.info.shared_memory_bytes;
    prepareCooperativeKernel(reinterpret_cast<const void*>(changeRoutes), 1, round.info.threads_per_cta, shared, 1);
    changeRoutes<<<1, round.info.threads_per_cta, shared, round.stream>>>(
        round.device, rank, round.routes, static_cast<__nv_bfloat16*>(round.received.data), round.first_error);
    check(cudaGetLastError(), "launch two ordered exchanges");
    check(cudaStreamSynchronize(round.stream), "finish routing update");
    round.checkDeviceStatus();
    round.validate(4.f);
    round.release();
}
} // namespace

int main() {
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "enumerate CUDA devices");
    require(devices >= kRanks, "The routing test needs two visible GPUs");
    ncclComm_t comms[kRanks]{};
    check(ncclCommInitAll(comms, kRanks, nullptr), "initialize NCCL");
    std::thread peer(runRank, comms[1], 1);
    runRank(comms[0], 0);
    peer.join();
    for (auto comm : comms) {
        check(ncclCommDestroy(comm), "destroy NCCL communicator");
    }
    std::puts("Ordered STORE in-kernel routing update passed");
}
