/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

// Private CUDA qualification translation unit, built outside the library build.
#include "device_api/execution.cuh"
#include "device_api/ll/ll_recv.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {
namespace qualification {

template <typename Index, typename Weight, ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, int kTopK,
          typename Execution>
__global__ void stage(StoreDispatchTransport transport, StoreDispatchWave wave, StoreDispatchWire wire,
                      StoreDispatchInput input, StoreReceiveOutput output, Execution execution) {
    if (!execution.contains_thread()) {
        return;
    }
    if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
        return;
    }
    const StoreDispatchShare share{static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x)};
    const auto worker = static_cast<size_t>(blockIdx.x) * execution.threads() + execution.thread();
    clearStoreReceiveOutput<kLayout>(transport, output, kTopK, worker,
                                     static_cast<size_t>(gridDim.x) * execution.threads());
    const auto status = stageStoreDispatchShare<Index, Weight, kLayout, kRecipe, kTopK, false>(
        transport, wave, wire, input, share, execution);
    if (status != StoreDispatchStatus::Success && status != StoreDispatchStatus::GroupFailed &&
        execution.thread() % kWarpSize == 0) {
        storeDispatchFail(transport, status);
    }
}

template <ncclEpDispQuant_t kRecipe, int kTopK, typename Execution>
__global__ void send(StoreDispatchTransport transport, StoreDispatchWave wave, StoreDispatchWire wire,
                     StoreDispatchInput input, Execution execution) {
    if (!execution.contains_thread()) {
        return;
    }
    const StoreDispatchShare share{static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x)};
    const auto status = sendStoreDispatchShare<kRecipe, kTopK, false>(transport, wave, wire, input, share, execution);
    if (status != StoreDispatchStatus::Success && status != StoreDispatchStatus::GroupFailed &&
        execution.thread() % kWarpSize == 0) {
        storeDispatchFail(transport, status);
    }
}

// Oracle tensors are built independently of the kernel. Rows are indexed
// by [source, original_token], so the reference makes no ordering assumption.
struct StoreDispatchReference {
    const uint8_t* data;
    const uint8_t* scales;
    const int* rank_counts;
    const int* expert_counts;
    const int32_t* experts;
    const void* weights;
    unsigned int* seen; // qualification scratch [source, token, topk]
};

template <typename T>
__device__ bool checkRow(const T* actual, const T* expected, size_t length, int lane) {
    for (size_t i = lane; i < length; i += kWarpSize) {
        if (actual[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

template <typename Weight, ncclEpLayout_t kLayout, bool kIndexed, int kTopK>
struct VerifyRows {
    const StoreDispatchTransport& transport;
    const StoreDispatchWave& wave;
    const StoreDispatchWire& wire;
    const StoreReceiveOutput& output;
    const StoreDispatchReference& reference;

    __device__ void rowCopied(int block, int row, int lane, int source, int slot, int token, int topk) {
        __syncwarp();
        const size_t expected_row = static_cast<size_t>(source) * transport.capacity + token;
        const uint8_t* data;
        const uint8_t* scales = nullptr;
        if constexpr (kIndexed) {
            const auto ref = output.references[row];
            if (ref.source != static_cast<unsigned>(source) || ref.slot != static_cast<unsigned>(slot) ||
                ref.slot >= static_cast<unsigned>(wave.source_info[source]) || output.sources[source].base == nullptr) {
                if (lane == 0) {
                    storeDispatchFail(transport, StoreDispatchStatus::InvalidRoute);
                }
                return;
            }
            const auto view = output.sources[source];
            data = static_cast<const uint8_t*>(view.base) + view.offset + ref.slot * view.stride;
            scales = data + wire.data_bytes;
        } else {
            data = output.data + static_cast<size_t>(row) * wire.data_bytes;
            if (wire.scale_bytes != 0) {
                scales = output.scales + static_cast<size_t>(row) * wire.scale_bytes;
            }
        }
        bool valid = checkRow(data, reference.data + expected_row * wire.data_bytes, wire.data_bytes, lane);
        if (wire.scale_bytes != 0) {
            valid &= checkRow(scales, reference.scales + expected_row * wire.scale_bytes, wire.scale_bytes, lane);
        }
        if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            const size_t actual = static_cast<size_t>(row) * kTopK;
            const size_t expected = expected_row * kTopK;
            valid &= checkRow(output.experts + actual, reference.experts + expected, kTopK, lane);
            const auto* weights = static_cast<const Weight*>(output.weights);
            const auto* expected_weights = static_cast<const Weight*>(reference.weights);
            valid &= checkRow(reinterpret_cast<const uint8_t*>(weights + actual),
                              reinterpret_cast<const uint8_t*>(expected_weights + expected), kTopK * sizeof(Weight),
                              lane);
        } else {
            valid &= reference.experts[expected_row * kTopK + topk] == block;
        }
        if (lane == 0) {
            valid &= atomicCAS(reference.seen + expected_row * kTopK + topk, 0u, 1u) == 0;
        }
        if (__any_sync(kStoreWarpMask, !valid) && lane == 0) {
            storeDispatchFail(transport, StoreDispatchStatus::InvalidRoute);
        }
    }

    __device__ void channelDone(int, int, int, int) {}
};

template <typename Weight, ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, bool kIndexed, int kTopK,
          typename Execution>
__global__ void receive(StoreDispatchTransport transport, StoreDispatchWave wave, StoreDispatchWire wire,
                        StoreReceiveOutput output, StoreDispatchReference reference, Execution execution) {
    if (!execution.contains_thread() || transport.rank < transport.attention_ranks) {
        return;
    }
    const int thread = execution.thread();
    const int lane = thread % kWarpSize;
    VerifyRows<Weight, kLayout, kIndexed, kTopK> progress{transport, wave, wire, output, reference};
    for (size_t source = blockIdx.x; source < static_cast<size_t>(transport.ranks); source += gridDim.x) {
        if (thread == 0) {
            const auto start = clock64();
            StoreDispatchStatus status;
            do {
                status = tryAcceptStoreSource<kIndexed>(transport, wave, wire, output, static_cast<int>(source));
            } while (status == StoreDispatchStatus::Pending && clock64() - start < transport.timeout_cycles);
            if (status == StoreDispatchStatus::Pending) {
                storeDispatchFail(transport, StoreDispatchStatus::Timeout);
            } else if (status == StoreDispatchStatus::Success) {
                const int expected = reference.rank_counts[source];
                if (wave.source_info[source] != expected ||
                    (output.rank_counts != nullptr && output.rank_counts[source] != expected)) {
                    storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
                }
            }
        }
        execution.sync();
        // Exercise acquire and row reads in the kernel that accepts the count.
        const auto status = receiveStoreWarp<kLayout, kRecipe, kIndexed, kTopK, Weight>(
            transport, wave, wire, output, static_cast<int>(source), thread / kWarpSize,
            execution.threads() / kWarpSize, lane, progress);
        if (status != StoreDispatchStatus::Success && status != StoreDispatchStatus::GroupFailed && lane == 0) {
            storeDispatchFail(transport, status);
        }
        if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            if (status == StoreDispatchStatus::Success && !output.skip_stale_fill) {
                const int count = reference.rank_counts[source];
                const size_t first = (source * transport.capacity + count) * kTopK;
                const size_t end = (source + 1) * transport.capacity * kTopK;
                for (size_t i = first + thread; i < end; i += execution.threads()) {
                    if (output.experts[i] != -1) {
                        storeDispatchFail(transport, StoreDispatchStatus::InvalidRoute);
                        break;
                    }
                }
            }
        }
        execution.sync();
    }
}

__global__ void checkExpertCounts(StoreDispatchTransport transport, StoreReceiveOutput output,
                                  StoreDispatchReference reference) {
    const size_t workers = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t expert = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         expert < static_cast<size_t>(transport.local_experts); expert += workers) {
        if (output.expert_counts[expert] != reference.expert_counts[expert]) {
            storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
            return;
        }
    }
}

using PlacedWarp = WarpGroupExecution<1, 1, 1>;

// Caller supplies a prepared, reset wave on every rank and checks group_error
// after the stream completes. Do not recycle a failed wave.
template <typename Index, typename Weight, ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, ncclDataType_t kType,
          int kWidth, int kTopK, bool kIndexed, typename Execution>
cudaError_t launchStoreDispatch(
    StoreDispatchTransport transport, StoreDispatchWave wave, StoreDispatchInput input, StoreReceiveOutput output,
    StoreDispatchReference reference, int forwarded_scale_bytes, int send_shares, int recv_shares, unsigned threads,
    cudaStream_t stream) {
    StoreDispatchWire wire;
    Execution execution{};
    if constexpr (Execution::kPlaced) {
        if (threads < 2 * kWarpSize) {
            return cudaErrorInvalidValue;
        }
        execution.barrier_count = 1;
    }
    if (!ctaThreadsValid(threads) || send_shares <= 0 || recv_shares <= 0 ||
        !storeDispatchShapeFits(kLayout, transport.ranks, transport.attention_ranks, transport.local_experts,
                               transport.capacity) ||
        transport.group_error == nullptr || transport.rank < 0 || transport.rank >= transport.ranks ||
        transport.timeout_cycles == 0 ||
        recv_shares > INT_MAX / static_cast<int>(threads / kWarpSize) ||
        input.token_count < 0 || input.token_count > transport.capacity ||
        (wave.return_rows != nullptr && input.token_count > INT_MAX / kTopK) ||
        !makeStoreDispatchWire<kLayout, kRecipe, kType, kWidth, kTopK>(transport.capacity, forwarded_scale_bytes,
                                                                     wire)) {
        return cudaErrorInvalidValue;
    }
    const auto& direct = transport.direct_output;
    if constexpr (kLayout != NCCL_EP_LAYOUT_RANK_MAJOR || kIndexed) {
        if (direct.data_window != ncclWindow_t{} || direct.scales_window != ncclWindow_t{}) {
            return cudaErrorInvalidValue;
        }
    }
    if (wire.scale_bytes == 0 && direct.scales_window != ncclWindow_t{}) {
        return cudaErrorInvalidValue;
    }
    if (transport.rank >= transport.attention_ranks) {
        if (reference.data == nullptr || reference.rank_counts == nullptr || reference.experts == nullptr ||
            reference.seen == nullptr || (wire.scale_bytes != 0 && reference.scales == nullptr)) {
            return cudaErrorInvalidValue;
        }
        if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
            if (reference.expert_counts == nullptr) {
                return cudaErrorInvalidValue;
            }
        } else {
            if (reference.weights == nullptr) {
                return cudaErrorInvalidValue;
            }
        }
        const size_t seen_bytes =
            static_cast<size_t>(transport.ranks) * transport.capacity * kTopK * sizeof(*reference.seen);
        const auto result = cudaMemsetAsync(reference.seen, 0, seen_bytes, stream);
        if (result != cudaSuccess) {
            return result;
        }
    }
    stage<Index, Weight, kLayout, kRecipe, kTopK><<<send_shares, threads, 0, stream>>>(
        transport, wave, wire, input, output, execution);
    auto result = cudaGetLastError();
    if (result != cudaSuccess) {
        return result;
    }
    send<kRecipe, kTopK><<<send_shares, threads, 0, stream>>>(transport, wave, wire, input, execution);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        return result;
    }
    receive<Weight, kLayout, kRecipe, kIndexed, kTopK><<<recv_shares, threads, 0, stream>>>(
        transport, wave, wire, output, reference, execution);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        return result;
    }
    if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        if (transport.rank >= transport.attention_ranks) {
            checkExpertCounts<<<recv_shares, threads, 0, stream>>>(transport, output, reference);
            return cudaGetLastError();
        }
    }
    return cudaSuccess;
}

#define NCCL_EP_QUALIFY_STORE(INDEX, WEIGHT, LAYOUT, RECIPE, TYPE, WIDTH, TOPK, INDEXED, EXEC) \
    template cudaError_t launchStoreDispatch<INDEX, WEIGHT, LAYOUT, RECIPE, TYPE, WIDTH, TOPK, INDEXED, EXEC>( \
        StoreDispatchTransport, StoreDispatchWave, StoreDispatchInput, StoreReceiveOutput, StoreDispatchReference, \
        int, int, int, unsigned, cudaStream_t)

NCCL_EP_QUALIFY_STORE(int32_t, float, NCCL_EP_LAYOUT_EXPERT_MAJOR, NCCL_EP_DISP_QUANT_NONE, ncclBfloat16, 512, 1, false,
                      CtaExecution);
NCCL_EP_QUALIFY_STORE(int64_t, float, NCCL_EP_LAYOUT_EXPERT_MAJOR, NCCL_EP_DISP_QUANT_FWD, ncclFloat4x2, 256, 8, true,
                      CtaExecution);
NCCL_EP_QUALIFY_STORE(int32_t, float, NCCL_EP_LAYOUT_EXPERT_MAJOR, NCCL_EP_DISP_QUANT_DS_FP8E3M4, ncclBfloat16, 512, 8,
                      false, CtaExecution);
NCCL_EP_QUALIFY_STORE(int64_t, float, NCCL_EP_LAYOUT_RANK_MAJOR, NCCL_EP_DISP_QUANT_NONE, ncclFloat32, 512, 1, false,
                      CtaExecution);
NCCL_EP_QUALIFY_STORE(int32_t, nv_bfloat16, NCCL_EP_LAYOUT_RANK_MAJOR, NCCL_EP_DISP_QUANT_FWD, ncclFloat8e4m3, 512, 8,
                      false, CtaExecution);
NCCL_EP_QUALIFY_STORE(int64_t, nv_bfloat16, NCCL_EP_LAYOUT_RANK_MAJOR, NCCL_EP_DISP_QUANT_DS_FP8E3M4, ncclBfloat16,
                      512, 8, true, PlacedWarp);

#undef NCCL_EP_QUALIFY_STORE

} // namespace qualification
} // namespace ll
} // namespace device_api
} // namespace nccl_ep
