/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

// Private CUDA qualification translation unit, built outside the library build.
#include "device_api/execution.cuh"
#include "device_api/ll/ll_combine.cuh"
#include "device_api/ll/ll_recv.cuh"
#include "device_api/ll/ll_wave.cuh"

#ifdef NCCL_EP_QUALIFICATION_MAIN
#include "nccl_ep_device.cuh"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#ifdef NCCL_EP_QUALIFICATION_MPI
#include <mpi.h>
#endif
#endif

namespace nccl_ep {
namespace device_api {
namespace ll {
namespace qualification {

static_assert(compactCftTokenWorkers(1) == 1); // Whole operation.
static_assert(compactCftTokenWorkers(2) == 1);
static_assert(compactCftTokenWorkers(3) == 2);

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

constexpr uint32_t kQualificationTmaSentinel = 0x7fc00000u;
constexpr unsigned kQualificationReturnTma = 1u;
constexpr unsigned kQualificationCombineTma = 2u;

template <typename Execution>
__device__ volatile uint32_t* qualificationTmaMarker(StoreTmaScratch* scratch, unsigned* observed,
                                                     Execution execution) {
    if (scratch == nullptr || observed == nullptr || blockIdx.x != 0 || execution.thread() != 0) {
        return nullptr;
    }
    auto* marker = reinterpret_cast<volatile uint32_t*>(scratch->tile[0]);
    *marker = kQualificationTmaSentinel;
    return marker;
}

template <typename Wire, ncclEpLayout_t kLayout, int kTopK, bool kStreaming, typename Execution>
__global__ void returnRows(StoreDispatchTransport transport, StoreDispatchWave dispatch, StoreReturnBuffers buffers,
                           StoreReturnWave wave, StoreReturnInput input, unsigned* observed, Execution execution) {
    extern __shared__ __align__(16) uint8_t tma_storage[];
    if (!execution.contains_thread()) {
        return;
    }
    const StoreDispatchShare share{static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x)};
    auto* scratch = buffers.combine_tma ? reinterpret_cast<StoreTmaScratch*>(tma_storage) : nullptr;
    const auto* marker = qualificationTmaMarker(scratch, observed, execution);
    const auto status = returnStoreShare<Wire, kLayout, kTopK, kStreaming>(
        transport, dispatch, buffers, wave, input, share, scratch, execution);
    if (status != StoreDispatchStatus::Success && execution.thread() % kWarpSize == 0) {
        storeDispatchFail(transport, status);
    }
    if (marker != nullptr && *marker != kQualificationTmaSentinel) {
        atomicOr(observed, kQualificationReturnTma);
    }
}

template <ncclEpLayout_t kLayout, bool kStreaming>
__device__ bool acceptReturnPeers(const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch,
                                   const StoreReturnBuffers& buffers, const StoreReturnWave& wave,
                                   size_t first, size_t workers, int lane) {
    if (transport.rank >= transport.sources() || nccl_ep::ll::isRankMasked(transport.rank_mask, transport.rank)) {
        return true;
    }
    for (size_t peer = transport.attention_ranks + first; peer < static_cast<size_t>(transport.ranks);
         peer += workers) {
        if (dispatch.expected[peer] == 0) {
            continue;
        }
        int result = static_cast<int>(StoreDispatchStatus::Success);
        if (lane == 0) {
            const uint64_t start = clock64();
            StoreDispatchStatus status;
            do {
                status = tryAcceptStoreReturn<kLayout, kStreaming>(
                    transport, dispatch, buffers, wave, static_cast<int>(peer));
            } while (status == StoreDispatchStatus::Pending && clock64() - start < transport.timeout_cycles);
            if (status == StoreDispatchStatus::Pending) {
                status = storeDispatchFail(transport, StoreDispatchStatus::Timeout);
            }
            result = static_cast<int>(status);
        }
        result = __shfl_sync(kStoreWarpMask, result, 0);
        if (result != static_cast<int>(StoreDispatchStatus::Success)) {
            return false;
        }
    }
    return true;
}

template <ncclEpLayout_t kLayout, bool kStreaming>
__global__ void acceptReturns(StoreDispatchTransport transport, StoreDispatchWave dispatch, StoreReturnBuffers buffers,
                              StoreReturnWave wave) {
    const size_t workers = static_cast<size_t>(gridDim.x) * blockDim.x / kWarpSize;
    const size_t first = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarpSize;
    acceptReturnPeers<kLayout, kStreaming>(transport, dispatch, buffers, wave, first, workers, threadIdx.x % kWarpSize);
}

template <typename Wire, ncclDataType_t kType, ncclEpLayout_t kLayout, typename Index, typename Weight, int kTopK,
          typename Execution>
__global__ void combineRows(StoreDispatchTransport transport, StoreReturnBuffers buffers, StoreReturnWave wave,
                            StoreCombineInput input, uint8_t* output, unsigned* observed, Execution execution) {
    extern __shared__ __align__(16) uint8_t tma_storage[];
    if (!execution.contains_thread()) {
        return;
    }
    const StoreDispatchShare share{static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x)};
    auto* scratch = buffers.combine_tma ? reinterpret_cast<StoreTmaScratch*>(tma_storage) : nullptr;
    const auto* marker = qualificationTmaMarker(scratch, observed, execution);
    const auto status = combineStoreShare<Wire, kType, kLayout, Index, Weight, kTopK>(
        transport, buffers, wave, input, output, share, scratch, execution);
    if (status != StoreDispatchStatus::Success && execution.thread() % kWarpSize == 0) {
        storeDispatchFail(transport, status);
    }
    if (marker != nullptr && *marker != kQualificationTmaSentinel) {
        atomicOr(observed, kQualificationCombineTma);
    }
}

// Small qualification case: a resident Return warp supplies a concurrently
// polling Combine warp, including when the ranks are on different nodes.
template <typename Wire, ncclDataType_t kType, ncclEpLayout_t kLayout, typename Index, typename Weight, int kTopK>
__global__ void streamReturnCombine(StoreDispatchTransport transport, StoreDispatchWave dispatch,
                                    StoreReturnBuffers buffers, StoreReturnWave wave, StoreReturnInput returned,
                                    StoreCombineInput combine, uint8_t* output) {
    extern __shared__ __align__(16) uint8_t tma_storage[];
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    auto* scratch = buffers.combine_tma ? reinterpret_cast<StoreTmaScratch*>(tma_storage) : nullptr;
    auto status = StoreDispatchStatus::Success;
    if (warp == 0) {
        status = returnStoreShare<Wire, kLayout, kTopK, true>(
            transport, dispatch, buffers, wave, returned, {0, 1}, scratch, WarpGroupExecution<0, 1, 1>{1});
    } else if (warp == 1 && acceptReturnPeers<kLayout, true>(transport, dispatch, buffers, wave, 0, 1, lane)) {
        status = combineStoreShare<Wire, kType, kLayout, Index, Weight, kTopK>(
            transport, buffers, wave, combine, output, {0, 1}, scratch == nullptr ? nullptr : scratch + 1,
            WarpGroupExecution<1, 1, 2>{1});
    }
    if (lane == 0 && status != StoreDispatchStatus::Success) {
        storeDispatchFail(transport, status);
    }
}

template <typename Wire, ncclDataType_t kType>
__global__ void checkCombinedRows(StoreDispatchTransport transport, const uint8_t* output, const float2* expected,
                                  int tokens, float atol, float rtol) {
    if (transport.rank >= transport.sources() || nccl_ep::ll::isRankMasked(transport.rank_mask, transport.rank) ||
        storeDispatchGroupFailed(transport)) {
        return;
    }
    const size_t workers = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t pairs = static_cast<size_t>(tokens) * Wire::kPairs;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs; i += workers) {
        const auto* row = output + i / Wire::kPairs * Wire::kInputBytes;
        const float2 actual = ld_token_pair<kType>(row, static_cast<int>(i % Wire::kPairs));
        const float2 ref = expected[i];
        if (!(fabsf(actual.x - ref.x) <= atol + rtol * fabsf(ref.x)) ||
            !(fabsf(actual.y - ref.y) <= atol + rtol * fabsf(ref.y))) {
            storeDispatchFail(transport, StoreDispatchStatus::InvalidRoute);
            return;
        }
    }
}

// The harness publishes local completion before launching the retirement controller.
__global__ void retireStoreRound(StoreDispatchTransport transport, StoreDispatchWave dispatch,
                                  StoreReturnWave returned, StoreWaveLifetime lifetime, uint64_t sequence,
                                  StoreWaveRetirement retirement, bool has_fabric_peers, int* result) {
    __shared__ int scratch;
    if (threadIdx.x == 0) {
        const uint64_t start = clock64();
        int next_peer = 0;
        StoreDispatchStatus status;
        do {
            status = tryQuiesceStoreWave<true>(transport, lifetime, retirement, nullptr, sequence, next_peer);
        } while (status == StoreDispatchStatus::Pending && clock64() - start < transport.timeout_cycles);
        if (status == StoreDispatchStatus::Pending) {
            status = storeDispatchFail(transport, StoreDispatchStatus::Timeout);
        }
        if (status == StoreDispatchStatus::Success) {
            status = tryReleaseStoreStaging(transport, lifetime, sequence, has_fabric_peers);
        }
        scratch = static_cast<int>(status);
    }
    __syncthreads();
    const int released = scratch;
    __syncthreads();
    if (released != static_cast<int>(StoreDispatchStatus::Success)) {
        if (threadIdx.x == 0) {
            *result = released;
        }
        return;
    }
    const auto status = tryRetireStoreWave(
        transport, dispatch, returned, lifetime, {}, sequence, &scratch, CtaExecution{});
    if (threadIdx.x == 0) {
        *result = static_cast<int>(status);
    }
}

// This launcher follows Recv and caller-supplied expert computation. The
// reference is an independent FP32 result per token, packed in float pairs.
template <ncclDataType_t kType, ncclEpCombQuant_t kRecipe, int kWidth, ncclEpLayout_t kLayout, typename Index,
          typename Weight, int kTopK, bool kStreaming, typename Execution>
cudaError_t launchStoreReturnCombine(
    StoreDispatchTransport transport, StoreDispatchWave dispatch, StoreReturnBuffers buffers, StoreReturnWave wave,
    StoreReturnInput returned, StoreCombineInput combine, uint8_t* output, const float2* expected, unsigned* observed,
    float atol, float rtol, int return_shares, int combine_shares, unsigned threads, cudaStream_t stream) {
    using Wire = StoreCombineWire<kType, kRecipe, kWidth>;
    Execution execution{};
    if constexpr (Execution::kPlaced) {
        if (threads < 2 * kWarpSize) {
            return cudaErrorInvalidValue;
        }
        execution.barrier_count = 1;
    }
    if (!ctaThreadsValid(threads) || return_shares <= 0 || combine_shares <= 0 ||
        return_shares > INT_MAX / static_cast<int>(threads / kWarpSize) ||
        !storeDispatchShapeFits(kLayout, transport.ranks, transport.attention_ranks, transport.local_experts,
                               transport.capacity) ||
        transport.rank < 0 || transport.rank >= transport.ranks || transport.group_error == nullptr ||
        transport.timeout_cycles == 0 || combine.tokens < 0 || combine.tokens > transport.capacity ||
        (transport.rank < transport.sources() && combine.tokens != 0 &&
         (output == nullptr || expected == nullptr || combine.experts == nullptr ||
          (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR && combine.weights == nullptr))) ||
        (transport.rank >= transport.attention_ranks && returned.rows == nullptr) ||
        !(atol >= 0.f) || !(rtol >= 0.f)) {
        return cudaErrorInvalidValue;
    }
    unsigned warps = threads / kWarpSize;
    if constexpr (Execution::kPlaced) {
        warps = Execution::kGroupWarps;
    }
    if (resolveReductionGroupWarps(combine.warps_per_token, warps, Execution::kPlaced) == 0) {
        return cudaErrorInvalidValue;
    }
    if constexpr (kStreaming) {
        if (return_shares == 1 && combine_shares == 1 && threads >= 2 * kWarpSize && combine.warps_per_token == 1 &&
            observed == nullptr) {
            const size_t scratch_bytes = buffers.combine_tma ? 2 * sizeof(StoreTmaScratch) : 0;
            streamReturnCombine<Wire, kType, kLayout, Index, Weight, kTopK><<<1, threads, scratch_bytes, stream>>>(
                transport, dispatch, buffers, wave, returned, combine, output);
            auto result = cudaGetLastError();
            if (result != cudaSuccess) {
                return result;
            }
            checkCombinedRows<Wire, kType><<<1, threads, 0, stream>>>(
                transport, output, expected, combine.tokens, atol, rtol);
            return cudaGetLastError();
        }
    }
    const size_t scratch_bytes = buffers.combine_tma ? warps * sizeof(StoreTmaScratch) : 0;
    returnRows<Wire, kLayout, kTopK, kStreaming><<<return_shares, threads, scratch_bytes, stream>>>(
        transport, dispatch, buffers, wave, returned, observed, execution);
    auto result = cudaGetLastError();
    if (result != cudaSuccess) {
        return result;
    }
    acceptReturns<kLayout, kStreaming><<<combine_shares, threads, 0, stream>>>(transport, dispatch, buffers, wave);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        return result;
    }
    combineRows<Wire, kType, kLayout, Index, Weight, kTopK><<<combine_shares, threads, scratch_bytes, stream>>>(
        transport, buffers, wave, combine, output, observed, execution);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        return result;
    }
    checkCombinedRows<Wire, kType><<<combine_shares, threads, 0, stream>>>(
        transport, output, expected, combine.tokens, atol, rtol);
    return cudaGetLastError();
}

#define NCCL_EP_QUALIFY_RETURN(TYPE, RECIPE, WIDTH, LAYOUT, INDEX, WEIGHT, TOPK, STREAMING, EXEC) \
    template cudaError_t launchStoreReturnCombine<TYPE, RECIPE, WIDTH, LAYOUT, INDEX, WEIGHT, TOPK, STREAMING, EXEC>( \
        StoreDispatchTransport, StoreDispatchWave, StoreReturnBuffers, StoreReturnWave, StoreReturnInput, \
        StoreCombineInput, uint8_t*, const float2*, unsigned*, float, float, int, int, unsigned, cudaStream_t)

NCCL_EP_QUALIFY_RETURN(ncclBfloat16, NCCL_EP_COMB_QUANT_NONE, 512, NCCL_EP_LAYOUT_EXPERT_MAJOR, int32_t, float,
                       8, false, CtaExecution);
NCCL_EP_QUALIFY_RETURN(ncclBfloat16, NCCL_EP_COMB_QUANT_NONE, 512, NCCL_EP_LAYOUT_EXPERT_MAJOR, int64_t, nv_bfloat16,
                       8, true, PlacedWarp);
NCCL_EP_QUALIFY_RETURN(ncclFloat32, NCCL_EP_COMB_QUANT_NONE, 512, NCCL_EP_LAYOUT_RANK_MAJOR, int64_t, float,
                       8, false, CtaExecution);
NCCL_EP_QUALIFY_RETURN(ncclFloat16, NCCL_EP_COMB_QUANT_NONE, 512, NCCL_EP_LAYOUT_RANK_MAJOR, int32_t, float,
                       1, true, CtaExecution);
#if NCCL_EP_HAS_CUDA_FP4_TYPES
NCCL_EP_QUALIFY_RETURN(ncclBfloat16, NCCL_EP_COMB_QUANT_NVFP4, 512, NCCL_EP_LAYOUT_EXPERT_MAJOR, int32_t, float,
                       8, false, CtaExecution);
#endif

#undef NCCL_EP_QUALIFY_RETURN

constexpr bool checkReturnStaging(unsigned experts, unsigned topk, unsigned channels, size_t slots) {
    StoreWorkspaceLayout layout{};
    StoreLocalLayout local{};
    const StoreWorkspaceShape shape{NCCL_EP_LAYOUT_EXPERT_MAJOR, 2, 0, experts, 32, topk, true};
    return resolveStoreWorkspace(shape, 16, 64, 64, 2, channels, layout, local) &&
           layout.return_staging.size_bytes == slots * 64;
}

static_assert(checkReturnStaging(128, 8, 1, 512));
static_assert(checkReturnStaging(4, 8, 1, 256));
static_assert(checkReturnStaging(8, 8, 0, 0));

#ifdef NCCL_EP_QUALIFICATION_MAIN
// A network signal adds to the previous count. An NVLink peer stores the
// target directly. A staging-only peer must satisfy neither reuse check.
constexpr bool checkIndexedAcks(uint64_t generation) {
    const auto stage = storeWaveAck(generation, true, true, 0);
    const auto retire = storeWaveAck(generation, true, false, kStoreStagingAckSent);
    const auto direct = storeWaveAck(generation, true, false, 0);
    const auto next = storeWaveAck(generation + 1, true, true, 0);
    const uint64_t previous = 2 * (generation - 1);
    return !stage.reached(previous, true) && previous + stage.increment == stage.target &&
           !retire.reached(stage.target, true) && !direct.reached(stage.target, true) &&
           stage.target + retire.increment == retire.target && previous + direct.increment == retire.target &&
           direct.target == retire.target && stage.reached(direct.target, true) && !next.reached(retire.target, true);
}
static_assert(checkIndexedAcks(1) && checkIndexedAcks(2) && checkIndexedAcks(uint64_t{1} << 63));

#if NCCL_EP_HAS_CUDA_FP4_TYPES
using Nvfp4Wire = StoreCombineWire<ncclBfloat16, NCCL_EP_COMB_QUANT_NVFP4, 64>;
struct Nvfp4RoundTrip {
    float scale;
    alignas(16) nv_bfloat16 input[64];
    alignas(16) uint8_t packet[Nvfp4Wire::kSlotBytes];
    bool passed;
};

__global__ void checkNvfp4Row(Nvfp4RoundTrip* trial, float maximum, bool supplied) {
    const int lane = threadIdx.x;
    trial->input[2 * lane] = maximum;
    trial->input[2 * lane + 1] = maximum * .5f;
    __syncwarp();
    if (!encodeStoreNvfp4<Nvfp4Wire>(reinterpret_cast<const uint8_t*>(trial->input), trial->packet,
                                     supplied ? &trial->scale : nullptr, nullptr, lane, StoreDispatchTransport{})) {
        return;
    }
    __syncwarp();
    const auto values = decodeStoreNvfp4Pair<Nvfp4Wire>(trial->packet, trial->packet[lane], lane, 1.f);
    const bool valid = maximum == 0.f ? values.x == 0.f && values.y == 0.f
        : values.x > .8f * maximum && values.x < 1.2f * maximum &&
          values.y > .4f * maximum && values.y < .6f * maximum;
    const int passed = __all_sync(kStoreWarpMask, valid);
    if (lane == 0) {
        trial->passed = passed != 0;
    }
}
#endif

// Self-peer qualification needs no NCCL communicator. Separate registered
// windows and actual peer acknowledgments are exercised in multi-rank MR runs.
constexpr int kSmokeWidth = 528;
constexpr int kSmokeCapacity = 3;
constexpr int kSmokeExperts = 2;
constexpr int kSmokeTopK = 2;
constexpr int kSmokeThreads = 128;
using SmokeWire = StoreCombineWire<ncclFloat32, NCCL_EP_COMB_QUANT_NONE, kSmokeWidth>;
constexpr size_t kSmokeDispatchHeaderBytes =
    nccl_ep::ll::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_EXPERT_MAJOR>(kSmokeTopK);
constexpr size_t kSmokeDispatchBytes = kSmokeCapacity * (kSmokeWidth * sizeof(float) + kSmokeDispatchHeaderBytes);

struct alignas(16) StoreRoundSmoke {
    alignas(16) float tokens[kSmokeCapacity][kSmokeWidth];
    alignas(16) float received[kSmokeExperts * kSmokeCapacity][kSmokeWidth];
    alignas(16) float returned[kSmokeExperts * kSmokeCapacity][kSmokeWidth];
    alignas(16) float combined[kSmokeCapacity][kSmokeWidth];
    float2 reference[kSmokeCapacity * (kSmokeWidth / 2)];
    int32_t routes[kSmokeCapacity * kSmokeTopK];
    float weights[kSmokeCapacity * kSmokeTopK];
    int expert_counts[kSmokeExperts];
    int expert_reference[kSmokeExperts];
    int rank_reference;
    unsigned int seen[kSmokeCapacity * kSmokeTopK];
    alignas(16) uint8_t dispatch_staging[kSmokeCapacity * kSmokeDispatchHeaderBytes];
    alignas(16) uint8_t dispatch_receive[kSmokeDispatchBytes];
    alignas(16) uint8_t return_receive[kSmokeCapacity * kSmokeTopK * SmokeWire::kSlotBytes];
    int dispatch_flag;
    int return_flag;
    int expected;
    int sent;
    int completed;
    int destinations[kSmokeCapacity * kSmokeTopK];
    int source_info[1 + kSmokeCapacity * (kSmokeTopK + 1)];
    int dispatch_ready;
    int return_rows;
    int return_arrived;
    int return_ready;
    int group_error;
    uint64_t oldest;
    uint64_t active;
    uint64_t acknowledgment;
    unsigned milestones;
    unsigned observed_tma;
    int retire_result;
};

__global__ void computeSmokeExperts(StoreRoundSmoke* trial) {
    const int item = threadIdx.x + blockIdx.x * blockDim.x;
    const int row = item / kSmokeWidth;
    const int column = item % kSmokeWidth;
    const int expert = row / kSmokeCapacity;
    if (expert < kSmokeExperts && row % kSmokeCapacity < trial->expert_counts[expert]) {
        const float factor = expert == 0 ? 2.f : 4.f;
        trial->returned[row][column] = trial->received[row][column] * factor;
    }
}

cudaError_t runStoreRoundSmoke(StoreRoundSmoke& trial, uint64_t sequence) {
    const bool tiled = sequence == 0;
    const int tokens = tiled ? 2 : 1;
    const int warps_per_token = tiled ? 4 : 1;
    trial.active = sequence;
    trial.rank_reference = tokens;
    trial.expert_reference[0] = tiled ? tokens : 0;
    trial.expert_reference[1] = tokens;
    trial.retire_result = -1;
    trial.observed_tma = 0;
    for (int token = 0; token < tokens; ++token) {
        trial.routes[token * kSmokeTopK] = tiled ? 0 : -1;
        trial.routes[token * kSmokeTopK + 1] = 1;
        trial.weights[token * kSmokeTopK] = 0.25f;
        trial.weights[token * kSmokeTopK + 1] = 0.5f;
        for (int col = 0; col < kSmokeWidth; col += 2) {
            const float x = static_cast<float>(col + 1 + 2 * token + 4 * sequence);
            const float y = -x - 1;
            trial.tokens[token][col] = x;
            trial.tokens[token][col + 1] = y;
            const float factor = tiled ? 2.5f : 2.f;
            trial.reference[token * (kSmokeWidth / 2) + col / 2] = {x * factor, y * factor};
        }
    }

    StoreDispatchTransport transport{};
    transport.rank = 0;
    transport.ranks = 1;
    transport.local_experts = kSmokeExperts;
    transport.capacity = kSmokeCapacity;
    transport.timeout_cycles = 1000000000ull;
    transport.staging = trial.dispatch_staging;
    transport.receive = trial.dispatch_receive;
    transport.count = &trial.dispatch_flag;
    transport.group_error = &trial.group_error;
    StoreDispatchWave dispatch{&trial.expected, &trial.sent, &trial.completed, trial.destinations, trial.source_info,
                                &trial.dispatch_ready, &trial.return_rows};
    StoreDispatchInput input{trial.routes, trial.weights, reinterpret_cast<const uint8_t*>(trial.tokens),
                             nullptr, nullptr, tokens, false};
    StoreReceiveOutput received{};
    received.data = reinterpret_cast<uint8_t*>(trial.received);
    received.expert_counts = trial.expert_counts;
    StoreDispatchReference dispatch_ref{};
    dispatch_ref.data = reinterpret_cast<const uint8_t*>(trial.tokens);
    dispatch_ref.rank_counts = &trial.rank_reference;
    dispatch_ref.expert_counts = trial.expert_reference;
    dispatch_ref.experts = trial.routes;
    dispatch_ref.seen = trial.seen;
    auto result = launchStoreDispatch<int32_t, float, NCCL_EP_LAYOUT_EXPERT_MAJOR, NCCL_EP_DISP_QUANT_NONE,
                                      ncclFloat32, kSmokeWidth, kSmokeTopK, false, CtaExecution>(
        transport, dispatch, input, received, dispatch_ref, 0, 1, 1, kSmokeThreads, nullptr);
    if (result != cudaSuccess) {
        return result;
    }
    constexpr int kComputeBlocks = (kSmokeExperts * kSmokeCapacity * kSmokeWidth +
                                     kSmokeThreads - 1) / kSmokeThreads;
    computeSmokeExperts<<<kComputeBlocks, kSmokeThreads>>>(&trial);
    result = cudaGetLastError();
    if (result != cudaSuccess) {
        return result;
    }
    StoreReturnBuffers buffers{};
    buffers.receive = trial.return_receive;
    buffers.flags = &trial.return_flag;
    buffers.combine_tma = tiled;
    StoreReturnWave wave{&trial.return_arrived, &trial.return_ready};
    StoreReturnInput returned{reinterpret_cast<const uint8_t*>(trial.returned), nullptr};
    StoreCombineInput combine{trial.routes, trial.weights, nullptr, tokens, warps_per_token};
    result = launchStoreReturnCombine<ncclFloat32, NCCL_EP_COMB_QUANT_NONE, kSmokeWidth,
                                      NCCL_EP_LAYOUT_EXPERT_MAJOR, int32_t, float, kSmokeTopK, true, CtaExecution>(
        transport, dispatch, buffers, wave, returned, combine, reinterpret_cast<uint8_t*>(trial.combined),
        trial.reference, tiled ? &trial.observed_tma : nullptr, 0.f, 0.f, 1, 1, kSmokeThreads, nullptr);
    if (result != cudaSuccess) {
        return result;
    }
    result = cudaDeviceSynchronize();
    if (result != cudaSuccess) {
        return result;
    }
    const unsigned expected_paths = tiled ? kQualificationReturnTma | kQualificationCombineTma : 0;
    if (trial.group_error != 0 || trial.observed_tma != expected_paths) {
        return cudaErrorUnknown;
    }
    trial.milestones = kStoreDispatchSubmitted | kStoreRecvFinished | kStoreReturnSubmitted | kStoreCombineFinished |
                       kStoreInputsReleased;
    StoreWaveLifetime lifetime{&trial.oldest, &trial.active, &trial.milestones};
    StoreWaveRetirement retirement{&trial.acknowledgment, 0, 1};
    retireStoreRound<<<1, kSmokeThreads>>>(
        transport, dispatch, wave, lifetime, sequence, retirement, false, &trial.retire_result);
    result = cudaGetLastError();
    if (result == cudaSuccess) {
        result = cudaDeviceSynchronize();
    }
    if (result != cudaSuccess) {
        return result;
    }
    if (trial.retire_result != static_cast<int>(StoreDispatchStatus::Success) || trial.oldest != sequence + 1) {
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}
#endif

} // namespace qualification
} // namespace ll
} // namespace device_api
} // namespace nccl_ep

#ifdef NCCL_EP_QUALIFICATION_MAIN
namespace {

constexpr int kPublicWidth = 256; // Complete FP32 tiles for LSA Dispatch and Lamport Combine.
constexpr int kPublicThreads = 128;
constexpr int kPublicRanks = 2;
constexpr int kPublicTile = 32;
constexpr int kPublicTokens = kPublicTile + 1;

void checkPublic(bool condition, int rank, const char* step) {
    if (!condition) {
        std::fprintf(stderr, "LL public round trip rank %d failed at %s\n", rank, step);
        std::abort();
    }
}

void recoverPublicStore(ncclEpGroup_t group, int rank, cudaStream_t stream) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    ncclResult_t recovered;
    do {
        recovered = ncclEpMaskClean(group, stream);
    } while (recovered == ncclInProgress && std::chrono::steady_clock::now() < deadline);
    int error = 0;
    checkPublic(recovered == ncclSuccess &&
                    ncclEpGetAsyncError(group, &error) == ncclSuccess && error == 0,
                rank, "recover all prepared descriptors and clear the device error");
}

template <bool Open>
__global__ void publicStoreRecoveryGate(unsigned* gate, unsigned* started) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> released(*gate);
    unsigned waiting = 0;
    if constexpr (Open) {
        released.compare_exchange_strong(waiting, 1, cuda::memory_order_release, cuda::memory_order_relaxed);
    } else {
        constexpr uint64_t kWatchdogCycles = 20000000000ull;
        const uint64_t start = clock64();
        cuda::atomic_ref<unsigned, cuda::thread_scope_system>(*started).store(1, cuda::memory_order_release);
        while (released.load(cuda::memory_order_acquire) == 0 && clock64() - start < kWatchdogCycles) {
            __nanosleep(1000);
        }
        released.compare_exchange_strong(waiting, 2, cuda::memory_order_release, cuda::memory_order_relaxed);
    }
}

void recoverPublicStoreWithPendingStream(ncclEpGroup_t group, int rank, cudaStream_t stream) {
    cudaStream_t unrelated{};
    unsigned* gate = nullptr;
    unsigned* started = nullptr;
    unsigned* device_started = nullptr;
    cudaFuncAttributes attributes{};
    checkPublic(cudaFuncGetAttributes(&attributes, publicStoreRecoveryGate<false>) == cudaSuccess &&
                    cudaFuncGetAttributes(&attributes, publicStoreRecoveryGate<true>) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&unrelated, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaHostAlloc(&started, sizeof(*started), cudaHostAllocMapped) == cudaSuccess &&
                    cudaHostGetDevicePointer(&device_started, started, 0) == cudaSuccess &&
                    cudaMalloc(&gate, sizeof(*gate)) == cudaSuccess &&
                    cudaMemsetAsync(gate, 0, sizeof(*gate), stream) == cudaSuccess &&
                    cudaStreamSynchronize(stream) == cudaSuccess,
                rank, "create unrelated stream");
    *started = 0;
    publicStoreRecoveryGate<false><<<1, 1, 0, unrelated>>>(gate, device_started);
    checkPublic(cudaGetLastError() == cudaSuccess, rank, "hold unrelated stream until recovery");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (__atomic_load_n(started, __ATOMIC_ACQUIRE) == 0) {
        checkPublic(std::chrono::steady_clock::now() < deadline, rank, "start the unrelated stream holder");
        std::this_thread::yield();
    }
    recoverPublicStore(group, rank, stream);
    publicStoreRecoveryGate<true><<<1, 1, 0, stream>>>(gate, nullptr);
    unsigned released = 0;
    checkPublic(cudaGetLastError() == cudaSuccess &&
                    cudaMemcpyAsync(&released, gate, sizeof(released), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                    cudaStreamSynchronize(stream) == cudaSuccess && released == 1,
                rank, "recover independently of unrelated work");
    checkPublic(cudaStreamSynchronize(unrelated) == cudaSuccess &&
                    cudaFreeHost(started) == cudaSuccess &&
                    cudaFree(gate) == cudaSuccess &&
                    cudaStreamDestroy(unrelated) == cudaSuccess, rank, "release unrelated stream");
}

template <ncclEpDevOperation_t Operation, bool NvlinkOnly, int kWidth>
__global__ void publicStoreOperation(const ncclEpDevHandle_t* descriptor, ncclResult_t* status) {
    ncclResult_t result;
    unsigned reporter = 0;
    if constexpr (Operation == NCCL_EP_DEV_DISPATCH) {
        result = ncclEpDevDispatch<kWidth, 1, int32_t, NvlinkOnly>(descriptor, nullptr, nullptr);
    } else if constexpr (Operation == NCCL_EP_DEV_RECV) {
        result = ncclEpDevRecv<kWidth, 1, int32_t, false>(descriptor, nullptr);
    } else if constexpr (Operation == NCCL_EP_DEV_RETURN) {
        result = ncclEpDevReturn<kWidth, 1, int32_t>(descriptor, nullptr);
    } else if constexpr (Operation == NCCL_EP_DEV_COMBINE && kWidth > kPublicWidth) {
        // A complete BF16 row uses the channel pipeline, with a TMA producer and decoder.
        result = ncclEpDevCombine<kWidth, 1, int32_t>(descriptor, nullptr);
    } else if constexpr (Operation == NCCL_EP_DEV_COMBINE) {
        constexpr unsigned first = nccl_ep::device_api::kThreadsPerWarp;
        if (threadIdx.x < first || threadIdx.x >= 2 * first) {
            return;
        }
        const auto copy = *descriptor;
        result = ncclEpDevCombine<kWidth, 1, int32_t, nccl_ep::warp_group<1, 1, 15>>(&copy, nullptr);
        reporter = first;
    } else {
        result = ncclEpDevReleaseMetadata(descriptor);
    }
    if (threadIdx.x == reporter) {
        *status = result;
    }
}

__device__ void waitPublicStoreRecvGate(const ncclEpDevHandle_t* descriptor, unsigned* recv_gate, ncclResult_t* status) {
    if (threadIdx.x == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> gate(*recv_gate);
        const uint64_t start = clock64();
        while (gate.load(cuda::memory_order_acquire) == 0) {
            if (clock64() - start >= descriptor->timeout_cycles) {
                atomicCAS(reinterpret_cast<int*>(status), ncclSuccess, ncclInternalError);
                break;
            }
        }
    }
    __syncwarp();
}

__global__ void publicStoreRecvAndReturnTile(
    const ncclEpDevHandle_t* descriptor, int source_or_expert, unsigned* recv_gate, ncclResult_t* status) {
    const bool gated = recv_gate != nullptr;
    const unsigned recv_workers = gated ? kPublicRanks : 1;
    ncclResult_t result;
    if (blockIdx.x < recv_workers) {
        if (gated) {
            if (threadIdx.x >= nccl_ep::device_api::kThreadsPerWarp) {
                return;
            }
            // One Recv warp per source. On the receiving rank for source 0,
            // hold worker 1 so Recv cannot finish before tile 0 returns.
            if (blockIdx.x == 1 && source_or_expert == 0) {
                waitPublicStoreRecvGate(descriptor, recv_gate, status);
            }
            result = ncclEpDevRecv<kPublicWidth, 1, int32_t, false, nccl_ep::warp_group<0, 1, 15>>(
                descriptor, nullptr, ncclEpDevWorker_t{static_cast<int>(blockIdx.x)});
        } else {
            result = ncclEpDevRecv<kPublicWidth, 1, int32_t, false>(descriptor, nullptr);
        }
    } else {
        result = ncclEpDevReturn<kPublicWidth, 1, int32_t>(descriptor, source_or_expert, 0);
        if (gated && threadIdx.x == 0) {
            if (result == ncclSuccess) {
                ncclEpDevRecvView_t view{};
                const auto ready = ncclEpDevTryRecv(descriptor, source_or_expert, 0, &view);
                if (ready != ncclSuccess || view.valid_rows != kPublicTile ||
                    view.row_base != source_or_expert * kPublicTokens) {
                    atomicCAS(reinterpret_cast<int*>(status), ncclSuccess, ncclInternalError);
                }
            }
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> gate(*recv_gate);
            gate.store(1, cuda::memory_order_release);
        }
        if (result == ncclSuccess) {
            result = ncclEpDevReturn<kPublicWidth, 1, int32_t>(descriptor, source_or_expert, 1);
        }
    }
    if (threadIdx.x == 0 && result != ncclSuccess) {
        atomicCAS(reinterpret_cast<int*>(status), ncclSuccess, result);
    }
}

__global__ void publicStoreRecvOneWarp(const ncclEpDevHandle_t* descriptor, ncclResult_t* status) {
    using Group = nccl_ep::warp_group<0, 1, 15>;
    if (threadIdx.x < nccl_ep::device_api::kThreadsPerWarp) {
        const auto result = ncclEpDevRecv<kPublicWidth, 1, int32_t, false, Group>(descriptor, nullptr);
        if (threadIdx.x == 0) {
            *status = result;
        }
    }
}

__global__ void publicStoreWaitForReadyTile(
    const ncclEpDevHandle_t* descriptor, int source, ncclResult_t* status) {
    ncclEpDevRecvView_t view{};
    const uint64_t start = clock64();
    ncclResult_t result;
    do {
        result = ncclEpDevTryRecv(descriptor, source, 0, &view);
    } while (result == ncclInProgress && clock64() - start < descriptor->timeout_cycles);
    if (result == ncclSuccess &&
        (view.valid_rows != kPublicTile || view.row_base != source * kPublicTokens ||
         ncclEpDevTryRecv(descriptor, 1 - source, 0, &view) != ncclInProgress)) {
        result = ncclInternalError;
    }
    *status = result;
}

__global__ void publicStoreProbeGroup(
    const ncclEpDevHandle_t* descriptor, int block, int first_row, unsigned slot, bool tiled, ncclResult_t* status) {
    ncclEpDevRecvView_t view{};
    if (!tiled && ncclEpDevTryRecv(descriptor, block, 0, &view) != ncclInvalidUsage) {
        *status = ncclInternalError;
        return;
    }
    const auto result = ncclEpDevTryRecv(descriptor, block, &view);
    if (result == ncclSuccess &&
        (view.valid_rows != kPublicTokens || view.row_base != first_row || view.wave_slot != slot)) {
        *status = ncclInternalError;
        return;
    }
    *status = result;
}

__global__ void publicStoreProbeTile(
    const ncclEpDevHandle_t* descriptor, int block, int first_row, int valid_rows, ncclResult_t* status) {
    ncclEpDevRecvView_t view{};
    *status = ncclEpDevTryRecv(descriptor, block, 1, &view);
    if (*status == ncclSuccess && (view.valid_rows != valid_rows || view.row_base != first_row + kPublicTile)) {
        *status = ncclInternalError;
    }
}

__global__ void publicStorePartialReturn(
    const ncclEpDevHandle_t* descriptor, int block, int sequence, bool rank_major, bool tiled, ncclResult_t* status) {
    ncclResult_t result;
    if (sequence == 1 && rank_major) {
        // Include a padded slot from the rank that sent no rows.
        __shared__ int slots[kPublicTokens + 1];
        if (threadIdx.x < kPublicTokens) {
            slots[threadIdx.x] = block * kPublicTokens + kPublicTokens - 1 - threadIdx.x;
        }
        if (threadIdx.x == 0) {
            slots[kPublicTokens] = (1 - block) * kPublicTokens;
        }
        __syncthreads();
        if (threadIdx.x >= nccl_ep::device_api::kThreadsPerWarp) {
            return;
        }
        result = ncclEpDevReturn<kPublicWidth, 1, int32_t, nccl_ep::warp_group<0, 1, 15>>(
            descriptor, slots, kPublicTokens + 1);
    } else if (sequence == 2 && tiled) {
        result = ncclEpDevReturn<kPublicWidth, 1, int32_t>(descriptor, block, 1);
        if (result == ncclSuccess) {
            result = ncclEpDevReturn<kPublicWidth, 1, int32_t>(descriptor, block, 0);
        }
    } else {
        result = ncclEpDevReturn<kPublicWidth, 1, int32_t>(descriptor, block, ncclEpDevWorker_t{0});
    }
    if (threadIdx.x == 0) {
        *status = result;
    }
}

struct PublicWindow {
    void* base = nullptr;
    ncclWindow_t window = nullptr;
    size_t bytes = 0;
};

#ifndef NCCL_EP_QUALIFICATION_MPI
bool generalCftDispatch() {
    const auto* lsa = std::getenv("NCCL_EP_LL_CFT_LSA");
    const auto* dispatch = std::getenv("NCCL_EP_DISPATCH_LSA");
    return (lsa != nullptr && std::strcmp(lsa, "0") == 0) ||
           (dispatch != nullptr && std::strcmp(dispatch, "universal") == 0);
}

// Smallest counted reduction. Every token visits both ranks, so each
// indexed view must resolve a split self row and an interleaved peer row.
constexpr int kCountedWidth = 1024;
constexpr int kCountedRows = 2;
constexpr int kCountedTopK = 2;
constexpr int kCountedScaleBytes = kCountedWidth / 32;
struct CountedTestData {
    uint64_t mask;
    int64_t routes[kCountedRows][kCountedTopK];
    float weights[kCountedRows][kCountedTopK];
    int32_t ids[kPublicRanks][kCountedRows][kCountedTopK];
    float received[kPublicRanks][kCountedRows][kCountedTopK];
    alignas(16) uint8_t scales[kCountedRows][kCountedScaleBytes];
    alignas(16) uint8_t received_scales[kPublicRanks][kCountedRows][kCountedScaleBytes];
    ncclResult_t status;
};

__device__ int countedValue(int source, int round, int row, int column) {
    return 1 + 24 * source + 8 * round + 4 * row + column % 4;
}

__host__ __device__ constexpr float countedWeight(int source, int row, int route) {
    return float(1 + (source * kCountedRows + row) * kCountedTopK + route);
}

// FWD copies opaque token and scale rows. Vary every scale byte across rounds.
__device__ uint8_t countedScaleByte(int source, int round, int row, int column) {
    return static_cast<uint8_t>(101 * source + 67 * round + 37 * row + column);
}

__global__ void publicCountedCftRound(
    const ncclEpDevHandle_t* handle, int rank, bool indexed, bool general, bool forward, int round,
    nv_bfloat16* input, nv_bfloat16* returned, const nv_bfloat16* output, CountedTestData* data) {
    for (int i = threadIdx.x; i < kCountedRows * kCountedWidth; i += blockDim.x) {
        const auto value = countedValue(rank, round, i / kCountedWidth, i % kCountedWidth);
        if (forward) {
            reinterpret_cast<uint8_t*>(input)[i] = static_cast<uint8_t>(value);
        } else {
            input[i] = nv_bfloat16(float(value));
        }
    }
    if (forward && threadIdx.x < kCountedScaleBytes) {
        for (int row = 0; row < kCountedRows; ++row) {
            data->scales[row][threadIdx.x] = countedScaleByte(rank, round, row, threadIdx.x);
        }
    }
    // Reuse the same physical banks with full, sparse and empty masks.
    const bool masked = round == 1 || round == 2;
    const unsigned enabled = general || !masked ? 3u : round == 1 ? 2u : 0u;
    if (threadIdx.x == 0) {
        data->mask = enabled;
    }
    nccl_ep::fence_proxy_async_global();
    __syncthreads();
    auto result = ncclEpDevDispatch<kCountedWidth, kCountedTopK, int64_t, true>(
        handle, masked ? &data->mask : nullptr, nullptr);
    if (general && masked) {
        if (result != ncclInvalidUsage) {
            if (threadIdx.x == 0) {
                data->status = ncclInternalError;
            }
            return;
        }
        result = ncclEpDevDispatch<kCountedWidth, kCountedTopK, int64_t, true>(handle, nullptr, nullptr);
    }
    if (result != ncclSuccess) {
        if (threadIdx.x == 0) {
            data->status = result;
        }
        return;
    }
    // Combine must use Dispatch's snapshot after the caller reuses the input.
    if (threadIdx.x == 0) {
        data->mask = ~uint64_t{enabled};
    }
    __syncthreads();
    result = ncclEpDevRecv<kCountedWidth, kCountedTopK, int64_t, true>(handle, nullptr);
    if (result == ncclSuccess) {
        bool valid = true;
        const int rows = (enabled & (1u << rank)) != 0 ? kCountedRows : 0;
        const uint8_t* saved[kPublicRanks][kCountedRows]{};
        const size_t token_bytes = forward ? kCountedWidth : kCountedWidth * sizeof(nv_bfloat16);
        for (int source = 0; source < kPublicRanks; ++source) {
            ncclEpDevRecvView_t view{};
            if (ncclEpDevTryRecv(handle, source, &view) != ncclSuccess || view.valid_rows != rows ||
                view.row_base != source * kCountedRows || view.wave_slot != 0 || view.rows == nullptr ||
                (view.sources != nullptr) != indexed) {
                valid = false;
                continue;
            }
            unsigned seen = 0;
            for (int row = 0; row < rows; ++row) {
                const uint8_t* token;
                if (indexed) {
                    const auto ref = static_cast<const ncclEpDevRecvRef_t*>(view.rows)[row];
                    if (int(ref.source) != source || int(ref.slot) != row || view.sources[source].base == nullptr) {
                        valid = false;
                        continue;
                    }
                    const auto& src = view.sources[source];
                    token = static_cast<const uint8_t*>(src.base) + src.offset + ref.slot * src.stride;
                } else {
                    token = static_cast<const uint8_t*>(view.rows) + row * token_bytes;
                }
                saved[source][row] = token;
                // Arrival order can vary. The first column encodes the original row.
                const auto read = [&](int col) {
                    return forward ? float(token[col]) : float(reinterpret_cast<const nv_bfloat16*>(token)[col]);
                };
                const int id = read(0) == countedValue(source, round, 0, 0) ? 0 : 1;
                if (forward && threadIdx.x < kCountedScaleBytes) {
                    const auto* scales = indexed ? token + token_bytes : data->received_scales[source][row];
                    valid &= scales[threadIdx.x] == countedScaleByte(source, round, id, threadIdx.x);
                }
                seen |= 1u << id;
                if (threadIdx.x < kCountedTopK) {
                    const int slot = round == 3 ? 1 - rank : rank;
                    const int expected = int(threadIdx.x) == slot ? rank : -1;
                    valid &= data->ids[source][row][threadIdx.x] == expected;
                    valid &= data->received[source][row][threadIdx.x] == countedWeight(source, id, threadIdx.x);
                }
                for (int col = threadIdx.x; col < kCountedWidth; col += blockDim.x) {
                    const float value = read(col);
                    valid &= value == countedValue(source, round, id, col);
                    returned[(view.row_base + row) * kCountedWidth + col] = nv_bfloat16(value + rank);
                }
            }
            valid &= seen == (1u << rows) - 1;
        }
        nccl_ep::fence_proxy_async_global();
        result = __syncthreads_and(valid) ?
            ncclEpDevReturn<kCountedWidth, kCountedTopK, int64_t>(handle, nullptr) : ncclInternalError;
        if (result == ncclSuccess) {
            result = ncclEpDevCombine<kCountedWidth, kCountedTopK, int64_t>(handle, nullptr);
        }
        if (result == ncclSuccess) {
            result = ncclEpDevReleaseStaging(handle);
        }
        if (result == ncclSuccess) {
            // Indexed references remain readable through staging release.
            if (indexed && rows != 0 && threadIdx.x < kPublicRanks * kCountedRows) {
                const int source = threadIdx.x / kCountedRows;
                const int row = threadIdx.x % kCountedRows;
                const volatile uint8_t* token = saved[source][row];
                const float expected = float(returned[threadIdx.x * kCountedWidth]) - rank;
                if (forward) {
                    valid &= token[0] == expected;
                } else {
                    const auto bits = *reinterpret_cast<const volatile uint16_t*>(token);
                    valid &= bits == __bfloat16_as_ushort(nv_bfloat16(expected));
                }
            }
            for (int i = threadIdx.x; i < kCountedRows * kCountedWidth; i += blockDim.x) {
                const int value = countedValue(rank, round, i / kCountedWidth, i % kCountedWidth);
                valid &= float(output[i]) == __popc(enabled) * value + int(enabled >> 1);
            }
            result = __syncthreads_and(valid) ? ncclEpDevReleaseMetadata(handle) : ncclInternalError;
        }
    }
    if (threadIdx.x == 0) {
        data->status = result;
    }
}

void runPublicCountedCftRank(ncclComm_t comm, int rank, bool direct) {
    cudaStream_t stream{};
    checkPublic(cudaSetDevice(rank) == cudaSuccess && cudaStreamCreate(&stream) == cudaSuccess, rank, "set device");
    ncclEpGroupConfig_t cfg = NCCL_EP_GROUP_CONFIG_INIT;
    cfg.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    cfg.num_experts = kPublicRanks;
    cfg.num_topk = kCountedTopK;
    cfg.max_dispatch_tokens_per_rank = kCountedRows;
    // Retain descriptors for several routing and scale formats at once.
    cfg.rdma_buffer_size = 1UL << 20;
    cfg.max_token_bytes = kCountedWidth * sizeof(nv_bfloat16);
    cfg.zero_copy = direct ? NCCL_EP_ZERO_COPY_ON : NCCL_EP_ZERO_COPY_OFF;
    cfg.timeout_ns = 1000000000;
    ncclEpGroup_t group{};
    checkPublic(ncclEpCreateGroup(&group, comm, &cfg) == ncclSuccess, rank, "create counted CFT group");
    const size_t bytes = kCountedRows * cfg.max_token_bytes;
    PublicWindow windows[]{{nullptr, nullptr, bytes}, {nullptr, nullptr, kPublicRanks * bytes},
                           {nullptr, nullptr, kPublicRanks * bytes}, {nullptr, nullptr, bytes}};
    for (auto& w : windows) {
        int flags = NCCL_WIN_COLL_SYMMETRIC;
#if CUDA_VERSION >= 13030 && defined(NCCL_WIN_CFT_COUNTED)
        if (direct && &w == &windows[1]) {
            flags |= NCCL_WIN_CFT_COUNTED;
        }
#endif
        checkPublic(ncclMemAlloc(&w.base, w.bytes) == ncclSuccess &&
                    ncclCommWindowRegister(comm, w.base, w.bytes, &w.window, flags) == ncclSuccess,
                    rank, "register counted CFT window");
    }
    CountedTestData initial{};
    for (int row = 0; row < kCountedRows; ++row) {
        for (int k = 0; k < kCountedTopK; ++k) {
            initial.routes[row][k] = k;
            initial.weights[row][k] = countedWeight(rank, row, k);
        }
    }
    CountedTestData* data = nullptr;
    checkPublic(cudaMalloc(&data, sizeof(*data)) == cudaSuccess &&
                cudaMemcpyAsync(data, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                rank, "initialize counted CFT routing");
    size_t shape[]{kPublicRanks, kCountedRows, kCountedTopK};
    auto tensor = [&](void* ptr, ncclDataType_t type, int dims) {
        ncclEpTensor_t t = NCCL_EP_TENSOR_INIT;
        t.data = ptr;
        t.datatype = type;
        t.ndim = dims;
        t.sizes = shape + 3 - dims;
        return t;
    };
    auto routes = tensor(data->routes, ncclInt64, 2);
    auto weights = tensor(data->weights, ncclFloat32, 2);
    auto ids = tensor(data->ids, ncclInt32, 3);
    auto received = tensor(data->received, ncclFloat32, 3);
    ncclEpHandle_t parent{};
    checkPublic(ncclEpCreateHandle(&parent, group, NCCL_EP_LAYOUT_RANK_MAJOR, &routes, nullptr, nullptr, stream) ==
                ncclSuccess, rank, "create counted CFT parent");
    ncclEpDevHandleConfig_t config = NCCL_EP_DEV_HANDLE_CONFIG_INIT;
    config.hidden = kCountedWidth;
    config.threads_per_cta = kPublicThreads;
    config.recv_tile_tokens = kPublicTile;
    config.recv_topk_idx_type = NCCL_EP_EXPERT_ID_GLOBAL;
    config.topk_weights = &weights;
    config.recv_topk_idx = &ids;
    config.recv_topk_weights = &received;
    config.dispatch_in_window = windows[0].window;
    config.dispatch_in_window_bytes = windows[0].bytes;
    config.recv_out_window = windows[1].window;
    config.recv_out_window_bytes = windows[1].bytes;
    config.return_in_window = windows[2].window;
    config.return_in_window_bytes = windows[2].bytes;
    config.combine_out_window = windows[3].window;
    config.combine_out_window_bytes = windows[3].bytes;
    const bool general = generalCftDispatch();
    auto prepare = [&](ncclEpDevRecvOutPolicy_t policy, ncclEpDevHandleInfo_t& info) {
        config.recv_out_policy = policy;
        const ncclEpDevHandle_t* handle = nullptr;
        checkPublic(ncclEpPrepareDevHandle(&handle, parent, &config, stream) == ncclSuccess &&
                    ncclEpGetDevHandleInfo(parent, handle, &info) == ncclSuccess &&
                    info.combine_algo == NCCL_EP_DEV_COMBINE_ALGO_CFT_RM && info.dispatch_zero_copy == direct &&
                    info.recv_out_policy == config.recv_out_policy && info.routing_index_bytes == sizeof(int64_t) &&
                    (general ? info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT :
                     info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA ||
                     (direct && info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT)),
                    rank, "check counted CFT plan");
        if (rank == 0) {
            std::printf("CFT_RM checked round trip: dispatch=%s direct=%d indexed=%d lamport_header=%u\n",
                        general ? "GENERAL_CFT" :
                        info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT ? "CFT_LSA_COMPACT" : "CFT_LSA",
                        direct, policy == NCCL_EP_DEV_RECV_OUT_INDEXED, info.dispatch_lamport_header);
        }
        return handle;
    };
    const auto run = [&](const ncclEpDevHandle_t* handle, const ncclEpDevHandleInfo_t& info, int round) {
        const bool indexed = info.recv_out_policy == NCCL_EP_DEV_RECV_OUT_INDEXED;
        publicCountedCftRound<<<1, info.threads_per_cta, info.shared_memory_bytes, stream>>>(
            handle, rank, indexed, general, info.dispatch_quant == NCCL_EP_DISP_QUANT_FWD, round,
            static_cast<nv_bfloat16*>(windows[0].base),
            static_cast<nv_bfloat16*>(windows[2].base), static_cast<const nv_bfloat16*>(windows[3].base), data);
        ncclResult_t status = ncclInternalError;
        int error = 0;
        checkPublic(cudaGetLastError() == cudaSuccess &&
                    cudaMemcpyAsync(&status, &data->status, sizeof(status), cudaMemcpyDeviceToHost, stream) ==
                        cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess &&
                    status == ncclSuccess && ncclEpGetAsyncError(group, &error) == ncclSuccess && error == 0,
                    rank, "verify counted CFT round trip");
    };
    ncclEpDevHandleInfo_t info = NCCL_EP_DEV_HANDLE_INFO_INIT;
    const auto* original = prepare(NCCL_EP_DEV_RECV_OUT_CONTIGUOUS, info);
    for (int round = 0; round < 3; ++round) {
        run(original, info, round);
    }
    if (!direct) {
        ncclEpDevHandleInfo_t indexed_info = NCCL_EP_DEV_HANDLE_INFO_INIT;
        const auto* indexed = prepare(NCCL_EP_DEV_RECV_OUT_INDEXED, indexed_info);
        for (int round = 0; round < 3; ++round) {
            run(indexed, indexed_info, round);
        }
    }
    if (general) {
        config.dispatch_quant = NCCL_EP_DISP_QUANT_FWD;
        config.dispatch_in_datatype = ncclFloat8e4m3;
        for (auto type : {ncclUint8, ncclFloat32}) {
            size_t scales[] = {kPublicRanks, kCountedRows, kCountedScaleBytes / nccl_ep::ncclTypeSize(type)};
            auto input = tensor(data->scales, type, 2);
            input.sizes = scales + 1;
            auto output = tensor(data->received_scales, type, 3);
            output.sizes = scales;
            config.dispatch_in_scales = &input;
            // A valid alignment alone does not establish the scale count.
            config.recv_out_policy = NCCL_EP_DEV_RECV_OUT_CONTIGUOUS;
            config.recv_out_scales = &output;
            scales[2] /= 2;
            const auto* invalid = original;
            checkPublic(ncclEpPrepareDevHandle(&invalid, parent, &config, stream) == ncclInvalidUsage &&
                        invalid == nullptr, rank, "reject wrong forwarded scale count");
            scales[2] *= 2;
            if (rank == 0) {
                std::printf("GENERAL_CFT forwarded E4M3 scales=%s\n", type == ncclUint8 ? "UINT8" : "FP32");
            }
            for (auto policy : {NCCL_EP_DEV_RECV_OUT_CONTIGUOUS, NCCL_EP_DEV_RECV_OUT_INDEXED}) {
                config.recv_out_scales = policy == NCCL_EP_DEV_RECV_OUT_INDEXED ? nullptr : &output;
                ncclEpDevHandleInfo_t forwarded = NCCL_EP_DEV_HANDLE_INFO_INIT;
                const auto* handle = prepare(policy, forwarded);
                checkPublic(forwarded.dispatch_quant == NCCL_EP_DISP_QUANT_FWD &&
                            forwarded.dispatch_in_datatype == ncclFloat8e4m3 && forwarded.scale_datatype == type &&
                            forwarded.scales_per_token == scales[2], rank, "check forwarded E4M3 plan");
                for (int round = 0; round < 3; ++round) {
                    run(handle, forwarded, round);
                }
            }
        }
        config.dispatch_in_scales = nullptr;
        config.recv_out_scales = nullptr;
        config.dispatch_quant = NCCL_EP_DISP_QUANT_NONE;
        config.dispatch_in_datatype = ncclBfloat16;
    }
    // Swap the destinations in the bound buffer after all readers finish.
    for (auto& row : initial.routes) {
        row[0] = 1;
        row[1] = 0;
    }
    checkPublic(cudaMemcpyAsync(data->routes, initial.routes, sizeof(initial.routes), cudaMemcpyHostToDevice, stream) ==
                    cudaSuccess, rank, "change counted routes in place");
    run(original, info, 3);

    checkPublic(ncclEpHandleDestroy(parent) == ncclSuccess && ncclEpGroupDestroy(group) == ncclSuccess,
                rank, "destroy counted CFT group");
    for (const auto& w : windows) {
        checkPublic(ncclCommWindowDeregister(comm, w.window) == ncclSuccess && ncclMemFree(w.base) == ncclSuccess,
                    rank, "free counted CFT window");
    }
    checkPublic(cudaFree(data) == cudaSuccess && cudaStreamDestroy(stream) == cudaSuccess, rank, "free counted CFT data");
}
#endif

// Rank 0 holds an indexed view while rank 1 goes straight to retirement
// and the next Dispatch. Reverse the roles, then exercise two staged peers.
__global__ void indexedStoreReuse(const ncclEpDevHandle_t* handle, int rank, float* input, int tokens,
                                  ncclResult_t* status) {
    using namespace nccl_ep::device_api::ll;
    const int peer = 1 - rank;
    ncclResult_t result = ncclSuccess;
    const char* step = nullptr;
    int round = 0;
    for (; round < 3; ++round) {
        for (int i = threadIdx.x; i < tokens * kPublicWidth; i += blockDim.x) {
            input[i] = static_cast<float>(2 * round + rank);
        }
        __syncthreads();
        step = "Dispatch";
        result = ncclEpDevDispatch<kPublicWidth, 1, int32_t, false>(handle, nullptr, nullptr);
        if (result != ncclSuccess) {
            break;
        }
        step = "Recv";
        result = ncclEpDevRecv<kPublicWidth, 1, int32_t, false>(handle, nullptr);
        if (result != ncclSuccess) {
            break;
        }
        ncclEpDevRecvView_t view{};
        step = "TryRecv";
        result = ncclEpDevTryRecv(handle, peer, &view);
        if (__syncthreads_or(result != ncclSuccess || view.sources == nullptr || view.valid_rows != tokens)) {
            result = ncclInternalError;
            break;
        }
        step = "Return";
        result = ncclEpDevReturn<kPublicWidth, 1, int32_t>(handle, nullptr);
        if (result != ncclSuccess) {
            break;
        }
        step = "Combine";
        result = ncclEpDevCombine<kPublicWidth, 1, int32_t>(handle, nullptr);
        if (result != ncclSuccess) {
            break;
        }
        if (round == rank || round == 2) {
            step = "ReleaseStaging";
            const uint64_t start = clock64();
            do {
                result = ncclEpDevReleaseStaging(handle);
            } while (__syncthreads_and(result == ncclInProgress && clock64() - start < handle->timeout_cycles));
            if (result != ncclSuccess) {
                break;
            }
            step = "indexed view after staging release";
            // A staged peer must retain its references and withhold permission
            // to overwrite the receive bank until metadata release.
            const auto wave = bindStoreWave(*handle, round);
            const unsigned released = kStoreInputsReleased | kStoreRetireAckSent | kStorePeersQuiesced;
            bool valid = (loadStoreWave(wave.lifetime) & released) == 0;
            for (int i = threadIdx.x; i < tokens; i += blockDim.x) {
                const auto ref = static_cast<const ncclEpDevRecvRef_t*>(view.rows)[i];
                if (ref.source != peer || ref.slot >= tokens) {
                    valid = false;
                    continue;
                }
                const auto source = view.sources[ref.source];
                const auto* row = static_cast<const uint8_t*>(source.base) + source.offset + ref.slot * source.stride;
                valid &= *reinterpret_cast<const volatile float*>(row) == static_cast<float>(2 * round + peer);
            }
            if (!__syncthreads_and(valid)) {
                result = ncclInternalError;
                break;
            }
        }
        step = "ReleaseMetadata";
        result = ncclEpDevReleaseMetadata(handle);
        if (result != ncclSuccess) {
            break;
        }
    }
    if (threadIdx.x == 0) {
        if (result != ncclSuccess) {
            printf("Indexed reuse rank %d round %d failed at %s (NCCL result %d)\n", rank, round, step, int(result));
        }
        *status = result;
    }
}

void checkIndexedStoreReuse(ncclEpHandle_t parent, ncclEpDevHandleConfig_t config, PublicWindow* windows,
                             int rank, ncclResult_t* status, cudaStream_t stream) {
    auto indices = *config.recv_topk_idx;
    auto weights = *config.recv_topk_weights;
    --indices.ndim;
    --weights.ndim;
    ++indices.sizes;
    ++weights.sizes;
    config.recv_topk_idx = &indices;
    config.recv_topk_weights = &weights;
    config.recv_out_policy = NCCL_EP_DEV_RECV_OUT_INDEXED;
    config.requested_waves_in_flight = 1;
    config.streaming_return = NCCL_EP_DEV_RETURN_ALLOW_PARTIAL;
    const ncclEpDevHandle_t* indexed = nullptr;
    ncclEpDevHandleInfo_t info = NCCL_EP_DEV_HANDLE_INFO_INIT;
    checkPublic(ncclEpPrepareDevHandle(&indexed, parent, &config, stream) == ncclSuccess &&
                    ncclEpGetDevHandleInfo(parent, indexed, &info) == ncclSuccess &&
                    info.waves_in_flight == 1 && info.recv_out_policy == NCCL_EP_DEV_RECV_OUT_INDEXED &&
                    info.streaming != NCCL_EP_DEV_STREAMING_OFF &&
                    cudaMemsetAsync(windows[2].base, 0, windows[2].bytes, stream) == cudaSuccess,
                rank, "prepare single-slot indexed receive");
    indexedStoreReuse<<<1, kPublicThreads, info.shared_memory_bytes, stream>>>(
        indexed, rank, static_cast<float*>(windows[0].base), info.num_tokens, status);
    ncclResult_t result = ncclInternalError;
    checkPublic(cudaGetLastError() == cudaSuccess &&
                    cudaMemcpyAsync(&result, status, sizeof(result), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                    cudaStreamSynchronize(stream) == cudaSuccess && result == ncclSuccess,
                rank, "hold indexed rows across staging release and reuse the same bank");
}

struct PublicStoreCase {
    bool partial_calls;
    bool tiled;
    ncclEpLayout_t layout;
    bool empty_rank_zero = false;
};

constexpr PublicStoreCase kPublicStoreCases[]{
    {false, false, NCCL_EP_LAYOUT_RANK_MAJOR},
    {true, true, NCCL_EP_LAYOUT_RANK_MAJOR},
    {true, true, NCCL_EP_LAYOUT_EXPERT_MAJOR},
    {false, true, NCCL_EP_LAYOUT_RANK_MAJOR},
    {true, false, NCCL_EP_LAYOUT_RANK_MAJOR},
};

__host__ __device__ constexpr float publicBfloatValue(int source, int sequence, int i, int width = kPublicWidth) {
    // The first column identifies the row exactly, including in BF16.
    return float((source * 3 + sequence) * kPublicTokens + i / width + i % width);
}

// This trial has one share per token. Each worker produces only its own
// rows immediately before Dispatch, without waiting for the other CTAs.
__global__ void publicCftDispatchWorkers(const ncclEpDevHandle_t* descriptor, nv_bfloat16* input,
                                         int rank, unsigned tokens, bool compact, ncclResult_t* status) {
    const unsigned producers = compact ? gridDim.x - 1 : gridDim.x;
    if (blockIdx.x < producers) {
        for (unsigned row = blockIdx.x; row < tokens; row += producers) {
            for (unsigned col = threadIdx.x; col < kPublicWidth; col += blockDim.x) {
                const int i = row * kPublicWidth + col;
                input[i] = nv_bfloat16(publicBfloatValue(rank, 0, i));
            }
        }
        nccl_ep::fence_proxy_async_global();
        __syncthreads();
    }
    const auto result = ncclEpDevDispatch<kPublicWidth, 1, int32_t, true>(
        descriptor, nullptr, nullptr, ncclEpDevWorker_t{static_cast<int>(blockIdx.x)});
    if (threadIdx.x == 0 && result != ncclSuccess) {
        atomicCAS(reinterpret_cast<int*>(status), ncclSuccess, static_cast<int>(result));
    }
}

template <typename Token = float, bool kDirectCft = false, int kWidth = kPublicWidth>
void runPublicStoreRank(ncclComm_t comm, int rank, int device, PublicStoreCase trial, bool enable_mask, bool require_gin,
                        const std::function<void(int)>& release_delayed_sender) {
    constexpr bool kBfloat = std::is_same_v<Token, nv_bfloat16>;
    constexpr bool kHierarchy = kBfloat && !kDirectCft;
    constexpr int kPublicElements = kPublicTokens * kWidth;
    constexpr size_t kPublicBytes = kWidth * sizeof(Token);
    constexpr auto kType = kBfloat ? ncclBfloat16 : ncclFloat32;
    // At one shared capacity rank zero sends zero or one row and rank one sends
    // 33. This straddles both the hierarchical direct/relay boundary and
    // a CFT counted threshold chosen in [1, 32].
    const int rank_zero_tokens = trial.empty_rank_zero ? 0 : (kBfloat ? 1 : kPublicTokens);
    const int tokens = rank == 0 ? rank_zero_tokens : kPublicTokens;
    const auto value = [](int source, int sequence, int i) {
        if constexpr (kBfloat) {
            return publicBfloatValue(source, sequence, i, kWidth);
        }
        return 1000.f * source + 100.f * sequence + i;
    };
    const bool partial_calls = trial.partial_calls;
    const bool tiled = trial.tiled;
    const auto layout = trial.layout;
    checkPublic(cudaSetDevice(device) == cudaSuccess, rank, "set device");
    cudaStream_t stream{};
    checkPublic(cudaStreamCreate(&stream) == cudaSuccess, rank, "create stream");
    ncclEpGroupConfig_t group_config = NCCL_EP_GROUP_CONFIG_INIT;
    group_config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    group_config.num_experts = kPublicRanks;
    group_config.num_topk = 1;
    group_config.max_dispatch_tokens_per_rank = kPublicTokens;
    group_config.max_token_bytes = kPublicBytes;
    // Keep multiple independent descriptors live across capture and recovery.
    group_config.rdma_buffer_size = 16UL << 20;
    group_config.timeout_ns = 1000000000;
    group_config.enable_mask = enable_mask;
    if constexpr (kDirectCft) {
        group_config.zero_copy = NCCL_EP_ZERO_COPY_ON;
    }
    ncclEpGroup_t group{};
    checkPublic(ncclEpCreateGroup(&group, comm, &group_config) == ncclSuccess, rank, "create group");

    const size_t token_bytes = kPublicTokens * kPublicBytes;
    const size_t wave_bytes = kPublicRanks * token_bytes;
    PublicWindow windows[]{{nullptr, nullptr, token_bytes}, {nullptr, nullptr, 2 * wave_bytes},
                           {nullptr, nullptr, 2 * wave_bytes}, {nullptr, nullptr, token_bytes}};
    for (auto& w : windows) {
        checkPublic(ncclMemAlloc(&w.base, w.bytes) == ncclSuccess, rank, "allocate user window");
        int flags = NCCL_WIN_COLL_SYMMETRIC;
#if CUDA_VERSION >= 13030 && defined(NCCL_WIN_CFT_COUNTED)
        if (kDirectCft && &w == &windows[1]) {
            flags |= NCCL_WIN_CFT_COUNTED;
        }
#endif
        checkPublic(ncclCommWindowRegister(comm, w.base, w.bytes, &w.window, flags) == ncclSuccess,
                    rank, "register user window");
    }
    int32_t* routes = nullptr;
    int32_t* rank_counts = nullptr;
    int32_t* recv_indices = nullptr;
    float* weights = nullptr;
    float* recv_weights = nullptr;
    ncclResult_t* device_status = nullptr;
    checkPublic(cudaMalloc(&routes, 2 * kPublicTokens * sizeof(*routes)) == cudaSuccess &&
                cudaMalloc(&weights, kPublicTokens * sizeof(*weights)) == cudaSuccess &&
                cudaMalloc(&recv_indices, 2 * kPublicRanks * kPublicTokens * sizeof(*recv_indices)) == cudaSuccess &&
                cudaMalloc(&recv_weights, 2 * kPublicRanks * kPublicTokens * sizeof(*recv_weights)) == cudaSuccess &&
                cudaMalloc(&device_status, sizeof(*device_status)) == cudaSuccess, rank, "allocate tensors");
    size_t input_dims[]{kPublicTokens, 1};
    size_t route_dims[]{static_cast<size_t>(tokens), 1};
    size_t recv_dims[]{2, kPublicRanks, kPublicTokens, 1};
    size_t count_dims[]{2, 1};
    ncclEpTensor_t topk = NCCL_EP_TENSOR_INIT;
    topk.ndim = 2;
    topk.datatype = ncclInt32;
    topk.data = routes;
    topk.sizes = route_dims;
    ncclEpTensor_t weight = topk;
    weight.sizes = input_dims;
    weight.datatype = ncclFloat32;
    weight.data = weights;
    ncclEpTensor_t indices = topk;
    indices.ndim = 4;
    indices.data = recv_indices;
    indices.sizes = recv_dims;
    ncclEpTensor_t received_weight = indices;
    received_weight.datatype = ncclFloat32;
    received_weight.data = recv_weights;
    ncclEpTensor_t expert_counts = indices;
    expert_counts.ndim = 2;
    expert_counts.sizes = count_dims;
    // On the tiling-only trial each rank sends to itself. Rank 0 withholds
    // Dispatch (including its empty count to rank 1) until rank 1 sees a tile.
    const bool delay_sender = tiled && !partial_calls;
    const int32_t peer = delay_sender ? rank : 1 - rank;
    const bool rank_major = layout == NCCL_EP_LAYOUT_RANK_MAJOR;
    const bool gated_recv = rank_major && partial_calls && tiled;
    unsigned* recv_gate = nullptr;
    if (gated_recv) {
        checkPublic(cudaMalloc(&recv_gate, sizeof(*recv_gate)) == cudaSuccess, rank, "allocate Recv gate");
    }
    int32_t host_routes[kPublicTokens];
    float host_weights[kPublicTokens];
    for (int token = 0; token < kPublicTokens; ++token) {
        host_routes[token] = peer;
        host_weights[token] = 1.f;
    }
    checkPublic(cudaMemcpyAsync(routes, host_routes, sizeof(host_routes), cudaMemcpyHostToDevice, stream) ==
                    cudaSuccess &&
                cudaMemcpyAsync(weights, host_weights, sizeof(host_weights), cudaMemcpyHostToDevice, stream) ==
                    cudaSuccess,
                rank, "initialize routing");
    ncclEpHandle_t parent{};
    checkPublic(ncclEpCreateHandle(&parent, group, layout, &topk, nullptr, nullptr, stream) ==
                ncclSuccess, rank, "create parent");

    ncclEpDevHandleConfig_t config = NCCL_EP_DEV_HANDLE_CONFIG_INIT;
    config.dispatch_in_window = windows[0].window;
    config.dispatch_in_window_bytes = windows[0].bytes;
    config.recv_out_window = windows[1].window;
    config.recv_out_window_bytes = windows[1].bytes;
    config.return_in_window = windows[2].window;
    config.return_in_window_bytes = windows[2].bytes;
    config.combine_out_window = windows[3].window;
    config.combine_out_window_bytes = windows[3].bytes;
    config.topk_weights = &weight;
    size_t rank_count_dims[]{2, kPublicRanks};
    ncclEpTensor_t received_counts = expert_counts;
    if (kDirectCft || trial.empty_rank_zero) {
        checkPublic(cudaMalloc(&rank_counts, 2 * kPublicRanks * sizeof(*rank_counts)) == cudaSuccess,
                    rank, "allocate receive counts");
        received_counts.data = rank_counts;
        received_counts.sizes = rank_count_dims;
        config.recv_rank_token_counts = &received_counts;
        config.recv_topk_idx_type = NCCL_EP_EXPERT_ID_GLOBAL;
    }
    if (rank_major) {
        config.recv_topk_idx = &indices;
        config.recv_topk_weights = &received_weight;
    } else {
        config.recv_expert_token_counts = &expert_counts;
    }
    config.hidden = kWidth;
    config.threads_per_cta = kPublicThreads;
    // Force multiple rows per producer and a different stride for each CFT variant.
    config.dispatch_ctas = kDirectCft ? 3 : 0;
    config.recv_ctas = gated_recv ? kPublicRanks : 0;
    config.return_ctas = 1;
    config.dispatch_in_datatype = kType;
    config.return_in_datatype = kType;
    config.combine_out_datatype = kType;
    config.requested_waves_in_flight = 2;
    config.streaming_return = partial_calls ? NCCL_EP_DEV_RETURN_ALLOW_PARTIAL
                                            : NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY;
    config.recv_tile_tokens = tiled ? kPublicTile : 0;
    if (partial_calls) {
        config.return_in_window = config.recv_out_window;
    }
    const ncclEpDevHandle_t* handle = nullptr;
    auto invalid = config;
    if (rank == 1) {
        invalid.recv_out_window_bytes += 2 * token_bytes;
    }
    checkPublic(ncclEpPrepareDevHandle(&handle, parent, &invalid, stream) == ncclInvalidArgument && handle == nullptr,
                rank, "collective rejection of an undersized registration");
    if (tiled && rank_major) {
        auto mismatched = config;
        mismatched.recv_tile_tokens = rank == 0 ? kPublicTile : 2 * kPublicTile;
        checkPublic(ncclEpPrepareDevHandle(&handle, parent, &mismatched, stream) == ncclInvalidUsage && handle == nullptr,
                    rank, "collective rejection of mismatched receive tiles");
    }
    checkPublic(ncclEpPrepareDevHandle(&handle, parent, &config, stream) == ncclSuccess && handle != nullptr,
                rank, "prepare descriptor");

    ncclEpDevHandleInfo_t info = NCCL_EP_DEV_HANDLE_INFO_INIT;
    checkPublic(ncclEpGetDevHandleInfo(parent, handle, &info) == ncclSuccess, rank, "query prepared handle");
    auto expected_streaming = NCCL_EP_DEV_STREAMING_OFF;
    if (config.streaming_return == NCCL_EP_DEV_RETURN_ALLOW_PARTIAL) {
        expected_streaming = info.has_fabric_peers != 0 ? NCCL_EP_DEV_STREAMING_NET
                                                        : NCCL_EP_DEV_STREAMING_NVLINK;
    }
    const char* mode = std::getenv("NCCL_EP_DISPATCH_LSA");
    auto dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_GENERAL;
    if (kDirectCft) {
        const char* limit = std::getenv("NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS");
        const int threshold = limit == nullptr ? 64 : std::atoi(limit);
        const bool compact = tokens <= threshold;
        const auto* lamport_headers = std::getenv("NCCL_EP_LL_CFT_LAMPORT_HDR");
        const bool poll = lamport_headers != nullptr && std::strcmp(lamport_headers, "1") == 0;
        dispatch_algo = compact ? NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT : NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA;
        checkPublic(info.dispatch_ctas == config.dispatch_ctas && info.dispatch_zero_copy != 0 &&
                    info.dispatch_lamport_header == (compact && poll) &&
                    info.dispatch_dest_split == 1, rank, "verify direct CFT source selection");
    } else if (kHierarchy) {
        dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL;
    } else if (mode != nullptr && std::strcmp(mode, "simt") == 0) {
        dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT;
    } else if (mode != nullptr && std::strcmp(mode, "tma") == 0) {
        dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA;
    }
    const char* combine_mode = std::getenv("NCCL_EP_COMBINE_LSA");
    const bool lamport = combine_mode != nullptr && std::strcmp(combine_mode, "lamport") == 0;
    const auto combine_algo = lamport ? NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT : NCCL_EP_DEV_COMBINE_ALGO_GENERAL;
    checkPublic((!require_gin || info.has_fabric_peers != 0) && info.waves_in_flight == 2 &&
                info.recv_tile_tokens == config.recv_tile_tokens && info.streaming_return == config.streaming_return &&
                info.dispatch_algo == dispatch_algo &&
                info.combine_algo == combine_algo &&
                info.streaming == expected_streaming,
                rank, "query prepared streaming plan");
    if (info.dispatch_zero_copy != 0) {
        invalid = config;
        if (rank == 1) {
            invalid.dispatch_in_window = config.recv_out_window;
        }
        const ncclEpDevHandle_t* rejected = nullptr;
        checkPublic(ncclEpPrepareDevHandle(&rejected, parent, &invalid, stream) == ncclInvalidArgument &&
                        rejected == nullptr,
                    rank, "collective rejection of direct receive aliasing Dispatch input");
    }
    ncclEpDevWarpGroupConfig_t dispatch_geometry{};
    checkPublic(ncclEpQueryDevGeometry(parent, handle, NCCL_EP_DEV_DISPATCH, &dispatch_geometry) == ncclSuccess &&
                    (dispatch_geometry.shared_memory_bytes != 0) == (kHierarchy || kDirectCft ||
                        dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA),
                rank, "query Dispatch scratch");
    ncclEpDevWarpGroupConfig_t geometry{}, returned{};
    checkPublic(ncclEpQueryDevGeometry(parent, handle, NCCL_EP_DEV_RETURN, &returned) == ncclSuccess &&
                ncclEpQueryDevGeometry(parent, handle, NCCL_EP_DEV_COMBINE, &geometry) == ncclSuccess &&
                geometry.threads_per_cta == kPublicThreads &&
                (!lamport || (returned.shared_memory_bytes != 0 && geometry.shared_memory_bytes == 0)) &&
                std::max({geometry.shared_memory_bytes, returned.shared_memory_bytes,
                          dispatch_geometry.shared_memory_bytes}) == info.shared_memory_bytes,
                rank, "query geometry");
    ncclEpDevWarpGroupConfig_t placed{1, 1, 15, kPublicThreads, 1, 0};
    checkPublic(ncclEpQueryDevGeometry(parent, handle, NCCL_EP_DEV_RETURN, &placed) == ncclInvalidArgument &&
                placed.shared_memory_bytes == 1 && placed.barrier_count == 0, rank, "reject undersized placed scratch");
    placed.shared_memory_bytes = 0;
    checkPublic(ncclEpQueryDevGeometry(parent, handle, NCCL_EP_DEV_COMBINE, &placed) == ncclSuccess &&
                placed.num_warps == 1 && placed.barrier_count == 1, rank, "query placed Combine");
    if (kHierarchy) {
        // At top-k one the local header and a single forwarding list
        // determine the shared allocation for both direct and relay ranks.
        constexpr size_t bytes = nccl_ep::ll::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(1) +
                                 sizeof(nccl_ep::ll::HierForwardScratch<1>);
        for (auto op : {NCCL_EP_DEV_DISPATCH, NCCL_EP_DEV_RECV}) {
            ncclEpDevWarpGroupConfig_t full{};
            checkPublic(ncclEpQueryDevGeometry(parent, handle, op, &full) == ncclSuccess &&
                            full.shared_memory_bytes == bytes, rank, "query hierarchical forwarding scratch");
            full.shared_memory_bytes = bytes - 1;
            checkPublic(ncclEpQueryDevGeometry(parent, handle, op, &full) == ncclInvalidArgument &&
                            full.shared_memory_bytes == bytes - 1, rank, "reject undersized forwarding scratch");
        }
        // Only a complete BF16 tile can use channel Return and Combine
        // at a different CTA width from the hierarchical dispatchers.
        constexpr unsigned wider = 2 * kPublicThreads;
        for (auto op : {NCCL_EP_DEV_DISPATCH, NCCL_EP_DEV_RECV, NCCL_EP_DEV_RETURN, NCCL_EP_DEV_COMBINE,
                        NCCL_EP_DEV_RELEASE}) {
            ncclEpDevWarpGroupConfig_t full{0, wider / nccl_ep::device_api::kThreadsPerWarp, 0, wider, 0, 0};
            const auto result = ncclEpQueryDevGeometry(parent, handle, op, &full);
            if (kWidth > kPublicWidth && (op == NCCL_EP_DEV_RETURN || op == NCCL_EP_DEV_COMBINE)) {
                checkPublic(result == ncclSuccess && full.threads_per_cta == wider && full.shared_memory_bytes != 0,
                            rank, "query wider hierarchical channel placement");
                // Exercise both sides of the same exchange with different CTA widths.
                if (rank == 0) {
                    (op == NCCL_EP_DEV_RETURN ? returned : geometry) = full;
                }
            } else {
                checkPublic(result == ncclInvalidArgument && full.threads_per_cta == wider && full.shared_memory_bytes == 0,
                            rank, "reject unplanned CTA width without changing geometry");
            }
        }
        auto indexed = config;
        indexed.recv_out_policy = NCCL_EP_DEV_RECV_OUT_INDEXED;
        const ncclEpDevHandle_t* rejected = nullptr;
        checkPublic(ncclEpPrepareDevHandle(&rejected, parent, &indexed, stream) == ncclInvalidUsage &&
                    rejected == nullptr, rank, "reject indexed forced hierarchical receive");
        auto tiled_recv = config;
        tiled_recv.recv_tile_tokens = 32;
        checkPublic(ncclEpPrepareDevHandle(&rejected, parent, &tiled_recv, stream) == ncclInvalidUsage &&
                    rejected == nullptr, rank, "reject tiled forced hierarchical receive");
    } else if (!kDirectCft && rank_major && !partial_calls && !tiled) {
        checkIndexedStoreReuse(parent, config, windows, rank, device_status, stream);
    }
    // Rebinding the parent must leave this handle on the original buffer.
    topk.data = routes + kPublicTokens;
    checkPublic(cudaMemsetAsync(topk.data, 0xff, sizeof(host_routes), stream) == cudaSuccess &&
                    ncclEpUpdateHandle(parent, &topk, nullptr, stream) == ncclSuccess,
                rank, "rebind parent routing");
    auto check_operation_result = [&](const char* step, ncclResult_t expected) {
        ncclResult_t status = ncclInternalError;
        checkPublic(cudaGetLastError() == cudaSuccess &&
                    cudaMemcpyAsync(&status, device_status, sizeof(status), cudaMemcpyDeviceToHost, stream) ==
                        cudaSuccess &&
                    cudaStreamSynchronize(stream) == cudaSuccess && status == expected, rank, step);
    };
    const auto check_operation = [&](const char* step) { check_operation_result(step, ncclSuccess); };
    const auto dispatch = [&](const ncclEpDevHandle_t* descriptor) {
        if (info.has_fabric_peers == 0) {
            publicStoreOperation<NCCL_EP_DEV_DISPATCH, true, kWidth>
                <<<1, kPublicThreads, dispatch_geometry.shared_memory_bytes, stream>>>(descriptor, device_status);
        } else {
            publicStoreOperation<NCCL_EP_DEV_DISPATCH, false, kWidth>
                <<<1, kPublicThreads, dispatch_geometry.shared_memory_bytes, stream>>>(descriptor, device_status);
        }
    };
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    checkPublic(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                rank, "begin Dispatch capture");
    dispatch(handle);
    checkPublic(cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                    cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0) == cudaSuccess &&
                    cudaGraphDestroy(graph) == cudaSuccess, rank, "capture Dispatch once");
    cudaStream_t probe_stream{};
    ncclResult_t* probe_status = nullptr;
    if (delay_sender && rank == 1) {
        cudaFuncAttributes attributes{};
        checkPublic(cudaFuncGetAttributes(&attributes, publicStoreRecvOneWarp) == cudaSuccess &&
                        cudaFuncGetAttributes(&attributes, publicStoreWaitForReadyTile) == cudaSuccess &&
                        cudaStreamCreateWithFlags(&probe_stream, cudaStreamNonBlocking) == cudaSuccess &&
                        cudaMalloc(&probe_status, sizeof(*probe_status)) == cudaSuccess,
                    rank, "prepare late-source probe");
    }
    bool probe_delayed_sender = delay_sender;
    const auto receive = [&](int sequence, int sender, float expected_weight = 1.f) {
        const int block = rank_major ? sender : 0;
        const int first_row = block * kPublicTokens;
        Token input[kPublicElements];
        const bool fused = kDirectCft && sequence == 0;
        if (fused) {
            checkPublic(cudaMemsetAsync(windows[0].base, 0xbf, sizeof(input), stream) == cudaSuccess,
                        rank, "poison fused Dispatch input");
        } else {
            for (int i = 0; i < kPublicElements; ++i) {
                input[i] = Token(value(rank, sequence, i));
            }
            checkPublic(cudaMemcpyAsync(windows[0].base, input, sizeof(input), cudaMemcpyHostToDevice, stream) ==
                            cudaSuccess, rank, "initialize input");
        }
        const bool probe = probe_delayed_sender;
        probe_delayed_sender = false;
        if (probe && rank == 0) {
            release_delayed_sender(rank);
        }
        if (trial.empty_rank_zero) {
            const int slot = sequence % info.waves_in_flight;
            checkPublic(cudaMemsetAsync(rank_counts + slot * kPublicRanks, 0xff, kPublicRanks * sizeof(*rank_counts),
                                        stream) == cudaSuccess, rank, "poison hierarchical source counts");
        }
        if (kDirectCft) {
            const int slot = sequence % info.waves_in_flight;
            checkPublic(cudaMemsetAsync(recv_indices + slot * kPublicRanks * kPublicTokens, 0x5a,
                                        kPublicRanks * kPublicTokens * sizeof(*recv_indices), stream) == cudaSuccess,
                        rank, "poison receive IDs");
        }
        if (fused) {
            checkPublic(cudaMemsetAsync(device_status, 0, sizeof(*device_status), stream) == cudaSuccess,
                        rank, "clear Dispatch worker status");
            publicCftDispatchWorkers<<<info.dispatch_ctas, kPublicThreads, dispatch_geometry.shared_memory_bytes, stream>>>(
                handle, static_cast<nv_bfloat16*>(windows[0].base), rank, info.num_tokens,
                info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT, device_status);
        } else {
            checkPublic(cudaGraphLaunch(replay, stream) == cudaSuccess, rank, "replay Dispatch");
        }
        check_operation("dispatch");
        if (tiled && sequence == 0) {
            publicStoreProbeTile<<<1, 1, 0, stream>>>(handle, block, first_row, 1, device_status);
            check_operation_result("tile is pending before Recv", ncclInProgress);
        }
        if (probe && rank == 1) {
            publicStoreRecvOneWarp<<<1, kPublicThreads, 0, stream>>>(handle, device_status);
            checkPublic(cudaGetLastError() == cudaSuccess, rank, "launch single-warp Recv");
            publicStoreWaitForReadyTile<<<1, 1, 0, probe_stream>>>(handle, block, probe_status);
            ncclResult_t status = ncclInternalError;
            checkPublic(cudaGetLastError() == cudaSuccess &&
                            cudaMemcpyAsync(&status, probe_status, sizeof(status), cudaMemcpyDeviceToHost,
                                            probe_stream) == cudaSuccess &&
                            cudaStreamSynchronize(probe_stream) == cudaSuccess && status == ncclSuccess,
                        rank, "ready source tile precedes delayed source count");
            release_delayed_sender(rank);
            check_operation("Recv with delayed sender");
        } else if (partial_calls && tiled && sequence == 0) {
            checkPublic(cudaMemsetAsync(device_status, 0, sizeof(*device_status), stream) == cudaSuccess,
                        rank, "clear cooperative status");
            if (gated_recv) {
                checkPublic(cudaMemsetAsync(recv_gate, 0, sizeof(*recv_gate), stream) == cudaSuccess,
                            rank, "close Recv gate");
            }
            int source_or_expert = block;
            void* args[]{&handle, &source_or_expert, &recv_gate, &device_status};
            const unsigned ctas = gated_recv ? kPublicRanks + 1 : 2;
            checkPublic(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(publicStoreRecvAndReturnTile),
                            ctas, kPublicThreads, args, info.shared_memory_bytes, stream) == cudaSuccess,
                        rank, "launch concurrent Recv and tile Return");
            check_operation("concurrent Recv and tile Return");
        } else {
            publicStoreOperation<NCCL_EP_DEV_RECV, false, kWidth>
                <<<1, kPublicThreads, kHierarchy ? dispatch_geometry.shared_memory_bytes : 0, stream>>>(handle, device_status);
            check_operation("recv");
        }
        if (tiled && sequence == 0) {
            publicStoreProbeTile<<<1, 1, 0, stream>>>(handle, block, first_row, 1, device_status);
            check_operation("query completed partial tile");
            if (rank_major) {
                const int empty_source = 1 - sender;
                publicStoreProbeTile<<<1, 1, 0, stream>>>(
                    handle, empty_source, empty_source * kPublicTokens, 0, device_status);
                check_operation("query empty tile");
            }
        }
        const size_t slot_offset = (sequence % info.waves_in_flight) * wave_bytes;
        Token received[kPublicElements]{};
        checkPublic(cudaMemcpy(received, static_cast<uint8_t*>(windows[1].base) + slot_offset + first_row * kPublicBytes,
                               sizeof(received), cudaMemcpyDeviceToHost) == cudaSuccess, rank, "read routed payload");
        // Wire packet order and expert packing can both reorder token rows.
        bool seen[kPublicTokens]{};
        const int peer_tokens = sender == 0 ? rank_zero_tokens : kPublicTokens;
        if (trial.empty_rank_zero) {
            const int slot = sequence % info.waves_in_flight;
            int32_t counts[kPublicRanks];
            checkPublic(cudaMemcpy(counts, rank_counts + slot * kPublicRanks, sizeof(counts),
                                   cudaMemcpyDeviceToHost) == cudaSuccess &&
                            counts[sender] == peer_tokens && counts[rank] == 0,
                        rank, "validate hierarchical source counts including empty ranks");
        }
        if constexpr (kDirectCft) {
            const int slot = sequence % info.waves_in_flight;
            int32_t counts[kPublicRanks], ids[kPublicRanks][kPublicTokens];
            float routing_weights[kPublicRanks][kPublicTokens];
            const size_t offset = slot * kPublicRanks * kPublicTokens;
            checkPublic(cudaMemcpy(counts, rank_counts + slot * kPublicRanks, sizeof(counts),
                                   cudaMemcpyDeviceToHost) == cudaSuccess &&
                        cudaMemcpy(ids, recv_indices + offset, sizeof(ids), cudaMemcpyDeviceToHost) == cudaSuccess &&
                        cudaMemcpy(routing_weights, recv_weights + offset, sizeof(routing_weights),
                                   cudaMemcpyDeviceToHost) == cudaSuccess, rank, "read direct CFT metadata");
            const auto* fill = std::getenv("NCCL_EP_LL_CFT_STALE_FILL");
            const bool check_tail = fill == nullptr || std::strcmp(fill, "0") != 0;
            for (int source = 0; source < kPublicRanks; ++source) {
                const int rows = source == sender ? peer_tokens : 0;
                checkPublic(counts[source] == rows, rank, "validate direct CFT source count");
                for (int row = 0; row < rows; ++row) {
                    checkPublic(ids[source][row] == rank && routing_weights[source][row] == expected_weight,
                                rank, "validate direct CFT routing metadata");
                }
                for (int row = rows; check_tail && row < kPublicTokens; ++row) {
                    checkPublic(ids[source][row] == -1, rank, "validate unused receive IDs");
                }
            }
        }
        for (int row = 0; row < peer_tokens; ++row) {
            const float delta = float(received[row * kWidth]) - value(sender, sequence, 0);
            checkPublic(delta >= 0 && delta < (kBfloat ? peer_tokens : peer_tokens * kWidth),
                        rank, "receive row ID in range");
            const int id = static_cast<int>(delta);
            const int offset = kBfloat ? id * kWidth : id;
            checkPublic(offset % kWidth == 0 &&
                        !seen[offset / kWidth], rank, "validate receive row identity");
            seen[offset / kWidth] = true;
            for (int i = 0; i < kWidth; ++i) {
                checkPublic(float(received[row * kWidth + i]) == float(Token(value(sender, sequence, offset + i))),
                            rank, "validate received payload");
            }
        }
        if (!partial_calls) {
            checkPublic(cudaMemcpyAsync(static_cast<uint8_t*>(windows[2].base) + slot_offset,
                                       static_cast<uint8_t*>(windows[1].base) + slot_offset, wave_bytes,
                                       cudaMemcpyDeviceToDevice, stream) == cudaSuccess, rank, "expert identity");
            if (lamport && sequence == 0) {
                // Every returned row has one reserved sentinel word. A later
                // sequence reuses this bank with ordinary finite data.
                auto* rows = static_cast<uint8_t*>(windows[2].base) + slot_offset + first_row * kPublicBytes;
                checkPublic(cudaMemset2DAsync(rows, kPublicBytes, 0xff, sizeof(float), kPublicTokens, stream) ==
                                cudaSuccess, rank, "write reserved Lamport payload");
            }
        }
    };
    const auto return_and_combine = [&](int sequence, int sender) {
        const int block = rank_major ? sender : 0;
        const int first_row = block * kPublicTokens;
        Token output[kPublicElements]{};
        if (!partial_calls || sequence == 3) {
            publicStoreOperation<NCCL_EP_DEV_RETURN, false, kWidth>
                <<<1, returned.threads_per_cta, std::max(info.shared_memory_bytes, returned.shared_memory_bytes), stream>>>(
                    handle, device_status);
            check_operation("return");
        } else if (!tiled || sequence != 0) {
            publicStorePartialReturn<<<1, kPublicThreads, info.shared_memory_bytes, stream>>>(
                handle, block, sequence, rank_major, tiled, device_status);
            check_operation("fine-grained return");
        }
        publicStoreOperation<NCCL_EP_DEV_COMBINE, false, kWidth>
            <<<1, geometry.threads_per_cta, std::max(info.shared_memory_bytes, geometry.shared_memory_bytes), stream>>>(
                handle, device_status);
        check_operation("combine");
        // A newer wave may already have finished Recv. The oldest stays visible until release.
        publicStoreProbeGroup<<<1, 1, 0, stream>>>(
            handle, block, first_row, sequence % info.waves_in_flight, tiled, device_status);
        check_operation_result("oldest wave readiness after Combine",
                               partial_calls || tiled ? ncclSuccess : ncclInvalidUsage);
        publicStoreOperation<NCCL_EP_DEV_RELEASE, false, kWidth><<<1, kPublicThreads, info.shared_memory_bytes, stream>>>(
            handle, device_status);
        check_operation("release");
        checkPublic(cudaMemcpy(output, windows[3].base, sizeof(output), cudaMemcpyDeviceToHost) == cudaSuccess,
                    rank, "read output");
        for (int i = 0; i < tokens * kWidth; ++i) {
            if (lamport && !partial_calls && sequence == 0 && i % kWidth == 0) {
                checkPublic(std::isnan(float(output[i])), rank, "decode reserved Lamport payload");
            } else {
                checkPublic(float(output[i]) == float(Token(value(rank, sequence, i))), rank, "validate output");
            }
        }
    };
    receive(0, peer);
    receive(1, peer);
    checkPublic(ncclEpHandleDestroy(parent) == ncclInvalidUsage, rank, "reject destroy while waves are open");
    return_and_combine(0, peer);
    receive(2, peer);
    return_and_combine(1, peer);
    return_and_combine(2, peer);
    // Both slots are retired. Replay the same graph with new IDs and weights.
    if (rank_major && !delay_sender && !trial.empty_rank_zero) {
        const auto set_routing = [&](int destination, float weight_value) {
            for (int token = 0; token < kPublicTokens; ++token) {
                host_routes[token] = destination;
                host_weights[token] = weight_value;
            }
            checkPublic(cudaMemcpyAsync(routes, host_routes, sizeof(host_routes), cudaMemcpyHostToDevice, stream) ==
                            cudaSuccess &&
                            cudaMemcpyAsync(weights, host_weights, sizeof(host_weights), cudaMemcpyHostToDevice,
                                            stream) == cudaSuccess, rank, "change routing in place");
        };
        set_routing(rank, 0.5f);
        receive(3, rank, 0.5f);
        float received_weight_value = 0.f;
        checkPublic(cudaMemcpy(&received_weight_value, recv_weights + (kPublicRanks + rank) * kPublicTokens,
                               sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess && received_weight_value == 0.5f,
                    rank, "verify the new weight on the new route");
        return_and_combine(3, rank);
        set_routing(peer, 1.f);
    } else if (partial_calls) {
        receive(3, peer);
        return_and_combine(3, peer);
    }
    if (partial_calls) {
        receive(4, peer);
        return_and_combine(4, peer);
    }

    // A Return issued before Dispatch times out without changing the routing binding.
    publicStoreOperation<NCCL_EP_DEV_RETURN, false, kWidth><<<1, kPublicThreads, info.shared_memory_bytes, stream>>>(
        handle, device_status);
    check_operation_result("timeout waiting for a wave", ncclRemoteError);
    recoverPublicStoreWithPendingStream(group, rank, stream);
    receive(kBfloat ? 0 : 6, peer);
    return_and_combine(kBfloat ? 0 : 6, peer);

    if constexpr (!kDirectCft) {
        // Exercise STORE failure recovery with one actual row on every rank.
        // CFT requires valid routing IDs from the caller.
        if (tokens == 0) {
            route_dims[0] = 1;
        }
        host_routes[0] = kPublicRanks;
        checkPublic(cudaMemcpyAsync(topk.data, host_routes, sizeof(host_routes), cudaMemcpyHostToDevice, stream) ==
                        cudaSuccess && ncclEpUpdateHandle(parent, &topk, nullptr, stream) == ncclSuccess,
                    rank, "install invalid route on the parent");
        const ncclEpDevHandle_t* failing_handle = nullptr;
        checkPublic(ncclEpPrepareDevHandle(&failing_handle, parent, &config, stream) == ncclSuccess,
                    rank, "prepare a handle on the new buffer");
        dispatch(failing_handle);
        check_operation_result("reject out-of-range dispatch route", ncclRemoteError);
        int error = 0;
        checkPublic(ncclEpGetAsyncError(group, &error) == ncclSuccess && error == 1 &&
                        ncclEpHandleDestroy(parent) == ncclRemoteError,
                    rank, "retain the failed wave's workspace");
        recoverPublicStore(group, rank, stream);
    }
    // Direct CFT continues to the next slot. STORE recovery restarts at slot zero.
    constexpr int retry_sequence = kDirectCft ? 1 : (kBfloat ? 0 : 8);
    receive(retry_sequence, peer);
    return_and_combine(retry_sequence, peer);
    checkPublic(cudaGraphExecDestroy(replay) == cudaSuccess, rank, "destroy Dispatch graph");
    checkPublic(ncclEpHandleDestroy(parent) == ncclSuccess && ncclEpGroupDestroy(group) == ncclSuccess,
                rank, "destroy parent and group");
    for (const auto& w : windows) {
        checkPublic(ncclCommWindowDeregister(comm, w.window) == ncclSuccess && ncclMemFree(w.base) == ncclSuccess,
                    rank, "free user windows");
    }
    if (probe_stream != nullptr) {
        checkPublic(cudaFree(probe_status) == cudaSuccess && cudaStreamDestroy(probe_stream) == cudaSuccess,
                    rank, "free late-source probe");
    }
    if (gated_recv) {
        checkPublic(cudaFree(recv_gate) == cudaSuccess, rank, "free Recv gate");
    }
    if (rank_counts != nullptr) {
        checkPublic(cudaFree(rank_counts) == cudaSuccess, rank, "free direct receive counts");
    }
    checkPublic(cudaFree(routes) == cudaSuccess && cudaFree(weights) == cudaSuccess &&
                cudaFree(recv_indices) == cudaSuccess && cudaFree(recv_weights) == cudaSuccess &&
                cudaFree(device_status) == cudaSuccess && cudaStreamDestroy(stream) == cudaSuccess,
                rank, "free local allocations");
}

#ifdef NCCL_EP_QUALIFICATION_MPI
int runPublicStoreMpi(int argc, char** argv, bool enable_mask) {
    MPI_Init(&argc, &argv);
    int rank = -1;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    checkPublic(size == kPublicRanks && cudaSetDevice(0) == cudaSuccess, rank, "two ranks and one local GPU");
    ncclUniqueId id{};
    if (rank == 0) {
        checkPublic(ncclGetUniqueId(&id) == ncclSuccess, rank, "get communicator ID");
    }
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm{};
    checkPublic(ncclCommInitRank(&comm, size, id, rank) == ncclSuccess, rank, "create communicator");
    const auto release_delayed_sender = [](int rank) {
        checkPublic(MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS, rank, "release delayed sender");
    };
    const auto* hierarchy = std::getenv("NCCL_EP_LL_HIER_DISPATCH");
    const bool hierarchical = hierarchy != nullptr && std::strcmp(hierarchy, "1") == 0;
    if (hierarchical) {
        // The empty sender still receives rows, returns them and retires
        // its wave. Exercise both bank parities, reuse and recovery.
        for (bool empty_rank_zero : {false, true}) {
            const PublicStoreCase trial{false, false, NCCL_EP_LAYOUT_RANK_MAJOR, empty_rank_zero};
            runPublicStoreRank<nv_bfloat16>(comm, rank, 0, trial, enable_mask, true, release_delayed_sender);
            runPublicStoreRank<nv_bfloat16, false, 512>(
                comm, rank, 0, trial, enable_mask, true, release_delayed_sender);
        }
    } else {
        for (const auto& trial : kPublicStoreCases) {
            runPublicStoreRank(comm, rank, 0, trial, enable_mask, true, release_delayed_sender);
        }
    }
    checkPublic(ncclCommDestroy(comm) == ncclSuccess, rank, "destroy communicator");
    if (rank == 0) {
        if (hierarchical) {
            std::puts("Two-node GIN hierarchical Dispatch, empty sender, wave reuse and recovery passed");
        } else {
            std::puts("Two-node GIN receive readiness and partial Return passed");
        }
    }
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
#endif

} // namespace

int main(int argc, char** argv) {
    const bool enable_mask = argc == 2 && std::strcmp(argv[1], "--mask") == 0;
    if (argc != 1 && !enable_mask) {
        std::fprintf(stderr, "Usage: %s [--mask]\n", argv[0]);
        return 1;
    }
#ifdef NCCL_EP_QUALIFICATION_MPI
    return runPublicStoreMpi(argc, argv, enable_mask);
#else
    using namespace nccl_ep::device_api::ll::qualification;
#if NCCL_EP_HAS_CUDA_FP4_TYPES
    Nvfp4RoundTrip* fp4 = nullptr;
    checkPublic(cudaMallocManaged(&fp4, sizeof(*fp4)) == cudaSuccess, 0, "allocate NVFP4 round trip");
    constexpr float maxima[]{0.f, 1.e-36f, 1.e-35f, 1.f};
    for (const float maximum : maxima) {
        fp4->passed = false;
        checkNvfp4Row<<<1, 32>>>(fp4, maximum, false);
        checkPublic(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess && fp4->passed,
                    0, "round trip distinct NVFP4 magnitudes");
    }
    // The reciprocal of 2^127 flushes to zero. These two BF16 values must encode as 6 and 3.
    fp4->scale = 0x1p127f;
    fp4->passed = false;
    checkNvfp4Row<<<1, 32>>>(fp4, 0x1.8p-124f, true);
    checkPublic(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess && fp4->passed,
                0, "round trip NVFP4 with a supplied scale");
    checkPublic(cudaFree(fp4) == cudaSuccess, 0, "free NVFP4 round trip");
#endif
    StoreRoundSmoke* trial = nullptr;
    auto result = cudaMallocManaged(reinterpret_cast<void**>(&trial), sizeof(*trial));
    if (result == cudaSuccess) {
        *trial = {};
        for (uint64_t sequence = 0; sequence < 2 && result == cudaSuccess; ++sequence) {
            result = runStoreRoundSmoke(*trial, sequence);
        }
        const auto free_result = cudaFree(trial);
        if (result == cudaSuccess) {
            result = free_result;
        }
    }
    if (result != cudaSuccess) {
        std::fprintf(stderr, "LL device STORE round trip failed (%s)\n", cudaGetErrorString(result));
        return 1;
    }
    std::puts("LL device STORE round trip and same-slot reuse passed");
    int devices = 0;
    checkPublic(cudaGetDeviceCount(&devices) == cudaSuccess, 0, "count devices");
    if (devices < kPublicRanks) {
        std::puts("SKIP LL public round trip: two GPUs required");
        return 77;
    }
    ncclComm_t comms[kPublicRanks]{};
    checkPublic(ncclCommInitAll(comms, kPublicRanks, nullptr) == ncclSuccess, 0, "create communicators");
    const char* fabric = std::getenv("NCCL_EP_LL_CFT");
    const bool direct_cft = fabric != nullptr && std::strcmp(fabric, "1") == 0;
    const auto* combine = std::getenv("NCCL_EP_COMBINE_LSA");
    const bool counted = direct_cft && combine != nullptr && std::strcmp(combine, "cft_counted") == 0;
    if (counted) {
        for (bool direct : {false, true}) {
            if (direct && generalCftDispatch()) {
                continue; // General CFT stages payloads.
            }
            std::thread ranks[kPublicRanks];
            for (int rank = 0; rank < kPublicRanks; ++rank) {
                ranks[rank] = std::thread(runPublicCountedCftRank, comms[rank], rank, direct);
            }
            for (auto& worker : ranks) {
                worker.join();
            }
        }
    }
    for (const auto& trial : kPublicStoreCases) {
        if (counted || (direct_cft && (trial.tiled || trial.partial_calls))) {
            continue;
        }
        std::atomic<bool> ready{false};
        const auto release_delayed_sender = [&](int rank) {
            if (rank == 1) {
                ready.store(true, std::memory_order_release);
                return;
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!ready.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            checkPublic(ready.load(std::memory_order_acquire), rank, "release delayed sender");
        };
        std::thread ranks[kPublicRanks];
        for (int rank = 0; rank < kPublicRanks; ++rank) {
            const auto run = direct_cft ? runPublicStoreRank<nv_bfloat16, true> : runPublicStoreRank<float>;
            ranks[rank] = std::thread(run, comms[rank], rank, rank, trial, enable_mask, false, release_delayed_sender);
        }
        for (auto& rank : ranks) {
            rank.join();
        }
    }
    for (int rank = 0; rank < kPublicRanks; ++rank) {
        checkPublic(ncclCommDestroy(comms[rank]) == ncclSuccess, rank, "destroy communicator");
    }
    if (counted) {
        std::puts("LL public counted CFT round trip, same-slot reuse and in-place routing updates passed");
        return 0;
    }
    if (direct_cft) {
        std::puts("LL public direct CFT per-source metadata, worker Dispatch, bank reuse and recovery passed");
        return 0;
    }
    std::puts("Device API round trip, rank-local refusal, wave reuse and recovery passed");
    std::puts("Device API partial Return and concurrent Recv passed");
    return 0;
#endif
}
#endif
