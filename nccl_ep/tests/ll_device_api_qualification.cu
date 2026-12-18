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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#endif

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
        transport, dispatch, returned, lifetime, sequence, &scratch, CtaExecution{});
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
void checkPublic(bool condition, int rank, const char* step) {
    if (!condition) {
        std::fprintf(stderr, "LL public round trip rank %d failed at %s\n", rank, step);
        std::abort();
    }
}

int main() {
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
    return 0;
}
#endif
