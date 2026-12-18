/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "api.cuh"
#include "ll/ll_overlap.cuh"

namespace nccl_ep {
namespace device_api {

template <typename Group>
__device__ __forceinline__ auto storePlacement() {
    if constexpr (std::is_same<Group, CtaExecution>::value) {
        return CtaExecution{};
    } else {
        return WarpGroupExecution<Group::first_warp, Group::num_warps, Group::barrier_base>{1};
    }
}

using ll::callStoreRole;

} // namespace device_api
} // namespace nccl_ep

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_DISPATCH, Hidden, TopK, Index, NvlinkOnly, true, false,
        nccl_ep::device_api::ll::kStoreAllStreamingModes>(
        handle, mask, const_cast<void*>(input), 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_DISPATCH, Hidden, TopK, Index, NvlinkOnly, false, false,
        nccl_ep::device_api::ll::kStoreAllStreamingModes>(
        handle, mask, const_cast<void*>(input), worker.index, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input) {
    return ncclEpDevDispatch<Hidden, TopK, Index, NvlinkOnly, nccl_ep::device_api::CtaExecution>(handle, mask, input);
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input, ncclEpDevWorker_t worker) {
    return ncclEpDevDispatch<Hidden, TopK, Index, NvlinkOnly, nccl_ep::device_api::CtaExecution>(handle, mask, input, worker);
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(const ncclEpDevHandle_t* handle, uint64_t* mask_out) {
    return nccl_ep::device_api::ll::callStoreRecv<Hidden, TopK, Index, NvlinkOnly, true,
        (NCCL_EP_DEV_RECV_OUTPUTS & NCCL_EP_DEV_RECV_OUTPUTS_MASK_OUT) != 0,
        (NCCL_EP_DEV_RECV_OUTPUTS & NCCL_EP_DEV_RECV_OUTPUTS_TILES) != 0, NCCL_EP_DEV_STREAMING>(
        handle, mask_out, 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::ll::callStoreRecv<Hidden, TopK, Index, NvlinkOnly, false,
        (NCCL_EP_DEV_RECV_OUTPUTS & NCCL_EP_DEV_RECV_OUTPUTS_MASK_OUT) != 0,
        (NCCL_EP_DEV_RECV_OUTPUTS & NCCL_EP_DEV_RECV_OUTPUTS_TILES) != 0, NCCL_EP_DEV_STREAMING>(
        handle, mask_out, worker.index, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(const ncclEpDevHandle_t* handle, uint64_t* mask_out) {
    return ncclEpDevRecv<Hidden, TopK, Index, NvlinkOnly, nccl_ep::device_api::CtaExecution>(handle, mask_out);
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out, ncclEpDevWorker_t worker) {
    return ncclEpDevRecv<Hidden, TopK, Index, NvlinkOnly, nccl_ep::device_api::CtaExecution>(handle, mask_out, worker);
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(const ncclEpDevHandle_t* handle, const void* input) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_RETURN, Hidden, TopK, Index, false, true, false,
        NCCL_EP_DEV_STREAMING>(
        handle, nullptr, const_cast<void*>(input), 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_RETURN, Hidden, TopK, Index, false, false, false,
        NCCL_EP_DEV_STREAMING>(
        handle, nullptr, const_cast<void*>(input), worker.index, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(const ncclEpDevHandle_t* handle, const void* input) {
    return ncclEpDevReturn<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, input);
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input, ncclEpDevWorker_t worker) {
    return ncclEpDevReturn<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, input, worker);
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert) {
    using namespace nccl_ep::device_api;
    using namespace nccl_ep::device_api::ll;
    return callStorePartialReturn<Hidden, TopK, Index, true, NCCL_EP_DEV_STREAMING>(
        handle, {source_or_expert, kStoreWholeBlock, nullptr, 0, false}, 0, storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert) {
    return ncclEpDevReturn<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, source_or_expert);
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevWorker_t worker) {
    using namespace nccl_ep::device_api;
    using namespace nccl_ep::device_api::ll;
    return callStorePartialReturn<Hidden, TopK, Index, false, NCCL_EP_DEV_STREAMING>(
        handle, {source_or_expert, kStoreWholeBlock, nullptr, 0, false}, worker.index, storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevWorker_t worker) {
    return ncclEpDevReturn<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, source_or_expert, worker);
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index) {
    using namespace nccl_ep::device_api;
    using namespace nccl_ep::device_api::ll;
    if (row_chunk_index < 0) {
        return ncclInvalidArgument;
    }
    return callStorePartialReturn<Hidden, TopK, Index, true, NCCL_EP_DEV_STREAMING>(
        handle, {source_or_expert, row_chunk_index, nullptr, 0, false}, 0, storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index) {
    return ncclEpDevReturn<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, source_or_expert, row_chunk_index);
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index, ncclEpDevWorker_t worker) {
    using namespace nccl_ep::device_api;
    using namespace nccl_ep::device_api::ll;
    if (row_chunk_index < 0) {
        return ncclInvalidArgument;
    }
    return callStorePartialReturn<Hidden, TopK, Index, false, NCCL_EP_DEV_STREAMING>(
        handle, {source_or_expert, row_chunk_index, nullptr, 0, false}, worker.index, storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index, ncclEpDevWorker_t worker) {
    return ncclEpDevReturn<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(
        handle, source_or_expert, row_chunk_index, worker);
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const int* row_indices, int count) {
    using namespace nccl_ep::device_api;
    using namespace nccl_ep::device_api::ll;
    return callStorePartialReturn<Hidden, TopK, Index, true, NCCL_EP_DEV_STREAMING>(
        handle, {0, kStoreWholeBlock, row_indices, count, true}, 0, storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const int* row_indices, int count) {
    return ncclEpDevReturn<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, row_indices, count);
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(const ncclEpDevHandle_t* handle, void* output) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_COMBINE, Hidden, TopK, Index, false, true, false,
        NCCL_EP_DEV_STREAMING>(
        handle, nullptr, output, 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_COMBINE, Hidden, TopK, Index, false, false, false,
        NCCL_EP_DEV_STREAMING>(
        handle, nullptr, output, worker.index, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(const ncclEpDevHandle_t* handle, void* output) {
    return ncclEpDevCombine<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, output);
}

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output, ncclEpDevWorker_t worker) {
    return ncclEpDevCombine<Hidden, TopK, Index, nccl_ep::device_api::CtaExecution>(handle, output, worker);
}

template <typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseMetadata(const ncclEpDevHandle_t* handle) {
    using namespace nccl_ep::device_api;
    if constexpr (ll::kStoreChannelOnly) {
        return ll::releaseOrderedStoreChannelWave(*handle, storePlacement<Group>());
    }
    return nccl_ep::device_api::ll::releaseStoreCall<true>(handle, nccl_ep::device_api::storePlacement<Group>());
}

static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseMetadata(const ncclEpDevHandle_t* handle) {
    return ncclEpDevReleaseMetadata<nccl_ep::device_api::CtaExecution>(handle);
}

template <typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseStaging(const ncclEpDevHandle_t* handle) {
    if constexpr (nccl_ep::device_api::ll::kStoreChannelOnly) {
        return nccl_ep::device_api::ll::orderedStoreChannelsBound(*handle) ? ncclSuccess : ncclInvalidUsage;
    }
    return nccl_ep::device_api::ll::releaseStoreCall<false>(handle, nccl_ep::device_api::storePlacement<Group>());
}

static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseStaging(const ncclEpDevHandle_t* handle) {
    return ncclEpDevReleaseStaging<nccl_ep::device_api::CtaExecution>(handle);
}

static __device__ __forceinline__ ncclResult_t ncclEpDevTryRecv(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevRecvView_t* view) {
    using namespace nccl_ep::device_api::ll;
    return tryStoreReceiveView(handle, source_or_expert, kStoreWholeBlock, view);
}

static __device__ __forceinline__ ncclResult_t ncclEpDevTryRecv(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index, ncclEpDevRecvView_t* view) {
    if (row_chunk_index < 0) {
        return ncclInvalidArgument;
    }
    return nccl_ep::device_api::ll::tryStoreReceiveView(handle, source_or_expert, row_chunk_index, view);
}

__device__ __forceinline__ ncclResult_t ncclEpDevMakeExpertMask(
    int experts, int count, const int* expert_ids, uint64_t* mask) {
    using namespace nccl_ep;
    if (experts <= 0 || experts > UINT16_MAX || count < 0 || (count != 0 && expert_ids == nullptr) || mask == nullptr) {
        return ncclInvalidArgument;
    }
    const int lane = get_lane_id();
    bool invalid = false;
    for (size_t i = lane; i < static_cast<size_t>(count); i += kWarpSize) {
        invalid |= expert_ids[i] < 0 || expert_ids[i] >= experts;
    }
    if (__any_sync(device_api::ll::kStoreWarpMask, invalid)) {
        return ncclInvalidArgument;
    }
    for (int i = lane; i < bit_words(experts); i += kWarpSize) {
        mask[i] = 0;
    }
    __syncwarp();
    for (size_t i = lane; i < static_cast<size_t>(count); i += kWarpSize) {
        const int expert = expert_ids[i];
        atomicOr(reinterpret_cast<unsigned long long*>(mask + bit_word(expert)), 1ull << (expert & 63));
    }
    __syncwarp();
    return ncclSuccess;
}
