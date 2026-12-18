/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "api.cuh"
#include "ll/ll_calls.cuh"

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
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_DISPATCH, Hidden, TopK, Index, NvlinkOnly, true>(
        handle, mask, const_cast<void*>(input), 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_DISPATCH, Hidden, TopK, Index, NvlinkOnly, false>(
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
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_RECV, Hidden, TopK, Index, NvlinkOnly, true>(
        handle, nullptr, mask_out, 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_RECV, Hidden, TopK, Index, NvlinkOnly, false>(
        handle, nullptr, mask_out, worker.index, nccl_ep::device_api::storePlacement<Group>());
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
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_RETURN, Hidden, TopK, Index, false, true>(
        handle, nullptr, const_cast<void*>(input), 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_RETURN, Hidden, TopK, Index, false, false>(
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
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(const ncclEpDevHandle_t* handle, void* output) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_COMBINE, Hidden, TopK, Index, false, true>(
        handle, nullptr, output, 0, nccl_ep::device_api::storePlacement<Group>());
}

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output, ncclEpDevWorker_t worker) {
    return nccl_ep::device_api::callStoreRole<NCCL_EP_DEV_COMBINE, Hidden, TopK, Index, false, false>(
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
        return ncclSuccess;
    }
    return nccl_ep::device_api::ll::releaseStoreCall<false>(handle, nccl_ep::device_api::storePlacement<Group>());
}

static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseStaging(const ncclEpDevHandle_t* handle) {
    return ncclEpDevReleaseStaging<nccl_ep::device_api::CtaExecution>(handle);
}

static __device__ __forceinline__ ncclResult_t ncclEpDevTryRecv(
    const ncclEpDevHandle_t* handle, int block, ncclEpDevRecvView_t* view) {
    using namespace nccl_ep::device_api::ll;
    if (handle == nullptr || handle->magic != NCCL_EP_MAGIC || handle->size != sizeof(*handle) ||
        handle->store == nullptr || view == nullptr) {
        return ncclInvalidArgument;
    }
    const auto& d = *handle;
    if (!d.streaming_return) {
        return ncclInvalidUsage;
    }
    const bool rank_major = d.layout == NCCL_EP_LAYOUT_RANK_MAJOR;
    const int blocks = rank_major ? d.num_ranks : d.num_local_experts;
    if (block < 0 || block >= blocks || !d.rank_owns_experts) {
        return ncclInvalidArgument;
    }
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> oldest(d.store->control->oldest);
    const auto sequence = oldest.load(cuda::memory_order_acquire);
    if (sequence == UINT64_MAX) {
        return ncclInvalidUsage;
    }
    const unsigned slot = sequence % d.waves_in_flight;
    const auto w = bindStoreWave(d, sequence);
    if (storeDispatchGroupFailed(w.transport)) {
        return ncclRemoteError;
    }
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*w.lifetime.active);
    if (active.load(cuda::memory_order_acquire) != sequence) {
        return ncclInProgress;
    }
    const bool recv_done = (loadStoreWave(w.lifetime) & kStoreRecvFinished) != 0;
    if (!recv_done) {
        if (!rank_major || block >= w.transport.sources() || w.dispatch.recv_copied == nullptr) {
            return ncclInProgress;
        }
        cuda::atomic_ref<int, cuda::thread_scope_device> copied(w.dispatch.recv_copied[block]);
        if (copied.load(cuda::memory_order_acquire) != -1) {
            return ncclInProgress;
        }
    }
    const auto output = bindStoreReceive(d, slot);
    const size_t row = static_cast<size_t>(block) * (rank_major ? d.max_tokens_per_rank :
                                                    static_cast<size_t>(d.num_ranks) * d.max_tokens_per_rank);
    const int count = rank_major ? w.dispatch.source_info[block] : output.expert_counts[block];
    void* data = output.references == nullptr ? static_cast<void*>(output.data + row * d.recv_row_bytes)
                                               : static_cast<void*>(output.references + row);
    *view = {data, static_cast<int64_t>(row), count, slot, output.sources};
    return ncclSuccess;
}

static __device__ __forceinline__ ncclResult_t ncclEpDevMakeExpertMask(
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
