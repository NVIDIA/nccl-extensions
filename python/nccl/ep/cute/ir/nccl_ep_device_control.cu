/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

// CuTe entry points of the device calls that do not depend on the shape or the transport.
#include "nccl_ep_device.cuh"

#include <cstddef>

// dev_try_recv copies this layout by hand (view_type in cute/handle_operations.py).
static_assert(sizeof(ncclEpDevRecvView_t) == 32, "update view_type in cute/handle_operations.py");
static_assert(offsetof(ncclEpDevRecvView_t, rows) == 0 && offsetof(ncclEpDevRecvView_t, row_base) == 8 &&
                  offsetof(ncclEpDevRecvView_t, valid_rows) == 16 && offsetof(ncclEpDevRecvView_t, wave_slot) == 20 &&
                  offsetof(ncclEpDevRecvView_t, sources) == 24,
              "update view_type in cute/handle_operations.py");

#define NCCL_EP_IR_ENTRY extern "C" __device__ __attribute__((always_inline))

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrTryRecvExpert(const ncclEpDevHandle_t* h, int expert,
                                                    ncclEpDevRecvView_t* view) {
    return ncclEpDevTryRecv(h, expert, view);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrTryRecvTile(const ncclEpDevHandle_t* h, int expert, int tile,
                                                  ncclEpDevRecvView_t* view) {
    return ncclEpDevTryRecv(h, expert, tile, view);
}

// dev_wait_recv: TryRecv until the rows have arrived or the call fails. Each calling thread acquires the rows.
template <typename Query>
static __device__ __forceinline__ ncclResult_t waitForRecv(const ncclEpDevHandle_t* h, Query query) {
    const uint64_t start = clock64();
    ncclResult_t result;
    do {
        result = query();
    } while (result == ncclInProgress && clock64() - start < h->timeout_cycles);
    return result;
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrWaitRecvExpert(const ncclEpDevHandle_t* h, int expert,
                                                     ncclEpDevRecvView_t* view) {
    return waitForRecv(h, [&] { return ncclEpDevTryRecv(h, expert, view); });
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrWaitRecvTile(const ncclEpDevHandle_t* h, int expert, int tile,
                                                   ncclEpDevRecvView_t* view) {
    return waitForRecv(h, [&] { return ncclEpDevTryRecv(h, expert, tile, view); });
}

// A receive view and its Return rows use the same slot and logical row indices.
NCCL_EP_IR_ENTRY unsigned long long ncclEpIrReturnInBase(
    const ncclEpDevHandle_t* h, unsigned int slot, ncclResult_t status) {
    if (status != ncclSuccess) {
        return 0;
    }
    return reinterpret_cast<uintptr_t>(h->return_in.base) + slot * h->wave_window_strides.return_in_slot_bytes;
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReleaseMetadata(const ncclEpDevHandle_t* h) {
    return ncclEpDevReleaseMetadata(h);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReleaseStaging(const ncclEpDevHandle_t* h) {
    return ncclEpDevReleaseStaging(h);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrMakeExpertMask(
    int64_t num_experts, int64_t count, const int* expert_ids, uint64_t* mask, int64_t mask_words) {
    if (num_experts <= 0 || num_experts > UINT16_MAX || count < 0 || count > INT32_MAX) {
        return ncclInvalidArgument;
    }
    const auto experts = static_cast<int>(num_experts);
    if (mask_words < nccl_ep::bit_words(experts)) {
        return ncclInvalidArgument;
    }
    return ncclEpDevMakeExpertMask(experts, static_cast<int>(count), expert_ids, mask);
}

// The releases placed on nccl_ep::warp_group<F, W, B>, for each placement of NCCL_EP_DEV_WARP_GROUPS
// (nccl_ep_device_traffic.cu); each entry's name ends in Wg<F>_<W>_<B>.
#define NCCL_EP_IR_WARP_GROUP(F, W, B)                                                                       \
    NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReleaseMetadataWg##F##_##W##_##B(const ncclEpDevHandle_t* h) {     \
        return ncclEpDevReleaseMetadata<nccl_ep::warp_group<F, W, B>>(h);                                    \
    }                                                                                                        \
    NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReleaseStagingWg##F##_##W##_##B(const ncclEpDevHandle_t* h) {      \
        return ncclEpDevReleaseStaging<nccl_ep::warp_group<F, W, B>>(h);                                     \
    }

#ifdef NCCL_EP_DEV_WARP_GROUPS
NCCL_EP_DEV_WARP_GROUPS
#endif

#undef NCCL_EP_IR_WARP_GROUP

// The descriptor's size and alignment, which a by-value kernel parameter takes; the bundle build
// reads them from this module.
NCCL_EP_IR_ENTRY unsigned long long ncclEpIrHandleBytes() {
    return sizeof(ncclEpDevHandle_t);
}

NCCL_EP_IR_ENTRY unsigned long long ncclEpIrHandleAlignment() {
    return alignof(ncclEpDevHandle_t);
}

#undef NCCL_EP_IR_ENTRY
