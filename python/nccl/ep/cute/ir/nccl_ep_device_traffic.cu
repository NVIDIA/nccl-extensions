/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

// CuTe entry points of the device calls that move rows, one per call form of nccl_ep_device.cuh,
// for the shape, routing index type and transport this module is built for. A *Worker form takes
// the worker's index; the others run the whole role.
#include "nccl_ep_device.cuh"

#if !defined(NCCL_EP_DEV_HIDDEN) || !defined(NCCL_EP_DEV_TOPK) || !defined(NCCL_EP_DEV_NVLINK_ONLY)
#error "NCCL_EP_DEV_HIDDEN, NCCL_EP_DEV_TOPK and NCCL_EP_DEV_NVLINK_ONLY must be set for a CuTe traffic module"
#endif

namespace {
constexpr int kHidden = NCCL_EP_DEV_HIDDEN;
constexpr int kTopk = NCCL_EP_DEV_TOPK;
constexpr bool kNvlinkOnly = NCCL_EP_DEV_NVLINK_ONLY != 0;
#if defined(NCCL_EP_DEV_INDEX_INT64)
using RoutingIndex = int64_t;
#else
using RoutingIndex = int32_t;
#endif
}  // namespace

#define NCCL_EP_IR_ENTRY extern "C" __device__ __attribute__((always_inline))

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrDispatch(const ncclEpDevHandle_t* h, const uint64_t* mask,
                                               const void* dispatch_in) {
    return ncclEpDevDispatch<kHidden, kTopk, RoutingIndex, kNvlinkOnly>(h, mask, dispatch_in);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrDispatchWorker(const ncclEpDevHandle_t* h, const uint64_t* mask,
                                                     const void* dispatch_in, int worker) {
    return ncclEpDevDispatch<kHidden, kTopk, RoutingIndex, kNvlinkOnly>(h, mask, dispatch_in,
                                                                        ncclEpDevWorker_t{worker});
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrRecv(const ncclEpDevHandle_t* h, uint64_t* mask_out) {
    return ncclEpDevRecv<kHidden, kTopk, RoutingIndex, kNvlinkOnly>(h, mask_out);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrRecvWorker(const ncclEpDevHandle_t* h, uint64_t* mask_out, int worker) {
    return ncclEpDevRecv<kHidden, kTopk, RoutingIndex, kNvlinkOnly>(h, mask_out, ncclEpDevWorker_t{worker});
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReturn(const ncclEpDevHandle_t* h, const void* return_in) {
    return ncclEpDevReturn<kHidden, kTopk, RoutingIndex>(h, return_in);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReturnWorker(const ncclEpDevHandle_t* h, const void* return_in, int worker) {
    return ncclEpDevReturn<kHidden, kTopk, RoutingIndex>(h, return_in, ncclEpDevWorker_t{worker});
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReturnExpert(const ncclEpDevHandle_t* h, int expert) {
    return ncclEpDevReturn<kHidden, kTopk, RoutingIndex>(h, expert);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReturnExpertWorker(const ncclEpDevHandle_t* h, int expert, int worker) {
    return ncclEpDevReturn<kHidden, kTopk, RoutingIndex>(h, expert, ncclEpDevWorker_t{worker});
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReturnTile(const ncclEpDevHandle_t* h, int expert, int tile) {
    return ncclEpDevReturn<kHidden, kTopk, RoutingIndex>(h, expert, tile);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReturnTileWorker(const ncclEpDevHandle_t* h, int expert, int tile,
                                                       int worker) {
    return ncclEpDevReturn<kHidden, kTopk, RoutingIndex>(h, expert, tile, ncclEpDevWorker_t{worker});
}

// A streaming rank-major handle's Return of listed slots.
NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrReturnSlots(const ncclEpDevHandle_t* h, const int* slots, int count) {
    return ncclEpDevReturn<kHidden, kTopk, RoutingIndex>(h, slots, count);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrCombine(const ncclEpDevHandle_t* h, void* combine_out) {
    return ncclEpDevCombine<kHidden, kTopk, RoutingIndex>(h, combine_out);
}

NCCL_EP_IR_ENTRY ncclResult_t ncclEpIrCombineWorker(const ncclEpDevHandle_t* h, void* combine_out, int worker) {
    return ncclEpDevCombine<kHidden, kTopk, RoutingIndex>(h, combine_out, ncclEpDevWorker_t{worker});
}

// The same calls placed on nccl_ep::warp_group<F, W, B>, for each placement the module is built for:
// NCCL_EP_DEV_WARP_GROUPS lists NCCL_EP_IR_WARP_GROUP(F, W, B), and each entry's name ends in
// Wg<F>_<W>_<B>. Placement is compile-time, so a placement needs its own entries.
#define NCCL_EP_IR_PLACED(NAME, PARAMS, CALL)                                                              \
    NCCL_EP_IR_ENTRY ncclResult_t NAME PARAMS {                                                            \
        return CALL;                                                                                       \
    }
#define NCCL_EP_IR_WARP_GROUP(F, W, B)                                                                     \
    NCCL_EP_IR_PLACED(ncclEpIrDispatchWg##F##_##W##_##B,                                                   \
                      (const ncclEpDevHandle_t* h, const uint64_t* mask, const void* dispatch_in),         \
                      (ncclEpDevDispatch<kHidden, kTopk, RoutingIndex, kNvlinkOnly,                         \
                                         nccl_ep::warp_group<F, W, B>>(h, mask, dispatch_in)))             \
    NCCL_EP_IR_PLACED(ncclEpIrDispatchWorkerWg##F##_##W##_##B,                                             \
                      (const ncclEpDevHandle_t* h, const uint64_t* mask, const void* dispatch_in, int worker), \
                      (ncclEpDevDispatch<kHidden, kTopk, RoutingIndex, kNvlinkOnly,                         \
                                         nccl_ep::warp_group<F, W, B>>(h, mask, dispatch_in,               \
                                                                       ncclEpDevWorker_t{worker})))         \
    NCCL_EP_IR_PLACED(ncclEpIrRecvWg##F##_##W##_##B, (const ncclEpDevHandle_t* h, uint64_t* mask_out),      \
                      (ncclEpDevRecv<kHidden, kTopk, RoutingIndex, kNvlinkOnly,                             \
                                     nccl_ep::warp_group<F, W, B>>(h, mask_out)))                          \
    NCCL_EP_IR_PLACED(ncclEpIrRecvWorkerWg##F##_##W##_##B,                                                 \
                      (const ncclEpDevHandle_t* h, uint64_t* mask_out, int worker),                        \
                      (ncclEpDevRecv<kHidden, kTopk, RoutingIndex, kNvlinkOnly,                             \
                                     nccl_ep::warp_group<F, W, B>>(h, mask_out, ncclEpDevWorker_t{worker}))) \
    NCCL_EP_IR_PLACED(ncclEpIrReturnWg##F##_##W##_##B, (const ncclEpDevHandle_t* h, const void* return_in), \
                      (ncclEpDevReturn<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(h,       \
                                                                                                return_in))) \
    NCCL_EP_IR_PLACED(ncclEpIrReturnWorkerWg##F##_##W##_##B,                                               \
                      (const ncclEpDevHandle_t* h, const void* return_in, int worker),                     \
                      (ncclEpDevReturn<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(         \
                          h, return_in, ncclEpDevWorker_t{worker})))                                        \
    NCCL_EP_IR_PLACED(ncclEpIrReturnExpertWg##F##_##W##_##B, (const ncclEpDevHandle_t* h, int expert),      \
                      (ncclEpDevReturn<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(h,       \
                                                                                                expert)))  \
    NCCL_EP_IR_PLACED(ncclEpIrReturnExpertWorkerWg##F##_##W##_##B,                                         \
                      (const ncclEpDevHandle_t* h, int expert, int worker),                                \
                      (ncclEpDevReturn<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(         \
                          h, expert, ncclEpDevWorker_t{worker})))                                           \
    NCCL_EP_IR_PLACED(ncclEpIrReturnTileWg##F##_##W##_##B, (const ncclEpDevHandle_t* h, int expert, int tile), \
                      (ncclEpDevReturn<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(         \
                          h, expert, tile)))                                                                \
    NCCL_EP_IR_PLACED(ncclEpIrReturnTileWorkerWg##F##_##W##_##B,                                           \
                      (const ncclEpDevHandle_t* h, int expert, int tile, int worker),                      \
                      (ncclEpDevReturn<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(         \
                          h, expert, tile, ncclEpDevWorker_t{worker})))                                     \
    NCCL_EP_IR_PLACED(ncclEpIrReturnSlotsWg##F##_##W##_##B,                                                \
                      (const ncclEpDevHandle_t* h, const int* slots, int count),                           \
                      (ncclEpDevReturn<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(         \
                          h, slots, count)))                                                                \
    NCCL_EP_IR_PLACED(ncclEpIrCombineWg##F##_##W##_##B, (const ncclEpDevHandle_t* h, void* combine_out),    \
                      (ncclEpDevCombine<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(        \
                          h, combine_out)))                                                                 \
    NCCL_EP_IR_PLACED(ncclEpIrCombineWorkerWg##F##_##W##_##B,                                              \
                      (const ncclEpDevHandle_t* h, void* combine_out, int worker),                         \
                      (ncclEpDevCombine<kHidden, kTopk, RoutingIndex, nccl_ep::warp_group<F, W, B>>(        \
                          h, combine_out, ncclEpDevWorker_t{worker})))

#ifdef NCCL_EP_DEV_WARP_GROUPS
NCCL_EP_DEV_WARP_GROUPS
#endif

#undef NCCL_EP_IR_WARP_GROUP
#undef NCCL_EP_IR_PLACED
#undef NCCL_EP_IR_ENTRY
