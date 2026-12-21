/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "nccl_ep_device.h"

// To compile ordered NVLink GENERAL STORE, define each mask before including
// this header. Use NCCL_EP_DEV_BIT(value) with one value from each line.
// For row types the prefix NCCL_EP_DEV_ROW_ applies to every listed suffix.
//   NCCL_EP_CUTE_LL_DISPATCH_ALGOS       NCCL_EP_DEV_DISPATCH_ALGO_GENERAL
//   NCCL_EP_DEV_COMBINE_ALGOS            NCCL_EP_DEV_COMBINE_ALGO_GENERAL
//   NCCL_EP_CUTE_STORE_LAYOUTS           NCCL_EP_LAYOUT_RANK_MAJOR
//   NCCL_EP_CUTE_STORE_DISPATCH_RECIPES  NCCL_EP_DISP_QUANT_NONE
//   NCCL_EP_CUTE_STORE_COMBINE_RECIPES   NCCL_EP_COMB_QUANT_NONE
//   NCCL_EP_CUTE_STORE_DISPATCH_TYPES    NCCL_EP_DEV_ROW_BF16, FP16 or FP32
//   NCCL_EP_CUTE_STORE_RETURN_TYPES      NCCL_EP_DEV_ROW_BF16, FP16 or FP32
//   NCCL_EP_CUTE_STORE_WEIGHT_TYPES      NCCL_EP_DEV_ROW_BF16 or FP32
// Also set NCCL_EP_DEV_STREAMING to NCCL_EP_DEV_BIT(NCCL_EP_DEV_STREAMING_OFF)
// and NCCL_EP_DEV_RECV_OUTPUTS to zero or NCCL_EP_DEV_RECV_OUTPUTS_MASK_OUT.
#define NCCL_EP_DEV_BIT(value) (1ull << (value))

#define NCCL_EP_DEV_RECV_OUTPUTS_MASK_OUT (1ull << 0)
#define NCCL_EP_DEV_RECV_OUTPUTS_TILES (1ull << 1)
#ifndef NCCL_EP_DEV_RECV_OUTPUTS
#define NCCL_EP_DEV_RECV_OUTPUTS (NCCL_EP_DEV_RECV_OUTPUTS_MASK_OUT | NCCL_EP_DEV_RECV_OUTPUTS_TILES)
#endif

#ifndef NCCL_EP_DEV_STREAMING
#define NCCL_EP_DEV_STREAMING (NCCL_EP_DEV_BIT(NCCL_EP_DEV_STREAMING_OFF) | \
                              NCCL_EP_DEV_BIT(NCCL_EP_DEV_STREAMING_NVLINK) | \
                              NCCL_EP_DEV_BIT(NCCL_EP_DEV_STREAMING_NET))
#endif

// Order LL operations on a group across prepared device handles in the
// same sequence on every rank. Finish the preceding operation's workers
// first, except for streaming Return or overlapping waves on one handle.
// Dispatch with Recv is one operation and Return with Combine is another.
//
// One CTA or placed group executes each worker of a role exactly once.
// In a fused kernel, allow all groups that depend on one another to run
// together. A waiting group can otherwise prevent its producer from starting.
// Workers of one role and wave use the same number of threads. Order all workers
// of a role before any worker reenters that role for the next wave. A stream
// launch boundary or a grid-wide synchronization can provide this ordering.
// A whole-role call executes all of its work in one group. Use QueryDevGeometry
// to size the enclosing kernel's dynamic shared memory before launching it.
// Check residency with the final kernel's registers, threads and shared memory.
// All threads of a worker observe the same status. Check all workers and poll
// ncclEpGetAsyncError for asynchronous failures before reusing wave storage.
//
// Pinning one algorithm per role, both quantizations to NONE, rank-major
// layout, individual row and weight types, streaming OFF and no tiles selects
// ordered calls for GENERAL, GENERAL_CFT, LSA_SIMT, LSA_TMA and buffered
// CFT_LSA Dispatch. Direct CFT_LSA and CFT_LSA_COMPACT can be pinned
// together with Lamport or counted CFT Combine and no Recv mask output.
// For other ordered direct outputs use SIMT or TMA with LSA Combine.
// Use checked calls for other direct-output pairings.
// Validate the prepared algorithms, format, launch geometry,
// one live wave, contiguous NVLink receive and disabled rank masking on the
// host. Keep the same specialization for all ranks, roles and releases
// throughout the handle's lifetime.
// Order all Dispatch workers before Recv for GENERAL and GENERAL_CFT. LSA
// workers may enter Recv as each finishes Dispatch. Finish all Recv workers
// before Return. For counted CFT Combine, each Return worker must then enter
// Combine or the caller must order all Return workers before Combine.
// Separate launches may use stream ordering.
//
// For ordered direct CFT with Lamport, finish all application reads of
// live recv_out rows before Return. Return may read those same rows in
// place or use disjoint storage. Keep Combine output disjoint from recv_out.
// Each source waits for every result from its own rows in Combine. Keep
// the same source rank and byte range per stripe across replays and handles,
// or order all ranks' last reads before changing the mapping. These rules
// also apply to pointer overrides. Use checked calls for later readers.
//
// HIERARCHICAL Dispatch with GENERAL channel Combine also supports ordered
// calls on one unmasked FULL GIN wave. Pin BF16 Dispatch, no Recv mask or tiles,
// and the other formats as above. Keep the same specialization on the handle.
// Recv can follow each successful Dispatch worker when their buffers are
// disjoint. Otherwise, including for Recv-only workers, order all Dispatch
// workers before Recv. Finish all Recv workers before Return. Peer Combine
// and overlapping waves use checked calls.
// Define NCCL_EP_DEVICE_API_DEBUG to retain checked calls.
struct ncclEpDevWorker_t {
    int index;
};

namespace nccl_ep {

template <int First, int Warps, int Barrier>
struct warp_group {
    static_assert(First >= 0 && Warps > 0 && First + Warps <= 32);
    static_assert(Barrier > 0 && Barrier < 16);
    static constexpr int first_warp = First;
    static constexpr int num_warps = Warps;
    static constexpr int barrier_base = Barrier;
};

} // namespace nccl_ep

// Hidden and TopK match the prepared shape. Index is int32_t or int64_t,
// matching the parent's routing IDs. NvlinkOnly=true requires an all-NVLink
// team. Use false to allow fabric peers.
// Dispatch mask is NULL for all experts or ceil(num_experts / 64) uint64_t
// words. Bit e % 64 in word e / 64 selects global expert e. Every worker
// uses the same mask and it stays unchanged until all Dispatch workers finish.
// Recv mask_out is NULL or a shared array of ceil(num_local_experts / 64)
// words. Set bits identify local experts with received tokens. Read it after
// all Recv workers finish.
//
// A null Dispatch input, Return input or Combine output selects the prepared
// buffer. An override points to this wave's first row, with the same datatype,
// shape and 16-byte alignment. All workers of that role must agree. Keep inputs
// live until consumed (through staging release for asynchronous transfers)
// and outputs live through the final reader. Routing and scales stay bound.
// For a one-sided Combine, including AUTO's one-sided choice, Return must use
// the prepared input. Peers read that window until all Combine workers finish.
template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input, ncclEpDevWorker_t worker);

// The compile masks can differ between CUDA translation units.
template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(const ncclEpDevHandle_t* handle, uint64_t* mask_out);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(const ncclEpDevHandle_t* handle, uint64_t* mask_out);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(const ncclEpDevHandle_t* handle, const void* input);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(const ncclEpDevHandle_t* handle, const void* input);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input, ncclEpDevWorker_t worker);

// Partial Return uses the prepared return_in slot of the oldest unretired wave.
// source_or_expert is a source rank (rank-major) or local expert (expert-major).
// row_chunk_index selects recv_tile_tokens contiguous rows within that group.
// Group and tile calls wait only for the selected rows. They may overlap Recv
// when its workers can make progress and the result rows are ready.
// A row-index list is rank-major, waits for Recv to finish, and skips padding.
// Make result rows visible to the calling group before Return. Submit each valid
// row once per wave, using either whole-wave Return or the selection overloads.
template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const int* row_indices, int count);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const int* row_indices, int count);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(const ncclEpDevHandle_t* handle, void* output);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(const ncclEpDevHandle_t* handle, void* output);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output, ncclEpDevWorker_t worker);

// Call from one group after all consumers of this wave's rows finish.
// For checked calls, retry ncclInProgress if a local role is incomplete.
// For ordered calls, when every Return worker then enters Combine, one
// successful Combine worker may release after the handoff. Lamport has no
// such handoff, so join all workers first. Complete all workers and release
// before the next wave, any reuse, or consuming the combined output.
// If a rank is masked, recover the group before reusing the wave's storage.
template <typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseMetadata(const ncclEpDevHandle_t* handle);

static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseMetadata(const ncclEpDevHandle_t* handle);

// Optional, from one group after Combine. For GIN, retry ncclInProgress until
// peers acknowledge source consumption or an error is reported. Indexed views
// remain valid until ReleaseMetadata, which also releases any remaining staging.
template <typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseStaging(const ncclEpDevHandle_t* handle);

static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseStaging(const ncclEpDevHandle_t* handle);

// Per-thread, non-blocking query on the oldest unretired wave. A group query
// requires tiling or ALLOW_PARTIAL. A tile query requires tiling. Unsupported
// queries return ncclInvalidUsage even after Recv completes.
// On success the calling thread acquires the rows. Synchronize with other
// consumers before they read them, and issue the async proxy fence before TMA loads.
// ncclInProgress means the requested rows are pending. Empty blocks and tiles
// have zero valid rows. The view expires at release.
static __device__ __forceinline__ ncclResult_t ncclEpDevTryRecv(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevRecvView_t* view);

static __device__ __forceinline__ ncclResult_t ncclEpDevTryRecv(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index, ncclEpDevRecvView_t* view);

// One full warp builds a Dispatch mask. experts is the group's total expert
// count, not the length of expert_ids. Provide ceil(experts / 64) words.
// The count entries are global IDs in [0, experts). An empty list selects none.
__device__ __forceinline__ ncclResult_t ncclEpDevMakeExpertMask(
    int experts, int count, const int* expert_ids, uint64_t* mask);
