/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "nccl_ep.h"

#ifdef __cplusplus
extern "C" {
#endif

// Experimental types for device-initiated low-latency EP communication.
// The parent handle owns device descriptors; referenced buffers remain caller-owned.

// Device calls take the pointer returned by ncclEpPrepareDevHandle or the
// address of a by-value copy of the descriptor (nccl_ep_device.cuh). Copies
// borrow the same wave state and expire with the parent. Treat the descriptor
// as opaque and immutable. Query ncclEpGetDevHandleInfo for plan details.
typedef struct ncclEpDevHandle ncclEpDevHandle_t;

// An EP wave is one logical exchange on a device handle. Dispatch opens it.
// Recv makes the incoming rows available to the application. Return and
// Combine deliver the results. ReleaseMetadata retires waves in Dispatch order
// after Combine and all readers finish. ReleaseStaging does not retire a wave.
// A wave can contain many receive tiles and run across many CTAs and warps.
// A wave slot is reusable storage. With two slots, wave C can reuse wave A's
// slot after A retires, even while wave B remains active.

// What Recv writes into recv_out_window.
typedef enum {
    // Receive rows are in contiguous blocks per local expert (expert-major)
    // or per source rank (rank-major). Default.
    NCCL_EP_DEV_RECV_OUT_CONTIGUOUS = 0,
    // Recv leaves rows in the LL receive buffer and writes {source, slot}
    // references into recv_out_window instead of copying them
    // (ncclEpDevRecvRef_t, below).
    NCCL_EP_DEV_RECV_OUT_INDEXED = 1,
} ncclEpDevRecvOutPolicy_t;

// Under NCCL_EP_DEV_RECV_OUT_INDEXED, each receive wave slot holds one reference per
// recv_out row, in row order (expert-major [L, R * T], rank-major [R, T]),
// then one ncclEpDevRecvSource_t per source rank. Row `slot` of rank `source`
// starts at base + offset + slot * stride of the source's entry: hidden
// elements of the dispatch output datatype, then Info's scales_per_token
// scales of scale_datatype. Rank-major references are the identity map: row
// s * T + i holds {s, i}.
//
// The payload stays in the group's LL or counted fabric transport (CFT)
// receive region. Finish reading or copy it before ReleaseMetadata.
// An indexed plan may admit another wave only if it can keep these rows live.
typedef struct {
    uint32_t source;  // source rank
    uint32_t slot;    // the row among the source's rows
} ncclEpDevRecvRef_t;

typedef struct {
    const void* base;
    uint64_t stride; // bytes between row starts
    uint64_t offset; // bytes from base to the first row
} ncclEpDevRecvSource_t;

// A ready block (one local expert or source rank) or tile from ncclEpDevTryRecv.
// Entries [0, valid_rows) map to return_in rows [row_base, row_base + valid_rows)
// within wave_slot.
typedef struct {
    void* rows;                          // token rows, or ncclEpDevRecvRef_t entries in indexed mode
    int64_t row_base;                    // first logical row in recv_out
    int valid_rows;                      // number of ready entries in this view
    uint32_t wave_slot;                   // reusable receive and return slot of the oldest wave
    const ncclEpDevRecvSource_t* sources; // indexed source table, or NULL in contiguous mode
} ncclEpDevRecvView_t;

// Values for ncclEpDevHandleConfig_t::streaming_return.
typedef enum {
    NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY = 0,
    NCCL_EP_DEV_RETURN_ALLOW_PARTIAL = 1,
} ncclEpDevReturnMode_t;

// Device handle configuration. Initialize with NCCL_EP_DEV_HANDLE_CONFIG_INIT
// (BF16, no quantization), then set the fields below. Zero CTA counts and a
// zero threads_per_cta select library defaults; ncclEpGetDevHandleInfo
// reports the values chosen. Defaults are library-chosen and may change in a
// later release; explicit values are the stable contract.
//
// Windows are registered NCCL windows on the parent group's communicator;
// each *_window_bytes is the caller-declared accessible extent from the
// window base. T is the group's max_dispatch_tokens_per_rank, R the number
// of ranks and L the number of local experts. The windows and tensors must
// stay valid until the parent handle is destroyed; the library keeps their
// device addresses, not the descriptors.
// For direct receive, all peers pass corresponding window handles from the
// same collective registration. This also applies to window-backed receive scales.
// Direct receive storage must be disjoint from buffers Dispatch reads.
// Use a group exclusively for Host or Device execution. The first Host
// Dispatch or Combine excludes device preparation. Once ranks agree to
// initialize Device banks, the group excludes Host Dispatch and Combine
// even if initialization fails or the parent is later destroyed.
// Prepare during warmup before graph capture. Device handles share the LL
// window, each reserving its banks until parent destruction. AUTO can grow
// the window only when no descriptor is live. An undersized explicit or
// pinned window returns ncclInvalidUsage. Size rdma_buffer_size for all
// simultaneously live handles. Local descriptor state is allocated separately.
// Preparation binds the parent's current routing buffer, token count and
// index type. ncclEpUpdateHandle does not rebind a prepared device handle.
// Keep that buffer alive until parent destruction. You may rewrite indices
// and weights in place between exchanges, including CUDA graph replays.
// Within one kernel, order the update after all prior readers and before
// any worker of the next Dispatch reads the new routes.
// Keep both unchanged from Dispatch through the last Combine worker of
// every wave that uses them. Prepare again for a new buffer or token count.
//
// Token window bases and slot strides must be 16-byte aligned. Each indexed
// receive slot instead requires alignof(ncclEpDevRecvSource_t) alignment and
// space for one ncclEpDevRecvRef_t per logical row followed by R source entries.
// There are L * R * T logical rows in expert-major and R * T in rank-major.
//
// For two waves, recv_out_window and return_in_window each hold two equal-sized
// slots. Each declared extent must be divisible by two, and each half must meet
// the size and alignment requirements for one wave. Slot 1 starts halfway
// through the declared extent. Each wave's users must finish before its slot
// is released. Dispatch input and Combine output remain shared. Reuse them
// only once the previous operation and its consumers have finished with them.
// Add a leading dimension of 2 to recv_expert_token_counts, recv_out_scales,
// return_in_scales, recv_topk_idx, recv_topk_weights and recv_rank_token_counts
// when supplied. The remaining dimensions are the one-wave shapes below.
typedef struct {
    unsigned int size;  // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves

    // One required window per operation.
    ncclWindow_t dispatch_in_window; // Dispatch reads [T, hidden] in dispatch_in_datatype.
    size_t dispatch_in_window_bytes;
    // Recv writes token rows in the dispatch output datatype, expert-major
    // [L, R * T, hidden] or rank-major [R, T, hidden]. See the receive types for indexed output.
    ncclWindow_t recv_out_window;
    size_t recv_out_window_bytes;
    // Expert-major returns one unweighted result per receive row. Combine
    // applies topk_weights. Rank-major returns one weighted sum per token on
    // each destination rank. Combine adds those sums without weighting again.
    ncclWindow_t return_in_window;
    size_t return_in_window_bytes;
    ncclWindow_t combine_out_window; // Combine writes [T, hidden] in combine_out_datatype.
    size_t combine_out_window_bytes;

    // Routing and per-format tensors. Each is a caller-owned descriptor of a
    // device buffer. For the shapes below, [B, N] is [L, R * T] in expert-major
    // and [R, T] in rank-major. Counts exclude padding. Pass NULL for unused tensors.
    const ncclEpTensor_t* topk_weights;        // required: FP32 or BF16 [T, top_k]; uses the first num_tokens rows
    ncclEpTensor_t* recv_expert_token_counts; // expert-major, required: INT32 [L] tokens received per expert
    // FWD requires [T, S] scales with a nonempty row of whole 16-byte units.
    // DS_FP8E3M4 converts BF16 rows to FP8 and generates S = hidden / 128 FP32
    // scales per row. It requires hidden divisible by 512 and no input scales.
    const ncclEpTensor_t* dispatch_in_scales;
    // Contiguous FWD or DS_FP8E3M4 requires [B, N, S] in the forwarded or generated
    // dtype. Indexed rows carry their own scales, so pass NULL there.
    ncclEpTensor_t* recv_out_scales;
    // NVFP4 only. Optional FP32 [B, N, 1] multipliers, derived per row when NULL.
    // Requires BF16 Return input and hidden divisible by 64.
    const ncclEpTensor_t* return_in_scales;
    // Compact CFT normally fills unused rows with -1. With NCCL_EP_LL_CFT_STALE_FILL=0
    // use only valid_rows from a ready ncclEpDevTryRecv view or the first
    // recv_rank_token_counts[source] rows per source after Recv completes.
    ncclEpTensor_t* recv_topk_idx;            // rank-major, required: INT32 [R, T, top_k]
    ncclEpTensor_t* recv_topk_weights;        // rank-major, required: [R, T, top_k] in topk_weights' dtype
    ncclEpTensor_t* recv_rank_token_counts;   // optional in either layout: INT32 [R] tokens per source

    unsigned int hidden; // required: elements per token row, a multiple of 16; ncclFloat4x2 packs two per element

    // Threads per CTA and worker CTAs per operation. Zero selects a library default.
    // Explicit thread counts must be multiples of 32, at most 1024. The selected
    // device implementation determines the remaining geometry constraints. For
    // general STORE, the host LL grids bound the default worker counts. The
    // counts also account for the operation's work and are reported by GetDevHandleInfo.
    unsigned int threads_per_cta;
    unsigned int dispatch_ctas;
    unsigned int recv_ctas;
    unsigned int return_ctas;
    unsigned int combine_ctas;

    // Rows per receive tile, a power of two in [32, 1024]. Zero disables tiling.
    // Tiling or ALLOW_PARTIAL enables ncclEpDevTryRecv. Both settings must agree across ranks.
    unsigned int recv_tile_tokens;
    // ncclEpDevReturnMode_t. ALLOW_PARTIAL enables selected-row Return and
    // row-level completion for both whole-wave and selected-row Return calls.
    unsigned int streaming_return;

    // Quantization recipes follow ncclEpDispatch and ncclEpCombine.
    ncclEpDispQuant_t dispatch_quant;
    ncclEpCombQuant_t combine_quant;
    unsigned int dispatch_round_scale; // 0 or 1; DS_FP8E3M4 only
    // Rank-major numbering of recv_topk_idx. AUTO currently resolves to LOCAL.
    ncclEpExpertIdKind_t recv_topk_idx_type;

    // Dispatch accepts BF16, FP16, FP32, FP8 (E4M3 or E5M2) and packed FP4.
    // Return and Combine must use the same BF16, FP16 or FP32 type.
    ncclDataType_t dispatch_in_datatype; // INIT: BF16
    ncclDataType_t return_in_datatype;   // INIT: BF16
    ncclDataType_t combine_out_datatype; // INIT: BF16
    ncclEpDevRecvOutPolicy_t recv_out_policy;

    // Maximum number of outstanding EP waves. Zero or one selects one. Two requires a
    // compatible plan and storage on every rank. Other values are invalid.
    uint32_t requested_waves_in_flight;
    unsigned char padding_v1[4]; // consumes V1 tail padding
} ncclEpDevHandleConfig_t;

#define NCCL_EP_DEV_HANDLE_CONFIG_INIT \
    ((ncclEpDevHandleConfig_t){ \
        .size = (unsigned int)sizeof(ncclEpDevHandleConfig_t), \
        .magic = NCCL_EP_MAGIC, \
        .streaming_return = NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY, \
        .dispatch_quant = NCCL_EP_DISP_QUANT_NONE, \
        .combine_quant = NCCL_EP_COMB_QUANT_NONE, \
        .recv_topk_idx_type = NCCL_EP_EXPERT_ID_AUTO, \
        .dispatch_in_datatype = ncclBfloat16, \
        .return_in_datatype = ncclBfloat16, \
        .combine_out_datatype = ncclBfloat16, \
        .recv_out_policy = NCCL_EP_DEV_RECV_OUT_CONTIGUOUS, \
        .requested_waves_in_flight = 1u \
    })

#define NCCL_EP_DEV_HANDLE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpDevHandleConfig_t))

#define NCCL_EP_DEV_HANDLE_CONFIG_V1_LAST_FIELD padding_v1
#define NCCL_EP_DEV_HANDLE_CONFIG_V1_SIZE 208u

#define NCCL_EP_DEV_HANDLE_CONFIG_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpDevHandleConfig_t, NCCL_EP_DEV_HANDLE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpDevHandleConfig_t, NCCL_EP_DEV_HANDLE_CONFIG, 1);

// Dispatch kernel family reported in ncclEpDevHandleInfo_t::dispatch_algo.
// NONE means no plan was selected. Preparation fails if it cannot select a usable plan.
typedef enum {
    NCCL_EP_DEV_DISPATCH_ALGO_NONE = 0,
    NCCL_EP_DEV_DISPATCH_ALGO_GENERAL = 1,          // general LL dispatch
    NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT = 2,      // general dispatch over counted fabric transport
    NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT = 3,         // rank-major NVLink-only SIMT send
    NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA = 4,          // rank-major NVLink-only TMA send
    NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA = 5,          // CFT LSA dispatch, uncounted payload
    NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT = 6,  // CFT LSA compact counted dispatch (always zero copy)
    NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL = 7,    // hierarchical Dispatch with direct or relay delivery
} ncclEpDevDispatchAlgo_t;

// Combine kernel family reported in ncclEpDevHandleInfo_t::combine_algo.
// NONE means no plan was selected. Preparation fails if it cannot select a usable plan.
typedef enum {
    NCCL_EP_DEV_COMBINE_ALGO_NONE = 0,
    NCCL_EP_DEV_COMBINE_ALGO_GENERAL = 1,
    NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED = 2,
    NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED = 3,
    NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO = 4,     // per-wave pick between 2-sided and 1-sided
    NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT = 5,  // 2-sided Lamport
    NCCL_EP_DEV_COMBINE_ALGO_CFT_RM = 6,       // counted fabric Return and rank-major reduction
} ncclEpDevCombineAlgo_t;

// Row type used for Device specialization. FP16 and BF16 are distinct.
// Both one-byte FP8 formats use the FP8 specialization.
typedef enum {
    NCCL_EP_DEV_ROW_BF16 = 0,
    NCCL_EP_DEV_ROW_FP16 = 1,
    NCCL_EP_DEV_ROW_FP32 = 2,
    NCCL_EP_DEV_ROW_FP8 = 3,  // 1-byte rows (ncclFloat8e4m3, ncclFloat8e5m2)
    NCCL_EP_DEV_ROW_FP4 = 4,  // ncclFloat4x2
} ncclEpDevRowType_t;

// The experts and tokens this rank owns: both (EP), or under AFD (num_attn_ranks > 0) tokens only
// (an attention rank) or experts only (an FFN rank).
typedef enum {
    NCCL_EP_DEV_RANK_ROLE_EP = 0,
    NCCL_EP_DEV_RANK_ROLE_ATTN = 1,
    NCCL_EP_DEV_RANK_ROLE_FFN = 2,
} ncclEpDevRankRole_t;

// Streaming Return: off, within one NVLink team, or with network peers.
typedef enum {
    NCCL_EP_DEV_STREAMING_OFF = 0,
    NCCL_EP_DEV_STREAMING_NVLINK = 1,
    NCCL_EP_DEV_STREAMING_NET = 2,
} ncclEpDevStreaming_t;

// Resolved shape, formats, execution geometry and variant of a prepared device handle.
typedef struct {
    unsigned int size;  // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves

    // Shape.
    unsigned int hidden;
    unsigned int topk;
    unsigned int num_ranks;
    unsigned int num_local_experts;
    unsigned int num_tokens; // the parent's num_tokens at preparation
    unsigned int max_tokens_per_rank;
    // Formats
    ncclEpLayout_t layout;
    ncclDataType_t dispatch_in_datatype;
    ncclDataType_t return_in_datatype;
    ncclDataType_t combine_out_datatype;
    unsigned int routing_index_bytes;  // bytes per element of the parent's topk_idx at preparation
    unsigned int output_element_bytes; // bytes per element of combine_out

    // Quantization.
    ncclEpDispQuant_t dispatch_quant;
    ncclEpCombQuant_t combine_quant;
    ncclDataType_t scale_datatype;  // dtype of recv_out_scales (INDEXED: of each row's scales); FP32 when none
    unsigned int scales_per_token;  // per row, in recv_out_scales or (INDEXED) after its hidden elements; 0 if none
    unsigned int dispatch_round_scale;
    // Execution
    unsigned int threads_per_cta;
    unsigned int dispatch_ctas;
    unsigned int recv_ctas;
    unsigned int return_ctas;
    unsigned int combine_ctas;
    size_t shared_memory_bytes; // dynamic shared memory of a kernel that runs every device call's role

    // Overlap.
    unsigned int recv_tile_tokens;
    unsigned int streaming_return;
    unsigned int waves_in_flight; // maximum outstanding EP waves, identical on every rank

    // Receive mode and peer topology.
    unsigned int has_fabric_peers; // 1 when some peer is outside this rank's NVLink (LSA) team
    ncclEpDevRecvOutPolicy_t recv_out_policy;

    // Device-call variant. Inapplicable fields are zero.
    ncclEpDevDispatchAlgo_t dispatch_algo;
    ncclEpDevCombineAlgo_t combine_algo;
    ncclEpDevRowType_t dispatch_row_type;
    ncclEpDevRowType_t combine_row_type;
    ncclEpDevRankRole_t rank_role;
    ncclEpDevStreaming_t streaming;
    unsigned int dispatch_zero_copy;      // peers write recv_out in place where eligible
    unsigned int dispatch_one_word;       // CFT_LSA: a Dispatch CTA's tokens fit one token-mask word
    unsigned int dispatch_lamport_header; // CFT_LSA_COMPACT: the receive polls Lamport headers
    unsigned int dispatch_records_dst;   // LSA_SIMT, LSA_TMA: records the destinations a 1-sided combine reads

    // Compact CFT has S = dispatch_dest_split shares per token. With D = dispatch_ctas,
    // worker w < D - 1 sends row s / S for shares s = w, w + (D - 1), ... below num_tokens * S.
    // Up to S workers read one row. Call worker D - 1 too, although it sends no rows.
    // Other algorithms report S = 1.
    unsigned int dispatch_dest_split;
} ncclEpDevHandleInfo_t;

#define NCCL_EP_DEV_HANDLE_INFO_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpDevHandleInfo_t, NCCL_EP_MAGIC)

#define NCCL_EP_DEV_HANDLE_INFO_SIZE ((unsigned int)sizeof(ncclEpDevHandleInfo_t))

#define NCCL_EP_DEV_HANDLE_INFO_V1_LAST_FIELD dispatch_dest_split
#define NCCL_EP_DEV_HANDLE_INFO_V1_SIZE 168u

#define NCCL_EP_DEV_HANDLE_INFO_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpDevHandleInfo_t, NCCL_EP_DEV_HANDLE_INFO);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpDevHandleInfo_t, NCCL_EP_DEV_HANDLE_INFO, 1);

// Device operations, each with its own warp, barrier and shared-memory needs.
// RELEASE covers both ReleaseMetadata and ReleaseStaging.
typedef enum {
    NCCL_EP_DEV_DISPATCH = 0,
    NCCL_EP_DEV_RECV = 1,
    NCCL_EP_DEV_RETURN = 2,
    NCCL_EP_DEV_COMBINE = 3,
    NCCL_EP_DEV_RELEASE = 4,
} ncclEpDevOperation_t;

// The warps of one CTA that run a device operation. Concurrent groups in the
// same CTA need disjoint named barrier ranges, including application barriers.
// A zero barrier_base selects the full prepared CTA and requires barrier_count = 0.
// A placed group uses IDs 1 through 15. Its full range must fit, including
// when the query fills in the minimum barrier_count for a zero input.
typedef struct {
    unsigned int first_warp;     // in: where the group starts
    unsigned int num_warps;      // in: how many warps it spans
    unsigned int barrier_base;   // in: first named barrier it may use
    unsigned int threads_per_cta; // in: the CTA it lives in
    size_t shared_memory_bytes;  // 0 asks the requirement; else your capacity
    unsigned int barrier_count;  // 0 asks the requirement; else your capacity
} ncclEpDevWarpGroupConfig_t;

// Collective on the parent's fixed-membership group. The parent must have routing set.
// For GENERAL STORE, disable NCCL_EP_LL_CFT and NCCL_EP_LL_HIER_DISPATCH.
// If set, NCCL_EP_DISPATCH_LSA and NCCL_EP_COMBINE_LSA must select universal.
// With CFT the caller must supply valid routes on every Dispatch, including
// graph replays. IDs must fit in signed 32 bits. Use -1 for a dropped route
// and [0, num_experts) for active routes. Preparation and Dispatch do not
// validate these values. An invalid ID can index outside peer storage.
// If prepare returns ncclUnhandledCudaError, coordinate a communicator abort
// across ranks before retrying with a new communicator and EP group.
// Order every worker of a role before reentering that role for the next wave.
// The descriptor is parent-owned. On failure *device_handle is null.
// Call outside CUDA graph capture and serialize with group mutations.
// Retire all waves and finish all descriptor users before destroying the parent.
// For a recoverable failed wave, complete local EP work before ncclEpMaskClean.
// Poll ncclEpGetAsyncError while waiting for failed submissions to finish.
// A stalled local copy engine requires aborting the affected device work.
// On terminal failure the application or runtime must stop all affected ranks.
// Restart with a new communicator and EP group. A local error does not mean
// peers have stopped accessing the group's buffers.
ncclResult_t ncclEpPrepareDevHandle(
    const ncclEpDevHandle_t** device_handle,
    ncclEpHandle_t parent,
    const ncclEpDevHandleConfig_t* config,
    cudaStream_t stream);

// Local query. Initialize info with NCCL_EP_DEV_HANDLE_INFO_INIT.
ncclResult_t ncclEpGetDevHandleInfo(
    ncclEpHandle_t parent,
    const ncclEpDevHandle_t* device_handle,
    ncclEpDevHandleInfo_t* info);

// Local query. A zero-initialized config asks for the default whole CTA.
// To check another whole CTA, set threads_per_cta and num_warps covering
// every thread and leave first_warp, barrier_base and barrier_count zero.
// Hierarchical channel Return and Combine can use this for a different
// width from Dispatch. Launch the whole-CTA overload after a successful query.
// Explicit placement preserves capacities that satisfy the operation.
// On failure, config is unchanged.
ncclResult_t ncclEpQueryDevGeometry(
    ncclEpHandle_t parent,
    const ncclEpDevHandle_t* device_handle,
    ncclEpDevOperation_t operation,
    ncclEpDevWarpGroupConfig_t* config);

#ifdef __cplusplus
}
#endif
