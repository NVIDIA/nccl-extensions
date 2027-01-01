/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <cuda.h>
#include <nccl.h>
#include "nccl_ep/ep_enums.h"

#ifdef __cplusplus
extern "C" {
#endif

// Library release version. These are the single source of truth — the
// build system (CMake + Makefile) parses them from this header to set the
// shared library's VERSION/SOVERSION (libnccl_ep.so.MAJOR.MINOR.PATCH with
// a libnccl_ep.so.MAJOR soname symlink).
#define NCCL_EP_MAJOR 0
#define NCCL_EP_MINOR 4
#define NCCL_EP_PATCH 0

// Packed version code: MAJOR*10000 + MINOR*100 + PATCH. Mirrors NCCL_VERSION_CODE.
#define NCCL_EP_VERSION_CODE (NCCL_EP_MAJOR * 10000 + NCCL_EP_MINOR * 100 + NCCL_EP_PATCH)

// ============================================================================
// ABI + API versioning
//
// Every independently passed public struct starts with the same fields:
//
//   unsigned int size;
//   unsigned int magic;
//
// ncclEpGroupConfig_t additionally carries `unsigned int version`
// (= NCCL_EP_API_VERSION) for feature-level compatibility checks.
//
// Structs are append-only. A library accepts any struct at least as large as
// the frozen V1 boundary, reads only fields covered by `size`, and ignores a
// future caller's unknown tail. Each released Vn boundary is frozen. When a
// released layout has implicit tail padding, an explicit padding_vN member consumes
// exactly those bytes so a future field cannot occupy them.
//
// Convenience macros NCCL_EP_xxx_INIT expand to compound literals that pre-fill
// these fields. They work in declaration init, assignment, and expression
// contexts:
//
//   ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
//   inputs.tokens = my_tokens;
//
//   // also valid as a post-declaration assignment / reset:
//   inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
//
// To set additional fields inline, write the compound literal directly:
//
//   inputs = (ncclEpDispatchInputs_t){
//       .size = (unsigned int)sizeof(ncclEpDispatchInputs_t),
//       .magic = NCCL_EP_MAGIC,
//       .tokens = my_tokens,
//   };
// ============================================================================
#define NCCL_EP_API_VERSION 7
#define NCCL_EP_MAGIC 0xC00FFFEEu

#define NCCL_EP_STRUCT_INIT(type_, magic_) \
    ((type_){ \
        .size = (unsigned int)sizeof(type_), \
        .magic = (magic_) \
    })

#define NCCL_EP_FIELD_END(type_, field_) \
    ((unsigned int)(offsetof(type_, field_) + sizeof(((type_*)0)->field_)))

#define NCCL_EP_HAS_FIELD(ptr_, type_, field_) \
    ((ptr_) != NULL && (ptr_)->size >= NCCL_EP_FIELD_END(type_, field_))

#if defined(__cplusplus)
#define NCCL_EP_STATIC_ASSERT(cond_, msg_) static_assert((cond_), msg_)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define NCCL_EP_STATIC_ASSERT(cond_, msg_) _Static_assert((cond_), msg_)
#else
#define NCCL_EP_STATIC_ASSERT(cond_, msg_)
#endif

#define NCCL_EP_STATIC_ASSERT_STRUCT_ABI_IMPL_(type_, base_, current_version_) \
    NCCL_EP_STATIC_ASSERT( \
        (current_version_) <= NCCL_EP_API_VERSION, \
        #base_ "_CURRENT_VERSION exceeds current ABI version. Please bump the NCCL_EP_API_VERSION to " #current_version_); \
    NCCL_EP_STATIC_ASSERT( \
        offsetof(type_, size) == 0, \
        #type_ " size must be the first member"); \
    NCCL_EP_STATIC_ASSERT( \
        offsetof(type_, magic) == NCCL_EP_FIELD_END(type_, size), \
        #type_ " magic must immediately follow size"); \
    NCCL_EP_STATIC_ASSERT( \
        sizeof(type_) == base_ ## _V ## current_version_ ## _SIZE, \
        #type_ " current size does not match current ABI size")

#define NCCL_EP_STATIC_ASSERT_STRUCT_ABI_EXPAND_(type_, base_, current_version_) \
    NCCL_EP_STATIC_ASSERT_STRUCT_ABI_IMPL_(type_, base_, current_version_)

#define NCCL_EP_STATIC_ASSERT_STRUCT_ABI(type_, base_) \
    NCCL_EP_STATIC_ASSERT_STRUCT_ABI_EXPAND_( \
        type_, base_, base_ ## _CURRENT_VERSION)

#define NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(type_, base_, version_) \
    NCCL_EP_STATIC_ASSERT( \
        (version_) <= NCCL_EP_API_VERSION, \
        #type_ " boundary version exceeds current ABI version. Please bump the NCCL_EP_API_VERSION to " #version_); \
    NCCL_EP_STATIC_ASSERT( \
        (version_) <= base_ ## _CURRENT_VERSION, \
        #type_ " boundary version exceeds current type version. Please bump " #base_ "_CURRENT_VERSION"); \
    NCCL_EP_STATIC_ASSERT( \
        NCCL_EP_FIELD_END( \
            type_, \
            base_ ## _V ## version_ ## _LAST_FIELD) == \
            base_ ## _V ## version_ ## _SIZE, \
        #type_ " V" #version_ " ABI boundary changed")

// Return the NCCL_EP_VERSION_CODE of the NCCL EP library in the supplied integer.
// This integer is coded with the MAJOR, MINOR and PATCH level of the library.
//
// Arguments:
//   version - [OUT] Pointer to receive the library's NCCL_EP_VERSION_CODE value
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpGetVersion(int* version);

// N-dimensional tensor descriptor — a lightweight structure
// that can be both allocated by the user and by the NCCL EP library.
//
// Users can declare inline on the stack, as a struct member, or as a global/static object.
// No heap allocation is needed for the descriptor itself.
// In this case, the caller owns the device buffer (data pointer) or NCCL window registration,
// and also the `sizes` array that describes the per-dimension
// extents. Both must outlive any library call that observes this descriptor.
//
// Always initialise with NCCL_EP_TENSOR_INIT then fill fields directly:
//   size_t dims[2] = { N, H };
//   ncclEpTensor_t t = NCCL_EP_TENSOR_INIT;
//   t.ndim = 2; t.datatype = ncclFloat16; t.data = data_ptr; t.sizes = dims;
//
// When all user fields are known up-front, NCCL_EP_TENSOR_INIT_INLINE provides
// the service-field designators for in-place construction via a compound literal:
//
//   size_t dims[2] = { N, H };
//   ncclEpTensor_t t = { NCCL_EP_TENSOR_INIT_INLINE,
//                        .ndim = 2, .datatype = ncclFloat16,
//                        .data = data_ptr, .sizes = dims };
//
// No explicit destruction is needed — the descriptor holds no resources.
//
// NOTE: for the library-allocated tensors, the caller can use ncclEpTensorAlloc.

#define NCCL_EP_TENSOR_MAGIC 0xCAFECAFE
typedef struct ncclEpTensor {
    // NOTE: these fields for internal use only
    unsigned int size;          // = sizeof(ncclEpTensor_t); set by NCCL_EP_TENSOR_INIT
    unsigned int magic;         // Init cookie: NCCL_EP_TENSOR_MAGIC (user-initialised)
                                // or an internal DYNAMIC value (ncclEpTensorAlloc).
                                // 0 = uninitialised; the library rejects such tensors.

    // Fields are set by the user
    unsigned int ndim;          // number of dimensions
    ncclDataType_t datatype;
    void* data;                 // device pointer (NULL for window-backed tensors until resolved)
    ncclWindow_t win_hdl;       // NCCL window handle (NULL for plain device-pointer tensors)
    uint64_t win_offset;        // byte offset within win_hdl
    size_t* sizes;              // caller-owned array of length `ndim`, per-dimension sizes
} ncclEpTensor_t;

// Static tensor initializer
#define NCCL_EP_TENSOR_INIT_INLINE .size = (unsigned int)sizeof(ncclEpTensor_t), .magic = NCCL_EP_TENSOR_MAGIC
#define NCCL_EP_TENSOR_INIT ((ncclEpTensor_t){NCCL_EP_TENSOR_INIT_INLINE})

#define NCCL_EP_TENSOR_SIZE ((unsigned int)sizeof(ncclEpTensor_t))

#define NCCL_EP_TENSOR_V1_LAST_FIELD sizes
#define NCCL_EP_TENSOR_V1_SIZE 48u

#define NCCL_EP_TENSOR_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpTensor_t, NCCL_EP_TENSOR);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpTensor_t, NCCL_EP_TENSOR, 1);

// Allocation configuration for future extensions of ncclEpTensorAlloc.
// Callers should either pass NULL (defaults) or initialise via
// NCCL_EP_TENSOR_ALLOC_CONFIG_INIT.
typedef struct {
    unsigned int size;  // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
} ncclEpTensorAllocConfig_t;

#define NCCL_EP_TENSOR_ALLOC_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpTensorAllocConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_TENSOR_ALLOC_CONFIG_SIZE ((unsigned int)sizeof(ncclEpTensorAllocConfig_t))

#define NCCL_EP_TENSOR_ALLOC_CONFIG_V1_LAST_FIELD magic
#define NCCL_EP_TENSOR_ALLOC_CONFIG_V1_SIZE 8u

#define NCCL_EP_TENSOR_ALLOC_CONFIG_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpTensorAllocConfig_t, NCCL_EP_TENSOR_ALLOC_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpTensorAllocConfig_t, NCCL_EP_TENSOR_ALLOC_CONFIG, 1);

// Allocate a tensor descriptor sufficient to represent the requested shape.
//
// Arguments:
//   tensor   - [OUT] On success, receives a pointer to the new descriptor.
//   ndim     - [IN]  Number of dimensions (> 0).
//   datatype - [IN]  Element type.
//   sizes    - [IN]  Array of `ndim` dimension sizes.
//   config   - [IN]  Optional allocation configuration. NULL = defaults.
//
// Returns: ncclResult_t error code.
ncclResult_t ncclEpTensorAlloc(
    ncclEpTensor_t** tensor,
    unsigned int ndim,
    ncclDataType_t datatype,
    const size_t* sizes,
    const ncclEpTensorAllocConfig_t* config);

// Release a descriptor previously returned by ncclEpTensorAlloc.
//
// Arguments:
//   tensor - [IN] Pointer returned by ncclEpTensorAlloc. NULL is accepted.
//
// Returns: ncclResult_t error code.
ncclResult_t ncclEpTensorDestroy(ncclEpTensor_t* tensor);

// Allocator and free function pointer types.
// context is the value stored in ncclEpAllocConfig_t::context and is forwarded unchanged
// on every call.
typedef cudaError_t (*ncclEpAllocFn_t)(void** ptr, size_t size, void* context);
typedef cudaError_t (*ncclEpFreeFn_t)(void* ptr, void* context);

// Device memory allocator configuration embedded in ncclEpGroupConfig_t.
typedef struct {
    // Optional custom device memory allocator (NULL for default cudaMalloc).
    // Returned pointers must be at least 16-byte aligned.
    ncclEpAllocFn_t alloc_fn;
    // Optional custom device memory free function (NULL for default cudaFree).
    ncclEpFreeFn_t free_fn;
    // Opaque pointer forwarded verbatim to every alloc_fn/free_fn call.
    void* context;
} ncclEpAllocConfig_t;

// EP group configuration structure
typedef struct {
    unsigned int size;                   // = sizeof(this struct); first field, never moves
    unsigned int magic;                  // = NCCL_EP_MAGIC; second field, never moves
    unsigned int version;                // = NCCL_EP_API_VERSION; caller's feature-set version
    ncclEpAlgorithm_t algorithm;         // low_latency or high_throughput
    // Number of experts (required). In elasticity mode, set it to max_num_ranks * experts per rank.
    unsigned int num_experts;
    // Maximum number of tokens any single rank will dispatch. Must be the same across all ranks.
    // REQUIRED for both LL and HT modes (must be > 0).
    unsigned int max_dispatch_tokens_per_rank;
    // Maximum number of tokens any single rank will receive.
    //   HT: explicit value must be >= max_dispatch_tokens_per_rank. If you use
    //   the Expert-Major layout, this size must account for the possibility of
    //   duplicating a token to multiple local experts.
    //   HT AUTO/0 enables eager mode: the library derives its internal bound
    //   and the caller sizes dispatch recv buffers to the actual recv count of
    //   the current routing (see ncclEpLayoutInfo_t::recv_total_counter). Eager
    //   mode does not support NCCL_EP_OVERFLOW_DROP or CUDA Graph capture of
    //   ncclEpDispatch.
    //   LL: unused. LL buffers are always sized automatically, pass NCCL_EP_AUTO.
    unsigned int max_recv_tokens_per_rank;
    // Upper bound on token-row bytes per token, covering dispatch and combine.
    // For quantized transmission, quantized token data and scales must fit within this budget.
    // Per-call sizes may be smaller; this is byte-oriented.
    // LL combine returns ncclInvalidArgument if its row exceeds this bound.
    // HT requires this configured upper bound to be a multiple of 16 bytes.
    unsigned int max_token_bytes;
    // RDMA buffer size in bytes for LL mode. Two modes:
    //   - NCCL_EP_AUTO: the library automatically selects the internal
    //     staging buffer size. The buffer allocation/re-allocation  may be
    //     performed lazily in ncclEpInitHandle once all relevant sizing
    //     information is known.
    //   - Explicit positive value: the library allocates exactly that
    //     many bytes at ncclEpCreateGroup time. ncclEpInitHandle returns
    //     ncclInvalidUsage if the requested layout doesn't fit; no
    //     reallocation is ever performed.
    //   LL expert-major handles are sized for the dispatch wire header of the LSA
    //   dispatch kernels (the rank-major header: 8 bytes per top-k entry, 2 for the
    //   handle's own), whichever dispatch kernel runs. An explicit size must hold
    //   that layout. In a CFT group (NCCL_EP_LL_CFT) an expert-major handle runs the
    //   general kernels only and is sized for its own header.
    //     (NOTE: for optimal sizing, a way to query the required size is planned for future release)
    unsigned long int rdma_buffer_size;
    // Multi-LSA HT minimum: 1 + 2 * the widest forward or backward dispatch SMs
    // (AUTO: ORDERED 49, 65 on Rubin; UNORDERED 33). Group resources reserve
    // expert-major capacity even for flat.
    unsigned int num_qp_per_rank;        // Number of QPs per rank (NCCL_EP_AUTO for auto)
    // Number of channels per rank (NCCL_EP_AUTO for auto).
    // In high throughput collectives, each channel occupies 2 SMs
    unsigned int num_channels;
    // Shared maximum number of SMs for dispatch and combine. Retained as the
    // fallback for dispatch_num_sms/combine_num_sms. Default: NCCL_EP_AUTO.
    unsigned int max_num_sms;
    // Device memory allocator; zero-init (all NULL) uses cudaMalloc/cudaFree.
    ncclEpAllocConfig_t alloc;
    // Enable active-mask support for fault tolerance (LL mode only).
    // When enabled, a per-rank mask buffer is allocated. If a remote rank times out
    // during dispatch or combine, it is automatically masked (skipped) rather than
    // causing a GPU trap. The mask can be queried, updated, and cleared via the
    // ncclEpMaskQuery / ncclEpMaskUpdate / ncclEpMaskClean APIs.
    // A host-visible error flag is also set on timeout, pollable via ncclEpGetAsyncError().
    unsigned int enable_mask;
    // Timeout for GPU-side wait loops, in nanoseconds. 0 = use default (~100 s).
    // Can be overridden by the NCCL_EP_TIMEOUT_MS environment variable.
    // Setting too low risks false positives (slow ranks marked as failed).
    uint64_t timeout_ns;
    // Control availability of library-owned dispatch / combine token staging.
    // AUTO and OFF keep staging available, while compatible window-backed
    // tensors may still use direct paths. ON requires HT dispatch-output and
    // combine-input token windows. LL supports direct dispatch output and,
    // for QUANT_FWD, can directly write either or both output payloads.
    // With LL CFT dispatch (NCCL_EP_LL_CFT=1) and ON, each dispatch selects
    // output windows registered with NCCL_WIN_CFT_COUNTED. See the CFT rules
    // under QUANT_FWD below and in docs/documentation/zero_copy.md.
    // Peers write an LL zero-copy dispatch output window directly, without
    // waiting for this rank, so the window must hold nothing else between
    // dispatches (for example a combine output). See
    // docs/documentation/zero_copy.md#reusing-memory-across-operations.
    ncclEpZeroCopyMode_t zero_copy;
    // Policy on recv overflow (HT only). Zero-init default = NCCL_EP_OVERFLOW_AUTO
    // (resolves to TRAP). NCCL_EP_OVERFLOW_DROP drops overflowing tokens and continues.
    ncclEpOverflowPolicy_t overflow_policy;
    // Upper bound on per-token top-k across all handles of this group. Optional
    // (0 = unset); required only for HT eager mode with the Expert-Major layout,
    // where it sizes internal buffers. When set, ncclEpInitHandle validates the
    // handle's num_topk against it. A supported positive value also enables
    // AUTO pull-push selection; zero retains push-pull.
    // LL with CFT dispatch: it also sizes the header area of every source in the
    // CFT receive buffer, a layout all ranks share, so it must be the same on
    // every rank (like max_dispatch_tokens_per_rank and max_token_bytes).
    // LL: ncclEpInitHandle rejects a handle above it, and the first allocation
    // of an auto-sized buffer is sized for it, so the buffer does not grow with
    // later handles of a larger top-k. With NCCL_EP_COMBINE_LSA=lamport it also
    // sizes the Lamport landing region (a user-specified rdma_buffer_size must
    // hold it), which then never grows either.
    unsigned int num_topk;
    unsigned char padding_v2[4]; // consumes V2 tail padding; future fields append after it
    // Dispatch SM budget (HT: forward pass). AUTO inherits max_num_sms when set; otherwise HT
    // ORDERED defaults to 16 flat, or 32 on Rubin (SM107) / 24 elsewhere for expert-major, and
    // HT UNORDERED push-pull defaults to 16 for every layout (pull-push keeps ORDERED).
    unsigned int dispatch_num_sms;
    // Combine SM budget (HT: forward pass). AUTO follows dispatch defaults, except HT ORDERED flat
    // uses 32 when max_dispatch_tokens_per_rank >= 8192. NCCL_EP_COMM_SMS overrides dispatch_num_sms and
    // combine_num_sms; NCCL_EP_DISPATCH_SMS / NCCL_EP_COMBINE_SMS override their own field and NCCL_EP_COMM_SMS.
    unsigned int combine_num_sms;
    // HT dispatch/combine flow. All ranks must resolve to the same flow;
    // inconsistent API or environment configuration is unsupported. An
    // explicit value is authoritative. AUTO selects pull/push within a supported
    // single LSA team: at most 128 ranks, num_topk in [1, 32], and at most
    // 65535 experts, without EM duplication overrides. Other cases retain push/pull.
    // MXFP8 combine requires explicit PUSH_PULL with expert-major local-permute;
    // PULL_PUSH returns ncclInvalidArgument for that recipe. NCCL_EP_HT_PULL_PUSH
    // overrides AUTO (0 = push/pull, 1 = pull/push).
    // PUSH_PULL and PULL_PUSH support flat and expert-major layouts;
    // PULL_PUSH requires a single LSA domain.
    ncclEpHtFlow_t ht_flow;
    // HT metadata exchange. All ranks must resolve to the same policy;
    // inconsistent API or environment configuration is unsupported. An
    // explicit policy is authoritative. AUTO permits legacy environment
    // overrides, fuses with dispatch when supported, and keeps existing
    // fallbacks otherwise. REQUIRE_FUSED rejects handles/calls that need
    // early exchange or scan; FORCE_SCAN selects the legacy scan path.
    ncclEpMetaExchangePolicy_t meta_exchange_policy;
    // AFD (Attention-FFN Disaggregation), universal LL kernel only. Ranks
    // [0, num_attn_ranks) own source tokens; remaining ranks own all experts.
    // AFD requires num_experts > communicator ranks and supports only unquantized
    // dispatch/combine recipes. Zero preserves classic EP.
    unsigned int num_attn_ranks;
    unsigned char padding_v4[4];
    // HT backward dispatch SMs; AUTO inherits forward per layout. LL ignores it.
    // Must resolve identically on all ranks. NCCL_EP_COMM_SMS, then NCCL_EP_DISPATCH_BWD_SMS, override it.
    unsigned int dispatch_bwd_num_sms;
    // HT backward combine SMs; AUTO inherits forward. LL ignores it.
    // Same rules as dispatch_bwd_num_sms; NCCL_EP_COMBINE_BWD_SMS overrides it.
    unsigned int combine_bwd_num_sms;
    // Elastic LL EP: the most ranks the group can ever have. Ignored unless
    // elasticity_mode = NCCL_EP_ELASTICITY_ON.
    unsigned int max_num_ranks;
    // Enable elastic membership (LL mode only). Default: NCCL_EP_ELASTICITY_OFF.
    // When ON, the group can change membership without being recreated.
    // Requires enable_mask = 1, max_num_ranks, an explicit rdma_buffer_size,
    // num_attn_ranks = 0, and zero_copy != NCCL_EP_ZERO_COPY_ON. With
    // NCCL_EP_COMBINE_LSA=lamport, num_topk is also required. Dispatch and
    // combine reject window-backed tensors.
    ncclEpElasticityMode_t elasticity_mode;
} ncclEpGroupConfig_t;

#define NCCL_EP_GROUP_CONFIG_INIT \
    ((ncclEpGroupConfig_t){ \
        .size = (unsigned int)sizeof(ncclEpGroupConfig_t), \
        .magic = NCCL_EP_MAGIC, \
        .version = NCCL_EP_API_VERSION \
    })

#define NCCL_EP_GROUP_CONFIG_SIZE ((unsigned int)sizeof(ncclEpGroupConfig_t))

#define NCCL_EP_GROUP_CONFIG_V1_LAST_FIELD timeout_ns
#define NCCL_EP_GROUP_CONFIG_V1_SIZE 96u
#define NCCL_EP_GROUP_CONFIG_V2_LAST_FIELD padding_v2
#define NCCL_EP_GROUP_CONFIG_V2_SIZE 112u

#define NCCL_EP_GROUP_CONFIG_V3_LAST_FIELD combine_num_sms
#define NCCL_EP_GROUP_CONFIG_V3_SIZE 120u
#define NCCL_EP_GROUP_CONFIG_V4_LAST_FIELD padding_v4
#define NCCL_EP_GROUP_CONFIG_V4_SIZE 136u
#define NCCL_EP_GROUP_CONFIG_V5_LAST_FIELD combine_bwd_num_sms
#define NCCL_EP_GROUP_CONFIG_V5_SIZE 144u
#define NCCL_EP_GROUP_CONFIG_V6_LAST_FIELD elasticity_mode
#define NCCL_EP_GROUP_CONFIG_V6_SIZE 152u
#define NCCL_EP_GROUP_CONFIG_CURRENT_VERSION 6

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpGroupConfig_t, NCCL_EP_GROUP_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpGroupConfig_t, NCCL_EP_GROUP_CONFIG, 1);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpGroupConfig_t, NCCL_EP_GROUP_CONFIG, 2);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpGroupConfig_t, NCCL_EP_GROUP_CONFIG, 3);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpGroupConfig_t, NCCL_EP_GROUP_CONFIG, 4);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpGroupConfig_t, NCCL_EP_GROUP_CONFIG, 5);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpGroupConfig_t, NCCL_EP_GROUP_CONFIG, 6);

// Opaque type forward declaration
typedef struct ncclEpGroup* ncclEpGroup_t;

// Create an EP group from an NCCL communicator
//   This call is collective and must be invoked by all ranks in the group.
//   If CFT receive-window deregistration fails during rollback, the affected
//   rank receives a cleanup-only group. Complete communicator destruction on
//   all ranks before passing that group to ncclEpGroupDestroy.
//
// Arguments:
//   ep_group   - [OUT] Pointer to newly created EP group
//   comm       - [IN]  Existing NCCL communicator
//   config     - [IN]  Pointer to EP configuration structure.
//
// Returns:
//   ncclResult_t error code

ncclResult_t ncclEpCreateGroup(ncclEpGroup_t* ep_group, ncclComm_t comm, const ncclEpGroupConfig_t* config);

// Destroy an EP group and release associated resources.
//   If a CFT receive or device recovery window fails to deregister, this returns
//   the NCCL error and retains its storage. Finish destroying the communicator on
//   all ranks, then call ncclEpGroupDestroy again on each rank that reported
//   the error. That final release is local.
//   For a group retired by ncclEpGroupLeave or by a barrier timeout in
//   ncclEpGroupFinishResize, the call is local.
//
// Arguments:
//   ep_group     - [IN]  EP group to destroy
//
// Returns:
//   ncclResult_t error code

ncclResult_t ncclEpGroupDestroy(ncclEpGroup_t ep_group);

// Configuration for ncclEpGroupPrepareResize. Pass NULL for defaults, or
// initialise via NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_INIT.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
} ncclEpGroupPrepareResizeConfig_t;

#define NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpGroupPrepareResizeConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpGroupPrepareResizeConfig_t))

#define NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_V1_LAST_FIELD magic
#define NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_V1_SIZE 8u

#define NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpGroupPrepareResizeConfig_t, NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(
    ncclEpGroupPrepareResizeConfig_t, NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG, 1);

// Prepare the new communicator an elasticity-mode group moves to on the next
// ncclEpGroupFinishResize.
//   Collective over new_comm, together with ncclEpGroupJoin on the joining
//   ranks: it returns once every rank of new_comm has called
//   ncclEpGroupPrepareResize or ncclEpGroupJoin. It can run on another thread.
//   Before ncclEpGroupFinishResize is called, including while
//   ncclEpGroupPrepareResize is running, the group stays on its current
//   membership and ncclEpDispatch and ncclEpCombine keep running, eagerly or
//   from CUDA graphs. If new_comm needs new graphs (see
//   ncclEpGroupFinishResize), capture them after ncclEpGroupFinishResize.
//
// Arguments:
//   ep_group - [IN] EP group created with elasticity_mode = NCCL_EP_ELASTICITY_ON
//   new_comm - [IN] Communicator the group moves to; not the group's current one. A rank's comm
//                   rank is its slot, so it has at most max_num_ranks ranks. Its LSA team size
//                   may differ from the current communicator's.
//   config   - [IN] Prepare configuration (see ncclEpGroupPrepareResizeConfig_t). NULL = defaults.
//
// Returns: ncclInvalidArgument if ep_group or new_comm is NULL, or config has
//   a bad size or magic. ncclInvalidUsage if ep_group is not in elasticity
//   mode, is retired, or already has a prepared resize, or if
//   new_comm is the current comm, has more than max_num_ranks ranks,
//   gives this rank a different comm rank, or uses a different GPU. If an
//   NCCL call fails, nothing is prepared.

ncclResult_t ncclEpGroupPrepareResize(
    ncclEpGroup_t ep_group,
    ncclComm_t new_comm,
    const ncclEpGroupPrepareResizeConfig_t* config);

// Configuration for ncclEpGroupFinishResize. Pass NULL for defaults, or
// initialise via NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_INIT.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
} ncclEpGroupFinishResizeConfig_t;

#define NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpGroupFinishResizeConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpGroupFinishResizeConfig_t))

#define NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_V1_LAST_FIELD magic
#define NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_V1_SIZE 8u

#define NCCL_EP_GROUP_FINISH_RESIZE_CONFIG_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpGroupFinishResizeConfig_t, NCCL_EP_GROUP_FINISH_RESIZE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(
    ncclEpGroupFinishResizeConfig_t, NCCL_EP_GROUP_FINISH_RESIZE_CONFIG, 1);

// Complete a membership change on an elasticity-mode group, on a staying or joining rank.
//   Collective: a staying rank first synchronizes stream and joins a device
//   barrier over the old comm, together with the staying ranks'
//   ncclEpGroupFinishResize calls and the leaving ranks' ncclEpGroupLeave;
//   joining ranks have no old comm and skip it. On exit, every rank of the new
//   comm synchronizes stream and joins a device barrier over the new comm.
//   Stream is synchronized before ncclEpGroupFinishResize returns. Does not
//   clear the async error flag (see ncclEpErrorClear).
//
//   If a barrier times out (see timeout_ns), ncclEpGroupFinishResize returns
//   ncclTimeout and retires the group; recovery is not supported. Destroy the
//   group's handles and the group (ncclEpGroupDestroy runs locally), then
//   destroy or abort the comms. Keep the current comm and any prepared comm
//   alive until ncclEpGroupDestroy returns.
//
//   Switches to the prepared comm if there is one, resets internal communication
//   state, and marks all ranks of the group's comm active (unused slots stay
//   masked). On a staying rank, also releases EP's resources on the old comm.
//
//   User contract:
//   - Every rank of the new comm must call ncclEpGroupFinishResize, and every
//     leaving rank must call ncclEpGroupLeave instead. If a leaving rank
//     cannot call ncclEpGroupLeave (it failed), the staying ranks'
//     ncclEpGroupFinishResize calls time out over the old comm.
//   - Before ncclEpGroupFinishResize: stop serving at the same operation
//     boundary across ranks. Complete outstanding send_only operations with
//     ncclEpComplete. If any stream other than stream used the group, sync it
//     (or order it onto stream) before calling ncclEpGroupFinishResize or
//     ncclEpGroupLeave.
//   - CUDA graphs: ranks keep their graphs if both comms have one LSA
//     team, or both have multiple LSA teams. Otherwise, staying ranks must
//     recapture after ncclEpGroupFinishResize, and all ranks of the new comm
//     (staying and joining) must synchronize once recapture finishes (for
//     example, with a framework CPU barrier) so peers do not start LL work and
//     time out during recapture. Joining ranks keep graphs captured during
//     warmup.
//   - After ncclEpGroupFinishResize: route tokens only to active ranks.
//   - Old comm teardown: a staying rank may destroy the old comm once
//     ncclEpGroupFinishResize returns ncclSuccess.
//
// Arguments:
//   ep_group - [IN] EP group created with elasticity_mode = NCCL_EP_ELASTICITY_ON
//   config   - [IN] Configuration (see ncclEpGroupFinishResizeConfig_t). NULL = defaults.
//   stream   - [IN] CUDA stream for GPU work; synchronized before return
//
// Returns: ncclInvalidArgument if ep_group is NULL, or config has a bad size
//   or magic. ncclInvalidUsage if ep_group is not in elasticity mode or is
//   retired. ncclTimeout if a barrier timed out (see above). If the switch
//   succeeds and only releasing EP's resources on the old comm fails, prints
//   a warning and returns ncclSuccess.

ncclResult_t ncclEpGroupFinishResize(
    ncclEpGroup_t ep_group,
    const ncclEpGroupFinishResizeConfig_t* config,
    cudaStream_t stream);

// Configuration for ncclEpGroupLeave. Pass NULL for defaults, or initialise
// via NCCL_EP_GROUP_LEAVE_CONFIG_INIT.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
} ncclEpGroupLeaveConfig_t;

#define NCCL_EP_GROUP_LEAVE_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpGroupLeaveConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_GROUP_LEAVE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpGroupLeaveConfig_t))

#define NCCL_EP_GROUP_LEAVE_CONFIG_V1_LAST_FIELD magic
#define NCCL_EP_GROUP_LEAVE_CONFIG_V1_SIZE 8u

#define NCCL_EP_GROUP_LEAVE_CONFIG_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpGroupLeaveConfig_t, NCCL_EP_GROUP_LEAVE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpGroupLeaveConfig_t, NCCL_EP_GROUP_LEAVE_CONFIG, 1);

// Retire an elasticity-mode group on a leaving rank: one in the current comm
// but not the new one.
//   Collective: synchronizes stream and joins the old comm's device barrier
//   with the staying ranks' ncclEpGroupFinishResize calls. Stream is
//   synchronized before ncclEpGroupLeave returns. The group does not switch
//   comms or reset its state; it is marked retired, so ncclEpGroupDestroy can
//   run locally without the staying ranks. If the barrier times out (see
//   timeout_ns), ncclEpGroupLeave returns ncclTimeout, but the group is
//   retired all the same.
//
//   User contract:
//   - Call it at the switch, where staying and joining ranks call
//     ncclEpGroupFinishResize.
//   - After ncclEpGroupLeave: destroy the group's handles and the group, then
//     the old comm.
//
// Arguments:
//   ep_group - [IN] EP group created with elasticity_mode = NCCL_EP_ELASTICITY_ON
//   config   - [IN] Leave configuration (see ncclEpGroupLeaveConfig_t). NULL = defaults.
//   stream   - [IN] CUDA stream to synchronize before return
//
// Returns: ncclInvalidArgument if ep_group is NULL, or config has a bad size
//   or magic. ncclInvalidUsage if ep_group is not in elasticity mode or is
//   already retired. ncclTimeout if the barrier timed out.

ncclResult_t ncclEpGroupLeave(ncclEpGroup_t ep_group, const ncclEpGroupLeaveConfig_t* config, cudaStream_t stream);

// Create an elasticity-mode group for a rank joining comm.
//   Collective over comm, together with ncclEpGroupPrepareResize on the staying ranks.
//   Only the caller's own slot starts active; the joining rank can warm up alone and capture CUDA graphs,
//   and is fully admitted by ncclEpGroupFinishResize.
//   Do not call ncclEpMaskClean or ncclEpMaskUpdate before ncclEpGroupFinishResize.
//
// Arguments:
//   ep_group - [OUT] New EP group; NULL on failure
//   comm     - [IN]  Communicator to join; the caller's comm rank is its slot
//   config   - [IN]  Same config as the founders', with elasticity_mode = NCCL_EP_ELASTICITY_ON.
//                    A mismatch is undefined behavior.
//
// Returns: ncclInvalidUsage if config breaks an elasticity mode rule or
//   comm has more than max_num_ranks ranks.

ncclResult_t ncclEpGroupJoin(
    ncclEpGroup_t* ep_group,
    ncclComm_t comm,
    const ncclEpGroupConfig_t* config);

// Layout info passed to ncclEpCreateHandle / ncclEpUpdateHandle and ncclEpDispatch.
// Tensor-descriptor fields are optional (NULL = not provided). Each tensor
// field is a pointer to a caller-owned descriptor (stack/static/struct-embedded
// or from ncclEpTensorAlloc).
// HT count mode can publish expert_counters and recv_total_counter during
// Dispatch instead of UpdateHandle. Requesting either output (or EM offsets)
// at UpdateHandle selects early metadata production: all ranks must agree on
// whether any such update-time output is requested. Output buffers are local
// and may differ across ranks. recv_topk_idx_kind alone does not request counts.
typedef struct {
    unsigned int size;                // = sizeof(this struct); first field, never moves
    unsigned int magic;               // = NCCL_EP_MAGIC; second field, never moves
    ncclEpTensor_t* expert_counters;     // 1D [num_local_experts] int32 (or int64 for HT EM)
                                         //   HT (handle time): per-expert recv counts. Flat: unpadded int32.
                                         //                     EM: padded counts (sum equals output slot count).
  //   HT Flat: number of received slots whose recv_topk_idx row names the local expert (a
  //   token routed to several local experts counts once in each). Under
  //   NCCL_EP_OVERFLOW_DROP the handle-time value is pre-drop; the dispatch-time value
  //   (layout_info passed to ncclEpDispatch) is the delivered, post-drop count.
  //   LL/expert-major layout: per-expert received token counts (dispatch time).
    ncclEpTensor_t* src_rank_counters; // 1D [num_ranks] int32 ([max_num_ranks] in elasticity mode)
  //   LL/rank-major and LL/flat layouts only: per-source-rank token counts (dispatch time).
  //   Flat and compact rank-major: the size of each source rank's block; src_rank_offsets has its first row.
  //   On AFD expert ranks, only [0, num_attn_ranks) is written; the remaining
  //   entries are unspecified. AFD attention ranks do not write this tensor.
    ncclEpTensor_t* expert_offsets; // 1D [num_local_experts] or [num_local_experts + 1] int32 or int64
  //   HT (Handle time), expert-major layout only: prefix sum of padded per-expert counts.
  //   With num_local_experts + 1 entries, [num_local_experts] is the exclusive end of the retained
  //   padded rows: the padded total, clamped to max_recv_tokens_per_rank under NCCL_EP_OVERFLOW_DROP
  //   (recv_total_counter keeps the pre-drop total). Longer tensors get no total entry.
  //   Written at handle time and by a forward count-mode dispatch; a backward dispatch writes nothing,
  //   so keep the forward offsets.
  //   Ignored for the Flat layout (no per-expert zones), at handle and dispatch time alike.
    ncclEpTensor_t* recv_total_counter; // 1D [1] int32 or int64
  //   HT (Handle time): scalar total recv token count.
  //     * Flat layout: unpadded.
  //     * Expert-major layout: padded slot total.
  //   LL/flat and LL/compact rank-major layouts (dispatch time): number of received rows, the live prefix
  //   of the outputs. LL handles with fixed blocks ignore the field: dispatch does not write it.
    ncclEpExpertIdKind_t recv_topk_idx_kind; // Numbering of values written to recv_topk_idx.
  //   AUTO (zero-init default): library default; today LOCAL.
  //   LOCAL:  per-rank local expert id, or -1 if not routed.
  //   GLOBAL: wire-format global expert id, or -1 if not routed.
  // Applies to layouts that populate recv_topk_idx (LL rank-major, LL flat, HT flat);
  // ignored by layouts that do not (LL/HT expert-major). AUTO preserves
  // pre-flag callers' behavior on the wire and may shift in a future
  // release without an ABI break; pin LOCAL or GLOBAL for a stable contract.
    unsigned char padding_v2[4]; // consumes V2 tail padding; future fields append after it
    ncclEpTensor_t* src_rank_offsets; // 1D [num_ranks] int32
  //   LL/compact rank-major and LL/flat layouts (dispatch time): first row of each source rank's block.
  //   Compact rank-major: the prefix sum of src_rank_counters. Flat: the blocks are in an unspecified
  //   order, and a source rank without rows gets a row in [0, recv_total_counter]. Since NCCL_EP_API_VERSION 7.
  //   LL handles with fixed blocks ignore the field: dispatch does not write it.
} ncclEpLayoutInfo_t;

#define NCCL_EP_LAYOUT_INFO_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpLayoutInfo_t, NCCL_EP_MAGIC)

#define NCCL_EP_LAYOUT_INFO_SIZE ((unsigned int)sizeof(ncclEpLayoutInfo_t))

#define NCCL_EP_LAYOUT_INFO_V1_LAST_FIELD recv_total_counter
#define NCCL_EP_LAYOUT_INFO_V1_SIZE 40u
#define NCCL_EP_LAYOUT_INFO_V2_LAST_FIELD padding_v2
#define NCCL_EP_LAYOUT_INFO_V2_SIZE 48u
#define NCCL_EP_LAYOUT_INFO_V3_LAST_FIELD src_rank_offsets
#define NCCL_EP_LAYOUT_INFO_V3_SIZE 56u

#define NCCL_EP_LAYOUT_INFO_CURRENT_VERSION 3

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpLayoutInfo_t, NCCL_EP_LAYOUT_INFO);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpLayoutInfo_t, NCCL_EP_LAYOUT_INFO, 1);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpLayoutInfo_t, NCCL_EP_LAYOUT_INFO, 2);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpLayoutInfo_t, NCCL_EP_LAYOUT_INFO, 3);

// Input tensors for ncclEpDispatch.
// All fields except tokens are optional (NULL = not provided). Each field is a
// pointer to a caller-owned descriptor.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    ncclEpTensor_t* tokens; // required; 2D [num_tokens, hidden]
    ncclEpTensor_t* topk_weights; // optional; 2D [num_tokens, top_k]
  //   LL rank-major: FP32 or BF16 routing weights; receive dtype must match.
  //   AFD: required on attention ranks and omitted on expert ranks
  //   HT forward: FP32 routing weights (topk_idx taken from handle)
    ncclEpTensor_t* scales;       // required by QUANT_FWD; caller-provided scales are forwarded
                                  // without conversion (see the recipe contract below)
} ncclEpDispatchInputs_t;

#define NCCL_EP_DISPATCH_INPUTS_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpDispatchInputs_t, NCCL_EP_MAGIC)

#define NCCL_EP_DISPATCH_INPUTS_SIZE ((unsigned int)sizeof(ncclEpDispatchInputs_t))

#define NCCL_EP_DISPATCH_INPUTS_V1_LAST_FIELD scales
#define NCCL_EP_DISPATCH_INPUTS_V1_SIZE 32u

#define NCCL_EP_DISPATCH_INPUTS_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpDispatchInputs_t, NCCL_EP_DISPATCH_INPUTS);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpDispatchInputs_t, NCCL_EP_DISPATCH_INPUTS, 1);

// An ncclEpSignal_t tile dimension that spans the whole output: every row or every hidden column.
#define NCCL_EP_SIGNAL_TILE_FULL 0

// Per-tile int32 readiness flags of an HT expert-major pull-push op, reset to -1 before it: flag[i] == i once tile i
// is complete. A dispatch tile is (tile_rows, FULL), a combine tile (FULL, tile_cols); any other shape is rejected.
// See "Dispatch tile completion" and "Combine readiness signaling" in api_reference.md.
typedef struct {
    unsigned int size;  // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    int tile_rows;            // dispatch: EM rows per tile, a power of two <= 32768 dividing the handle's per-expert
                              // alignment; combine: NCCL_EP_SIGNAL_TILE_FULL
    int tile_cols;            // combine: hidden elements per tile, a positive multiple of the push tile or a divisor
                              // of it in whole 512 bytes; dispatch: NCCL_EP_SIGNAL_TILE_FULL
    ncclEpTensor_t* signal;   // 1D ncclInt32 [>= number of tiles], reset to -1; the producer sets signal[i] = i
} ncclEpSignal_t;

#define NCCL_EP_SIGNAL_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpSignal_t, NCCL_EP_MAGIC)

#define NCCL_EP_SIGNAL_SIZE ((unsigned int)sizeof(ncclEpSignal_t))

#define NCCL_EP_SIGNAL_V1_LAST_FIELD signal
#define NCCL_EP_SIGNAL_V1_SIZE 24u

#define NCCL_EP_SIGNAL_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpSignal_t, NCCL_EP_SIGNAL);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpSignal_t, NCCL_EP_SIGNAL, 1);

// Output tensors for ncclEpDispatch.
// All fields except tokens are optional (NULL = not provided). Each field is a
// pointer to a caller-owned descriptor.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    ncclEpTensor_t* tokens; // required received tokens; omitted on AFD attention ranks
    ncclEpTensor_t* topk_weights; // optional; LL rank-major: input dtype; HT: FP32 received top-k weights
  //   LL rank-major: [num_ranks, recv_tokens_per_rank, top_k] (see ncclEpDispatch)
    ncclEpTensor_t* scales;       // required by recipes that forward or generate scales; received per-token scales
    ncclEpTensor_t* topk_idx; // optional; LL rank-major or HT FLAT: received top-k expert indices
  // Per-slot values are either the local or global expert id, selected via
  // ncclEpLayoutInfo_t::recv_topk_idx_kind (AUTO/LOCAL/GLOBAL; AUTO resolves
  // to LOCAL today). -1 marks slots not routed to this rank.
  // HT compact push: local matches are packed at the start of each row in the
  // source top-k order, paired with their weights; unused columns are -1/zero.
  // Set NCCL_EP_HT_RECV_TOPK_ORDER=expert-ascend before group creation to retain ascending
  // expert order. Dense fallback and pull-push retain their existing behavior.
    ncclEpSignal_t* dispatch_signal; // optional; per-tile completion flags (NULL = off); see ncclEpSignal_t
  // A forward that builds its maps needs ceil(lsa_team_size * ceil(T / 32) / 32) * 4 <= 16384
  // (T = max_dispatch_tokens_per_rank), else ncclInvalidArgument.
} ncclEpDispatchOutputs_t;

#define NCCL_EP_DISPATCH_OUTPUTS_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpDispatchOutputs_t, NCCL_EP_MAGIC)

#define NCCL_EP_DISPATCH_OUTPUTS_SIZE ((unsigned int)sizeof(ncclEpDispatchOutputs_t))

#define NCCL_EP_DISPATCH_OUTPUTS_V1_LAST_FIELD topk_idx
#define NCCL_EP_DISPATCH_OUTPUTS_V1_SIZE 40u
#define NCCL_EP_DISPATCH_OUTPUTS_V2_LAST_FIELD dispatch_signal
#define NCCL_EP_DISPATCH_OUTPUTS_V2_SIZE 48u

#define NCCL_EP_DISPATCH_OUTPUTS_CURRENT_VERSION 2

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpDispatchOutputs_t, NCCL_EP_DISPATCH_OUTPUTS);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpDispatchOutputs_t, NCCL_EP_DISPATCH_OUTPUTS, 1);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpDispatchOutputs_t, NCCL_EP_DISPATCH_OUTPUTS, 2);

// Input tensors for ncclEpCombine.
// All fields except tokens are optional (NULL = not provided). Each field is a
// pointer to a caller-owned descriptor.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    ncclEpTensor_t* tokens; // required post-expert activations; omitted on AFD attention ranks
    ncclEpTensor_t* topk_weights; // optional; HT backward combine only, ncclFloat32:
  //   expert-major 1D [N(r)] (one weight per received row), FLAT 2D [N(r), top_k]
    // Optional; recipe-dependent:
    // - NCCL_EP_COMB_QUANT_NONE / NCCL_EP_COMB_QUANT_MXFP8 / NCCL_EP_COMB_QUANT_NVFP4:
    //   must be NULL. MXFP8 generates E8M0 block scales internally; NVFP4 derives its
    //   per-row global scales internally.
    ncclEpTensor_t* scales;
    ncclEpSignal_t* combine_signal; // optional; per-chunk readiness flags of tokens (NULL = off)
} ncclEpCombineInputs_t;

#define NCCL_EP_COMBINE_INPUTS_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpCombineInputs_t, NCCL_EP_MAGIC)

#define NCCL_EP_COMBINE_INPUTS_SIZE ((unsigned int)sizeof(ncclEpCombineInputs_t))

#define NCCL_EP_COMBINE_INPUTS_V1_LAST_FIELD topk_weights
#define NCCL_EP_COMBINE_INPUTS_V1_SIZE 24u
#define NCCL_EP_COMBINE_INPUTS_V2_LAST_FIELD scales
#define NCCL_EP_COMBINE_INPUTS_V2_SIZE 32u
#define NCCL_EP_COMBINE_INPUTS_V3_LAST_FIELD combine_signal
#define NCCL_EP_COMBINE_INPUTS_V3_SIZE 40u

#define NCCL_EP_COMBINE_INPUTS_CURRENT_VERSION 3

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpCombineInputs_t, NCCL_EP_COMBINE_INPUTS);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpCombineInputs_t, NCCL_EP_COMBINE_INPUTS, 1);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpCombineInputs_t, NCCL_EP_COMBINE_INPUTS, 2);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpCombineInputs_t, NCCL_EP_COMBINE_INPUTS, 3);

// Output tensors for ncclEpCombine.
// All fields except tokens are optional (NULL = not provided). Each field is a
// pointer to a caller-owned descriptor.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    ncclEpTensor_t* tokens; // required; combined output in original token order
    ncclEpTensor_t* topk_weights; // optional; 2D [num_tokens, top_k]
  //   LL expert-major: FP32 or BF16 routing weights; reduction uses FP32.
  //   HT backward: FP32 combined routing weights output
} ncclEpCombineOutputs_t;

#define NCCL_EP_COMBINE_OUTPUTS_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpCombineOutputs_t, NCCL_EP_MAGIC)

#define NCCL_EP_COMBINE_OUTPUTS_SIZE ((unsigned int)sizeof(ncclEpCombineOutputs_t))

#define NCCL_EP_COMBINE_OUTPUTS_V1_LAST_FIELD topk_weights
#define NCCL_EP_COMBINE_OUTPUTS_V1_SIZE 24u

#define NCCL_EP_COMBINE_OUTPUTS_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpCombineOutputs_t, NCCL_EP_COMBINE_OUTPUTS);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpCombineOutputs_t, NCCL_EP_COMBINE_OUTPUTS, 1);

// Opaque type forward declaration
typedef struct ncclEpHandle* ncclEpHandle_t;
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
  // HT expert-major only: per-expert zone alignment in tokens (pow2; 0/1 = no padding).
  // Padded slots are zero-filled by dispatch. In eager mode, handle creation returns
  // ncclInvalidArgument if the padded recv bound exceeds INT32_MAX rows.
    size_t dispatch_output_per_expert_alignment;
  // LL rank-major only: non-zero selects the compact rank-major output. The blocks of the source ranks
  // are back to back from row 0 in ascending source-rank order instead of at fixed strides; see
  // ncclEpDispatch. Staged output only. Every rank must pass the same value: it is part of the kernel
  // selection, and a mismatch is not detected. Handle creation returns ncclInvalidArgument for another mode or
  // layout or with an attention-FFN split. Zero keeps the fixed blocks. Since NCCL_EP_API_VERSION 7: an
  // older library ignores the field and refuses the 2D outputs at ncclEpDispatch (ncclInvalidArgument).
    unsigned int dispatch_output_compact;
    unsigned char padding_v2[4]; // consumes V2 tail padding; future fields append after it
} ncclEpHandleConfig_t;

#define NCCL_EP_HANDLE_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpHandleConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_HANDLE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpHandleConfig_t))

#define NCCL_EP_HANDLE_CONFIG_V1_LAST_FIELD dispatch_output_per_expert_alignment
#define NCCL_EP_HANDLE_CONFIG_V1_SIZE 16u
#define NCCL_EP_HANDLE_CONFIG_V2_LAST_FIELD padding_v2
#define NCCL_EP_HANDLE_CONFIG_V2_SIZE 24u

#define NCCL_EP_HANDLE_CONFIG_CURRENT_VERSION 2

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpHandleConfig_t, NCCL_EP_HANDLE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpHandleConfig_t, NCCL_EP_HANDLE_CONFIG, 1);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpHandleConfig_t, NCCL_EP_HANDLE_CONFIG, 2);

// Per-step options for ncclEpUpdateHandleEx.
typedef struct {
    unsigned int size;
    unsigned int magic;
    // Zero (the default) uses the group capacity. A positive bound must cover
    // the local routing rows and fit within the group capacity.
    // Callers must pass the same positive bound on all ranks for the step.
    // In LL, the resolved bound sets the slot pitch for the dispatch output
    // and corresponding combine input.
    // With LL CFT Lamport headers enabled, this bound can also select the
    // wire format. Disagreement can cause a timeout or stale metadata.
    int max_num_tokens;
} ncclEpHandleUpdateConfig_t;

#define NCCL_EP_HANDLE_UPDATE_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpHandleUpdateConfig_t, NCCL_EP_MAGIC)
#define NCCL_EP_HANDLE_UPDATE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpHandleUpdateConfig_t))
#define NCCL_EP_HANDLE_UPDATE_CONFIG_V1_LAST_FIELD max_num_tokens
#define NCCL_EP_HANDLE_UPDATE_CONFIG_V1_SIZE 12u
#define NCCL_EP_HANDLE_UPDATE_CONFIG_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpHandleUpdateConfig_t, NCCL_EP_HANDLE_UPDATE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpHandleUpdateConfig_t, NCCL_EP_HANDLE_UPDATE_CONFIG, 1);

// Host metadata needed to import an already-prepared HT handle buffer.
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    int num_tokens;
    int num_topk;
    ncclDataType_t topk_idx_datatype; // ncclInt32 or ncclInt64
} ncclEpHandleState_t;

#define NCCL_EP_HANDLE_STATE_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpHandleState_t, NCCL_EP_MAGIC)

#define NCCL_EP_HANDLE_STATE_SIZE ((unsigned int)sizeof(ncclEpHandleState_t))

#define NCCL_EP_HANDLE_STATE_V1_LAST_FIELD topk_idx_datatype
#define NCCL_EP_HANDLE_STATE_V1_SIZE 20u

#define NCCL_EP_HANDLE_STATE_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpHandleState_t, NCCL_EP_HANDLE_STATE);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpHandleState_t, NCCL_EP_HANDLE_STATE, 1);

// Query the device bytes required for a handle's persistent routing state.
// Group-owned update-only scan workspace is allocated lazily by ncclEpInitHandle
// and is not included in size_out.
//
// Arguments:
//   ep_group  - [IN]  A valid EP group
//   layout    - [IN]  Receive buffer layout. Required; must not be NCCL_EP_LAYOUT_UNSET.
//   config    - [IN]  Handle configuration (see ncclEpHandleConfig_t). NULL = defaults.
//   size_out  - [OUT] Required bytes for handle_mem
//   num_topk  - [IN]  Required for LL (> 0); optional for HT
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpHandleMemSize(
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    size_t* size_out,
    int num_topk);

// Create and initialize EP handle.
// Must be called before the first ncclEpDispatch/ncclEpCombine.
//
// NOTE: the impact of auto-sizing of internal buffers
// (ncclEpGroupConfig_t::rdma_buffer_size == NCCL_EP_AUTO) or hierarchical LL bank layout changes:
// * collective behaviour: This function MAY be collective and must be called by all ranks
//   in the group in the same order.
// * memory allocation/re-allocation: This function may perform allocation/re-allocation
//   if the new layout/topK requires more memory than the current allocation. All ranks
//   must call this function in lockstep with the same (layout, num_topk).
//   No active communication is allowed between the ranks during this operation.
//   Complete all pending send_only operations on every handle with ncclEpComplete
//   and synchronize their streams on all ranks before LL handle initialization.
// * CUDA graph invalidation: This function must not be included in CUDA graph captures.
//   Destroy and re-capture EP graphs after reallocation or shared bank layout changes.
//
// * Lamport combine (NCCL_EP_COMBINE_LSA=lamport): a handle of either layout whose num_topk exceeds the
//   capacity of the Lamport landing region re-creates the region, which is collective
//   with the same constraints (all ranks in lockstep, nothing in flight, no CUDA graph
//   capture) also with an explicit rdma_buffer_size. The first Lamport handle does it
//   too, unless the group declares ncclEpGroupConfig_t::num_topk. Set that field to the
//   largest num_topk of any handle to avoid it: the region is then created with the
//   group (explicit buffer) or with the first allocation (auto-sized) and never grows.
//
// Use an explicit, sufficiently large rdma_buffer_size if you need to
// avoid reallocation (with the Lamport combine, together with
// ncclEpGroupConfig_t::num_topk). A handle that raises the group's payload bank stride (a larger
// num_topk or the other layout kind) also changes shared bank offsets collectively, as does
// hierarchical LL, requiring matching handle initialization across ranks and graph recapture.
// With an auto-sized buffer, declaring num_topk fixes the stride for one layout kind at the first handle.
// Alternatively, to avoid CUDA graph invalidation, all Handles must be created
// before the beginning of the CUDA graph capture.
//
// handle_mem == NULL:  NCCL EP allocates via alloc_fn; handle owns the memory.
// handle_mem != NULL:  wraps caller-owned 1D ncclUint8 tensor (>= ncclEpHandleMemSize);
//                      handle owns no memory; ncclEpHandleDestroy frees only the struct.
//
// Arguments:
//   handle     - [OUT] Newly created handle
//   ep_group   - [IN]  A valid EP group
//   layout     - [IN]  Receive buffer layout. Required; must not be NCCL_EP_LAYOUT_UNSET.
//   config     - [IN]  Handle configuration (see ncclEpHandleConfig_t). NULL = defaults.
//   num_topk   - [IN]  Required for LL (> 0); pass -1 for HT
//   handle_mem - [IN]  NULL = internal alloc; non-NULL = caller-owned device buffer
//
// Returns: ncclResult_t error code. On failure *handle is set to NULL.

ncclResult_t ncclEpInitHandle(
    ncclEpHandle_t* handle,
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    int num_topk,
    const ncclEpTensor_t* handle_mem // NULL = library allocates internally
);

// Import an HT handle from a caller-owned handle buffer already prepared by
// ncclEpUpdateHandle with matching group, layout, config, and state metadata.
// Local only: no device-state copy, CUDA launch, or metadata scan. Dispatch
// and Combine can use the returned handle without another UpdateHandle.
//
// For forward dispatch: handle_mem may be snapshotted any time after
// ncclEpUpdateHandle completes on the source stream.
//
// For backward dispatch or combine under fused metadata (push-count: expert-major
// local-permute and Flat; pull-count: the pull/push flow; see
// ncclEpDispatch's layout_info notes): handle_mem must be snapshotted after the
// matching forward ncclEpDispatch has completed, with the copy ordered after that
// work. ncclEpUpdateHandle alone does not write the per-token maps that backward
// dispatch and combine read. Otherwise the per-token maps are complete after
// ncclEpUpdateHandle.
//
// Arguments:
//   handle     - [OUT] Newly imported handle
//   ep_group   - [IN]  The EP group used to prepare handle_mem
//   layout     - [IN]  The layout used to prepare handle_mem
//   config     - [IN]  Handle configuration used to prepare handle_mem. NULL = defaults.
//   state      - [IN]  Host metadata describing the prepared state
//   handle_mem - [IN]  Caller-owned prepared 1D ncclUint8 device buffer
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpImportHandle(
    ncclEpHandle_t* handle,
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    const ncclEpHandleState_t* state,
    const ncclEpTensor_t* handle_mem);

// Per-step collective: prepare the handle for the given top-k routing decisions.
// Must be called after ncclEpInitHandle and before ncclEpDispatch.
// LL ranks may bind different local row counts.
// Complete the preceding dispatch/combine round before rebinding.
//
// Arguments:
//   handle             - [IN]  Handle from ncclEpInitHandle
//   topk_idx           - [IN]  [num_tokens, top_k]; ncclInt32 or ncclInt64
//                         A row must not list the same expert twice.
//   layout_info        - [IN/OUT, optional] Named local tensors (NULL = none provided).
//                         See ncclEpLayoutInfo_t for the fields populated at handle time
//                         and the layouts each applies to.
//                         LL mode: must be NULL.
//   stream             - [IN]  CUDA stream
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpUpdateHandle(
    ncclEpHandle_t handle,
    const ncclEpTensor_t* topk_idx,
    const ncclEpLayoutInfo_t* layout_info, // NULL = none
    cudaStream_t stream);

// Create, initialize and bind an EP handle to a given layout and routing decisions.
// Must be called before the first ncclEpDispatch/ncclEpCombine.
// Combines the functionality of ncclEpInitHandle and ncclEpUpdateHandle (see above)
//
// Arguments:
//   handle              - [OUT] Pointer to newly created and initialized EP handle
//   ep_group            - [IN]  A valid EP group
//   layout              - [IN]  Receive buffer layout. Required; must not be NCCL_EP_LAYOUT_UNSET.
//                                HT supports FLAT / EXPERT_MAJOR; LL supports EXPERT_MAJOR / RANK_MAJOR / FLAT.
//   topk_idx            - [IN]  Tensor holding top-K expert indices (routing information)
//                         A row must not list the same expert twice.
//   layout_info         - [IN/OUT, optional] Layout info (see ncclEpLayoutInfo_t). NULL = none.
//                         See ncclEpLayoutInfo_t for the fields populated at handle time
//                         and the layouts each applies to.
//                         LL mode: must be NULL.
//   config              - [IN]  Handle configuration (see ncclEpHandleConfig_t). NULL = defaults.
//   stream              - [IN]  CUDA stream
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpCreateHandle(
    ncclEpHandle_t* handle,
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpTensor_t* topk_idx,
    const ncclEpLayoutInfo_t* layout_info, // NULL = none
    const ncclEpHandleConfig_t* config, // NULL = defaults
    cudaStream_t stream);

// Destroy an EP handle and release all associated resources.
//
// Arguments:
//   handle         - [IN]  EP handle to destroy
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpHandleDestroy(ncclEpHandle_t handle);

// Query the device bytes required for a handle's persistent routing state.
// Group-owned update-only scan workspace is allocated lazily by ncclEpInitHandle
// and is not included in size_out.
//
// Arguments:
//   ep_group  - [IN]  A valid EP group
//   layout    - [IN]  Receive buffer layout. Required; must not be NCCL_EP_LAYOUT_UNSET.
//   config    - [IN]  Handle configuration (see ncclEpHandleConfig_t). NULL = defaults.
//   size_out  - [OUT] Required bytes for handle_mem
//   num_topk  - [IN]  Required for LL (> 0); optional for HT
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpHandleMemSize(
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    size_t* size_out,
    int num_topk);

// Allocate handle buffers; LL initialization may be collective (see above).
// Call ncclEpUpdateHandle before the first ncclEpDispatch/ncclEpCombine.
//
// handle_mem == NULL:  NCCL EP allocates via alloc_fn; handle owns the memory.
// handle_mem != NULL:  wraps caller-owned 1D ncclUint8 tensor (>= ncclEpHandleMemSize);
//                      handle owns no memory; ncclEpHandleDestroy frees only the struct.
//
// Arguments:
//   handle     - [OUT] Newly created handle
//   ep_group   - [IN]  A valid EP group
//   layout     - [IN]  Receive buffer layout. Required; must not be NCCL_EP_LAYOUT_UNSET.
//   config     - [IN]  Handle configuration (see ncclEpHandleConfig_t). NULL = defaults.
//   num_topk   - [IN]  Required for LL (> 0); pass -1 for HT
//   handle_mem - [IN]  NULL = internal alloc; non-NULL = caller-owned device buffer
//
// Returns: ncclResult_t error code. On failure *handle is set to NULL.

ncclResult_t ncclEpInitHandle(
    ncclEpHandle_t* handle,
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    int num_topk,
    const ncclEpTensor_t* handle_mem // NULL = library allocates internally
);

// Per-step collective: prepare the handle for the given top-k routing decisions.
// Must be called after ncclEpInitHandle and before ncclEpDispatch.
//
// Arguments:
//   handle             - [IN]  Handle from ncclEpInitHandle
//   topk_idx           - [IN]  [num_tokens, top_k]; accepts ncclInt32 or ncclInt64.
//                                                   Caller ensures expert ids fit in
//                                                   the chosen width.
//                         A row must not list the same expert twice.
//   layout_info      - [IN/OUT, optional] Named local tensors (NULL = none provided).
//                         See ncclEpLayoutInfo_t for the fields populated at handle time
//                         and the layouts each applies to.
//                         LL mode: must be NULL.
//   stream             - [IN]  CUDA stream
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpUpdateHandle(
    ncclEpHandle_t handle,
    const ncclEpTensor_t* topk_idx,
    const ncclEpLayoutInfo_t* layout_info, // NULL = none
    cudaStream_t stream);

// Like ncclEpUpdateHandle, with an optional upper bound on local routing rows.
// A NULL config or zero bound uses the group capacity. Negative bounds are invalid.
// Validation is local. Cross-rank agreement on a positive bound is the caller's responsibility.
ncclResult_t ncclEpUpdateHandleEx(
    ncclEpHandle_t handle,
    const ncclEpTensor_t* topk_idx,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpHandleUpdateConfig_t* config,
    cudaStream_t stream);

// Dispatch quantization contracts apply to both HT and LL; layouts may differ.
//
// NONE: the token tensor is transported in its declared dtype. Both scales
// tensors must be absent.
//
// QUANT_FWD ("FWD" = the scales are forwarded, i.e. transported as-is rather
// than generated; it is unrelated to the config's FWD/BWD pass_direction, and
// applies to both passes): inputs->tokens and inputs->scales are 2D tensors of
// FP32, FP16, BF16, FP8, or (for tokens only) ncclFloat4x2. Scales may additionally
// use ncclUint8 raw byte storage. Their physical bytes are forwarded without
// conversion. Output dtypes and physical row widths must match their respective
// inputs, round_scales must be zero, and token/scale rows plus their storage
// base (or window offset) must be 16-byte aligned. ncclFloat4x2 is a packed
// pair of logical FP4 values: for logical hidden size H, tokens must have shape
// [tokens, H/2], so H must be even and sizes[1] is H/2 (not H). The 16-byte
// row-alignment rule therefore requires H to be a multiple of 32. EP only
// transports ncclFloat4x2; NCCL collectives still do not support this reserved
// dtype. inputs->scales->sizes[1] is the caller-provided scale-element count
// per token. LL outputs use the documented 3D layout shapes; their token and
// scale outputs can independently be window-backed, except with CFT dispatch
// (NCCL_EP_LL_CFT=1) and zero_copy ON, where both outputs must use windows
// registered with NCCL_WIN_CFT_COUNTED. Tokens and scales may occupy
// separate windows or distinct ranges of one window. On each dispatch, all
// ranks must select the corresponding window and byte offset for each output.
// HT outputs are 2D and impose a both-or-neither window rule; expert-major
// permutation may stage before writing those windows.
//
// DS_FP8E3M4 ("DS" = DeepSeek, whose FP8 recipe this reproduces): LL-only
// internal quantization. The caller supplies BF16 tokens;
// dispatch emits E4M3 token bytes and generated FP32 scales, one per 128 token
// elements. The hidden dimension must be divisible by 512 so the quantized
// payload is 16-byte aligned. inputs->scales must be absent and outputs->scales
// is required.
//
// NONE is zero so a zero-initialized config preserves the unquantized path.
// New recipes must document their HT and LL semantics here, including any
// algorithm-specific support restrictions.
typedef enum {
    NCCL_EP_DISP_QUANT_NONE = 0,
    NCCL_EP_DISP_QUANT_FWD = 1,
    NCCL_EP_DISP_QUANT_DS_FP8E3M4 = 2,
} ncclEpDispQuant_t;

typedef enum {
    NCCL_EP_COMB_QUANT_NONE = 0,
    // EXPERIMENTAL: LL-only BF16 expert-output transport. Its API contract,
    // supported shapes, and numerical behavior may change before graduation.
    // Leave combine inputs->scales NULL to derive FP32 global scales internally.
    // The kernel follows the DeepEP-LL NVFP4 pack/dequantize contract.
    NCCL_EP_COMB_QUANT_NVFP4 = 1,
    // MXFP8: inputs->tokens are BF16 and inputs->scales must be NULL. The library
    // quantizes to FP8 E4M3 + per-block E8M0 block scales (block 32) internally,
    // transports the packed row, and de-quantizes in the FP32 weighted reduction;
    // combine output is BF16. Requires expert-major local-permute path (HT only)
    // and a single LSA team: the packed row is an intra-node NVLink wire format,
    // so a group spanning multiple LSA teams (inter-node) is rejected.
    // Hidden must be a multiple of 512: the packed [FP8 H | E8M0 H/32] row is
    // 16-byte aligned iff H % 512 == 0 (and the scale row is then >= 16 B for TMA).
    // Requires a CUDA 12.8 or newer toolkit: the E8M0 reciprocal-scale conversion
    // uses __nv_fp8_e8m0. The call is rejected on builds made with older toolkits.
    NCCL_EP_COMB_QUANT_MXFP8 = 2,
} ncclEpCombQuant_t;

// EP dispatch configuration structure
typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    unsigned int send_only; // if non-zero, only initiate transfers; requires ncclEpComplete() afterward
                            // Must be the same on all ranks for a given call.
  //   supported for LL mode only; output tensors must still be preallocated
    unsigned int round_scales; // whether to round the scaling factors tensor into a power of 2
    ncclEpPassDir_t pass_direction; // forward (default) or backward pass; HT-only.
  //   FWD requires inputs->topk_weights; BWD forbids it and forbids
  //   outputs->topk_weights / outputs->topk_idx. Other values return
  //   ncclInvalidArgument.
    // New fields must be appended here to keep existing field offsets stable for ABI compatibility.
    ncclEpDispQuant_t quant_recipe; // NONE by default; selects the required scale tensors
} ncclEpDispatchConfig_t;

#define NCCL_EP_DISPATCH_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpDispatchConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_DISPATCH_CONFIG_SIZE ((unsigned int)sizeof(ncclEpDispatchConfig_t))

#define NCCL_EP_DISPATCH_CONFIG_V1_LAST_FIELD pass_direction
#define NCCL_EP_DISPATCH_CONFIG_V1_SIZE 20u
#define NCCL_EP_DISPATCH_CONFIG_V2_LAST_FIELD quant_recipe
#define NCCL_EP_DISPATCH_CONFIG_V2_SIZE 24u

#define NCCL_EP_DISPATCH_CONFIG_CURRENT_VERSION 2

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpDispatchConfig_t, NCCL_EP_DISPATCH_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpDispatchConfig_t, NCCL_EP_DISPATCH_CONFIG, 1);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpDispatchConfig_t, NCCL_EP_DISPATCH_CONFIG, 2);

// Perform EP dispatch
//   * Sends tokens and metadata to the experts according to routing decisions.
//   * This call is collective and must be invoked by all ranks in the group.
//   * HT mode: in one call every rank passes the same token width (hidden and dtype) and
//     the same scale width.
//
// Arguments:
//   handle        - [IN,OUT] EP handle.
//   inputs        - [IN]     Named input tensors (see ncclEpDispatchInputs_t).
//                            inputs->tokens is required for all modes and layouts.
//                            For LL mode (rank-major layout) and HT mode (all layouts, forward pass),
//                            inputs->topk_weights must be provided. AFD expert ranks omit it.
//   outputs       - [IN,OUT] Named preallocated output tensors (see ncclEpDispatchOutputs_t).
//                            outputs->tokens is required except on AFD attention ranks, which omit all
//                            dispatch receive tensors. Other fields depend on the layout and pass direction.
//                            HT mode:
//                              The sizing of the output tensors relies on `num_recv_slots`.
//
//                              Static allocation: `num_recv_slots` is
//                              `max_recv_tokens_per_rank` (see
//                              ncclEpGroupConfig_t::max_recv_tokens_per_rank). Required for
//                              CUDA Graph capturing.
//
//                              Query-then-allocate: `num_recv_slots` is the actual number of
//                              tokens this rank will receive (padded for Expert-major layout).
//                              Obtain the count from the ncclEpLayoutInfo_t::recv_total_counter
//                              scalar tensor supplied to `ncclEpCreateHandle` /
//                              `ncclEpUpdateHandle`; the caller copies it device-to-host and
//                              synchronizes before allocating. The counter serves both layouts:
//                              for expert-major it reports the padded total. The count is readable
//                              in any mode; to size the outputs to it rather than to the worst case,
//                              the group must also be created with
//                              max_recv_tokens_per_rank = NCCL_EP_AUTO.
//
//                              The outputs->tokens tensor shape is [num_recv_slots, hidden].
//
//                              For the forward pass, in addition the following tensor[s] are required:
//                                * Expert-major layout:
//                                  outputs->topk_weights tensor [num_recv_slots] (1D, one weight per slot)
//                                * Flat layout:
//                                  outputs->topk_weights tensor [num_recv_slots, num_topk]
//                                  outputs->topk_idx     tensor [num_recv_slots, num_topk]
//
//                            LL mode:
//                              The set and shapes of the output tokens vary depending on the layout.
//                              In elasticity mode, use max_num_ranks for num_ranks in these shapes.
//                              recv_tokens_per_rank is the positive max_num_tokens from the current
//                              handle update, or max_dispatch_tokens_per_rank with the default.
//                              * Expert-major layout:
//                                requires only outputs->tokens
//                                [local_experts, num_ranks * recv_tokens_per_rank, hidden]
//                                The actual number of tokens received by expert `e` is obtained via
//                                layout_info->expert_counters[`e`] (see below).
//                              * Rank-major layout:
//                                * outputs->tokens [num_ranks, recv_tokens_per_rank, hidden]
//                                * outputs->topk_weights [num_ranks, recv_tokens_per_rank, num_topk]
//                                * outputs->topk_idx [num_ranks, recv_tokens_per_rank, num_topk]
//                                The actual number of tokens received by rank `r` is obtained via
//                                layout_info->src_rank_counters[`r`] (see below).
//                                AFD expert ranks provide all three receive slabs. AFD attention
//                                ranks omit them unless outputs->tokens carries the placeholder
//                                window descriptor required by collective zero-copy registration.
//                              * LL flat layout (since NCCL_EP_API_VERSION 7): the rank-major tensors as 2D
//                                [num_ranks * recv_tokens_per_rank, width]; the received rows
//                                are back to back from row 0 (see NCCL_EP_LAYOUT_FLAT). Their number is
//                                obtained via layout_info->recv_total_counter. Staged output only: an
//                                output window is rejected with ncclInvalidUsage.
//   layout_info   - [IN,OUT] Named local tensors for layout-specific counters (see ncclEpLayoutInfo_t).
//                              * For HT mode normally NULL: the counter information is available through
//                                ncclEpUpdateHandle. Exception: HT count mode (expert-major local-permute
//                                and Flat) may instead pass expert_counters and recv_total_counter here,
//                                published by dispatch itself rather than ncclEpUpdateHandle. Supplying
//                                any of these to ncclEpUpdateHandle selects the unfused count exchange
//                                (they are then written there, before dispatch); omitting them keeps
//                                the fused exchange, in which the recv count is known only after the
//                                first forward dispatch. Outside count mode (multiple LSA teams,
//                                NCCL_EP_HT_AG_SCAN_MODE, EM duplication modes) dispatch leaves
//                                these tensors untouched; request them from ncclEpUpdateHandle there.
//                              * For LL mode, layout-specific counter tensors must be provided (see ncclEpLayoutInfo_t doc).
//                                * Expert-major layout: expert_counters tensor is required.
//                                * Rank-major layout: src_rank_counters is optional; when provided,
//                                  it receives one token count per source rank.
//                                  On AFD expert ranks, only attention-source entries
//                                  [0, num_attn_ranks) are written; later entries are unspecified.
//                                  AFD attention ranks do not write src_rank_counters.
//                                * Flat layout: recv_total_counter, src_rank_counters and
//                                  src_rank_offsets are optional.
//                                * Compact rank-major (ncclEpHandleConfig_t::dispatch_output_compact):
//                                  the flat shapes and counters; src_rank_counters is required.
//                                  Source rank `r` owns rows [src_rank_offsets[r], src_rank_offsets[r] +
//                                  src_rank_counters[r]), the source ranks in ascending order from row 0.
//   config        - [IN]     Dispatch configuration (see ncclEpDispatchConfig_t). NULL = defaults.
//   stream        - [IN]     CUDA stream. If `ncclEpDispatch()` is called on a different stream than the stream used in
//                            `ncclEpCreateHandle()`,
//                            it is the responsibility of the user to synchronize between streams to ensure correctness.
//
// Returns:
//   ncclResult_t error code

ncclResult_t ncclEpDispatch(
    ncclEpHandle_t handle,
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpLayoutInfo_t* layout_info, // NULL = none
    const ncclEpDispatchConfig_t* config, // NULL = defaults
    cudaStream_t stream);

typedef struct {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
    unsigned int send_only; // if non-zero, only initiate transfers; requires ncclEpComplete() afterward
                            // Must be the same on all ranks for a given call.
    //   supported for LL mode only; output tensors must still be preallocated
    ncclEpPassDir_t pass_direction; // forward (default) or backward pass; HT-only.
    //   FWD forbids inputs->topk_weights; BWD requires inputs->topk_weights
    //   and outputs->topk_weights. Other values return ncclInvalidArgument.
    // New fields must be appended here to keep existing field offsets stable for ABI compatibility.
    ncclEpCombQuant_t quant_recipe; // NONE by default; see recipe documentation above
} ncclEpCombineConfig_t;

#define NCCL_EP_COMBINE_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpCombineConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_COMBINE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpCombineConfig_t))

#define NCCL_EP_COMBINE_CONFIG_V1_LAST_FIELD pass_direction
#define NCCL_EP_COMBINE_CONFIG_V1_SIZE 16u
#define NCCL_EP_COMBINE_CONFIG_V2_LAST_FIELD quant_recipe
#define NCCL_EP_COMBINE_CONFIG_V2_SIZE 20u

#define NCCL_EP_COMBINE_CONFIG_CURRENT_VERSION 2

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpCombineConfig_t, NCCL_EP_COMBINE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpCombineConfig_t, NCCL_EP_COMBINE_CONFIG, 1);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpCombineConfig_t, NCCL_EP_COMBINE_CONFIG, 2);

// Perform EP combine
//   * Gathers outputs from experts and returns them to their source in original token order.
//   * This call is collective and must be invoked by all ranks in the group.
//
// Arguments:
//   handle           - [IN,OUT] EP handle that was used for `ncclEpDispatch()` operation
//   inputs           - [IN]     Named input tensors (see ncclEpCombineInputs_t).
//                               The shapes of the tensors are identical to the shapes of the respective
//                               output tensors of the corresponding `ncclEpDispatch()` call.
//                               The inputs->tokens tensor is required except on AFD attention ranks,
//                               which receive combined results but send no expert outputs.
//                               For the backward pass in HT mode, the inputs->topk_weights must also be provided.
//   outputs          - [IN,OUT] Named preallocated output tensors (see ncclEpCombineOutputs_t).
//                               outputs->tokens [num_tokens, hidden] is required; returns tokens in the original order.
//                               outputs->topk_weights:
//                                 LL expert-major: per-token routing weights applied on the combine receive side.
//                                 HT backward: must also be provided; receives combined routing weights.
//   config           - [IN]     Combine configuration (see ncclEpCombineConfig_t). NULL = defaults.
//   stream           - [IN]     CUDA stream. If `ncclEpCombine()` is called on a different stream than the stream
//                               used in `ncclEpCreateHandle()`, it is the responsibility of the user to synchronize
//                               between streams to ensure correctness.
//
// Returns:
//   ncclResult_t error code

ncclResult_t ncclEpCombine(
    ncclEpHandle_t handle,
    const ncclEpCombineInputs_t* inputs,
    const ncclEpCombineOutputs_t* outputs,
    const ncclEpCombineConfig_t* config, // NULL = defaults
    cudaStream_t stream);

// Reserved config struct for future options. Callers may pass NULL (defaults)
// or initialise via NCCL_EP_COMPLETE_CONFIG_INIT. The size/magic fields follow
// the same ABI/initialisation rules as the other public structs and
// also give the type complete shape (cybind / pycparser require this), so the
// typedef stays struct-form rather than pointer-form — callers can spell
// pointer-to-const as `const ncclEpCompleteConfig_t*` naturally.
typedef struct ncclEpCompleteConfig {
    unsigned int size; // = sizeof(this struct); first field, never moves
    unsigned int magic; // = NCCL_EP_MAGIC; second field, never moves
} ncclEpCompleteConfig_t;

#define NCCL_EP_COMPLETE_CONFIG_INIT \
    NCCL_EP_STRUCT_INIT(ncclEpCompleteConfig_t, NCCL_EP_MAGIC)

#define NCCL_EP_COMPLETE_CONFIG_SIZE ((unsigned int)sizeof(ncclEpCompleteConfig_t))

#define NCCL_EP_COMPLETE_CONFIG_V1_LAST_FIELD magic
#define NCCL_EP_COMPLETE_CONFIG_V1_SIZE 8u

#define NCCL_EP_COMPLETE_CONFIG_CURRENT_VERSION 1

NCCL_EP_STATIC_ASSERT_STRUCT_ABI(ncclEpCompleteConfig_t, NCCL_EP_COMPLETE_CONFIG);
NCCL_EP_STATIC_ASSERT_STRUCT_ABI_BOUNDARY(ncclEpCompleteConfig_t, NCCL_EP_COMPLETE_CONFIG, 1);

// Continues a staged EP operation to completion.
//   * This should be called after a prior `ncclEpDispatch()` or `ncclEpCombine()` call with `send_only` flag set.
//
// Arguments:
//   handle     - [IN,OUT] EP handle used in the preceding staged operation
//   config     - [IN]     Completion configuration (see ncclEpCompleteConfig_t). NULL = defaults.
//   stream     - [IN]     CUDA stream
//
// Notes:
//   - In LL mode, complete a send_only operation before starting another dispatch or
//     combine on the same group, including on another handle. Only one split operation
//     may be pending per group; intervening compute is allowed with stream ordering.
//   - If `ncclEpComplete()` is called on a different stream than the operation initiation call
//     (i.e., `ncclEpDispatch()` or `ncclEpCombine()`), it is the responsibility of the user to
//     synchronize between streams to ensure correctness.
//   - Only LL mode is supported.
//
// Returns:
//   ncclResult_t error code

ncclResult_t ncclEpComplete(ncclEpHandle_t handle, const ncclEpCompleteConfig_t* config, cudaStream_t stream);

// Query the active-mask status of all ranks.
//   Copies the mask buffer to a user-provided device tensor.
//   Requires enable_mask=true in the group config.
//
// Arguments:
//   ep_group     - [IN]  EP group with masking enabled
//   mask_status  - [OUT] Device pointer to int[nRanks] (int[max_num_ranks] in elasticity mode).
//                  1 = active, 0 = masked (failed).
//   stream       - [IN]  CUDA stream
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpMaskQuery(ncclEpGroup_t ep_group, int* mask_status, cudaStream_t stream);

// Set the mask for all ranks at once.
//   Requires enable_mask=true in the group config.
//   With NCCL_EP_COMBINE_LSA=lamport, re-activating a masked rank requires
//   ncclEpMaskClean: Update alone does not reset the Lamport landing region.
//   Before changing the mask on a group with prepared device handles, stop
//   submitting device calls and quiesce outstanding submissions. A device
//   wave with masked peers requires ncclEpMaskClean before its slot can be reused.
//
// Arguments:
//   ep_group   - [IN] EP group with masking enabled
//   mask       - [IN] Host pointer to int[nRanks] (int[max_num_ranks] in elasticity mode).
//                1 = active, 0 = masked (failed). Slots at or beyond the
//                communicator's rank count must be 0 (ncclInvalidArgument otherwise).
//   stream     - [IN] CUDA stream
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpMaskUpdate(ncclEpGroup_t ep_group, const int* mask, cudaStream_t stream);

// Reset masks and RDMA buffers so previously masked ranks can re-join.
//   Without prepared device handles, enable_mask=true is required and all
//   surviving ranks must call simultaneously.
//   Resets RDMA buffers via a cross-rank barrier and sets the mask of every
//   rank of the group's communicator to active.
//   Does NOT reset the async error flag — call ncclEpErrorClear() separately.
//   Note: this API is for re-admitting a delayed rank within the same
//   communicator. Rank replacement requires a new communicator (e.g.,
//   ncclCommGrow) and a new EP group.
//
//   Groups that have prepared a device handle use a group-wide recovery instead.
//   Every original rank, including any masked rank, must complete local EP work
//   before joining, even when enable_mask=false. Poll ncclEpGetAsyncError while
//   waiting on failed device work. Recovery resets all device waves and
//   their error flags. Resume use after all ranks have returned successfully.
//   A rank that returns ncclInProgress retries the same recovery. Keep the
//   buffers and handles alive until recovery succeeds. On terminal device or
//   transport failure, the application or runtime must coordinate termination
//   of all affected ranks. A local failure does not establish that peers have
//   stopped accessing the buffers. Restart with a new communicator and EP group.
//
// Arguments:
//   ep_group - [IN] EP group with masking enabled or prior device preparation
//   stream   - [IN] CUDA stream
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpMaskClean(ncclEpGroup_t ep_group, cudaStream_t stream);

// Poll for asynchronous errors (e.g., rank timeout).
//   Lightweight host-side check — reads a pinned CPU flag, no GPU sync required.
//   The flag is set by the kernel when a timeout masks a rank; clear it
//   explicitly via ncclEpErrorClear().
//   After an error raised by an LL dispatch of a flat or compact rank-major handle, do not call
//   ncclEpCombine for that dispatch: its per-source counts may exceed the rows written, and
//   recv_total_counter and src_rank_offsets are undefined.
//   Requires enable_mask=true in the group config for host-launched operations.
//   A prepared device handle also exposes its communication and copy-engine errors.
//   Serialize device error polling with preparation, recovery and destruction.
//
// Arguments:
//   ep_group  - [IN]  EP group
//   error_out - [OUT] 0 = no error, 1 = timeout occurred (one or more ranks masked)
//                    Device handles also use 1 for communication failure and 2
//                    for terminal failure of the device copy engine.
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpGetAsyncError(ncclEpGroup_t ep_group, int* error_out);

// Clear the async error flag.
//   Lightweight host-side reset — writes zero to the pinned CPU flag.
//   Use after detecting an error (via ncclEpGetAsyncError) to re-arm the flag
//   for detecting new failures. Should be called after ncclEpMaskClean (full
//   recovery) or standalone when surviving ranks continue in degraded mode.
//   Prepared device handles retain their own error state.
//   Requires enable_mask=true in the group config.
//
// Arguments:
//   ep_group - [IN] EP group with masking enabled
//
// Returns: ncclResult_t error code

ncclResult_t ncclEpErrorClear(ncclEpGroup_t ep_group);

// Set the GPU wait-loop timeout for subsequent LL launches on this group.
//   Local, host-only operation; no GPU synchronization or allocation. Supported
//   with or without rank masking. HT groups return ncclInvalidUsage.
//   Each launch snapshots the timeout into kernel arguments. Already enqueued
//   work and captured CUDA graphs retain their original budget, including replay.
//   Callers must serialize setters, getters, launches, and destruction on this
//   group. No synchronization with already enqueued GPU work is required.
//
// Arguments:
//   ep_group   - [IN] LL EP group
//   timeout_ns - [IN] Nanoseconds; 0 restores the timeout resolved at creation
//                     (NCCL_EP_TIMEOUT_MS > config.timeout_ns > default).
//                     Positive values override that resolved timeout, quantized
//                     down to GPU cycles, at least 1 and at most UINT64_MAX / 2.
//                     Nominal time uses the device clock rate recorded at creation.
//
// Returns: ncclInvalidArgument for a NULL group, ncclInvalidUsage for HT,
//   ncclInternalError for an unavailable clock rate, otherwise ncclSuccess.
ncclResult_t ncclEpGroupSetTimeout(ncclEpGroup_t ep_group, uint64_t timeout_ns);

// Get the effective timeout for subsequent LL launches (not existing graphs).
//   Same local host-only and serialization requirements as the setter.
//
// Arguments:
//   ep_group   - [IN] LL EP group
//   timeout_ns - [OUT] Cycle budget converted to nanoseconds, rounded up and
//                      saturated at UINT64_MAX if it cannot be represented.
//
// Returns: as for ncclEpGroupSetTimeout; also ncclInvalidArgument for NULL output.
ncclResult_t ncclEpGroupGetTimeout(ncclEpGroup_t ep_group, uint64_t* timeout_ns);


// Dispatch tokens from an AFD attention rank.
//   Role-checked wrapper around ncclEpDispatch(). Every rank in the AFD group
//   participates in the same collective: attention ranks call
//   ncclEpAfDispatch(), while expert ranks call ncclEpAfRecv(). The group must
//   use LL mode with num_attn_ranks > 0 and a rank-major handle. Quantized AFD
//   is unsupported; config->quant_recipe must be NCCL_EP_DISP_QUANT_NONE.
//
// Arguments:
//   handle      - [IN,OUT] Handle on an attention rank.
//   inputs      - [IN]     Attention-side dispatch inputs, including tokens and topk_weights.
//   outputs     - [IN,OUT] Dispatch outputs with receive tensor fields omitted (NULL).
//                          For zero-copy, tokens instead carries this rank's handle
//                          from the collective (possibly asymmetric-size) window registration;
//                          its local placeholder allocation is not written.
//   layout_info - [IN,OUT] Optional layout metadata; A-ranks write no src_rank_counters.
//   config      - [IN]     Dispatch configuration. NULL = defaults.
//   stream      - [IN]     CUDA stream.
//
// Returns: ncclSuccess, ncclInvalidArgument for an invalid handle, or
// ncclInvalidUsage when the handle is not an AFD attention-rank handle.
ncclResult_t ncclEpAfDispatch(
    ncclEpHandle_t handle,
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpDispatchConfig_t* config,
    cudaStream_t stream);

// Receive dispatched tokens on an AFD expert rank.
//   Expert-rank collective counterpart to ncclEpAfDispatch().
//
// Arguments:
//   handle      - [IN,OUT] Handle on an expert rank, created or updated with a
//                          zero-row topk_idx tensor.
//   inputs      - [IN]     Expert-side dispatch inputs. tokens is a zero-row descriptor;
//                          topk_weights is omitted (NULL).
//   outputs     - [IN,OUT] Preallocated rank-major receive tensors.
//   layout_info - [IN,OUT] Optional metadata, including src_rank_counters when requested.
//   config      - [IN]     Dispatch configuration. NULL = defaults.
//   stream      - [IN]     CUDA stream.
//
// Returns: ncclSuccess, ncclInvalidArgument for an invalid handle, or
// ncclInvalidUsage when the handle is not an AFD expert-rank handle.
ncclResult_t ncclEpAfRecv(
    ncclEpHandle_t handle,
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpDispatchConfig_t* config,
    cudaStream_t stream);

// Receive combined results on an AFD attention rank.
//   Role-checked wrapper around ncclEpCombine(). Every rank in the AFD group
//   participates in the same collective: attention ranks call
//   ncclEpAfCombine(), while expert ranks call ncclEpAfReturn(). Quantized AFD
//   is unsupported; config->quant_recipe must be NCCL_EP_COMB_QUANT_NONE.
//
// Arguments:
//   handle  - [IN,OUT] Handle on an attention rank, reused from dispatch.
//   inputs  - [IN]     Combine inputs with tokens omitted (NULL).
//   outputs - [IN,OUT] Preallocated combined tokens in original token order.
//   config  - [IN]     Combine configuration. NULL = defaults.
//   stream  - [IN]     CUDA stream.
//
// Returns: ncclSuccess, ncclInvalidArgument for an invalid handle, or
// ncclInvalidUsage when the handle is not an AFD attention-rank handle.
ncclResult_t ncclEpAfCombine(
    ncclEpHandle_t handle,
    const ncclEpCombineInputs_t* inputs,
    const ncclEpCombineOutputs_t* outputs,
    const ncclEpCombineConfig_t* config,
    cudaStream_t stream);

// Return expert outputs from an AFD expert rank.
//   Expert-rank collective counterpart to ncclEpAfCombine().
//
// Arguments:
//   handle  - [IN,OUT] Handle on an expert rank, reused from receive and bound
//                      to a zero-row topk_idx tensor.
//   inputs  - [IN]     Post-expert rank-major activation tensor.
//   outputs - [IN,OUT] Zero-row expert-side combine output descriptor.
//   config  - [IN]     Combine configuration. NULL = defaults.
//   stream  - [IN]     CUDA stream.
//
// Returns: ncclSuccess, ncclInvalidArgument for an invalid handle, or
// ncclInvalidUsage when the handle is not an AFD expert-rank handle.
ncclResult_t ncclEpAfReturn(
    ncclEpHandle_t handle,
    const ncclEpCombineInputs_t* inputs,
    const ncclEpCombineOutputs_t* outputs,
    const ncclEpCombineConfig_t* config,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
