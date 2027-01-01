/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <type_traits>
#include <nccl.h>
#include <nccl_device.h>
#include "nccl_ep.h"
#include "nccl_ep_cft.h"
#include "nccl_ep_env.h"

#if NCCL_VERSION_CODE < NCCL_VERSION(2, 31, 0)
// The hierarchical LL dispatch reads GIN fields that only exist in NCCL
// 2.31+, so NCCL 2.30.x headers cannot compile this tree.
#error "NCCL EP requires NCCL >= 2.31 headers (get 2.31.2 or newer)"
#endif
#include "ht_compact_prob.h"
#include "ht_chunk_config.hpp"
#include "device/ht/unordered/ht_gin_batch.cuh"
#include "device/ht/unordered/ep_channel.cuh"
#include "ht_sm_policy.hpp"
#include "ll_dispatch_policy.h"
#include "ll_zero_copy_windows.h"
#include "common.hpp"

// HT (High Throughput) includes
#include "device/ht_ep_adapter.cuh"
#include "device/ht_ep_configs.cuh"
#include "device/ht/ht_gin_signal_layout.cuh"
#include "device/ll/ll_hier_delivery.cuh"
#include "device/lamport.cuh"
#include "device/jit/jit_runtime.hpp"
#include "device_api/handle.cuh"
#include "device_api/ll/workspace.hpp"
#include "device_api/ll/recovery.hpp"
#include "device_api/geometry.hpp"

namespace ll = nccl_ep::ll;
namespace dev = nccl_ep::device_api;

// One status word and a value/complement pair for each collective plan field.
constexpr size_t kDevPrepareVoteFields = 33;
constexpr size_t kDevPrepareScaleFields = 2;
constexpr size_t kDevPrepareVoteWords = 1 + 2 * (kDevPrepareVoteFields + kDevPrepareScaleFields);
struct EpPreparedDeviceHandle;

// Host and Device use different signal and payload layouts in the same window.
// Select one protocol for the lifetime of the group.
enum class LlExecution { Unused, Host, Device };

enum class DeviceRecoveryPhase { Idle, WaitForFences, Reset, WaitForReady, Failed };

struct DeviceRecovery {
    size_t offset = 0;
    size_t phase_bytes = 0;
    uint64_t generation = 1;
    DeviceRecoveryPhase phase = DeviceRecoveryPhase::Idle;
    ncclResult_t terminal_error = ncclSuccess;
};

static ncclResult_t deviceRecoveryStatus(const DeviceRecovery& recovery) {
    if (recovery.phase == DeviceRecoveryPhase::Failed) {
        return recovery.terminal_error;
    }
    return recovery.phase == DeviceRecoveryPhase::Idle ? ncclSuccess : ncclInProgress;
}

// Push-combine peer gate (NCCL_EP_HT_COMBINE_PEER_GATE): inbox width (== kPullMaxLsaRanks)
// and the completion-flag window size ([0..2) S2G flags, inbox, local count, pad).
constexpr int kCombGateMaxRanks = 128;
constexpr size_t kCompletionFlagsBytes = (2 + kCombGateMaxRanks + 2) * sizeof(uint32_t);
static_assert(kCombGateMaxRanks == ::kPullMaxLsaRanks, "peer gate inbox width");

// NCCLCHECK macro for public API error checking
// Undef any existing definition from internal NCCL headers to avoid using ncclDebugLog
#ifdef NCCLCHECK
#undef NCCLCHECK
#endif
#define NCCLCHECK(cmd) \
    do { \
        ncclResult_t res = cmd; \
        if (res != ncclSuccess) { \
            fprintf(stderr, "NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(res)); \
            return res; \
        } \
    } while (0)

#define NCCL_EP_VERSION_MAJOR(v) ((v) / 10000)
#define NCCL_EP_VERSION_MINOR(v) (((v) / 100) % 100)
#define NCCL_EP_VERSION_PATCH(v) ((v) % 100)

// Waits expire when elapsed > budget; leave room to observe expiry before wrap.
constexpr uint64_t kMaxTimeoutCycles = UINT64_MAX / 2;

static uint64_t epTimeoutMsToCycles(uint64_t clock_khz, uint64_t timeout_ms) {
    if (clock_khz == 0) {
        return 0;
    }
    if (timeout_ms > kMaxTimeoutCycles / clock_khz) {
        return kMaxTimeoutCycles;
    }
    return clock_khz * timeout_ms;
}

static uint64_t epTimeoutNsToCycles(uint64_t clock_khz, uint64_t timeout_ns) {
    // Split at the millisecond boundary to avoid overflowing timeout_ns * clock_khz
    // before division, even when the final cycle count fits. Keep the remainder
    // to preserve sub-millisecond precision; ms * kHz gives cycles directly.
    const uint64_t whole_ms = timeout_ns / 1000000ULL;
    const uint64_t remaining_ns = timeout_ns % 1000000ULL;
    const uint64_t whole_cycles = epTimeoutMsToCycles(clock_khz, whole_ms);
    // clock_khz is a positive CUDA int attribute, so the fractional product fits.
    const uint64_t fractional_cycles = remaining_ns * clock_khz / 1000000ULL;
    if (whole_cycles > kMaxTimeoutCycles - fractional_cycles) {
        return kMaxTimeoutCycles;
    }
    return whole_cycles + fractional_cycles;
}

static uint64_t epTimeoutCyclesToNs(uint64_t clock_khz, uint64_t timeout_cycles) {
    // Divide before multiplying to avoid overflowing timeout_cycles * 1000000
    // when the final nanosecond value still fits.
    // Round up to nanoseconds; saturate if the effective budget exceeds uint64_t ns.
    const uint64_t whole_ms = timeout_cycles / clock_khz;
    const uint64_t remaining_cycles = timeout_cycles % clock_khz;
    const uint64_t fractional_ns = (remaining_cycles * 1000000ULL + clock_khz - 1) / clock_khz;
    if (whole_ms > (UINT64_MAX - fractional_ns) / 1000000ULL) {
        return UINT64_MAX;
    }
    return whole_ms * 1000000ULL + fractional_ns;
}

// Forward declarations for HT functions
static ncclResult_t
init_ht_intranode(ncclEpGroup_t ep_group, const ncclEpGroupConfig_t* config, cudaStream_t stream);
static ncclResult_t destroy_ht_intranode(ncclEpGroup_t ep_group);
static ncclResult_t
init_ht_internode(ncclEpGroup_t ep_group, const ncclEpGroupConfig_t* config, cudaStream_t stream);
static ncclResult_t destroy_ht_internode(ncclEpGroup_t ep_group);

// Forward declarations for LL helpers (defined alongside ll_init_handle).
static ncclResult_t ll_resize_rdma_buffer(ncclEpGroup_t ep_group, size_t new_size);
static ncclResult_t ll_init_user_buffer(ncclEpGroup_t ep_group);
namespace {
ll::NcclEpDispatchLsaMode resolve_dispatch_lsa_mode(const ncclEpEnvConfig& env);
ll::LlCftDispatchSettings resolve_ll_cft_dispatch_settings(const ncclEpEnvConfig& env);
ll::LlCombineKernel resolve_combine_enforced_kernel(const ncclEpEnvConfig& env); // defined below
} // namespace

// Forward declarations used by mega-buffer sizing (definitions live later in this file).
static bool is_internode_available(ncclEpGroup_t ep_group);
static inline bool dispatch_push_count_capable(ncclEpGroup_t group, ncclEpLayout_t layout);
static inline bool dispatch_pull_count_capable(ncclEpGroup_t group, ncclEpLayout_t layout);
static inline bool flat_push_count_capable(ncclEpGroup_t group, ncclEpLayout_t layout);
static ncclResult_t reserveDispatchSignalScratch(ncclEpGroup_t group, size_t words, cudaStream_t stream);
static bool ht_pull_enabled(ncclEpGroup_t group, ncclEpLayout_t layout);

// Define NCCL_CHECK_RESULT macro for NCCL error checking
#ifndef NCCL_CHECK_RESULT
#define NCCL_CHECK_RESULT(cmd) \
    do { \
        ncclResult_t res = cmd; \
        if (res != ncclSuccess) { \
            fprintf(stderr, "NCCL error %d at %s:%d\n", res, __FILE__, __LINE__); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)
#endif

// Append-only public-struct ABI. A caller may be older (the V1 prefix) or
// newer (a larger struct); this library validates the known prefix and ignores
// any unknown future tail. Size is the memory-safety boundary.
static ncclResult_t epValidateStruct(
    const void* object,
    unsigned int size,
    unsigned int magic,
    unsigned int min_size,
    unsigned int expected_magic,
    const char* struct_name) {
    if (object == nullptr) {
        fprintf(stderr, "NCCL EP: required %s is NULL\n", struct_name);
        return ncclInvalidArgument;
    }
    if (size < min_size) {
        fprintf(
            stderr,
            "NCCL EP: %s size too small: got %u, expected at least %u\n",
            struct_name,
            size,
            min_size);
        return ncclInvalidArgument;
    }
    if (magic != expected_magic) {
        fprintf(
            stderr,
            "NCCL EP: %s magic mismatch: got 0x%x, expected 0x%x\n",
            struct_name,
            magic,
            expected_magic);
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

#define EP_VALIDATE_STRUCT(ptr_, base_) \
    do { \
        const auto* ep_struct_ptr_ = (ptr_); \
        const ncclResult_t ep_struct_result_ = epValidateStruct( \
            ep_struct_ptr_, \
            ep_struct_ptr_ != nullptr ? ep_struct_ptr_->size : 0, \
            ep_struct_ptr_ != nullptr ? ep_struct_ptr_->magic : 0, \
            base_ ## _V1_SIZE, \
            NCCL_EP_MAGIC, \
            #ptr_); \
        if (ep_struct_result_ != ncclSuccess) return ep_struct_result_; \
    } while (0)

template <typename T>
static T epDecodeStruct(const T* source, T defaults) {
    // The caller must validate source against the corresponding V1 boundary
    // before decoding it.
    T decoded = defaults;
    memcpy(
        &decoded,
        source,
        std::min<size_t>(source->size, sizeof(decoded)));
    // Internal code always observes the current library's normalized prefix.
    decoded.size = defaults.size;
    decoded.magic = defaults.magic;
    return decoded;
}

// Resolve AUTO -- the public sentinel meaning "library default" -- to the
// concrete numbering the kernels need. AUTO maps to LOCAL today; pinning a
// non-AUTO value passes straight through.
static inline ncclEpExpertIdKind_t resolveRecvTopkIdxKind(ncclEpExpertIdKind_t k) {
    return (k == NCCL_EP_EXPERT_ID_AUTO) ? NCCL_EP_EXPERT_ID_LOCAL : k;
}

// Helper function to convert ncclDataType_t to cudaDataType_t
static cudaDataType_t ncclDataTypeToCudaDataType(ncclDataType_t nccl_type) {
    switch (nccl_type) {
    case ncclFloat16:
        return CUDA_R_16F;
    case ncclFloat32:
        return CUDA_R_32F;
    case ncclFloat64:
        return CUDA_R_64F;
    case ncclBfloat16:
        return CUDA_R_16BF;
    case ncclInt8:
        return CUDA_R_8I;
    case ncclInt32:
        return CUDA_R_32I;
    case ncclInt64:
        return CUDA_R_64I;
    case ncclUint8:
        return CUDA_R_8U;
    case ncclUint32:
        return CUDA_R_32U;
    case ncclUint64:
        return CUDA_R_64U;
    default:
        assert(false && "Unsupported ncclDataType_t for conversion to cudaDataType_t");
        return CUDA_R_16BF; // Default fallback
    }
}

// Shared with the device headers (include/common.hpp): one dtype-to-bytes table.
using nccl_ep::ncclTypeSize;

// QUANT_FWD accepts byte-preserving raw wire dtypes.
static bool validate_dtype(ncclDataType_t dt) {
    return dt == ncclBfloat16 || dt == ncclFloat16 || dt == ncclFloat32;
}
static bool validate_scales_forward_token_dtype(ncclDataType_t dt) {
    return dt == ncclFloat32 || dt == ncclFloat16 || dt == ncclBfloat16 ||
        dt == ncclFloat8e4m3 || dt == ncclFloat8e5m2 || dt == ncclFloat4x2;
}

static bool validate_scales_forward_scale_dtype(ncclDataType_t dt) {
    return dt == ncclFloat32 || dt == ncclFloat16 || dt == ncclBfloat16 ||
        dt == ncclFloat8e4m3 || dt == ncclFloat8e5m2 || dt == ncclUint8;
}

// Dynamic NDTensor allocation
// Dynamic allocation is used for tensors that are returned by ncclEpTensorAlloc
// and must be released with ncclEpTensorDestroy.

// Internal magic cookie for tensors returned by ncclEpTensorAlloc. Kept out
// of the public header so callers can only spell the STATIC cookie
// (NCCL_EP_TENSOR_MAGIC) via NCCL_EP_TENSOR_INIT.
#define NCCL_EP_TENSOR_ALLOC_STATIC NCCL_EP_TENSOR_MAGIC
#define NCCL_EP_TENSOR_ALLOC_DYNAMIC 0xBEEFBEEF

#define NCCL_EP_TENSOR_INIT_DYNAMIC \
    ((ncclEpTensor_t){.size = (unsigned int)sizeof(ncclEpTensor_t), .magic = NCCL_EP_TENSOR_ALLOC_DYNAMIC})

typedef struct ncclEpTensorInternal_s {
    // Shadow of pub.sizes captured by ncclEpTensorAlloc; lets the library
    // detect callers that overwrote the sizes pointer on a dynamic descriptor.
    size_t* sizes_shadow;

    // Public field exposed to the user.
    ncclEpTensor_t pub;
} ncclEpTensorInternal_t;

// Recover the outer wrapper from a pointer to its embedded public descriptor.
static ncclEpTensorInternal_t* _getInternalTensor(ncclEpTensor_t* tensor) {
    return reinterpret_cast<ncclEpTensorInternal_t*>(
        reinterpret_cast<char*>(tensor) - offsetof(ncclEpTensorInternal_t, pub));
}
static const ncclEpTensorInternal_t* _getInternalTensor(const ncclEpTensor_t* tensor) {
    return reinterpret_cast<const ncclEpTensorInternal_t*>(
        reinterpret_cast<const char*>(tensor) - offsetof(ncclEpTensorInternal_t, pub));
}

// True if the tensor's `magic` cookie marks it as properly initialised by
// either NCCL_EP_TENSOR_INIT (static) or ncclEpTensorAlloc (dynamic).
// For dynamic tensors, also cross-check the public `sizes` pointer against
// the shadow captured at allocation — catches callers that overwrote the
// descriptor's library-owned sizes array.
static inline bool tensorIsInitialised(const ncclEpTensor_t* t) {
    if (t == nullptr) return false;
    if (t->size < NCCL_EP_TENSOR_V1_SIZE) return false;
    if (t->magic == NCCL_EP_TENSOR_ALLOC_STATIC) return true;
    if (t->magic == NCCL_EP_TENSOR_ALLOC_DYNAMIC) {
        return _getInternalTensor(t)->sizes_shadow == t->sizes;
    }
    return false;
}

// True when the tensor is zero-extent in at least one dimension. Empty tensors
// carry no element to read or write, so the dispatch/combine kernels' per-token
// loops degrade to no-ops and the host side has no storage to address. The
// library treats them as a valid no-op input at the API boundary even though
// they legitimately lack a storage binding (PyTorch/NumPy hand out
// data_ptr() == 0 for such buffers).
static inline bool tensorIsEmpty(const ncclEpTensor_t* t) {
    if (t->sizes == nullptr) return false;
    for (unsigned int i = 0; i < t->ndim; ++i) {
        if (t->sizes[i] == 0) return true;
    }
    return false;
}

// True when the tensor advertises a storage binding -- either a device pointer
// or a window handle (offset may be 0, so we only check `win_hdl`). A tensor
// with neither is unusable by the library.
static inline bool tensorHasBinding(const ncclEpTensor_t* t) {
    return t->data != nullptr || t->win_hdl != ncclWindow_t{};
}

// Combined boundary check used by tensor_ptr / tensor_required: the descriptor
// must be initialised AND carry a storage binding. Empty tensors skip the
// binding check because they have no element to address; the kernels handle
// num_tokens == 0 as a no-op on the sender side and still participate in the
// collective on the receiver side.
static inline void tensorAssertValid(const ncclEpTensor_t* t) {
    assert(tensorIsInitialised(t) && "ncclEpTensor_t not initialised — use NCCL_EP_TENSOR_INIT or ncclEpTensorAlloc");
    assert(
        (tensorIsEmpty(t) || tensorHasBinding(t)) &&
        "ncclEpTensor_t has no storage binding — set `.data` or (`.win_hdl` [+ `.win_offset`])");
}

// Validate that a non-null tensor pointer points at an initialised descriptor.
// Returns the pointer unchanged when null (absent / optional field).
// Aborts with a clear message when the caller passed garbage or a zero-filled
// struct — catching the bug at the API boundary before any field is touched.
static inline ncclEpTensor_t* tensor_ptr(ncclEpTensor_t* t) {
    if (t == nullptr) return nullptr;
    tensorAssertValid(t);
    return t;
}
static inline const ncclEpTensor_t* tensor_ptr(const ncclEpTensor_t* t) {
    if (t == nullptr) return nullptr;
    tensorAssertValid(t);
    return t;
}

// Same as tensor_ptr but for tensors the library knows must be present (e.g.,
// inputs->tokens). Aborts when the pointer is null OR the cookie is wrong.
static inline ncclEpTensor_t* tensor_required(ncclEpTensor_t* t) {
    assert(t != nullptr && "required tensor field is NULL");
    tensorAssertValid(t);
    return t;
}
static inline const ncclEpTensor_t* tensor_required(const ncclEpTensor_t* t) {
    assert(t != nullptr && "required tensor field is NULL");
    tensorAssertValid(t);
    return t;
}

struct DispatchRecipeLaunchContext {
    ncclEpAlgorithm_t algorithm;
    ncclEpLayout_t layout;
    bool ll_flat; // LL flat or compact rank-major handle (layout is rank-major)
    bool requires_output;
    int hidden;
    int num_local_experts;
    int num_ranks;
    int max_tokens_per_rank;
    size_t max_token_bytes;
};

// LL output tensor of `rows` blocks of `slots` rows: [rows, slots, width], or for a flat handle
// [rows * slots, width].
static bool ll_output_shape_ok(const ncclEpTensor_t* t, bool flat, size_t rows, size_t slots, size_t width) {
    if (t == nullptr) {
        return false;
    }
    if (flat) {
        return t->ndim == 2 && t->sizes[0] == rows * slots && t->sizes[1] == width;
    }
    return t->ndim == 3 && t->sizes[0] == rows && t->sizes[1] == slots && t->sizes[2] == width;
}

// Recipe validation is deliberately centralized. Algorithm branches may rely on
// the selected recipe and never infer it from an optional tensor or dtype.
static ncclResult_t validateDispatchRecipe(
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpDispatchConfig_t* config,
    const DispatchRecipeLaunchContext& launch) {
    const auto recipe = config ? config->quant_recipe : NCCL_EP_DISP_QUANT_NONE;
    const ncclEpTensor_t* tokens = tensor_required(inputs->tokens);
    const ncclEpTensor_t* output_tokens = tensor_ptr(outputs->tokens);
    const ncclEpTensor_t* input_scales = tensor_ptr(inputs->scales);
    const ncclEpTensor_t* output_scales = tensor_ptr(outputs->scales);
    auto fail = [&](const char* message) -> ncclResult_t {
        fprintf(stderr, "NCCL EP warning: dispatch recipe %d: %s\n",
                static_cast<int>(recipe), message);
        return ncclInvalidArgument;
    };
    switch (recipe) {
        case NCCL_EP_DISP_QUANT_NONE:
            if (!validate_dtype(tokens->datatype)) {
                return fail("tokens has unsupported dtype");
            }
            if (launch.requires_output && output_tokens == nullptr) {
                return fail("outputs->tokens is required");
            }
            if (launch.requires_output && output_tokens->datatype != tokens->datatype) {
                return fail("outputs->tokens dtype must match inputs->tokens");
            }
            if (input_scales != nullptr) {
                return fail("inputs->scales must be null for NONE");
            }
            if (output_scales != nullptr) {
                return fail("outputs->scales must be null for NONE");
            }
            return ncclSuccess;
        case NCCL_EP_DISP_QUANT_FWD: {
            auto storage_aligned = [](const ncclEpTensor_t* tensor) {
                return (tensor->data == nullptr ||
                        reinterpret_cast<std::uintptr_t>(tensor->data) % sizeof(int4) == 0) &&
                    (tensor->win_hdl == ncclWindow_t{} || tensor->win_offset % sizeof(int4) == 0);
            };
            if (config != nullptr && config->round_scales != 0) {
                return fail("round_scales must be zero when scales are forwarded");
            }
            if (!validate_scales_forward_token_dtype(tokens->datatype)) {
                return fail("tokens must use a supported raw wire dtype");
            }
            if (tokens->ndim != 2) {
                return fail("tokens must be 2D [tokens, hidden]");
            }
            const size_t token_bytes = tokens->sizes[1] * ncclTypeSize(tokens->datatype);
            if (token_bytes == 0 || token_bytes % sizeof(int4) != 0) {
                return fail("QUANT_FWD token rows must be 16-byte aligned for int4 transport");
            }
            if (input_scales == nullptr) {
                return fail("inputs->scales is required");
            }
            if (launch.requires_output && output_scales == nullptr) {
                return fail("outputs->scales is required");
            }
            if (launch.requires_output && output_tokens == nullptr) {
                return fail("outputs->tokens is required");
            }
            if (!storage_aligned(tokens) || !storage_aligned(input_scales) ||
                (launch.requires_output &&
                 (!storage_aligned(output_tokens) || !storage_aligned(output_scales)))) {
                return fail("token and scale storage pointers/window offsets must be 16-byte aligned");
            }
            if (input_scales->ndim != 2) {
                return fail("inputs->scales must be 2D [tokens, scales]");
            }
            if (!validate_scales_forward_scale_dtype(input_scales->datatype)) {
                return fail("inputs->scales must use a supported raw scale dtype");
            }
            if (input_scales->sizes[0] != tokens->sizes[0]) {
                return fail("inputs->scales dimension 0 must equal the token count");
            }
            if (input_scales->sizes[1] == 0) {
                return fail("inputs->scales dimension 1 must be non-zero");
            }
            const size_t scale_bytes = input_scales->sizes[1] * ncclTypeSize(input_scales->datatype);
            if (scale_bytes == 0 || scale_bytes % sizeof(int4) != 0) {
                return fail("scale bytes per token must be non-zero and 16-byte aligned");
            }
            if (token_bytes + scale_bytes > launch.max_token_bytes) {
                return fail("token bytes plus scale bytes exceed the group token-byte limit");
            }
            if (launch.algorithm == NCCL_EP_ALGO_LOW_LATENCY && launch.requires_output) {
                size_t expected_rows = 0;
                size_t expected_slots = 0;
                if (launch.layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                    expected_rows = static_cast<size_t>(launch.num_ranks);
                    expected_slots = static_cast<size_t>(launch.max_tokens_per_rank);
                } else {
                    expected_rows = static_cast<size_t>(launch.num_local_experts);
                    expected_slots = static_cast<size_t>(launch.max_tokens_per_rank) * launch.num_ranks;
                }
                if (output_tokens->datatype != tokens->datatype) {
                    return fail("LL outputs->tokens dtype must match inputs->tokens");
                }
                if (output_tokens->ndim != (launch.ll_flat ? 2u : 3u)) {
                    return fail("LL outputs->tokens must be 3D, or 2D [ranks * capacity, width] for the flat and "
                                "compact rank-major outputs");
                }
                if (!ll_output_shape_ok(output_tokens, launch.ll_flat, expected_rows, expected_slots,
                                        tokens->sizes[1])) {
                    return fail("LL outputs->tokens dimensions do not match the selected layout");
                }
                if (output_scales->datatype != input_scales->datatype) {
                    return fail("LL outputs->scales dtype must match inputs->scales");
                }
                if (output_scales->ndim != (launch.ll_flat ? 2u : 3u)) {
                    return fail("LL outputs->scales must be 3D, or 2D [ranks * capacity, scales] for the flat and "
                                "compact rank-major outputs");
                }
                if (!ll_output_shape_ok(output_scales, launch.ll_flat, expected_rows, expected_slots,
                                        input_scales->sizes[1])) {
                    return fail("LL outputs->scales dimensions do not match the selected layout and input scales");
                }
            } else if (launch.algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
                if (output_tokens->datatype != tokens->datatype || output_tokens->ndim != 2 ||
                    output_tokens->sizes[1] != tokens->sizes[1]) {
                    return fail("HT outputs->tokens must match the input dtype and physical row width");
                }
                if (output_scales->ndim != 2 || output_scales->datatype != input_scales->datatype) {
                    return fail("HT outputs->scales must match the input scale dtype and be 2D");
                }
                if (output_scales->sizes[0] != output_tokens->sizes[0] ||
                    output_scales->sizes[1] != input_scales->sizes[1]) {
                    return fail("HT outputs->scales must match the token-row capacity and input scale count");
                }
            }
            return ncclSuccess;
        }
        case NCCL_EP_DISP_QUANT_DS_FP8E3M4: {
            if (launch.algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
                return fail("DS_FP8E3M4 is supported only in LL mode");
            }
            if (tokens->datatype != ncclBfloat16) {
                return fail("DS_FP8E3M4 requires BF16 input tokens");
            }
            if (launch.requires_output && output_tokens == nullptr) {
                return fail("DS_FP8E3M4 requires outputs->tokens");
            }
            if (launch.requires_output && output_tokens->datatype != ncclFloat8e4m3) {
                return fail("DS_FP8E3M4 requires E4M3 output tokens");
            }
            if (tokens->ndim != 2 ||
                tokens->sizes[1] % (4 * nccl_ep::kDsFp8E3M4ElementsPerScale) != 0) {
                return fail("DS_FP8E3M4 tokens must be 2D with hidden divisible by 512");
            }
            if (input_scales != nullptr) {
                return fail("DS_FP8E3M4 does not accept inputs->scales");
            }
            if (launch.requires_output && output_scales == nullptr) {
                return fail("DS_FP8E3M4 requires outputs->scales");
            }
            const size_t expected_scales =
                static_cast<size_t>(launch.hidden / nccl_ep::kDsFp8E3M4ElementsPerScale);
            size_t expected_rows = 0;
            size_t expected_slots = 0;
            if (launch.layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                expected_rows = static_cast<size_t>(launch.num_ranks);
                expected_slots = static_cast<size_t>(launch.max_tokens_per_rank);
            } else {
                expected_rows = static_cast<size_t>(launch.num_local_experts);
                expected_slots = static_cast<size_t>(launch.max_tokens_per_rank) * launch.num_ranks;
            }
            if (launch.requires_output &&
                !ll_output_shape_ok(output_tokens, launch.ll_flat, expected_rows, expected_slots, tokens->sizes[1])) {
                return fail("DS_FP8E3M4 outputs->tokens must match the selected layout and hidden (3D, or 2D "
                            "[ranks * capacity, hidden] for the flat and compact rank-major outputs)");
            }
            if (launch.requires_output &&
                (output_scales->datatype != ncclFloat32 ||
                 !ll_output_shape_ok(output_scales, launch.ll_flat, expected_rows, expected_slots,
                                     expected_scales))) {
                return fail("DS_FP8E3M4 outputs->scales must be FP32 matching the selected layout and hidden / 128 "
                            "(3D, or 2D [ranks * capacity, hidden / 128] for the flat and compact rank-major "
                            "outputs)");
            }
            if (static_cast<size_t>(launch.hidden) + expected_scales * sizeof(float) > launch.max_token_bytes) {
                return fail("DS_FP8E3M4 token bytes plus scale bytes exceed the group token-byte limit");
            }
            return ncclSuccess;
        }
        default:
            return fail("recipe is not implemented");
    }
}

static ncclResult_t validateCombineRecipe(
    const ncclEpCombineInputs_t* inputs,
    const ncclEpCombineOutputs_t* outputs,
    const ncclEpCombineConfig_t* config,
    ncclEpAlgorithm_t algorithm,
    unsigned int device_sm,
    bool internode,
    bool requires_input) {
    const auto recipe = config ? config->quant_recipe : NCCL_EP_COMB_QUANT_NONE;
    const ncclEpTensor_t* tokens = requires_input ? tensor_required(inputs->tokens) : tensor_ptr(inputs->tokens);
    const ncclEpTensor_t* scales = tensor_ptr(inputs->scales);
    // Recipe validation must be able to reject an invalid input contract before
    // later execution validation requires an output descriptor.  This preserves
    // the public invalid-argument behavior for malformed NONE calls.
    const ncclEpTensor_t* output_tokens = tensor_ptr(outputs->tokens);
    auto fail = [&](const char* message) -> ncclResult_t {
        fprintf(stderr, "NCCL EP warning: combine recipe %d: %s\n",
                static_cast<int>(recipe), message);
        return ncclInvalidArgument;
    };
    switch (recipe) {
        case NCCL_EP_COMB_QUANT_NONE:
            if (scales != nullptr) {
                return fail("inputs->scales must be null for NONE");
            }
            if (requires_input && !validate_dtype(tokens->datatype)) {
                return fail("tokens has unsupported dtype");
            }
            // The kernels write outputs->tokens as the dtype they read from inputs->tokens.
            if (requires_input && output_tokens != nullptr && output_tokens->datatype != tokens->datatype) {
                return fail("outputs->tokens dtype must match inputs->tokens");
            }
            return ncclSuccess;
        case NCCL_EP_COMB_QUANT_NVFP4:
            // LL-only, as the enum documents: the HT combine kernels have no NVFP4
            // combine_recipe_traits specialization, so an HT call would fail JIT
            // compilation. Reject before the HT path is entered.
            if (algorithm != NCCL_EP_ALGO_LOW_LATENCY)
                return fail("NVFP4 combine is supported only in LL mode");
            if (!nccl_ep::host_build_supports_fp4()) {
                fprintf(stderr, "NCCL EP warning: NVFP4 combine requires CUDA 12.9+ with cuda_fp4.h\n");
                return ncclInvalidUsage;
            }
            if (!nccl_ep::host_device_supports_fp4(device_sm)) {
                fprintf(stderr,
                        "NCCL EP warning: NVFP4 combine is unsupported on sm_%u; "
                        "requires an E2M1 FP4 family target\n",
                        device_sm);
                return ncclInvalidUsage;
            }
            if (output_tokens == nullptr ||
                (requires_input && tokens->datatype != ncclBfloat16) ||
                output_tokens->datatype != ncclBfloat16) {
                return fail("NVFP4 requires BF16 input and output tokens");
            }
            if (requires_input && scales != nullptr &&
                (scales->datatype != ncclFloat32 || scales->ndim != 3)) {
                return fail("NVFP4 optional inputs->scales must be FP32 and 3D");
            }
            return ncclSuccess;
        case NCCL_EP_COMB_QUANT_MXFP8: {
            // HT-only: LL has no MXFP8 CombineRecipeTraits specialization, so an LL call
            // would fail JIT compilation. Reject before the LL path is entered.
            if (algorithm == NCCL_EP_ALGO_LOW_LATENCY)
                return fail("MXFP8 combine is supported only in HT mode");
            // NVLink-only. The packed [FP8 H | E8M0 H/32] row is an intra-node wire format and
            // there is no quantized inter-node transport, so reject a multi-LSA-team group here
            // rather than accounting for an RDMA leg everywhere downstream.
            if (internode)
                return fail("MXFP8 combine is single-LSA-team (NVLink) only; "
                            "this group spans multiple LSA teams");
            if (!nccl_ep::host_build_supports_mxfp8()) {
                fprintf(stderr, "NCCL EP warning: MXFP8 combine requires CUDA 12.8+ (__nv_fp8_e8m0)\n");
                return ncclInvalidUsage;
            }
            // Quantization is internal (local_permute_reduce or the push epilogue), so the caller
            // always hands over BF16 rows and never a scale tensor. The layout requirement
            // that follows from that is checked in ncclEpCombine, where the layout is known.
            // Packed row is H + H/32 bytes; 16-byte alignment requires
            // H % NCCL_EP_MXFP8_HIDDEN_ALIGN == 0, which also implies scale row
            // H/32 >= 16 B for TMA when H > 0. Hidden 0 (empty-rank [0, 0]) is a
            // valid no-op (0 is a multiple of the align).
            const ncclEpTensor_t* out = tensor_required(outputs->tokens);
            if (tokens->ndim != 2)
                return fail("MXFP8 combine tokens must be 2D [recv_tokens, hidden]");
            if (tokens->sizes[1] % NCCL_EP_MXFP8_HIDDEN_ALIGN != 0)
                return fail("MXFP8 combine hidden dim must be a multiple of 512 "
                            "(packed row H+H/32 must be 16-byte aligned)");
            if (out->datatype != ncclBfloat16)
                return fail("MXFP8 combine output tokens must be BF16");
            if (inputs->scales != nullptr)
                return fail("MXFP8 combine generates scales internally; inputs->scales must be null");
            if (tokens->datatype != ncclBfloat16)
                return fail("MXFP8 combine tokens must be BF16");
            return ncclSuccess;
        }
        default:
            return fail("recipe is not implemented");
    }
}

// Dtype contract of a non-payload tensor (routing weights, LL counters). The kernels reinterpret the memory as
// this type, so a mismatch is rejected at the API boundary before any work; absent tensors are skipped.
static ncclResult_t requireTensorDtype(const ncclEpTensor_t* t, ncclDataType_t expected, const char* name) {
    if (t == nullptr || t->datatype == expected) {
        return ncclSuccess;
    }
    fprintf(stderr, "NCCL EP warning: %s has dtype %d, expected %d\n", name, static_cast<int>(t->datatype),
            static_cast<int>(expected));
    return ncclInvalidArgument;
}

static ncclResult_t validate_ll_weight_dtypes(const ncclEpTensor_t* input, const ncclEpTensor_t* output) {
    for (const auto* weights : {input, output}) {
        if (weights != nullptr && weights->datatype != ncclFloat32 && weights->datatype != ncclBfloat16) {
            fprintf(stderr, "NCCL EP: LL routing weights must use FP32 or BF16\n");
            return ncclInvalidArgument;
        }
    }
    if (input != nullptr && output != nullptr && input->datatype != output->datatype) {
        fprintf(stderr, "NCCL EP: LL dispatch input and output routing weights must use the same dtype\n");
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

static ncclResult_t validateDispatchAuxDtypes(
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpLayoutInfo_t* layout_info,
    ncclEpAlgorithm_t algorithm) {
    if (algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        NCCLCHECK(validate_ll_weight_dtypes(tensor_ptr(inputs->topk_weights), tensor_ptr(outputs->topk_weights)));
    } else {
        NCCLCHECK(requireTensorDtype(tensor_ptr(inputs->topk_weights), ncclFloat32, "inputs->topk_weights"));
        NCCLCHECK(requireTensorDtype(tensor_ptr(outputs->topk_weights), ncclFloat32, "outputs->topk_weights"));
    }
    if (algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        NCCLCHECK(requireTensorDtype(tensor_ptr(outputs->topk_idx), ncclInt32, "outputs->topk_idx"));
        if (layout_info != nullptr) {
            NCCLCHECK(requireTensorDtype(
                tensor_ptr(layout_info->src_rank_counters), ncclInt32, "layout_info->src_rank_counters"));
            NCCLCHECK(requireTensorDtype(
                tensor_ptr(layout_info->src_rank_offsets), ncclInt32, "layout_info->src_rank_offsets"));
            NCCLCHECK(requireTensorDtype(
                tensor_ptr(layout_info->expert_counters), ncclInt32, "layout_info->expert_counters"));
        }
    }
    return ncclSuccess;
}

// Make a temporary stack copy of `src` for short-lived library-internal use
// (e.g. window-binding scratch). The copy carries the STATIC magic regardless
// of `src`'s magic. The copy shares `src`'s `sizes` pointer; the caller must
// keep `src->sizes` alive for `dst`'s lifetime.
static inline void tensor_temp_copy(ncclEpTensor_t* dst, const ncclEpTensor_t* src) {
    *dst = NCCL_EP_TENSOR_INIT;
    memcpy(dst, src, std::min<size_t>(src->size, sizeof(*dst)));
    dst->size = NCCL_EP_TENSOR_SIZE;
    dst->magic = NCCL_EP_TENSOR_MAGIC;
}

// Make a permanent (library-owned) copy of `src` into `dst`. Like
// tensor_temp_copy plus a heap-allocated `sizes` array deep-copied from
// `src->sizes`. Reuses `dst`'s existing sizes buffer when the shape (ndim)
// is unchanged.
static inline void tensor_permanent_copy(ncclEpTensor_t* dst, const ncclEpTensor_t* src) {
    size_t* sizes_buf = dst->sizes;
    const bool shape_matches = (sizes_buf != nullptr && dst->ndim == src->ndim);
    if (!shape_matches) {
        delete[] sizes_buf;  // no-op on nullptr
        sizes_buf = new size_t[src->ndim];
    }
    for (unsigned int i = 0; i < src->ndim; i++) {
        sizes_buf[i] = src->sizes[i];
    }
    tensor_temp_copy(dst, src);
    dst->sizes = sizes_buf;
}

ncclResult_t ncclEpTensorAlloc(
    ncclEpTensor_t** tensor,
    unsigned int ndim,
    ncclDataType_t datatype,
    const size_t* sizes,
    const ncclEpTensorAllocConfig_t* config) {
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_TENSOR_ALLOC_CONFIG);
    }
    if (tensor == nullptr || sizes == nullptr || ndim == 0) {
        return ncclInvalidArgument;
    }

    ncclEpTensorInternal_t* internal = new ncclEpTensorInternal_t();
    internal->pub = NCCL_EP_TENSOR_INIT_DYNAMIC;
    internal->pub.ndim = ndim;
    internal->pub.datatype = datatype;

    size_t* sizes_copy = new size_t[ndim];
    for (unsigned int i = 0; i < ndim; i++) sizes_copy[i] = sizes[i];
    internal->pub.sizes = sizes_copy;
    internal->sizes_shadow = sizes_copy;

    *tensor = &internal->pub;
    return ncclSuccess;
}

ncclResult_t ncclEpTensorDestroy(ncclEpTensor_t* tensor) {
    if (tensor == nullptr) {
        return ncclSuccess;
    }
    if (!tensorIsInitialised(tensor) || tensor->magic != NCCL_EP_TENSOR_ALLOC_DYNAMIC) {
        return ncclInvalidArgument;
    }
    ncclEpTensorInternal_t* internal = _getInternalTensor(tensor);
    delete[] internal->sizes_shadow;
    delete internal;
    return ncclSuccess;
}

// Allgather on host memory using NCCL (used once for hostname exchange).
// This operates on a single in-place host buffer, unlike batchAllGatherIpcHandles
// which batches multiple IPC handles via a packed device buffer.
// Each rank contributes element_size bytes at offset rank * element_size.
void
ncclAllGatherHost(void* host_buffer, size_t element_size, int rank, int nRanks, ncclComm_t comm, cudaStream_t stream) {
    const size_t total_size = element_size * nRanks;
    void* d_buffer;
    CUDA_CHECK(cudaMalloc(&d_buffer, total_size));
    CUDA_CHECK(cudaMemcpyAsync(
        static_cast<uint8_t*>(d_buffer) + rank * element_size,
        static_cast<uint8_t*>(host_buffer) + rank * element_size,
        element_size,
        cudaMemcpyHostToDevice,
        stream));
    NCCL_CHECK_RESULT(ncclAllGather(
        static_cast<uint8_t*>(d_buffer) + rank * element_size,
        d_buffer,
        element_size,
        ncclUint8,
        comm,
        stream));
    CUDA_CHECK(cudaMemcpyAsync(host_buffer, d_buffer, total_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_buffer));
}

// NCCL barrier using AllReduce.
// If workspace is provided, it is used directly (must be at least sizeof(int) device bytes).
// Otherwise a temporary cudaMalloc/cudaFree pair is used as fallback.
static ncclResult_t ncclBarrier(ncclComm_t comm, cudaStream_t stream, void* workspace = nullptr) {
    int* nccl_barrier_var = nullptr;
    bool owns_memory = false;
    if (workspace) {
        nccl_barrier_var = static_cast<int*>(workspace);
    } else {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&nccl_barrier_var), sizeof(int)));
        owns_memory = true;
    }
    CUDA_CHECK(cudaMemset(nccl_barrier_var, 0, sizeof(int)));
    NCCL_CHECK_RESULT(ncclAllReduce(nccl_barrier_var, nccl_barrier_var, 1, ncclInt, ncclSum, comm, stream));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (owns_memory) {
        CUDA_CHECK(cudaFree(nccl_barrier_var));
    }
    return ncclSuccess;
}

// Resolved SM budgets of one pass; flat is the flat layout's budget, the others expert-major.
struct HtSmBudgets {
    unsigned int dispatch = 0;
    unsigned int combine = 0;
    unsigned int flat_dispatch = 0;
    unsigned int flat_combine = 0;

    bool operator==(const HtSmBudgets& o) const {
        return dispatch == o.dispatch && combine == o.combine && flat_dispatch == o.flat_dispatch &&
               flat_combine == o.flat_combine;
    }
};

// LL state bound to one comm: its devComm and the windows over the group's LL
// buffers. The buffers themselves do not depend on the comm.
struct LlCommBinding {
    ncclComm_t comm = nullptr;
    ncclDevComm_t* dev_comm_host = nullptr; // Host copy in a group-owned ll_dev_comm_host slot; not owned
    ncclWindow_t rdma_win = {};
    ncclWindow_t sync_win = {};
};

// Opaque struct definitions
struct ncclEpGroup {
    ncclComm_t comm;

    int nRanks;               // Total number of ranks (from ncclCommCount)
    int nMaxRanks;            // Number of EP slots: max_num_ranks in elasticity mode, else nRanks
    int rank;                 // This rank's ID
    int nNodes;               // Number of nodes

    void* ep_workspace;       // Device workspace for EP operations
    // Dedicated, non-overlapping regions carved out of ep_workspace once at
    // group-creation time (see ncclEpCreateGroup) -- 3 for LL dispatch's
    // per-round counters, NCCL_EP_COMBINE_SYNC_COUNT for LL combine's completion-signaling
    // counters (see ctaDone's doc comment in ll_ep_adapter.cuh).
    int* ws_dispatch_rankSentCnt;    // numRanks ints
    int* ws_dispatch_rankArrivedCnt; // numRanks ints
    int* ws_dispatch_rankDone;       // numExperts ints
    int* ws_combine_sync; // NCCL_EP_COMBINE_SYNC_COUNT ints
    int* ws_dispatch_flat; // LL flat placement state, 8-byte aligned; see dispatch_kernel_args_t::flatState
    // Two cache banks, disjoint from dispatch's transient counter workspace.
    int* ll_cft_return_rows = nullptr;
    ll::cft_return_rows_state_t* ll_cft_return_rows_state = nullptr;
    uint64_t ll_cft_return_rows_owner = 0;
    // NCCL_EP_COMBINE_LSA_CFT_READY_THRESH, resolved at group creation and voted with cft_auto: a combine
    // whose step bound is above it runs rank-ready, otherwise counted.
    int ll_cft_ready_threshold = ll::kLlCftAutoReadyThresholdDefault;
    int cuda_device_id;       // CUDA device ID
    int lsa_team_size;        // LSA team size: ncclTeamLsa(comm).nRanks
    int lsa_rank;             // Rank within LSA team: ncclTeamLsa(comm).rank
    int rdma_team_size;       // RDMA ranks
    int rdma_rank;            // RDMA rank
    void* rdma_buffer;
    ncclWindow_t ll_window = nullptr; // Host copy of the group registration for device descriptors.
    // Bytes currently backing rdma_buffer. Layouts on live handles store
    // offsets only and are resolved against this base at use time, so the
    // buffer can grow while only Host handles are live. Prepared device
    // descriptors retain the base and pin the allocation until destruction.
    //
    // Sizing is controlled by config.rdma_buffer_size:
    //   - NCCL_EP_AUTO: the buffer is lazily allocated on the first LL
    //     handle init using the actual (layout, num_topk), and grown later
    //     if a subsequent handle needs more.
    //   - any other positive value: the buffer is allocated at group time
    //     to exactly that size. Handle init rejects (returns an error) any
    //     handle whose layout does not fit; no growth is performed.
    size_t rdma_buffer_size_alloc;
    size_t ll_payload_slot_stride = 0;
    nccl_ep::LowLatencyEpochState* ll_epoch_state = nullptr;
    // Double-buffering state of the Lamport combine (its own counter; the LL epoch above is not involved).
    nccl_ep::LamportEpochState* ll_lamport_state = nullptr;
    // The Lamport combine's landing region, at the tail of rdma_buffer and sized for the largest top-k of the group's
    // handles that can run it (see nccl_ep::LamportRegion, ll_ensure_buffer). Invalid until such a handle exists.
    nccl_ep::LamportRegion ll_lamport_region;
    // Largest LL layout (without the Lamport region) of any handle created so far: the region must not reach it.
    size_t ll_max_layout_bytes = 0;
    // ncclEpCombine has warned that an LL combine output overlaps a zero-copy dispatch output window; it warns once
    // per group (warnLlCombineOutputInZeroCopyWindow).
    bool ll_zero_copy_overlap_warned = false;
    int last_ll_combine_kernel = -1; // Test/diagnostic record: the resolved ll::LlCombineKernel of the last combine
    nccl_ep::ll::LlCftDispatchLaunch last_ll_cft_dispatch_launch{}; // Test/diagnostic record of the last LSA-CFT dispatch launch
    int last_ll_dispatch_algo = -1;  // Test/diagnostic record: the ll::jit::LlDispatchAlgo the last dispatch selected
    int last_ll_dispatch_flat_placement = -1; // Test record: its ll::LlFlatPlacement
    bool last_ll_dispatch_cft = false;
    ncclEpGroupConfig_t config;         // Stored configuration

    // Environment-variable configuration, populated once at group creation
    // (nccl_ep_env_init) and read by this group's handles via the
    // nccl_ep_env_* accessors.
    ncclEpEnvConfig env;

    // Capacity padded to the combine chunk for both JIT kernels; also the cross-LSA RDMA stride.
    int ht_aligned_max_tokens = 0;

    // Resolved group-level chunks. RDMA defaults to HT_TOKENS_PER_CHUNK_RDMA_DEFAULT
    // (64); single-LSA defaults to NCCL_EP_HT_COMBINE_TOK_PER_GROUP times the dispatch
    // SM budget, rounded up to a multiple of 32. NCCL_EP_TOKENS_PER_CHUNK overrides
    // either default. Cross-LSA dispatch and combine must share this chunk.
    int ht_combine_tokens_per_chunk = 0;
    // Dispatch override/fallback; automatic selection is stored per handle.
    int ht_dispatch_tokens_per_chunk = 0;
    int ht_flat_combine_tokens_per_chunk = 0;
    int ht_flat_dispatch_tokens_per_chunk = 0;
    // Unordered dispatch: tokens per gin.put.
    int ht_unordered_dispatch_tokens_per_batch = 0;
    // Unordered combine: tokens per gin.put.
    int ht_unordered_combine_tokens_per_batch = 0;

    struct {
        // Device communicator (single comm, multiple contexts)
        // HT cross-LSA-team comms use ncclTeamRail on the base communicator
        ncclDevComm_t* dcomm = nullptr;        // Host device communicator (runtime-sized)
        ncclDevComm_t* d_dcomm = nullptr;      // Device-resident copy of the device communicator
        int qps_per_rank = 0;                  // Total QPs (connections) per rank
        int num_ctx_per_comm = 0;              // Number of contexts per communicator

        // GIN memory base pointer and window
        void* gin_base_ptr = nullptr;         // Base pointer for all GIN memory
        ncclWindow_t nccl_window = {};        // Single registered window handle (pointer-sized)
        unsigned signals_base = 0;            // Base signal ID for dispatch
        unsigned combine_signal_offset = 0;   // Signal offset for combine operations
        int num_total_signals = 0;            // Total number of signals

        // Used by kernels to calculate actual addresses for RDMA puts
        size_t combine_red_token_offset = 0;
        size_t combine_g2s_token_offset = 0;
        size_t combine_red_prob_offset = 0;
        size_t combine_g2s_prob_offset = 0;
        size_t token_staging_offset = 0;
        size_t dense_prob_offset = 0;

        // Layout: [NUM_LSA_TEAMS-1][BATCH_SIZE * bytes_per_entry]
        // bytes_per_entry = max_token_bytes (token + optional scales) + prob_size
        size_t gin_send_staging_offset = 0;
        size_t gin_recv_staging_offset = 0;  // Packed receive buffer (token+prob+sf)

        // RDMA sync-guard readiness-flag regions (per direction)
        size_t dispatch_guard_offset = 0;
        size_t combine_guard_offset = 0;
        bool share_data_signals = false;
        bool share_signals_across_lsa_teams = false;  // One GIN signal id per batch, shared by every sending LSA team

        unsigned signals_tail_base = 0;         // Base signal ID for tail tracking (sender -> receiver)
        unsigned signals_tail_bwd_base = 0;     // Backward dispatch tail; own range when the grid differs by pass
        int num_max_rdma_chunked_send_tokens = NCCL_EP_HT_COMBINE_RDMA_BATCH_SIZE;

    } gin_config;

    int num_local_experts;    // Experts per F-rank (or per rank for classic EP).
    int num_attn_ranks;       // AFD A-side rank count; zero means classic EP.
    int max_recv_tokens;      // Resolved per-rank IPC slot budget (= config.max_recv_tokens_per_rank).

    // SM budgets resolved at group creation; shared resources reserve the larger layout budget.
    unsigned int device_sm;
    unsigned int device_sm_count;   // Number of SMs on the device
    int max_dynamic_smem;           // Opt-in dynamic shared-memory limit per block
    int last_ll_combine_warps_per_group; // Test/diagnostic record of the resolved LL launch shape
    nccl_ep::CombinePushLaunch last_combine_push_launch{}; // Test/diagnostic record of the HT push combine launch
    bool last_dispatch_pull_used_pdl = false; // Test record: the last HT pull dispatch was a PDL dependent
    bool force_combine_push_ring = false; // Test-only: see ncclEpGroup_test_forceCombinePushRing
    // Hardware opt-in dynamic shared memory cap per block (sharedMemPerBlockOptin), cached
    // once so the dispatch path can reject a pull kernel whose per-warp staging would exceed
    // it (see ncclEpDispatch) without re-querying the device on every call.
    // NOTE: consumed by the EM pull-push path only for now; other EM modes do not yet use it.
    size_t device_smem_optin;
    HtSmBudgets fwd_sms;           // Resolved forward budgets.
    // The forward dispatch budget was set by the caller (dispatch_num_sms or max_num_sms of the configuration,
    // NCCL_EP_DISPATCH_SMS or NCCL_EP_COMM_SMS), not taken from the algorithm default.
    bool fwd_dispatch_sms_explicit = false;
    HtSmBudgets bwd_sms;           // NCCL_EP_BWD_PASS budgets; equal to forward unless set (HT only).
    nccl_ep::ht::DispatchCopyMode dispatch_copy_mode;
    nccl_ep::CombinePushStore combine_push_store = nccl_ep::CombinePushStore::kAuto; // NCCL_EP_HT_COMBINE_PUSH_STORE
    unsigned int shuffle_sms; // Resolved SM count for the shuffle kernels (local_dup, local_reduce, push-combine reduce).
    // SMs of a split signaled combine's last-chunk push (0: no split) and reduce (0: the other chunks' reduce).
    unsigned int ht_push_last_chunk_sms;
    unsigned int ht_reduce_last_chunk_sms;
    unsigned int
        preprocess_num_sms; // Resolved SM count for the preprocessing scan kernels (NCCL_EP_PREPROCESS_NUM_SMS).
    bool unordered_unaligned_input_warned = false;

  // HT EM dispatch/combine code path. Resolved once at ncclEpCreateGroup.
    enum class HtEmMode : uint8_t {
        kLocalPermute = 0, // FLAT-dispatch + local_permute kernels
        kLocalDup = 1, // dispatch dedup + local_dup/local_reduce
        kNvlinkDup = 2, // in-kernel Expert-major scatter (sender duplicates over NVLink)
        kPullPush = 3, // NVLink pull-dispatch + push-combine (single LSA team, EM or FLAT)
    };
    HtEmMode ht_em_mode;
    // NCCL_EP_HT_COMBINE_PEER_GATE resolved at group creation: on only with pull/push and unfused
    // sync, whose team size is already bounded by kPullMaxLsaRanks (== kCombGateMaxRanks).
    bool comb_peer_gate = false;
    uint64_t comb_peer_gate_timeout_ns = 0;  // NCCL_EP_HT_COMBINE_PEER_GATE_TIMEOUT_MS; 0 = no limit

    ncclEpAllocConfig_t alloc;

  // Active-mask buffer for FT support (LL only)
    int* mask_buffer = nullptr; // Device: int[nMaxRanks], null if !enable_mask
    int* async_error_flag = nullptr; // Host-pinned: 0 = ok, 1 = timeout occurred
    int* comm_barrier_timed_out = nullptr; // Host-pinned, elasticity mode: set by ll_comm_barrier's kernel
    uint64_t timeout_cycles = NUM_TIMEOUT_CYCLES; // GPU clock cycles for wait-loop timeout
    uint64_t creation_timeout_cycles = NUM_TIMEOUT_CYCLES;
    uint64_t clock_khz = 0; // Clock rate used to resolve group timeout budgets

  // Physical node properties (CUDA device assignment, IPC between co-located GPUs)
    int gpus_per_node; // Physical GPUs per node (nRanks / nNodes)
    int rank_in_node; // Per-node CUDA device ordinal (= cuda_device_id)
    int node_id; // Physical node index (rank / gpus_per_node)

  // NCCL device API
    size_t num_nccl_comms;
    std::vector<ncclComm_t> nccl_comms;
    ncclDevComm_t* nccl_dev_comm;
    uint64_t* dev_prepare_vote = nullptr;
    cudaStream_t dev_prepare_stream = nullptr;
    int ll_gin_context_count = 0;
    EpPreparedDeviceHandle* prepared_device_handles = nullptr;
    DeviceRecovery device_recovery{};
    LlExecution ll_execution = LlExecution::Unused;
    void* retained_ll_buffer = nullptr; // Failed window cleanup. Keep until communicator destruction.
    nccl_ep::ll::HierDispatchResources ll_hier;
    bool ll_gin_contexts_restricted = false;
    ncclWindow_t* nccl_wins;
    int num_dispatch_signals;
    unsigned clean_barrier_signal_base;

  // Cross-rank sync region used by clean_low_latency_buffer.
    void* sync_buffer = nullptr; // device buffer, int[nMaxRanks] aligned
    size_t sync_buffer_bytes = 0;
    ncclWindow_t* sync_window = nullptr; // device ptr to the registered window handle

    size_t nccl_dev_comm_bytes = 0; // Bytes behind nccl_dev_comm and each ll_dev_comm_host slot
    // Host devComm double buffer: slot ll_dev_comm_active mirrors nccl_dev_comm,
    // and ll_bind_comm fills the other one.
    ncclDevComm_t* ll_dev_comm_host[2] = {nullptr, nullptr};
    int ll_dev_comm_active = 0;
    LlCommBinding ll_staged; // Elasticity mode: staged membership; comm == nullptr if none
    bool ll_left = false;    // Elasticity mode: retired (left, FinishResize barrier timeout, or failed join)

  // HT buffers for intra-LSA communication
    struct {
    // IPC-mapped buffer pointer arrays (fixed-size, indexed by local NVL rank)
    // Host arrays for population and cleanup
        void** dispatch_expert_output_token_buffer_ptrs;
        float** dispatch_expert_output_prob_buffer_ptrs;
    // Unlike its siblings above (fixed group-config offsets, set once below and stable for the
    // group's lifetime), this one's offset depends on this call's hidden/dtype, not group config,
    // so ncclEpDispatch recomputes every entry before use; the init below is a placeholder.
        void** dispatch_expert_output_scaling_factor_buffer_ptrs;
        uint16_t** combine_expert_input_token_buffer_ptrs;
        float** combine_expert_input_prob_buffer_ptrs;
        uint8_t** dispatch_push_count_meta_table_ptrs;
    // Fused pull-count metadata inboxes (one [count row | uint16 topk] row per source rank).
        uint8_t** pull_meta_ptrs;

    // Local buffers (owned by this rank)
        void* expert_output_token;
        float* expert_output_prob;
        uint8_t* expert_output_meta_tables;
        uint16_t* expert_input_token;
        float* expert_input_prob;
        uint8_t* pull_meta_staging;

    // Slot capacity of expert_output_token / expert_input_token.
        size_t token_staging_slots;

    // Sync flags (rank 0 allocates, others IPC-map)
        uint32_t* dispatch_lsa_S2G_flags;
        uint32_t* combine_lsa_S2G_flags;
    // Single device-resident counter block (one alloc, one free) backing
    // the grid-barrier counters and the per-kernel expected-flag counters.
    // The expected counters are initialized at bootstrap and bumped in the
    // dispatch/combine kernel tails, so the bump is captured into any
    // enclosing CUDA graph and replays correctly.
        void* dev_counter_block = nullptr;
        uint32_t* dispatch_grid_barrier_counter = nullptr;
        uint32_t* combine_grid_barrier_counter = nullptr;
        uint64_t* dispatch_expected_gin_flag_val = nullptr;
        uint32_t* dispatch_expected_lsa_flag_val = nullptr;
        uint64_t* combine_expected_gin_flag_val = nullptr;
        uint32_t* combine_expected_lsa_flag_val = nullptr;
        // Signaled push combine: [0] pushes done, [1] reduce calls (combine_reduce_param_t::push_done); [2] and [3]
        // the same for the push and reduce of a split's head chunks.
        uint32_t* combine_push_done = nullptr;
        // Overflow-drop push combine: pushes counted (combine_push_param_t::push_call).
        uint64_t* combine_push_call = nullptr;
        // A push counted a call whose reduce did not launch: the words stay out of step for good.
        bool combine_push_done_stale = false;
        // The last forward dispatch was a PDL launch (see ht_backward_pdl).
        bool last_forward_used_pdl = false;
        uint64_t* dispatch_fwd_tail_signal_val = nullptr;
        uint64_t* dispatch_bwd_tail_signal_val = nullptr;

    // Group-shared count-mode / EM local-permute scratch. Written-before-read within each
    // dispatch/combine, so group-scoping stays PP-safe. Managed by alloc/free helpers.
        struct CountScratch {
        // EM permute slot scratch; zeroed and consumed within a single dispatch.
            int32_t* em_permute_scratch = nullptr;
        // FLAT recv-slot weights (EM local-permute only). Inner stride is the configured
        // num_topk (or kEpCountMaxTopk when unset).
            float* recv_topk_weights_flat = nullptr;
        } count_scratch;

    // Update-only scan workspace. Scan-mode UpdateHandle already uses the group-owned
    // global_routing_map, so these buffers follow the same ordered-use lifetime and are
    // shared by every scan handle instead of being retained in each handle_mem block.
        struct ScanScratch {
            void* token_rank_mask = nullptr;
            void* preprocessing_scan_tmp = nullptr;
            int32_t* token_to_recv_slot = nullptr;
            size_t token_rank_mask_size = 0;
            size_t preprocessing_scan_tmp_size = 0;
            size_t token_to_recv_slot_size = 0;
        } scan_scratch;

    // Dispatch signal scratch (tile counters, per-call row map), reserved at group creation for a fixed budget;
    // an eager group grows it at a signaled dispatch.
        struct DispatchSignalScratch {
            uint32_t* words = nullptr;
            size_t capacity = 0;
        } dispatch_signal_scratch;

    // Fused pull-count MAP-build scratch (group-shared; zeroed and consumed within a single
    // dispatch, so group-scoping stays 1F1B-safe like em_permute_scratch).
        // [lsa_team_size + num_local_experts + 3]: rank + expert cursors, arrival counter, "layout published" flag,
        // chunk claim counter; then the EM look-back words and the signaled chunk table (pullCursorBytes).
        int32_t* pull_recv_cursor = nullptr;
        // In the pull_recv_cursor allocation; null when no signaled dispatch can use it.
        uint8_t* pull_chunk_table = nullptr;

    // RDMA buffers (multi-LSA-team only)
        uint64_t* dispatch_gin_G2S_flags;
        uint16_t* combine_gin_RED_tokens;
        float* combine_gin_RED_prob;
        uint16_t* combine_gin_G2S_tokens;
        float* combine_gin_G2S_prob;
        uint64_t* combine_gin_G2S_flags;

    // Pre-registered dispatch buffers (group-level, allocated during Group Create)
    // These are pre-registered with GIN to avoid ~60ms registration overhead during dispatch
        void* token_staging_buffer; // Pre-registered staging buffer for user tokens
        float* prob_buffer; // Pre-registered buffer for dense or compact prob rows

    // Group-scoped routing bitmap; shared by all handles on this group.
        uint8_t* global_routing_map = nullptr;
        size_t global_routing_map_size = 0;
    // Group-scoped uint16 topk routing map (pull dispatch only); order-preserving
    // alternative to the bitmap. Allocated only when pull is enabled.
        uint16_t* global_topk_idx = nullptr;

    // Merged IPC buffer (single cudaMalloc for all IPC-shared buffers)
        void* ipc_mega_buffer = nullptr;
        size_t ipc_mega_buffer_size = 0;
        ncclWindow_t intranode_mega_window = {};
        size_t ipc_dispatch_token_offset = 0;
        size_t ipc_dispatch_prob_offset = 0;
        size_t ipc_dispatch_meta_tables_offset = 0;   // count-mode receiver EM tables: [LERM meta] + published count rows
        size_t published_offset = 0; // sender-published count rows offset within the tables region
        size_t ipc_combine_token_offset = 0;
        size_t ipc_combine_prob_offset = 0;
        size_t ipc_pull_meta_offset = 0;  // fused pull-count metadata inbox region

        // Merged completion flags
        uint32_t* completion_flags_base = nullptr;
        ncclWindow_t completion_flags_window = {};
        // Push-combine peer gate (NCCL_EP_HT_COMBINE_PEER_GATE), carved from completion_flags_base:
        // [2, 2 + kCombGateMaxRanks) inbox (peer p writes slot p), then the local reduce count.
        uint32_t* comb_gate_inbox = nullptr;
        uint32_t* comb_gate_count = nullptr;
        uint32_t* comb_gate_peer_slots[kCombGateMaxRanks] = {};

        void* host_ptr_block = nullptr; // Single cudaHostAlloc for all pointer arrays

        // Config
        bool initialized;
        bool internode_initialized;
    } ht_buffers;

    // LL CFT (counted fabric transport) state; see nccl_ep_cft.h.
    ncclEpLlCftBuffers ll_cft_buffers;

    // HT eager recv sizing (config.max_recv_tokens_per_rank == NCCL_EP_AUTO):
    // max_recv_tokens holds the derived internal bound; the caller sizes
    // dispatch recv buffers to the actual recv count of the current routing.
    bool eager_mode;

    // Constructor to properly initialize all members
    ncclEpGroup()
        : comm(nullptr), nRanks(0), nMaxRanks(0), rank(0), nNodes(0), ep_workspace(nullptr), ws_dispatch_rankSentCnt(nullptr),
          ws_dispatch_rankArrivedCnt(nullptr), ws_dispatch_rankDone(nullptr), ws_combine_sync(nullptr),
          ws_dispatch_flat(nullptr), cuda_device_id(0), lsa_team_size(0),
          lsa_rank(0), rdma_team_size(0), rdma_rank(0), rdma_buffer(nullptr), rdma_buffer_size_alloc(0), config{},
          num_local_experts(0), num_attn_ranks(0), max_recv_tokens(0), device_sm(0), device_sm_count(0), max_dynamic_smem(0),
          last_ll_combine_warps_per_group(0), device_smem_optin(0),
          dispatch_copy_mode(nccl_ep::ht::DispatchCopyMode::kTma), shuffle_sms(0),
          ht_push_last_chunk_sms(0), ht_reduce_last_chunk_sms(0),
          preprocess_num_sms(0), ht_em_mode(HtEmMode::kLocalPermute), alloc{}, gpus_per_node(0), rank_in_node(0),
          node_id(0), num_nccl_comms(0), nccl_comms{}, nccl_dev_comm(nullptr), nccl_wins(nullptr),
          num_dispatch_signals(0), clean_barrier_signal_base(0), ht_buffers{}, eager_mode(false) {}
};

/**
 * Resolve whether this group must use the global-scan metadata path.
 *
 * An explicit public policy takes precedence. The legacy scan environment
 * override is honored only while the public policy remains AUTO.
 *
 * @param group Group whose metadata-exchange policy is being resolved.
 * @return true when fused count exchange is disabled in favor of global scan.
 */
static inline bool meta_exchange_force_scan(ncclEpGroup_t group) {
    return group->config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_FORCE_SCAN ||
           (group->config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_AUTO &&
            nccl_ep_env_flag_on(group->env.ht_ag_scan_mode));
}

/**
 * Resolve whether count exchange must complete before dispatch.
 *
 * This is the legacy comparison/debug override and applies only while the
 * public metadata-exchange policy remains AUTO.
 *
 * @param group Group whose metadata-exchange policy is being resolved.
 * @return true when count exchange should run unfused before dispatch.
 */
static inline bool meta_exchange_force_unfused(ncclEpGroup_t group) {
    return group->config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_AUTO &&
           nccl_ep_env_flag_on(group->env.ht_count_unfused);
}

/**
 * Validate that a proposed handle satisfies REQUIRE_FUSED.
 *
 * AUTO and FORCE_SCAN need no validation. REQUIRE_FUSED rejects any layout,
 * topology, sizing mode, or resolved HT flow that cannot use a fused count
 * path and reports the first actionable reason to stderr.
 *
 * @param group Group that will own the handle.
 * @param layout Proposed handle layout.
 * @param num_topk Proposed handle top-k count.
 * @return ncclSuccess when the policy is satisfied; ncclInvalidUsage otherwise.
 */
static inline ncclResult_t validate_required_fused_exchange(
    ncclEpGroup_t group, ncclEpLayout_t layout, int num_topk) {
    if (group->config.meta_exchange_policy != NCCL_EP_META_EXCHANGE_REQUIRE_FUSED)
        return ncclSuccess;

    const char* reason = nullptr;
    if (layout != NCCL_EP_LAYOUT_EXPERT_MAJOR && layout != NCCL_EP_LAYOUT_FLAT)
        reason = "only expert-major and flat layouts support fused metadata exchange";
    else if (group->eager_mode)
        reason = "eager sizing needs the recv count before dispatch";
    else if (group->rdma_team_size > 1)
        reason = "fused metadata exchange is single-LSA-team only";
    else if (num_topk > MAX_NUM_TOPK)
        reason = "num_topk exceeds the fused metadata limit";
    else if (layout == NCCL_EP_LAYOUT_FLAT && !flat_push_count_capable(group, layout) &&
             !dispatch_pull_count_capable(group, layout))
        reason = "flat fused metadata requires a supported push-pull or pull-push flow";
    else if (group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush &&
             group->config.num_experts > kTopkIdxInvalid)
        reason = "pull-push fused metadata requires num_experts <= 65535";
    else if (group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush &&
             !dispatch_pull_count_capable(group, layout))
        reason = "pull-push fused metadata count limits are exceeded";
    else if (group->ht_em_mode != ncclEpGroup::HtEmMode::kPullPush &&
             !dispatch_push_count_capable(group, layout))
        reason = "the resolved push-pull implementation does not support fused metadata";

    if (reason != nullptr) {
        fprintf(stderr, "ncclEpInitHandle: meta_exchange_policy=REQUIRE_FUSED rejected: %s\n", reason);
        return ncclInvalidUsage;
    }
    return ncclSuccess;
}

static void epPrintAutoRecvBudgetDetails(ncclEpGroup_t group) {
    const unsigned int topk = group->config.num_topk > 0 ? group->config.num_topk : 1u;
    fprintf(
        stderr,
        "NCCL EP: max_recv_tokens_per_rank=NCCL_EP_AUTO resolves to "
        "nRanks * max_dispatch_tokens_per_rank * max(num_topk, 1) = %d * %u * %u = %u "
        "slots per rank for the base group budget, the theoretical worst case in which every "
        "rank routes every token to this rank. Eager Expert-Major EM-permute handles may add "
        "per-expert alignment padding later. Set max_recv_tokens_per_rank explicitly to a "
        "realistic peak unless worst-case capacity is required.\n",
        group->nRanks,
        group->config.max_dispatch_tokens_per_rank,
        topk,
        group->config.max_recv_tokens_per_rank);
}

// The intra-LSA mega buffer is the one allocation sized directly by the resolved
// per-rank recv budget. With max_recv_tokens_per_rank=NCCL_EP_AUTO that budget is
// the theoretical worst case, so a failure here is usually the budget rather than
// a genuinely undersized device.
static void epWarnMegaBufferAllocFailed(ncclEpGroup_t group, size_t bytes) {
    fprintf(
        stderr,
        "NCCL EP: failed to allocate the HT intra-LSA staging buffer (%.2f MiB) for a recv "
        "budget of %u slots per rank\n",
        static_cast<double>(bytes) / (1024.0 * 1024.0),
        group->config.max_recv_tokens_per_rank);
    if (group->eager_mode) epPrintAutoRecvBudgetDetails(group);
}

static void epWarnAutoRecvBudget(ncclEpGroup_t group) {
    // Emit this once per group rather than once per rank. Launchers generally
    // collect rank 0's stderr, and repeating a multi-line warning on every rank
    // makes the actionable part harder to spot.
    if (group->rank != 0) return;

    fprintf(
        stderr,
        "NCCL EP WARNING: max_recv_tokens_per_rank was not specified "
        "(NCCL_EP_AUTO). Internal HT recv/staging buffers will use a theoretical worst-case "
        "base group budget that may consume excessive GPU memory or fail to allocate.\n");
    epPrintAutoRecvBudgetDetails(group);
}

// For tensors w/o external window, lazily bind the internal GIN window and offset.
// Tensors created from a user window already carry their own window; resolve
// their local data pointer here once a group/comm is available.
static ncclResult_t
resolveTensorWindowBinding(const ncclEpGroup_t ep_group, ncclEpTensor_t* tensor, uint64_t default_offset) {
    if (tensor == nullptr) {
        return ncclInvalidArgument;
    }

    // Empty tensors have no storage to bind. Leave data == nullptr (and the
    // window unbound) -- consumers must already treat empty tensors as
    // no-ops at the per-element level. Without this guard, the
    // ncclWinGetUserPtr call below would fail on a NULL win_hdl.
    if (tensorIsEmpty(tensor)) {
        return ncclSuccess;
    }

    const bool internode_initialized = ep_group->ht_buffers.internode_initialized;
    if (internode_initialized) {
        if (tensor->win_hdl == ncclWindow_t{}) {
            tensor->win_hdl = ep_group->gin_config.nccl_window;
            tensor->win_offset = default_offset;
        }
    }

    if (tensor->data != nullptr) {
        return ncclSuccess;
    }

    void* base_ptr = nullptr;
    ncclResult_t result = ncclWinGetUserPtr(ep_group->comm, tensor->win_hdl, &base_ptr);
    if (result != ncclSuccess) {
        return result;
    }
    if (base_ptr == nullptr) {
        return ncclInvalidUsage;
    }

    tensor->data = static_cast<void*>(static_cast<char*>(base_ptr) + tensor->win_offset);
    return ncclSuccess;
}

// Const-input overload: decides internally whether the tensor needs mutation
// (win_hdl assignment or data resolution). If so, copies to local_storage,
// resolves there, and sets *out to local_storage. Otherwise sets *out to the
// original tensor unchanged. Call sites always get back a fully resolved pointer
// without managing the copy themselves.
static ncclResult_t resolveTensorWindowBinding(
    const ncclEpGroup_t ep_group,
    const ncclEpTensor_t* tensor,
    ncclEpTensor_t* local_storage,
    uint64_t default_offset,
    const ncclEpTensor_t** out) {
    const bool internode_initialized = ep_group->ht_buffers.internode_initialized;
    const bool needs_win = internode_initialized && tensor->win_hdl == ncclWindow_t{};
    const bool needs_data = tensor->data == nullptr;
    if (!needs_win && !needs_data) {
        *out = tensor;
        return ncclSuccess;
    }
    tensor_temp_copy(local_storage, tensor);
    NCCLCHECK(resolveTensorWindowBinding(ep_group, local_storage, default_offset));
    *out = local_storage;
    return ncclSuccess;
}

// Local bytes of a tensor for diagnostics: data, else the user pointer of its window plus win_offset, for the
// product of its sizes times its element size. It neither changes the tensor nor fails: an absent or empty tensor,
// a window pointer NCCL cannot resolve, or a size that overflows size_t gives no range.
static ll::ByteRange tensorLocalByteRange(const ncclEpGroup_t ep_group, const ncclEpTensor_t* tensor) {
    if (tensor == nullptr || (tensor->ndim != 0 && tensor->sizes == nullptr)) {
        return {};
    }
    size_t bytes = ncclTypeSize(tensor->datatype);
    for (unsigned int i = 0; i < tensor->ndim && bytes != 0; ++i) {
        if (tensor->sizes[i] > std::numeric_limits<size_t>::max() / bytes) {
            return {};
        }
        bytes *= tensor->sizes[i];
    }
    const void* begin = tensor->data;
    if (bytes != 0 && begin == nullptr && tensor->win_hdl != ncclWindow_t{}) {
        void* base = nullptr;
        if (ncclWinGetUserPtr(ep_group->comm, tensor->win_hdl, &base) != ncclSuccess || base == nullptr) {
            return {};
        }
        begin = static_cast<const char*>(base) + tensor->win_offset;
    }
    return {begin, bytes};
}

// Signal tensors are 1D ncclInt32 local device storage, optionally bound through an NCCL window.
static ncclResult_t resolveLocalSignalTensor(
    ncclEpGroup_t group, const char* name, const ncclEpTensor_t* tensor, size_t capacity,
    ncclEpTensor_t& resolved) {
    // A zero capacity has no flag to write, so that caller may pass an empty or unbound tensor.
    if (capacity == 0) {
        resolved.data = nullptr;
        return ncclSuccess;
    }
    if (!tensorIsInitialised(tensor)) {
        fprintf(stderr, "%s must be a bound 1D ncclInt32 tensor of at least %zu entries (got %s)\n", name, capacity,
                tensor == nullptr ? "no tensor" : "an uninitialised tensor");
        return ncclInvalidArgument;
    }
    if (tensor->ndim != 1 || tensor->datatype != ncclInt32 || tensor->sizes == nullptr ||
        tensor->sizes[0] < capacity || !tensorHasBinding(tensor)) {
        fprintf(stderr,
                "%s must be a bound 1D ncclInt32 tensor of at least %zu entries (got ndim %u, dtype %d, sizes[0] "
                "%zu, %s)\n",
                name, capacity, tensor->ndim, static_cast<int>(tensor->datatype),
                tensor->ndim > 0 && tensor->sizes != nullptr ? static_cast<size_t>(tensor->sizes[0]) : size_t{0},
                tensorHasBinding(tensor) ? "bound" : "unbound");
        return ncclInvalidArgument;
    }
    tensor_temp_copy(&resolved, tensor);
    NCCLCHECK(resolveTensorWindowBinding(group, &resolved, 0));
    if (resolved.data == nullptr || (reinterpret_cast<uintptr_t>(resolved.data) % sizeof(uint32_t)) != 0) {
        fprintf(stderr, "%s must be 4-byte aligned device memory (got %p)\n", name, resolved.data);
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

// A tensor is on the zero-copy path when its window is user-provided,
// not the group-owned internal GIN window.
static bool tensorUsesExternalWindow(const ncclEpGroup_t ep_group, const ncclEpTensor_t* tensor) {
    // No window yet means a regular tensor - it may be lazily bound to the
    // internal window later, so do not classify it as external.
    if (tensor->win_hdl == ncclWindow_t{}) {
        return false;
    }

    return tensor->win_hdl != ep_group->gin_config.nccl_window;
}

// A window is registered on one comm, so a window-backed tensor cannot follow an
// elasticity-mode group to a new membership.
static bool anyTensorWindowBacked(std::initializer_list<const ncclEpTensor_t*> tensors) {
    for (const ncclEpTensor_t* tensor : tensors) {
        if (tensor != nullptr && tensor->win_hdl != ncclWindow_t{}) return true;
    }
    return false;
}

// Build per-LSA-rank pointers for a window-backed tensor so kernels can write
// directly to same-node peer buffers. The local pointer comes from tensor->data;
// peer pointers are resolved from the NCCL window plus the stored offset.
template <typename T>
static ncclResult_t
buildIntranodePtrArray(const ncclEpGroup_t group, const ncclEpTensor_t* tensor, std::vector<T*>& out_ptrs) {
    if (tensor == nullptr || tensor->win_hdl == ncclWindow_t{}) {
        return ncclInvalidUsage;
    }
    ncclEpTensor_t local;
    const ncclEpTensor_t* resolved;
    NCCLCHECK(resolveTensorWindowBinding(group, tensor, &local, 0, &resolved));

    out_ptrs.resize(group->lsa_team_size, nullptr);
    out_ptrs[group->lsa_rank] = static_cast<T*>(resolved->data);

    for (int i = 0; i < group->lsa_team_size; i++) {
        if (i == group->lsa_rank) continue;

        void* peer_ptr = nullptr;
        NCCL_CHECK_RESULT(ncclGetLsaDevicePointer(resolved->win_hdl, resolved->win_offset, i, &peer_ptr));

        out_ptrs[i] = static_cast<T*>(peer_ptr);
    }
    return ncclSuccess;
}

// Expert-Major duplication uses em_slot indexing when dispatch staging is needed.
// Auto selection enables zero-copy; env overrides can require staging.
static bool em_staging_indexed_by_em_slot(ncclEpGroup_t group, ncclEpLayout_t layout);
static ncclResult_t ht_query_num_recv_tokens(ncclEpHandle_t handle, cudaStream_t stream, unsigned int* num_recv_tokens);

// Physical flat recv-token capacity (before the per-token num_topk fan-out). Caps the
// EM-expanded recv budget and bounds all flat-indexed recv scratch.
static size_t ht_max_flat_recv_tokens(ncclEpGroup_t ep_group) {
    return std::min<size_t>(
        static_cast<size_t>(ep_group->max_recv_tokens),
        static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) *
            ep_group->lsa_team_size * ep_group->rdma_team_size);
}

// Flat extends the shared count-row prefix with deterministic source-chunk
// counts. EM keeps its existing row shape; the IPC inbox reserves the maximum.
static size_t ht_pull_count_row_ints(ncclEpGroup_t group, ncclEpLayout_t layout) {
    size_t ints = static_cast<size_t>(group->nRanks) + group->config.num_experts;
    if (layout == NCCL_EP_LAYOUT_FLAT) {
        const size_t chunks = nccl_ep::ceil_div<size_t>(group->config.max_dispatch_tokens_per_rank,
                                                       nccl_ep::ht::kFlatMetadataChunkTokens);
        ints += chunks * group->nRanks;
    }
    return ints;
}

// Local permute tiles em_permute_scratch holds hits rows for: the most blocks the permute can launch.
static size_t em_permute_tiles(ncclEpGroup_t group) {
    const size_t sms = group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalPermute ? group->shuffle_sms : 0u;
    return sms * nccl_ep::kLocalPermuteMaxBlocksPerSm;
}

// em_permute_scratch ints with hits rows for the first tiles local permute blocks.
static size_t em_permute_scratch_ints(ncclEpGroup_t group, size_t tiles) {
    return nccl_ep::ht::dispatch_permute_scratch_ints(group->num_local_experts, tiles);
}

// EM slot-order scratch is accessed with 128-bit loads and stores.
static ncclResult_t checkScratchAligned16(const void* ptr, const char* name) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15) != 0) {
        std::fprintf(stderr, "NCCL EP: alloc_fn returned %s not 16-byte aligned (%p)\n", name, ptr);
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

// Allocate group-shared count-mode / EM local-permute scratch buffers.
static void alloc_ht_count_scratch(ncclEpGroup_t ep_group) {
    CUDA_CHECK(ep_group->alloc.alloc_fn(
        reinterpret_cast<void**>(&ep_group->ht_buffers.count_scratch.em_permute_scratch),
        em_permute_scratch_ints(ep_group, em_permute_tiles(ep_group)) * sizeof(int32_t), ep_group->alloc.context));
    // In FLAT layout, each token is represented only once. Because of that,
    // ep_group->max_recv_tokens (which accounts for token duplication) is overkill here;
    // allocate only the minimally required space via ht_max_flat_recv_tokens(ep_group).
    if (ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalPermute) {
        const size_t topk_stride = ep_group->config.num_topk > 0
                                       ? static_cast<size_t>(ep_group->config.num_topk)
                                       : nccl_ep::ht::kEpCountMaxTopk;
        CUDA_CHECK(ep_group->alloc.alloc_fn(
            reinterpret_cast<void**>(&ep_group->ht_buffers.count_scratch.recv_topk_weights_flat),
            ht_max_flat_recv_tokens(ep_group) * topk_stride * sizeof(float),
            ep_group->alloc.context));
    }
}

// Free group-shared count-mode / EM local-permute scratch buffers.
static void free_ht_count_scratch(ncclEpGroup_t ep_group) {
    if (ep_group->ht_buffers.count_scratch.em_permute_scratch) {
        ep_group->alloc.free_fn(ep_group->ht_buffers.count_scratch.em_permute_scratch, ep_group->alloc.context);
        ep_group->ht_buffers.count_scratch.em_permute_scratch = nullptr;
    }
    if (ep_group->ht_buffers.count_scratch.recv_topk_weights_flat) {
        ep_group->alloc.free_fn(ep_group->ht_buffers.count_scratch.recv_topk_weights_flat, ep_group->alloc.context);
        ep_group->ht_buffers.count_scratch.recv_topk_weights_flat = nullptr;
    }
}

// pull_recv_cursor bytes of the cursors, flags and (lookback) the EM look-back words, 256 B aligned: the memset
// length and the offset of the signaled pull's chunk table.
static size_t pullCursorBytes(int lsa_ranks, int num_local_experts, size_t tokens, bool lookback) {
    const size_t words =
        nccl_ep::ht::dispatch_pull_cursor_ints(lsa_ranks, num_local_experts, static_cast<int>(tokens), lookback);
    return nccl_ep::align<size_t>(words * sizeof(int32_t), 256);
}

// Dispatch SMs used to size resources shared by both passes; launches use per-pass budgets.
static int ht_dispatch_sms_capacity(ncclEpGroup_t ep_group) {
    return static_cast<int>(nccl_ep::ht_dispatch_sms_capacity(
        ep_group->fwd_sms.dispatch, ep_group->fwd_sms.flat_dispatch,
        ep_group->bwd_sms.dispatch, ep_group->bwd_sms.flat_dispatch));
}

// Multi-LSA pass grids that differ need separate GIN tail signals and epochs.
static bool ht_dispatch_tail_signals_per_pass(ncclEpGroup_t ep_group) {
    return is_internode_available(ep_group) &&
           (ep_group->bwd_sms.dispatch != ep_group->fwd_sms.dispatch ||
            ep_group->bwd_sms.flat_dispatch != ep_group->fwd_sms.flat_dispatch);
}

// UNORDERED kernel: dispatch and combine share one GIN data-signal id range, one rail guard and one round
// counter (NCCL_EP_HT_GIN_UNORDERED_SHARE_DISPATCH_COMBINE_SIGNALS, on unless 0). Dispatch and combine of one
// group must not overlap. Warns when the variable is 1 but a condition keeps sharing off.
static bool ht_share_data_signals(ncclEpGroup_t ep_group) {
    const ncclEpEnvVar& var = ep_group->env.ht_gin_unordered_share_dispatch_combine_signals;
    if (var.is_set && !var.value.flag) return false;
    const char* off_reason = nullptr;
    if (nccl_ep::ht::ht_select_kernel_impl(&ep_group->env) != nccl_ep::ht::HtKernelImpl::kUnordered) {
        off_reason = "the HT kernel is not UNORDERED";
    } else if (nccl_ep_env_flag_on(ep_group->env.disable_guard)) {
        // A per-phase guard only proves a peer finished its previous phase of the same kind; the shared guard
        // proves it finished whichever phase ran last. Without the guard a peer's next phase could raise a
        // signal id the other phase is still waiting on, so the ranges must stay separate.
        off_reason = "NCCL_EP_DISABLE_GUARD is set";
    }
    if (off_reason == nullptr) return true;
    if (var.is_set && var.value.flag) {
        fprintf(stderr,
                "[HT GIN] Warning: NCCL_EP_HT_GIN_UNORDERED_SHARE_DISPATCH_COMBINE_SIGNALS=1 ignored (%s); "
                "dispatch and combine use separate signal pools\n",
                off_reason);
    }
    return false;
}

// Whether the puts of one batch from every sending LSA team add to one GIN signal id
// (NCCL_EP_HT_GIN_UNORDERED_SHARE_SIGNALS_ACROSS_LSA_TEAMS). Only the UNORDERED kernel with more than one LSA team
// and the guard enabled shares, and only when the variable is set to 1.
static bool ht_share_signals_across_lsa_teams(ncclEpGroup_t ep_group) {
    if (!is_internode_available(ep_group) ||
        nccl_ep::ht::ht_select_kernel_impl(&ep_group->env) != nccl_ep::ht::HtKernelImpl::kUnordered) {
        return false;
    }
    const ncclEpEnvVar& var = ep_group->env.ht_gin_unordered_share_signals_across_lsa_teams;
    if (var.is_set && !var.value.flag) return false;
    // The guard keeps a peer's puts for the next round off an id this rank is counting for the current round.
    if (nccl_ep_env_flag_on(ep_group->env.disable_guard)) {
        if (var.is_set) {
            fprintf(stderr,
                    "[HT GIN] Warning: NCCL_EP_HT_GIN_UNORDERED_SHARE_SIGNALS_ACROSS_LSA_TEAMS=1 ignored "
                    "(NCCL_EP_DISABLE_GUARD is set); each LSA team uses its own signal ids\n");
        }
        return false;
    }
    return var.is_set;
}

// HT Intra-LSA Initialization (adapted for public NCCL APIs)
static ncclResult_t
init_ht_intranode(ncclEpGroup_t ep_group, const ncclEpGroupConfig_t* in_config, cudaStream_t stream) {
    ncclComm_t comm = ep_group->comm;
    // HT topology uses NCCL team semantics (rail/lsa)
    int lsa_ranks = ep_group->lsa_team_size;
    int lsa_rank = ep_group->lsa_rank;
    ncclTeam lsa_team = ncclTeamLsa(comm);
    size_t max_token_bytes = ep_group->config.max_token_bytes;
    int num_local_experts = ep_group->num_local_experts;
    int max_recv_tokens = ep_group->max_recv_tokens;

    ep_group->ht_buffers.initialized = false;

    // =========================================================================
    // Phase 1: Allocate all buffers upfront
    // =========================================================================

    // Consolidated intra-LSA mega-buffer: single allocation for all 4 shared buffers.
    // Expert-prob buffers are sized by HT inner-domain cardinality (LSA team size).
    auto align_ipc = [](size_t s) -> size_t { return (s + 255) & ~size_t(255); };

    // max_recv_tokens is the resolved per-rank slot budget (see ncclEpCreateGroup).
    size_t max_output_slots = static_cast<size_t>(max_recv_tokens);
    // Token staging slots per direction; zero_copy elides both regions.
    // kLocalPermute uses rank-major writes, kLocalDup and kNvlinkDup use em_slot.
    // Eager mode: max_output_slots covers the raw worst case but no per-expert
    // pad slack (alignment is per-handle, unknown here). A dup-mode routing whose
    // padded total exceeds it traps at the scan instead of overrunning staging.
    const size_t flat_slots = static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) * ep_group->nRanks;
    // kLocalPermute FLAT staging holds one compacted row per received token; the dispatch
    // scan/count clamp the recv slot to min(max_recv budget, nRanks * max_dispatch) =
    // ht_max_flat_recv_tokens, so cap the row count there. kPullPush push-combine staging is
    // indexed at a padded per-expert stride that can exceed the flat recv cap, so it keeps the
    // full nRanks * max_dispatch fan-out. Dup modes stay at the EM-slot budget.
    size_t token_staging_slots;
    // Group storage must cover future Expert-Major handles; no handle layout exists yet.
    if (em_staging_indexed_by_em_slot(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR)) {
        // kNvlinkDup / kLocalDup: EM-slot indexed, full EM recv budget.
        token_staging_slots = max_output_slots;
    } else if (ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush) {
        // kPullPush: padded per-expert stride, full nRanks * max_dispatch fan-out.
        token_staging_slots = flat_slots;
    } else {
        // kLocalPermute (and any other flat-indexed mode): capped at the flat recv capacity.
        token_staging_slots = ht_max_flat_recv_tokens(ep_group);
    }
    ep_group->ht_buffers.token_staging_slots = token_staging_slots;
    // kPullPush sizes the dispatch token + prob staging to just per-rank
    // capacity: both back the non-window pull fallback (token rows and forward topk_weights that
    // peers pull from). The combine prob region holds the pushed-row flags under overflow drop.
    const bool pull_push = ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush;
    const size_t per_rank_tokens = static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank);
    size_t expert_output_token_sz = (pull_push ? per_rank_tokens : token_staging_slots) * max_token_bytes;
    // Dense prob staging shares the per-token slot index with the token staging above, so it
    // takes the same token_staging_slots row count (flat recv capacity for permute/FLAT,
    // max_output_slots for the em_slot dup modes).
    size_t expert_output_prob_sz = pull_push
        ? per_rank_tokens * MAX_NUM_TOPK * sizeof(float)
        : token_staging_slots * num_local_experts * lsa_ranks * sizeof(float);
    // Push-combine (kPullPush) writes at a padded per-row stride (anti-camping pad plus a
    // co-located backward prob row), so size its staging to match. Other EM modes index at
    // the natural row_bytes and never touch the pad, so they keep the unpadded size.
    size_t expert_input_token_sz =
        pull_push ? token_staging_slots * nccl_ep::ht::comb_stage_stride_bytes(
                        static_cast<int>(max_token_bytes), /*reserve_prob=*/true)
                  : token_staging_slots * max_token_bytes;
    // kPullPush with overflow drop keeps one int32 pushed-row flag per (token, source rank) here.
    size_t expert_input_prob_sz = token_staging_slots * num_local_experts * lsa_ranks * sizeof(float);
    if (pull_push) {
        const bool drop_flags = ep_group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP;
        expert_input_prob_sz = drop_flags ? per_rank_tokens * lsa_ranks * sizeof(int32_t) : 0;
    }

    // zero_copy elides both token regions (windowed tensors required). Under kPullPush the token
    // staging still backs the non-window pull fallback (input windowing is opt-in independently of
    // zero_copy, which only requires the output window), so keep it.
    const bool zero_copy = ep_group->config.zero_copy == NCCL_EP_ZERO_COPY_ON;
    const bool skip_token_staging = zero_copy && !pull_push;

    // QUANT_FWD scales are carved from each token slot's tail slack at dispatch (push staging and
    // kPullPush pull fallback alike), never a dedicated region. When token staging is elided
    // (skip_token_staging, zero_copy=ON), the caller must window outputs->scales too, so no
    // scratch is needed at all.
    size_t dispatch_token_aligned = skip_token_staging ? 0 : align_ipc(expert_output_token_sz);
    size_t dispatch_prob_aligned = align_ipc(expert_output_prob_sz);
    // Count-mode receiver EM tables: LERM bitmap rows, then one [cnt_rank | cnt_expert] row
    // per sender. Single-LSA-team only; per-token weights are receiver-local and stay out
    // of this IPC region.
    // LERM is a packed bitmap: ceil(num_local_experts/64) u64 words per slot.
    const size_t lerm_words = nccl_ep::ceil_div<size_t>(static_cast<size_t>(num_local_experts), 64);
    // Group creation runs before any handle layout is known. EXPERT_MAJOR is a
    // hypothetical capability probe: could this group support a future expert-major
    // push-count handle? The result only sizes group-shared storage; handle setup
    // calls the same helper with the handle's actual layout before activating the path.
    const bool group_count_capable =
        dispatch_push_count_capable(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR);
    // LERM bitmap rows, then one published [cnt_rank | cnt_expert] count row per sender.
    // Both regions are skipped when the group can't take the count path.
    const size_t count_row_ints =
        static_cast<size_t>(ep_group->nRanks) + ep_group->config.num_experts;
    size_t published_offset = 0;
    size_t dispatch_meta_tables_aligned = 0;
    if (group_count_capable) {
        published_offset = align_ipc(max_output_slots * lerm_words * sizeof(uint64_t));
        dispatch_meta_tables_aligned =
            published_offset +
            align_ipc(static_cast<size_t>(ep_group->nRanks) * count_row_ints * sizeof(int32_t));
    }
    ep_group->ht_buffers.published_offset = published_offset;
    size_t combine_token_aligned = skip_token_staging ? 0 : align_ipc(expert_input_token_sz);
    size_t combine_prob_aligned = align_ipc(expert_input_prob_sz);

    // Fused pull-count metadata inbox: one [count row | uint16 topk] row per source rank, then their token counts.
    // Single-LSA-team, non-eager pull-push only; same NCCL_EP_HT_AG_SCAN_MODE fallback gate
    // as dispatch_push_count_capable (see dispatch_pull_count_capable), so it must match that
    // gate exactly, or the mega-buffer region this rank allocates disagrees with what dispatch
    // expects to publish into.
    const bool group_pull_count_capable =
        dispatch_pull_count_capable(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR) ||
        dispatch_pull_count_capable(ep_group, NCCL_EP_LAYOUT_FLAT);
    // Collective: every rank must agree, since a peer resolves pull_meta_ptrs[i] from its own
    // group_pull_count_capable applied to peer i's IPC base -- a mismatched peer (e.g. stale env
    // var on one rank) would otherwise compute an out-of-bounds NVLink pointer into that peer.
    {
        const unsigned int pull_count = group_pull_count_capable ? 1u : 0u;
        std::vector<unsigned int> all_pull_count(ep_group->nRanks, 0);
        all_pull_count[ep_group->rank] = pull_count;
        ncclAllGatherHost(
            all_pull_count.data(), sizeof(unsigned int), ep_group->rank, ep_group->nRanks, comm, stream);
        for (int r = 1; r < ep_group->nRanks; ++r) {
            EP_HOST_ASSERT(
                all_pull_count[r] == all_pull_count[0] &&
                "ncclEpCreateGroup: fused pull-count capability must resolve identically across ranks");
        }
    }
    const size_t pull_meta_row_bytes =
        ht_pull_count_row_ints(ep_group, NCCL_EP_LAYOUT_FLAT) * sizeof(int32_t) +
        per_rank_tokens * static_cast<size_t>(MAX_NUM_TOPK) * sizeof(uint16_t);
    const size_t pull_meta_stride = nccl_ep::align<size_t>(pull_meta_row_bytes, 16);
    size_t pull_meta_aligned = group_pull_count_capable
        ? align_ipc(static_cast<size_t>(ep_group->nRanks) * (pull_meta_stride + sizeof(int32_t))) : 0;

    struct StagingSegment {
        const char* name;
        size_t size;
    };
    const StagingSegment staging_segments[] = {
        {"dispatch token", dispatch_token_aligned},
        {"dispatch probability", dispatch_prob_aligned},
        {"combine token", combine_token_aligned},
        {"combine probability", combine_prob_aligned},
    };
    for (const StagingSegment& segment : staging_segments) {
        if ((segment.size & 255) != 0) {
            std::fprintf(
                stderr,
                "NCCL EP: HT %s staging segment size is not 256-byte aligned (%zu bytes)\n",
                segment.name,
                segment.size);
            return ncclInternalError;
        }
    }

    // NCCL_EP_HT_PULL_PUSH_SHARE_STAGING (pull-push only): dispatch staging aliases the
    // combine token region; dispatch and combine never run concurrently.
    const bool share_staging = pull_push && dispatch_meta_tables_aligned == 0 &&
                               nccl_ep_env_flag_on(ep_group->env.ht_pull_push_share_staging);
    const size_t dispatch_staging_end = dispatch_token_aligned + dispatch_prob_aligned;
    const size_t combine_token_offset = share_staging ? 0 : dispatch_staging_end + dispatch_meta_tables_aligned;
    const size_t combine_prob_offset = share_staging ? std::max(dispatch_staging_end, combine_token_aligned)
                                                     : combine_token_offset + combine_token_aligned;

    size_t mega_sz = combine_prob_offset + combine_prob_aligned + pull_meta_aligned;
    {
        ncclResult_t mega_res = ncclMemAlloc(&ep_group->ht_buffers.ipc_mega_buffer, mega_sz);
        if (mega_res != ncclSuccess) epWarnMegaBufferAllocFailed(ep_group, mega_sz);
        NCCL_CHECK_RESULT(mega_res);
    }
    ep_group->ht_buffers.ipc_mega_buffer_size = mega_sz;

    uint8_t* mega_base = static_cast<uint8_t*>(ep_group->ht_buffers.ipc_mega_buffer);
    if ((reinterpret_cast<uintptr_t>(mega_base) & 255) != 0) {
        std::fprintf(
            stderr,
            "NCCL EP: HT staging mega-buffer is not 256-byte aligned (%p)\n",
            static_cast<void*>(mega_base));
        return ncclInternalError;
    }
    // Chain each region offset off the previous one so the layout stays correct if a
    // segment size changes: offset[n] = offset[n-1] + size[n-1].
    ep_group->ht_buffers.ipc_dispatch_token_offset = 0;
    ep_group->ht_buffers.expert_output_token = skip_token_staging ? nullptr : mega_base;

    ep_group->ht_buffers.ipc_dispatch_prob_offset =
        ep_group->ht_buffers.ipc_dispatch_token_offset + dispatch_token_aligned;
    ep_group->ht_buffers.expert_output_prob =
        reinterpret_cast<float*>(mega_base + ep_group->ht_buffers.ipc_dispatch_prob_offset);

    // No dedicated scale region: QUANT_FWD scales are carved from the token slot tails at dispatch.
    ep_group->ht_buffers.ipc_dispatch_meta_tables_offset =
        ep_group->ht_buffers.ipc_dispatch_prob_offset + dispatch_prob_aligned;
    ep_group->ht_buffers.expert_output_meta_tables =
        mega_base + ep_group->ht_buffers.ipc_dispatch_meta_tables_offset;
    // One-time zero of the count landing rows (bootstrap only; overwritten per round).
    CUDA_CHECK(cudaMemsetAsync(
        ep_group->ht_buffers.expert_output_meta_tables + published_offset, 0,
        dispatch_meta_tables_aligned - published_offset, stream));

    // combine_token_offset overlaps the dispatch regions when share_staging is on.
    ep_group->ht_buffers.ipc_combine_token_offset = combine_token_offset;
    ep_group->ht_buffers.expert_input_token =
        skip_token_staging ? nullptr :
                    reinterpret_cast<uint16_t*>(mega_base + ep_group->ht_buffers.ipc_combine_token_offset);

    ep_group->ht_buffers.ipc_combine_prob_offset = combine_prob_offset;
    ep_group->ht_buffers.expert_input_prob =
        reinterpret_cast<float*>(mega_base + ep_group->ht_buffers.ipc_combine_prob_offset);

    // One-time arm of the push-combine row flags: -1, which no push writes (combine_row_flag).
    if (pull_push && ep_group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP) {
        CUDA_CHECK(cudaMemsetAsync(ep_group->ht_buffers.expert_input_prob, 0xFF, expert_input_prob_sz, stream));
    }

    ep_group->ht_buffers.ipc_pull_meta_offset = combine_prob_offset + combine_prob_aligned;
    ep_group->ht_buffers.pull_meta_staging =
        group_pull_count_capable ? mega_base + ep_group->ht_buffers.ipc_pull_meta_offset : nullptr;

    // Host pointer arrays indexed by HT local rank within LSA team.
    size_t host_block_sz = sizeof(void*) * lsa_ranks + sizeof(float*) * lsa_ranks // dispatch prob
                           + sizeof(void*) * lsa_ranks     // dispatch scales
                           + sizeof(uint8_t*) * lsa_ranks  // dispatch count tables (count mode)
                           + sizeof(uint8_t*) * lsa_ranks  // pull-native count/topk staging
                           + sizeof(uint16_t*) * lsa_ranks + sizeof(float*) * lsa_ranks;
    CUDA_CHECK(cudaHostAlloc(&ep_group->ht_buffers.host_ptr_block, host_block_sz, cudaHostAllocMapped));

    uint8_t* hptr = static_cast<uint8_t*>(ep_group->ht_buffers.host_ptr_block);
    ep_group->ht_buffers.dispatch_expert_output_token_buffer_ptrs = reinterpret_cast<void**>(hptr);
    hptr += sizeof(void*) * lsa_ranks;
    ep_group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs = reinterpret_cast<float**>(hptr);
    hptr += sizeof(float*) * lsa_ranks;
    ep_group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs = reinterpret_cast<void**>(hptr);
    hptr += sizeof(void*) * lsa_ranks;
    ep_group->ht_buffers.dispatch_push_count_meta_table_ptrs = reinterpret_cast<uint8_t**>(hptr);
    hptr += sizeof(uint8_t*) * lsa_ranks;
    ep_group->ht_buffers.pull_meta_ptrs = reinterpret_cast<uint8_t**>(hptr);
    hptr += sizeof(uint8_t*) * lsa_ranks;
    ep_group->ht_buffers.combine_expert_input_token_buffer_ptrs = reinterpret_cast<uint16_t**>(hptr);
    hptr += sizeof(uint16_t*) * lsa_ranks;
    ep_group->ht_buffers.combine_expert_input_prob_buffer_ptrs = reinterpret_cast<float**>(hptr);


    // Merged completion flags: allocate on all ranks as we will window register is collective
    NCCL_CHECK_RESULT(
        ncclMemAlloc(reinterpret_cast<void**>(&ep_group->ht_buffers.completion_flags_base), kCompletionFlagsBytes));
    CUDA_CHECK(cudaMemsetAsync(ep_group->ht_buffers.completion_flags_base, 0, kCompletionFlagsBytes, stream));
    ep_group->ht_buffers.comb_gate_inbox = ep_group->ht_buffers.completion_flags_base + 2;
    ep_group->ht_buffers.comb_gate_count = ep_group->ht_buffers.comb_gate_inbox + kCombGateMaxRanks;
    ep_group->ht_buffers.dispatch_lsa_S2G_flags = ep_group->ht_buffers.completion_flags_base;
    ep_group->ht_buffers.combine_lsa_S2G_flags = ep_group->ht_buffers.completion_flags_base + 1;

    // Per-rank (not IPC-shared) device counter block. Layout (offsets in bytes):
    //   [ 0..8)  dispatch_expected_gin_flag_val  (uint64_t)
    //   [ 8..16) combine_expected_gin_flag_val   (uint64_t)
    //   [16..20) dispatch_expected_lsa_flag_val (uint32_t)
    //   [20..24) combine_expected_lsa_flag_val  (uint32_t)
    //   [24..28) dispatch_grid_barrier_counter      (uint32_t)
    //   [28..32) dispatch_head_sync_counter         (uint32_t; signaled pull row-map arrival count)
    //   [32..36) combine_grid_barrier_counter       (uint32_t)
    //   [36..40) combine_head_sync_counter          (uint32_t; pull/push combine_push pool counter)
    //   [40..56) combine_push_done                  (uint32_t[4])
    //   [56..64) combine_push_call                  (uint64_t)
    // Only split multi-LSA dispatch grids (ht_dispatch_tail_signals_per_pass) add:
    //   [64..72) dispatch_fwd_tail_signal_val       (uint64_t)
    //   [72..80) dispatch_bwd_tail_signal_val       (uint64_t)
    {
        const bool split_tail = ht_dispatch_tail_signals_per_pass(ep_group);
        constexpr size_t kCounterBlockBytesMax = 80;
        const size_t kCounterBlockBytes = split_tail ? kCounterBlockBytesMax : 64;
        void* block = nullptr;
        CUDA_CHECK(ep_group->alloc.alloc_fn(&block, kCounterBlockBytes, ep_group->alloc.context));
        ep_group->ht_buffers.dev_counter_block = block;
        auto* base = reinterpret_cast<uint8_t*>(block);
        ep_group->ht_buffers.dispatch_expected_gin_flag_val = reinterpret_cast<uint64_t*>(base + 0);
        ep_group->ht_buffers.combine_expected_gin_flag_val = reinterpret_cast<uint64_t*>(base + 8);
        ep_group->ht_buffers.dispatch_expected_lsa_flag_val = reinterpret_cast<uint32_t*>(base + 16);
        ep_group->ht_buffers.combine_expected_lsa_flag_val = reinterpret_cast<uint32_t*>(base + 20);
        ep_group->ht_buffers.dispatch_grid_barrier_counter = reinterpret_cast<uint32_t*>(base + 24);
        ep_group->ht_buffers.combine_grid_barrier_counter = reinterpret_cast<uint32_t*>(base + 32);
        ep_group->ht_buffers.combine_push_done = reinterpret_cast<uint32_t*>(base + 40);
        ep_group->ht_buffers.combine_push_call = reinterpret_cast<uint64_t*>(base + 56);
        // Both directions share the dispatch GIN epoch unless split grids give each its own.
        ep_group->ht_buffers.dispatch_fwd_tail_signal_val =
            split_tail ? reinterpret_cast<uint64_t*>(base + 64) : ep_group->ht_buffers.dispatch_expected_gin_flag_val;
        ep_group->ht_buffers.dispatch_bwd_tail_signal_val =
            split_tail ? reinterpret_cast<uint64_t*>(base + 72) : ep_group->ht_buffers.dispatch_expected_gin_flag_val;

        // Initialize the expected counters to the first-invocation value
        // (grid-barrier counters stay at 0). Bootstrap is outside any user
        // CUDA-graph capture, so a one-shot H2D memcpy + stream sync is safe.
        const bool is_single_node = !is_internode_available(ep_group);  // no cross-LSA-team RDMA
        const uint64_t init_rdma = is_single_node ? 0ull : 1ull;
        const uint32_t init_intra = static_cast<uint32_t>(ep_group->lsa_team_size);
        uint8_t host_init[kCounterBlockBytesMax] = {0};
        std::memcpy(host_init + 0, &init_rdma, sizeof(init_rdma));
        std::memcpy(host_init + 8, &init_rdma, sizeof(init_rdma));
        std::memcpy(host_init + 16, &init_intra, sizeof(init_intra));
        std::memcpy(host_init + 20, &init_intra, sizeof(init_intra));
        if (split_tail) {
            std::memcpy(host_init + 64, &init_rdma, sizeof(init_rdma));
            std::memcpy(host_init + 72, &init_rdma, sizeof(init_rdma));
        }
        CUDA_CHECK(cudaMemcpyAsync(block, host_init, kCounterBlockBytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Group-shared count-mode / EM local-permute scratch (zeroed/written per dispatch).
    alloc_ht_count_scratch(ep_group);
    if (ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalPermute) {
        NCCLCHECK(checkScratchAligned16(ep_group->ht_buffers.count_scratch.em_permute_scratch, "em_permute_scratch"));
    }

    // Groups a dispatch signal is admissible in (requireDispatchSignalSupported).
    const bool group_dispatch_signal_admissible =
        ht_pull_enabled(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR) && !is_internode_available(ep_group) &&
        !nccl_ep_env_flag_on(ep_group->env.ht_unfused_sync);

    // Pull-count map-build cursors (per-rank recv + per-expert EM); zeroed per dispatch.
    // +1 trailing int: DROP-mode phantom-row fixup's grid arrival counter (see allow_overflow_drop's doc comment on
    // local_permute_dup_param_t in ht_ep.cuh). +1 more: MAP chunk claim counter after layout_ready.
    // Then, where EM pull-count can run in source order (NCCL_EP_DETERMINISTIC), the EM look-back words
    // (pullCursorBytes), zeroed per dispatch.
    // Then, only where an expert-major pull-count dispatch can be signaled, the ordered signaled pull's chunk table
    // (pullCursorBytes), written before use.
    // TODO: reserve the table only for groups that actually signal. Group creation cannot tell, so a group that never
    // passes outputs->dispatch_signal still pays 40 bytes per source chunk.
    if (group_pull_count_capable) {
        const bool chunk_table = group_dispatch_signal_admissible &&
                                 dispatch_pull_count_capable(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR);
        const size_t table_offset =
            pullCursorBytes(lsa_ranks, num_local_experts, ep_group->config.max_dispatch_tokens_per_rank,
                            dispatch_pull_count_capable(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR) &&
                                nccl_ep_env_deterministic(ep_group->env));
        CUDA_CHECK(ep_group->alloc.alloc_fn(
            reinterpret_cast<void**>(&ep_group->ht_buffers.pull_recv_cursor),
            chunk_table ? table_offset +
                              nccl_ep::ht::dispatch_pull_chunk_table_bytes(
                                  lsa_ranks, static_cast<int>(ep_group->config.max_dispatch_tokens_per_rank))
                        : table_offset,
            ep_group->alloc.context));
        ep_group->ht_buffers.pull_chunk_table =
            chunk_table ? reinterpret_cast<uint8_t*>(ep_group->ht_buffers.pull_recv_cursor) + table_offset : nullptr;
        if (dispatch_pull_count_capable(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR)) {
            NCCLCHECK(checkScratchAligned16(ep_group->ht_buffers.pull_recv_cursor, "pull_recv_cursor"));
        }
    }

    // Signal workspace for the receive budget at the smallest tile and with a per-call row map, so a signaled
    // dispatch of a fixed-budget group allocates nothing and can be captured from its first call. An eager group
    // cannot be captured and grows the workspace at its first signaled dispatch (ncclEpDispatch).
    // TODO: reserve only for groups that actually signal. Admissibility is all this point knows, so a group that
    // never passes outputs->dispatch_signal still pays about 6 bytes per receive slot.
    if (group_dispatch_signal_admissible && !ep_group->eager_mode) {
        NCCLCHECK(reserveDispatchSignalScratch(
            ep_group, nccl_ep::dispatch_signal_scratch_words(max_recv_tokens, 1, true), stream));
    }

    // =========================================================================
    // Phase 2: Register windows for shared intra-LSA regions
    // Consolidated registration: mega buffer (token+prob+combine) & completion flags
    // =========================================================================
    // Register the mega buffer
    NCCL_CHECK_RESULT(ncclCommWindowRegister(
        comm,
        ep_group->ht_buffers.ipc_mega_buffer,
        mega_sz,
        &ep_group->ht_buffers.intranode_mega_window,
        NCCL_WIN_COLL_SYMMETRIC));

    // Register the completion flags
    NCCL_CHECK_RESULT(ncclCommWindowRegister(
        comm,
        ep_group->ht_buffers.completion_flags_base,
        kCompletionFlagsBytes,
        &ep_group->ht_buffers.completion_flags_window,
        NCCL_WIN_COLL_SYMMETRIC));

    // =========================================================================
    // Phase 3: Resolve LSA-team peer pointers from NCCL windows.
    // Indexed by HT local rank (LSA team rank)
    // =========================================================================

    for (int i = 0; i < lsa_ranks; i++) {
        if (i == lsa_rank) {
            ep_group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[i] = ep_group->ht_buffers.expert_output_token;
            ep_group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[i] = ep_group->ht_buffers.expert_output_prob;
            ep_group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[i] = nullptr;
            ep_group->ht_buffers.dispatch_push_count_meta_table_ptrs[i] = ep_group->ht_buffers.expert_output_meta_tables;
            ep_group->ht_buffers.pull_meta_ptrs[i] = ep_group->ht_buffers.pull_meta_staging;
            ep_group->ht_buffers.combine_expert_input_token_buffer_ptrs[i] = ep_group->ht_buffers.expert_input_token;
            ep_group->ht_buffers.combine_expert_input_prob_buffer_ptrs[i] = ep_group->ht_buffers.expert_input_prob;
        } else {
            void* peer_base = nullptr;
            NCCL_CHECK_RESULT(ncclGetLsaDevicePointer(ep_group->ht_buffers.intranode_mega_window, 0, i, &peer_base));
            uint8_t* pb = static_cast<uint8_t*>(peer_base);
            if ((reinterpret_cast<uintptr_t>(pb) & 255) != 0) {
                std::fprintf(
                    stderr,
                    "NCCL EP: HT staging peer pointer for rank %d is not 256-byte aligned (%p)\n",
                    ncclTeamRankToWorld(comm, lsa_team, i),
                    peer_base);
                return ncclInternalError;
            }
            ep_group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[i] =
                skip_token_staging ? nullptr : pb + ep_group->ht_buffers.ipc_dispatch_token_offset;
            ep_group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[i] =
                reinterpret_cast<float*>(pb + ep_group->ht_buffers.ipc_dispatch_prob_offset);
            ep_group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[i] = nullptr;
            ep_group->ht_buffers.dispatch_push_count_meta_table_ptrs[i] =
                pb + ep_group->ht_buffers.ipc_dispatch_meta_tables_offset;
            ep_group->ht_buffers.pull_meta_ptrs[i] =
                group_pull_count_capable ? pb + ep_group->ht_buffers.ipc_pull_meta_offset : nullptr;
            ep_group->ht_buffers.combine_expert_input_token_buffer_ptrs[i] =
                skip_token_staging ? nullptr : reinterpret_cast<uint16_t*>(pb + ep_group->ht_buffers.ipc_combine_token_offset);
            ep_group->ht_buffers.combine_expert_input_prob_buffer_ptrs[i] =
                reinterpret_cast<float*>(pb + ep_group->ht_buffers.ipc_combine_prob_offset);
        }
    }

    // Peer gate slots: my slot (index lsa_rank) in every team peer's inbox. Only for a peer-gate
    // group: comb_gate_peer_slots holds kCombGateMaxRanks entries, and other flows (AUTO or explicit
    // push/pull) may run larger teams.
    if (ep_group->comb_peer_gate && lsa_ranks > kCombGateMaxRanks) {
        fprintf(stderr, "NCCL EP: NCCL_EP_HT_COMBINE_PEER_GATE supports at most %d ranks in one LSA team\n",
                kCombGateMaxRanks);
        return ncclInvalidUsage;
    }
    for (int i = 0; ep_group->comb_peer_gate && i < lsa_ranks; i++) {
        uint32_t* flags = ep_group->ht_buffers.completion_flags_base;
        if (i != lsa_rank) {
            void* ptr = nullptr;
            NCCL_CHECK_RESULT(ncclGetPeerDevicePointer(
                ep_group->ht_buffers.completion_flags_window, 0, ncclTeamRankToWorld(comm, lsa_team, i), &ptr));
            flags = static_cast<uint32_t*>(ptr);
        }
        ep_group->ht_buffers.comb_gate_peer_slots[i] = flags + 2 + lsa_rank;
    }

    // Merged completion flags: resolve rank0 pointer from window.
    if (lsa_rank != 0) {
        void* ptr = nullptr;
        NCCL_CHECK_RESULT(ncclGetLsaDevicePointer(ep_group->ht_buffers.completion_flags_window, 0, 0, &ptr));
        ep_group->ht_buffers.dispatch_lsa_S2G_flags = static_cast<uint32_t*>(ptr);
        ep_group->ht_buffers.combine_lsa_S2G_flags = static_cast<uint32_t*>(ptr) + 1;
    }

    ep_group->ht_buffers.initialized = true;
    CUDA_CHECK(cudaDeviceSynchronize());

    return ncclSuccess;
}

// HT Intra-LSA Cleanup
static ncclResult_t destroy_ht_intranode(ncclEpGroup_t ep_group) {
    if (!ep_group->ht_buffers.initialized) return ncclSuccess;

    if (ep_group->ht_buffers.intranode_mega_window != ncclWindow_t{}) {
        NCCL_CHECK_RESULT(ncclCommWindowDeregister(ep_group->comm, ep_group->ht_buffers.intranode_mega_window));
        ep_group->ht_buffers.intranode_mega_window = {};
    }
    if (ep_group->ht_buffers.completion_flags_window != ncclWindow_t{}) {
        NCCL_CHECK_RESULT(ncclCommWindowDeregister(ep_group->comm, ep_group->ht_buffers.completion_flags_window));
        ep_group->ht_buffers.completion_flags_window = {};
    }

    // Free consolidated intra-LSA mega-buffer (replaces 4 individual cudaFree calls)
    if (ep_group->ht_buffers.ipc_mega_buffer) {
        NCCL_CHECK_RESULT(ncclMemFree(ep_group->ht_buffers.ipc_mega_buffer));
        ep_group->ht_buffers.ipc_mega_buffer = nullptr;
        ep_group->ht_buffers.ipc_mega_buffer_size = 0;
        ep_group->ht_buffers.expert_output_token = nullptr;
        ep_group->ht_buffers.expert_output_prob = nullptr;
        ep_group->ht_buffers.expert_output_meta_tables = nullptr;
        ep_group->ht_buffers.expert_input_token = nullptr;
        ep_group->ht_buffers.expert_input_prob = nullptr;
        ep_group->ht_buffers.pull_meta_staging = nullptr;
    }
    // Free the consolidated counter block (grid barriers + expected counters).
    if (ep_group->ht_buffers.dev_counter_block) {
        ep_group->alloc.free_fn(ep_group->ht_buffers.dev_counter_block, ep_group->alloc.context);
        ep_group->ht_buffers.dev_counter_block = nullptr;
        ep_group->ht_buffers.dispatch_grid_barrier_counter = nullptr;
        ep_group->ht_buffers.combine_grid_barrier_counter = nullptr;
        ep_group->ht_buffers.combine_push_done = nullptr;
        ep_group->ht_buffers.combine_push_call = nullptr;
        ep_group->ht_buffers.dispatch_expected_gin_flag_val = nullptr;
        ep_group->ht_buffers.dispatch_expected_lsa_flag_val = nullptr;
        ep_group->ht_buffers.combine_expected_gin_flag_val = nullptr;
        ep_group->ht_buffers.combine_expected_lsa_flag_val = nullptr;
        ep_group->ht_buffers.dispatch_fwd_tail_signal_val = nullptr;
        ep_group->ht_buffers.dispatch_bwd_tail_signal_val = nullptr;
    }

    // Free group-shared count-mode / EM local-permute scratch
    free_ht_count_scratch(ep_group);

    // Free pull-count map-build cursors
    if (ep_group->ht_buffers.pull_recv_cursor) {
        ep_group->alloc.free_fn(ep_group->ht_buffers.pull_recv_cursor, ep_group->alloc.context);
        ep_group->ht_buffers.pull_recv_cursor = nullptr;
        ep_group->ht_buffers.pull_chunk_table = nullptr;
    }

    // Free merged completion flags local allocation
    if (ep_group->ht_buffers.completion_flags_base) {
        NCCL_CHECK_RESULT(ncclMemFree(ep_group->ht_buffers.completion_flags_base));
        ep_group->ht_buffers.completion_flags_base = nullptr;
    }
    ep_group->ht_buffers.dispatch_lsa_S2G_flags = nullptr;
    ep_group->ht_buffers.combine_lsa_S2G_flags = nullptr;

    // Free consolidated host pointer block
    if (ep_group->ht_buffers.host_ptr_block) {
        cudaFreeHost(ep_group->ht_buffers.host_ptr_block);
        ep_group->ht_buffers.host_ptr_block = nullptr;
    }

    ep_group->ht_buffers.initialized = false;
    return ncclSuccess;
}

// CUDACHECK_RET macro for CUDA calls in functions returning ncclResult_t
#ifndef CUDACHECK_RET
#define CUDACHECK_RET(cmd) \
    do { \
        cudaError_t err = cmd; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error %s:%d '%s'\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            return ncclInternalError; \
        } \
    } while (0)
#endif

// Constants for GIN configuration
static constexpr int NCCL_EP_HT_GIN_MAX_CONTEXTS = 32;
static constexpr int NCCL_EP_HT_GIN_CTXS_PER_COMM = 4;

static ncclResult_t devCommHostBytes(ncclComm_t comm, size_t* outBytes) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCLCHECK(ncclCommQueryProperties(comm, &props));
    *outBytes = props.devCommRuntimeVersionSize;
#else
    // Add DevComm padding for backward compatibility when NCCL_DEV_API_JIT selects a newer runtime layout.
    constexpr size_t kDevCommBackwardCompatPadding = 128;
    *outBytes = sizeof(ncclDevComm_t) + kDevCommBackwardCompatPadding;
#endif
    return ncclSuccess;
}

static ncclResult_t commAllocHost(ncclComm_t comm, ncclDevComm_t** outDevComm, size_t* outBytes) {
    NCCLCHECK(devCommHostBytes(comm, outBytes));
    *outDevComm = static_cast<ncclDevComm_t*>(calloc(1, *outBytes));
    if (*outDevComm == nullptr) {
        return ncclSystemError;
    }
    return ncclSuccess;
}

// Creates a devComm into a caller-owned host buffer of devCommHostBytes(comm) bytes.
static ncclResult_t devCommCreateInto(ncclComm_t comm, ncclDevCommRequirements* reqs,
                                      ncclDevComm_t* devComm, size_t bytes) {
    memset(devComm, 0, bytes);
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    reqs->useRuntimeVersion = true;
#endif
    return ncclDevCommCreate(comm, reqs, devComm);
}

static ncclResult_t devCommCreate(ncclComm_t comm, ncclDevCommRequirements* reqs,
                                  ncclDevComm_t** outDevComm, size_t* outBytes) {
    NCCLCHECK(commAllocHost(comm, outDevComm, outBytes));

    ncclResult_t result = devCommCreateInto(comm, reqs, *outDevComm, *outBytes);
    if (result != ncclSuccess) {
        free(*outDevComm);
        *outDevComm = nullptr;
        *outBytes = 0;
        return result;
    }
    return ncclSuccess;
}

// A host device communicator that asks NCCL for its CFT endpoints. NCCL creates
// the counted endpoints only when a window registered with NCCL_WIN_CFT_COUNTED
// already exists, so nccl_ep_cft_init calls this after registering its buffer.
ncclResult_t ncclEpCftDevCommAlloc(ncclComm_t comm, ncclDevComm_t** dev_comm, size_t* bytes) {
    return commAllocHost(comm, dev_comm, bytes);
}

ncclResult_t ncclEpCftDevCommCreate(ncclComm_t comm, ncclDevComm_t* dev_comm, size_t bytes) {
#if NCCL_EP_CFT_BUILD
    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.cftCaps = NCCL_CFT;
    return devCommCreateInto(comm, &reqs, dev_comm, bytes);
#else
    (void)comm; (void)dev_comm; (void)bytes;
    return ncclInvalidUsage;  // Unreachable: the only caller is guarded by NCCL_EP_CFT_BUILD.
#endif
}

ncclResult_t ncclEpCftDevCommDestroy(ncclComm_t comm, ncclDevComm_t* dev_comm) {
    if (dev_comm == nullptr) return ncclSuccess;
    const ncclResult_t result = ncclDevCommDestroy(comm, dev_comm);
    free(dev_comm);
    return result;
}

// Allocate and populate the device copy. On failure, destroy and free the host
// DevComm, free any device allocation, and null both output pointers.
static ncclResult_t devCommAllocAndCopyToDevice(ncclComm_t comm, ncclDevComm_t** hostDevComm,
                                                size_t bytes, ncclDevComm_t** deviceDevComm) {
    *deviceDevComm = nullptr;
    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(deviceDevComm), bytes);
    if (error == cudaSuccess) {
        error = cudaMemcpy(*deviceDevComm, *hostDevComm, bytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) return ncclSuccess;

    fprintf(stderr, "CUDA error %s:%d '%s'\n", __FILE__, __LINE__, cudaGetErrorString(error));
    if (*deviceDevComm != nullptr) {
        cudaFree(*deviceDevComm);
        *deviceDevComm = nullptr;
    }
    ncclResult_t destroy_result = ncclDevCommDestroy(comm, *hostDevComm);
    if (destroy_result != ncclSuccess) {
        fprintf(stderr, "Failed to destroy device comm after CUDA error: %s\n",
                ncclGetErrorString(destroy_result));
    }
    free(*hostDevComm);
    *hostDevComm = nullptr;
    return ncclInternalError;
}

static void init_ll_hier_layout(ncclEpGroup_t group) {
    auto& resources = group->ll_hier;
    constexpr size_t slotAlignment = ll::kHierSlotAlignment;
    resources.headerBytes = nccl_ep::align(
        nccl_ep::ll::get_dispatch_hdr_sz(MAX_NUM_TOPK, NCCL_EP_LAYOUT_RANK_MAJOR) + sizeof(int4), slotAlignment);
    resources.slotBytes = nccl_ep::align(size_t(resources.headerBytes) + group->config.max_token_bytes, slotAlignment);
}

// Buffer strides and connection mode must agree; physical launches remain rank-local.
static ncclResult_t configure_ll_hier(ncclEpGroup_t group, cudaStream_t stream) {
    const auto& env = group->env;
    // The hierarchical layout is sized by the live rank count, and the vote below
    // is collective over a comm that joiners do not share, so elasticity skips it.
    if (group->config.elasticity_mode == NCCL_EP_ELASTICITY_ON) {
        if (nccl_ep_env_flag_on(env.ll_hier_dispatch)) {
            fprintf(stderr, "NCCL EP: hierarchical dispatch is not supported in elasticity mode\n");
            return ncclInvalidUsage;
        }
        return ncclSuccess;
    }
    const bool fullGin = !env.ll_hier_full_gin.is_set || env.ll_hier_full_gin.value.flag;
    const int numLogicalCtas = ll::hierLogicalCtas(group->fwd_sms.dispatch, group->device_sm_count);
    const bool supported = env.ll_hier_full_gin.valid && fullGin && numLogicalCtas >= 2 &&
        ncclTeamRail(group->comm).nRanks > 1 && !group->num_attn_ranks &&
        !group->config.enable_mask && !nccl_ep_env_flag_on(env.ll_cft) &&
        group->config.zero_copy != NCCL_EP_ZERO_COPY_ON;
    const bool automatic = !env.ll_hier_dispatch.is_set;
    const bool enabled = automatic ?
        supported && ll::llMayUseHierarchicalDispatch(ncclTeamRail(group->comm).nRanks,
            ncclTeamLsa(group->comm).nRanks, group->config.max_dispatch_tokens_per_rank,
            group->config.num_experts, group->config.num_topk, group->config.max_token_bytes,
            group->ll_gin_contexts_restricted) :
        nccl_ep_env_flag_on(env.ll_hier_dispatch);
    const bool valid = env.ll_hier_dispatch.valid && (!enabled || supported);
    using Vote = std::array<uint64_t, 13>;
    const Vote local = {uint64_t(enabled), uint64_t(numLogicalCtas), group->config.max_dispatch_tokens_per_rank,
        uint64_t(fullGin), uint64_t(valid), group->config.num_qp_per_rank, uint64_t(automatic),
        uint64_t(ncclTeamRail(group->comm).nRanks), uint64_t(ncclTeamLsa(group->comm).nRanks),
        group->config.num_experts, group->config.max_token_bytes, group->device_sm, group->config.num_topk};
    std::vector<Vote> votes(group->nRanks);
    votes[group->rank] = local;
    ncclAllGatherHost(votes.data(), sizeof(Vote), group->rank, group->nRanks, group->comm, stream);
    for (const auto& vote : votes) {
        if (!vote[4]) {
            fprintf(stderr, "NCCL EP: hierarchical dispatch requires FULL GIN and a supported topology/configuration\n");
            return ncclInvalidUsage;
        }
        if (vote[0] != local[0] || (enabled && vote != local)) {
            fprintf(stderr, "NCCL EP: hierarchical buffer layout and connection mode must agree on all ranks\n");
            return ncclInvalidUsage;
        }
    }
    if (!enabled) {
        if (group->rank == 0 && automatic) {
            fprintf(stderr, "[LL dispatch] Baseline family selected (automatic cost model)\n");
        }
        return ncclSuccess;
    }
    if (group->rank == 0) {
        fprintf(stderr, "[LL dispatch] Hierarchical resources enabled (%s); handle model selects family\n",
                automatic ? "automatic model" : "forced");
    }
    auto& resources = group->ll_hier;
    resources.numLogicalCtas = numLogicalCtas;
    init_ll_hier_layout(group);
    return ncclSuccess;
}

// Unordered dispatch runs one N2N warp per pipeline, as it runs one G2S/S2G pair per pipeline.
static int ht_dispatch_n2n_warps(ncclEpGroup_t group, bool unordered) {
    if (!unordered) return NCCL_EP_HT_DISPATCH_N2N_WARPS;
    return std::max(1, nccl_ep::ht::env_or_default(&group->env.dispatch_num_pipelines, NCCL_EP_HT_DISPATCH_PIPELINES));
}

static int ht_n2n_channels(ncclEpGroup_t group) {
    const auto channels = [](unsigned int blocks, int warps) { return static_cast<int>(blocks) * warps; };
    const bool unordered =
        nccl_ep::ht::ht_select_kernel_impl(&group->env) == nccl_ep::ht::HtKernelImpl::kUnordered;
    const int dispatch_warps = ht_dispatch_n2n_warps(group, unordered);
    int widest = 0;
    for (const HtSmBudgets* sms : {&group->fwd_sms, &group->bwd_sms}) {
        widest = std::max({widest,
                           channels(sms->dispatch, dispatch_warps),
                           channels(sms->flat_dispatch, dispatch_warps),
                           channels(sms->combine, NCCL_EP_HT_COMBINE_N2N_WARPS),
                           channels(sms->flat_combine, NCCL_EP_HT_COMBINE_N2N_WARPS)});
    }
    return widest;
}

// Releases a binding made by ll_bind_comm. Window deregistration is local.
static ncclResult_t ll_release_binding(LlCommBinding* b) {
    ncclResult_t result = ncclSuccess;
    auto keep_first = [&result](ncclResult_t r) {
        if (result == ncclSuccess) result = r;
    };
    if (b->rdma_win != ncclWindow_t{}) keep_first(ncclCommWindowDeregister(b->comm, b->rdma_win));
    if (b->sync_win != ncclWindow_t{}) keep_first(ncclCommWindowDeregister(b->comm, b->sync_win));
    if (b->dev_comm_host != nullptr) keep_first(ncclDevCommDestroy(b->comm, b->dev_comm_host));
    *b = LlCommBinding{};
    return result;
}

// Allocates the group's two host devComm slots, sized for comm.
static ncclResult_t ll_alloc_dev_comm_host(ncclEpGroup_t ep_group, ncclComm_t comm) {
    for (ncclDevComm_t*& slot : ep_group->ll_dev_comm_host) {
        NCCLCHECK(commAllocHost(comm, &slot, &ep_group->nccl_dev_comm_bytes));
    }
    ep_group->ll_dev_comm_active = 0;
    return ncclSuccess;
}

// Counted fabric operations require a counted endpoint even when the
// fixed-size group window is registered before the CFT resources exist.
// GIN orders payload through the bundled put or the channel's strong
// completion signal. Keep the ordinary LL payload registration for GIN.
static int ll_window_flags(bool counted) {
#if NCCL_EP_CFT_BUILD
    return counted ? NCCL_WIN_CFT_COUNTED : 0;
#else
    (void)counted;
    return 0;
#endif
}

// Creates the LL devComm on comm and registers the group's LL buffers there as
// windows. Collective over comm. Create, join and stage all bind through here,
// so every member of a comm makes the same NCCL calls in the same order.
static ncclResult_t ll_bind_comm(ncclEpGroup_t ep_group, ncclComm_t comm, LlCommBinding* out, bool counted) {
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCLCHECK(ncclCommQueryProperties(comm, &props));
    // Slots outside comm are masked, so only comm's own LSA teams decide whether LL needs GIN.
    const bool need_gin = props.nLsaTeams > 1;
    if (need_gin && props.ginType == NCCL_GIN_TYPE_NONE) {
        fprintf(stderr, "[LL] Error: NCCL EP requires GIN, but GIN is not supported\n");
        return ncclInvalidUsage;
    }

    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    if (need_gin) {
        reqs.ginContextCount = ep_group->config.num_qp_per_rank; // all contexts in single comm
        // Signal layout: bank 0 [0, N), bank 1 [N, 2N), clean barrier [2N]
        reqs.ginSignalCount = 2 * ep_group->num_dispatch_signals + 1;
        reqs.ginForceEnable = true;
        reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
        reqs.worldGinBarrierCount = 1;
        if (ep_group->ll_hier.numLogicalCtas != 0) {
            ep_group->ll_hier.signalBase = reqs.ginSignalCount;
            reqs.ginSignalCount += 2 * ep_group->nMaxRanks *
                ll::hierNumRdmaSendCtas(ep_group->ll_hier.numLogicalCtas);
            reqs.ginStrongSignalsRequired = true;
        }
    }
    // Barrier for ll_comm_barrier: use a flat world GIN barrier (index 1, separate from ll_clean's index 0)
    // when spanning LSA teams so every rank waits directly on every peer; a single LSA team uses LSA barrier 0.
    if (ep_group->config.elasticity_mode == NCCL_EP_ELASTICITY_ON) {
        if (need_gin) {
            reqs.worldGinBarrierCount = 2;
        } else {
            reqs.lsaBarrierCount = 1;
        }
    }

    size_t dev_comm_bytes = 0;
    NCCLCHECK(devCommHostBytes(comm, &dev_comm_bytes));
    if (dev_comm_bytes != ep_group->nccl_dev_comm_bytes) {
        fprintf(stderr, "NCCL EP: devComm size changed from %zu to %zu bytes\n",
                ep_group->nccl_dev_comm_bytes, dev_comm_bytes);
        return ncclInternalError;
    }

    LlCommBinding b;
    b.comm = comm;
    b.dev_comm_host = ep_group->ll_dev_comm_host[1 - ep_group->ll_dev_comm_active];
    NCCLCHECK(devCommCreateInto(comm, &reqs, b.dev_comm_host, dev_comm_bytes));
    ncclResult_t result = ncclSuccess;
    if (ep_group->sync_buffer != nullptr) {
        result = ncclCommWindowRegister(comm, ep_group->sync_buffer, ep_group->sync_buffer_bytes, &b.sync_win, 0);
    }
    if (result == ncclSuccess && ep_group->rdma_buffer != nullptr) {
        result = ncclCommWindowRegister(
            comm, ep_group->rdma_buffer, ep_group->rdma_buffer_size_alloc, &b.rdma_win,
            ll_window_flags(counted));
    }
    if (result != ncclSuccess) {
        fprintf(stderr, "NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(result));
        ll_release_binding(&b);
        return result;
    }
    *out = b;
    return ncclSuccess;
}

// Points the group's device handles at b's devComm and windows, then makes b's
// host devComm slot the active one. The first install allocates the handles; later
// installs overwrite them in place, so device addresses and captured graphs stay valid.
static ncclResult_t ll_install_binding(ncclEpGroup_t ep_group, LlCommBinding* b, cudaStream_t stream) {
    if (ep_group->nccl_dev_comm == nullptr) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ep_group->nccl_dev_comm), ep_group->nccl_dev_comm_bytes));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        ep_group->nccl_dev_comm, b->dev_comm_host, ep_group->nccl_dev_comm_bytes, cudaMemcpyHostToDevice, stream));
    if (b->sync_win != ncclWindow_t{}) {
        if (ep_group->sync_window == nullptr) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ep_group->sync_window), sizeof(ncclWindow_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(
            ep_group->sync_window, &b->sync_win, sizeof(ncclWindow_t), cudaMemcpyHostToDevice, stream));
    }
    if (b->rdma_win != ncclWindow_t{}) {
        if (ep_group->nccl_wins == nullptr) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ep_group->nccl_wins), sizeof(ncclWindow_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(
            ep_group->nccl_wins, &b->rdma_win, sizeof(ncclWindow_t), cudaMemcpyHostToDevice, stream));
        if (ep_group->ll_hier.numLogicalCtas != 0) {
            ep_group->ll_hier.buffer = static_cast<uint8_t*>(ep_group->rdma_buffer);
            ep_group->ll_hier.window = b->rdma_win;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ep_group->ll_window = b->rdma_win;
    ep_group->ll_dev_comm_active = (b->dev_comm_host == ep_group->ll_dev_comm_host[1]) ? 1 : 0;
    ep_group->ll_gin_context_count = b->dev_comm_host->ginContextCount;
    *b = LlCommBinding{};
    return ncclSuccess;
}

static ncclResult_t
init_ht_internode(ncclEpGroup_t ep_group, const ncclEpGroupConfig_t* in_config, cudaStream_t stream) {
    // Initialize using public NCCL APIs
    if (!in_config || !ep_group) {
        fprintf(stderr, "init_ht_internode: null config or ep_group\n");
        return ncclInvalidArgument;
    }

    int rdma_team_size = ep_group->rdma_team_size;
    // HT cross-LSA-team comms use NCCL team semantics: outer domain=rail (cross-LSA-team), inner domain=lsa.
    int lsa_team_size = ep_group->lsa_team_size;
    ep_group->ht_buffers.internode_initialized = false;

    if (rdma_team_size <= 1) {
        // Single HT outer-domain LSA team — no cross-LSA-team RDMA, but the LSA guard needs a minimal devComm.
        ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        // Dispatch indexes one LSA barrier session per CTA with blockIdx.x.
        // Combine synchronizes through a single tail CTA at the next session,
        // so its SM budget does not increase the required session count.
        // Keep the compile-time dispatch range available for specialized kernels.
        reqs.lsaBarrierCount =
            std::max<int>(ht_dispatch_sms_capacity(ep_group), NCCL_EP_HT_DISPATCH_BLOCKS) + 1;
        size_t dcomm_bytes = 0;
        NCCLCHECK(devCommCreate(ep_group->comm, &reqs, &ep_group->gin_config.dcomm, &dcomm_bytes));
        NCCLCHECK(devCommAllocAndCopyToDevice(
            ep_group->comm,
            &ep_group->gin_config.dcomm,
            dcomm_bytes,
            &ep_group->gin_config.d_dcomm));
        // No GIN mega-buffer in this topology (nothing below carves one), so probability
        // staging gets its own small allocation here instead. Rebuilt per dispatch/
        // backward-combine, so group-scoping stays PP-safe. Freed in destroy_ht_internode.
        // kPullPush writes backward weights straight to the caller tensor and never touches
        // this buffer, so skip it there.
        if (ep_group->ht_em_mode != ncclEpGroup::HtEmMode::kPullPush) {
            CUDA_CHECK(ep_group->alloc.alloc_fn(
                reinterpret_cast<void**>(&ep_group->ht_buffers.prob_buffer),
                static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) *
                    ep_group->config.num_experts * sizeof(float),
                ep_group->alloc.context));
        }
        ep_group->ht_buffers.internode_initialized = true;
        return ncclSuccess;
    }

    // =========================================================================
    // Phase 1: All local allocations (no collectives)
    // ncclMemAlloc + buffer partitioning moved here from after ncclDevCommCreate
    // to remove them from the collective critical path.
    // =========================================================================

    constexpr size_t GIN_ALIGNMENT = 4096;
    auto align_size = [](size_t sz, size_t alignment) { return (sz + alignment - 1) & ~(alignment - 1); };

    // Chunk-aligned stride for the cross-LSA-team RDMA buffers, resolved once at group
    // creation (ep_group->ht_aligned_max_tokens / ht_combine_tokens_per_chunk); the
    // dispatch/combine kernels must use the same stride and chunk size.
    const int ht_max_tokens = ep_group->ht_aligned_max_tokens;
    const int ht_combine_tokens_per_chunk = ep_group->ht_combine_tokens_per_chunk;
    const size_t combine_rows = static_cast<size_t>(ht_max_tokens) * (rdma_team_size - 1);
    const size_t combine_prob_row_bytes = static_cast<size_t>(ep_group->num_local_experts * lsa_team_size) * sizeof(float);
    // The unordered kernel packs each token row with its prob row into one slot, so it has no
    // separate prob region.
    const bool combine_packed_slots =
        nccl_ep::ht::ht_select_kernel_impl(&ep_group->env) == nccl_ep::ht::HtKernelImpl::kUnordered;
    size_t combine_gin_RED_tokens_sz = align_size(
        combine_rows * (ep_group->config.max_token_bytes +
                        (combine_packed_slots ? align_size(combine_prob_row_bytes, 16) : 0)),
        GIN_ALIGNMENT);
    size_t combine_gin_G2S_tokens_sz = combine_gin_RED_tokens_sz;
    size_t combine_gin_RED_prob_sz =
        combine_packed_slots ? 0 : align_size(combine_rows * combine_prob_row_bytes, GIN_ALIGNMENT);
    size_t combine_gin_G2S_prob_sz = combine_gin_RED_prob_sz;

    int max_chunks_per_rank = nccl_ep::ceil_div(ht_max_tokens, ht_combine_tokens_per_chunk);
    size_t flags_sz =
        align_size(static_cast<size_t>(rdma_team_size - 1) * max_chunks_per_rank * sizeof(uint64_t), GIN_ALIGNMENT);
    // RDMA sync-guard: NUM_LSA_TEAMS uint64 internal-buffer readiness slots per direction.
    size_t guard_sz = align_size(static_cast<size_t>(rdma_team_size) * sizeof(uint64_t), GIN_ALIGNMENT);
    size_t token_staging_sz = align_size(
        static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) * ep_group->config.max_token_bytes,
        GIN_ALIGNMENT);
    size_t dense_prob_sz = align_size(
        static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) * ep_group->config.num_experts *
            sizeof(float),
        GIN_ALIGNMENT);
    size_t bytes_per_token_entry = ep_group->config.max_token_bytes;
    size_t bytes_per_prob_entry = (ep_group->num_local_experts * lsa_team_size) * sizeof(float);
    size_t bytes_per_entry = bytes_per_token_entry + bytes_per_prob_entry;
    size_t rdma_send_staging_sz = align_size(
        static_cast<size_t>(rdma_team_size - 1) * ep_group->config.max_dispatch_tokens_per_rank * bytes_per_entry,
        GIN_ALIGNMENT);
    size_t rdma_recv_packed_sz = align_size(
        static_cast<size_t>(rdma_team_size - 1) * ep_group->config.max_dispatch_tokens_per_rank * bytes_per_entry,
        GIN_ALIGNMENT);

    size_t total_gin_buffer_size = 0;
    total_gin_buffer_size += combine_gin_RED_tokens_sz;
    total_gin_buffer_size += combine_gin_G2S_tokens_sz;
    total_gin_buffer_size += combine_gin_RED_prob_sz;
    total_gin_buffer_size += combine_gin_G2S_prob_sz;
    total_gin_buffer_size += flags_sz * 2;
    // Sharing the signal ids shares the guard with them, so one region covers both phases.
    const bool share_data_signals = ht_share_data_signals(ep_group);
    ep_group->gin_config.share_data_signals = share_data_signals;
    const size_t num_guard_regions = share_data_signals ? 1 : 2;
    total_gin_buffer_size += guard_sz * num_guard_regions;
    total_gin_buffer_size += token_staging_sz;
    total_gin_buffer_size += dense_prob_sz;
    total_gin_buffer_size += rdma_send_staging_sz;
    total_gin_buffer_size += rdma_recv_packed_sz;

    NCCLCHECK(ncclMemAlloc(&ep_group->gin_config.gin_base_ptr, total_gin_buffer_size));

    // Partition the buffer into individual regions
    uint8_t* ptr = reinterpret_cast<uint8_t*>(ep_group->gin_config.gin_base_ptr);
    size_t offset = 0;

    ep_group->ht_buffers.combine_gin_RED_tokens = reinterpret_cast<uint16_t*>(ptr + offset);
    offset += combine_gin_RED_tokens_sz;

    ep_group->ht_buffers.combine_gin_G2S_tokens = reinterpret_cast<uint16_t*>(ptr + offset);
    offset += combine_gin_G2S_tokens_sz;

    ep_group->ht_buffers.combine_gin_RED_prob = reinterpret_cast<float*>(ptr + offset);
    offset += combine_gin_RED_prob_sz;

    ep_group->ht_buffers.combine_gin_G2S_prob = reinterpret_cast<float*>(ptr + offset);
    offset += combine_gin_G2S_prob_sz;

    ep_group->ht_buffers.dispatch_gin_G2S_flags = reinterpret_cast<uint64_t*>(ptr + offset);
    CUDACHECK_RET(cudaMemset(ep_group->ht_buffers.dispatch_gin_G2S_flags, 0, flags_sz));
    offset += flags_sz;

    ep_group->ht_buffers.combine_gin_G2S_flags = reinterpret_cast<uint64_t*>(ptr + offset);
    CUDACHECK_RET(cudaMemset(ep_group->ht_buffers.combine_gin_G2S_flags, 0, flags_sz));
    offset += flags_sz;

    // RDMA sync-guard regions (dispatch, combine; one when shared): addressed by window+offset only.
    CUDACHECK_RET(cudaMemset(ptr + offset, 0, guard_sz * num_guard_regions));
    offset += guard_sz * num_guard_regions;

    ep_group->ht_buffers.token_staging_buffer = reinterpret_cast<void*>(ptr + offset);
    offset += token_staging_sz;

    ep_group->ht_buffers.prob_buffer = reinterpret_cast<float*>(ptr + offset);
    offset += dense_prob_sz;

    offset += rdma_send_staging_sz;

    // Calculate offsets for kernel mr_info
    size_t cur_offset = 0;
    ep_group->gin_config.combine_red_token_offset = cur_offset;
    cur_offset += combine_gin_RED_tokens_sz;

    ep_group->gin_config.combine_g2s_token_offset = cur_offset;
    cur_offset += combine_gin_G2S_tokens_sz;

    ep_group->gin_config.combine_red_prob_offset = cur_offset;
    cur_offset += combine_gin_RED_prob_sz;

    ep_group->gin_config.combine_g2s_prob_offset = cur_offset;
    cur_offset += combine_gin_G2S_prob_sz;

    cur_offset += flags_sz * 2;

    ep_group->gin_config.dispatch_guard_offset = cur_offset;
    cur_offset += guard_sz;
    ep_group->gin_config.combine_guard_offset =
        share_data_signals ? ep_group->gin_config.dispatch_guard_offset : cur_offset;
    if (!share_data_signals) cur_offset += guard_sz;

    ep_group->gin_config.token_staging_offset = cur_offset;
    cur_offset += token_staging_sz;

    ep_group->gin_config.dense_prob_offset = cur_offset;
    cur_offset += dense_prob_sz;

    ep_group->gin_config.gin_send_staging_offset = cur_offset;
    cur_offset += rdma_send_staging_sz;

    ep_group->gin_config.gin_recv_staging_offset = cur_offset;
    cur_offset += rdma_recv_packed_sz;

    // =========================================================================
    // Phase 2: configure cross-LSA-team GIN resources
    // =========================================================================
    // Verify that configured HT LSA-team count matches NCCL rail team size.
    ncclTeam rail_team = ncclTeamRail(ep_group->comm);
    if (rail_team.nRanks != rdma_team_size) {
        fprintf(stderr, "[HT GIN] Error: rail team size (%d) must equal number of LSA domains (%d)\n", rail_team.nRanks,
                rdma_team_size);
        return ncclInvalidUsage;
    }

    int qps_per_rank = ep_group->config.num_qp_per_rank;
    const int n2n_channels = ht_n2n_channels(ep_group);
    // Allocate for the worst case: every N2N warp must own its context exclusively in every
    // configuration, so the budget follows the widest one. A smaller EP grid leaves the extra
    // contexts unused, except in the unordered combine: it spreads each block's batches over
    // data contexts / combine blocks of them (ht_dense::combine_ctx_per_channel), a best effort to
    // squeeze its signal ids into fewer per context. With dispatch SMs == combine SMs each block gets
    // at least 2, since dispatch sets the budget at one context per pipeline (2 per SM). With more
    // combine SMs than dispatch SMs a block gets 1, and a GIN backend with a tight signal budget
    // may then fail to create the contexts at small batches.
    int required_ctx = NCCL_EP_HT_RESERVED_GIN_GPU_CTXS + n2n_channels;
    if (qps_per_rank == 0) qps_per_rank = required_ctx;
    if (qps_per_rank < required_ctx) {
        fprintf(stderr,
                "[HT GIN] Error: num_qp_per_rank(%d) must be >= %d (%d reserved + %d N2N contexts)\n",
                qps_per_rank, required_ctx, NCCL_EP_HT_RESERVED_GIN_GPU_CTXS, n2n_channels);
        return ncclInvalidUsage;
    } else if (qps_per_rank > required_ctx) {
        fprintf(stderr, "[HT GIN] Warning: num_qp_per_rank(%d) exceeds the %d contexts HT addresses; dropping %d\n",
                qps_per_rank, required_ctx, qps_per_rank - required_ctx);
        qps_per_rank = required_ctx;
    }
    ep_group->gin_config.qps_per_rank = qps_per_rank;
    // num_qp_per_rank is the total context budget; the data range is what's left after the reserved ones.
    ep_group->gin_config.num_ctx_per_comm = qps_per_rank - NCCL_EP_HT_RESERVED_GIN_GPU_CTXS;

    const int num_data_ctx = ep_group->gin_config.num_ctx_per_comm;
    const int max_chunk_per_rails = (rdma_team_size - 1) * max_chunks_per_rank;
    const auto gin_signals_per_phase_for = [&](unsigned int blocks, int warps) {
        return ht_gin_signals::gin_signals_per_phase(rdma_team_size, max_chunks_per_rank,
                                                     static_cast<int>(blocks) * warps);
    };
    // Dispatch and combine sizing follow the kernels: ordered per chunk, unordered per batch per
    // source at a fixed channel count.
    const bool gin_unordered =
        nccl_ep::ht::ht_select_kernel_impl(&ep_group->env) == nccl_ep::ht::HtKernelImpl::kUnordered;
    const int unordered_dispatch_tokens_per_batch = ep_group->ht_unordered_dispatch_tokens_per_batch;
    const int unordered_combine_tokens_per_batch = ep_group->ht_unordered_combine_tokens_per_batch;
    const int dispatch_n2n_warps = ht_dispatch_n2n_warps(ep_group, gin_unordered);
    const bool share_signals_across_lsa_teams = ht_share_signals_across_lsa_teams(ep_group);
    ep_group->gin_config.share_signals_across_lsa_teams = share_signals_across_lsa_teams;
    // Combine puts each channel's batches round robin on its share of the data contexts.
    const auto gin_unordered_ctx_per_channel = [&](int channels, bool combine) {
        return combine ? nccl_ep::ht_dense::combine_ctx_per_channel(num_data_ctx, channels)
                       : NCCL_EP_HT_DISPATCH_GIN_CTX_PER_CHANNEL;
    };
    const auto gin_unordered_signals_per_phase_for = [&](unsigned int blocks, int channels_per_block,
                                                         int tokens_per_batch, bool combine) {
        const int channels = static_cast<int>(blocks) * channels_per_block;
        if (channels <= 0) return 0;
        const int remote_lsa_teams = rdma_team_size - 1;
        const int gin_ctx_per_channel = gin_unordered_ctx_per_channel(channels, combine);
        return share_signals_across_lsa_teams
                   ? nccl_ep::ht::signals_per_ctx<true>(ht_max_tokens, channels, tokens_per_batch, remote_lsa_teams,
                                                        gin_ctx_per_channel)
                   : nccl_ep::ht::signals_per_ctx<false>(ht_max_tokens, channels, tokens_per_batch, remote_lsa_teams,
                                                         gin_ctx_per_channel);
    };
    const auto gin_signals_for = [&](unsigned int blocks, int channels_per_block, int tokens_per_batch,
                                     bool combine) {
        return gin_unordered
                   ? gin_unordered_signals_per_phase_for(blocks, channels_per_block, tokens_per_batch, combine)
                   : gin_signals_per_phase_for(blocks, channels_per_block);
    };
    // A smaller EP group spreads the same chunks over fewer GIN contexts, so each context
    // carries more signals; each phase is sized by its narrowest configuration.
    int gin_signals_per_phase = 0;
    for (const HtSmBudgets* sms : {&ep_group->fwd_sms, &ep_group->bwd_sms}) {
        gin_signals_per_phase =
            std::max({gin_signals_per_phase,
                      gin_signals_for(sms->dispatch, dispatch_n2n_warps, unordered_dispatch_tokens_per_batch, false),
                      gin_signals_for(sms->flat_dispatch, dispatch_n2n_warps, unordered_dispatch_tokens_per_batch,
                                      false),
                      gin_signals_for(sms->combine, NCCL_EP_HT_COMBINE_N2N_WARPS, unordered_combine_tokens_per_batch,
                                      true),
                      gin_signals_for(sms->flat_combine, NCCL_EP_HT_COMBINE_N2N_WARPS,
                                      unordered_combine_tokens_per_batch, true)});
    }

    // Dispatch and combine can overlap across rail peers, so each gets its own range.
    ep_group->gin_config.signals_base = 0;
    ep_group->gin_config.signals_tail_base = 0;
    ep_group->gin_config.combine_signal_offset = share_data_signals ? 0u : static_cast<unsigned>(gin_signals_per_phase);
    ep_group->gin_config.num_total_signals = share_data_signals ? gin_signals_per_phase : 2 * gin_signals_per_phase;
    ep_group->gin_config.signals_tail_bwd_base = ep_group->gin_config.signals_tail_base;
    if (ht_dispatch_tail_signals_per_pass(ep_group)) {
        ep_group->gin_config.signals_tail_bwd_base = ep_group->gin_config.num_total_signals;
        ep_group->gin_config.num_total_signals += gin_signals_per_phase;
    }
    // Per-signal shadows can protect signal waits when the per-pass budgets differ.

    if (nccl_ep_env_verbose(ep_group->env)) {
        fprintf(stderr,
                "[HT GIN] signal pool (%s, %s): %d[chunks/rank], %d[rail chunks] "
                "over %d[data ctx]; channels dispatch %u/%u flat, combine %u/%u flat; "
                "%d[ids/ctx], %d[total signals] over %d[ctx]\n",
                share_data_signals ? "dispatch+combine shared" : "dispatch|combine separate",
                share_signals_across_lsa_teams ? "LSA teams shared" : "LSA teams separate",
                max_chunks_per_rank, max_chunk_per_rails, num_data_ctx,
                ep_group->fwd_sms.dispatch * dispatch_n2n_warps,
                ep_group->fwd_sms.flat_dispatch * dispatch_n2n_warps,
                ep_group->fwd_sms.combine * NCCL_EP_HT_COMBINE_N2N_WARPS,
                ep_group->fwd_sms.flat_combine * NCCL_EP_HT_COMBINE_N2N_WARPS,
                ep_group->gin_config.num_total_signals,
                ep_group->gin_config.num_total_signals * qps_per_rank, qps_per_rank);
    }

    if (nccl_ep_env_flag_on(ep_group->env.debug) && ep_group->env.rank == 0) {
        // Chunk geometry first: the wire-chunk count is what the signal depth is derived from, and
        // it grows with the LSA team count, so it is the root of how the pool scales with nodes.
        fprintf(stderr,
                "[HT GIN] chunks: %d[tokens/rank] / %d[tokens/chunk] = %d[chunks/rank] "
                "x %d remote LSA teams = %d[rail chunks]\n",
                ht_max_tokens, ht_combine_tokens_per_chunk, max_chunks_per_rank, rdma_team_size - 1,
                max_chunk_per_rails);
        fprintf(stderr,
                "[HT GIN] %d ctx created (%d reserved + %d data); signals per ctx = %d; "
                "total signals = %d\n",
                qps_per_rank, NCCL_EP_HT_RESERVED_GIN_GPU_CTXS, num_data_ctx,
                ep_group->gin_config.num_total_signals,
                ep_group->gin_config.num_total_signals * qps_per_rank);
        const struct {
            const char* name;
            unsigned int blocks;
            int warps;
            bool dispatch;
        } cfgs[] = {
            {"dispatch expert-major", ep_group->fwd_sms.dispatch, dispatch_n2n_warps, true},
            {"dispatch flat", ep_group->fwd_sms.flat_dispatch, dispatch_n2n_warps, true},
            {"combine  expert-major", ep_group->fwd_sms.combine, NCCL_EP_HT_COMBINE_N2N_WARPS, false},
            {"combine  flat", ep_group->fwd_sms.flat_combine, NCCL_EP_HT_COMBINE_N2N_WARPS, false},
            {"dispatch expert-major bwd", ep_group->bwd_sms.dispatch, dispatch_n2n_warps, true},
            {"dispatch flat bwd", ep_group->bwd_sms.flat_dispatch, dispatch_n2n_warps, true},
            {"combine  expert-major bwd", ep_group->bwd_sms.combine, NCCL_EP_HT_COMBINE_N2N_WARPS, false},
            {"combine  flat bwd", ep_group->bwd_sms.flat_combine, NCCL_EP_HT_COMBINE_N2N_WARPS, false},
        };
        for (const auto& c : cfgs) {
            const int channels = static_cast<int>(c.blocks) * c.warps;
            if (gin_unordered) {
                if (channels > 0) {
                    const int tokens_per_batch =
                        c.dispatch ? unordered_dispatch_tokens_per_batch : unordered_combine_tokens_per_batch;
                    const int tokens_per_channel = nccl_ep::ht_dense::tokens_per_channel(ht_max_tokens, channels);
                    const int batches = nccl_ep::ht_dense::batches_per_channel(tokens_per_channel, tokens_per_batch);
                    const int needed =
                        gin_unordered_signals_per_phase_for(c.blocks, c.warps, tokens_per_batch, !c.dispatch);
                    fprintf(stderr,
                            "[HT GIN]   %-26s channels = %3d (%u blocks x %d %s), channel = %4d "
                            "tokens / %d per put = %3d batches x %d sources over %d ctx per channel, "
                            "signals per ctx needed = %3d%s\n",
                            c.name, channels, c.blocks, c.warps, c.dispatch ? "pipelines" : "n2n warps",
                            tokens_per_channel, tokens_per_batch, batches, rdma_team_size - 1,
                            gin_unordered_ctx_per_channel(channels, !c.dispatch), needed,
                            needed == gin_signals_per_phase ? "  <-- sets the pool" : "");
                }
            } else {
                const int needed = gin_signals_per_phase_for(c.blocks, c.warps);
                fprintf(stderr,
                        "[HT GIN]   %-26s channels = %3d (%u blocks x %d n2n warps), "
                        "signals per ctx needed = %3d%s\n",
                        c.name, channels, c.blocks, c.warps, needed,
                        needed == gin_signals_per_phase ? "  <-- sets the pool" : "");
            }
        }
    }

    // =========================================================================
    // Phase 3: comm setup (DevCommCreate + WindowRegister)
    // =========================================================================
    {
        ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
        NCCL_CHECK_RESULT(ncclCommQueryProperties(ep_group->comm, &props));
        if (props.railedGinType == NCCL_GIN_TYPE_NONE) {
            fprintf(stderr, "[HT GIN] Error: NCCL EP internode requires GIN, but GIN is not supported\n");
            return ncclInvalidUsage;
        }
        // The unordered HT kernel requires NCCL >= 2.32.6.
        if (gin_unordered) {
            constexpr int kUnorderedHtMinNcclVersion = NCCL_VERSION(2, 32, 6);
            int runtime_version = 0;
            NCCLCHECK(ncclGetVersion(&runtime_version));
            if (runtime_version < kUnorderedHtMinNcclVersion) {
                fprintf(stderr,
                        "[HT GIN] Error: the unordered HT kernel requires NCCL >= %d.%d.%d\n",
                        NCCL_EP_VERSION_MAJOR(kUnorderedHtMinNcclVersion),
                        NCCL_EP_VERSION_MINOR(kUnorderedHtMinNcclVersion),
                        NCCL_EP_VERSION_PATCH(kUnorderedHtMinNcclVersion));
                return ncclInvalidUsage;
            }
        }
    }

    size_t dcomm_bytes = 0;
    {
        ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        reqs.ginSignalCount = ep_group->gin_config.num_total_signals;
        reqs.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
        reqs.ginContextCount = ep_group->gin_config.qps_per_rank; // reserved + data contexts
        // N2N window: up to GIN_WINDOW chunks of (3 WQEs/token + signal) per peer. Dispatch chunk == combine
        // chunk with several LSA teams.
        // The smaller dispatch grid puts the most chunks on a channel.
        const int min_dispatch_sms =
            static_cast<int>(std::min(ep_group->fwd_sms.dispatch, ep_group->bwd_sms.dispatch));
        const int chunks_per_channel =
            nccl_ep::ceil_div<int>(max_chunks_per_rank, min_dispatch_sms * NCCL_EP_HT_DISPATCH_N2N_WARPS);
        reqs.ginQueueDepth =
            std::min(chunks_per_channel, NCCL_EP_HT_DISPATCH_GIN_WINDOW) * (3 * ht_combine_tokens_per_chunk + 1);
        // Unordered dispatch and combine post a channel's whole run with no in-flight window, and
        // gin_signals_per_phase is the most ids either phase uses on one context. The 2x is the worst case: every
        // put is transmitted and each carries a signal. With shared ids there is one id per batch, but a channel
        // posts one put per batch to every remote LSA team, so the depth scales by puts_per_signal.
        const int puts_per_signal = share_signals_across_lsa_teams ? rdma_team_size - 1 : 1;
        reqs.ginQueueDepth = std::max(reqs.ginQueueDepth,
                                      gin_unordered ? 2 * puts_per_signal * gin_signals_per_phase + 1 : 0);
        reqs.ginStrongSignalsRequired = !gin_unordered;
        // NCCL EP uses GIN indexed signals; VA signals are not needed.
        reqs.ginVaSignalsRequired = false;
        // Dispatch and the pull gate use sessions 0-1; combine uses one more at a pass-independent index.
        reqs.lsaBarrierCount =
            std::max<int>(ht_dispatch_sms_capacity(ep_group), NCCL_EP_HT_DISPATCH_BLOCKS) + 1;
        const ncclResult_t res = devCommCreate(ep_group->comm, &reqs, &ep_group->gin_config.dcomm, &dcomm_bytes);
        if (res != ncclSuccess) {
            if (gin_unordered) {  // on every failing rank: the rank that runs out need not be rank 0
                fprintf(stderr,
                        "[HT GIN] Error: rank %d: GIN context creation failed for %u tokens per rank over %d contexts "
                        "with %d ids each (tokens per put: dispatch %d, combine %d). Larger "
                        "NCCL_EP_UNORDERED_DISPATCH_TOKENS_PER_BATCH / NCCL_EP_UNORDERED_COMBINE_TOKENS_PER_BATCH "
                        "need fewer GIN resources.%s\n",
                        ep_group->env.rank, ep_group->ht_aligned_max_tokens, qps_per_rank,
                        ep_group->gin_config.num_total_signals, unordered_dispatch_tokens_per_batch,
                        unordered_combine_tokens_per_batch,
                        nccl_ep_env_flag_on(ep_group->env.ht_gin_unordered_relax_resource_budget)
                            ? " Unset NCCL_EP_HT_GIN_UNORDERED_RELAX_RESOURCE_BUDGET to raise the default "
                              "tokens per put until the GIN contexts fit."
                            : "");
            }
            fprintf(stderr, "NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(res));
            return res;
        }
    }

    NCCLCHECK(devCommAllocAndCopyToDevice(
        ep_group->comm,
        &ep_group->gin_config.dcomm,
        dcomm_bytes,
        &ep_group->gin_config.d_dcomm));

    // WindowRegister
    NCCLCHECK(ncclCommWindowRegister(
        ep_group->comm,
        ep_group->gin_config.gin_base_ptr,
        total_gin_buffer_size,
        &ep_group->gin_config.nccl_window,
        0));

    ep_group->ht_buffers.internode_initialized = true;
    return ncclSuccess;
}

static ncclResult_t destroy_ht_internode(ncclEpGroup_t ep_group) {
    if (!ep_group->ht_buffers.internode_initialized) return ncclSuccess;

    // =========================================================================
    // Cleanup using public NCCL APIs
    // =========================================================================

    // Destroy device communicator
    if (ep_group->gin_config.dcomm != nullptr) {
        ncclResult_t res = ncclDevCommDestroy(ep_group->comm, ep_group->gin_config.dcomm);
        if (res != ncclSuccess) {
            fprintf(stderr, "[HT GIN] Warning: Failed to destroy device comm: %s\n", ncclGetErrorString(res));
        }
        free(ep_group->gin_config.dcomm);
        ep_group->gin_config.dcomm = nullptr;
    }
    // Free device memory for dcomm
    if (ep_group->gin_config.d_dcomm != nullptr) {
        cudaFree(ep_group->gin_config.d_dcomm);
        ep_group->gin_config.d_dcomm = nullptr;
    }

    // Deregister the window
    if (ep_group->gin_config.gin_base_ptr != nullptr) {
        ncclCommWindowDeregister(ep_group->comm, ep_group->gin_config.nccl_window);
        ep_group->gin_config.nccl_window = {};
    }

    // Free the single GIN buffer (contains all RDMA regions)
    if (ep_group->gin_config.gin_base_ptr != nullptr) {
        ncclResult_t res = ncclMemFree(ep_group->gin_config.gin_base_ptr);
        if (res != ncclSuccess) {
            fprintf(stderr, "[HT GIN] Warning: Failed to free GIN memory: %s\n", ncclGetErrorString(res));
        }
        ep_group->gin_config.gin_base_ptr = nullptr;

        // Clear buffer pointers (they pointed into gin_base_ptr)
        ep_group->ht_buffers.combine_gin_RED_tokens = nullptr;
        ep_group->ht_buffers.combine_gin_G2S_tokens = nullptr;
        ep_group->ht_buffers.combine_gin_RED_prob = nullptr;
        ep_group->ht_buffers.combine_gin_G2S_prob = nullptr;
        ep_group->ht_buffers.dispatch_gin_G2S_flags = nullptr;
        ep_group->ht_buffers.combine_gin_G2S_flags = nullptr;
        ep_group->ht_buffers.token_staging_buffer = nullptr;
        ep_group->ht_buffers.prob_buffer = nullptr;
    } else if (ep_group->ht_buffers.prob_buffer != nullptr) {
        // Single-LSA-team: prob_buffer was a standalone alloc (see the rdma_team_size
        // <= 1 branch above), not carved from gin_base_ptr.
        ep_group->alloc.free_fn(ep_group->ht_buffers.prob_buffer, ep_group->alloc.context);
        ep_group->ht_buffers.prob_buffer = nullptr;
    }

    ep_group->ht_buffers.internode_initialized = false;
    return ncclSuccess;
}

static cudaError_t default_alloc_fn(void** ptr, size_t size, void* /*context*/) {
    return cudaMalloc(ptr, size);
}
static cudaError_t default_free_fn(void* ptr, void* /*context*/) {
    return cudaFree(ptr);
}

ncclResult_t ncclEpGetVersion(int* version) {
    if (version == nullptr) return ncclInvalidArgument;
    *version = NCCL_EP_VERSION_CODE;
    return ncclSuccess;
}

// Pre-process the string so that running "strings" on the lib can quickly reveal the version.
// CUDA_MAJOR/CUDA_MINOR are injected at build time by makefiles/common.mk and by the top-level
// CMakeLists.txt — they reflect the CUDA toolkit this library was BUILT against.
#define NCCL_EP_STR2(v) #v
#define NCCL_EP_STR(v) NCCL_EP_STR2(v)
#define NCCL_EP_VERSION_STRING \
    "NCCL EP version " NCCL_EP_STR(NCCL_EP_MAJOR) "." NCCL_EP_STR(NCCL_EP_MINOR) "." NCCL_EP_STR( \
        NCCL_EP_PATCH) "+cuda" NCCL_EP_STR(CUDA_MAJOR) "." NCCL_EP_STR(CUDA_MINOR)

static void showVersion() {
    static std::once_flag once;
    std::call_once(once, []() {
        // No EP group exists at library-load time, so read a transient config
        // just to honor NCCL_EP_DEBUG for the banner. Per-group state is
        // populated later in ncclEpCreateGroup.
        ncclEpEnvConfig cfg;
        nccl_ep_env_init(&cfg);
        if (nccl_ep_env_flag_on(cfg.debug)) {
            fprintf(stderr, "%s\n", NCCL_EP_VERSION_STRING);
        }
    });
}

static constexpr int kNcclBuildVersion = NCCL_VERSION_CODE;

static ncclResult_t reportNcclVersionError(int runtime_version, const char* requirement) {
    fprintf(
        stderr,
        "NCCL EP: build NCCL %d.%d.%d and runtime NCCL %d.%d.%d are incompatible. %s\n",
        kNcclBuildVersion / 10000,
        (kNcclBuildVersion / 100) % 100,
        kNcclBuildVersion % 100,
        runtime_version / 10000,
        (runtime_version / 100) % 100,
        runtime_version % 100,
        requirement);
    return ncclInvalidUsage;
}

static bool isDevApiJitEnabled(const char* value) {
    if (value == nullptr) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    long long parsed = std::strtoll(value, &end, 0);
    return errno == 0 && end != value && *end == '\0' && parsed == 1;
}

static ncclResult_t validateNcclRuntimeVersion() {
    int runtime_version = 0;
    NCCLCHECK(ncclGetVersion(&runtime_version));
    if (runtime_version == kNcclBuildVersion) {
        return ncclSuccess;
    }

    if (runtime_version > kNcclBuildVersion) {
        if (kNcclBuildVersion >= NCCL_VERSION(2, 31, 0)) {
            return ncclSuccess;
        }

        if (kNcclBuildVersion >= NCCL_VERSION(2, 30, 5)) {
            const char* dev_api_jit = std::getenv("NCCL_DEV_API_JIT");
            if (dev_api_jit == nullptr) {
                if (setenv("NCCL_DEV_API_JIT", "1", 0) != 0) {
                    fprintf(stderr, "NCCL EP: failed to set NCCL_DEV_API_JIT=1: %s\n", std::strerror(errno));
                    return ncclSystemError;
                }
                return ncclSuccess;
            }
            if (isDevApiJitEnabled(dev_api_jit)) {
                return ncclSuccess;
            }
        }
    }

    return reportNcclVersionError(
        runtime_version,
        "Supported combinations are: "
        "(1) runtime NCCL equals build-time NCCL; "
        "(2) build-time NCCL >= 2.31 with a newer runtime; "
        "(3) build-time NCCL >= 2.30.5 and < 2.31 with a newer runtime and NCCL_DEV_API_JIT enabled.");
}

// Print the version banner when libnccl_ep.so is loaded (respects NCCL_EP_DEBUG).
__attribute__((constructor)) static void nccl_ep_lib_init() {
    showVersion();
}

static bool ht_valid_sms_override(const ncclEpEnvVar& var, unsigned int device_sms) {
    return var.is_set && var.value.ul >= 1 && var.value.ul <= device_sms;
}

static unsigned int ht_flat_sm_budget(
    ncclEpGroup_t group, const ncclEpGroupConfig_t* config, unsigned int requested,
    const ncclEpEnvVar& op_env, unsigned int resolved, unsigned int default_sms) {
    const bool automatic = config->max_num_sms == NCCL_EP_AUTO && requested == NCCL_EP_AUTO &&
                           !ht_valid_sms_override(group->env.comm_num_sms, group->device_sm_count) &&
                           !ht_valid_sms_override(op_env, group->device_sm_count);
    if (config->algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && automatic) {
        return default_sms;
    }
    return resolved;
}

// Per-rank SM budgets exchanged across HT ranks at group creation.
struct HtSmFacts {
    HtSmBudgets fwd;
    HtSmBudgets bwd;
    // 0 if this rank's backward SM budget was out of range.
    unsigned int valid = 0;
    // 1 if a valid push last-chunk SM count splits this rank's signaled combines.
    unsigned int combine_split = 0;
};

// Ranks exchange their hostname and SM budgets in one gather; only HT checks the budgets.
struct HtRankFacts {
    char hostname[256];
    HtSmFacts sm;
    // This rank's read of the communicator properties: the ncclResult_t of the read and,
    // when it succeeded, whether NCCL reports Device API support. LL group creation rejects
    // on every rank with them.
    int32_t props_result = 0;
    uint32_t device_api_support = 0;
};

static void print_sm_budgets(const char* prefix, const HtSmFacts& f) {
    fprintf(stderr, "%sSM budgets fwd/bwd: dispatch %u/%u combine %u/%u; flat dispatch %u/%u combine %u/%u\n",
            prefix, f.fwd.dispatch, f.bwd.dispatch, f.fwd.combine, f.bwd.combine,
            f.fwd.flat_dispatch, f.bwd.flat_dispatch, f.fwd.flat_combine, f.bwd.flat_combine);
}

// Fails on all ranks if any rank's budgets or combine split differ, or a budget is invalid.
static ncclResult_t check_sm_budgets_agree(ncclEpGroup_t group, const std::vector<HtRankFacts>& all_ranks) {
    for (int r = 0; r < group->nRanks; ++r) {
        if (all_ranks[r].sm.valid == 0) {
            fprintf(stderr, "ncclEpCreateGroup: rank %d supplied an out-of-range HT backward SM budget\n", r);
            return ncclInvalidUsage;
        }
    }
    const HtSmFacts& local = all_ranks[group->rank].sm;
    for (int r = 0; r < group->nRanks; ++r) {
        const HtSmFacts& remote = all_ranks[r].sm;
        // A rank that splits runs one more LSA barrier per signaled combine than one that does not.
        if (remote.combine_split != local.combine_split) {
            const int set_rank = local.combine_split != 0 ? group->rank : r;
            const int unset_rank = local.combine_split != 0 ? r : group->rank;
            fprintf(stderr,
                    "ncclEpCreateGroup: %s is valid on rank %d but unset or invalid on rank %d; set it to a valid "
                    "value on every rank or on none\n",
                    group->env.ht_combine_push_last_chunk_sms.name, set_rank, unset_rank);
            return ncclInvalidUsage;
        }
        if (!(remote.fwd == local.fwd && remote.bwd == local.bwd)) {
            fprintf(stderr, "ncclEpCreateGroup: SM budgets differ between ranks %d and %d\n", group->rank, r);
            char prefix[64];
            snprintf(prefix, sizeof(prefix), "ncclEpCreateGroup: rank %d ", group->rank);
            print_sm_budgets(prefix, local);
            snprintf(prefix, sizeof(prefix), "ncclEpCreateGroup: rank %d ", r);
            print_sm_budgets(prefix, remote);
            return ncclInvalidUsage;
        }
    }
    if (nccl_ep_env_verbose(group->env)) {
        print_sm_budgets("[nccl_ep] ", local);
    }
    return ncclSuccess;
}

// Unordered HT tokens per gin.put. An explicit NCCL_EP_UNORDERED_{DISPATCH,COMBINE}_TOKENS_PER_BATCH is used as given.
// Otherwise the default, raised on multi-node until the GIN contexts fit kHtUnorderedGinResourceBudget
// (ht_gin_batch.cuh) unless NCCL_EP_HT_GIN_UNORDERED_RELAX_RESOURCE_BUDGET=1. Follows the signal sizing of
// init_ht_internode: every SM budget, its contexts and its phases.
static void ht_resolve_unordered_tokens_per_batch(ncclEpGroup_t ep_group) {
    const ncclEpEnvConfig& env = ep_group->env;
    bool dispatch_set = false;
    bool combine_set = false;
    int dispatch = nccl_ep_resolve_unordered_dispatch_tokens_per_batch(env, &dispatch_set);
    int combine = nccl_ep_resolve_unordered_combine_tokens_per_batch(env, &combine_set);
    const bool unordered = nccl_ep::ht::ht_select_kernel_impl(&env) == nccl_ep::ht::HtKernelImpl::kUnordered;
    const bool relaxed = nccl_ep_env_flag_on(env.ht_gin_unordered_relax_resource_budget);
    if (unordered && is_internode_available(ep_group) && !relaxed && !(dispatch_set && combine_set)) {
        const int contexts = NCCL_EP_HT_RESERVED_GIN_GPU_CTXS + ht_n2n_channels(ep_group);
        const int data_ctx = contexts - NCCL_EP_HT_RESERVED_GIN_GPU_CTXS;
        const int phases =
            (ht_share_data_signals(ep_group) ? 1 : 2) + (ht_dispatch_tail_signals_per_pass(ep_group) ? 1 : 0);
        const int max_ids = nccl_ep::ht::unordered_gin_max_ids_per_ctx(contexts) / phases;
        const bool shared = ht_share_signals_across_lsa_teams(ep_group);
        const int remote_lsa_teams = ep_group->rdma_team_size - 1;
        const int tokens = static_cast<int>(ep_group->ht_aligned_max_tokens);
        bool fits = true;
        const auto min_batch = [&](unsigned int blocks, int warps, bool is_combine) {
            const int channels = static_cast<int>(blocks) * warps;
            if (channels <= 0) return 1;
            const int ctx_per_channel = is_combine ? nccl_ep::ht_dense::combine_ctx_per_channel(data_ctx, channels)
                                                   : NCCL_EP_HT_DISPATCH_GIN_CTX_PER_CHANNEL;
            const int b = shared ? nccl_ep::ht::min_tokens_per_batch<true>(tokens, channels, max_ids,
                                                                         remote_lsa_teams, ctx_per_channel)
                                 : nccl_ep::ht::min_tokens_per_batch<false>(tokens, channels, max_ids,
                                                                          remote_lsa_teams, ctx_per_channel);
            if (b < 0) fits = false;
            return b;
        };
        const int dispatch_warps = ht_dispatch_n2n_warps(ep_group, true);
        int need_dispatch = 1;
        int need_combine = 1;
        for (const HtSmBudgets* sms : {&ep_group->fwd_sms, &ep_group->bwd_sms}) {
            need_dispatch = std::max({need_dispatch, min_batch(sms->dispatch, dispatch_warps, false),
                                      min_batch(sms->flat_dispatch, dispatch_warps, false)});
            need_combine = std::max({need_combine, min_batch(sms->combine, NCCL_EP_HT_COMBINE_N2N_WARPS, true),
                                     min_batch(sms->flat_combine, NCCL_EP_HT_COMBINE_N2N_WARPS, true)});
        }
        const auto raised = [](int tokens_per_batch, int needed) {
            return std::min(HT_UNORDERED_TOKENS_PER_BATCH_MAX,
                            std::max(tokens_per_batch, nccl_ep::align<int>(needed, 16)));
        };
        const int old_dispatch = dispatch;
        const int old_combine = combine;
        if (!dispatch_set) dispatch = raised(dispatch, need_dispatch);
        if (!combine_set) combine = raised(combine, need_combine);
        if (env.rank == 0 && (!fits || need_dispatch > HT_UNORDERED_TOKENS_PER_BATCH_MAX ||
                              need_combine > HT_UNORDERED_TOKENS_PER_BATCH_MAX)) {
            fprintf(stderr,
                    "[nccl_ep] Warning: %d tokens per rank over %d GIN contexts do not fit the unordered GIN resource "
                    "budget at any tokens per batch; GIN context creation may fail. Fewer SMs use fewer contexts.\n",
                    tokens, contexts);
        }
        if (env.rank == 0 && nccl_ep_env_verbose(env) && (dispatch != old_dispatch || combine != old_combine)) {
            fprintf(stderr,
                    "[nccl_ep] HT unordered default tokens per put raised for %d tokens per rank over %d GIN contexts: "
                    "dispatch %d -> %d, combine %d -> %d\n",
                    tokens, contexts, old_dispatch, dispatch, old_combine, combine);
        }
    }
    ep_group->ht_unordered_dispatch_tokens_per_batch = dispatch;
    ep_group->ht_unordered_combine_tokens_per_batch = combine;
}

static void init_ht_chunks(ncclEpGroup_t ep_group) {
    const int chunk = nccl_ep_resolve_combine_chunk(
        ep_group->env, static_cast<int>(ep_group->fwd_sms.dispatch), ep_group->rdma_team_size);
    ep_group->ht_combine_tokens_per_chunk = chunk;
    ep_group->ht_dispatch_tokens_per_chunk =
        nccl_ep_resolve_dispatch_chunk(ep_group->env, chunk, ep_group->rdma_team_size);
    const int flat_chunk = ep_group->fwd_sms.flat_dispatch == ep_group->fwd_sms.dispatch
                               ? chunk
                               : nccl_ep_resolve_combine_chunk(
                                     ep_group->env, ep_group->fwd_sms.flat_dispatch, ep_group->rdma_team_size);
    ep_group->ht_flat_combine_tokens_per_chunk = flat_chunk;
    ep_group->ht_flat_dispatch_tokens_per_chunk = flat_chunk == chunk
        ? ep_group->ht_dispatch_tokens_per_chunk
        : nccl_ep_resolve_dispatch_chunk(ep_group->env, flat_chunk, ep_group->rdma_team_size);
    // The shared stride must be divisible by both layouts' chunk sizes.
    ep_group->ht_aligned_max_tokens = nccl_ep::align<unsigned int>(
        ep_group->config.max_dispatch_tokens_per_rank, std::lcm(chunk, flat_chunk));
    ht_resolve_unordered_tokens_per_batch(ep_group);
    if (nccl_ep_env_verbose(ep_group->env)) {
        fprintf(stderr, "[nccl_ep] HT chunks: expert-major dispatch=%d combine=%d; flat dispatch=%d combine=%d\n",
                ep_group->ht_dispatch_tokens_per_chunk, chunk,
                ep_group->ht_flat_dispatch_tokens_per_chunk, flat_chunk);
        if (nccl_ep::ht::ht_select_kernel_impl(&ep_group->env) == nccl_ep::ht::HtKernelImpl::kUnordered) {
            fprintf(stderr,
                    "[nccl_ep] HT unordered dispatch: chunk = max tokens per rank / channels, %d tokens per put\n",
                    ep_group->ht_unordered_dispatch_tokens_per_batch);
            fprintf(stderr,
                    "[nccl_ep] HT unordered combine: chunk = max tokens per rank / channels, %d tokens per put\n",
                    ep_group->ht_unordered_combine_tokens_per_batch);
        }
    }
}

// HT flow: explicit public flow, then env under AUTO, then pull-push within one supported LSA team.
static bool ht_want_pull_push(
    const ncclEpGroupConfig_t* in_config, const ncclEpEnvConfig& env, int rdma_team_size, int lsa_team_size) {
    const bool default_pull_push = rdma_team_size == 1 && lsa_team_size <= kPullMaxLsaRanks &&
        in_config->num_topk > 0 && in_config->num_topk <= MAX_NUM_TOPK &&
        in_config->num_experts <= kTopkIdxInvalid && !nccl_ep_env_flag_on(env.ht_em_local_dup) &&
        !nccl_ep_env_flag_on(env.ht_em_nvlink_dup);
    return in_config->ht_flow == NCCL_EP_HT_FLOW_PULL_PUSH ||
        (in_config->ht_flow == NCCL_EP_HT_FLOW_AUTO &&
         (env.ht_pull_push.is_set ? nccl_ep_env_flag_on(env.ht_pull_push) : default_pull_push));
}

// joining: from ncclEpGroupJoin, so skip the host collectives, which the staying ranks do not enter.
static ncclResult_t epCreateGroup(
    ncclEpGroup_t* out_ep_group, ncclComm_t comm, const ncclEpGroupConfig_t* in_config, bool joining) {
    NCCLCHECK(validateNcclRuntimeVersion());

    // Parameter validation
    if (out_ep_group == nullptr || comm == nullptr) return ncclInvalidArgument;
    int nRanks = 0;
    NCCLCHECK(ncclCommCount(comm, &nRanks));
    if (nRanks <= 0) return ncclInvalidArgument;
    EP_VALIDATE_STRUCT(in_config, NCCL_EP_GROUP_CONFIG);

    // Decode the caller-owned object into current library storage. A future
    // caller may be larger, while a future library may receive this frozen V1
    // prefix; in both directions the copy is bounded and new library fields
    // retain initializer defaults.
    ncclEpGroupConfig_t parsed_config =
        epDecodeStruct(in_config, NCCL_EP_GROUP_CONFIG_INIT);
    in_config = &parsed_config;
    assert(
        (in_config->algorithm == NCCL_EP_ALGO_LOW_LATENCY || in_config->algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) &&
        "ncclEpCreateGroup: invalid algorithm, supported: low_latency, high_throughput");

    bool low_latency_mode = (in_config->algorithm == NCCL_EP_ALGO_LOW_LATENCY);
    bool ht_mode = (in_config->algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT);
    if (in_config->ht_flow < NCCL_EP_HT_FLOW_AUTO ||
        in_config->ht_flow > NCCL_EP_HT_FLOW_PULL_PUSH) {
        fprintf(stderr, "ncclEpCreateGroup: invalid ht_flow=%d\n", (int)in_config->ht_flow);
        return ncclInvalidArgument;
    }
    if (in_config->meta_exchange_policy < NCCL_EP_META_EXCHANGE_AUTO ||
        in_config->meta_exchange_policy > NCCL_EP_META_EXCHANGE_FORCE_SCAN) {
        fprintf(stderr, "ncclEpCreateGroup: invalid meta_exchange_policy=%d\n",
                (int)in_config->meta_exchange_policy);
        return ncclInvalidArgument;
    }
    if (low_latency_mode &&
        (in_config->ht_flow != NCCL_EP_HT_FLOW_AUTO ||
         in_config->meta_exchange_policy != NCCL_EP_META_EXCHANGE_AUTO)) {
        fprintf(stderr, "ncclEpCreateGroup: ht_flow and meta_exchange_policy apply to HT groups only\n");
        return ncclInvalidUsage;
    }
    assert(in_config->num_experts > 0 && "ncclEpCreateGroup: num_experts must be greater than 0");
    assert(in_config->max_token_bytes > 0 && "ncclEpCreateGroup: max_token_bytes must be greater than 0");
    if (in_config->elasticity_mode < NCCL_EP_ELASTICITY_OFF ||
        in_config->elasticity_mode > NCCL_EP_ELASTICITY_ON) {
        fprintf(stderr, "ncclEpCreateGroup: invalid elasticity_mode=%d\n", (int)in_config->elasticity_mode);
        return ncclInvalidArgument;
    }
    if (in_config->elasticity_mode == NCCL_EP_ELASTICITY_ON) {
        const char* missing = nullptr;
        if (!low_latency_mode) {
            missing = "algorithm = NCCL_EP_ALGO_LOW_LATENCY";
        } else if (!in_config->enable_mask) {
            missing = "enable_mask = 1";
        } else if (in_config->rdma_buffer_size == NCCL_EP_AUTO) {
            missing = "an explicit rdma_buffer_size";
        } else if (in_config->num_attn_ranks != 0) {
            missing = "num_attn_ranks = 0";
        } else if (in_config->zero_copy == NCCL_EP_ZERO_COPY_ON) {
            missing = "zero_copy = NCCL_EP_ZERO_COPY_AUTO or NCCL_EP_ZERO_COPY_OFF";
        } else if (in_config->max_num_ranks == 0) {
            missing = "max_num_ranks";
        } else if (static_cast<unsigned int>(nRanks) > in_config->max_num_ranks) {
            missing = "comm ranks <= max_num_ranks";
        } else if (in_config->num_experts % in_config->max_num_ranks != 0) {
            missing = "num_experts divisible by max_num_ranks";
        } else if (in_config->num_topk == 0) {
            // A Lamport region created lazily at handle init needs a barrier on
            // the group comm, which a joiner's peers do not enter before commit.
            ncclEpEnvConfig env;
            nccl_ep_env_init(&env);
            if (resolve_combine_enforced_kernel(env) == ll::LlCombineKernel::k2SidedLamportLsa) {
                missing = "num_topk with NCCL_EP_COMBINE_LSA=lamport";
            }
        }
        if (missing != nullptr) {
            fprintf(stderr, "ncclEpCreateGroup: elasticity_mode requires %s\n", missing);
            return ncclInvalidUsage;
        }
    }
    const bool elasticity_mode = in_config->elasticity_mode == NCCL_EP_ELASTICITY_ON;
    if (joining && !elasticity_mode) {
        fprintf(stderr, "ncclEpGroupJoin: requires elasticity_mode = NCCL_EP_ELASTICITY_ON\n");
        return ncclInvalidUsage;
    }
    const int nMaxRanks = elasticity_mode ? static_cast<int>(in_config->max_num_ranks) : nRanks;
    if (in_config->num_attn_ranks >= static_cast<unsigned int>(nMaxRanks)) {
        fprintf(stderr, "ncclEpCreateGroup: num_attn_ranks must be in [0, nRanks)\n");
        return ncclInvalidArgument;
    }
    const int num_attn_ranks = static_cast<int>(in_config->num_attn_ranks);
    if (num_attn_ranks > 0 && !low_latency_mode) {
        fprintf(stderr, "ncclEpCreateGroup: AFD is supported by the universal LL kernels only\n");
        return ncclInvalidUsage;
    }
    if (num_attn_ranks > 0 && num_attn_ranks != nMaxRanks - num_attn_ranks) {
        fprintf(stderr, "ncclEpCreateGroup: AFD currently requires a square A:F rank partition\n");
        return ncclInvalidUsage;
    }
    // Low-expert AFD geometries are outside the current scope. Requiring E > R
    // also lets the existing E-sized counter storage cover every world-rank
    // index without changing main's allocation or reset scheme.
    if (num_attn_ranks > 0 && in_config->num_experts <= static_cast<unsigned int>(nMaxRanks)) {
        fprintf(stderr, "ncclEpCreateGroup: AFD requires num_experts > nRanks\n");
        return ncclInvalidArgument;
    }
    if (num_attn_ranks > 0 && in_config->num_experts % (nMaxRanks - num_attn_ranks) != 0) {
        fprintf(stderr, "ncclEpCreateGroup: num_experts must be divisible by the F-rank count\n");
        return ncclInvalidArgument;
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    if (ht_mode && in_config->max_token_bytes % sizeof(int4) != 0) {
        fprintf(
            stderr,
            "NCCL EP: HT max_token_bytes (%u) must be a multiple of %zu bytes\n",
            in_config->max_token_bytes,
            sizeof(int4));
        cudaStreamDestroy(stream);
        return ncclInvalidArgument;
    }
    assert(
        !(in_config->algorithm == NCCL_EP_ALGO_LOW_LATENCY && in_config->max_dispatch_tokens_per_rank == 0) &&
        "ncclEpCreateGroup: max_dispatch_tokens_per_rank must be greater than 0 for low latency mode");
    assert(
        !(in_config->algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && in_config->max_dispatch_tokens_per_rank == 0) &&
        "ncclEpCreateGroup: max_dispatch_tokens_per_rank must be set for HT backend");
    // HT max_dispatch_tokens_per_rank need not be a chunk multiple; the cross-LSA-team
    // stride is chunk-aligned internally (ep_group->ht_aligned_max_tokens).
    // Create teams: LSA and Rail
    ncclTeam lsa_team = ncclTeamLsa(comm);
    ncclTeam rail_team = ncclTeamRail(comm);

    // Allocate EP group structure
    void* raw_memory = malloc(sizeof(ncclEpGroup));
    assert(raw_memory != nullptr && "Failed to malloc for ncclEpGroup");
    *out_ep_group = new (raw_memory) ncclEpGroup();
    ncclEpGroup_t ep_group = *out_ep_group;

    // Collective rejection after nccl_dev_comm is created. Preserve the
    // original error if teardown throws, and clear the caller's group handle.
    auto reject_group = [&](ncclResult_t res) -> ncclResult_t {
        ncclEpGroup_t rejected = *out_ep_group;
        *out_ep_group = nullptr;
        cudaStreamDestroy(stream);
        if (rejected != nullptr) {
            if (joining) rejected->ll_left = true;
            try {
                if (ncclEpGroupDestroy(rejected) != ncclSuccess) {
                    // Keep ownership of a receive allocation awaiting communicator teardown.
                    *out_ep_group = rejected;
                }
            } catch (...) {
            }
        }
        return res;
    };

    // Store configuration
    ep_group->comm = comm;
    ep_group->config = *in_config;

    // Populate this group's environment configuration once.
    nccl_ep_env_init(&ep_group->env);

    ep_group->alloc.alloc_fn = default_alloc_fn;
    ep_group->alloc.free_fn = default_free_fn;
    if (in_config->alloc.alloc_fn || in_config->alloc.free_fn) {
        if (!(in_config->alloc.alloc_fn && in_config->alloc.free_fn)) {
            fprintf(stderr, "NCCL EP: Failed to create group: Both alloc and free callbacks must be provided\n");
            return ncclInvalidUsage;
        }
        ep_group->alloc.alloc_fn = in_config->alloc.alloc_fn;
        ep_group->alloc.free_fn = in_config->alloc.free_fn;
        ep_group->alloc.context = in_config->alloc.context;
    }

    // Elasticity mode sizes every allocation, registration, and layout for max_num_ranks slots.
    ep_group->nRanks = nRanks;
    ep_group->nMaxRanks = nMaxRanks;
    NCCL_CHECK_RESULT(ncclCommUserRank(comm, &ep_group->rank));
    NCCL_CHECK_RESULT(ncclCommCuDevice(comm, &ep_group->cuda_device_id));

    // Stamp this process's rank into the env config
    nccl_ep_env_set_rank(&ep_group->env, ep_group->rank);

    if (in_config->version > NCCL_EP_API_VERSION && nccl_ep_env_verbose(ep_group->env)) {
        fprintf(
            stderr,
            "NCCL EP WARN: the application uses API version %u, but the loaded "
            "libnccl_ep.so supports version %u; features introduced by newer API "
            "versions are unsupported and will be ignored.\n",
            in_config->version,
            (unsigned int)NCCL_EP_API_VERSION);
    }

    // Dump the resolved environment configuration once if requested
    if (nccl_ep_env_verbose(ep_group->env)) nccl_ep_env_print(ep_group->env);

    CUDA_CHECK(cudaSetDevice(ep_group->cuda_device_id));
    cudaDeviceProp device_prop = {};
    CUDA_CHECK(cudaGetDeviceProperties(&device_prop, ep_group->cuda_device_id));
    ep_group->device_sm = static_cast<unsigned int>(device_prop.major * 10 + device_prop.minor);
    ep_group->device_sm_count = device_prop.multiProcessorCount;
    CUDA_CHECK(cudaDeviceGetAttribute(
        &ep_group->max_dynamic_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, ep_group->cuda_device_id));
    ep_group->device_smem_optin = device_prop.sharedMemPerBlockOptin;
    if (low_latency_mode && nccl_ep_env_flag_on(ep_group->env.nucs)) {
        (void)nccl_ep::jit::ensure_nucs_available();
    }

    // Group creation reads the communicator properties once, here. LL create exchanges the
    // result of the read and the Device API verdict in the first gather below, before any
    // rank acts on them, so every rank rejects the group together and no peer is left
    // waiting in a later collective. Join and HT keep the local handling: a failed read
    // ends the process.
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    const ncclResult_t props_result = ncclCommQueryProperties(comm, &props);
    if (props_result != ncclSuccess) {
        fprintf(stderr, "NCCL EP: rank %d could not read the communicator properties: %s\n",
                ep_group->rank, ncclGetErrorString(props_result));
        if (!low_latency_mode || joining) NCCL_CHECK_RESULT(props_result);
    }

    // Gather local platform facts now; reject only after the collective vote
    // below so peers cannot be stranded in setup. This query does not throw.
    ncclEpCftPlatformFacts cft_facts{};
    ncclEpCftPlatformFloors cft_floors{};
    if (low_latency_mode && nccl_ep_env_flag_on(ep_group->env.ll_cft)) {
        nccl_ep_cft_platform_query(&props, props_result, ep_group->cuda_device_id, &cft_facts);
        // TEST HOOK (NCCL_EP_DEBUG=1 only): raise the driver floor so the
        // rejection path can be exercised on a supported machine.
        const ncclEpEnvVar& hook = ep_group->env.ll_cft_debug_min_driver;
        if (nccl_ep_env_flag_on(ep_group->env.debug) && hook.is_set) {
            cft_floors.min_driver = static_cast<int32_t>(std::min<unsigned long>(hook.value.ul, 0x7fffffffUL));
            fprintf(stderr,
                    "[nccl_ep][ll_cft] rank %d: TEST HOOK %s=%lu raises the required driver API level to %d\n",
                    ep_group->rank, hook.name, hook.value.ul, cft_floors.min_driver);
        }
        const ncclEpCftPlatformVerdict verdict = nccl_ep_cft_platform_judge(cft_facts, cft_floors);
        if (nccl_ep_env_flag_on(ep_group->env.debug)) {
            fprintf(stderr, "[nccl_ep][ll_cft] rank %d: platform %s\n", ep_group->rank,
                    nccl_ep_cft_platform_summary(cft_facts, verdict).c_str());
        }
        if (verdict.failed != 0) {
            fprintf(stderr, "[nccl_ep][ll_cft] rank %d: %s cannot be enabled on this platform: %s\n",
                    ep_group->rank, ep_group->env.ll_cft.name,
                    nccl_ep_cft_platform_reasons(cft_facts, verdict, cft_floors).c_str());
        }
    }

    // HT AUTO budgets come from the table of the selected GIN protocol and architecture. Pull-push
    // runs no unordered kernels, so it keeps the ORDERED table.
    const bool ht_gin_unordered =
        nccl_ep::ht::ht_select_kernel_impl(&ep_group->env) == nccl_ep::ht::HtKernelImpl::kUnordered &&
        !ht_want_pull_push(in_config, ep_group->env, rail_team.nRanks, lsa_team.nRanks);
    const nccl_ep::HtSmDefaults sm_defaults = nccl_ep::ht_sm_defaults(ep_group->device_sm, ht_gin_unordered);
    unsigned int shared_dispatch_sms = ht_mode ? sm_defaults.expert_major_dispatch : ep_group->device_sm_count;
    unsigned int shared_combine_sms = ht_mode ? sm_defaults.expert_major_combine : ep_group->device_sm_count;
    if (in_config->max_num_sms != NCCL_EP_AUTO) {
        if (in_config->max_num_sms > ep_group->device_sm_count) {
            fprintf(stderr, "Error: NCCL EP requires max_num_sms <= device_sm_count\n");
            return ncclInvalidUsage;
        }
        shared_dispatch_sms = in_config->max_num_sms;
        shared_combine_sms = in_config->max_num_sms;
    }
    // Resolve an operation-specific config value, inheriting the already
    // resolved legacy/default budget when the new field is left as AUTO.
    auto resolve_config_sms = [dev_sms = ep_group->device_sm_count](
                                  const char* name, unsigned int requested, unsigned int fallback,
                                  unsigned int* resolved) -> ncclResult_t {
        if (requested == NCCL_EP_AUTO) {
            *resolved = fallback;
            return ncclSuccess;
        }
        if (requested > dev_sms) {
            fprintf(stderr, "Error: NCCL EP requires %s <= device_sm_count (%u)\n", name, dev_sms);
            return ncclInvalidUsage;
        }
        *resolved = requested;
        return ncclSuccess;
    };
    NCCL_CHECK_RESULT(resolve_config_sms(
        "dispatch_num_sms", in_config->dispatch_num_sms, shared_dispatch_sms, &ep_group->fwd_sms.dispatch));
    NCCL_CHECK_RESULT(resolve_config_sms(
        "combine_num_sms", in_config->combine_num_sms, shared_combine_sms, &ep_group->fwd_sms.combine));
    ep_group->shuffle_sms =
        in_config->max_num_sms == NCCL_EP_AUTO ? ep_group->device_sm_count : in_config->max_num_sms;
    // Preprocessing defaults to all device SMs so a small communication budget
    // does not throttle its scan kernels.
    ep_group->preprocess_num_sms = ep_group->device_sm_count;

    // Apply env overrides. Precedence is operation env > legacy shared env >
    // operation config > legacy shared config > algorithm default.
    const unsigned int dev_sms = ep_group->device_sm_count;
    // Apply one environment override without discarding the lower-precedence
    // value when the override is invalid.
    auto apply_sms_override = [dev_sms, &env = ep_group->env](const ncclEpEnvVar& var, unsigned int& target) {
        if (!var.is_set) return;
        if (ht_valid_sms_override(var, dev_sms)) {
            target = static_cast<unsigned int>(var.value.ul);
        } else {
            fprintf(stderr, "[nccl_ep] %s=%s out of range (must be in [1, %u]); using %u\n", var.name,
                    std::getenv(var.name), dev_sms, target);
            nccl_ep_env_print(env);
        }
    };
    apply_sms_override(ep_group->env.comm_num_sms, ep_group->fwd_sms.dispatch);
    apply_sms_override(ep_group->env.comm_num_sms, ep_group->fwd_sms.combine);
    apply_sms_override(ep_group->env.dispatch_num_sms, ep_group->fwd_sms.dispatch);
    apply_sms_override(ep_group->env.combine_num_sms, ep_group->fwd_sms.combine);
    ep_group->fwd_dispatch_sms_explicit =
        in_config->dispatch_num_sms != NCCL_EP_AUTO || in_config->max_num_sms != NCCL_EP_AUTO ||
        (ep_group->env.comm_num_sms.is_set && ht_valid_sms_override(ep_group->env.comm_num_sms, dev_sms)) ||
        (ep_group->env.dispatch_num_sms.is_set && ht_valid_sms_override(ep_group->env.dispatch_num_sms, dev_sms));
    // Only the algorithm fallback varies by layout; explicit overrides stay shared.
    ep_group->fwd_sms.flat_dispatch = ht_flat_sm_budget(
        ep_group, in_config, in_config->dispatch_num_sms, ep_group->env.dispatch_num_sms,
        ep_group->fwd_sms.dispatch, sm_defaults.flat_dispatch);
    ep_group->fwd_sms.flat_combine = ht_flat_sm_budget(
        ep_group, in_config, in_config->combine_num_sms, ep_group->env.combine_num_sms,
        ep_group->fwd_sms.combine,
        nccl_ep::ht_flat_combine_default_sms(sm_defaults, in_config->max_dispatch_tokens_per_rank));
    // AUTO inherits the resolved forward budget for each layout.
    auto resolve_bwd_sms = [&](const char* name, unsigned int requested, const ncclEpEnvVar& op_env,
                               unsigned int& target) -> ncclResult_t {
        NCCLCHECK(resolve_config_sms(name, requested, target, &target));
        if (requested != NCCL_EP_AUTO) {
            apply_sms_override(ep_group->env.comm_num_sms, target);
        }
        apply_sms_override(op_env, target);
        return ncclSuccess;
    };
    ep_group->bwd_sms.dispatch = ep_group->fwd_sms.dispatch;
    ep_group->bwd_sms.combine = ep_group->fwd_sms.combine;
    // An invalid rank still joins the exchange so all ranks reject together.
    bool bwd_sms_valid = true;
    if (ht_mode) {
        const bool dispatch_ok =
            resolve_bwd_sms("dispatch_bwd_num_sms", in_config->dispatch_bwd_num_sms,
                            ep_group->env.dispatch_bwd_num_sms, ep_group->bwd_sms.dispatch) == ncclSuccess;
        const bool combine_ok =
            resolve_bwd_sms("combine_bwd_num_sms", in_config->combine_bwd_num_sms,
                            ep_group->env.combine_bwd_num_sms, ep_group->bwd_sms.combine) == ncclSuccess;
        bwd_sms_valid = dispatch_ok && combine_ok;
    }
    ep_group->bwd_sms.flat_dispatch = ht_flat_sm_budget(
        ep_group, in_config, in_config->dispatch_bwd_num_sms, ep_group->env.dispatch_bwd_num_sms,
        ep_group->bwd_sms.dispatch, ep_group->fwd_sms.flat_dispatch);
    ep_group->bwd_sms.flat_combine = ht_flat_sm_budget(
        ep_group, in_config, in_config->combine_bwd_num_sms, ep_group->env.combine_bwd_num_sms,
        ep_group->bwd_sms.combine, ep_group->fwd_sms.flat_combine);
    if (ht_mode && nccl_ep_env_verbose(ep_group->env)) {
        fprintf(stderr,
                "[HT SM] %s sm%u table %u/%u/%u flat dispatch/combine/large, %u/%u expert-major; "
                "fwd %u/%u flat %u/%u, bwd %u/%u flat %u/%u [dispatch/combine]\n",
                ht_gin_unordered ? "UNORDERED" : "ORDERED", ep_group->device_sm, sm_defaults.flat_dispatch,
                sm_defaults.flat_combine, sm_defaults.flat_combine_large_batch,
                sm_defaults.expert_major_dispatch, sm_defaults.expert_major_combine,
                ep_group->fwd_sms.dispatch, ep_group->fwd_sms.combine, ep_group->fwd_sms.flat_dispatch,
                ep_group->fwd_sms.flat_combine, ep_group->bwd_sms.dispatch, ep_group->bwd_sms.combine,
                ep_group->bwd_sms.flat_dispatch, ep_group->bwd_sms.flat_combine);
    }
    apply_sms_override(ep_group->env.shuffle_sms, ep_group->shuffle_sms);
    apply_sms_override(ep_group->env.ht_combine_push_last_chunk_sms, ep_group->ht_push_last_chunk_sms);
    apply_sms_override(ep_group->env.ht_combine_reduce_last_chunk_sms, ep_group->ht_reduce_last_chunk_sms);
    apply_sms_override(ep_group->env.preprocess_num_sms, ep_group->preprocess_num_sms);
    const auto& copy_mode = ep_group->env.dispatch_copy_mode;
    if (copy_mode.is_set) {
        ep_group->dispatch_copy_mode = static_cast<nccl_ep::ht::DispatchCopyMode>(copy_mode.value.ul);
    }
    const auto& push_store = ep_group->env.ht_combine_push_store;
    if (push_store.is_set) {
        ep_group->combine_push_store = static_cast<nccl_ep::CombinePushStore>(push_store.value.ul);
    }
    ep_group->combine_push_store = nccl_ep::ht_combine_push_store(ep_group->combine_push_store, ep_group->device_sm);

    // LL warp-group bound applies independently to both operation grids.
    if (in_config->algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        constexpr int llMaxWarpGroupsLimit = nccl_ep::ll::kLlDispatchMaxWarpGroups;
        const int num_experts = ep_group->config.num_experts;
        const struct {
            const char* operation;
            unsigned int sms;
        } budgets[] = {
            {"dispatch", ep_group->fwd_sms.dispatch},
            {"combine", ep_group->fwd_sms.combine},
        };
        for (const auto& budget : budgets) {
            const int numWarpGroups = (num_experts + static_cast<int>(budget.sms) - 1) / budget.sms;
            if (numWarpGroups > llMaxWarpGroupsLimit) {
                const int required_sms = (num_experts + llMaxWarpGroupsLimit - 1) / llMaxWarpGroupsLimit;
                fprintf(stderr,
                        "Error: insufficient %s SM count for Low-Latency mode: %u SMs with %d "
                        "experts gives %d warp groups (max %d). Need >= %d SMs.\n",
                        budget.operation, budget.sms, num_experts, numWarpGroups,
                        llMaxWarpGroupsLimit, required_sms);
                return ncclInvalidUsage;
            }
        }
    }

    // Determine number of nodes by gathering hostnames and counting unique ones.
    // The same gather exchanges the SM budgets.
    // Join runs no host collectives, so a joiner's nNodes stays 0.
    if (!joining) {
        std::set<std::string> unique_hosts;
        std::vector<HtRankFacts> ht_ranks(ep_group->nRanks);
        HtRankFacts& local_facts = ht_ranks[ep_group->rank];
        gethostname(local_facts.hostname, sizeof(local_facts.hostname));
        local_facts.sm = {ep_group->fwd_sms, ep_group->bwd_sms, bwd_sms_valid ? 1u : 0u,
                          ep_group->ht_push_last_chunk_sms != 0 ? 1u : 0u};
        local_facts.props_result = static_cast<int32_t>(props_result);
        local_facts.device_api_support = props_result == ncclSuccess && props.deviceApiSupport ? 1u : 0u;
        ncclAllGatherHost(ht_ranks.data(), sizeof(HtRankFacts), ep_group->rank, ep_group->nRanks, comm, stream);
        if (low_latency_mode) {
            // Every rank sees the same records, so all of them reject here with the same
            // result: a failed read first, then a communicator without the Device API.
            for (int r = 0; r < ep_group->nRanks; ++r) {
                if (ht_ranks[r].props_result == static_cast<int32_t>(ncclSuccess)) continue;
                const ncclResult_t failed = static_cast<ncclResult_t>(ht_ranks[r].props_result);
                fprintf(stderr,
                        "NCCL EP: rank %d could not read the communicator properties "
                        "(ncclCommQueryProperties: %s); group creation fails on every rank\n",
                        r, ncclGetErrorString(failed));
                return reject_group(failed);
            }
            for (int r = 0; r < ep_group->nRanks; ++r) {
                if (ht_ranks[r].device_api_support != 0) continue;
                fprintf(stderr,
                        "Error: NCCL EP requires NCCL Device API support, but Device API is not supported "
                        "(reported by rank %d); group creation fails on every rank\n", r);
                return reject_group(ncclInvalidUsage);
            }
        }
        for (const auto& rank_facts : ht_ranks) {
            unique_hosts.insert(std::string(rank_facts.hostname));
        }
        ep_group->nNodes = static_cast<int>(unique_hosts.size());
        if (ht_mode && check_sm_budgets_agree(ep_group, ht_ranks) != ncclSuccess) {
            return reject_group(ncclInvalidUsage);
        }
    }

    ep_group->num_attn_ranks = num_attn_ranks;
    ep_group->num_local_experts = ep_group->config.num_experts / (ep_group->nMaxRanks - ep_group->num_attn_ranks);
    EP_HOST_ASSERT(
        !(in_config->algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && ep_group->config.max_recv_tokens_per_rank != 0 &&
          ep_group->config.max_recv_tokens_per_rank < ep_group->config.max_dispatch_tokens_per_rank) &&
        "ncclEpCreateGroup: HT mode requires max_recv_tokens_per_rank >= max_dispatch_tokens_per_rank");
    EP_HOST_ASSERT(
        !(in_config->num_topk != 0 && in_config->num_topk > in_config->num_experts) &&
        "ncclEpCreateGroup: num_topk must be <= num_experts");

    // Resolve the per-rank recv slot budget.
    //   HT explicit value: fixed budget; callers size recv buffers to it.
    //   HT AUTO/0: eager mode; the bound only sizes internal buffers and callers
    //   size recv buffers to the actual recv count per routing. Expert-Major
    //   expands each token to up to num_topk slots, hence the config.num_topk
    //   factor. Eager relies on TRAP semantics, so DROP requires a fixed budget.
    //   LL AUTO/0: nMaxRanks * max_dispatch_tokens_per_rank (layout-agnostic).
    ep_group->eager_mode = ht_mode && (ep_group->config.max_recv_tokens_per_rank == NCCL_EP_AUTO);
    if (ht_mode && !ep_group->eager_mode &&
        ep_group->dispatch_copy_mode == nccl_ep::ht::DispatchCopyMode::kTma) {
        const ncclResult_t status = nccl_ep::ht::configure_dispatch_copy_tma();
        if (status == ncclInvalidUsage) {
            ep_group->dispatch_copy_mode = nccl_ep::ht::DispatchCopyMode::kCe;
            if (ep_group->rank == 0)
                fprintf(stderr, "[nccl_ep] TMA dispatch copy unavailable; using CE\n");
        } else {
            NCCLCHECK(status);
        }
    }
    if (ep_group->eager_mode) {
        EP_HOST_ASSERT(
            ep_group->config.overflow_policy != NCCL_EP_OVERFLOW_DROP &&
            "ncclEpCreateGroup: eager mode (max_recv_tokens_per_rank = NCCL_EP_AUTO) "
            "does not support NCCL_EP_OVERFLOW_DROP");
        const size_t bound = static_cast<size_t>(ep_group->nRanks) * ep_group->config.max_dispatch_tokens_per_rank *
                             (ep_group->config.num_topk > 0 ? ep_group->config.num_topk : 1);
        EP_HOST_ASSERT(bound <= UINT_MAX && "ncclEpCreateGroup: eager recv bound overflows unsigned int");
        ep_group->config.max_recv_tokens_per_rank = static_cast<unsigned int>(bound);
        epWarnAutoRecvBudget(ep_group);
    } else if (ep_group->config.max_recv_tokens_per_rank == 0) {
        ep_group->config.max_recv_tokens_per_rank = ep_group->nMaxRanks * ep_group->config.max_dispatch_tokens_per_rank;
    }
    ep_group->max_recv_tokens = static_cast<int>(ep_group->config.max_recv_tokens_per_rank);

    // Collective: all ranks must agree on the resolved budget (IPC buffers are sized from it).
    if (!joining) {
        std::vector<unsigned int> all_budgets(ep_group->nRanks, 0);
        all_budgets[ep_group->rank] = ep_group->config.max_recv_tokens_per_rank;
        ncclAllGatherHost(all_budgets.data(), sizeof(unsigned int), ep_group->rank, ep_group->nRanks, comm, stream);
        for (int r = 1; r < ep_group->nRanks; ++r) {
            EP_HOST_ASSERT(
                all_budgets[r] == all_budgets[0] &&
                "ncclEpCreateGroup: max_recv_tokens_per_rank must be identical across ranks");
        }
    }

    // Apply default values for auto-configured fields (when set to NCCL_EP_AUTO)
    if (ep_group->config.num_channels == NCCL_EP_AUTO) {
        ep_group->config.num_channels = 10;
    }

    // Each N2N warp dedicates a context; both phases draw from this pool.
    // LL eligibility is evaluated with this full budget before reducing it below.
    const unsigned autoGinContexts = NCCL_EP_HT_RESERVED_GIN_GPU_CTXS + ht_n2n_channels(ep_group);
    if (ep_group->config.num_qp_per_rank == NCCL_EP_AUTO) {
        ep_group->config.num_qp_per_rank = autoGinContexts;
    }
    ep_group->ll_gin_contexts_restricted =
        ll::llGinContextsRestricted(ep_group->config.num_qp_per_rank, autoGinContexts);

    // Resolve timeout_cycles: env var > config field > compile-time default
    {
        int dev;
        int clock_khz_int;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz_int, cudaDevAttrClockRate, dev));
        uint64_t clock_khz = static_cast<uint64_t>(clock_khz_int);

        uint64_t resolved = NUM_TIMEOUT_CYCLES;
        const char* source = "compile-time default";
        const uint64_t env_ms = static_cast<uint64_t>(ep_group->env.timeout_ms.value.ul);
        // Only a positive timeout overrides the default.
        const bool have_env_ms = ep_group->env.timeout_ms.is_set && env_ms > 0;

        if (have_env_ms) {
            resolved = epTimeoutMsToCycles(clock_khz, env_ms);  // ms * kHz == cycles, exactly
            source = "NCCL_EP_TIMEOUT_MS env var";
            if (ep_group->config.timeout_ns != 0 && ep_group->rank == 0)
                fprintf(stderr, "NCCL EP: NCCL_EP_TIMEOUT_MS=%lu overrides config.timeout_ns=%lu\n",
                        (unsigned long)env_ms, (unsigned long)ep_group->config.timeout_ns);
        } else if (ep_group->config.timeout_ns != 0) {
            resolved = epTimeoutNsToCycles(clock_khz, ep_group->config.timeout_ns);
            source = "config.timeout_ns";
        }

        if (resolved == 0) {
            fprintf(stderr,
                    "NCCL EP: warning: the requested timeout resolves to 0 GPU clock cycles "
                    "(config.timeout_ns=%llu, NCCL_EP_TIMEOUT_MS=%s, clock=%llu kHz); "
                    "using 1 cycle.\n",
                    (unsigned long long)ep_group->config.timeout_ns,
                    have_env_ms ? "set" : "unset", (unsigned long long)clock_khz);
            resolved = 1;
        }

        ep_group->timeout_cycles = resolved;
        ep_group->creation_timeout_cycles = resolved;
        ep_group->clock_khz = clock_khz;
        if (ep_group->rank == 0) {
            // Reported in MICROSECONDS: a sub-millisecond budget is legal and
            // would print as 0 ms.
            const uint64_t cycles_per_us = clock_khz / 1000ULL;
            const unsigned long long timeout_us =
                cycles_per_us == 0 ? 0ULL : (unsigned long long)(resolved / cycles_per_us);
            char env_str[32];
            if (have_env_ms) snprintf(env_str, sizeof(env_str), "%llu", (unsigned long long)env_ms);
            else snprintf(env_str, sizeof(env_str), "unset");
            fprintf(stderr,
                    "NCCL EP: using timeout=%lluus (%llu cycles at %llu kHz, env=%s, "
                    "config.timeout_ns=%llu, source=%s)\n",
                    timeout_us, (unsigned long long)resolved, (unsigned long long)clock_khz,
                    env_str, (unsigned long long)ep_group->config.timeout_ns, source);
        }
    }

    // Physical node properties. rank_in_node must lie in [0, gpus_per_node)
    // so the peer-access loop below can skip the self-device. Using the
    // within-comm rank (rather than the physical cuda_device_id) keeps this
    // invariant when multiple EP comms colocate on one physical node (e.g.
    // DP × EP mesh where ranks 4..7 form a second EP group on the same box).
    if (ep_group->nNodes > 0) {
        ep_group->gpus_per_node = ep_group->nRanks / ep_group->nNodes;
        ep_group->rank_in_node = ep_group->rank % ep_group->gpus_per_node;
        ep_group->node_id = ep_group->rank / ep_group->gpus_per_node;
    }
    ep_group->lsa_team_size = lsa_team.nRanks;
    ep_group->lsa_rank = lsa_team.rank;
    if (ht_mode) {
        // HT uses rail-domain decomposition.
        ep_group->rdma_team_size = rail_team.nRanks;
        ep_group->rdma_rank = rail_team.rank;
    } else {
        // Preserve legacy semantics.
        // TODO: are we using this in LL?
        ep_group->rdma_team_size = ep_group->nMaxRanks;
        ep_group->rdma_rank = ep_group->rank;
    }
    if (ht_mode) {
        assert(
            ep_group->rdma_team_size > 0 && ep_group->lsa_team_size > 0 &&
            "ncclEpCreateGroup: invalid HT team cardinalities");
        assert(
            ep_group->rdma_team_size * ep_group->lsa_team_size == ep_group->nMaxRanks &&
            "ncclEpCreateGroup: HT requires rdma_team_size * lsa_team_size == nRanks");
    }

    // HT flow mode: explicit public flow, then env under AUTO, then pull-push
    // within one supported LSA team (push-pull elsewhere).
    //   pull_push (any zero_copy)   -> kPullPush     (NVLink pull dispatch + push combine)
    //   non zero_copy               -> kLocalPermute (FLAT dispatch + permute kernels)
    //   zero_copy, multiple teams   -> kNvlinkDup    (sender duplicates per-expert over NVLink)
    //   zero_copy, single team      -> kLocalDup     (receiver-side fan-out via local_dup)
    // LL groups ignore HT mode overrides and their compatibility checks.
    if (ht_mode) {
        const bool explicit_pull_push = in_config->ht_flow == NCCL_EP_HT_FLOW_PULL_PUSH;
        const bool explicit_push_pull = in_config->ht_flow == NCCL_EP_HT_FLOW_PUSH_PULL;
        const bool env_pull_push = nccl_ep_env_flag_on(ep_group->env.ht_pull_push);
        const bool want_pull_push =
            ht_want_pull_push(in_config, ep_group->env, ep_group->rdma_team_size, ep_group->lsa_team_size);
        const bool want_local_dup = !explicit_pull_push &&
            nccl_ep_env_flag_on(ep_group->env.ht_em_local_dup);
        const bool want_nvlink_dup = !explicit_pull_push &&
            nccl_ep_env_flag_on(ep_group->env.ht_em_nvlink_dup);
        if (nccl_ep_env_verbose(ep_group->env) && explicit_push_pull && env_pull_push) {
            fprintf(stderr, "[nccl_ep] config.ht_flow=PUSH_PULL ignores %s\n",
                    ep_group->env.ht_pull_push.name);
        }
        if (nccl_ep_env_verbose(ep_group->env) && explicit_pull_push &&
            (nccl_ep_env_flag_on(ep_group->env.ht_em_local_dup) ||
             nccl_ep_env_flag_on(ep_group->env.ht_em_nvlink_dup))) {
            fprintf(stderr, "[nccl_ep] config.ht_flow=PULL_PUSH ignores HT EM dup-mode environment overrides\n");
        }
        if (want_local_dup && want_nvlink_dup) {
            fprintf(stderr, "NCCL EP: NCCL_EP_HT_EM_LOCAL_DUP and NCCL_EP_HT_EM_NVLINK_DUP are mutually exclusive\n");
            return ncclInvalidUsage;
        }
        // Under AUTO, preserve the environment conflict check. Explicit public
        // flow selection has higher precedence and ignores conflicting env knobs.
        if (in_config->ht_flow == NCCL_EP_HT_FLOW_AUTO &&
            want_pull_push && (want_local_dup || want_nvlink_dup)) {
            fprintf(stderr, "NCCL EP: NCCL_EP_HT_PULL_PUSH is mutually exclusive with "
                            "NCCL_EP_HT_EM_LOCAL_DUP / NCCL_EP_HT_EM_NVLINK_DUP\n");
            return ncclInvalidUsage;
        }
        if (want_nvlink_dup) {
            ep_group->ht_em_mode = ncclEpGroup::HtEmMode::kNvlinkDup;
        } else if (want_local_dup) {
            ep_group->ht_em_mode = ncclEpGroup::HtEmMode::kLocalDup;
        } else if (want_pull_push) {
            // Pull-push runs with either zero_copy setting; zero_copy only elides
            // the dispatch input staging copy.
            ep_group->ht_em_mode = ncclEpGroup::HtEmMode::kPullPush;
        } else if (in_config->zero_copy == NCCL_EP_ZERO_COPY_ON) {
            ep_group->ht_em_mode =
                (ep_group->rdma_team_size > 1) ? ncclEpGroup::HtEmMode::kNvlinkDup : ncclEpGroup::HtEmMode::kLocalDup;
        } else {
            ep_group->ht_em_mode = ncclEpGroup::HtEmMode::kLocalPermute;
        }
        if (ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush &&
            ep_group->rdma_team_size > 1) {
            fprintf(stderr,
                    "ncclEpCreateGroup: HT pull-push flow is single-LSA-team only; "
                    "rdma_team_size=%d is unsupported\n", ep_group->rdma_team_size);
            return ncclInvalidUsage;
        }
        if (ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush &&
            ep_group->lsa_team_size > kPullMaxLsaRanks) {
            fprintf(stderr, "NCCL EP: pull/push supports at most %d ranks in one LSA team\n", kPullMaxLsaRanks);
            return ncclInvalidUsage;
        }
        if (nccl_ep_env_verbose(ep_group->env)) {
            fprintf(stderr, "[nccl_ep] HT flow resolved to %s\n",
                    ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush ?
                        "pull-push" : "push-pull");
            if (in_config->meta_exchange_policy != NCCL_EP_META_EXCHANGE_AUTO &&
                (ep_group->env.ht_ag_scan_mode.is_set ||
                 ep_group->env.ht_count_unfused.is_set)) {
                fprintf(stderr, "[nccl_ep] explicit meta_exchange_policy ignores %s and %s\n",
                        ep_group->env.ht_ag_scan_mode.name,
                        ep_group->env.ht_count_unfused.name);
            }
        }
        // Unfused head/tail sync is only wired for pull-push paths.
        if (nccl_ep_env_flag_on(ep_group->env.ht_unfused_sync) &&
            ep_group->ht_em_mode != ncclEpGroup::HtEmMode::kPullPush) {
            fprintf(stderr, "NCCL EP: NCCL_EP_HT_UNFUSED_SYNC is only supported with "
                            "NCCL_EP_HT_PULL_PUSH\n");
            return ncclInvalidUsage;
        }
        if (nccl_ep_env_flag_on(ep_group->env.ht_combine_peer_gate)) {
            ep_group->comb_peer_gate = nccl_ep_env_flag_on(ep_group->env.ht_unfused_sync) &&
                                       ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush &&
                                       ep_group->lsa_team_size <= kCombGateMaxRanks;
            if (ep_group->env.ht_combine_peer_gate_timeout_ms.is_set) {
                ep_group->comb_peer_gate_timeout_ns =
                    static_cast<uint64_t>(ep_group->env.ht_combine_peer_gate_timeout_ms.value.ul) * 1000000ULL;
            }
            if (!ep_group->comb_peer_gate && ep_group->rank == 0) {
                fprintf(stderr, "NCCL EP: NCCL_EP_HT_COMBINE_PEER_GATE ignored (needs NCCL_EP_HT_PULL_PUSH=1 "
                                "and NCCL_EP_HT_UNFUSED_SYNC=1)\n");
            }
        }
    }
    // Collective: a gated rank skips the combine head barrier that an ungated peer waits in, and waits on counts
    // that the ungated peer never publishes, so the resolved gate must agree on every rank. Peers address each
    // other's staging by local offsets, so NCCL_EP_HT_PULL_PUSH_SHARE_STAGING must agree too. A joining rank runs
    // no host collectives and must use the setting of the ranks it joins.
    if (ht_mode && !joining) {
        std::vector<uint8_t> all_gates(ep_group->nRanks, 0);
        all_gates[ep_group->rank] = (ep_group->comb_peer_gate ? 1 : 0) |
                                    (nccl_ep_env_flag_on(ep_group->env.ht_pull_push_share_staging) ? 2 : 0);
        ncclAllGatherHost(all_gates.data(), sizeof(uint8_t), ep_group->rank, ep_group->nRanks, comm, stream);
        for (int r = 1; r < ep_group->nRanks; ++r) {
            if (all_gates[r] != all_gates[0]) {
                if (ep_group->rank == 0) {
                    fprintf(stderr, "ncclEpCreateGroup: NCCL_EP_HT_COMBINE_PEER_GATE (bit 0) and "
                                    "NCCL_EP_HT_PULL_PUSH_SHARE_STAGING (bit 1) resolve to %d on rank 0 and %d "
                                    "on rank %d; they must be the same on every rank\n",
                            all_gates[0], all_gates[r], r);
                }
                return reject_group(ncclInvalidUsage);
            }
        }
    }

    ep_group->rdma_buffer = nullptr;

    // ep_workspace backs the dispatch/combine counter region and, only for HT scan paths, the
    // EM preprocessing-scan gscratch. LL never references that scan scratch, so LL groups allocate
    // the counter region only. Count-capable HT groups rebuild the recv tables from a device-side
    // histogram (no scan) and need only the counter region; pull-push needs only its em-permute
    // scan scratch; every other HT group keeps the full scan workspace.
    const size_t counter_region_bytes =
        (static_cast<size_t>(2) * ep_group->nMaxRanks + ep_group->config.num_experts +
         NCCL_EP_COMBINE_SYNC_COUNT) *
        sizeof(int);
    // Use the same hypothetical expert-major probe for group-level workspace sizing.
    // A true result means a future expert-major handle can use push-count and this
    // group does not need the global scan scratch; per-handle activation still uses
    // the actual layout.
    const bool ht_count_only =
        ht_mode && dispatch_push_count_capable(ep_group, NCCL_EP_LAYOUT_EXPERT_MAJOR);
    // The LL flat placement state follows the counters.
    const size_t flat_state_offset = nccl_ep::align<size_t>(counter_region_bytes, sizeof(uint64_t));
    const size_t flat_state_bytes = static_cast<size_t>(ll::ll_flat_state_ints(ep_group->nMaxRanks)) * sizeof(int);
    const bool cache_cft_rows = low_latency_mode &&
        ll::ll_cft_combine_rank_count_supported(ep_group->nMaxRanks) &&
        nccl_ep_env_flag_on(ep_group->env.ll_cft) &&
        ll::ll_combine_can_select_cft(resolve_combine_enforced_kernel(ep_group->env),
                                    ep_group->config.max_token_bytes);
    const size_t cache_offset = nccl_ep::align<size_t>(flat_state_offset + flat_state_bytes, 16);
    // Row cache of the CFT combine, two copies: [2] identities, then [2][nMaxRanks] row counts. The kernels index
    // a copy by rank and find copy 1 behind copy 0.
    const size_t cache_bytes = cache_cft_rows
        ? 2 * sizeof(ll::cft_return_rows_state_t) + 2 * static_cast<size_t>(ep_group->nMaxRanks) * sizeof(int) : 0;
    size_t workspace_bytes = static_cast<size_t>(NUM_WORKSPACE_BYTES);
    if (low_latency_mode || ht_count_only) {
        workspace_bytes = nccl_ep::align<size_t>(cache_offset + cache_bytes, 256);
    } else if (ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush) {
        // Pull-push only runs the fused em-permute scan: size to its scratch, or the counter
        // region if larger.
        workspace_bytes = std::max(
            (counter_region_bytes + 255) & ~size_t(255),
            nccl_ep::ht::get_em_scan_gscratch_size(
                ep_group->lsa_team_size, ep_group->num_local_experts,
                static_cast<int>(ep_group->preprocess_num_sms), /*is_local_permute=*/true));
    }
    const size_t vote_offset = (workspace_bytes + alignof(uint64_t) - 1) & ~(alignof(uint64_t) - 1);
    const size_t alloc_bytes = low_latency_mode ? vote_offset + kDevPrepareVoteWords * sizeof(uint64_t) : workspace_bytes;
    CUDA_CHECK(ep_group->alloc.alloc_fn(&ep_group->ep_workspace, alloc_bytes, ep_group->alloc.context));
    CUDA_CHECK(cudaMemsetAsync(ep_group->ep_workspace, 0, workspace_bytes, stream));
    if (low_latency_mode) {
        ep_group->dev_prepare_vote = reinterpret_cast<uint64_t*>(
            static_cast<uint8_t*>(ep_group->ep_workspace) + vote_offset);
    }

    // Initialize dedicated LL counter regions
    if (low_latency_mode) {
        const int numRanks = ep_group->nMaxRanks;
        const int numExperts = ep_group->config.num_experts;
        int* base = static_cast<int*>(ep_group->ep_workspace);
        ep_group->ws_dispatch_rankSentCnt = base;
        ep_group->ws_dispatch_rankArrivedCnt = ep_group->ws_dispatch_rankSentCnt + numRanks;
        ep_group->ws_dispatch_rankDone = ep_group->ws_dispatch_rankArrivedCnt + numRanks;
        ep_group->ws_combine_sync = ep_group->ws_dispatch_rankDone + numExperts;
        const size_t total_ints =
            static_cast<size_t>(2) * numRanks + numExperts + NCCL_EP_COMBINE_SYNC_COUNT;
        EP_HOST_ASSERT(total_ints * sizeof(int) <= workspace_bytes);
        ep_group->ws_dispatch_flat =
            reinterpret_cast<int*>(static_cast<char*>(ep_group->ep_workspace) + flat_state_offset);
        EP_HOST_ASSERT(flat_state_offset + flat_state_bytes <= workspace_bytes);
    }

    if (cache_cft_rows) {
        ep_group->ll_cft_return_rows_state = reinterpret_cast<ll::cft_return_rows_state_t*>(
            static_cast<char*>(ep_group->ep_workspace) + cache_offset);
        ep_group->ll_cft_return_rows = reinterpret_cast<int*>(ep_group->ll_cft_return_rows_state + 2);
    }

    // LL create has rejected a failed read and a missing Device API on every rank, after the
    // first gather. This is the local check of HT and join.
    if (props_result == ncclSuccess && !props.deviceApiSupport) {
        fprintf(stderr, "Error: NCCL EP requires NCCL Device API support, but Device API is not supported\n");
        return ncclInvalidUsage;
    }

    // Initialize HT intra-LSA buffers (windows, completion flags, etc.)
    if (ht_mode) {
        init_ht_chunks(ep_group);

        NCCL_CHECK_RESULT(init_ht_intranode(ep_group, in_config, stream));
        NCCL_CHECK_RESULT(init_ht_internode(ep_group, in_config, stream));

        // kPullPush replaces the routing bitmap with the order-preserving uint16 topk
        // map (the scan consumes global_topk_idx instead), so only one of the two is
        // ever allocated per group.
        if (ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush) {
            // Group-scoped; sized by the MAX_NUM_TOPK cap so it is handle-independent
            // (runtime row stride is the handle's num_topk <= MAX_NUM_TOPK).
            const size_t topk_idx_bytes = static_cast<size_t>(ep_group->nRanks) *
                                        ep_group->config.max_dispatch_tokens_per_rank *
                                        MAX_NUM_TOPK * sizeof(uint16_t);
            CUDA_CHECK(ep_group->alloc.alloc_fn(
                reinterpret_cast<void**>(&ep_group->ht_buffers.global_topk_idx),
                topk_idx_bytes,
                ep_group->alloc.context));
        } else {
            // Group-scoped routing bitmap shared by all handles on this group.
            // Per-token row is byte-padded per LSA-team: each team gets its own
            // ceil(experts_per_lsa_team/8)-byte block (== ceil(num_experts/8) for one team).
            const int rm_experts_per_lsa_team = ep_group->lsa_team_size * ep_group->num_local_experts;
            const size_t rm_row_bytes = static_cast<size_t>((rm_experts_per_lsa_team + 7) / 8)
                                      * ep_group->rdma_team_size;
            const size_t routing_bytes = static_cast<size_t>(ep_group->nRanks) *
                                         ep_group->config.max_dispatch_tokens_per_rank *
                                         rm_row_bytes;
            CUDA_CHECK(ep_group->alloc.alloc_fn(
                reinterpret_cast<void**>(&ep_group->ht_buffers.global_routing_map),
                routing_bytes,
                ep_group->alloc.context));
            ep_group->ht_buffers.global_routing_map_size = routing_bytes;
            // No init memset: AllGather in preprocessing overwrites every byte the kernel reads.
        }
    }

    if (low_latency_mode) {
        ep_group->num_nccl_comms = 0; // no split comms created

        // Cleaning up any pending CUDA error
        CUDA_CHECK(cudaGetLastError());

        // The devComm depends only on group-level parameters (num_experts, nMaxRanks),
        // not on the per-handle layout/num_topk, so it is created at group time.
        ep_group->num_dispatch_signals = ep_group->num_local_experts * ep_group->nMaxRanks;
        int num_total_signals = ep_group->num_dispatch_signals;
        ep_group->clean_barrier_signal_base = 2 * num_total_signals;

        const ncclResult_t hier_result = configure_ll_hier(ep_group, stream);
        if (hier_result != ncclSuccess) {
          return reject_group(hier_result);
        }

        // Without hierarchy (zero CTAs), universal LL needs one context per local expert, up to its limit.
        if (in_config->num_qp_per_rank == NCCL_EP_AUTO && ep_group->ll_hier.numLogicalCtas == 0) {
            ep_group->config.num_qp_per_rank = MAX_LL_GIN_CTX_PER_COMM;
            ep_group->ll_gin_contexts_restricted =
                ll::llGinContextsRestricted(ep_group->config.num_qp_per_rank, autoGinContexts);
        }

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ep_group->ll_epoch_state), sizeof(nccl_ep::LowLatencyEpochState)));
        CUDA_CHECK(cudaMemset(ep_group->ll_epoch_state, 0, sizeof(nccl_ep::LowLatencyEpochState)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ep_group->ll_lamport_state), sizeof(nccl_ep::LamportEpochState)));
        CUDA_CHECK(cudaMemset(ep_group->ll_lamport_state, 0, sizeof(nccl_ep::LamportEpochState)));

        // Agree on the LL wire-layout inputs and CFT before the devComm, endpoint
        // setup and window registration, which require the same decision on every rank.
        bool want_ll_cft = false;
        // Join skips the vote, so it rejects CFT alone; create's vote rejects CFT with enable_mask.
        if (joining && nccl_ep_env_flag_on(ep_group->env.ll_cft)) {
            fprintf(stderr, "ncclEpGroupJoin: elasticity mode does not support %s\n", ep_group->env.ll_cft.name);
            return reject_group(ncclInvalidUsage);
        }
        unsigned int combine_topk_bound = 0;
        if (ll::ll_cft_combine_rank_count_supported(ep_group->nMaxRanks) &&
            ll::ll_combine_can_select_cft(
                resolve_combine_enforced_kernel(ep_group->env), ep_group->config.max_token_bytes)) {
            combine_topk_bound = ep_group->config.num_topk > 0
                ? std::min(ep_group->config.num_topk, static_cast<unsigned int>(MAX_NUM_TOPK))
                : MAX_NUM_TOPK;
        }
        // cft_auto picks each call's arrival protocol with this threshold, so the vote below includes it.
        const bool cft_auto = resolve_combine_enforced_kernel(ep_group->env) == ll::LlCombineKernel::kCftAuto;
        ep_group->ll_cft_ready_threshold = ep_group->env.combine_cft_ready_threshold.is_set
            ? static_cast<int>(ep_group->env.combine_cft_ready_threshold.value.ul)
            : ll::kLlCftAutoReadyThresholdDefault;
        if (ep_group->env.combine_cft_ready_threshold.is_set && !cft_auto) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                fprintf(stderr, "NCCL EP WARN: %s is ignored unless %s=cft_auto\n",
                        ep_group->env.combine_cft_ready_threshold.name, ep_group->env.combine_lsa.name);
            }
        }
        if (!joining) {
            // num_attn_ranks changes rank roles and the symmetric signaling
            // layout. Include it in the existing vote so mismatches fail
            // collectively before any rank enters the selected protocol.
            // Include each rank's floors so debug overrides also produce the
            // same collective verdict on every rank.
            // The record is exchanged as raw bytes and has no version: every rank
            // must run the same libnccl_ep build (see the compatibility rules in README.md).
            struct LlGroupVote {
                uint32_t num_attn_ranks;
                uint8_t want_cft;
                uint8_t enable_mask;
                uint8_t zero_copy;
                uint8_t combine_lsa_mode; // 0 = unset, otherwise 1 + the NCCL_EP_COMBINE_LSA choice
                uint32_t cft_ready_threshold; // cft_auto: the resolved threshold; 0 for every other policy
                uint32_t cft_topk_bound;  // resolved group top-k bound; sizes the CFT header area of every source
                uint32_t cft_combine_topk_bound;
                uint32_t max_token_bytes;
                uint32_t max_dispatch_tokens_per_rank;
                uint32_t num_experts;
                // With CFT: values that choose the dispatch kernel and wire form of every rank.
                uint8_t cft_lamport_hdr;         // LlCftDispatchSettings::lamportHdr
                uint32_t cft_counted_max_tokens; // LlCftDispatchSettings::countedMaxTokens
                uint8_t cft_lsa;                 // LlCftDispatchSettings::lsa, unless NCCL_EP_DISPATCH_LSA=universal
                int64_t cft_counted_max_bytes;   // ll_lsa_cft_compact_volume_bound
                uint32_t device_sm_count;        // sizes the Lamport grid rule (ll_lsa_cft_lamport_recv_ctas_bound)
                ncclEpCftPlatformFacts facts;
                ncclEpCftPlatformFloors floors;
            };
            std::vector<LlGroupVote> vote(ep_group->nRanks, LlGroupVote{});
            vote[ep_group->rank].num_attn_ranks = ep_group->config.num_attn_ranks;
            vote[ep_group->rank].want_cft = nccl_ep_env_flag_on(ep_group->env.ll_cft) ? 1 : 0;
            vote[ep_group->rank].enable_mask = ep_group->config.enable_mask ? 1 : 0;
            vote[ep_group->rank].zero_copy = ep_group->config.zero_copy == NCCL_EP_ZERO_COPY_ON;
            vote[ep_group->rank].combine_lsa_mode =
                ep_group->env.combine_lsa.is_set ? static_cast<uint8_t>(ep_group->env.combine_lsa.value.ul + 1) : 0;
            vote[ep_group->rank].cft_ready_threshold =
                cft_auto ? static_cast<uint32_t>(ep_group->ll_cft_ready_threshold) : 0;
            vote[ep_group->rank].cft_topk_bound =
                static_cast<uint32_t>(nccl_ep::ll::cft_group_topk_bound(static_cast<int>(ep_group->config.num_topk)));
            vote[ep_group->rank].cft_combine_topk_bound = combine_topk_bound;
            vote[ep_group->rank].max_token_bytes = ep_group->config.max_token_bytes;
            vote[ep_group->rank].max_dispatch_tokens_per_rank = ep_group->config.max_dispatch_tokens_per_rank;
            vote[ep_group->rank].num_experts = ep_group->config.num_experts;
            {
                const nccl_ep::ll::LlCftDispatchSettings cft_settings = resolve_ll_cft_dispatch_settings(ep_group->env);
                vote[ep_group->rank].cft_lamport_hdr = cft_settings.lamportHdr ? 1 : 0;
                vote[ep_group->rank].cft_counted_max_tokens = static_cast<uint32_t>(cft_settings.countedMaxTokens);
                vote[ep_group->rank].cft_lsa = cft_settings.lsa &&
                    resolve_dispatch_lsa_mode(ep_group->env) != ll::NcclEpDispatchLsaMode::kUniversal ? 1 : 0;
                vote[ep_group->rank].cft_counted_max_bytes = nccl_ep::ll::ll_lsa_cft_compact_volume_bound(
                    ep_group->nMaxRanks, cft_settings.countedMaxBytes);
            }
            vote[ep_group->rank].device_sm_count = ep_group->device_sm_count;
            vote[ep_group->rank].facts = cft_facts;
            vote[ep_group->rank].floors = cft_floors;
            ncclAllGatherHost(vote.data(), sizeof(LlGroupVote), ep_group->rank, ep_group->nRanks, comm, stream);
            for (int r = 1; r < ep_group->nRanks; ++r) {
                if (vote[r].num_attn_ranks != vote[0].num_attn_ranks) {
                    fprintf(stderr,
                            "NCCL EP: num_attn_ranks must be identical on every rank "
                            "(rank 0 = %u, rank %d = %u); it selects AFD rank roles and "
                            "the LL signaling layout\n",
                            vote[0].num_attn_ranks, r, vote[r].num_attn_ranks);
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[r].combine_lsa_mode != vote[0].combine_lsa_mode) {
                    const auto mode_name = [](uint8_t mode) {
                        return mode == 0 ? "unset" : ncclEpEnvConfig::combine_lsa_modes[mode - 1];
                    };
                    fprintf(stderr,
                            "NCCL EP: %s must be set identically on every rank "
                            "(rank 0 = %s, rank %d = %s); it selects the combine wire protocol (and, for lamport, "
                            "makes handle creation collective), so a mixed setting desynchronises or hangs the "
                            "ranks\n",
                            ep_group->env.combine_lsa.name, mode_name(vote[0].combine_lsa_mode), r,
                            mode_name(vote[r].combine_lsa_mode));
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[r].cft_ready_threshold != vote[0].cft_ready_threshold) {
                    fprintf(stderr,
                            "NCCL EP: %s must be identical on every rank with %s=cft_auto "
                            "(rank 0 = %u, rank %d = %u); it selects the combine arrival protocol\n",
                            ep_group->env.combine_cft_ready_threshold.name, ep_group->env.combine_lsa.name,
                            vote[0].cft_ready_threshold, r, vote[r].cft_ready_threshold);
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[r].want_cft != vote[0].want_cft) {
                    fprintf(stderr,
                            "NCCL EP: %s must be set identically on every rank "
                            "(rank 0 = %s, rank %d = %s); it selects the LL dispatch wire "
                            "protocol, so a mixed setting desynchronises senders and receivers\n",
                            ep_group->env.ll_cft.name,
                            vote[0].want_cft ? "on" : "off", r, vote[r].want_cft ? "on" : "off");
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[0].want_cft && vote[r].zero_copy != vote[0].zero_copy) {
                    fprintf(stderr, "NCCL EP: CFT requires zero_copy=ON on all ranks or none\n");
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[0].want_cft &&
                    (vote[r].max_token_bytes != vote[0].max_token_bytes ||
                     vote[r].max_dispatch_tokens_per_rank != vote[0].max_dispatch_tokens_per_rank ||
                     vote[r].num_experts != vote[0].num_experts)) {
                    fprintf(stderr,
                            "NCCL EP: inconsistent CFT buffer layout: rank 0 row bytes/capacity/experts = %u/%u/%u, "
                            "rank %d = %u/%u/%u; all ranks must use the same receive layout\n",
                            vote[0].max_token_bytes, vote[0].max_dispatch_tokens_per_rank, vote[0].num_experts, r,
                            vote[r].max_token_bytes, vote[r].max_dispatch_tokens_per_rank, vote[r].num_experts);
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[0].want_cft &&
                    (vote[r].cft_topk_bound != vote[0].cft_topk_bound ||
                     vote[r].cft_combine_topk_bound != vote[0].cft_combine_topk_bound)) {
                    fprintf(stderr,
                            "NCCL EP: inconsistent CFT top-k bounds: rank 0 dispatch/combine = %u/%u, "
                            "rank %d = %u/%u; all ranks must use the same receive layout\n",
                            vote[0].cft_topk_bound, vote[0].cft_combine_topk_bound, r,
                            vote[r].cft_topk_bound, vote[r].cft_combine_topk_bound);
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[0].want_cft && vote[r].cft_lamport_hdr != vote[0].cft_lamport_hdr) {
                    fprintf(stderr,
                            "NCCL EP: %s must be set identically on every rank (rank 0 = %s, rank %d = %s); it "
                            "selects the LL dispatch kernel and the form of the expert ids on the wire\n",
                            ep_group->env.ll_cft_lamport_hdr.name, vote[0].cft_lamport_hdr ? "on" : "off", r,
                            vote[r].cft_lamport_hdr ? "on" : "off");
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[0].want_cft && vote[r].cft_counted_max_tokens != vote[0].cft_counted_max_tokens) {
                    fprintf(stderr,
                            "NCCL EP: %s must be set identically on every rank (rank 0 = %u, rank %d = %u); it "
                            "selects the LL dispatch kernel of every rank\n",
                            ep_group->env.ll_cft_counted_max_tokens.name, vote[0].cft_counted_max_tokens, r,
                            vote[r].cft_counted_max_tokens);
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[0].want_cft && vote[r].cft_counted_max_bytes != vote[0].cft_counted_max_bytes) {
                    fprintf(stderr,
                            "NCCL EP: %s must be set identically on every rank (rank 0 = %lld bytes, rank %d = %lld "
                            "bytes, 0 for no bound); it selects the LL dispatch kernel of every rank\n",
                            ep_group->env.ll_cft_counted_max_mb.name,
                            static_cast<long long>(vote[0].cft_counted_max_bytes), r,
                            static_cast<long long>(vote[r].cft_counted_max_bytes));
                    return reject_group(ncclInvalidUsage);
                }
                if (vote[0].want_cft && vote[r].cft_lsa != vote[0].cft_lsa) {
                    fprintf(stderr,
                            "NCCL EP: %s and %s must select the same LL CFT dispatch kernel on every rank (rank 0 = "
                            "%s, rank %d = %s); it selects the wire protocol of every rank\n",
                            ep_group->env.ll_cft_lsa.name, ep_group->env.dispatch_lsa.name,
                            vote[0].cft_lsa ? "LSA-CFT" : "general", r, vote[r].cft_lsa ? "LSA-CFT" : "general");
                    return reject_group(ncclInvalidUsage);
                }
                // Lamport headers (zero-copy only): the SM count decides whether a handle's grid fits the device.
                if (vote[0].want_cft && vote[0].zero_copy && vote[0].cft_lamport_hdr &&
                    vote[r].device_sm_count != vote[0].device_sm_count) {
                    fprintf(stderr,
                            "NCCL EP: with %s on, every rank must run on a GPU with the same SM count (rank 0 = %u, "
                            "rank %d = %u); it selects the LL dispatch kernel and the form of the expert ids on "
                            "the wire. Set %s=0 on every rank for a group of different GPU models\n",
                            ep_group->env.ll_cft_lamport_hdr.name, vote[0].device_sm_count, r,
                            vote[r].device_sm_count, ep_group->env.ll_cft_lamport_hdr.name);
                    return reject_group(ncclInvalidUsage);
                }
            }
            if (ll::ll_combine_requests_cft(resolve_combine_enforced_kernel(ep_group->env)) &&
                !vote[0].want_cft) {
                fprintf(stderr, "NCCL EP: CFT combine requires NCCL_EP_LL_CFT=1 on every rank\n");
                return reject_group(ncclInvalidUsage);
            }
            // All ranks judge the same facts before creating any endpoints.
            if (vote[0].want_cft) {
                if (ep_group->num_attn_ranks > 0) {
                    fprintf(stderr,
                            "NCCL EP: AFD currently supports the universal LL store/RDMA path only; "
                            "unset %s on every rank.\n",
                            ep_group->env.ll_cft.name);
                    return reject_group(ncclInvalidUsage);
                }
                if (props.nLsaTeams != 1) {
                    fprintf(stderr,
                            "NCCL EP: %s requires all ranks in one NCCL LSA team for P2P token-count "
                            "publication, but this group has %d LSA teams. Unset %s on every rank "
                            "to use the store path.\n",
                            ep_group->env.ll_cft.name, props.nLsaTeams, ep_group->env.ll_cft.name);
                    return reject_group(ncclInvalidUsage);
                }
                std::string unsupported;
                int32_t group_support_level = INT32_MAX;
                // Consecutive ranks with the same reasons share one entry: NCCL's verdict
                // covers the communicator, so every rank can carry the same clause.
                std::string run_reasons;
                int run_first = -1;
                int run_last = -1;
                const auto end_run = [&]() {
                    if (run_first < 0) return;
                    if (!unsupported.empty()) unsupported += "; ";
                    unsupported += run_first == run_last
                        ? "rank " + std::to_string(run_first)
                        : "ranks " + std::to_string(run_first) + "-" + std::to_string(run_last);
                    unsupported += ": " + run_reasons;
                    run_first = -1;
                };
                for (int r = 0; r < ep_group->nRanks; ++r) {
                    const ncclEpCftPlatformVerdict v = nccl_ep_cft_platform_judge(vote[r].facts, vote[r].floors);
                    group_support_level = std::min(group_support_level, v.support_level);
                    if (v.failed == 0) {
                        end_run();
                        continue;
                    }
                    std::string reasons = nccl_ep_cft_platform_reasons(vote[r].facts, v, vote[r].floors);
                    if (run_first >= 0 && reasons == run_reasons) {
                        run_last = r;
                        continue;
                    }
                    end_run();
                    run_first = run_last = r;
                    run_reasons = std::move(reasons);
                }
                end_run();
                if (!unsupported.empty()) {
                    fprintf(stderr,
                            "NCCL EP: %s was requested but the platform does not support counted fabric "
                            "transport: %s. %s is strict — it selects the LL dispatch WIRE PROTOCOL, so "
                            "group creation fails on every rank instead of falling back to the store path. "
                            "Unset %s to use the store path everywhere. (CFT needs Blackwell or later, CUDA "
                            "13.3 or later at build and run time, driver 610.43.02 or later and a running "
                            "Fabric Manager.)\n",
                            ep_group->env.ll_cft.name, unsupported.c_str(), ep_group->env.ll_cft.name,
                            ep_group->env.ll_cft.name);
                    return reject_group(ncclInvalidUsage);
                }
                if (nccl_ep_env_flag_on(ep_group->env.debug)) {
                    fprintf(stderr,
                            "[nccl_ep][ll_cft] rank %d: platform supported on every rank; group CFT support "
                            "level %d (min over ranks, NCCL gpuCftSupport semantics)\n",
                            ep_group->rank, group_support_level);
                }
            }
            // Masking cannot quiesce CFT buffers or restore parity on
            // re-admission. Reject the combination collectively.
            if (vote[0].want_cft) {
                std::string masked_ranks;
                for (int r = 0; r < ep_group->nRanks; ++r) {
                    if (vote[r].enable_mask) {
                        if (!masked_ranks.empty()) masked_ranks += ", ";
                        masked_ranks += std::to_string(r);
                    }
                }
                if (!masked_ranks.empty()) {
                    fprintf(stderr,
                            "NCCL EP: %s is mutually exclusive with the fault-tolerance "
                            "(masking) feature, but enable_mask=1 was requested by rank(s) %s. "
                            "ncclEpMaskClean's barriers skip masked peers, so they cannot make a "
                            "CFT recv buffer quiescent before zeroing it, and the fabric ISA "
                            "offers no drain; the result would be silently stale data. Set "
                            "enable_mask=0 or unset %s on every rank.\n",
                            ep_group->env.ll_cft.name, masked_ranks.c_str(), ep_group->env.ll_cft.name);
                    return reject_group(ncclInvalidUsage);
                }
            }
            want_ll_cft = (vote[0].want_cft != 0);
        }


        if (ep_group->config.enable_mask) {
            // Allocate the cross-rank sync buffer used by clean_low_latency_buffer.
            // Its size depends only on nMaxRanks (a group-level constant), so it is
            // sized and allocated here once, in its own registered NCCL window.
            // Keeping it out of rdma_buffer means lazy/grow reallocation of
            // rdma_buffer doesn't have to touch it, and ncclEpMaskClean can run
            // even before any LL handle has been created.
            ep_group->sync_buffer_bytes = ((static_cast<size_t>(ep_group->nMaxRanks) * sizeof(int) + 127) / 128) * 128;
            NCCL_CHECK_RESULT(ncclMemAlloc(&ep_group->sync_buffer, ep_group->sync_buffer_bytes));
            CUDA_CHECK(cudaMemset(ep_group->sync_buffer, 0, ep_group->sync_buffer_bytes));
        }

        // If the user passed an explicit rdma_buffer_size (anything other than
        // NCCL_EP_AUTO), honor it verbatim now. ll_init_handle will then only
        // verify the requested layout fits; growth is not performed. With
        // NCCL_EP_AUTO, allocation is deferred until ll_init_handle so it can
        // size the buffer with the actual (layout, num_topk).
        if (ep_group->config.rdma_buffer_size != NCCL_EP_AUTO) {
            const ncclResult_t user_buffer_res = ll_init_user_buffer(ep_group);
            if (user_buffer_res != ncclSuccess) {
                return reject_group(user_buffer_res);
            }
        }

        const ncclResult_t alloc_res = ll_alloc_dev_comm_host(ep_group, ep_group->comm);
        if (alloc_res != ncclSuccess) {
            return reject_group(alloc_res);
        }
        LlCommBinding binding;
        const ncclResult_t bind_res = ll_bind_comm(ep_group, ep_group->comm, &binding, want_ll_cft);
        if (bind_res != ncclSuccess) {
            return reject_group(bind_res);
        }
        if (ep_group->ll_hier.numLogicalCtas != 0) {
            const int requested = ep_group->config.num_qp_per_rank;
            const int received = binding.dev_comm_host->ginContextCount;
            const bool exceedsBudget = in_config->num_qp_per_rank != NCCL_EP_AUTO && received > requested;
            if (received < MAX_NCCL_GIN_CTX_PER_COMM || exceedsBudget) {
                fprintf(stderr, "NCCL EP: LL requires at least %d contexts within the configured budget; "
                                "requested %d, received %d\n",
                        MAX_NCCL_GIN_CTX_PER_COMM, requested, received);
                ll_release_binding(&binding);
                return reject_group(ncclInvalidUsage);
            }
            if (ep_group->rank == 0) {
                fprintf(stderr, "[hier routing] FULL target-first; shared LL device communicator\n");
                fprintf(stderr, "[hier GIN] backend=%u context-stride=%d contexts=%d requested=%d signal-base=%u\n",
                        unsigned(binding.dev_comm_host->ginNetDeviceTypes[0]), binding.dev_comm_host->ginContextStride,
                        received, requested, ep_group->ll_hier.signalBase);
            }
        }
        const ncclResult_t install_res = ll_install_binding(ep_group, &binding, stream);
        if (install_res != ncclSuccess) {
            ll_release_binding(&binding);
            return reject_group(install_res);
        }

        // Setup succeeds or returns an error collectively. Return setup
        // failures to the caller rather than using an aborting check macro.
        if (want_ll_cft) {
            // Use the same voted device budget as launch admission and retain the group's maximum header width.
            const nccl_ep::ll::LlCftDispatchSettings cft_settings = resolve_ll_cft_dispatch_settings(ep_group->env);
            const bool lamport_area = cft_settings.lamportHdr && ep_group->config.zero_copy == NCCL_EP_ZERO_COPY_ON;
            ep_group->ll_cft_buffers.lamport_hdr_rows = lamport_area
                ? ll::ll_lsa_cft_lamport_hdr_rows(
                      ep_group->config.max_dispatch_tokens_per_rank, cft_settings.countedMaxTokens, ep_group->nMaxRanks,
                      static_cast<int>(ep_group->device_sm_count) * ll::kLlCftLamportBlocksPerSm)
                : 0;
            ep_group->ll_cft_buffers.lamport_hdr_row_bytes = static_cast<size_t>(
                nccl_ep::ll::ll_lsa_cft_counted_wire_header_bytes(std::min(
                    nccl_ep::ll::cft_group_topk_bound(static_cast<int>(ep_group->config.num_topk)),
                    nccl_ep::ll::kLlLsaCftCompactMaxTopk)));
            const ncclResult_t cft_res = nccl_ep_cft_init(
                &ep_group->ll_cft_buffers,
                comm,
                ep_group->rank,
                ep_group->nMaxRanks,
                ep_group->cuda_device_id,
                ep_group->num_local_experts,
                static_cast<int>(ep_group->config.num_topk),
                ep_group->config.max_dispatch_tokens_per_rank,
                ep_group->config.max_token_bytes,
                ep_group->config.zero_copy == NCCL_EP_ZERO_COPY_ON,
                static_cast<int>(combine_topk_bound),
                ep_group->env.ll_cft.name,
                nccl_ep_env_flag_on(ep_group->env.debug),
                stream);
            if (cft_res != ncclSuccess) return reject_group(cft_res);
        }
    }

    // Release finite CFT endpoint resources if the remaining CUDA setup throws.
    try {
        if (ep_group->ll_cft_buffers.combine_slot_capacity != 0) {
            const auto& lb = ep_group->ll_cft_buffers;
            nccl_ep::LowLatencyEpochState state{};
            state.cft_credit_window = lb.recv_win;
            // An unused cache line in each existing 256-byte completion slot.
            state.cft_credit_offset = lb.combine_completion_counter_off + 128;
            state.cft_credits = reinterpret_cast<const uint64_t*>(
                static_cast<const uint8_t*>(lb.recv_base) + state.cft_credit_offset);
            state.cft_rank = ep_group->rank;
            state.cft_ranks = ep_group->nRanks;
            CUDA_CHECK(cudaMemcpy(ep_group->ll_epoch_state, &state, sizeof(state), cudaMemcpyHostToDevice));
        }
        // Allocate mask buffer and async error flag for active-mask support
        if (ep_group->config.enable_mask && ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
            size_t mask_bytes = ep_group->nMaxRanks * sizeof(int);
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ep_group->mask_buffer), mask_bytes));
            // 1 = active, 0 = masked/failed
            std::vector<int> all_active(ep_group->nMaxRanks, 0);
            if (joining) {
                all_active[ep_group->rank] = 1;
            } else {
                std::fill_n(all_active.begin(), ep_group->nRanks, 1);
            }
            CUDA_CHECK(
                cudaMemcpyAsync(ep_group->mask_buffer, all_active.data(), mask_bytes, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(
                cudaHostAlloc(reinterpret_cast<void**>(&ep_group->async_error_flag), sizeof(int), cudaHostAllocMapped));
            *ep_group->async_error_flag = 0;
        }
        // Loads the commit and leave barrier kernel here, so that its JIT compile is not part of the switch.
        if (ep_group->config.elasticity_mode == NCCL_EP_ELASTICITY_ON) {
            CUDA_CHECK(cudaHostAlloc(
                reinterpret_cast<void**>(&ep_group->comm_barrier_timed_out), sizeof(int), cudaHostAllocMapped));
            *ep_group->comm_barrier_timed_out = 0;
            const nccl_ep::ll::comm_barrier_kernel_args_t args{nullptr, false, 0, ep_group->comm_barrier_timed_out};
            const ncclResult_t loaded = nccl_ep::ll::call_comm_barrier(args, stream);
            if (loaded != ncclSuccess) return reject_group(loaded);
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (low_latency_mode) {
            ep_group->dev_prepare_stream = stream;
        } else {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    } catch (...) {
        nccl_ep_cft_destroy(&ep_group->ll_cft_buffers, ep_group->cuda_device_id);
        throw;
    }
    return ncclSuccess;
}

ncclResult_t ncclEpCreateGroup(ncclEpGroup_t* out_ep_group, ncclComm_t comm, const ncclEpGroupConfig_t* in_config) {
    return epCreateGroup(out_ep_group, comm, in_config, false);
}

ncclResult_t ncclEpGroupJoin(
    ncclEpGroup_t* out_ep_group,
    ncclComm_t comm,
    const ncclEpGroupConfig_t* in_config) {
    if (out_ep_group == nullptr) return ncclInvalidArgument;
    *out_ep_group = nullptr;

    ncclResult_t result = ncclInternalError;
    try {
        result = epCreateGroup(out_ep_group, comm, in_config, true);
    } catch (...) {
        result = ncclInternalError;
    }
    // No peer has a group on the joiner's comm yet, so a failed join tears down without the barrier.
    if (result != ncclSuccess && *out_ep_group != nullptr) {
        (*out_ep_group)->ll_left = true;
        try {
            ncclEpGroupDestroy(*out_ep_group);
        } catch (...) {
        }
        *out_ep_group = nullptr;
    }
    return result;
}

static ncclResult_t destroyGroupResources(ncclEpGroup_t ep_group) {
    CUDA_CHECK(cudaDeviceSynchronize());
    if (ep_group->dev_prepare_stream != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(ep_group->dev_prepare_stream));
        ep_group->dev_prepare_stream = nullptr;
    }

    // Clean up HT intra-LSA resources
    if (ep_group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && ep_group->ht_buffers.initialized) {
        destroy_ht_intranode(ep_group);
    }
    // Clean up HT cross-LSA-team resources (GIN deregistration must happen before ncclCommDestroy)
    if (ep_group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && ep_group->ht_buffers.internode_initialized) {
        destroy_ht_internode(ep_group);
    }
    // Clean up mask buffer and async error flag
    if (ep_group->mask_buffer != nullptr) {
        CUDA_CHECK(cudaFree(ep_group->mask_buffer));
        ep_group->mask_buffer = nullptr;
    }
    if (ep_group->async_error_flag != nullptr) {
        CUDA_CHECK(cudaFreeHost(ep_group->async_error_flag));
        ep_group->async_error_flag = nullptr;
    }
    if (ep_group->comm_barrier_timed_out != nullptr) {
        CUDA_CHECK(cudaFreeHost(ep_group->comm_barrier_timed_out));
        ep_group->comm_barrier_timed_out = nullptr;
    }

    // Clean up workspace memory
    if (ep_group->ep_workspace != nullptr) {
        CUDA_CHECK(ep_group->alloc.free_fn(ep_group->ep_workspace, ep_group->alloc.context));
        ep_group->ep_workspace = nullptr;
    }
    if (ep_group->ht_buffers.global_routing_map != nullptr) {
        CUDA_CHECK(ep_group->alloc.free_fn(ep_group->ht_buffers.global_routing_map, ep_group->alloc.context));
        ep_group->ht_buffers.global_routing_map = nullptr;
    }
    if (ep_group->ht_buffers.scan_scratch.token_rank_mask != nullptr) {
        CUDA_CHECK(ep_group->alloc.free_fn(
            ep_group->ht_buffers.scan_scratch.token_rank_mask, ep_group->alloc.context));
        ep_group->ht_buffers.scan_scratch.token_rank_mask = nullptr;
        ep_group->ht_buffers.scan_scratch.token_rank_mask_size = 0;
    }
    if (ep_group->ht_buffers.scan_scratch.preprocessing_scan_tmp != nullptr) {
        CUDA_CHECK(ep_group->alloc.free_fn(
            ep_group->ht_buffers.scan_scratch.preprocessing_scan_tmp, ep_group->alloc.context));
        ep_group->ht_buffers.scan_scratch.preprocessing_scan_tmp = nullptr;
        ep_group->ht_buffers.scan_scratch.preprocessing_scan_tmp_size = 0;
    }
    if (ep_group->ht_buffers.scan_scratch.token_to_recv_slot != nullptr) {
        CUDA_CHECK(ep_group->alloc.free_fn(
            ep_group->ht_buffers.scan_scratch.token_to_recv_slot, ep_group->alloc.context));
        ep_group->ht_buffers.scan_scratch.token_to_recv_slot = nullptr;
        ep_group->ht_buffers.scan_scratch.token_to_recv_slot_size = 0;
    }
    auto& signal_scratch = ep_group->ht_buffers.dispatch_signal_scratch;
    if (signal_scratch.words != nullptr) {
        const cudaError_t err = ep_group->alloc.free_fn(signal_scratch.words, ep_group->alloc.context);
        if (err != cudaSuccess) {
            fprintf(stderr, "NCCL EP: freeing the dispatch signal workspace failed: %s\n", cudaGetErrorString(err));
        }
        signal_scratch.words = nullptr;
        signal_scratch.capacity = 0;
    }
    if (ep_group->ht_buffers.global_topk_idx != nullptr) {
        CUDA_CHECK(ep_group->alloc.free_fn(ep_group->ht_buffers.global_topk_idx, ep_group->alloc.context));
        ep_group->ht_buffers.global_topk_idx = nullptr;
    }

    // Clean up RDMA resources (single-comm path: 1 window, 1 devcomm on ep_group->comm).
    // Gate on algorithm only — config.rdma_buffer_size may be NCCL_EP_AUTO
    // (== 0) for LL groups where the buffer is sized lazily.
    if (NCCL_EP_ALGO_LOW_LATENCY == ep_group->config.algorithm) {
        CUDA_CHECK(cudaDeviceSynchronize());
        // A retired group (left, failed to join, or timed out in a FinishResize barrier)
        // skips the barrier so destroy runs locally without waiting for peers.
        if (!ep_group->ll_left) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));
            NCCL_CHECK_RESULT(ncclBarrier(ep_group->comm, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));
        }

        // The staged windows cover the buffers freed below, so release them first.
        if (ep_group->ll_staged.comm != nullptr) {
            NCCL_CHECK_RESULT(ll_release_binding(&ep_group->ll_staged));
        }

        // Deregister single NCCL window if it was ever registered. The
        // rdma_buffer and its window are allocated lazily on the first LL
        // handle init, so a group that was created but never had an LL
        // handle still has nccl_wins == nullptr here.
        if (ep_group->nccl_wins != nullptr) {
            NCCL_CHECK_RESULT(ncclCommWindowDeregister(ep_group->comm, ep_group->ll_window));
            CUDA_CHECK(cudaFree(ep_group->nccl_wins));
            ep_group->nccl_wins = nullptr;
        }

        // Free RDMA buffer (after window deregistered)
        if (ep_group->ll_epoch_state != nullptr) {
            CUDA_CHECK(cudaFree(ep_group->ll_epoch_state));
            ep_group->ll_epoch_state = nullptr;
        }
        if (ep_group->ll_lamport_state != nullptr) {
            CUDA_CHECK(cudaFree(ep_group->ll_lamport_state));
            ep_group->ll_lamport_state = nullptr;
        }

        if (ep_group->rdma_buffer) {
            NCCL_CHECK_RESULT(ncclMemFree(ep_group->rdma_buffer));
            ep_group->rdma_buffer = nullptr;
        }

        // Tear down the standalone sync buffer + its window.
        if (ep_group->sync_window != nullptr) {
            ncclWindow_t sync_win_host;
            CUDA_CHECK(cudaMemcpy(&sync_win_host, ep_group->sync_window, sizeof(ncclWindow_t), cudaMemcpyDeviceToHost));
            NCCL_CHECK_RESULT(ncclCommWindowDeregister(ep_group->comm, sync_win_host));
            CUDA_CHECK(cudaFree(ep_group->sync_window));
            ep_group->sync_window = nullptr;
        }
        if (ep_group->sync_buffer != nullptr) {
            NCCL_CHECK_RESULT(ncclMemFree(ep_group->sync_buffer));
            ep_group->sync_buffer = nullptr;
        }

        // Destroy single NCCL device communicator (the active host slot mirrors nccl_dev_comm)
        if (ep_group->nccl_dev_comm != nullptr) {
            NCCL_CHECK_RESULT(
                ncclDevCommDestroy(ep_group->comm, ep_group->ll_dev_comm_host[ep_group->ll_dev_comm_active]));
            CUDA_CHECK(cudaFree(ep_group->nccl_dev_comm));
            ep_group->nccl_dev_comm = nullptr;
        }
        for (ncclDevComm_t*& slot : ep_group->ll_dev_comm_host) {
            free(slot);
            slot = nullptr;
        }

        // Keep the CFT receive allocation registered until all collective work is done.
        if (ep_group->ll_cft_buffers.comm != nullptr) {
            return nccl_ep_cft_destroy(&ep_group->ll_cft_buffers, ep_group->cuda_device_id);
        }
    }
    return ncclSuccess;
}

ncclResult_t ncclEpGroupDestroy(ncclEpGroup_t ep_group) {
    if (ep_group == nullptr) return ncclSuccess;

    NCCLCHECK(deviceRecoveryStatus(ep_group->device_recovery));
    if (ep_group->prepared_device_handles != nullptr) {
        fprintf(stderr, "ncclEpGroupDestroy: destroy parents of prepared device handles first\n");
        return ncclInvalidUsage;
    }

    if (ep_group->comm != nullptr) {
        const ncclResult_t result = destroyGroupResources(ep_group);
        ep_group->comm = nullptr;
        if (result != ncclSuccess || ep_group->retained_ll_buffer != nullptr) {
            const auto error = result != ncclSuccess ? result : ncclSystemError;
            fprintf(stderr, "NCCL EP: LL window cleanup failed: %s. "
                    "Finish destroying the NCCL communicator on all ranks, then call "
                    "ncclEpGroupDestroy again on this rank to free the retained storage.\n",
                    ncclGetErrorString(error));
            return error;
        }
    } else if (ep_group->ll_cft_buffers.recv_base != nullptr) {
        // Communicator destruction has released any surviving registrations.
        // Never reuse a window handle after a failed deregistration.
        NCCLCHECK(ncclMemFree(ep_group->ll_cft_buffers.recv_base));
        ep_group->ll_cft_buffers.recv_base = nullptr;
    }
    if (ep_group->retained_ll_buffer != nullptr) {
        NCCLCHECK(ncclMemFree(ep_group->retained_ll_buffer));
        ep_group->retained_ll_buffer = nullptr;
    }
    // Invoke destructor explicitly (placement new was used)
    ep_group->~ncclEpGroup();

    // Free the group structure
    free(ep_group);

    return ncclSuccess;
}

struct EpPreparedDeviceHandle {
    ncclEpDevHandle_t descriptor{};
    dev::ll::StoreBinding binding{};
    dev::DeviceGeometry geometry{};
    ncclEpDevHandleInfo_t info{};
    ncclEpDevHandle_t* device = nullptr;
    dev::ll::StoreBinding* device_binding = nullptr;
    int* error_host = nullptr;
    size_t window_bytes = 0;
    size_t workspace_begin = 0;
    size_t recovery_offset = 0;
    size_t recovery_phase_bytes = 0;
    bool published = false;
    EpPreparedDeviceHandle* next = nullptr;
    EpPreparedDeviceHandle* group_next = nullptr;
};

struct ncclEpHandle {
    ncclEpGroup_t group;
    EpPreparedDeviceHandle* prepared_device_handles = nullptr;

    ncclEpLayout_t layout;
    // LL handle created with NCCL_EP_LAYOUT_FLAT, or a compact rank-major one (ll_rank_order): `layout` is
    // NCCL_EP_LAYOUT_RANK_MAJOR and dispatch compacts the rows of the source ranks (ll::LlFlatPlacement).
    bool ll_flat;
    // Compact rank-major (ncclEpHandleConfig_t::dispatch_output_compact): ll_flat with the blocks in rank order.
    bool ll_rank_order;

    // User-owned (do not free). LL reads directly; HT uses cached ht.topk_idx.
    ncclEpTensor_t topk_idx;
    int num_tokens, num_topk;
    int ll_recv_tokens_per_rank = 0;
    // LL: the last update gave max_num_tokens, so every rank has that bound (ncclEpHandleUpdateConfig_t).
    bool ll_token_bound_explicit = false;
    // True once `num_tokens` is populated by ncclEpUpdateHandle,
    // ncclEpCreateHandle, or ncclEpImportHandle. Distinguishes a legitimate
    // zero-token rank from "not yet bound" -- ncclEpDispatch/ncclEpCombine
    // reject an unset handle instead of guessing num_tokens from an input
    // tensor, since zero-token ranks may legally carry data == nullptr.
    bool num_tokens_set;

    bool cached_mode;
    int num_scales;
    int hidden_int4;

    union {
        struct {
            // packed tensors for LL (descriptors only; data pointers reference handle_mem)
            ncclEpTensor_t expert_recv_source_indices;
            ncclEpTensor_t expert_dispatch_layout;

            // Sender-side (dstRank, slotIdx) info for combine_kernel_impl_1sided_lsa; see
            // dispatchSendTokenLsa's kRecordDstInfo in ll/ll_dispatch_lsa.cuh.
            int* dispatch_dst_info;

            // NCCL_EP_COMBINE_LSA auto mode's want-1-sided decision, already made by dispatch; see
            // dispatch_kernel_args_t::outWant1Sided's doc comment.
            int* dispatch_want_1sided;

            // True when 1-sided can't be used for the most recent ncclEpDispatch call -- either
            // because max_dispatch_tokens_per_rank can never clear combine_lsa_threshold (seeded as
            // this call's starting value, see its doc comment at the dispatch call site) or because
            // dispatch ran a kernel that never writes dispatch_dst_info/dispatch_want_1sided above:
            // the general kernel, for any reason ll_dispatch_select_algo fell back to it
            // (NCCL_EP_DISPATCH_LSA=universal, unsupported recipe, hidden-size misalignment,
            // !nvlinkOnly, ...), the LSA-CFT kernel, or an LSA kernel placing expert-major output
            // (see launch_ll_dispatch). Re-seeded fresh at the start of every call (see
            // DispatchParams::dstInfoDisqualifiedOut's doc comment for the within-call seed-then-OR
            // contract), so a later round that's disqualified for neither reason clears it again.
            // ncclEpCombine must disqualify 1-sided whenever this is true, regardless of its own
            // NCCL_EP_COMBINE_LSA setting.
            bool dispatch_1sided_disqualified;

            // Output windows that the last successful ncclEpDispatch let peers write directly (zero copy); a range is
            // empty for an output that went through library staging buffers. ncclEpCombine warns when its output
            // overlaps one.
            nccl_ep::ll::ZeroCopyWindows zero_copy_windows;

            // Persistent backing storage for the per-tensor `sizes` arrays above.
            size_t expert_recv_source_indices_sizes[1];
            size_t expert_dispatch_layout_sizes[2];

            // Backing storage for the two tensors above. Layout matches ll_handle_mem_size().
            void* handle_mem;
            bool owns_handle_mem;

            std::function<ncclResult_t(unsigned int)> continue_fn;
            uint64_t cft_return_rows_owner;
            nccl_ep::LowLatencyLayout layout;
        } ll;
        struct {
            // Match this handle's count metadata, even when other handles select a different chunk.
            int dispatch_tokens_per_chunk;
            // Global routing map lives on ep_group->ht_buffers (group-scoped).

            // =================================================================================
            // PREPROCESSING OUTPUTS - Computed once per iteration, used by dispatch & combine
            // =================================================================================

            // Sparse-to-dense map: maps each (token, source_rank) pair to its position in
            // the destination rank's expert buffer. Used by NVLink (intra-LSA) warps.
            // Value of -1 indicates token is not routed to that rank.
            // dtype: int32_t
            // layout: [num_lsa_teams * max_dispatch_tokens_per_rank, lsa_team_size]
            // usage: dispatch S2G warp group, combine G2S warp group
            // lifetime: valid after metadata_preprocessing, constant within iteration
            // vs NCCL HT: no direct equivalent.
            //   - HT: uses is_token_in_rank (local tokens only) + atomics to compute positions
            //   - HT: precomputes positions for ALL LSA teams' tokens, -1 sentinel for not routed
            int32_t* sparse_to_dense_map;

            // RDMA-to-attention map: boolean mask indicating which tokens this LSA team needs
            // to RECEIVE from RDMA (cross-LSA-team). Indexed by [node_id, token_id].
            // Primarily used during combine to know which remote tokens to wait for.
            // dtype: bool
            // layout: [num_lsa_teams, max_dispatch_tokens_per_rank_padded_to_16]
            //        (padding to 16 required for TMA alignment)
            // usage: dispatch G2S warp (polling), combine cross-LSA-team G2S/reduction warps
            // lifetime: valid after metadata_preprocessing, constant within iteration
            // vs NCCL HT: inverse perspective of is_token_in_rank.
            //   - is_token_in_rank: outbound - "where do MY tokens go?" [my_token, dest_rank]
            //   - rdma_to_attn_map: inbound - "which remote tokens do I receive?" [src_node, token]
            bool* rdma_to_attn_map;

            // Same map and layout, written at the same time, but never drop-cleared: the
            // scan removes tokens past the recv capacity from rdma_to_attn_map, and combine
            // needs the pre-drop set to number its packed RDMA slots the way the receiver
            // does. Null unless overflow_policy is NCCL_EP_OVERFLOW_DROP.
            bool* rdma_to_attn_map_wo_drop;

            // Attention-to-RDMA map: boolean mask indicating which local tokens need to be
            // SENT via RDMA (cross-LSA-team) to each remote LSA team.
            // Only allocated when num_lsa_teams > 1.
            // dtype: bool
            // layout: [max_dispatch_tokens_per_rank, num_lsa_teams - 1]
            // usage: dispatch N2N (RDMA) warp group
            // lifetime: valid after metadata_preprocessing, constant within iteration
            // vs NCCL HT: closest equivalent to is_token_in_rank for cross-LSA-team RDMA.
            //   - is_token_in_rank: per-rank granularity [num_tokens, num_ranks]
            //   - attn_to_rdma_map: per-LSA-team granularity [num_tokens, num_lsa_teams-1] (RDMA only)
            bool* attn_to_rdma_map;

            // Per-token per-rank bitmask cache produced during preprocessing.
            // dtype: rank_mask_t<ceil(lsa_team_size/64)> (one uint64_t word per 64 ranks)
            // layout: [num_lsa_teams * max_send_tokens_per_rank * ranks_per_lsa_team]
            void* token_rank_mask;

            // Local expert routing map: per-expert routing for tokens in this rank's buffer.
            // Used by subsequent expert MLP layers to route tokens to correct experts.
            // dtype: bool
            // layout: [max_recv_tokens, experts_per_rank]
            //        where max_recv_tokens = num_ranks * max_dispatch_tokens_per_rank
            // usage: passed to expert computation layers (not used by dispatch/combine directly)
            // lifetime: valid after metadata_preprocessing, constant within iteration
            // vs NCCL HT: similar purpose to num_tokens_per_expert but more detailed
            bool* local_expert_routing_map;

            // Number of tokens routed to local experts (total across all local experts).
            // Each token counted once even if routed to multiple local experts.
            // dtype: int32_t
            // layout: [1]
            // usage: buffer sizing, iteration control
            // lifetime: valid after metadata_preprocessing
            int32_t* num_tokens_for_experts;

            // Original source top-k position for each delivered weight. FWD inline
            // decoding fills this handle-owned map; BWD combine scatters each
            // gradient back to that same source position. FWD must precede BWD.
            // FLAT and EM-permute scratch: [flat recv capacity, num_topk].
            // Native EM: [max_recv_tokens], one source position per expert slot.
            // uint8 for K <= 255, uint16 otherwise; all-ones means no expert.
            void* wire_prob_pos;

            // =================================================================================
            // CONVERSION BUFFERS - Pre-allocated to avoid dispatch/combine-time malloc
            // =================================================================================

            // Prob buffer: shared scratch for dense or compact wire rows
            // allocation: float[max_dispatch_tokens_per_rank, num_experts]
            // row stride: dense num_experts or the selected compact wire width
            // compact FWD rows also contain inline uint16 expert IDs
            // usage:
            //   - dispatch forward: pack input topk_weights into wire rows
            //   - combine backward: dense output staging before gathering top-k;
            //     compact writes caller weights directly from the final reduction
            // lifetime: group-owned (allocated at group creation, freed at group destroy)
            // note: dispatch and combine are sequential, so one buffer suffices
            // For multi-LSA-team: points to group-level pre-registered buffer
            // For single-LSA-team: points to group-level standalone allocation
            float* prob_buffer;

            // Token staging buffer: pre-registered buffer to avoid GIN registration during dispatch
            // User tokens are copied here during dispatch, then this buffer is used for RDMA
            // dtype: uint32_t, uint16_t, or uint8_t according to raw wire width
            // layout: [max_dispatch_tokens_per_rank, hidden]
            // usage: copy user tokens → use for cross-LSA-team RDMA
            // lifetime: group-owned (allocated in Group Create, freed in Group Destroy)
            void* token_staging_buffer; // Pointer to group-level buffer (not handle-owned)

            // RDMA inter-node group flags: atomic completion flags for each remote LSA team.
            // Remote ranks increment via RDMA atomic fetch-add to signal chunk completion.
            // Only allocated when num_lsa_teams > 1.
            // dtype: uint64_t
            // layout: [num_lsa_teams - 1]
            // usage: dispatch N2N warp (signaling), dispatch G2S warp (polling)
            // lifetime: reset to 0 at init, incremented by remote RDMA atomics
            // uint64_t* dispatch_gin_G2S_flags;

            // Per-handle preprocessing block (single allocation for all preprocessing buffers)
            void* preprocessing_block;
            bool owns_handle_mem; // false = caller-owned (user path); destroy skips free
            size_t preprocessing_zero_region_size;
            size_t preprocessing_s2d_size; // contiguous S2D + compact position map; both memset 0xFF
            void* preprocessing_scan_tmp;

            // Expert-major fields (alignment set in InitHandle; offsets/counts set in UpdateHandle)
            size_t dispatch_output_per_expert_alignment;
            // Per-rank recv row bound: the recv slot budget, plus the worst-case alignment padding
            // in eager expert-major mode (padded zones live in the caller's buffer). Set in InitHandle.
            int recv_row_limit;
            int64_t* expert_token_offsets; // [experts_per_rank] written by remap kernel
            int32_t* per_expert_counts_active; // alias to authoritative counts buffer

            // Count mode, always used (both fused and unfused meta dispatch): per-handle scratch
            // that persists UpdateHandle -> Dispatch, grouped so the count metadata stays one unit.
            // own_row/cached_cnt_rows/fused_meta_dispatch are shared by EM local-permute's push-count
            // path and kPullPush's pull-count path (mutually exclusive per group, same [nRanks |
            // num_experts] row shape); the other fields are local-permute's push-count scratch only.
            struct {
                // own_chunk_rank holds this rank's per-source-chunk per-dest-rank send counts so the
                // s2d build assigns slots deterministically (rank-major, sender token order) without
                // a global atomic.
                int32_t*  own_chunk_rank;             // [max_src_chunks * lsa_team_size]
                int32_t*  per_src_lteam_num_tokens;    // [num_lsa_teams] per-source-LSA-team token counts
                uint64_t* token_dst_rank_bitmap;      // [max_tokens, ceil(nRanks/64)] per-token dest-rank bitmap
                bool*     lerm_landing;               // IPC LERM landing zone (sender-written, permute input)
                // Fused meta dispatch: histogram writes this rank's own count row here (comm-free);
                // the dispatch head fans it out to the LSA peers, so UpdateHandle does no exchange.
                int32_t*  own_row;                    // [nRanks + num_experts] own count row
                // Unfused meta dispatch (caller requests layout_info): UpdateHandle AllGathers every
                // sender's count row into this per-handle buffer (PP-safe); dispatch MAP warps read it
                // in place of the fused fan-out. fused_meta_dispatch=false marks it populated this round.
                int32_t*  cached_cnt_rows;            // [nRanks * (nRanks + num_experts)]
                bool      fused_meta_dispatch;
                // Count mode builds s2d/LERM/recv count only in a forward dispatch; false from
                // UpdateHandle until that dispatch runs. Backward dispatch and combine need it.
                bool      fwd_maps_built;
            } dispatch_push_count;

            // EM local-fanout dup-groups (allocated iff mode == kLocalDup). Written by EM
            // scan; consumed by local_dup (post-dispatch) and local_reduce (pre-combine).
            int32_t* emuf_group_buf;
            int32_t* emuf_group_count;
            int emuf_group_stride;
            int emuf_max_groups;

            // Cached per-rank topk_idx [max_tokens, num_topk], persists across dispatch/combine.
            // Width: int32 expert ids outside kPullPush; uint16 snapshot under kPullPush
            // so push combine reads a handle-private slot instead of ht_buffers.global_topk_idx.
            void* topk_idx;

            // FLAT-dispatch + local-permute scratch (EM-permute path only).
            // flat2em_slot_map and token_to_recv_slot are null when em_local_permute_enabled()
            // is false. In em-permute mode sparse_to_dense_map is FLAT-shape (inner=lsa_team_size).
            //
            // Mapping from the local-node FLAT slot index to the Expert-major
            // slot in the output tensor. Shape [max_recv_tokens, top_k]
            // (invalid positions are -1). Written by em_scan_kernel during
            // UpdateHandle, read by the local-permute kernels.
            int32_t* flat2em_slot_map;
            // [num_total_attn_tokens] FLAT recv slot per global attention
            // token; -1 when the token has no local-rank hit. Populated by
            // scan_impl_flat in em-permute mode; consumed by em_scan_kernel
            // to populate the recv-indexed em_slot table.
            int32_t* token_to_recv_slot;
            // [max_recv_tokens] recv slot -> global source token id; inverse of
            // token_to_recv_slot. Null unless ht_pull_enabled(). Consumed by the
            // pull dispatch kernel to read each source row over NVLink.
            int32_t* recv_slot_to_src;
            // [max_recv_tokens, num_topk] source top-k position of each flat2em hit
            // (parallel to flat2em_slot_map). FLAT packs local expert + source position
            // with flat_route_pack instead. Null unless pull is enabled. Lets pull read the
            // source's topk_weights at the correct position (order-preserving weights).
            int32_t* srcpos_map;
            // Pull-count only: the two sync words after own_row are zero (after an update outside graph capture;
            // Import trusts the snapshot).
            bool pull_count_sync_zeroed;

        } ht;
    };

    ncclEpHandle()
        : group(nullptr), layout(NCCL_EP_LAYOUT_UNSET), topk_idx(NCCL_EP_TENSOR_INIT), num_tokens(0), num_topk(0),
          num_tokens_set(false), cached_mode(false), num_scales(0), hidden_int4(0) {
        constexpr size_t union_size = std::max(sizeof(ll), sizeof(ht));
        memset(static_cast<void*>(&ll), 0, union_size);
    }

    ~ncclEpHandle() {}
};

static bool is_internode_available(ncclEpGroup_t ep_group) {
    // True when there are multiple HT outer-domain LSA teams
    return ep_group->rdma_team_size > 1;
}

// EM permute infrastructure (FLAT slot maps, per-expert offsets, EM staging).
// Shared by kLocalPermute (zero_copy != ON) and kPullPush (any zero_copy). HT-only.
static bool em_local_permute_enabled(ncclEpGroup_t group, ncclEpLayout_t layout) {
    return layout == NCCL_EP_LAYOUT_EXPERT_MAJOR &&
           (group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalPermute ||
            group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush);
}
static inline bool em_local_permute_enabled(ncclEpGroup_t group, ncclEpHandle_t handle) {
    return em_local_permute_enabled(group, handle->layout);
}

/**
 * Test whether the Flat layout can fuse push-count metadata exchange with dispatch.
 *
 * Same device-side histogram/fan-out mechanism as EM local-permute's push-count
 * path below. ht_em_mode is not a Flat concept, but it is a group-wide staging
 * choice: the EM duplication modes (LOCAL_DUP/NVLINK_DUP) index the shared
 * token/prob staging by EM slot and pull-push uses its own staging, so only the
 * default local-permute staging matches the flat rank-major slots the fused build
 * writes. Flat handles in any other mode keep the scan path.
 *
 * @param group Group whose resolved HT mode and topology are being tested.
 * @param layout Proposed or actual handle layout.
 * @return true when the Flat push-count fused path is supported.
 */
static inline bool flat_push_count_capable(ncclEpGroup_t group, ncclEpLayout_t layout) {
    return layout == NCCL_EP_LAYOUT_FLAT &&
           !meta_exchange_force_scan(group) &&
           !is_internode_available(group) &&
           group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalPermute;
}

/**
 * Test whether push-count metadata exchange can be fused with dispatch.
 *
 * Replaces the bitmap AllGather and global scan with a device-side histogram
 * push and receiver-local map rebuild. Single LSA domain only. Two structurally
 * unrelated branches are OR'd together: expert-major local-permute (gated on
 * ht_em_mode) and Flat (gated purely on layout, see flat_push_count_capable).
 * Group creation may pass EXPERT_MAJOR as a hypothetical capability probe;
 * handle setup passes the handle's actual layout.
 *
 * @param group Group whose resolved HT mode and topology are being tested.
 * @param layout Proposed or actual handle layout.
 * @return true when the push-count fused path is supported.
 */
static inline bool dispatch_push_count_capable(ncclEpGroup_t group, ncclEpLayout_t layout) {
    // kPullPush is handled by the separate pull-count gate, so it is excluded here.
    const bool em_branch = !meta_exchange_force_scan(group) &&
                           !is_internode_available(group) &&
                           em_local_permute_enabled(group, layout) &&
                           group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalPermute;
    return em_branch || flat_push_count_capable(group, layout);
}
static inline bool dispatch_push_count_active(ncclEpGroup_t group, ncclEpHandle_t handle) {
    return dispatch_push_count_capable(group, handle->layout);
}

// Pull dispatch writes the requested layout directly from peer source rows.
// EM scatters each pulled row to its local experts; FLAT writes one row.
// Both are paired with push combine under the explicit kPullPush recipe.
static bool ht_pull_enabled(ncclEpGroup_t group, ncclEpLayout_t layout) {
    return (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR || layout == NCCL_EP_LAYOUT_FLAT) &&
           group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush;
}
static inline bool ht_pull_enabled(ncclEpGroup_t group, ncclEpHandle_t handle) {
    return ht_pull_enabled(group, handle->layout);
}

/**
 * Test whether pull-count metadata exchange can be fused with dispatch.
 *
 * Rebuilds receive-slot and EM maps inside dispatch from a pulled count/top-k
 * row. Requires pull-push expert-major in one LSA domain and a local expert
 * count that fits the uint16 map. Eager sizing (expert-major only) runs the
 * unfused count exchange in ncclEpUpdateHandle. Group creation may pass
 * EXPERT_MAJOR as a hypothetical probe; handle setup uses the actual layout.
 *
 * @param group Group whose resolved HT mode and topology are being tested.
 * @param layout Proposed or actual handle layout.
 * @return true when the pull-count fused path is supported.
 */
static inline bool dispatch_pull_count_capable(ncclEpGroup_t group, ncclEpLayout_t layout) {
    // dispatch_pull_map_warp packs local_expert * MAX_NUM_TOPK + topk_position into a uint16_t
    // hit; local_expert must stay within [0, 65536 / MAX_NUM_TOPK) or it silently wraps.
    constexpr int kPullCountMaxLocalExperts = 65536 / MAX_NUM_TOPK;
    return !meta_exchange_force_scan(group) &&
           !is_internode_available(group) &&
           (!group->eager_mode || layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) &&
           (layout == NCCL_EP_LAYOUT_FLAT || group->num_local_experts <= kPullCountMaxLocalExperts) &&
           ht_pull_enabled(group, layout);
}
static inline bool dispatch_pull_count_active(ncclEpGroup_t group, ncclEpHandle_t handle) {
    return dispatch_pull_count_capable(group, handle->layout) &&
           (handle->layout != NCCL_EP_LAYOUT_FLAT ||
            (!meta_exchange_force_unfused(group) &&
             handle->ht.dispatch_push_count.fused_meta_dispatch));
}

static bool flat_pull_maps_deferred(ncclEpGroup_t group, ncclEpHandle_t handle) {
    return handle->layout == NCCL_EP_LAYOUT_FLAT && dispatch_pull_count_active(group, handle);
}

// Push combine returns one contribution per source token and expert rank.
// EM first reduces local expert copies; FLAT relays the caller's reduced row.
static bool ht_comb_push_enabled(ncclEpGroup_t group, ncclEpLayout_t layout) {
    return (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR || layout == NCCL_EP_LAYOUT_FLAT) &&
           group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush;
}
static inline bool ht_comb_push_enabled(ncclEpGroup_t group, ncclEpHandle_t handle) {
    return ht_comb_push_enabled(group, handle->layout);
}

// EM + mode == kLocalDup. HT-only by design.
static bool em_local_dup_active(ncclEpGroup_t group, ncclEpLayout_t layout) {
    return layout == NCCL_EP_LAYOUT_EXPERT_MAJOR && group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalDup;
}

static bool em_staging_indexed_by_em_slot(ncclEpGroup_t group, ncclEpLayout_t layout) {
    return layout == NCCL_EP_LAYOUT_EXPERT_MAJOR &&
           (group->ht_em_mode == ncclEpGroup::HtEmMode::kNvlinkDup ||
            group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalDup);
}

// Push transport only: compact FWD rows contain original-order FP32 weights
// and uint16 IDs; compact BWD rows contain original-top-k-order gradients without
// IDs. Pull-push already uses original-order sparse weights and srcpos_map.
enum class HtProbWire { kDense, kCompact };

// Wire prob row width in floats. Rounded up to a multiple of 4 so rows stay
// 16 B-aligned for TMA / float4 stores (same constraint the dense row has).
static inline int combine_compact_prob_row_floats(int num_topk) {
    return (num_topk + 3) & ~3;
}

// Resolve the wire format for this group + handle top-k (num_topk > 0 is
// guaranteed by ncclEpInitHandle validation). Select compact automatically
// when the complete weights-plus-IDs row fits the representation and is smaller
// than the dense per-LSA-team row. This is a byte-size heuristic, not a guarantee
// of lower latency. Group geometry and handle top-k agree across ranks.
static HtProbWire ht_prob_wire_mode(ncclEpGroup_t group, int num_topk) {
    // Pull-push already reads sparse weights directly using its packed top-k
    // metadata (including MR255 count mode). It bypasses these prob buffers;
    // do not duplicate its IDs or run a probability packing adapter.
    if (group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush) {
        return HtProbWire::kDense;
    }
    // Keep the legacy dense path when IDs cannot be represented or compact
    // would save no wire bytes (including its IDs and alignment padding).
    if (!nccl_ep::ht::compact_prob_fits(
            num_topk, group->config.num_experts, group->num_local_experts * group->lsa_team_size)) {
        return HtProbWire::kDense;
    }
    return HtProbWire::kCompact;
}

static bool ht_backward_pass(ncclEpPassDir_t pass_direction) {
    return pass_direction == NCCL_EP_BWD_PASS;
}

// An unsignaled backward launch may be a PDL dependent when the last forward dispatch was a PDL launch.
static bool ht_backward_pdl(ncclEpGroup_t group, ncclEpHandle_t handle, ncclEpPassDir_t pass_direction) {
    return group->ht_buffers.last_forward_used_pdl && ht_backward_pass(pass_direction) && handle->layout != NCCL_EP_LAYOUT_FLAT &&
           !nccl_ep_env_flag_on(group->env.ht_unfused_sync);
}

static const HtSmBudgets& ht_pass_sms(ncclEpGroup_t group, ncclEpPassDir_t pass_direction) {
    return ht_backward_pass(pass_direction) ? group->bwd_sms : group->fwd_sms;
}

static unsigned int ht_dispatch_num_sms(ncclEpGroup_t group, ncclEpLayout_t layout, ncclEpPassDir_t pass_direction) {
    const HtSmBudgets& sms = ht_pass_sms(group, pass_direction);
    return layout == NCCL_EP_LAYOUT_FLAT ? sms.flat_dispatch : sms.dispatch;
}

static unsigned int ht_combine_num_sms(ncclEpGroup_t group, ncclEpLayout_t layout, ncclEpPassDir_t pass_direction) {
    const HtSmBudgets& sms = ht_pass_sms(group, pass_direction);
    return layout == NCCL_EP_LAYOUT_FLAT ? sms.flat_combine : sms.combine;
}

static int ht_combine_chunk(ncclEpGroup_t group, ncclEpLayout_t layout) {
    return layout == NCCL_EP_LAYOUT_FLAT ? group->ht_flat_combine_tokens_per_chunk
                                       : group->ht_combine_tokens_per_chunk;
}

static nccl_ep::HtDispatchChunkPolicy ht_dispatch_chunk_policy(ncclEpGroup_t group, ncclEpLayout_t layout) {
    // Automatic selection covers FLAT and expert-major local-permute only.
    const bool supported_layout = layout != NCCL_EP_LAYOUT_EXPERT_MAJOR ||
                                  group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalPermute;
    std::optional<int> explicit_chunk;
    const int fallback = layout == NCCL_EP_LAYOUT_FLAT ? group->ht_flat_dispatch_tokens_per_chunk
                                                      : group->ht_dispatch_tokens_per_chunk;
    if (group->env.dispatch_tokens_per_chunk.is_set) {
        explicit_chunk = fallback;
    }
    // Both passes share the handle's chunk layout; dispatch CTAs stride over chunks, so it follows forward.
    return {explicit_chunk, fallback,
            group->rdma_team_size, static_cast<int>(ht_dispatch_num_sms(group, layout, NCCL_EP_FWD_PASS)),
            supported_layout};
}

// Returns the total buffer size (in bytes) for a LL handle_mem block.
// Used by ncclEpHandleMemSize (public) and ncclEpInitHandle (internal).
static size_t ll_handle_mem_size(ncclEpGroup_t ep_group, int num_topk) {
    auto align256 = [](size_t s) -> size_t { return (s + 255) & ~size_t(255); };
    const size_t local_experts = static_cast<size_t>(ep_group->num_local_experts);
    const size_t nMaxRanks = static_cast<size_t>(ep_group->nMaxRanks);
    const size_t max_tokens = static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank);
    // Layout: nMaxRanks per-rank counts + nMaxRanks * max_tokens * (num_topk+1) token entries
    size_t sz_recv_src = align256(nMaxRanks * (1 + static_cast<size_t>(num_topk + 1) * max_tokens) * sizeof(int32_t));
    size_t sz_dispatch = align256(local_experts * nMaxRanks * sizeof(int64_t));
    // Want-1-sided output for NCCL_EP_COMBINE_LSA auto mode (dispatch_want_1sided above), packed
    // ahead of the sender-side srcInfo for combine_kernel_impl_1sided_lsa (dispatch_dst_info
    // above) into one aligned region -- both related/unconditional.
    size_t sz_send_src =
        align256(sizeof(int32_t) + max_tokens * static_cast<size_t>(num_topk) * 2 * sizeof(int32_t));
    return sz_recv_src + sz_dispatch + sz_send_src;
}

// All individual buffer sizes for HT prepared state and update-only scan workspace.
// Single source of truth shared by ht_handle_mem_size() and ht_init_handle().
struct HtBlockLayout {
    // global_routing_map and scan-only scratch are group-scoped; not part of handle_mem.
    size_t sz_r2a, sz_r2a_wo_drop, sz_a2r, sz_ler, sz_ntfe, sz_wire_pos;
    size_t sz_s2d, sz_rank_mask, sz_scan_tmp;
    size_t sz_topk_idx; // cached topk_idx (uint16 under pull-push, int32 expert ids elsewhere)
    size_t sz_pec_active; // EM only
    size_t sz_eto; // EM only
    // Local-dup local-fanout scratch.
    size_t sz_emuf_group_buf, sz_emuf_group_count;
    int emuf_group_stride; // row width actually allocated; <= experts_per_rank
    int emuf_max_groups; // capacity in rows; kernel must not exceed
    // EM-permute scratch (handle mem).
    size_t sz_flat2em_slot_map;
    size_t sz_token_to_recv_slot;
    // Count-mode scratch (EM-permute count mode): sender chunk/rank/expert counts, token bitmap,
    // own + gathered count rows.
    size_t sz_count_scratch;
    size_t sz_recv_slot_to_src; // pull dispatch only
    size_t sz_srcpos_map;       // pull dispatch only
    size_t sz_pull_count_own_row;     // fused pull-count only
    size_t sz_pull_count_cached_rows; // fused pull-count only
    size_t zero_region, no_memset_region, total;

    static HtBlockLayout compute(ncclEpGroup_t ep_group, ncclEpLayout_t layout, int num_topk = 0) {
        auto align256 = [](size_t s) -> size_t { return nccl_ep::align<size_t>(s, 256); };
        const int num_experts = ep_group->config.num_experts;
        const int max_tokens = ep_group->config.max_dispatch_tokens_per_rank;
        const int lsa_team_size = ep_group->lsa_team_size;
        const int rdma_team_size = ep_group->rdma_team_size;
        const int experts_per_rank = ep_group->num_local_experts;
        const int padded_max_tokens = nccl_ep::align(max_tokens, 16);
        const bool has_expert_major = (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
        const bool em_permute = em_local_permute_enabled(ep_group, layout);
        // Pull recipe (dispatch + push combine). Adds recv_slot_to_src / srcpos_map,
        // and drops the FLAT prob_buffer / recv_topk_weights_flat scratch the push
        // path needs but pull does not.
        const bool needs_pull_buffers = ht_pull_enabled(ep_group, layout);

        // Fused-meta-dispatch sizing gate (same helper the runtime path uses). When capable,
        // weights alias the own-rank IPC table region (see ht_init_handle) and flat2em/LERM live
        // in per-handle scratch; the scan-only token_to_recv_slot is not allocated.
        const bool count_mode_capable = dispatch_push_count_capable(ep_group, layout);

        HtBlockLayout L = {};
        L.sz_r2a = align256(static_cast<size_t>(rdma_team_size) * padded_max_tokens * sizeof(bool));
        // Pristine pre-drop copy of r2a; unordered internode dispatch and combine read it under DROP.
        L.sz_r2a_wo_drop =
            (ep_group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP && is_internode_available(ep_group) &&
             nccl_ep::ht::ht_select_kernel_impl(&ep_group->env) == nccl_ep::ht::HtKernelImpl::kUnordered)
                ? L.sz_r2a
                : 0;
        L.sz_a2r =
            (rdma_team_size > 1) ? align256(static_cast<size_t>(max_tokens) * (rdma_team_size - 1) * sizeof(bool)) : 0;
        // LERM: per received token, which local experts it routes to. Count mode packs it as a
        // bitmap (ceil(epr/64) u64 words/slot), scan mode as one bool/expert. Per-handle private
        // copy for combine. Row count: EM-slot indexed modes (kNvlinkDup/kLocalDup) need
        // max_recv_tokens; flat-indexed modes need only the flat recv capacity.
        const size_t ler_rows = em_staging_indexed_by_em_slot(ep_group, layout)
                                    ? static_cast<size_t>(ep_group->max_recv_tokens)
                                    : ht_max_flat_recv_tokens(ep_group);
        L.sz_ler = count_mode_capable ?
                       align256(ht_max_flat_recv_tokens(ep_group) *
                                nccl_ep::bit_words(experts_per_rank) * sizeof(uint64_t)) :
                       align256(ler_rows * experts_per_rank * sizeof(bool));
        if (needs_pull_buffers) {
            L.sz_ler = 0;
        }
        L.sz_ntfe = align256(sizeof(int32_t));
        // Match the existing receiver conversion's row capacity. Native EM has
        // one weight per slot; FLAT and EM-permute's internal FLAT scratch need
        // one original source position per local weight. FWD fills active entries;
        // S2D's 0xFF initialization clears the unused tail within this capacity.
        const int wire_pos_stride = (has_expert_major && !em_permute) ? 1 : num_topk;
        L.sz_wire_pos = (ht_prob_wire_mode(ep_group, num_topk) == HtProbWire::kCompact) ?
                           align256(ler_rows * wire_pos_stride *
                                    nccl_ep::ht::compact_prob_pos_bytes(num_topk)) :
                           0;
        // S2D inner_dim: num_topk for nvlink_dup/local_dup EM (packed rank/slot); lsa_team_size
        // for FLAT and for EM-permute (unified FLAT-shape s2d — em_scan_kernel's
        // EM-shape writes are suppressed in em-permute mode).
        const int s2d_inner_dim = (has_expert_major && !em_permute) ? num_topk : lsa_team_size;
        // EM pull-push does not need S2D. Flat keeps the retained destination
        // slots so DROP combine can exclude contributions that were never delivered.
        L.sz_s2d = (needs_pull_buffers &&
                    (has_expert_major || ep_group->config.overflow_policy != NCCL_EP_OVERFLOW_DROP))
                       ? 0
                       : align256(static_cast<size_t>(rdma_team_size) * max_tokens * s2d_inner_dim * sizeof(int32_t));
        // rank_mask and scan_tmp back the preprocessing scan only; count mode rebuilds the recv
        // tables from a device-side histogram and never runs it, so skip both for count handles.
        L.sz_rank_mask = count_mode_capable ? 0 : align256(
            static_cast<size_t>(rdma_team_size) * max_tokens * lsa_team_size *
            nccl_ep::ht::get_rank_mask_elem_size(lsa_team_size));
        // Size for device_sm_count blocks: the upper bound on the preprocessing
        // scan's block count (ep_group->preprocess_num_sms, incl. any
        // NCCL_EP_PREPROCESS_NUM_SMS override) so the buffer always fits.
        L.sz_scan_tmp = count_mode_capable ? 0 : align256(
            nccl_ep::ht::get_preprocessing_scan_tmp_size(
                static_cast<int>(ep_group->device_sm_count),
                lsa_team_size));
        // Pull-push stores a uint16 snapshot for push combine; other modes cache expert ids as
        // int32 (they fit, regardless of the caller's int32/int64 topk_idx) for the FLAT
        // probability rebuild and BWD dense-to-sparse scatter.
        const size_t topk_idx_elem = needs_pull_buffers ? sizeof(uint16_t) : sizeof(int32_t);
        L.sz_topk_idx = (num_topk > 0) ? align256(static_cast<size_t>(max_tokens) * num_topk * topk_idx_elem) : 0;
        L.sz_pec_active = has_expert_major ? align256(static_cast<size_t>(experts_per_rank) * sizeof(int32_t)) : 0;
        // [experts_per_rank + 1]: em_scan_kernel publishes the EM-padded total at `experts_per_rank` index.
        L.sz_eto = has_expert_major ? align256(static_cast<size_t>(experts_per_rank + 1) * sizeof(int64_t)) : 0;
        // EM local-fanout dup-groups. Bounds: num_groups <= max_recv_tokens / 2
        // (each multi-hit group occupies >= 2 em_slots); row width <= min(num_topk, experts_per_rank).
        const bool emuf_enabled = has_expert_major && ep_group->ht_em_mode == ncclEpGroup::HtEmMode::kLocalDup;
        const int emuf_row_width = (num_topk > 0) ? std::min(num_topk, experts_per_rank) : experts_per_rank;
        const size_t emuf_max_groups = static_cast<size_t>(ep_group->max_recv_tokens) / 2;
        const size_t emuf_group_entries = emuf_enabled ? emuf_max_groups * static_cast<size_t>(emuf_row_width) : 0;
        L.emuf_group_stride = emuf_enabled ? emuf_row_width : 0;
        L.emuf_max_groups = emuf_enabled ? static_cast<int>(emuf_max_groups) : 0;
        L.sz_emuf_group_buf = align256(emuf_group_entries * sizeof(int32_t));
        L.sz_emuf_group_count = emuf_enabled ? align256(sizeof(int32_t)) : 0;
        // Recv-token row capacity: one row per received token, before the per-token
        // num_topk fan-out. Eager mode sizes max_recv_tokens to the EM-copy capacity
        // (a num_topk factor larger), so the pull token-indexed maps cap at the token
        // count to avoid an extra num_topk factor.
        const size_t max_flat_recv_tokens = ht_max_flat_recv_tokens(ep_group);
        // EM-permute scratch: flat2em is per-handle for scan, count, and pull. recv-slot
        // weights are group-shared (ht_buffers.count_scratch.recv_topk_weights_flat). flat2em is
        // indexed by flat recv token (token * top_k), so cap rows at the flat recv capacity for
        // all EM paths rather than the EM-expanded recv budget (an extra num_topk factor in eager).
        L.sz_flat2em_slot_map =
            (em_permute && num_topk > 0)
                ? align256(max_flat_recv_tokens * num_topk * sizeof(int32_t))
                : 0;
        // [num_total_attn_tokens] FLAT recv slot per global attention token, filled by
        // scan_impl_flat (scan and pull paths; count never runs the scan that fills it).
        // num_total_attn_tokens = max_tokens * lsa_team_size * rdma_team_size.
        // Pull-push never reads this map, so leave it unallocated; kLocalPermute keeps it.
        L.sz_token_to_recv_slot =
            (em_permute && !count_mode_capable && !needs_pull_buffers) ?
                align256(static_cast<size_t>(max_tokens) * lsa_team_size * rdma_team_size * sizeof(int32_t)) :
                0;
        // Count-mode scratch (EM-permute): sender-local per-chunk per-dest-rank counts and the
        // token bitmap, followed by the own/gathered count rows. The receiver count-landing rows
        // live in the IPC table region. Only allocated in count mode.
        // Reserve the smallest selectable chunk; updates keep all scratch offsets fixed.
        const int scratch_chunk = ht_dispatch_chunk_policy(ep_group, layout).minimum();
        const size_t max_src_chunks = nccl_ep::ceil_div<size_t>(max_tokens, scratch_chunk);
        // token_dst_rank_bitmap is ceil(nRanks/64) u64 words per token (matches the histogram's
        // hit_words = (lsa_team_size + 63) / 64); >1 word once nRanks exceeds 64.
        const size_t cnt_hit_words = nccl_ep::ceil_div<size_t>(static_cast<size_t>(ep_group->nRanks), 64);
        L.sz_count_scratch =
            count_mode_capable
                ? align256((max_src_chunks * lsa_team_size + rdma_team_size) * sizeof(int32_t)) +
                      align256(static_cast<size_t>(max_tokens) * cnt_hit_words * sizeof(uint64_t)) +
                      // Per-handle own count row [cnt_rank(nRanks) | cnt_expert(num_experts)]:
                      // the histogram writes it here (comm-free), the dispatch head fans it out.
                      align256(static_cast<size_t>(ep_group->nRanks + num_experts) * sizeof(int32_t)) +
                      // Per-handle AllGather landing for every sender's count row (unfused path).
                      align256(static_cast<size_t>(ep_group->nRanks) *
                               (ep_group->nRanks + num_experts) * sizeof(int32_t))
                : 0;
        // Pull dispatch inverse map, indexed by recv slot. Written only for kept
        // slots by the scan; no zero-init needed (unread slots aren't pulled).
        L.sz_recv_slot_to_src =
            needs_pull_buffers ? align256(max_flat_recv_tokens * sizeof(int32_t)) : 0;
        L.sz_srcpos_map =
            (needs_pull_buffers && num_topk > 0)
                ? align256(max_flat_recv_tokens * num_topk * sizeof(int32_t))
                : 0;
        // Fused pull-count per-handle scratch: own_row backs dispatch_pull_param_t's own_row
        // input (this rank's count row, staged during UpdateHandle and published to peer
        // inboxes at dispatch); cached_cnt_rows only fills when the caller also requests
        // layout tensors (unfused AllGather tail -> compute_layout_info). Single-LSA-team
        // only (dispatch_pull_count_capable already excludes internode), so nRanks == lsa_team_size.
        // Two sync words follow own_row (see pack_topk_and_count_row).
        const bool pull_count_capable_here = dispatch_pull_count_capable(ep_group, layout);
        L.sz_pull_count_own_row =
            pull_count_capable_here
                ? align256((ht_pull_count_row_ints(ep_group, layout) + 2) * sizeof(int32_t))
                : 0;
        L.sz_pull_count_cached_rows =
            pull_count_capable_here && has_expert_major
                ? align256(static_cast<size_t>(ep_group->nRanks) *
                           (ep_group->nRanks + num_experts) * sizeof(int32_t))
                : 0;
        L.zero_region = L.sz_r2a + L.sz_r2a_wo_drop + L.sz_a2r + L.sz_ler + L.sz_ntfe;
        L.no_memset_region = L.sz_topk_idx + L.sz_pec_active + L.sz_eto +
                             L.sz_emuf_group_buf + L.sz_emuf_group_count + L.sz_flat2em_slot_map +
                             L.sz_count_scratch + L.sz_recv_slot_to_src +
                             L.sz_pull_count_own_row + L.sz_pull_count_cached_rows +
                             L.sz_srcpos_map;
        L.total = L.zero_region + L.sz_s2d + L.sz_wire_pos + L.no_memset_region;
        return L;
    }
};

// Lazily allocate the scan workspace required by this handle. Separate allocations keep
// previously-created handle pointers stable when a later EM scan handle additionally needs
// token_to_recv_slot. InitHandle is already outside CUDA graph capture.
static void ensure_ht_scan_scratch(ncclEpGroup_t ep_group, const HtBlockLayout& L) {
    auto& scratch = ep_group->ht_buffers.scan_scratch;
    if (L.sz_rank_mask > 0 && scratch.token_rank_mask == nullptr) {
        CUDA_CHECK(ep_group->alloc.alloc_fn(
            &scratch.token_rank_mask, L.sz_rank_mask, ep_group->alloc.context));
        scratch.token_rank_mask_size = L.sz_rank_mask;
    }
    if (L.sz_scan_tmp > 0 && scratch.preprocessing_scan_tmp == nullptr) {
        CUDA_CHECK(ep_group->alloc.alloc_fn(
            &scratch.preprocessing_scan_tmp, L.sz_scan_tmp, ep_group->alloc.context));
        scratch.preprocessing_scan_tmp_size = L.sz_scan_tmp;
    }
    if (L.sz_token_to_recv_slot > 0 && scratch.token_to_recv_slot == nullptr) {
        CUDA_CHECK(ep_group->alloc.alloc_fn(
            reinterpret_cast<void**>(&scratch.token_to_recv_slot),
            L.sz_token_to_recv_slot,
            ep_group->alloc.context));
        scratch.token_to_recv_slot_size = L.sz_token_to_recv_slot;
    }
    assert(L.sz_rank_mask == 0 || scratch.token_rank_mask_size >= L.sz_rank_mask);
    assert(L.sz_scan_tmp == 0 || scratch.preprocessing_scan_tmp_size >= L.sz_scan_tmp);
    assert(L.sz_token_to_recv_slot == 0 || scratch.token_to_recv_slot_size >= L.sz_token_to_recv_slot);
}

static size_t ht_handle_mem_size(ncclEpGroup_t ep_group, ncclEpLayout_t layout, int num_topk) {
    return HtBlockLayout::compute(ep_group, layout, num_topk).total;
}

ncclResult_t ncclEpHandleMemSize(
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    size_t* size_out,
    int num_topk) {
    assert(ep_group != nullptr && size_out != nullptr);
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_HANDLE_CONFIG);
    }
    EP_HOST_ASSERT(layout != NCCL_EP_LAYOUT_UNSET && "ncclEpHandleMemSize: layout must be set explicitly");
    if (ep_group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        assert(num_topk > 0 && "HT mode requires num_topk > 0 for ncclEpHandleMemSize");
        *size_out = ht_handle_mem_size(ep_group, layout, num_topk);
    } else if (ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        assert(num_topk > 0 && "LL mode requires num_topk > 0 for ncclEpHandleMemSize");
        *size_out = ll_handle_mem_size(ep_group, num_topk);
    } else {
        return ncclInvalidUsage;
    }
    return ncclSuccess;
}

// Cross-rank fence: the local device is idle, then every rank has reached this point.
static ncclResult_t quiesce_ll_buffer(ncclEpGroup_t group) {
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    NCCL_CHECK_RESULT(ncclBarrier(group->comm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ncclSuccess;
}

// Poisons both segments of the group's Lamport region (byte lamport::kSentinelByte), zeroes the round words and
// restarts the round counter. Only for a new or moved region; a handle that finds the region as it is leaves it alone,
// because the round words and the counter are protocol state. The device is synchronized so the poison is complete on
// return.
static ncclResult_t ll_lamport_poison(ncclEpGroup_t ep_group) {
    const nccl_ep::LamportRegion& region = ep_group->ll_lamport_region;
    char* const base = static_cast<char*>(ep_group->rdma_buffer);
    CUDA_CHECK(cudaMemset(base + region.recv_offset, nccl_ep::lamport::kSentinelByte, 2 * region.segment_stride));
    CUDA_CHECK(cudaMemset(base + region.round_offset, 0, region.recv_offset - region.round_offset));
    CUDA_CHECK(cudaMemset(ep_group->ll_lamport_state, 0, sizeof(nccl_ep::LamportEpochState)));
    CUDA_CHECK(cudaDeviceSynchronize());
    return ncclSuccess;
}

// Creates the Lamport region in a live, registered buffer (a user-specified rdma_buffer_size that has room), where no
// reallocation orders the poison against the peers.
//
// The API does not put a dispatch between a handle creation and the next Lamport combine (D(H1), create H2, C(H1) is
// legal), so nothing but this function orders the install against a peer's traffic. It fences before and after: the
// first fence makes every rank's earlier work complete and every rank arrive, so no peer's store or round-word publish
// can still be landing in the region being re-created; the second makes every rank finish poisoning before any rank
// returns, so no peer's first store of the next combine can precede this rank's poison. Callers must still not have a
// dispatch or combine in flight on any rank during handle creation.
//
// A reallocation needs none of this: its barrier is the first fence, and the poison is written before the window
// registration, a collective that keeps every peer out of the new buffer until all ranks have poisoned theirs.
static ncclResult_t ll_lamport_install(ncclEpGroup_t ep_group) {
    NCCLCHECK(quiesce_ll_buffer(ep_group));
    NCCLCHECK(ll_lamport_poison(ep_group));
    NCCLCHECK(quiesce_ll_buffer(ep_group));
    return ncclSuccess;
}

// Collectively (re-)size rdma_buffer to `new_size`. Two modes:
//   - First allocation (rdma_buffer == nullptr): allocate, register, stash
//     window handle in a newly-allocated device slot.
//   - Grow (rdma_buffer != nullptr): cross-rank fence, deregister window,
//     free, reallocate, re-register, update existing device slot.
// In both cases the buffer is zeroed and rdma_buffer_size_alloc is updated.
// Must be called by all ranks in the comm with the same new_size.
static ncclResult_t ll_resize_rdma_buffer(ncclEpGroup_t ep_group, size_t new_size) {
    // Equal is a same-size reallocation, which re-creates the buffer (and the Lamport region in it).
    EP_HOST_ASSERT(new_size >= ep_group->rdma_buffer_size_alloc);
    // With NCCL_EP_AUTO, config.rdma_buffer_size is 0 (the AUTO sentinel) and
    // imposes no cap. With a user-specified value, the caller (ll_init_handle)
    // rejects layouts that don't fit before reaching here, and the group-time
    // path passes exactly config.rdma_buffer_size.
    EP_HOST_ASSERT(ep_group->config.rdma_buffer_size == NCCL_EP_AUTO || new_size <= ep_group->config.rdma_buffer_size);

    const bool first_alloc = (ep_group->rdma_buffer == nullptr);

    if (!first_alloc) {
        // Cross-rank fence before teardown: cudaDeviceSynchronize drains
        // local work, but a remote rank may still be touching this rank's
        // window via RDMA. ncclMemFree/ncclCommWindowDeregister/
        // ncclMemAlloc/ncclCommWindowRegister are themselves collective,
        // so no further barrier is needed afterward.
        NCCLCHECK(quiesce_ll_buffer(ep_group));

        ncclWindow_t win_host;
        CUDA_CHECK(cudaMemcpy(&win_host, ep_group->nccl_wins, sizeof(ncclWindow_t), cudaMemcpyDeviceToHost));
        NCCL_CHECK_RESULT(ncclCommWindowDeregister(ep_group->comm, win_host));
        NCCL_CHECK_RESULT(ncclMemFree(ep_group->rdma_buffer));
        ep_group->rdma_buffer = nullptr;
    }

    NCCL_CHECK_RESULT(ncclMemAlloc(&ep_group->rdma_buffer, new_size));
    CUDA_CHECK(cudaMemset(ep_group->rdma_buffer, 0, new_size));
    ep_group->rdma_buffer_size_alloc = new_size;
    // The Lamport region moves to the tail of the new buffer and is re-created there before the window registration
    // below (see ll_lamport_install for why no fence is needed).
    if (ep_group->ll_lamport_region.valid()) {
        ep_group->ll_lamport_region = nccl_ep::lamport_region_at_tail(
            nccl_ep::lamport_region_shape(
                ep_group->config.max_dispatch_tokens_per_rank, ep_group->config.max_token_bytes, ep_group->nMaxRanks,
                ep_group->ll_lamport_region.capacity_topk),
            new_size);
        NCCLCHECK(ll_lamport_poison(ep_group));
    }

    ncclWindow_t win_host;
    NCCL_CHECK_RESULT(ncclCommWindowRegister(
        ep_group->comm, ep_group->rdma_buffer, new_size, &win_host,
        ll_window_flags(ep_group->ll_cft_buffers.initialized)));
    if (first_alloc) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ep_group->nccl_wins), sizeof(ncclWindow_t)));
    }
    CUDA_CHECK(cudaMemcpy(ep_group->nccl_wins, &win_host, sizeof(ncclWindow_t), cudaMemcpyHostToDevice));
    ep_group->ll_window = win_host;
    if (ep_group->ll_hier.numLogicalCtas != 0) {
        ep_group->ll_hier.buffer = static_cast<uint8_t*>(ep_group->rdma_buffer);
        ep_group->ll_hier.window = win_host;
    }

    return ncclSuccess;
}

static ncclResult_t validate_ll_geometry(const ncclEpGroup_t ep_group, int num_topk) {
    if (num_topk <= 0 || num_topk > ep_group->config.num_experts || num_topk > MAX_NUM_TOPK) {
        fprintf(stderr,
                "ncclEpInitHandle: LL top-k %d must be in [1, min(num_experts=%u, MAX_NUM_TOPK=%d)]\n",
                num_topk, ep_group->config.num_experts, MAX_NUM_TOPK);
        return ncclInvalidArgument;
    }
    // The group's declared top-k bound holds for every handle, as for HT.
    if (ep_group->config.num_topk > 0 && static_cast<unsigned int>(num_topk) > ep_group->config.num_topk) {
        fprintf(stderr, "ncclEpInitHandle: LL top-k %d exceeds ncclEpGroupConfig_t::num_topk=%u\n", num_topk,
                ep_group->config.num_topk);
        return ncclInvalidUsage;
    }

    const int num_device_sms = static_cast<int>(ep_group->fwd_sms.dispatch);
    if (num_device_sms <= 0) return ncclInvalidUsage;
    const int num_warp_groups = (ep_group->config.num_experts + num_device_sms - 1) / num_device_sms;
    if (num_warp_groups <= 0 || num_warp_groups > nccl_ep::ll::kLlDispatchMaxWarpGroups) {
        fprintf(stderr, "ncclEpInitHandle: LL warp-group geometry is unsupported: num_experts=%u, dispatch_sms=%d, warp_groups=%d\n",
                ep_group->config.num_experts, num_device_sms, num_warp_groups);
        return ncclInvalidUsage;
    }
    const int num_warps_per_group = nccl_ep::ll::combine_smem::kWarpSize / num_warp_groups;
    const int num_warps = num_warp_groups * num_warps_per_group;
    if (num_warps_per_group <= 0 || num_topk + nccl_ep::ll::kLlDispatchControlWarps > num_warps) {
        fprintf(stderr,
                "ncclEpInitHandle: LL top-k geometry is unsupported: top-k=%d, num_experts=%u, dispatch_sms=%d, "
                "warp_groups=%d, launched_warps=%d, forwarding_warps=%d\n",
                num_topk, ep_group->config.num_experts, num_device_sms, num_warp_groups, num_warps,
                std::max(0, num_warps - nccl_ep::ll::kLlDispatchControlWarps));
        return ncclInvalidUsage;
    }
    return ncclSuccess;
}

// The group's declared top-k bound (ncclEpGroupConfig_t::num_topk), clamped to what an LL handle can have; zero when
// the group declares none. No handle exceeds it (validate_ll_geometry).
static int ll_declared_topk(const ncclEpGroup_t ep_group) {
    const unsigned int cap =
        std::min<unsigned int>(ep_group->config.num_experts, static_cast<unsigned int>(MAX_NUM_TOPK));
    return static_cast<int>(std::min(ep_group->config.num_topk, cap));
}

// Allocates the user-specified rdma_buffer_size at group creation, before any handle exists. With the Lamport combine
// enforced and a top-k bound declared, the Lamport region is created in this allocation, at the declared capacity,
// which no handle can exceed, so no later handle has to create or grow it; a buffer too small to hold it is rejected
// here. The buffer is not registered here: ll_bind_comm registers it, and that collective registration orders the
// Lamport poison against the peers.
static ncclResult_t ll_init_user_buffer(ncclEpGroup_t ep_group) {
    const size_t size = ep_group->config.rdma_buffer_size;
    const int declared_topk = ll_declared_topk(ep_group);
    if (declared_topk > 0 && ep_group->num_attn_ranks == 0 &&
        resolve_combine_enforced_kernel(ep_group->env) == ll::LlCombineKernel::k2SidedLamportLsa) {
        const nccl_ep::LamportRegion shape = nccl_ep::lamport_region_shape(
            ep_group->config.max_dispatch_tokens_per_rank, ep_group->config.max_token_bytes, ep_group->nMaxRanks,
            declared_topk);
        if (shape.reserved_bytes > size) {
            fprintf(
                stderr,
                "ncclEpCreateGroup: the Lamport combine region for num_topk=%d needs %zu bytes but "
                "rdma_buffer_size is %zu bytes\n",
                declared_topk, shape.reserved_bytes, size);
            return ncclInvalidUsage;
        }
        ep_group->ll_lamport_region = shape;
    }
    NCCL_CHECK_RESULT(ncclMemAlloc(&ep_group->rdma_buffer, size));
    CUDA_CHECK(cudaMemset(ep_group->rdma_buffer, 0, size));
    ep_group->rdma_buffer_size_alloc = size;
    if (ep_group->ll_lamport_region.valid()) {
        ep_group->ll_lamport_region = nccl_ep::lamport_region_at_tail(ep_group->ll_lamport_region, size);
        NCCLCHECK(ll_lamport_poison(ep_group));
    }
    return ncclSuccess;
}

// An expert-major handle of a CFT group runs the general kernels only: its CFT dispatch is the general CFT
// kernel, and its other dispatches and its combines keep the general kernels too. CFT is a property of the
// group, fixed at creation and the same on every rank.
static bool ll_general_kernels_only(const ncclEpGroup_t ep_group, ncclEpLayout_t handle_layout) {
    return handle_layout == NCCL_EP_LAYOUT_EXPERT_MAJOR && ep_group->ll_cft_buffers.initialized;
}

// The LL buffer layout of a handle of the given kind and top-k, sized for the dispatch wire header of the
// kernels the handle can run: the rank-major one, or the handle's own for the general kernels only (see
// LowLatencyLayout).
static nccl_ep::LowLatencyLayout ll_layout_for(const ncclEpGroup_t ep_group, ncclEpLayout_t handle_layout, int topk) {
    return nccl_ep::LowLatencyLayout(
        ep_group->config.max_dispatch_tokens_per_rank,
        ep_group->config.max_token_bytes,
        ep_group->nMaxRanks,
        ep_group->config.num_experts,
        topk,
        handle_layout,
        ep_group->num_attn_ranks,
        ll_general_kernels_only(ep_group, handle_layout) ? handle_layout : NCCL_EP_LAYOUT_RANK_MAJOR);
}

// The payload-bank stride every handle of the group uses. Dispatches alternate between two banks so a rank can start
// the next one while a peer still uses the previous bank, which needs the same bank offsets for every handle. It
// never shrinks. With a declared top-k and an auto-sized buffer it is the layout's stride at that bound, final at the
// first handle; otherwise the largest any handle has needed so far.
static size_t ll_shared_payload_stride(const ncclEpGroup_t ep_group, ncclEpLayout_t handle_layout, size_t own_stride) {
    const size_t stride = std::max(ep_group->ll_payload_slot_stride, own_stride);
    const int declared_topk = ll_declared_topk(ep_group);
    if (ep_group->config.rdma_buffer_size != NCCL_EP_AUTO || declared_topk <= 0) {
        return stride;
    }
    return std::max(stride, ll_layout_for(ep_group, handle_layout, declared_topk).payload_slot_stride);
}

// Makes the group's RDMA buffer hold a handle whose layout takes `layout_total_bytes` (the handle's own top-k), and the
// Lamport region when that combine is enforced; see the comments below for the auto-sized and user-specified cases.
// `*reallocated` reports whether the buffer was (re)allocated, and so zeroed.
static ncclResult_t ll_ensure_buffer(
    ncclEpGroup_t ep_group, ncclEpLayout_t handle_layout, size_t layout_total_bytes, int num_topk, bool* reallocated) {
    *reallocated = false;
    // The first allocation of an auto-sized buffer is sized for the group's declared top-k bound, when there is one, so
    // that it already covers the group's later handles; a user-specified buffer is checked against this handle only.
    const bool auto_size = ep_group->config.rdma_buffer_size == NCCL_EP_AUTO;
    const int sizing_topk = std::max(num_topk, ll_declared_topk(ep_group));
    size_t sizing_layout_bytes = layout_total_bytes;
    if (auto_size && sizing_topk != num_topk) {
        // Never below this handle's own layout, which may carry the hierarchical dispatch overlay.
        sizing_layout_bytes = std::max(
            layout_total_bytes,
            ll_layout_for(ep_group, handle_layout, sizing_topk).total_bytes);
    }

    // Lamport combine: the landing region is at the tail of the buffer, sized for the largest top-k of the group's
    // handles (nccl_ep::LamportRegion), so handles of different top-k coexist. A handle that needs a larger
    // capacity, or whose layout would reach the region, grows the buffer like any other growth; the region is
    // re-created in the new buffer. Otherwise the region is left as it is: its round words and the round counter are
    // protocol state that survives handle creation.
    // A handle that never combines on Lamport (ll_general_kernels_only) does not size the region.
    const bool lamport_handle =
        resolve_combine_enforced_kernel(ep_group->env) == ll::LlCombineKernel::k2SidedLamportLsa &&
        !ll_general_kernels_only(ep_group, handle_layout) && ep_group->num_attn_ranks == 0;
    const int lamport_capacity_topk =
        std::max(ep_group->ll_lamport_region.capacity_topk, lamport_handle ? sizing_topk : 0);
    const bool lamport_capacity_grows = lamport_capacity_topk != ep_group->ll_lamport_region.capacity_topk;
    const nccl_ep::LamportRegion lamport_shape = nccl_ep::lamport_region_shape(
        ep_group->config.max_dispatch_tokens_per_rank, ep_group->config.max_token_bytes, ep_group->nMaxRanks,
        lamport_capacity_topk);
    const size_t layout_bytes = std::max(ep_group->ll_max_layout_bytes, sizing_layout_bytes);
    const size_t needed_bytes = layout_bytes + lamport_shape.reserved_bytes;
    // Host handles resolve offsets at use time. Device descriptors and
    // captured graphs retain the original window and bank addresses.
    if (ep_group->prepared_device_handles != nullptr &&
        (lamport_capacity_grows || needed_bytes > ep_group->rdma_buffer_size_alloc)) {
        fprintf(stderr, "ncclEpInitHandle: create the largest LL parent before preparing device handles.\n");
        return ncclInvalidUsage;
    }

    // Ensure rdma_buffer is large enough for this handle's actual layout and the Lamport region.
    // - NCCL_EP_AUTO: lazily allocate (first handle) or grow (later handle
    //   needing more, e.g. different layout or larger num_topk). Stored
    //   layouts on other live handles are pure offsets, so reallocation
    //   does not invalidate them.
    // - User-specified size: the buffer was already allocated to that exact
    //   value at group create. Reject the handle if it doesn't fit.
    if (needed_bytes > ep_group->rdma_buffer_size_alloc || (lamport_capacity_grows && auto_size)) {
        if (!auto_size) {
            fprintf(
                stderr,
                "ncclEpInitHandle: requested layout needs %zu bytes but user-specified "
                "rdma_buffer_size is %zu bytes; either increase rdma_buffer_size or use "
                "NCCL_EP_AUTO to allow lazy sizing\n",
                needed_bytes,
                static_cast<size_t>(ep_group->config.rdma_buffer_size));
            return ncclInvalidUsage;
        }
        const size_t new_size = std::max(
            ((needed_bytes + NUM_BUFFER_ALIGNMENT_BYTES - 1) / NUM_BUFFER_ALIGNMENT_BYTES) * NUM_BUFFER_ALIGNMENT_BYTES,
            ep_group->rdma_buffer_size_alloc);
        // The resize re-creates the Lamport region (at the new capacity) before its collective registration.
        ep_group->ll_lamport_region = lamport_shape;
        NCCLCHECK(ll_resize_rdma_buffer(ep_group, new_size));
        *reallocated = true;
    } else if (lamport_capacity_grows) {
        if (ep_group->ll_staged.comm != nullptr) {
            fprintf(stderr,
                    "ncclEpInitHandle: creating the Lamport combine region fences over the current comm, so it "
                    "cannot run while a membership is staged; set ncclEpGroupConfig_t::num_topk to create it "
                    "with the group\n");
            return ncclInvalidUsage;
        }
        // A user-specified buffer that has room: the region is created at the tail of the existing buffer.
        ep_group->ll_lamport_region = nccl_ep::lamport_region_at_tail(lamport_shape, ep_group->rdma_buffer_size_alloc);
        NCCLCHECK(ll_lamport_install(ep_group));
    }
    ep_group->ll_max_layout_bytes = layout_bytes;
    assert(
        layout_bytes <=
        (ep_group->ll_lamport_region.valid() ? ep_group->ll_lamport_region.round_offset
                                             : ep_group->rdma_buffer_size_alloc));
    return ncclSuccess;
}

static ncclResult_t
ll_init_handle(ncclEpHandle_t handle, ncclEpGroup_t ep_group, const ncclEpTensor_t* handle_mem, int num_topk) {
    NCCLCHECK(validate_ll_geometry(ep_group, num_topk));

    auto layout = ll_layout_for(ep_group, handle->layout, num_topk);

    auto hier = ep_group->ll_hier;
    const size_t shared_stride = ll_shared_payload_stride(ep_group, handle->layout, layout.payload_slot_stride);
    if (hier.numLogicalCtas != 0) {
        ll::hierOverlayLayout(layout, hier, ep_group->config.max_dispatch_tokens_per_rank,
                               ep_group->nMaxRanks, shared_stride);
    } else {
        layout.set_payload_slot_stride(shared_stride);
    }

    bool resized = false;
    NCCLCHECK(ll_ensure_buffer(ep_group, handle->layout, layout.total_bytes, num_topk, &resized));

    if (ep_group->ll_execution != LlExecution::Device && !resized && ep_group->ll_payload_slot_stride != 0 &&
        ep_group->ll_payload_slot_stride != layout.payload_slot_stride) {
        if (ep_group->ll_staged.comm != nullptr) {
            fprintf(stderr,
                    "ncclEpInitHandle: raising the LL payload bank stride fences over the current comm, so it "
                    "cannot run while a membership is staged; set ncclEpGroupConfig_t::num_topk to the largest "
                    "num_topk of any handle to size it with the group\n");
            return ncclInvalidUsage;
        }
        // Peers may still use the old stride.
        NCCLCHECK(quiesce_ll_buffer(ep_group));
        if (hier.numLogicalCtas != 0) {
            CUDA_CHECK(cudaMemset(static_cast<uint8_t*>(ep_group->rdma_buffer) + hier.readyOffset,
                                 0, 2 * hier.controlBankStride));
            NCCLCHECK(quiesce_ll_buffer(ep_group));
        }
    }
    ep_group->ll_payload_slot_stride = layout.payload_slot_stride;

    if (hier.numLogicalCtas != 0) {
        hier.buffer = ep_group->ll_hier.buffer;
        hier.window = ep_group->ll_hier.window;
        ep_group->ll_hier = hier;
        if (ep_group->rank == 0) {
            fprintf(stderr, "[hier dispatch] logical-CTAs=%d send-RDMA-CTAs=%d shared-buffer=%zu bytes\n",
                    hier.numLogicalCtas, ll::hierNumRdmaSendCtas(hier.numLogicalCtas), layout.total_bytes);
        }
    }

    if (handle_mem != nullptr) {
        assert(handle_mem->ndim == 1 && handle_mem->datatype == ncclUint8);
        assert(
            handle_mem->sizes[0] >= ll_handle_mem_size(ep_group, num_topk) &&
            "handle_mem too small; use ncclEpHandleMemSize to query required size");
        handle->ll.handle_mem = handle_mem->data;
        handle->ll.owns_handle_mem = false;
    } else {
        CUDA_CHECK(ep_group->alloc.alloc_fn(
            &handle->ll.handle_mem,
            ll_handle_mem_size(ep_group, num_topk),
            ep_group->alloc.context));
        handle->ll.owns_handle_mem = true;
    }
    char* base = static_cast<char*>(handle->ll.handle_mem);

    const size_t recv_src_count =
        static_cast<size_t>(ep_group->nMaxRanks) *
        (1 + static_cast<size_t>(num_topk + 1) * ep_group->config.max_dispatch_tokens_per_rank);
    {
        handle->ll.expert_recv_source_indices_sizes[0] = recv_src_count;
        handle->ll.expert_recv_source_indices = (ncclEpTensor_t){
            NCCL_EP_TENSOR_INIT_INLINE,
            .ndim = 1,
            .datatype = ncclInt32,
            .data = base,
            .sizes = handle->ll.expert_recv_source_indices_sizes,
        };
    }

    {
        auto align256 = [](size_t s) -> size_t { return (s + 255) & ~size_t(255); };
        const size_t recv_src_bytes = align256(recv_src_count * sizeof(int32_t));
        handle->ll.expert_dispatch_layout_sizes[0] = static_cast<size_t>(ep_group->num_local_experts);
        handle->ll.expert_dispatch_layout_sizes[1] = static_cast<size_t>(ep_group->nMaxRanks);
        handle->ll.expert_dispatch_layout = (ncclEpTensor_t){
            NCCL_EP_TENSOR_INIT_INLINE,
            .ndim = 2,
            .datatype = ncclInt64,
            .data = base + recv_src_bytes,
            .sizes = handle->ll.expert_dispatch_layout_sizes,
        };
        const size_t dispatch_layout_bytes =
            align256(static_cast<size_t>(ep_group->num_local_experts) * ep_group->nMaxRanks * sizeof(int64_t));
        // Packed together (want_1sided first, then send_src) -- mirrors ll_handle_mem_size's
        // sz_send_src computation; keep in sync with it.
        handle->ll.dispatch_want_1sided =
            reinterpret_cast<int*>(base + recv_src_bytes + dispatch_layout_bytes);
        handle->ll.dispatch_dst_info =
            reinterpret_cast<int*>(base + recv_src_bytes + dispatch_layout_bytes + sizeof(int32_t));
        // One-time zero (0 == "don't want 1-sided", the safe default) for the very first round;
        // every later round's dispatch overwrites it fresh (see computeAndPublishWant1SidedLsa's doc
        // comment in ll/ll_dispatch_lsa.cuh).
        CUDA_CHECK(cudaMemset(handle->ll.dispatch_want_1sided, 0, sizeof(int32_t)));
        // Same one-time zero, for the same reason: a round whose dispatch disqualifies 1-sided
        // (dispatch_1sided_disqualified above) never writes this, so without this memset the very
        // first such round would read uninitialized device memory instead of a cleanly-disqualified,
        // all-zero buffer. Size matches ll_handle_mem_size's sz_send_src second term.
        const size_t dst_info_bytes = static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) *
            static_cast<size_t>(num_topk) * 2 * sizeof(int32_t);
        CUDA_CHECK(cudaMemset(handle->ll.dispatch_dst_info, 0, dst_info_bytes));
    }
    handle->num_topk = num_topk;
    handle->ll.layout = layout;
    // Zero is the invalid cache owner; distinct handles never share an identity.
    handle->ll.cft_return_rows_owner = ++ep_group->ll_cft_return_rows_owner;
    return ncclSuccess;
}

// Lays out the count-mode per-handle scratch fields (see ht.dispatch_push_count docstring) at ptr + offset,
// or nulls them out when the handle has no count scratch (sz_count_scratch == 0).
static void ht_assign_count_scratch(ncclEpHandle_t handle, ncclEpGroup_t ep_group, char* ptr, size_t offset,
                                     size_t sz_count_scratch) {
    if (sz_count_scratch == 0) {
        handle->ht.dispatch_push_count.own_chunk_rank = nullptr;
        handle->ht.dispatch_push_count.per_src_lteam_num_tokens = nullptr;
        handle->ht.dispatch_push_count.token_dst_rank_bitmap = nullptr;
        handle->ht.dispatch_push_count.own_row = nullptr;
        handle->ht.dispatch_push_count.cached_cnt_rows = nullptr;
        handle->ht.dispatch_push_count.fused_meta_dispatch = true;
        handle->ht.dispatch_push_count.fwd_maps_built = false;
        handle->ht.dispatch_push_count.lerm_landing = nullptr;
        return;
    }
    const int lsa_team_size = ep_group->lsa_team_size;
    const int num_experts = ep_group->config.num_experts;
    const int num_lsa_teams = ep_group->rdma_team_size;
    const int scratch_chunk = ht_dispatch_chunk_policy(ep_group, handle->layout).minimum();
    const size_t max_chunks_per_rank =
        nccl_ep::ceil_div<size_t>(ep_group->config.max_dispatch_tokens_per_rank, scratch_chunk);
    int32_t* cs = reinterpret_cast<int32_t*>(ptr + offset);
    handle->ht.dispatch_push_count.own_chunk_rank = cs;
    handle->ht.dispatch_push_count.per_src_lteam_num_tokens = handle->ht.dispatch_push_count.own_chunk_rank + max_chunks_per_rank * lsa_team_size;
    const size_t cnt_ints_bytes =
        nccl_ep::align<size_t>((max_chunks_per_rank * lsa_team_size + num_lsa_teams) * sizeof(int32_t), 256);
    handle->ht.dispatch_push_count.own_row = reinterpret_cast<int32_t*>(ptr + offset + cnt_ints_bytes);
    const size_t own_row_bytes =
        nccl_ep::align<size_t>(static_cast<size_t>(ep_group->nRanks + num_experts) * sizeof(int32_t), 256);
    handle->ht.dispatch_push_count.token_dst_rank_bitmap =
        reinterpret_cast<uint64_t*>(ptr + offset + cnt_ints_bytes + own_row_bytes);
    // ceil(nRanks/64) u64 words per token, matching the histogram's hit_words.
    const size_t bitmap_words = nccl_ep::ceil_div<size_t>(static_cast<size_t>(ep_group->nRanks), 64);
    const size_t bitmap_bytes = nccl_ep::align<size_t>(
        static_cast<size_t>(ep_group->config.max_dispatch_tokens_per_rank) * bitmap_words * sizeof(uint64_t), 256);
    handle->ht.dispatch_push_count.cached_cnt_rows =
        reinterpret_cast<int32_t*>(ptr + offset + cnt_ints_bytes + own_row_bytes + bitmap_bytes);
    handle->ht.dispatch_push_count.fused_meta_dispatch = true;
    handle->ht.dispatch_push_count.fwd_maps_built = false;
}

static ncclResult_t
ht_init_handle(ncclEpHandle_t handle, ncclEpGroup_t ep_group, const ncclEpTensor_t* handle_mem, int num_topk) {
    assert(ep_group->config.max_dispatch_tokens_per_rank > 0 && "HT requires max_dispatch_tokens_per_rank > 0");

    if(num_topk <= 0) {
        fprintf(stderr, "HT mode requires num_topk > 0 (pass top_k to ncclEpInitHandle)\n");
        return ncclInvalidUsage;
    }

    if (ht_pull_enabled(ep_group, handle->layout) &&
        (num_topk > MAX_NUM_TOPK || ep_group->config.num_experts > kTopkIdxInvalid)) {
        fprintf(stderr, "NCCL EP: pull-push requires num_topk <= %d and num_experts <= %u\n",
                MAX_NUM_TOPK, static_cast<unsigned>(kTopkIdxInvalid));
        return ncclInvalidUsage;
    }

    // Eager groups size internal buffers from config.num_topk; enforce it as the
    // per-handle upper bound, and require it for Expert-Major (per-expert slot
    // expansion is unbounded without it).
    if (ep_group->config.num_topk > 0) {
        if(static_cast<unsigned int>(num_topk) > ep_group->config.num_topk) {
            fprintf(stderr, "NCCL EP: num_topk exceeds ncclEpGroupConfig_t::num_topk\n");
            return ncclInvalidUsage;
        }
    } else if (ep_group->eager_mode && handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        fprintf(stderr,
            "NCCL EP: eager mode (max_recv_tokens_per_rank = NCCL_EP_AUTO) requires "
            "ncclEpGroupConfig_t::num_topk for the Expert-Major layout\n");
        return ncclInvalidUsage;
    }
    if (em_local_permute_enabled(ep_group, handle->layout)) {
        // EM local-permute packs each received token's top-k into a fixed-width row. When the
        // group sets num_topk the check above already bounds the handle to that allocated inner
        // stride; otherwise recv_topk_weights_flat falls back to the kEpCountMaxTopk cap.
        if (num_topk > static_cast<int>(nccl_ep::ht::kEpCountMaxTopk)) {
            fprintf(stderr,
                "NCCL EP: HT Expert-Major local-permute requires num_topk <= %d\n",
                nccl_ep::ht::kEpCountMaxTopk);
            return ncclInvalidUsage;
        }
    }
    // Count mode's single-LSA-team precondition is already enforced by dispatch_push_count_capable()
    // (which includes !is_internode_available); internode EM falls back to scan through the same
    // gate, so no redundant handle-init assert is needed here.
    // Only Expert-Major dup handles expand each token into staging slots, one per distinct local
    // expert it names: at most min(num_topk, num_local_experts) per token.
    if (em_staging_indexed_by_em_slot(ep_group, handle->layout) &&
        ep_group->config.zero_copy != NCCL_EP_ZERO_COPY_ON) {
        const size_t needed = static_cast<size_t>(ep_group->nRanks) * ep_group->config.max_dispatch_tokens_per_rank *
                              std::min(num_topk, ep_group->num_local_experts);
        if (static_cast<size_t>(ep_group->max_recv_tokens) < needed) {
            fprintf(stderr,
                    "NCCL EP: max_recv_tokens_per_rank (%d) is too small for Expert-Major dup staging; "
                    "need nRanks * max_dispatch_tokens_per_rank * min(num_topk, local experts) = %zu, "
                    "plus per-expert alignment padding\n",
                    ep_group->max_recv_tokens, needed);
            return ncclInvalidUsage;
        }
    }
    handle->num_topk = num_topk;
    const auto L = HtBlockLayout::compute(ep_group, handle->layout, num_topk);
    ensure_ht_scan_scratch(ep_group, L);

    if (handle_mem != nullptr) {
        assert(handle_mem->ndim == 1 && handle_mem->datatype == ncclUint8);
        assert(
            handle_mem->sizes[0] >= L.total && "handle_mem too small; use ncclEpHandleMemSize to query required size");
        ncclEpTensor_t handle_mem_local;
        const ncclEpTensor_t* resolved_handle_mem;
        NCCLCHECK(resolveTensorWindowBinding(ep_group, handle_mem, &handle_mem_local, 0, &resolved_handle_mem));
        handle->ht.preprocessing_block = resolved_handle_mem->data;
        handle->ht.owns_handle_mem = false;
    } else {
        CUDA_CHECK(ep_group->alloc.alloc_fn(&handle->ht.preprocessing_block, L.total, ep_group->alloc.context));
        handle->ht.owns_handle_mem = true;
    }
    handle->ht.preprocessing_zero_region_size = L.zero_region;
    handle->ht.preprocessing_s2d_size = L.sz_s2d + L.sz_wire_pos;

    char* ptr = static_cast<char*>(handle->ht.preprocessing_block);
    size_t offset = 0;

    // global_routing_map: read directly from ep_group->ht_buffers (not duplicated on the handle).
    handle->ht.rdma_to_attn_map = reinterpret_cast<bool*>(ptr + offset);
    offset += L.sz_r2a;
    handle->ht.rdma_to_attn_map_wo_drop =
        (L.sz_r2a_wo_drop > 0) ? reinterpret_cast<bool*>(ptr + offset) : nullptr;
    offset += L.sz_r2a_wo_drop;
    handle->ht.attn_to_rdma_map = is_internode_available(ep_group) ? reinterpret_cast<bool*>(ptr + offset) : nullptr;
    offset += L.sz_a2r;
    handle->ht.local_expert_routing_map = L.sz_ler > 0 ? reinterpret_cast<bool*>(ptr + offset) : nullptr;
    offset += L.sz_ler;
    handle->ht.num_tokens_for_experts = reinterpret_cast<int32_t*>(ptr + offset);
    offset += L.sz_ntfe;
    // --- end of zero_region (memset 0x00) ---
    handle->ht.sparse_to_dense_map = (L.sz_s2d > 0) ? reinterpret_cast<int32_t*>(ptr + offset) : nullptr;
    offset += L.sz_s2d;
    handle->ht.wire_prob_pos = (L.sz_wire_pos > 0) ? static_cast<void*>(ptr + offset) : nullptr;
    offset += L.sz_wire_pos;
    // --- end of S2D + source-position region (memset 0xFF) ---
    handle->ht.token_rank_mask =
        (L.sz_rank_mask > 0) ? ep_group->ht_buffers.scan_scratch.token_rank_mask : nullptr;
    handle->ht.preprocessing_scan_tmp =
        (L.sz_scan_tmp > 0) ? ep_group->ht_buffers.scan_scratch.preprocessing_scan_tmp : nullptr;
    handle->ht.topk_idx = (L.sz_topk_idx > 0) ? reinterpret_cast<void*>(ptr + offset) : nullptr;
    offset += L.sz_topk_idx;
    // EM remap counts/offsets live in handle_mem (EM only; FLAT must not read them).
    handle->ht.per_expert_counts_active =
        (L.sz_pec_active > 0) ? reinterpret_cast<int32_t*>(ptr + offset) : nullptr;
    offset += L.sz_pec_active;
    handle->ht.expert_token_offsets = (L.sz_eto > 0) ? reinterpret_cast<int64_t*>(ptr + offset) : nullptr;
    offset += L.sz_eto;
    if (L.sz_emuf_group_buf > 0) {
        handle->ht.emuf_group_buf = reinterpret_cast<int32_t*>(ptr + offset);
        offset += L.sz_emuf_group_buf;
        handle->ht.emuf_group_count = reinterpret_cast<int32_t*>(ptr + offset);
        offset += L.sz_emuf_group_count;
        handle->ht.emuf_group_stride = L.emuf_group_stride;
        handle->ht.emuf_max_groups = L.emuf_max_groups;
    } else {
        handle->ht.emuf_group_buf = nullptr;
        handle->ht.emuf_group_count = nullptr;
        handle->ht.emuf_group_stride = 0;
        handle->ht.emuf_max_groups = 0;
    }
    handle->ht.flat2em_slot_map =
        (L.sz_flat2em_slot_map > 0) ? reinterpret_cast<int32_t*>(ptr + offset) : nullptr;
    offset += L.sz_flat2em_slot_map;
    handle->ht.token_to_recv_slot =
        (L.sz_token_to_recv_slot > 0) ? ep_group->ht_buffers.scan_scratch.token_to_recv_slot : nullptr;
    // Layout order matters: own_row must follow own_chunk_rank/per_src_lteam_num_tokens so
    // ht_update_handle_count_mode can zero all three with one memset (see its call site).
    ht_assign_count_scratch(handle, ep_group, ptr, offset, L.sz_count_scratch);
    offset += L.sz_count_scratch;
    // lerm_landing aliases the IPC table (cross-rank LERM rows); the permute copies it into
    // local_expert_routing_map so combine sees a private copy.
    if (L.sz_count_scratch > 0) {
        handle->ht.dispatch_push_count.lerm_landing =
            reinterpret_cast<bool*>(ep_group->ht_buffers.expert_output_meta_tables);
    }
    handle->ht.recv_slot_to_src =
        (L.sz_recv_slot_to_src > 0) ? reinterpret_cast<int32_t*>(ptr + offset) : nullptr;
    offset += L.sz_recv_slot_to_src;
    handle->ht.srcpos_map =
        (L.sz_srcpos_map > 0) ? reinterpret_cast<int32_t*>(ptr + offset) : nullptr;
    offset += L.sz_srcpos_map;
    // Pull-count reuses dispatch_push_count.own_row/cached_cnt_rows/fused_meta_dispatch (see
    // struct docstring); EM local-permute already assigned them via ht_assign_count_scratch
    // above, so only touch them here when pull-count is the one that sized this region.
    if (L.sz_pull_count_own_row > 0) {
        handle->ht.dispatch_push_count.own_row = reinterpret_cast<int32_t*>(ptr + offset);
    }
    handle->ht.pull_count_sync_zeroed = false;
    offset += L.sz_pull_count_own_row;
    if (L.sz_pull_count_cached_rows > 0) {
        handle->ht.dispatch_push_count.cached_cnt_rows = reinterpret_cast<int32_t*>(ptr + offset);
    }
    offset += L.sz_pull_count_cached_rows;
    if (L.sz_pull_count_own_row > 0) {
        handle->ht.dispatch_push_count.fused_meta_dispatch = true;
        handle->ht.dispatch_push_count.fwd_maps_built = false;
    }
    assert(offset == L.total);
    handle->ht.dispatch_output_per_expert_alignment = 0;

    if (is_internode_available(ep_group)) {
        handle->ht.prob_buffer = ep_group->ht_buffers.prob_buffer;
        handle->ht.token_staging_buffer = ep_group->ht_buffers.token_staging_buffer;
    } else {
        // Single LSA team: point at the group-owned probability staging (rebuilt per
        // dispatch/combine). Pull dispatch + push combine derive prob presence locally.
        if (!ht_pull_enabled(ep_group, handle->layout)) {
            handle->ht.prob_buffer = ep_group->ht_buffers.prob_buffer;
        }
        handle->ht.token_staging_buffer = nullptr;
    }
    return ncclSuccess;
}

// No collective; allocates routing buffers only.
// handle_mem == nullptr → alloc_fn owns the block; freed on destroy.
// handle_mem != nullptr → wraps caller buffer; destroy frees only the struct.
ncclResult_t ncclEpInitHandle(
    ncclEpHandle_t* out_handle,
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    int num_topk,
    const ncclEpTensor_t* handle_mem) {
    if (out_handle == nullptr) {
        return ncclInvalidArgument;
    }
    // A failed call hands out no handle.
    *out_handle = nullptr;
    assert(ep_group != nullptr);
    assert(ep_group->comm != nullptr);
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_HANDLE_CONFIG);
    }
    ncclEpHandleConfig_t parsed_config = NCCL_EP_HANDLE_CONFIG_INIT;
    if (config != nullptr) {
        parsed_config = epDecodeStruct(config, NCCL_EP_HANDLE_CONFIG_INIT);
        config = &parsed_config;
    }
    handle_mem = tensor_ptr(handle_mem); // NULL passthrough; otherwise validates magic
    EP_HOST_ASSERT(layout != NCCL_EP_LAYOUT_UNSET && "ncclEpInitHandle: layout must be set explicitly");
    EP_HOST_ASSERT(
        !(ep_group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && layout != NCCL_EP_LAYOUT_FLAT &&
          layout != NCCL_EP_LAYOUT_EXPERT_MAJOR) &&
        "ncclEpInitHandle: HT mode supports flat and expert-major layouts");
    if (ep_group->num_attn_ranks > 0 && layout != NCCL_EP_LAYOUT_RANK_MAJOR) {
        fprintf(stderr, "ncclEpInitHandle: AFD supports rank-major layout only\n");
        return ncclInvalidUsage;
    }
    const bool ll_rank_order = config != nullptr && config->dispatch_output_compact != 0;
    if (ll_rank_order &&
        (ep_group->config.algorithm != NCCL_EP_ALGO_LOW_LATENCY || layout != NCCL_EP_LAYOUT_RANK_MAJOR ||
         ep_group->num_attn_ranks > 0)) {
        fprintf(stderr, "ncclEpInitHandle: dispatch_output_compact needs an LL rank-major handle without an "
                        "attention-FFN split\n");
        return ncclInvalidArgument;
    }
    // LL flat and compact rank-major are the rank-major layout with compacted rows: everything but dispatch
    // treats them as rank-major.
    const bool ll_flat = ll_rank_order ||
        (ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY && layout == NCCL_EP_LAYOUT_FLAT);
    if (ll_flat && ep_group->config.zero_copy == NCCL_EP_ZERO_COPY_ON) {
        fprintf(stderr, "ncclEpInitHandle: the LL %s output is staged only; a group with zero_copy = "
                        "NCCL_EP_ZERO_COPY_ON is not supported\n",
                ll_rank_order ? "compact rank-major" : "flat");
        return ncclInvalidUsage;
    }
    if (ll_flat) {
        layout = NCCL_EP_LAYOUT_RANK_MAJOR;
    }
    if (ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY && layout != NCCL_EP_LAYOUT_EXPERT_MAJOR &&
        layout != NCCL_EP_LAYOUT_RANK_MAJOR) {
        fprintf(stderr, "ncclEpInitHandle: LL mode supports only expert-major, rank-major and flat layouts\n");
        return ncclInvalidArgument;
    }
    assert(ep_group->config.num_experts > 0);
    assert(ep_group->config.num_experts % (ep_group->nMaxRanks - ep_group->num_attn_ranks) == 0);
    NCCLCHECK(validate_required_fused_exchange(ep_group, layout, num_topk));

    // Validate EM padding alignment up-front (pow2 required) before any allocation.
    const bool is_ht_em =
        ep_group->config.algorithm != NCCL_EP_ALGO_LOW_LATENCY && layout == NCCL_EP_LAYOUT_EXPERT_MAJOR;
    const size_t em_align = (is_ht_em && config && config->dispatch_output_per_expert_alignment > 1) ?
                                config->dispatch_output_per_expert_alignment :
                                1;
    assert((em_align & (em_align - 1)) == 0 && "dispatch_output_per_expert_alignment must be a power of two");

    int recv_row_limit = ep_group->max_recv_tokens;
    if (ep_group->eager_mode && em_local_permute_enabled(ep_group, layout)) {
        // Eager local-permute: padded zones live in the caller buffer, so the budget grows by the
        // worst-case padding of every local expert. Row counts are signed 32-bit in the kernels.
        const size_t padding_per_expert = em_align - 1;
        const int64_t max_padding = (INT_MAX - static_cast<int64_t>(recv_row_limit)) / ep_group->num_local_experts;
        if (padding_per_expert > static_cast<size_t>(max_padding)) {
            size_t max_align = 1;
            while (max_align * 2 - 1 <= static_cast<size_t>(max_padding)) {
                max_align *= 2;
            }
            fprintf(
                stderr,
                "NCCL EP: dispatch_output_per_expert_alignment=%zu overflows the signed 32-bit eager "
                "expert-major recv bound (base bound %d rows, %d local experts, largest valid alignment %zu)\n",
                em_align,
                recv_row_limit,
                ep_group->num_local_experts,
                max_align);
            return ncclInvalidArgument;
        }
        recv_row_limit += ep_group->num_local_experts * static_cast<int>(padding_per_expert);
    }

    *out_handle = new ncclEpHandle();
    ncclEpHandle_t handle = *out_handle;
    handle->group = ep_group;
    handle->layout = layout;
    handle->ll_flat = ll_flat;
    handle->ll_rank_order = ll_rank_order;

    ncclResult_t res;
    if (ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        res = ll_init_handle(handle, ep_group, handle_mem, num_topk);
    } else {
        handle->ht.dispatch_tokens_per_chunk = ht_dispatch_chunk_policy(ep_group, layout).select(0);
        res = ht_init_handle(handle, ep_group, handle_mem, num_topk);
        if (res == ncclSuccess && is_ht_em) {
            handle->ht.dispatch_output_per_expert_alignment = em_align;
        }
        handle->ht.recv_row_limit = recv_row_limit;
    }

    if (res != ncclSuccess) {
        // The handle was allocated above; release it instead of handing out a
        // partially initialized one.
        ncclEpHandleDestroy(handle);
        *out_handle = nullptr;
    }
    return res;
}

// Fused-meta-dispatch UpdateHandle path: publishes this rank's count row via the device
// histogram; the unfused path (caller supplies layout_info) AllGathers rows here instead.
static ncclResult_t ht_update_handle_count_mode(
    ncclEpGroup_t ep_group,
    ncclEpHandle_t handle,
    bool out_is_int64,
    void* padded_out_counts,
    void* out_offsets,
    bool out_offsets_has_total,
    void* recv_total_counter,
    int32_t* per_expert_counts_device,
    int max_recv_tpr,
    cudaStream_t stream) {
    const int num_experts = ep_group->config.num_experts;
    const int max_tokens = ep_group->config.max_dispatch_tokens_per_rank;
    const int num_lsa_teams = ep_group->rdma_team_size;
    const int experts_per_rank = ep_group->num_local_experts;

    // Histogram writes this rank's send counts into its own count row (comm-free); the
    // dispatch head fans it out to LSA peers, which rebuild the EM tables from the landed rows.
    const int lsa_team_size = ep_group->lsa_team_size;
    const size_t count_row_ints = (size_t)ep_group->nRanks + (size_t)num_experts;
    // Own row lands in per-handle scratch (comm-free, multi-handle-safe); fan-out happens at
    // the dispatch head, not here.
    int32_t* cnt_rank_pub = handle->ht.dispatch_push_count.own_row;
    int32_t* cnt_expert_pub = cnt_rank_pub + ep_group->nRanks;
    // Per-chunk per-dest-rank counts give the dispatch MAP warp its deterministic chunk slot
    // bases.
    const int tokens_per_chunk = handle->ht.dispatch_tokens_per_chunk;
    const int padded_max_tokens = nccl_ep::align(max_tokens, 16);
    const int r2a_offset = ep_group->rdma_rank * padded_max_tokens;
    // The histogram writes its own-LSA-team outputs to per-handle scratch, so batched-ahead
    // UpdateHandles can't clobber another handle's in-flight metadata.
    int32_t* chunk_rank_own = handle->ht.dispatch_push_count.own_chunk_rank;
    uint64_t* bitmap_own = handle->ht.dispatch_push_count.token_dst_rank_bitmap;
    int32_t* stream_ntok = handle->ht.dispatch_push_count.per_src_lteam_num_tokens;
    // One memset clears the contiguous zero-required span [own_chunk_rank | per_src_lteam | own_row]:
    // the histogram accumulates into own_chunk_rank and own_row (both need zeroing), while the
    // bitmap that follows is written per token and needs none.
    const size_t count_zero_bytes =
        (size_t)(reinterpret_cast<const uint8_t*>(cnt_rank_pub) -
                 reinterpret_cast<const uint8_t*>(chunk_rank_own)) +
        count_row_ints * sizeof(int32_t);
    CUDA_CHECK(cudaMemsetAsync(chunk_rank_own, 0, count_zero_bytes, stream));
    // topk_idx is read in its caller-native width; the cache it writes is int32 (expert ids fit).
    if (handle->topk_idx.datatype == ncclInt32) {
        nccl_ep::ht::build_count_metadata(
            static_cast<const int32_t*>(handle->topk_idx.data),
            static_cast<int32_t*>(handle->ht.topk_idx),
            handle->num_tokens, handle->num_topk, experts_per_rank, ep_group->nRanks,
            num_experts, cnt_rank_pub, cnt_expert_pub,
            tokens_per_chunk, chunk_rank_own,
            lsa_team_size, num_lsa_teams,
            bitmap_own,
            stream_ntok,
            ep_group->rdma_rank, handle->ht.rdma_to_attn_map, r2a_offset,
            ep_group->preprocess_num_sms, stream);
    } else {
        nccl_ep::ht::build_count_metadata(
            static_cast<const int64_t*>(handle->topk_idx.data),
            static_cast<int32_t*>(handle->ht.topk_idx),
            handle->num_tokens, handle->num_topk, experts_per_rank, ep_group->nRanks,
            num_experts, cnt_rank_pub, cnt_expert_pub,
            tokens_per_chunk, chunk_rank_own,
            lsa_team_size, num_lsa_teams,
            bitmap_own,
            stream_ntok,
            ep_group->rdma_rank, handle->ht.rdma_to_attn_map, r2a_offset,
            ep_group->preprocess_num_sms, stream);
    }

    // Unfused path (caller supplies layout_info): AllGather count rows now and derive the
    // caller tensors immediately; dispatch MAP warps then read these gathered rows instead
    // of the fused per-peer landing.
    // Flat routes the caller's expert_counters through per_expert_counts_device (see the
    // caller), so it must select the unfused path too; for EM that pointer is the
    // always-present handle buffer and must not.
    const bool flat_counts_requested =
        handle->layout == NCCL_EP_LAYOUT_FLAT && per_expert_counts_device != nullptr;
    const bool provide_layout_info =
        (padded_out_counts != nullptr) || (out_offsets != nullptr) || (recv_total_counter != nullptr) ||
        flat_counts_requested;
    // Eager mode needs the recv count at UpdateHandle time, before the fused path would
    // publish it, so it always runs the unfused count exchange.
    const bool run_unfused_count =
        provide_layout_info || ep_group->eager_mode || meta_exchange_force_unfused(ep_group);
    handle->ht.dispatch_push_count.fused_meta_dispatch = true;
    handle->ht.dispatch_push_count.fwd_maps_built = false;
    if (run_unfused_count) {
        NCCL_CHECK_RESULT(ncclAllGather(
            cnt_rank_pub,
            handle->ht.dispatch_push_count.cached_cnt_rows,
            count_row_ints,
            ncclInt32,
            ep_group->comm,
            stream));
        // Derive the caller layout tensors from the gathered rows (EM local-permute or
        // Flat; see dispatch_push_count_capable). Counts/offsets exclude dropped tokens;
        // recv_total_counter reports the pre-drop total.
        nccl_ep::ht::compute_layout_info(
            handle->ht.dispatch_push_count.cached_cnt_rows,
            ep_group->nRanks,
            num_experts,
            experts_per_rank,
            ep_group->rank,
            static_cast<int>(handle->ht.dispatch_output_per_expert_alignment),
            max_recv_tpr,
            ep_group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP,
            out_is_int64,
            handle->ht.expert_token_offsets,
            padded_out_counts,
            out_offsets,
            out_offsets_has_total,
            per_expert_counts_device,
            recv_total_counter,
            handle->ht.num_tokens_for_experts,
            handle->layout == NCCL_EP_LAYOUT_FLAT,
            stream);
        handle->ht.dispatch_push_count.fused_meta_dispatch = false;
    }
    // Per-expert offsets/counts are receiver-local (known only after dispatch); the caller
    // tensors are wired from ncclEpDispatch's layout_info and written by the permute post-build.
    return ncclSuccess;
}

// Fused pull-count UpdateHandle path: packs this rank's top-k into the handle-local uint16
// snapshot (dispatch_pull's own_topk_snapshot) and accumulates its send-count histogram (own_row)
// in the same pass. dispatch_pull then publishes own_row/own_topk_snapshot to peer inboxes and
// builds the recv-slot/EM maps in-kernel; no AllGather/scan runs here unless the caller asked
// for layout tensors.
static ncclResult_t ht_update_handle_pull_count_mode(
    ncclEpGroup_t ep_group,
    ncclEpHandle_t handle,
    bool out_is_int64,
    void* padded_out_counts,
    void* out_offsets,
    bool out_offsets_has_total,
    void* recv_total_counter,
    int32_t* per_expert_counts_device,
    int max_recv_tpr,
    cudaStream_t stream,
    bool stage_only) {
    const int num_experts = ep_group->config.num_experts;
    const int max_tokens = ep_group->config.max_dispatch_tokens_per_rank;
    const int experts_per_rank = ep_group->num_local_experts;
    const int nRanks = ep_group->nRanks;  // == lsa_team_size (single LSA team; see the gate)
    const size_t count_row_ints = ht_pull_count_row_ints(ep_group, handle->layout);

    EP_HOST_ASSERT(ep_group->config.num_experts <= kTopkIdxInvalid);
    uint16_t* snapshot = static_cast<uint16_t*>(handle->ht.topk_idx);

    // Per-handle own_row keeps batched-ahead UpdateHandles independent (comm-free; dispatch
    // publishes it to peer inboxes, not this call).
    int32_t* own_row = handle->ht.dispatch_push_count.own_row;
    int32_t* own_cnt_expert = own_row + nRanks;
    int32_t* chunk_counts = handle->layout == NCCL_EP_LAYOUT_FLAT ? own_cnt_expert + num_experts : nullptr;
    // Pack topk to uint16 into the per-handle snapshot and build the count-row histogram in one
    // pass: the histogram atomics consume each token's uint16 conversion straight from the
    // register that just computed it, instead of a second kernel re-reading the snapshot.
    // The kernel zeroes the count row first, using the handle's two sync words after it. Each launch leaves them
    // zero; updates zero them until one runs outside graph capture.
    if (!handle->ht.pull_count_sync_zeroed) {
        CUDA_CHECK(cudaMemsetAsync(own_row + count_row_ints, 0, 2 * sizeof(int32_t), stream));
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        handle->ht.pull_count_sync_zeroed = capture == cudaStreamCaptureStatusNone;
    }
    if (handle->topk_idx.datatype == ncclInt32) {
        nccl_ep::ht::pack_topk_and_count_row(
            static_cast<const int32_t*>(handle->topk_idx.data), snapshot, handle->num_tokens,
            max_tokens, handle->num_topk, experts_per_rank, num_experts, own_row, own_cnt_expert,
            ep_group->preprocess_num_sms, stream, chunk_counts, own_row + count_row_ints);
    } else {
        nccl_ep::ht::pack_topk_and_count_row(
            static_cast<const int64_t*>(handle->topk_idx.data), snapshot, handle->num_tokens,
            max_tokens, handle->num_topk, experts_per_rank, num_experts, own_row, own_cnt_expert,
            ep_group->preprocess_num_sms, stream, chunk_counts, own_row + count_row_ints);
    }
    if (stage_only) {
        return ncclSuccess;
    }
    handle->ht.dispatch_push_count.fused_meta_dispatch = true;
    handle->ht.dispatch_push_count.fwd_maps_built = false;

    // Layout outputs requested by the caller must be ready before dispatch: AllGather count
    // rows now and derive them immediately via the same reduction the unfused push-count path
    // uses (nccl_ep::ht::compute_layout_info), instead of waiting for dispatch to publish.
    // Eager mode needs the recv count at UpdateHandle time, so it always runs the unfused exchange.
    const bool provide_layout_info =
        (padded_out_counts != nullptr) || (out_offsets != nullptr) || (recv_total_counter != nullptr);
    if (provide_layout_info || ep_group->eager_mode) {
        NCCL_CHECK_RESULT(ncclAllGather(
            own_row,
            handle->ht.dispatch_push_count.cached_cnt_rows,
            count_row_ints,
            ncclInt32,
            ep_group->comm,
            stream));
        nccl_ep::ht::compute_layout_info(
            handle->ht.dispatch_push_count.cached_cnt_rows,
            nRanks,
            num_experts,
            experts_per_rank,
            ep_group->rank,
            static_cast<int>(handle->ht.dispatch_output_per_expert_alignment),
            max_recv_tpr,
            ep_group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP,
            out_is_int64,
            handle->ht.expert_token_offsets,
            padded_out_counts,
            out_offsets,
            out_offsets_has_total,
            per_expert_counts_device,
            recv_total_counter,
            handle->ht.num_tokens_for_experts,
            /*is_flat=*/false,  // pull-count is EM local-permute only
            stream);
        handle->ht.dispatch_push_count.fused_meta_dispatch = false;
    }
    return ncclSuccess;
}

ncclResult_t ncclEpImportHandle(
    ncclEpHandle_t* out_handle,
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpHandleConfig_t* config,
    const ncclEpHandleState_t* state,
    const ncclEpTensor_t* handle_mem) {
    if (out_handle == nullptr || ep_group == nullptr || handle_mem == nullptr) {
        return ncclInvalidArgument;
    }
    *out_handle = nullptr;
    EP_VALIDATE_STRUCT(state, NCCL_EP_HANDLE_STATE);
    const ncclEpHandleState_t parsed_state =
        epDecodeStruct(state, NCCL_EP_HANDLE_STATE_INIT);

    if (ep_group->config.algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        fprintf(stderr, "ncclEpImportHandle supports HT mode only\n");
        return ncclInvalidUsage;
    }
    if (parsed_state.num_tokens < 0 ||
        static_cast<unsigned int>(parsed_state.num_tokens) > ep_group->config.max_dispatch_tokens_per_rank) {
        fprintf(stderr, "ncclEpImportHandle: state.num_tokens=%d is invalid (max %u)\n",
                parsed_state.num_tokens, ep_group->config.max_dispatch_tokens_per_rank);
        return ncclInvalidArgument;
    }
    if (parsed_state.num_topk <= 0) {
        fprintf(stderr, "ncclEpImportHandle: state.num_topk=%d must be > 0\n", parsed_state.num_topk);
        return ncclInvalidArgument;
    }
    if (parsed_state.topk_idx_datatype != ncclInt32 && parsed_state.topk_idx_datatype != ncclInt64) {
        fprintf(stderr, "ncclEpImportHandle: state.topk_idx_datatype=%d must be ncclInt32 or ncclInt64\n",
                static_cast<int>(parsed_state.topk_idx_datatype));
        return ncclInvalidArgument;
    }

    // ht_init_handle only asserts handle_mem's size (compiled out in NDEBUG), so
    // cross-check it here -- a mismatched group/layout/config would otherwise
    // silently reinterpret the buffer at the wrong offsets.
    const ncclEpTensor_t* checked_handle_mem = tensor_ptr(handle_mem);
    if (checked_handle_mem->ndim != 1 || checked_handle_mem->datatype != ncclUint8) {
        fprintf(stderr, "ncclEpImportHandle: handle_mem must be a 1D ncclUint8 tensor\n");
        return ncclInvalidArgument;
    }
    size_t required_bytes = 0;
    NCCLCHECK(ncclEpHandleMemSize(ep_group, layout, config, &required_bytes, parsed_state.num_topk));
    if (checked_handle_mem->sizes[0] < required_bytes) {
        fprintf(stderr,
                "ncclEpImportHandle: handle_mem does not match (group, layout, config, num_topk) -- "
                "expected >= %zu bytes\n",
                required_bytes);
        return ncclInvalidArgument;
    }

    // Init into a local pointer -- it may allocate a partial handle before
    // failing, and out_handle must stay atomic (nullptr or fully valid).
    ncclEpHandle_t handle = nullptr;
    ncclResult_t res = ncclEpInitHandle(&handle, ep_group, layout, config, parsed_state.num_topk, handle_mem);
    if (res != ncclSuccess) {
        ncclEpHandleDestroy(handle);
        return res;
    }

    const size_t topk_idx_sizes[2] = {
        static_cast<size_t>(parsed_state.num_tokens),
        static_cast<size_t>(parsed_state.num_topk)};
    ncclEpTensor_t topk_idx = NCCL_EP_TENSOR_INIT;
    topk_idx.ndim = 2;
    topk_idx.datatype = parsed_state.topk_idx_datatype;
    topk_idx.sizes = const_cast<size_t*>(topk_idx_sizes);
    tensor_permanent_copy(&handle->topk_idx, &topk_idx);
    handle->num_tokens = parsed_state.num_tokens;
    handle->num_tokens_set = true;
    // Import cannot tell when the snapshot was taken. A snapshot from right after
    // ncclEpUpdateHandle is valid for forward dispatch, which rebuilds the maps anyway;
    // the header's ncclEpImportHandle contract makes the caller snapshot after a forward
    // dispatch when it intends count-mode BWD dispatch or combine. Trust it here.
    handle->ht.dispatch_push_count.fwd_maps_built = true;
    // A snapshot taken after an update holds the pull-count sync words at zero.
    handle->ht.pull_count_sync_zeroed = true;
    handle->ht.dispatch_tokens_per_chunk =
        ht_dispatch_chunk_policy(ep_group, handle->layout).select(handle->num_tokens);
    *out_handle = handle;
    return ncclSuccess;
}

static ncclResult_t validate_ht_flat_counters(const ncclEpTensor_t* counters, int num_local_experts) {
    if (counters == nullptr) {
        return ncclSuccess;
    }
    if (counters->ndim != 1 || counters->datatype != ncclInt32 ||
        counters->sizes[0] < static_cast<size_t>(num_local_experts) ||
        (counters->data == nullptr && counters->win_hdl == ncclWindow_t{})) {
        fprintf(stderr, "NCCL EP: HT flat expert_counters must be int32 [num_local_experts] or larger\n");
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

// Expert-major expert_offsets: [num_local_experts] or more. The total is written only when it has exactly
// num_local_experts + 1 entries.
static ncclResult_t validate_ht_em_expert_offsets(const ncclEpTensor_t* offsets, int num_local_experts) {
    if (offsets == nullptr) {
        return ncclSuccess;
    }
    if (offsets->ndim != 1 || offsets->sizes == nullptr || offsets->sizes[0] < static_cast<size_t>(num_local_experts)) {
        fprintf(stderr, "NCCL EP: HT expert_offsets must be 1D with at least num_local_experts entries\n");
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

static bool ht_em_expert_offsets_has_total(const ncclEpTensor_t* offsets, int num_local_experts) {
    return offsets->sizes[0] == static_cast<size_t>(num_local_experts) + 1;
}

struct FlatPullLayoutOutputs {
    ncclEpTensor_t counts_storage;
    ncclEpTensor_t total_storage;
    const ncclEpTensor_t* counts = nullptr;
    const ncclEpTensor_t* total = nullptr;
};

static ncclResult_t resolve_flat_pull_layout_outputs(
    ncclEpGroup_t group, const ncclEpLayoutInfo_t* layout_info, FlatPullLayoutOutputs* outputs) {
    if (layout_info == nullptr) {
        return ncclSuccess;
    }
    outputs->counts = tensor_ptr(layout_info->expert_counters);
    NCCLCHECK(validate_ht_flat_counters(outputs->counts, group->num_local_experts));
    if (outputs->counts != nullptr) {
        NCCLCHECK(resolveTensorWindowBinding(
            group, outputs->counts, &outputs->counts_storage, 0, &outputs->counts));
        if (outputs->counts->data == nullptr) {
            fprintf(stderr, "ncclEpDispatch: flat expert_counters data must not be null\n");
            return ncclInvalidArgument;
        }
    }
    outputs->total = tensor_ptr(layout_info->recv_total_counter);
    if (outputs->total != nullptr) {
        const ncclEpTensor_t* total = outputs->total;
        if (total->ndim != 1 || total->sizes[0] < 1 ||
            (total->datatype != ncclInt32 && total->datatype != ncclInt64) ||
            (total->data == nullptr && total->win_hdl == ncclWindow_t{})) {
            fprintf(stderr, "ncclEpDispatch: recv_total_counter must be int32 or int64 [1] or larger\n");
            return ncclInvalidArgument;
        }
        NCCLCHECK(resolveTensorWindowBinding(
            group, total, &outputs->total_storage, 0, &outputs->total));
        if (outputs->total->data == nullptr) {
            fprintf(stderr, "ncclEpDispatch: recv_total_counter data must not be null\n");
            return ncclInvalidArgument;
        }
    }
    return ncclSuccess;
}

ncclResult_t ncclEpUpdateHandle(
    ncclEpHandle_t handle,
    const ncclEpTensor_t* topk_idx,
    const ncclEpLayoutInfo_t* layout_info,
    cudaStream_t stream) {
    return ncclEpUpdateHandleEx(handle, topk_idx, layout_info, nullptr, stream);
}

ncclResult_t ncclEpUpdateHandleEx(
    ncclEpHandle_t handle,
    const ncclEpTensor_t* topk_idx,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpHandleUpdateConfig_t* config,
    cudaStream_t stream) {
    if (handle == nullptr) return ncclInvalidArgument;
    ncclEpHandleUpdateConfig_t update = NCCL_EP_HANDLE_UPDATE_CONFIG_INIT;
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_HANDLE_UPDATE_CONFIG);
        update = epDecodeStruct(config, NCCL_EP_HANDLE_UPDATE_CONFIG_INIT);
    }
    if (layout_info != nullptr) {
        EP_VALIDATE_STRUCT(layout_info, NCCL_EP_LAYOUT_INFO);
    }
    ncclEpLayoutInfo_t parsed_layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    if (layout_info != nullptr) {
        parsed_layout_info = epDecodeStruct(layout_info, NCCL_EP_LAYOUT_INFO_INIT);
        layout_info = &parsed_layout_info;
    }
    if (!tensorIsInitialised(topk_idx) || topk_idx->ndim != 2 || topk_idx->sizes == nullptr ||
        (topk_idx->datatype != ncclInt32 && topk_idx->datatype != ncclInt64) ||
        (!tensorIsEmpty(topk_idx) && !tensorHasBinding(topk_idx))) {
        fprintf(stderr, "ncclEpUpdateHandle: routing must be a 2D int32 or int64 tensor\n");
        return ncclInvalidArgument;
    }

    ncclEpGroup_t ep_group = handle->group;
    assert(ep_group != nullptr);

    if (ep_group->config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_REQUIRE_FUSED &&
        layout_info != nullptr &&
        (layout_info->expert_counters != nullptr ||
         layout_info->src_rank_counters != nullptr ||
         layout_info->expert_offsets != nullptr ||
         layout_info->recv_total_counter != nullptr)) {
        fprintf(stderr, "ncclEpUpdateHandle: meta_exchange_policy=REQUIRE_FUSED does not allow "
                        "layout outputs before dispatch; pass nullptr fields and read layout during dispatch\n");
        return ncclInvalidUsage;
    }

    // Apply the optional bound before replacing the previous routing bind.
    const size_t group_capacity = ep_group->config.max_dispatch_tokens_per_rank;
    const int requested_bound = update.max_num_tokens;
    const size_t row_bound = requested_bound == NCCL_EP_AUTO ? group_capacity : static_cast<size_t>(requested_bound);
    if (requested_bound < 0 || row_bound > group_capacity || topk_idx->sizes[0] > row_bound ||
        topk_idx->sizes[0] > static_cast<size_t>(std::numeric_limits<int>::max())) {
        fprintf(stderr, "ncclEpUpdateHandle: invalid routing row bound (rows %zu, bound %d, group capacity %zu)\n",
                topk_idx->sizes[0], requested_bound, group_capacity);
        return ncclInvalidArgument;
    }
    if (ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY &&
        (topk_idx->sizes[1] != static_cast<size_t>(handle->num_topk) || layout_info != nullptr)) {
        fprintf(stderr, "ncclEpUpdateHandle: LL routing must match handle top-k and layout_info must be null\n");
        return ncclInvalidArgument;
    }
    // LL passes a null layout_info, so these checks only reject HT layout outputs.
    const ncclEpTensor_t* recv_expert_counter = layout_info ? tensor_ptr(layout_info->expert_counters) : nullptr;
    if (handle->layout == NCCL_EP_LAYOUT_FLAT) {
        NCCLCHECK(validate_ht_flat_counters(recv_expert_counter, ep_group->num_local_experts));
    } else {
        NCCLCHECK(validate_ht_em_expert_offsets(
            layout_info ? tensor_ptr(layout_info->expert_offsets) : nullptr, ep_group->num_local_experts));
    }

    // Take ownership of the descriptor with a library-owned tensor to
    // ensure no dependency on the caller's descriptor.
    tensor_permanent_copy(&handle->topk_idx, topk_idx);

    handle->num_tokens = static_cast<int>(handle->topk_idx.sizes[0]);
    handle->num_tokens_set = true;

    if (ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        handle->ll_recv_tokens_per_rank = static_cast<int>(row_bound);
        handle->ll_token_bound_explicit = requested_bound != NCCL_EP_AUTO;
        assert(
            static_cast<int>(topk_idx->sizes[1]) == handle->num_topk &&
            "LL: num_topk mismatch between ncclEpInitHandle and ncclEpUpdateHandle");
        assert(layout_info == nullptr && "LL mode does not accept local tensors in ncclEpUpdateHandle");
        return ncclSuccess;
    }
    if (handle->topk_idx.win_hdl != ncclWindow_t{}) {
        NCCLCHECK(resolveTensorWindowBinding(ep_group, &handle->topk_idx, 0));
    }

    int num_topk = static_cast<int>(topk_idx->sizes[1]);
    if (handle->num_topk > 0)
        assert(
            handle->num_topk == num_topk &&
            "Given topk_idx has unmatched num_topk that ncclEpHandle was created with!");
    else handle->num_topk = num_topk;

    assert(
        handle->num_tokens <= static_cast<int>(ep_group->config.max_dispatch_tokens_per_rank) &&
        "Token count exceeds HT buffer capacity");

    handle->ht.dispatch_tokens_per_chunk = ht_dispatch_chunk_policy(ep_group, handle->layout).select(handle->num_tokens);
    if (nccl_ep_env_verbose(ep_group->env)) {
        fprintf(stderr, "[nccl_ep] HT handle chunk: rank=%d tokens=%d dispatch=%d combine=%d\n",
                ep_group->env.rank, handle->num_tokens, handle->ht.dispatch_tokens_per_chunk,
                ht_combine_chunk(ep_group, handle->layout));
    }

    const int num_experts = ep_group->config.num_experts;
    const int max_tokens = ep_group->config.max_dispatch_tokens_per_rank;
    const int n_ranks_per_node = ep_group->lsa_team_size;
    const int nNodes = ep_group->rdma_team_size;
    const int experts_per_rank = ep_group->num_local_experts;
    // Routing map is byte-padded per LSA-team: row stride =
    // ceil(experts_per_lsa_team/8) * num_lsa_teams, each team block byte-aligned.
    const int experts_per_lsa_team = n_ranks_per_node * experts_per_rank;
    const int experts_per_lsa_team_packed = (experts_per_lsa_team + 7) / 8;
    const int routing_row_bytes = experts_per_lsa_team_packed * nNodes;
    (void)num_experts;

    // Count-exchange path selector (stable per group/handle); computed once and reused below.
    // Eager sizing and explicit UpdateHandle layout queries retain the scan's
    // early-output contract. Otherwise flat metadata is built inside dispatch.
    if (handle->layout == NCCL_EP_LAYOUT_FLAT) {
        const bool early_layout = layout_info &&
            (layout_info->expert_counters || layout_info->recv_total_counter);
        handle->ht.dispatch_push_count.fused_meta_dispatch =
            !early_layout && !meta_exchange_force_unfused(ep_group);
    }
    const bool count_mode = dispatch_push_count_active(ep_group, handle);
    const bool pull_count = dispatch_pull_count_active(ep_group, handle);
    if (nccl_ep_env_verbose(ep_group->env)) {
        const bool early_layout = layout_info != nullptr &&
            (layout_info->expert_counters != nullptr ||
             (handle->layout != NCCL_EP_LAYOUT_FLAT &&
              (layout_info->src_rank_counters != nullptr || layout_info->expert_offsets != nullptr)) ||
             layout_info->recv_total_counter != nullptr);
        const char* path = "scan";
        const char* reason = "layout or resolved flow is not fused-count capable";
        if (count_mode || pull_count) {
            path = pull_count ? "fused pull-count" : "fused push-count";
            reason = "metadata exchange is fused with dispatch";
            if (early_layout) {
                path = "unfused count";
                reason = "early layout output requested";
            } else if (ep_group->eager_mode) {
                path = "unfused count";
                reason = "eager sizing needs an early recv count";
            } else if (meta_exchange_force_unfused(ep_group)) {
                path = "unfused count";
                reason = "NCCL_EP_HT_COUNT_UNFUSED requested under AUTO";
            }
        } else if (meta_exchange_force_scan(ep_group)) {
            reason = ep_group->config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_FORCE_SCAN ?
                "meta_exchange_policy=FORCE_SCAN" :
                "NCCL_EP_HT_AG_SCAN_MODE requested under AUTO";
        }
        fprintf(stderr, "[nccl_ep] metadata exchange: %s (%s)\n", path, reason);
    }

    // Zero the entire preprocessing zero region (routing, r2a, a2r, ler, ntfe) in one call.
    // Buffers are allocated at max_tokens capacity, so this clears beyond the active num_tokens
    // region — safe because allgather/preprocessing will overwrite the relevant portions.
    // Count mode clears r2a (a2r is unused: single LSA team) plus the LERM and recv count,
    // which dispatch rewrites only for the kept slots: the tail of the LERM and a pre-dispatch
    // count read must not see the previous call's values (scan-mode parity). Pull-count touches
    // none of these buffers: dispatch_pull/combine_push never reference r2a/a2r/LERM, and the
    // one buffer they do share (num_tokens_for_experts) is written by dispatch before combine
    // reads it, so a host-side zero here is never observed.
    if (count_mode) {
        const int padded_max_tokens = nccl_ep::align(max_tokens, 16);
        CUDA_CHECK(cudaMemsetAsync(
            handle->ht.rdma_to_attn_map, 0, (size_t)nNodes * padded_max_tokens * sizeof(bool), stream));
        char* lerm_begin = reinterpret_cast<char*>(handle->ht.local_expert_routing_map);
        char* zero_region_end =
            static_cast<char*>(handle->ht.preprocessing_block) + handle->ht.preprocessing_zero_region_size;
        CUDA_CHECK(cudaMemsetAsync(lerm_begin, 0, static_cast<size_t>(zero_region_end - lerm_begin), stream));
    } else if (!pull_count) {
        CUDA_CHECK(cudaMemsetAsync(
            handle->ht.preprocessing_block, 0, handle->ht.preprocessing_zero_region_size, stream));
    }
    // Pull dispatch consumes the uint16 topk map (produced below) instead of the bitmap;
    // skip the bitmap convert + gather entirely when pull is enabled.
    const bool pull = ht_pull_enabled(ep_group, handle);
    // S2D and the adjacent compact source-position map use all-ones sentinels.
    // Clearing the map also covers receiver-capacity rows outside the live FWD
    // decode range, so BWD skips their gradients and cannot reuse stale positions.
    // Flat pull-push retains S2D for DROP combine; EM pull-push allocates none.
    // Fused flat pull writes every [source token, destination rank] entry,
    // including -1 for unrouted and dropped tokens, before combine can read it.
    // Pull has no compact-wire position buffer, so that path needs no clear.
    const bool rebuilds_flat_s2d = pull_count && handle->layout == NCCL_EP_LAYOUT_FLAT;
    if (handle->ht.preprocessing_s2d_size > 0 && !rebuilds_flat_s2d) {
        CUDA_CHECK(cudaMemsetAsync(
            handle->ht.sparse_to_dense_map,
            0xFF,
            handle->ht.preprocessing_s2d_size,
            stream));
    }

    // Fused pull-count pushes count + topk during dispatch and skips the AllGather-backed scan.
    const bool use_topk_idx_scan = pull && !pull_count && ep_group->ht_buffers.global_topk_idx != nullptr;

    // The routing bitmap is not allocated under pull (the scan reads global_topk_idx),
    // so resolve the send pointer only on the bitmap path.
    uint8_t* global_routing_map = ep_group->ht_buffers.global_routing_map;

    // Count mode skips the bitmap here too, using a count AllGather instead, same as pull
    // dispatch (which scans the order-preserving uint16 topk map).
    // ===== Step 1: Convert sparse topk_idx to bitmap routing map =====
    // Pull modes (scan-topk or pull-count) never build the bitmap and do not allocate
    // global_routing_map, so skip it for any pull path.
    if (!count_mode && !use_topk_idx_scan && !pull) {
        uint8_t* local_routing_send_ptr = global_routing_map + (max_tokens * routing_row_bytes) * ep_group->rank;
        // Pass max_tokens so the kernel zeroes the tail rows in the local send slot;
        // ncclAllGather below ships max_tokens rows and stale tail bits would otherwise
        // be interpreted as live routing by peers.
        // Read topk_idx in the caller's native width; cache it as int32 (expert ids fit int32).
        if (handle->topk_idx.datatype == ncclInt32) {
            nccl_ep::ht::convert_topk_to_routing_map(
                static_cast<const int32_t*>(handle->topk_idx.data),
                local_routing_send_ptr,
                static_cast<int32_t*>(handle->ht.topk_idx),
                handle->num_tokens,
                max_tokens,
                handle->num_topk,
                experts_per_lsa_team,
                experts_per_lsa_team_packed,
                routing_row_bytes,
                stream);
        } else {
            nccl_ep::ht::convert_topk_to_routing_map(
                static_cast<const int64_t*>(handle->topk_idx.data),
                local_routing_send_ptr,
                static_cast<int32_t*>(handle->ht.topk_idx),
                handle->num_tokens,
                max_tokens,
                handle->num_topk,
                experts_per_lsa_team,
                experts_per_lsa_team_packed,
                routing_row_bytes,
                stream);
        }

        // ===== Step 2: Allgather bitmap routing maps =====
        NCCL_CHECK_RESULT(ncclAllGather(
            local_routing_send_ptr,
            global_routing_map,
            static_cast<size_t>(max_tokens) * routing_row_bytes,
            ncclUint8,
            ep_group->comm,
            stream));
    }
    // Count mode caches topk_idx inside build_count_metadata, so no separate copy here.
    // The cache stores expert ids as int32 regardless of the caller's native width.
    // TODO: narrow to int16 once the device receiver read is width-parametrized.

    // Pull dispatch: produce + gather the order-preserving uint16 topk map (row stride =
    // num_topk); the pull scan consumes this instead of the bitmap. The pack kernel also
    // writes a handle-local snapshot into handle->ht.topk_idx for push combine (see its
    // field comment).
    if (use_topk_idx_scan) {
        EP_HOST_ASSERT(handle->num_topk <= MAX_NUM_TOPK);
        // uint16 topk map: expert ids are packed as uint16, and kTopkIdxInvalid
        // (0xFFFF) marks empty slots, so the id space must stay below it.
        EP_HOST_ASSERT(ep_group->config.num_experts <= kTopkIdxInvalid);
        const size_t topk_idx_rank_stride = static_cast<size_t>(max_tokens) * handle->num_topk;
        uint16_t* topk_idx_send_ptr =
            ep_group->ht_buffers.global_topk_idx + topk_idx_rank_stride * ep_group->rank;
        assert(handle->ht.topk_idx != nullptr);
        uint16_t* topk_idx_snapshot = static_cast<uint16_t*>(handle->ht.topk_idx);
        if (handle->topk_idx.datatype == ncclInt32) {
            nccl_ep::ht::pack_topk_idx(
                static_cast<const int32_t*>(handle->topk_idx.data), topk_idx_send_ptr, topk_idx_snapshot,
                handle->num_tokens, max_tokens, handle->num_topk, stream);
        } else {
            nccl_ep::ht::pack_topk_idx(
                static_cast<const int64_t*>(handle->topk_idx.data), topk_idx_send_ptr, topk_idx_snapshot,
                handle->num_tokens, max_tokens, handle->num_topk, stream);
        }
        // AllGather moves raw bytes; NCCL has no uint16 type, so ship as uint8.
        NCCL_CHECK_RESULT(ncclAllGather(
            topk_idx_send_ptr, ep_group->ht_buffers.global_topk_idx,
            topk_idx_rank_stride * sizeof(uint16_t), ncclUint8, ep_group->comm, stream));
    }

    // ===== Step 3: Run metadata_preprocessing =====
    const bool expert_major = (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);

    // layout_info->expert_counters: per-expert counts (HT flat unpadded int32; EM padded int32/64).
    // layout_info->expert_offsets: EM-only per-expert offsets (int32/64).
    const ncclEpTensor_t* recv_expert_offsets_tensor = layout_info ? tensor_ptr(layout_info->expert_offsets) : nullptr;
    auto check_int32_or_int64 = [&](const ncclEpTensor_t* t, const char* name) {
        assert(t->ndim == 1 && "tensor must be 1D");
        assert((t->datatype == ncclInt32 || t->datatype == ncclInt64) && "tensor must be ncclInt32 or ncclInt64");
        assert(
            t->sizes[0] >= static_cast<size_t>(ep_group->num_local_experts) &&
            "tensor size must be >= num_local_experts");
        assert(t->data != nullptr && "tensor data must not be null");
        (void)name;
    };
    // Caller must use the same int dtype across the 3 preprocessing output tensors.
    bool out_is_int64 = true;
    bool out_dtype_set = false;
    auto track_out_dtype = [&](const ncclEpTensor_t* t) {
        const bool is64 = (t->datatype == ncclInt64);
        if (!out_dtype_set) {
            out_is_int64 = is64;
            out_dtype_set = true;
        } else assert(is64 == out_is_int64 && "all preprocessing int output tensors must share dtype");
    };
    void* padded_out_counts = nullptr;
    if (expert_major && recv_expert_counter != nullptr) {
        check_int32_or_int64(recv_expert_counter, "expert_counters");
        padded_out_counts = recv_expert_counter->data;
        track_out_dtype(recv_expert_counter);
    }
    void* out_offsets = nullptr;
    bool out_offsets_has_total = false;
    if (expert_major && recv_expert_offsets_tensor != nullptr) {
        check_int32_or_int64(recv_expert_offsets_tensor, "expert_offsets");
        out_offsets = recv_expert_offsets_tensor->data;
        out_offsets_has_total = ht_em_expert_offsets_has_total(recv_expert_offsets_tensor, ep_group->num_local_experts);
        track_out_dtype(recv_expert_offsets_tensor);
    }

    // EM: counts/offsets buffers live in handle_mem (wired by ht_init_handle).
    // FLAT: authoritative counts go to caller's recv_expert_counter when provided.
    int32_t* per_expert_counts_device = nullptr;
    if (expert_major) {
        per_expert_counts_device = handle->ht.per_expert_counts_active;
    } else if (recv_expert_counter != nullptr) {
        ncclEpTensor_t recv_expert_counter_local;
        const ncclEpTensor_t* resolved_recv_expert_counter;
        NCCLCHECK(resolveTensorWindowBinding(
            ep_group,
            recv_expert_counter,
            &recv_expert_counter_local,
            0,
            &resolved_recv_expert_counter));
        if (resolved_recv_expert_counter->data == nullptr) {
            fprintf(stderr, "NCCL EP: HT flat expert_counters data must not be null\n");
            return ncclInvalidArgument;
        }
        per_expert_counts_device = static_cast<int32_t*>(resolved_recv_expert_counter->data);
    }
    // ht.expert_token_offsets is already the handle_mem slot for EM; FLAT path never reads it.

    // layout_info->recv_total_counter: scalar total recv tokens (size 1, int32/64), written by metadata.
    void* recv_total_counter = nullptr;
    {
        const ncclEpTensor_t* recv_total_counter_tensor =
            layout_info ? tensor_ptr(layout_info->recv_total_counter) : nullptr;
        if (recv_total_counter_tensor != nullptr) {
            assert(recv_total_counter_tensor->ndim == 1);
            assert(recv_total_counter_tensor->sizes[0] >= 1);
            assert(
                recv_total_counter_tensor->datatype == ncclInt32 || recv_total_counter_tensor->datatype == ncclInt64);
            assert(recv_total_counter_tensor->data != nullptr);
            recv_total_counter = recv_total_counter_tensor->data;
            track_out_dtype(recv_total_counter_tensor);
        }
    }

    // Zero the EM-unfused dup-group counter before scan (when allocated).
    if (handle->ht.emuf_group_count != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(handle->ht.emuf_group_count, 0, sizeof(int32_t), stream));
    }

    const bool em_permute_active = em_local_permute_enabled(ep_group, handle);
    // Overflow-drop EM-permute: zero the caller's counter buffer here so the scan's
    // per-block atomicAdd of the post-drop delivered count has a race-free base.
    if (expert_major && em_permute_active && ep_group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP &&
        per_expert_counts_device != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(per_expert_counts_device, 0, experts_per_rank * sizeof(int32_t), stream));
    }
    const int max_recv_tpr = handle->ht.recv_row_limit;

    if (count_mode) {
        return ht_update_handle_count_mode(
            ep_group, handle, out_is_int64, padded_out_counts, out_offsets, out_offsets_has_total, recv_total_counter,
            per_expert_counts_device, max_recv_tpr, stream);
    }
    if (pull_count) {
        return ht_update_handle_pull_count_mode(
            ep_group, handle, out_is_int64, padded_out_counts, out_offsets, out_offsets_has_total, recv_total_counter,
            per_expert_counts_device, max_recv_tpr, stream, false);
    }

    // ImportHandle reconstructs host state without reading the device buffer.
    // Preserve a dispatch-ready local histogram even when this handle used scan
    // to answer an early layout query. Imported FWD may then rebuild the same
    // deterministic flat rows; BWD uses the already-saved per-token maps.
    if (handle->layout == NCCL_EP_LAYOUT_FLAT && !ep_group->eager_mode &&
        !meta_exchange_force_unfused(ep_group)) {
        if (dispatch_pull_count_capable(ep_group, handle->layout)) {
            NCCLCHECK(ht_update_handle_pull_count_mode(ep_group, handle, false, nullptr, nullptr, false,
                nullptr, nullptr, max_recv_tpr, stream, /*stage_only=*/true));
        }
    }

    NCCLCHECK(
        nccl_ep::ht::call_metadata_preprocessing(
            global_routing_map,
            // S2D is retained for flat DROP combine; pull does not need LERM.
            handle->ht.sparse_to_dense_map,
            handle->ht.rdma_to_attn_map,
            handle->ht.rdma_to_attn_map_wo_drop,
            handle->ht.attn_to_rdma_map,
            handle->ht.token_rank_mask,
            handle->ht.num_tokens_for_experts,
            pull ? nullptr : handle->ht.local_expert_routing_map,
            per_expert_counts_device,
            handle->ht.preprocessing_scan_tmp,
            ep_group->rdma_rank,
            ep_group->lsa_rank,
            max_tokens,
            nNodes,
            n_ranks_per_node,
            experts_per_rank,
            expert_major,
            expert_major ? handle->ht.expert_token_offsets : nullptr,
            padded_out_counts,
            out_offsets,
            out_offsets_has_total,
            expert_major ? handle->ht.dispatch_output_per_expert_alignment : size_t(0),
            // Remap kernel writes authoritative per-expert counts (scan overcounts secondary hits).
            expert_major ? per_expert_counts_device : nullptr,
            expert_major ? handle->num_topk : 0,
            recv_total_counter,
            out_is_int64,
            max_recv_tpr,
            handle->ht.emuf_group_buf,
            handle->ht.emuf_group_count,
            handle->ht.emuf_group_stride,
            handle->ht.emuf_max_groups,
            ep_group->preprocess_num_sms,
            // EM cooperative scan scratch carved from ep_workspace.
            expert_major ? ep_group->ep_workspace : nullptr,
            // EM-permute mode: FLAT scan replaces scan_em and writes the unified
            // sparse_to_dense_map (now FLAT-shaped) + FLAT-shape LERM; em_scan_kernel
            // runs only for EM-only offsets / counts / alignment.
            em_permute_active,
            // EM-permute bridge: scan_impl_flat fills token_to_recv_slot with the FLAT
            // recv slot per global token, and em_scan_kernel consumes it to
            // populate the recv-indexed em_slot table.
            em_permute_active ? handle->ht.token_to_recv_slot : nullptr,
            em_permute_active ? handle->ht.flat2em_slot_map : nullptr,
            (em_permute_active || pull) ? handle->num_topk : 0,
            ep_group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP,
            // Inverse recv-slot map: consumed by pull dispatch and push combine.
            pull ? handle->ht.recv_slot_to_src : nullptr,
            // Pull dispatch: scan emits the source top-k position of each hit for weights.
            pull ? handle->ht.srcpos_map : nullptr,
            // Pull dispatch: order-preserving uint16 topk map consumed by the scan instead
            // of the bitmap. Both gated on pull (em-permute single-team path).
            ep_group->ht_buffers.global_topk_idx,
            pull,
            stream));

    return ncclSuccess;
}

ncclResult_t ncclEpCreateHandle(
    ncclEpHandle_t* out_handle,
    ncclEpGroup_t ep_group,
    ncclEpLayout_t layout,
    const ncclEpTensor_t* topk_idx,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpHandleConfig_t* config,
    cudaStream_t stream) {
    if (out_handle == nullptr) {
        return ncclInvalidArgument;
    }
    *out_handle = nullptr;
    // Validate dimensions before reading sizes[1] to initialize the handle.
    // UpdateHandle performs the same routing checks before replacing state.
    if (!tensorIsInitialised(topk_idx) || topk_idx->ndim != 2 || topk_idx->sizes == nullptr ||
        (!tensorIsEmpty(topk_idx) && !tensorHasBinding(topk_idx)) ||
        (topk_idx->datatype != ncclInt32 && topk_idx->datatype != ncclInt64) ||
        topk_idx->sizes[1] == 0 ||
        topk_idx->sizes[1] > static_cast<size_t>(std::numeric_limits<int>::max())) {
        fprintf(stderr, "ncclEpCreateHandle: routing must be an initialized 2D int32 or int64 tensor with a valid top-k width\n");
        return ncclInvalidArgument;
    }
    if (layout_info != nullptr) {
        EP_VALIDATE_STRUCT(layout_info, NCCL_EP_LAYOUT_INFO);
    }
    // Propagate validation errors (e.g. unsupported eager-mode combinations)
    // instead of exiting the process.
    NCCLCHECK(ncclEpInitHandle(
        out_handle,
        ep_group,
        layout,
        config,
        static_cast<int>(topk_idx->sizes[1]),
        /*handle_mem=*/nullptr));
    const ncclResult_t result = ncclEpUpdateHandle(*out_handle, topk_idx, layout_info, stream);
    if (result != ncclSuccess) {
        ncclEpHandleDestroy(*out_handle);
        *out_handle = nullptr;
    }
    return result;
}

static bool storeDevicePointer(ncclEpGroup_t group, const void* pointer) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, pointer) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeDevice && attr.device == group->cuda_device_id;
}

static ncclResult_t bindStoreWindow(
    ncclEpGroup_t group, ncclWindow_t window, size_t bytes, size_t required, size_t alignment,
    const char* name, dev::DevWindow& binding) {
    if (window == nullptr || bytes == 0 || bytes < required) {
        fprintf(stderr, "ncclEpPrepareDevHandle: %s requires at least %zu bytes\n", name, required);
        return ncclInvalidArgument;
    }
    void* base = nullptr;
    NCCLCHECK(ncclWinGetUserPtr(group->comm, window, &base));
    if (base == nullptr || reinterpret_cast<uintptr_t>(base) % alignment != 0 || !storeDevicePointer(group, base)) {
        fprintf(stderr, "ncclEpPrepareDevHandle: %s requires a %zu-byte aligned device address\n", name, alignment);
        return ncclInvalidArgument;
    }
    void* last = nullptr;
    // The host LSA lookup checks the offset against the NCCL registration.
    NCCLCHECK(ncclGetLsaDevicePointer(window, bytes - 1, group->lsa_rank, &last));
    if (last == nullptr) {
        return ncclInvalidArgument;
    }
    binding = {window, base};
    return ncclSuccess;
}

static ncclResult_t bindStoreTensor(
    ncclEpGroup_t group, const ncclEpTensor_t* tensor, ncclDataType_t datatype,
    size_t waves, std::initializer_list<size_t> dimensions, const char* name, void*& data) {
    const bool has_wave_dim = waves > 1;
    if (!tensorIsInitialised(tensor) || tensor->ndim != dimensions.size() + has_wave_dim || tensor->sizes == nullptr ||
        tensor->datatype != datatype || (has_wave_dim && tensor->sizes[0] != waves) ||
        !std::equal(dimensions.begin(), dimensions.end(), tensor->sizes + has_wave_dim)) {
        fprintf(stderr, "ncclEpPrepareDevHandle: invalid datatype or shape for %s\n", name);
        return ncclInvalidArgument;
    }
    size_t bytes = waves * ncclTypeSize(datatype);
    for (auto dim : dimensions) {
        if (dim != 0 && bytes > SIZE_MAX / dim) {
            return ncclInvalidArgument;
        }
        bytes *= dim;
    }
    if (bytes == 0) {
        data = nullptr;
        return ncclSuccess;
    }
    void* base = tensor->data;
    if (tensor->win_hdl != nullptr) {
        dev::DevWindow window{};
        if (tensor->win_offset > SIZE_MAX - bytes) {
            return ncclInvalidArgument;
        }
        NCCLCHECK(bindStoreWindow(group, tensor->win_hdl, tensor->win_offset + bytes, 1, 1, name, window));
        base = static_cast<uint8_t*>(window.base) + tensor->win_offset;
        if (tensor->data != nullptr && tensor->data != base) {
            return ncclInvalidArgument;
        }
    }
    if (base == nullptr || reinterpret_cast<uintptr_t>(base) % ncclTypeSize(datatype) != 0) {
        return ncclInvalidArgument;
    }
    if (!storeDevicePointer(group, base)) {
        return ncclInvalidArgument;
    }
    data = base;
    return ncclSuccess;
}

static ncclResult_t agreeStorePreparation(
    ncclEpGroup_t group, ncclResult_t local, EpPreparedDeviceHandle& record) {
    auto& d = record.descriptor;
    const auto& b = record.binding;
    const auto stream = group->dev_prepare_stream;
    const uint64_t fields[] = {
        static_cast<uint64_t>(d.dispatch_algo), static_cast<uint64_t>(d.combine_kernel),
        // Mixed-source ranks may choose different senders. Every receiver
        // must decode the same header protocol and source tag.
        static_cast<uint64_t>(d.cft[0].mixedSources ? 2 : d.cft[0].countedPayload),
        static_cast<uint64_t>(d.cft[0].lamportHdr),
        d.dispatch_cft, d.cft[0].parityOff, d.cft[0].outputOffset, d.cft[0].scaleOutputOffset,
        static_cast<uint64_t>(d.layout), static_cast<uint64_t>(d.hidden), static_cast<uint64_t>(d.num_topk),
        static_cast<uint64_t>(d.dispatch_in_datatype), static_cast<uint64_t>(d.return_in_datatype),
        static_cast<uint64_t>(d.dispatch_quant), static_cast<uint64_t>(d.combine_quant),
        static_cast<uint64_t>(d.scales_per_token), d.streaming_return, d.recv_tile_tokens, d.waves_in_flight,
        static_cast<uint64_t>(b.gin_contexts), b.workspace_layout.total_bytes,
        record.workspace_begin, record.recovery_offset, record.window_bytes, group->rdma_buffer_size_alloc,
        static_cast<uint64_t>(d.recv_out_policy), static_cast<uint64_t>(d.scale_datatype),
        static_cast<uint64_t>(d.topk_weights_datatype),
        d.zero_copy, d.zero_copy != 0 ? d.wave_window_strides.recv_out_slot_bytes : 0,
        static_cast<uint64_t>(d.dispatch.combineLsaThreshold),
        d.variant.records_dst ? d.wave_window_strides.return_in_slot_bytes : 0,
        d.dispatch_algo == dev::ll::LlDispatchAlgo::kHierarchical && d.lsa_shared_stride_per_warp != 0,
        d.recv_out_scales_window != nullptr, d.recv_out_scales_offset,
    };
    constexpr size_t field_count = sizeof(fields) / sizeof(fields[0]);
    static_assert(field_count == kDevPrepareVoteFields + kDevPrepareScaleFields);
    uint64_t vote[kDevPrepareVoteWords]{};
    vote[0] = UINT64_MAX - local;
    for (size_t i = 0; i < field_count; ++i) {
        vote[1 + 2 * i] = fields[i];
        vote[2 + 2 * i] = ~fields[i];
    }
    if (cudaMemcpyAsync(group->dev_prepare_vote, vote, sizeof(vote), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    NCCLCHECK(ncclAllReduce(
        group->dev_prepare_vote, group->dev_prepare_vote, kDevPrepareVoteWords, ncclUint64, ncclMin, group->comm, stream));
    if (cudaMemcpyAsync(vote, group->dev_prepare_vote, sizeof(vote), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    if (vote[0] != UINT64_MAX) {
        return static_cast<ncclResult_t>(UINT64_MAX - vote[0]);
    }
    for (size_t i = 0; i < kDevPrepareVoteFields; ++i) {
        if (vote[1 + 2 * i] != ~vote[2 + 2 * i]) {
            fprintf(stderr, "ncclEpPrepareDevHandle: ranks selected incompatible general LL plans\n");
            return ncclInvalidUsage;
        }
    }
    // Direct scale writes require a common window binding and offset.
    for (size_t i = kDevPrepareVoteFields; i < field_count; ++i) {
        if (vote[1 + 2 * i] != ~vote[2 + 2 * i]) {
            if (d.dispatch_cft && d.zero_copy) {
                fprintf(stderr, "ncclEpPrepareDevHandle: CFT direct scale windows differ between ranks\n");
                return ncclInvalidUsage;
            }
            d.recv_out_scales_window = nullptr;
            d.recv_out_scales_offset = 0;
            d.wave_window_strides.recv_out_scales_slot_bytes = 0;
            break;
        }
    }
    return ncclSuccess;
}

static bool storeRowType(ncclDataType_t type, ncclEpDevRowType_t& row) {
    switch (type) {
        case ncclBfloat16: row = NCCL_EP_DEV_ROW_BF16; return true;
        case ncclFloat16: row = NCCL_EP_DEV_ROW_FP16; return true;
        case ncclFloat32: row = NCCL_EP_DEV_ROW_FP32; return true;
        case ncclFloat8e4m3:
        case ncclFloat8e5m2: row = NCCL_EP_DEV_ROW_FP8; return true;
        case ncclFloat4x2: row = NCCL_EP_DEV_ROW_FP4; return true;
        default: return false;
    }
}

static ncclResult_t planStoreFormats(
    const ncclEpDevHandleConfig_t& c, EpPreparedDeviceHandle& record, size_t& data_bytes, size_t& scale_bytes) {
    auto& d = record.descriptor;
    auto& info = record.info;
    if (!storeRowType(c.dispatch_in_datatype, info.dispatch_row_type) ||
        !storeRowType(c.return_in_datatype, info.combine_row_type) ||
        info.combine_row_type > NCCL_EP_DEV_ROW_FP32 || c.combine_out_datatype != c.return_in_datatype ||
        c.hidden == 0 || c.hidden % 16 != 0 || c.hidden > INT_MAX / 8 || c.dispatch_round_scale > 1) {
        return ncclInvalidArgument;
    }
    d.dispatch_in_datatype = c.dispatch_in_datatype;
    d.recv_out_datatype = c.dispatch_in_datatype;
    d.return_in_datatype = c.return_in_datatype;
    d.combine_out_datatype = c.combine_out_datatype;
    d.dispatch_quant = c.dispatch_quant;
    d.combine_quant = c.combine_quant;
    d.dispatch_round_scale = c.dispatch_round_scale;
    d.scale_datatype = ncclFloat32;
    data_bytes = c.hidden * ncclTypeSize(c.dispatch_in_datatype);
    switch (c.dispatch_quant) {
        case NCCL_EP_DISP_QUANT_NONE:
            if (c.dispatch_in_scales != nullptr) {
                return ncclInvalidArgument;
            }
            break;
        case NCCL_EP_DISP_QUANT_FWD: {
            const auto* scales = c.dispatch_in_scales;
            if (!tensorIsInitialised(scales) || scales->ndim != 2 || scales->sizes == nullptr ||
                scales->sizes[1] == 0 || scales->sizes[1] > INT_MAX) {
                return ncclInvalidArgument;
            }
            const size_t scale_size = ncclTypeSize(scales->datatype);
            if (scale_size == 0 || scales->sizes[1] > INT_MAX / scale_size) {
                return ncclInvalidArgument;
            }
            d.scale_datatype = scales->datatype;
            d.scales_per_token = static_cast<int>(scales->sizes[1]);
            scale_bytes = scales->sizes[1] * scale_size;
            if (scale_bytes % dev::ll::kStoreTmaAlignment != 0) {
                return ncclInvalidArgument;
            }
            break;
        }
        case NCCL_EP_DISP_QUANT_DS_FP8E3M4:
            if (c.dispatch_in_datatype != ncclBfloat16 || c.dispatch_in_scales != nullptr ||
                c.hidden % (4 * nccl_ep::kDsFp8E3M4ElementsPerScale) != 0) {
                return ncclInvalidArgument;
            }
            d.recv_out_datatype = ncclFloat8e4m3;
            d.scales_per_token = c.hidden / nccl_ep::kDsFp8E3M4ElementsPerScale;
            data_bytes = c.hidden;
            scale_bytes = static_cast<size_t>(d.scales_per_token) * sizeof(float);
            break;
        default:
            return ncclInvalidArgument;
    }
    if (c.dispatch_round_scale != 0 && c.dispatch_quant != NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        return ncclInvalidArgument;
    }
    if (c.combine_quant == NCCL_EP_COMB_QUANT_NVFP4) {
#if NCCL_EP_HAS_CUDA_FP4_TYPES
        if (c.return_in_datatype != ncclBfloat16 || c.hidden % 64 != 0) {
            return ncclInvalidArgument;
        }
#else
        return ncclInvalidUsage;
#endif
    } else if (c.combine_quant != NCCL_EP_COMB_QUANT_NONE || c.return_in_scales != nullptr) {
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

static ncclResult_t bindStoreOutputs(
    ncclEpGroup_t group, const ncclEpDevHandleConfig_t& c, ncclEpDevHandle& d) {
    const size_t waves = d.waves_in_flight;
    const size_t ranks = d.num_ranks;
    const size_t capacity = d.max_tokens_per_rank;
    const size_t topk = d.num_topk;
    const size_t experts = d.num_local_experts;
    const size_t scales = d.scales_per_token;
    const bool rank_major = d.layout == NCCL_EP_LAYOUT_RANK_MAJOR;
    const size_t blocks = rank_major ? ranks : experts;
    const size_t rows_per_block = rank_major ? capacity : ranks * capacity;
    void* ptr = nullptr;
    if ((rank_major && c.recv_expert_token_counts != nullptr) ||
        (!rank_major && (c.recv_topk_idx != nullptr || c.recv_topk_weights != nullptr ||
                         c.recv_topk_idx_type != NCCL_EP_EXPERT_ID_AUTO))) {
        fprintf(stderr, "ncclEpPrepareDevHandle: receive metadata does not match the parent layout\n");
        return ncclInvalidArgument;
    }
    if (rank_major) {
        NCCLCHECK(bindStoreTensor(group, c.recv_topk_idx, ncclInt32, waves, {ranks, capacity, topk},
                                  "recv_topk_idx", ptr));
        d.recv_topk_idx = static_cast<int32_t*>(ptr);
        NCCLCHECK(bindStoreTensor(group, c.recv_topk_weights, d.topk_weights_datatype, waves, {ranks, capacity, topk},
                                  "recv_topk_weights", d.recv_topk_weights));
    } else {
        NCCLCHECK(bindStoreTensor(group, c.recv_expert_token_counts, ncclInt32, waves, {experts},
                                  "recv_expert_token_counts", ptr));
        d.recv_expert_token_counts = static_cast<int*>(ptr);
    }
    if (c.recv_rank_token_counts != nullptr) {
        NCCLCHECK(bindStoreTensor(group, c.recv_rank_token_counts, ncclInt32, waves, {ranks},
                                  "recv_rank_token_counts", ptr));
        d.recv_rank_token_counts = static_cast<int*>(ptr);
    }
    if (scales != 0 && c.recv_out_policy == NCCL_EP_DEV_RECV_OUT_CONTIGUOUS) {
        NCCLCHECK(bindStoreTensor(group, c.recv_out_scales, d.scale_datatype, waves, {blocks, rows_per_block, scales},
                                  "recv_out_scales", d.recv_out_scales));
        if (reinterpret_cast<uintptr_t>(d.recv_out_scales) % dev::ll::kStoreTmaAlignment != 0) {
            return ncclInvalidArgument;
        }
        if (d.zero_copy != 0 && c.recv_out_scales->win_hdl != nullptr) {
            d.recv_out_scales_window = c.recv_out_scales->win_hdl;
            d.recv_out_scales_offset = c.recv_out_scales->win_offset;
            d.wave_window_strides.recv_out_scales_slot_bytes =
                blocks * rows_per_block * scales * ncclTypeSize(d.scale_datatype);
        }
    } else if (c.recv_out_scales != nullptr) {
        return ncclInvalidArgument;
    }
    if (c.return_in_scales != nullptr) {
        NCCLCHECK(bindStoreTensor(group, c.return_in_scales, ncclFloat32, waves, {blocks, rows_per_block, 1},
                                  "return_in_scales", ptr));
        d.return_in_scales = static_cast<const float*>(ptr);
    }
    return ncclSuccess;
}

// Workspace sizes must match across ranks even when their CTA placements
// differ. Reserve channel flags from the common shape, then check local TMA fit.
static unsigned storeChannelGroupWarps(const ncclEpDevHandle& d) {
    namespace smem = ll::combine_smem;
    const int elem_bytes = ncclTypeSize(d.return_in_datatype);
    const int unrolls = dev::ll::universalStoreRecvUnrolls(d.hidden, elem_bytes);
    const size_t row_bytes = static_cast<size_t>(d.hidden) * elem_bytes;
    if (unrolls == 0 || smem::recv_padded_hidden_int4(d.hidden, elem_bytes) * sizeof(int4) != row_bytes ||
        smem::padded_hidden_int4(d.hidden, elem_bytes) * sizeof(int4) != row_bytes) {
        return 0;
    }
    return smem::recv_decode_warps_at(d.hidden, elem_bytes, unrolls) + smem::kNumRecvTmaWarps;
}

static ncclResult_t planStoreDispatch(
    ncclEpGroup_t group, ncclEpDevHandle& d, bool prefer_lsa, unsigned requested_threads) {
    d.variant.dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_GENERAL;
    const bool forced_hier = nccl_ep_env_flag_on(group->env.ll_hier_dispatch);
    const bool eligible_hier = !d.dispatch_cft && group->ll_hier.numLogicalCtas != 0 && !d.nvlink_only &&
        d.layout == NCCL_EP_LAYOUT_RANK_MAJOR && d.dispatch_quant == NCCL_EP_DISP_QUANT_NONE &&
        d.dispatch_in_datatype == ncclBfloat16 && d.hidden % nccl_ep::kBf16PerInt4 == 0 &&
        d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_CONTIGUOUS && d.recv_tile_tokens == 0 &&
        d.streaming_return == NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY;
    if (forced_hier && !eligible_hier) {
        fprintf(stderr, "ncclEpPrepareDevHandle: hierarchical Dispatch needs unquantized BF16 rank-major "
                        "contiguous receive, whole-wave Return and a supported FULL GIN topology\n");
        return ncclInvalidUsage;
    }
    if (eligible_hier && (forced_hier || ll::llUseHierarchicalDispatch(
            group->nMaxRanks / group->lsa_team_size, group->lsa_team_size, d.max_tokens_per_rank,
            d.num_experts, d.num_topk, uint64_t(d.hidden) * ncclTypeSize(ncclBfloat16),
            group->ll_gin_contexts_restricted))) {
        d.dispatch_algo = dev::ll::LlDispatchAlgo::kHierarchical;
        d.variant.dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL;
        return ncclSuccess;
    }
    const auto mode = resolve_dispatch_lsa_mode(group->env);
    if (d.dispatch_cft) {
        if (!d.nvlink_only || group->num_attn_ranks != 0 || d.rank_mask != nullptr) {
            fprintf(stderr, "ncclEpPrepareDevHandle: CFT requires unmasked NVLink peers and no attention ranks\n");
            return ncclInvalidUsage;
        }
        // The Host selector admits direct output precisely for its LSA CFT kernel.
        if (ll::ll_cft_zero_copy_supported(d.nvlink_only, d.dispatch_quant, d.layout, mode, d.hidden,
                                           d.dispatch_in_datatype, nccl_ep_env_flag_not_off(group->env.ll_cft_lsa))) {
            d.dispatch_algo = dev::ll::LlDispatchAlgo::kCftRmLsa;
            d.variant.dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA;
            return ncclSuccess;
        }
        const bool plain = d.dispatch_quant == NCCL_EP_DISP_QUANT_NONE &&
            (d.dispatch_in_datatype == ncclBfloat16 || d.dispatch_in_datatype == ncclFloat16);
        const size_t scale_bytes = dev::ll::generalCftScaleBytes(d.hidden);
        const bool forwarded = d.dispatch_quant == NCCL_EP_DISP_QUANT_FWD && d.dispatch_in_datatype == ncclFloat8e4m3 &&
            (d.scale_datatype == ncclUint8 || d.scale_datatype == ncclFloat32) && scale_bytes != 0 &&
            d.scales_per_token * ncclTypeSize(d.scale_datatype) == scale_bytes;
        if (!plain && !forwarded) {
            fprintf(stderr, "ncclEpPrepareDevHandle: general CFT requires BF16, FP16 or forwarded E4M3 "
                            "with an aligned row of hidden/32 UINT8 or hidden/128 FP32 scales\n");
            return ncclInvalidUsage;
        }
        const size_t bytes = plain ? static_cast<size_t>(d.hidden) * ll::kCftElementBytes : d.hidden + scale_bytes;
        const size_t header = ll::get_dispatch_hdr_sz(d.num_topk, d.layout);
        const size_t scratch = 2 * (nccl_ep::align<size_t>(header, 128) + bytes) +
            nccl_ep::align<size_t>(d.num_ranks * sizeof(uint32_t), 16) + ll::kCftDestScratchBytes;
        if (scratch > static_cast<size_t>(group->max_dynamic_smem)) {
            fprintf(stderr, "ncclEpPrepareDevHandle: CFT Dispatch requires %zu shared bytes per CTA\n", scratch);
            return ncclInvalidUsage;
        }
        d.dispatch_shared_memory_bytes = scratch;
        d.variant.dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT;
        return ncclSuccess;
    }
    const bool automatic = !group->env.dispatch_lsa.is_set;
    if ((automatic && !prefer_lsa) || mode == ll::NcclEpDispatchLsaMode::kUniversal) {
        return ncclSuccess;
    }
    const size_t bytes = static_cast<size_t>(d.hidden) * ncclTypeSize(d.dispatch_in_datatype);
    if (!d.nvlink_only || group->num_attn_ranks != 0 || bytes % dev::ll::kStoreTmaTileBytes != 0) {
        if (automatic) {
            return ncclSuccess;
        }
        fprintf(stderr, "ncclEpPrepareDevHandle: requested LSA Dispatch requires NVLink, "
                        "complete warp tiles and no separate attention ranks\n");
        return ncclInvalidUsage;
    }
    if (mode == ll::NcclEpDispatchLsaMode::kTma) {
        namespace smem = ll::dispatch_tma_smem;
        int quant_warps = 0;
        if (d.dispatch_quant == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
            const auto& option = group->env.ll_tma_quant_warps;
            const auto workers = option.is_set ? option.value.ul : smem::kMinQuantWarps;
            if (workers < smem::kMinQuantWarps || workers > smem::kMaxQuantWarps) {
                fprintf(stderr, "ncclEpPrepareDevHandle: %s must be %d..%d (got %lu)\n", option.name,
                        smem::kMinQuantWarps, smem::kMaxQuantWarps, workers);
                return ncclInvalidArgument;
            }
            quant_warps = static_cast<int>(workers);
        }
        const unsigned required = smem::kControlWarps + quant_warps + smem::kCleanupWarps;
        if (automatic && requested_threads != 0 && requested_threads < required * dev::kThreadsPerWarp) {
            return ncclSuccess;
        }
        // DS-FP8 compacts in place. Forwarded scales follow the input in every stage.
        const size_t stage_data = bytes + (d.dispatch_quant == NCCL_EP_DISP_QUANT_FWD ?
            static_cast<size_t>(d.scales_per_token) * ncclTypeSize(d.scale_datatype) : 0);
        smem::DispatchTmaSmemConfig config{};
        if (stage_data <= static_cast<size_t>(group->max_dynamic_smem)) {
            config = smem::choose_config(
                static_cast<int>(stage_data), ll::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(d.num_topk),
                group->max_dynamic_smem - smem::kStaticSmemBytes, d.num_ranks);
        } else if (!automatic) {
            fprintf(stderr, "ncclEpPrepareDevHandle: TMA input and scales exceed the shared-memory budget\n");
            return ncclInvalidArgument;
        }
        if (config.feasible) {
            d.dispatch_algo = dev::ll::LlDispatchAlgo::k2SidedRmLsaTma;
            d.variant.dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA;
            d.tma_quant_warps = quant_warps;
            d.dev_slot.dispatch_stages = config.num_stages;
            d.dispatch_shared_memory_bytes = config.dynamic_smem_bytes;
            return ncclSuccess;
        }
        if (!automatic) {
            fprintf(stderr, "ncclEpPrepareDevHandle: no TMA stage fits the Dispatch shared-memory budget\n");
            return ncclInvalidUsage;
        }
        // The Host selector keeps the same wire and uses SIMT if no stage fits.
    }
    d.dispatch_algo = dev::ll::LlDispatchAlgo::k2SidedRmLsa;
    d.variant.dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT;
    return ncclSuccess;
}

// The sender is selected per rank. Mixed-source capability is group-wide,
// including ordinary senders receiving compact messages from smaller batches.
static ncclResult_t planCompactCft(
    ncclEpGroup_t group, EpPreparedDeviceHandle& record, int tokens, size_t payload) {
    auto& d = record.descriptor;
    const auto settings = resolve_ll_cft_dispatch_settings(group->env);
    const bool shape = ll::ll_lsa_cft_compact_shape(
        d.num_topk, d.num_experts, d.num_ranks, group->device_sm, group->device_sm_count);
    const bool selectable = ll::ll_lsa_cft_compact_selectable(shape, d.zero_copy, d.num_topk, settings.countedMaxTokens);
    const bool mixed = ll::ll_lsa_cft_mixed_sources(shape, d.zero_copy, d.num_topk, settings.countedMaxTokens,
        ll::ll_lsa_cft_mixed_sources_requested(settings.mixedSources, d.max_tokens_per_rank, d.num_topk,
            d.num_ranks, settings.countedMaxTokens, payload, settings.countedMaxBytes,
            settings.minCtas, settings.tailFillCtas));
    const bool compact = ll::ll_lsa_cft_use_compact_kernel(
        selectable, tokens, d.num_topk, d.num_ranks, settings.countedMaxTokens, payload, settings.countedMaxBytes);
    if (!mixed && !compact) {
        return ncclSuccess;
    }
    const bool lamport = nccl_ep_env_flag_on(group->env.ll_cft_lamport_hdr);
    // Biased IDs encode a masked route as zero. Reserve 0xffff so
    // adjacent IDs cannot alias an unwritten Lamport word.
    if (lamport && d.num_experts == ll::kLlLsaCftCompactMaxExperts) {
        fprintf(stderr, "ncclEpPrepareDevHandle: Lamport headers require fewer than %d experts\n",
                ll::kLlLsaCftCompactMaxExperts);
        return ncclInvalidArgument;
    }
    ll::LlCftCompactLaunch launch{};
    if (compact) {
        // Recv stripes fill their own unused rows. No dedicated fill CTAs
        // consume a worker in the public Device API.
        launch = ll::ll_lsa_cft_compact_launch(
            tokens, d.num_topk, d.num_ranks, d.max_tokens_per_rank, true,
            settings.countCta, settings.destSplit, settings.tailFillCtas, false,
            settings.minCtas, group->fwd_dispatch_sms_explicit ? static_cast<int>(group->fwd_sms.dispatch) : 0);
        d.variant.dispatch_algo = NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT;
        d.variant.zero_copy = 1;
        d.variant.lamport_header = lamport;
        if (!d.threads_per_cta) {
            d.threads_per_cta = launch.numWarps * dev::kThreadsPerWarp;
        }
        // Keep input ownership independent of the count publication policy.
        if (!d.dispatch_ctas) {
            d.dispatch_ctas = std::min(group->device_sm_count, static_cast<unsigned>(launch.tokenCtas + 1));
        }
        if (d.dispatch_ctas < 2) {
            fprintf(stderr, "ncclEpPrepareDevHandle: compact CFT requires at least 2 Dispatch CTAs\n");
            return ncclInvalidArgument;
        }
        if (!d.recv_ctas) {
            d.recv_ctas = std::min(group->device_sm_count, static_cast<unsigned>(launch.tokenCtas + launch.recvOnlyCtas));
        }
        record.binding.skip_stale_fill = !nccl_ep_env_flag_not_off(group->env.ll_cft_stale_fill);
    }
    for (auto& bank : d.cft) {
        bank.countedBytes = ll::ll_lsa_cft_counted_wire_header_bytes(d.num_topk) + payload;
        bank.countedPayload = compact;
        bank.mixedSources = mixed;
        bank.countCta = launch.countCta;
        bank.destSplit = compact ? launch.destSplit : 1;
        bank.lamportHdr = lamport;
        bank.recvRowsPerWarp = ll::ll_lsa_cft_select_recv_rows_per_warp(
            compact, d.zero_copy, d.num_topk, ll::ll_lsa_cft_default_recv_rows_per_warp(tokens));
        bank.skipStaleFill = record.binding.skip_stale_fill;
    }
    return ncclSuccess;
}

static ncclResult_t planLsaCftGeometry(ncclEpGroup_t group, EpPreparedDeviceHandle& record) {
    auto& d = record.descriptor;
    if (d.cft[0].countedPayload) {
        const size_t tile = d.cft[0].countedBytes - ll::ll_lsa_cft_counted_wire_header_bytes(d.num_topk) +
                            ll::ll_lsa_cft_counted_tile_header_bytes(d.num_topk);
        if (d.threads_per_cta < 2 * dev::kThreadsPerWarp || d.max_tokens_per_rank >= (1 << ll::kLlLsaCftCtaShift) ||
            tile > static_cast<size_t>(group->max_dynamic_smem)) {
            fprintf(stderr, "ncclEpPrepareDevHandle: compact CFT needs two warps, capacity <= %d and a %zu-byte tile\n",
                    (1 << ll::kLlLsaCftCtaShift) - 1, tile);
            return ncclInvalidArgument;
        }
        const size_t bytes = ll::ll_lsa_cft_compact_smem_bytes(static_cast<int>(tile), d.num_ranks);
        if (bytes > static_cast<size_t>(group->max_dynamic_smem)) {
            return ncclInvalidArgument;
        }
        d.dispatch_shared_memory_bytes = bytes;
        record.geometry.operations[NCCL_EP_DEV_DISPATCH] = {0, 1, 0, bytes};
        return ncclSuccess;
    }
    const int workers = static_cast<int>(d.dispatch_ctas);
    const int tokens = d.routing.num_tokens;
    const int rows = ll::ll_lsa_cft_tokens_per_cta(tokens, workers);
    if (rows > ll::kLlLsaCftMaxTokensPerCta || d.max_tokens_per_rank >= (1 << ll::kLlLsaCftCtaShift) ||
        workers >= (1 << (ll::kLlLsaCftArrivalBits - 1)) || d.num_ranks > ll::kLlLsaCftMaxRanks ||
        d.threads_per_cta < 2 * dev::kThreadsPerWarp) {
        fprintf(stderr, "ncclEpPrepareDevHandle: LSA CFT requires at least two warps, at most %d peers, "
                        "%d rows per CTA, %d CTAs and capacity <= %d\n", ll::kLlLsaCftMaxRanks,
                ll::kLlLsaCftMaxTokensPerCta, (1 << (ll::kLlLsaCftArrivalBits - 1)) - 1,
                (1 << ll::kLlLsaCftCtaShift) - 1);
        return ncclInvalidArgument;
    }
    const int words = ll::ll_lsa_cft_mask_words(rows);
    const size_t header = ll::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(d.num_topk);
    const size_t payload = static_cast<size_t>(d.hidden) * ncclTypeSize(d.dispatch_in_datatype) +
                           static_cast<size_t>(d.scales_per_token) * ncclTypeSize(d.scale_datatype);
    // The JIT kernel sizes static routing tables by rank. The Device API knows
    // the rank count at preparation, so place the same tables after the ring.
    size_t bytes = 2 * (nccl_ep::align<size_t>(header, 128) + payload) +
                   nccl_ep::align<size_t>(d.num_ranks * sizeof(uint32_t), 16) + ll::kCftDestScratchBytes +
                   ll::ll_lsa_cft_list_bytes(tokens, workers, d.num_topk);
    bytes = nccl_ep::align<size_t>(bytes, 16);
    if (d.zero_copy) {
        bytes += ll::ll_lsa_cft_hdr_batch_bytes(tokens, workers, d.num_topk, static_cast<int>(header));
    }
    bytes += ll::ll_lsa_cft_routing_smem_bytes(d.num_ranks, words);
    if (bytes + ll::kLlLsaCftDynamicSmemAlign > static_cast<size_t>(group->max_dynamic_smem)) {
        fprintf(stderr, "ncclEpPrepareDevHandle: LSA CFT requires %zu dynamic shared bytes per CTA\n", bytes);
        return ncclInvalidArgument;
    }
    static_assert(ll::kLlLsaCftMaxTokensPerCta <= UINT16_MAX);
    d.dev_slot.cft_rows_per_worker = static_cast<uint16_t>(tokens / workers);
    d.dev_slot.cft_mask_words = static_cast<uint8_t>(words);
    d.variant.one_word = words == 1;
    d.variant.zero_copy = d.zero_copy;
    d.dispatch_shared_memory_bytes = bytes;
    record.geometry.operations[NCCL_EP_DEV_DISPATCH] = {0, 1, 0, bytes};
    return ncclSuccess;
}

static size_t storeChannelStride(size_t send_stride, size_t group_bytes, unsigned group_warps) {
    const auto recv_stride = nccl_ep::align(nccl_ep::ceil_div(group_bytes, size_t{group_warps}),
                                            size_t{dev::ll::kStoreTmaAlignment});
    return std::max(send_stride, recv_stride);
}

static ncclResult_t planStoreGeometry(
    ncclEpGroup_t group, EpPreparedDeviceHandle& record, unsigned channel_group_warps, bool default_threads) {
    auto& d = record.descriptor;
    auto& b = record.binding;
    const auto return_element_bytes = ncclTypeSize(d.return_in_datatype);
    const unsigned tiles = nccl_ep::ceil_div(
        static_cast<unsigned>(d.hidden * return_element_bytes), static_cast<unsigned>(dev::ll::kStoreTmaTileBytes));
    b.combine_warps_per_token = dev::resolveReductionGroupWarps(
        std::min(4u, tiles), d.threads_per_cta / dev::kThreadsPerWarp, true);
    const unsigned dispatch_grid = ll::llGeneralGridCtas(d.num_experts, group->fwd_sms.dispatch);
    const unsigned combine_grid = std::max(ll::llGeneralGridCtas(d.num_experts, group->fwd_sms.combine),
                                          ll::llGeneralGridCtas(d.max_tokens_per_rank, group->fwd_sms.combine));
    const size_t warps = d.threads_per_cta / dev::kThreadsPerWarp;
    const auto default_ctas = [](unsigned requested, unsigned grid, size_t work, size_t work_per_cta) {
        const auto useful = std::max(size_t{1}, nccl_ep::ceil_div(work, work_per_cta));
        return requested == 0 ? static_cast<unsigned>(std::min(size_t{grid}, useful)) : requested;
    };
    const size_t sources = group->num_attn_ranks == 0 ? d.num_ranks : group->num_attn_ranks;
    const size_t dispatch_entries = static_cast<size_t>(d.routing.num_tokens) * (d.nvlink_only ? 1 : d.num_topk);
    const size_t entries_per_row = d.layout == NCCL_EP_LAYOUT_RANK_MAJOR ? 1 : d.num_topk;
    const size_t recv_entries = sources * d.max_tokens_per_rank * entries_per_row;
    constexpr auto scratch = dev::ll::kStoreTmaBytesPerWarp;
    record.geometry = {
        d.threads_per_cta, static_cast<size_t>(group->max_dynamic_smem), scratch, dev::ll::kStoreTmaAlignment,
        {
            {1, 1, 0, 0},                               // Dispatch
            {1, 1, 0, 0},                               // Recv
            {1, 1, scratch, 0},                         // Return
            {1, b.combine_warps_per_token, scratch, 0},  // Combine
            {1, 1, 0, sizeof(int)},                     // Release
        },
    };
    if (d.dispatch_cft && d.dispatch_algo == dev::ll::LlDispatchAlgo::kGeneral) {
        const unsigned required = (d.num_topk + 1) * dev::kThreadsPerWarp;
        if (d.threads_per_cta < required) {
            fprintf(stderr, "ncclEpPrepareDevHandle: CFT Dispatch requires at least %u threads per CTA\n", required);
            return ncclInvalidArgument;
        }
        record.geometry.operations[NCCL_EP_DEV_DISPATCH] = {0, 1, 0, d.dispatch_shared_memory_bytes};
    }
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kHierarchical) {
        // Dispatch forwards one local header per CTA. Recv reuses the same
        // space for one destination list per CTA or per round-robin warp.
        const size_t header = ll::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(d.num_topk);
        const size_t forward = dev::ll::storeHierForwardBytes(d.num_topk);
        d.dispatch_shared_memory_bytes = std::max(header + forward, (d.hierarchy.round_robin ? warps : 1) * forward);
        for (auto operation : {NCCL_EP_DEV_DISPATCH, NCCL_EP_DEV_RECV}) {
            record.geometry.operations[operation] = {0, 1, 0, d.dispatch_shared_memory_bytes};
        }
    }
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::k2SidedRmLsaTma) {
        namespace smem = ll::dispatch_tma_smem;
        const unsigned required = smem::kControlWarps + d.tma_quant_warps + smem::kCleanupWarps;
        if (warps < required) {
            fprintf(stderr, "ncclEpPrepareDevHandle: TMA Dispatch requires at least %u threads per CTA\n",
                    dev::kThreadsPerWarp * required);
            return ncclInvalidArgument;
        }
        // The rank-pointer cache and stage ring occupy the CTA's dynamic shared memory.
        record.geometry.operations[NCCL_EP_DEV_DISPATCH] = {0, 1, 0, d.dispatch_shared_memory_bytes};
    }
    size_t combine_groups = warps / b.combine_warps_per_token;
    // A worker too small for the TMA decoder still sends through the normal
    // Return pipeline. Both reduction paths consume the same channel flags.
    d.dev_slot.channel_dispatch = d.nvlink_only && channel_group_warps != 0;
    const bool pull = d.combine_kernel == dev::ll::LlCombineKernel::k1SidedRmLsa;
    const bool lsa_combine = d.combine_kernel == dev::ll::LlCombineKernel::k2SidedRmLsa || d.variant.records_dst;
    const bool lamport = d.combine_kernel == dev::ll::LlCombineKernel::k2SidedLamportRmLsa;
    if (lamport) {
        const size_t stride = ll::combine_smem::send_warp_smem_bytes_lsa(d.hidden, return_element_bytes);
        record.geometry.shared_stride_per_warp = stride;
        record.geometry.operations[NCCL_EP_DEV_RETURN] = {1, 1, stride, 0};
        record.geometry.operations[NCCL_EP_DEV_COMBINE] = {1, 1, 0, 0};
        d.lsa_shared_stride_per_warp = stride;
        b.combine_warps_per_token = 1;
    } else if (d.combine_kernel == dev::ll::LlCombineKernel::kCftRm) {
        namespace smem = ll::combine_smem;
        const int group_warps = smem::recv_decode_warps(d.hidden, return_element_bytes) + smem::kNumRecvTmaWarps;
        const int groups = std::min(smem::max_recv_groups(return_element_bytes), static_cast<int>(warps) / group_warps);
        const size_t send = smem::send_warp_smem_bytes_lsa(d.hidden, return_element_bytes);
        const size_t receive = groups * smem::recv_group_smem_bytes_lsa(d.hidden, return_element_bytes);
        auto& geometry = record.geometry;
        if (groups == 0 || std::max(warps * send, receive) + smem::kCftStaticSmemBytes >
                geometry.max_shared_memory_bytes) {
            fprintf(stderr, "ncclEpPrepareDevHandle: counted CFT Combine needs at least %d threads and "
                            "sufficient TMA scratch for Return and reduction\n", group_warps * smem::kWarpSize);
            return ncclInvalidArgument;
        }
        geometry.operations[NCCL_EP_DEV_RETURN] = {0, 1, send, 0};
        geometry.operations[NCCL_EP_DEV_COMBINE] = {0, 1, 0, receive};
        d.return_ctas = d.return_ctas == 0 ? combine_grid : d.return_ctas;
        d.combine_ctas = d.combine_ctas == 0 ? combine_grid : d.combine_ctas;
    } else if (lsa_combine) {
        namespace smem = ll::combine_smem;
        auto& geometry = record.geometry;
        const size_t required = smem::dynamic_smem_bytes(
            d.hidden, return_element_bytes, warps,
            std::min<size_t>(smem::max_recv_groups(return_element_bytes), warps / channel_group_warps), false, true);
        if (warps < channel_group_warps || required + smem::kLsaStaticSmemBytes > geometry.max_shared_memory_bytes) {
            fprintf(stderr, "ncclEpPrepareDevHandle: LSA Combine needs at least %u threads and %zu bytes of "
                            "dynamic shared memory at the requested CTA width\n",
                    channel_group_warps * dev::kThreadsPerWarp, required);
            return ncclInvalidArgument;
        }
        // LSA publishes per rank from the last Return CTA. Every Combine CTA
        // acquires all ranks before its TMA groups use the same scratch.
        geometry.operations[NCCL_EP_DEV_RETURN] = {
            0, 1, pull ? 0u : static_cast<size_t>(smem::send_warp_smem_bytes_lsa(d.hidden, return_element_bytes)), 0};
        geometry.operations[NCCL_EP_DEV_COMBINE] = {0, 1, 0, required};
        if (d.return_ctas == 0) {
            d.return_ctas = pull ? 1u : combine_grid;
        }
        if (d.combine_ctas == 0) {
            d.combine_ctas = combine_grid;
        }
    } else if (channel_group_warps != 0) {
        namespace smem = ll::combine_smem;
        const unsigned limit = smem::max_recv_groups(return_element_bytes);
        const size_t groups = std::min(size_t{limit}, warps / channel_group_warps);
        const size_t group_bytes = smem::recv_group_smem_bytes_lsa(d.hidden, return_element_bytes);
        const size_t send_stride = smem::send_warp_smem_bytes_lsa(d.hidden, return_element_bytes);
        auto& geometry = record.geometry;
        if (std::max(groups * group_bytes, warps * send_stride) <= geometry.max_shared_memory_bytes) {
            geometry.shared_stride_per_warp = storeChannelStride(send_stride, group_bytes, channel_group_warps);
            d.lsa_shared_stride_per_warp = geometry.shared_stride_per_warp;
            geometry.operations[NCCL_EP_DEV_RETURN].shared_bytes_per_warp = send_stride;
            geometry.operations[NCCL_EP_DEV_COMBINE].groups = {channel_group_warps, limit, group_bytes};
            if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kHierarchical) {
                // Hierarchical Dispatch sizes its CTA for forwarding. Channel
                // Return and Combine size their groups from their own CTA.
                geometry.operations[NCCL_EP_DEV_RETURN].variable_cta_width = true;
                geometry.operations[NCCL_EP_DEV_COMBINE].variable_cta_width = true;
                geometry.operations[NCCL_EP_DEV_COMBINE].cta_warp_multiple = 1;
            }
            if (groups != 0) {
                combine_groups = groups;
            }
        }
    }
    // A larger Combine group must not reduce the default Dispatch and Recv parallelism.
    const bool tma = d.lsa_shared_stride_per_warp != 0;
    const size_t dispatch_warps = tma && default_threads ? 128 / dev::kThreadsPerWarp : warps;
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kGeneral && !d.dispatch_cft) {
        d.dispatch_ctas = default_ctas(d.dispatch_ctas, dispatch_grid, dispatch_entries, dispatch_warps);
        d.recv_ctas = default_ctas(d.recv_ctas, dispatch_grid, recv_entries, dispatch_warps);
    } else {
        // As in the Host LSA CFT adapter, use the remaining Dispatch SM
        // budget for large payload-bound rounds. Explicit workers take precedence.
        const unsigned grid = d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa && d.routing.num_tokens >= 4096 ?
            std::max(dispatch_grid, static_cast<unsigned>(group->fwd_sms.dispatch)) : dispatch_grid;
        d.dispatch_ctas = d.dispatch_ctas == 0 ? grid : d.dispatch_ctas;
        d.recv_ctas = d.recv_ctas == 0 ? grid : d.recv_ctas;
    }
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa) {
        NCCLCHECK(planLsaCftGeometry(group, record));
    }
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::k2SidedRmLsa &&
        d.dispatch_quant == NCCL_EP_DISP_QUANT_DS_FP8E3M4 &&
        ll::ll_dispatch_stage_quant(d.hidden, group->max_dynamic_smem)) {
        const size_t row = static_cast<size_t>(d.hidden) + d.scales_per_token * sizeof(float);
        const auto stride = record.geometry.shared_stride_per_warp;
        const auto min_warps = std::min(warps, nccl_ep::ceil_div(row, stride));
        record.geometry.operations[NCCL_EP_DEV_DISPATCH].groups = {static_cast<unsigned>(min_warps), 1, row};
        d.dispatch_shared_memory_bytes = row;
    }
    if (lamport) {
        // The Device grid is capped at one CTA per SM. Give every rank the
        // same number of CTAs when possible, as in lamport_combine_shape.
        const unsigned budget = group->fwd_sms.combine;
        const unsigned grid = budget < static_cast<unsigned>(d.num_ranks) ? budget : budget - budget % d.num_ranks;
        d.return_ctas = d.return_ctas == 0 ? grid : d.return_ctas;
        d.combine_ctas = d.combine_ctas == 0 ? grid : d.combine_ctas;
    } else {
        d.combine_ctas = default_ctas(d.combine_ctas, combine_grid, d.routing.num_tokens, combine_groups);
    }
    if (d.return_ctas == 0) {
        const auto token_workers = default_ctas(0, combine_grid, recv_entries, d.nvlink_only && !tma ? 1 : warps);
        d.return_ctas = tma ? std::max(token_workers, d.combine_ctas) : token_workers;
    }
    if (lamport) {
        const auto blocks = nccl_ep::ceil_div(d.return_ctas, static_cast<unsigned>(d.num_ranks));
        // The implicit high bit represents 2^shift / value in [1, 2).
        // Rounding up adds less than half a unit before the final shift
        // for any nonnegative int, so no quotient correction is needed.
        const auto divisor = [](uint32_t value) {
            uint32_t shift = 0;
            while ((1ull << shift) < value) {
                ++shift;
            }
            const uint64_t numerator = ((1ull << shift) - value) << 32;
            return dev::DevDivisor{static_cast<uint32_t>(numerator / value + 1), shift};
        };
        d.lamport = {blocks, divisor(blocks), divisor(d.num_local_experts)};
    }
    ncclEpDevWarpGroupConfig_t combine{}, returned{};
    if (!dev::resolveDeviceGeometry(record.geometry, NCCL_EP_DEV_COMBINE, combine) ||
        !dev::resolveDeviceGeometry(record.geometry, NCCL_EP_DEV_RETURN, returned)) {
        return ncclInvalidArgument;
    }
    d.combine_shared_memory_bytes = std::max(combine.shared_memory_bytes, returned.shared_memory_bytes);
    return ncclSuccess;
}

static void setStoreInfo(const ncclEpDevHandle& d, int attention_ranks, ncclEpDevHandleInfo_t& info) {
    info.size = sizeof(info);
    info.magic = NCCL_EP_MAGIC;
    info.hidden = d.hidden;
    info.topk = d.num_topk;
    info.num_ranks = d.num_ranks;
    info.num_local_experts = d.num_local_experts;
    info.num_tokens = d.routing.num_tokens;
    info.max_tokens_per_rank = d.max_tokens_per_rank;
    info.layout = d.layout;
    info.dispatch_in_datatype = d.dispatch_in_datatype;
    info.return_in_datatype = d.return_in_datatype;
    info.combine_out_datatype = d.combine_out_datatype;
    info.routing_index_bytes = d.routing.topk_idx_is_int64 ? sizeof(int64_t) : sizeof(int32_t);
    info.output_element_bytes = ncclTypeSize(d.combine_out_datatype);
    info.dispatch_quant = d.dispatch_quant;
    info.combine_quant = d.combine_quant;
    info.scale_datatype = d.scale_datatype;
    info.scales_per_token = d.scales_per_token;
    info.dispatch_round_scale = d.dispatch_round_scale;
    info.threads_per_cta = d.threads_per_cta;
    info.dispatch_ctas = d.dispatch_ctas;
    info.recv_ctas = d.recv_ctas;
    info.return_ctas = d.return_ctas;
    info.combine_ctas = d.combine_ctas;
    info.shared_memory_bytes = std::max(d.dispatch_shared_memory_bytes, d.combine_shared_memory_bytes);
    info.recv_tile_tokens = d.recv_tile_tokens;
    info.streaming_return = d.streaming_return;
    info.waves_in_flight = d.waves_in_flight;
    info.has_fabric_peers = !d.nvlink_only;
    info.recv_out_policy = d.recv_out_policy;
    info.dispatch_algo = static_cast<ncclEpDevDispatchAlgo_t>(d.variant.dispatch_algo);
    info.combine_algo = static_cast<ncclEpDevCombineAlgo_t>(d.variant.combine_algo);
    info.dispatch_zero_copy = d.zero_copy;
    info.dispatch_records_dst = d.variant.records_dst;
    info.dispatch_one_word = d.variant.one_word;
    info.dispatch_dest_split = d.cft[0].countedPayload ? d.cft[0].destSplit : 1;
    info.dispatch_lamport_header = d.variant.lamport_header;
    if (d.streaming_return == NCCL_EP_DEV_RETURN_ALLOW_PARTIAL) {
        info.streaming = d.nvlink_only ? NCCL_EP_DEV_STREAMING_NVLINK : NCCL_EP_DEV_STREAMING_NET;
    }
    if (attention_ranks != 0) {
        info.rank_role = d.rank_owns_experts ? NCCL_EP_DEV_RANK_ROLE_FFN : NCCL_EP_DEV_RANK_ROLE_ATTN;
    }
}

static ncclResult_t planStoreHierarchy(ncclEpGroup_t group, ncclEpDevHandle& d, dev::ll::StoreBinding& binding) {
    auto hier = group->ll_hier;
    // Receive ordering depends on the topology and shape, independent of the router weight type.
    ll::DispatchParams<float> params{};
    params.hier = hier;
    params.maxTokensPerRank = d.max_tokens_per_rank;
    params.numRanks = d.num_ranks;
    params.numTopk = d.num_topk;
    params.hidden = d.hidden;
    params.tokenDtype = d.dispatch_in_datatype;
    params.layout = d.layout;
    params.nvlinkOnly = d.nvlink_only;
    params.roundRobinReceiveSupported = group->lsa_team_size == ll::hier_receive_policy::kLsaRanks &&
        group->nMaxRanks == ll::hier_receive_policy::kRanks && !group->ll_gin_contexts_restricted;
    d.hierarchy.round_robin = ll::hierSelectRoundRobinReceive(params) && d.threads_per_cta <= ll::kHierThreads &&
        group->ll_gin_context_count >= ll::hierNumRdmaSendCtas(hier.numLogicalCtas) &&
        d.recv_ctas * d.threads_per_cta >= static_cast<unsigned>(d.num_ranks * hier.numLogicalCtas);
    constexpr size_t slot_alignment = ll::kHierSlotAlignment;
    hier.headerBytes = nccl_ep::align(ll::get_dispatch_hdr_sz(d.num_topk, d.layout) + sizeof(ll::HierDeliveryHeader),
                                     slot_alignment);
    hier.slotBytes = nccl_ep::align(hier.headerBytes + static_cast<size_t>(d.hidden) * sizeof(nv_bfloat16),
                                    slot_alignment);
    const size_t capacity = d.max_tokens_per_rank;
    const size_t ranks = d.num_ranks;
    const size_t producers = ll::hierNumRdmaSendCtas(hier.numLogicalCtas);
    // Host task and metadata indices use int. Also bound the rounded probe
    // at the end of a warp's last source stripe.
    if (ranks * hier.numLogicalCtas > INT_MAX ||
        ranks * capacity > (INT_MAX - ranks) / (d.num_topk + 1) ||
        capacity > INT_MAX - dev::kThreadsPerWarp * hier.numLogicalCtas) {
        return ncclInvalidArgument;
    }
    const size_t tasks = ranks * producers;
    const size_t slots = capacity + ranks * capacity + tasks * nccl_ep::ceil_div(capacity, producers);
    // Reserve both payload and control banks, including their alignment padding.
    constexpr size_t alignment = 256;
    const size_t controls = (ranks * capacity + 2 * ranks * hier.numLogicalCtas + tasks) * sizeof(uint64_t);
    const size_t headroom = 8 * alignment + 2 * controls;
    const size_t baseline = binding.workspace_layout.total_bytes;
    if (baseline > SIZE_MAX - headroom || slots > (SIZE_MAX - baseline - headroom) / 2 / hier.slotBytes) {
        return ncclInvalidArgument;
    }
    const size_t start = nccl_ep::align(baseline, alignment);
    nccl_ep::LowLatencyLayout overlay(d.max_tokens_per_rank, d.hidden * sizeof(nv_bfloat16),
                                      d.num_ranks, d.num_experts, d.num_topk, d.layout, 0, d.layout);
    overlay.buffer.dispatch_rdma_send_buffer_offset = start;
    overlay.payload_slot_stride = 0;
    ll::hierOverlayLayout(overlay, hier, capacity, d.num_ranks, 0);
    // If every legal batch uses direct delivery, no peer can write a relay
    // payload. Keep the relay signals for receivers polling before they learn
    // the source's mode. Use the collective capacity, never a rank's live count.
    if (ll::hierSelectDirect(ll::hierDirectCutoff(hier.numLogicalCtas), d.max_tokens_per_rank)) {
        hier.finalOffset = hier.relayOffset;
        const size_t payload = hier.finalOffset - start + ranks * capacity * hier.slotBytes;
        const size_t stride = nccl_ep::align(payload, alignment);
        const size_t removed = 2 * (overlay.payload_slot_stride - stride);
        overlay.payload_slot_stride = stride;
        hier.readyOffset -= removed;
        hier.doneOffset -= removed;
        hier.arrivalsOffset -= removed;
        hier.flatCompletionOffset -= removed;
    }
    d.hierarchy.relay_signal_offset = hier.readyOffset + hier.controlBankStride;
    hier.controlBankStride += nccl_ep::align(tasks * sizeof(uint64_t), alignment);
    binding.workspace_layout.total_bytes = hier.readyOffset + 2 * hier.controlBankStride;
    hier.window = {};
    hier.buffer = nullptr;
    d.hierarchy.resources = hier;
    d.hierarchy.send_offset = start;
    d.hierarchy.payload_stride = overlay.payload_slot_stride;
    return ncclSuccess;
}

static ncclResult_t planStoreHandle(
    ncclEpHandle_t parent, const ncclEpDevHandleConfig_t* config, EpPreparedDeviceHandle& record) {
    EP_VALIDATE_STRUCT(config, NCCL_EP_DEV_HANDLE_CONFIG);
    const auto c = epDecodeStruct(config, NCCL_EP_DEV_HANDLE_CONFIG_INIT);
    const auto group = parent->group;
    const auto& route = parent->topk_idx;
    if (!parent->num_tokens_set || parent->num_tokens < 0 ||
        static_cast<unsigned>(parent->num_tokens) > group->config.max_dispatch_tokens_per_rank ||
        (route.datatype != ncclInt32 && route.datatype != ncclInt64) ||
        c.requested_waves_in_flight > dev::ll::kStoreMaxWaves ||
        c.recv_topk_idx_type < NCCL_EP_EXPERT_ID_AUTO || c.recv_topk_idx_type > NCCL_EP_EXPERT_ID_GLOBAL ||
        c.streaming_return > NCCL_EP_DEV_RETURN_ALLOW_PARTIAL ||
        (c.recv_out_policy != NCCL_EP_DEV_RECV_OUT_CONTIGUOUS && c.recv_out_policy != NCCL_EP_DEV_RECV_OUT_INDEXED)) {
        return ncclInvalidArgument;
    }
    const auto requested = resolve_combine_enforced_kernel(group->env);
    const bool lamport = requested == ll::LlCombineKernel::k2SidedLamportLsa;
    const bool forced_pull = requested == ll::LlCombineKernel::k1SidedLsa;
    const bool counted_combine = requested == ll::LlCombineKernel::kCftRm;
    if (group->env.combine_lsa.is_set && !forced_pull && requested != ll::LlCombineKernel::kDefault &&
        requested != ll::LlCombineKernel::k2SidedLsa && !lamport && !counted_combine) {
        fprintf(stderr, "ncclEpPrepareDevHandle: requested transport or Combine kernel is unavailable for LL STORE\n");
        return ncclInvalidUsage;
    }
    auto& d = record.descriptor;
    auto& b = record.binding;
    size_t data_bytes = 0;
    size_t scale_bytes = 0;
    NCCLCHECK(planStoreFormats(c, record, data_bytes, scale_bytes));

    d.size = sizeof(d);
    d.magic = NCCL_EP_MAGIC;
    d.layout = parent->layout;
    d.dispatch_algo = dev::ll::LlDispatchAlgo::kGeneral;
    d.combine_kernel = lamport ? dev::ll::LlCombineKernel::k2SidedLamportRmLsa : dev::ll::LlCombineKernel::kGeneral;
    d.variant.combine_algo = lamport ? NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT : NCCL_EP_DEV_COMBINE_ALGO_GENERAL;
    d.dev_comm = group->nccl_dev_comm;
    d.rank_mask = group->mask_buffer;
    d.timeout_cycles = group->timeout_cycles;
    d.hidden = c.hidden;
    d.num_topk = parent->num_topk;
    d.num_experts = group->config.num_experts;
    d.num_local_experts = group->num_local_experts;
    d.num_ranks = group->nRanks;
    d.rank = group->rank;
    d.max_tokens_per_rank = group->config.max_dispatch_tokens_per_rank;
    d.nvlink_only = group->lsa_team_size == group->nRanks;
    d.rank_owns_experts = group->rank >= group->num_attn_ranks;
    d.recv_topk_idx_type = resolveRecvTopkIdxKind(c.recv_topk_idx_type);
    d.recv_out_policy = c.recv_out_policy;
    d.waves_in_flight = std::max(1u, c.requested_waves_in_flight);
    d.streaming_return = c.streaming_return;
    d.recv_tile_tokens = c.recv_tile_tokens;
    d.dispatch_cft = group->ll_cft_buffers.initialized;
    if (d.dispatch_cft && static_cast<size_t>(parent->num_tokens) * d.num_topk > INT_MAX) {
        fprintf(stderr, "ncclEpPrepareDevHandle: CFT routing table exceeds the kernel's signed index range\n");
        return ncclInvalidArgument;
    }
    const bool single_nvlink = d.nvlink_only && group->num_attn_ranks == 0 && d.rank_mask == nullptr &&
        d.waves_in_flight == 1 && d.streaming_return == NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY && !d.recv_tile_tokens;
    NCCLCHECK(planStoreDispatch(group, d, single_nvlink, c.threads_per_cta));
    const bool direct = d.dispatch_cft ? d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa &&
                                         group->config.zero_copy == NCCL_EP_ZERO_COPY_ON :
                                         group->config.zero_copy != NCCL_EP_ZERO_COPY_OFF;
    d.zero_copy = direct && d.nvlink_only &&
                  d.layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
                  d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_CONTIGUOUS;
    if (group->config.zero_copy == NCCL_EP_ZERO_COPY_ON && d.zero_copy == 0) {
        fprintf(stderr, "ncclEpPrepareDevHandle: zero_copy=ON requires a direct-output kernel "
                        "and rank-major contiguous NVLink receive\n");
        return ncclInvalidUsage;
    }
    const bool lsa_sender = d.dispatch_algo == dev::ll::LlDispatchAlgo::k2SidedRmLsa ||
                            d.dispatch_algo == dev::ll::LlDispatchAlgo::k2SidedRmLsaTma;
    const bool unquantized = d.dispatch_quant == NCCL_EP_DISP_QUANT_NONE && d.combine_quant == NCCL_EP_COMB_QUANT_NONE;
    const bool lsa_shape = single_nvlink && unquantized && !d.dispatch_cft &&
        d.num_ranks <= ll::combine_smem::kMaxLsaCombineRanks && storeChannelGroupWarps(d) != 0;
    // Only pull needs recorded destinations and a registered Return input.
    // A two-sided push can also consume buffered or indexed Dispatch rows.
    const bool can_pull = lsa_shape && lsa_sender && group->config.zero_copy == NCCL_EP_ZERO_COPY_ON &&
                          d.return_in_datatype == ncclBfloat16;
    if (forced_pull && !can_pull) {
        fprintf(stderr, "ncclEpPrepareDevHandle: one-sided LSA requires direct rank-major SIMT/TMA Dispatch, "
                        "zero_copy=ON, a single unquantized NVLink wave and BF16 Return\n");
        return ncclInvalidUsage;
    }
    const int threshold = group->env.combine_lsa_threshold.is_set ?
        static_cast<int>(std::min<unsigned long>(group->env.combine_lsa_threshold.value.ul, INT_MAX)) : 512;
    // The caller supplies a common CTA width for Dispatch and Combine.
    // The Host scratch planner bounds this width even when Dispatch fits.
    const auto lsa_geometry = lsa_shape ? ll::choose_combine_smem_config(
        d.hidden, d.return_in_datatype, d.combine_quant, 1, dev::kMaxWarpsPerCta, true,
        group->max_dynamic_smem - ll::combine_smem::kLsaStaticSmemBytes) : ll::combine_smem_config_t{};
    const unsigned decode_warps = ll::combine_smem::recv_decode_warps(d.hidden, ncclTypeSize(d.return_in_datatype)) +
                                  ll::combine_smem::kNumRecvTmaWarps;
    const unsigned requested_warps = c.threads_per_cta / dev::kThreadsPerWarp;
    const bool select_lsa = requested == ll::LlCombineKernel::kNone && lsa_geometry.feasible &&
        (c.threads_per_cta == 0 || (requested_warps >= decode_warps &&
                                   requested_warps <= static_cast<unsigned>(lsa_geometry.num_warps))) &&
        (group->config.zero_copy != NCCL_EP_ZERO_COPY_ON || lsa_sender);
    // Dispatch only records routes if this handle can ever select a pull.
    const bool auto_combine = select_lsa && can_pull && d.max_tokens_per_rank > threshold;
    const bool two_sided = requested == ll::LlCombineKernel::k2SidedLsa || (select_lsa && !auto_combine);
    if (two_sided && !lsa_sender && group->config.zero_copy == NCCL_EP_ZERO_COPY_AUTO) {
        d.zero_copy = 0;
    }
    // Direct LSA CFT rotates its private headers and count words. The
    // registered output still has exactly one slot for a single wave.
    const bool direct_cft = d.dispatch_cft && d.zero_copy && (lamport || counted_combine) &&
                            single_nvlink && unquantized;
    const bool direct_channels = (lsa_shape && lsa_sender && d.zero_copy &&
                                  (forced_pull || two_sided || auto_combine)) || direct_cft;
    const bool buffered_nvlink = single_nvlink && unquantized && !d.zero_copy &&
        (two_sided || d.layout == NCCL_EP_LAYOUT_RANK_MAJOR) &&
        (d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_CONTIGUOUS || (two_sided && !d.dispatch_cft));
    const bool channel_shape = (buffered_nvlink || direct_channels) &&
        static_cast<int64_t>(d.num_ranks) * d.num_local_experts == d.num_experts;
    unsigned channel_group_warps = channel_shape ? storeChannelGroupWarps(d) : 0;
    if (counted_combine) {
        if (!d.dispatch_cft || !ll::ll_cft_combine_rank_count_supported(d.num_ranks) ||
            d.layout != NCCL_EP_LAYOUT_RANK_MAJOR || d.combine_quant != NCCL_EP_COMB_QUANT_NONE ||
            d.streaming_return != NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY ||
            (d.return_in_datatype != ncclBfloat16 && d.return_in_datatype != ncclFloat16) ||
            !ll::ll_cft_combine_row_supported(static_cast<size_t>(d.hidden) * sizeof(uint16_t)) ||
            d.hidden % 1024 != 0 || ll::combine_smem::recv_unrolls(d.hidden, sizeof(uint16_t)) == 0) {
            fprintf(stderr, "ncclEpPrepareDevHandle: counted CFT Combine requires CFT transport, unquantized "
                            "rank-major BF16 or FP16 whole-wave Return and hidden size divisible by 1024\n");
            return ncclInvalidUsage;
        }
        d.combine_kernel = dev::ll::LlCombineKernel::kCftRm;
        d.variant.combine_algo = NCCL_EP_DEV_COMBINE_ALGO_CFT_RM;
    }
    if (two_sided || forced_pull || auto_combine) {
        namespace smem = ll::combine_smem;
        const int items = d.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR ? d.num_topk : 1;
        if (d.max_tokens_per_rank > (INT_MAX - dev::kMaxWarpsPerCta * d.num_local_experts) / items) {
            return ncclInvalidArgument;
        }
        if (channel_group_warps == 0 || d.num_ranks > smem::kMaxLsaCombineRanks) {
            fprintf(stderr, "ncclEpPrepareDevHandle: LSA Combine requires one "
                            "NVLink wave with complete unquantized tiles\n");
            return ncclInvalidUsage;
        }
        d.variant.records_dst = forced_pull || auto_combine;
        if (d.variant.records_dst) {
            d.dispatch.combineLsaThreshold = threshold;
        }
        if (auto_combine) {
            d.combine_kernel = dev::ll::LlCombineKernel::kAutoRmLsa;
            d.variant.combine_algo = NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO;
        } else if (forced_pull) {
            d.combine_kernel = dev::ll::LlCombineKernel::k1SidedRmLsa;
            d.variant.combine_algo = NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED;
        } else {
            d.combine_kernel = dev::ll::LlCombineKernel::k2SidedRmLsa;
            d.variant.combine_algo = NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED;
        }
        channel_group_warps = decode_warps;
    }
    const bool hierarchical = d.dispatch_algo == dev::ll::LlDispatchAlgo::kHierarchical;
    if (hierarchical && d.combine_quant == NCCL_EP_COMB_QUANT_NONE) {
        // Hierarchy guarantees unmasked FULL GIN and the same SM on every rank.
        // Choose the wire protocol for every placement, even when the ranks
        // use different CTA widths. Fall back if a full CTA cannot fit.
        namespace smem = ll::combine_smem;
        constexpr unsigned warps = dev::kMaxWarpsPerCta;
        const int bytes = ncclTypeSize(d.return_in_datatype);
        const unsigned group_warps = storeChannelGroupWarps(d);
        if (group_warps != 0) {
            const auto stride = storeChannelStride(smem::send_warp_smem_bytes_lsa(d.hidden, bytes),
                smem::recv_group_smem_bytes_lsa(d.hidden, bytes), group_warps);
            if (warps * stride <= static_cast<size_t>(group->max_dynamic_smem)) {
                channel_group_warps = group_warps;
            }
        }
    }
    unsigned default_threads = std::max(128u, channel_group_warps * dev::kThreadsPerWarp);
    if (hierarchical) {
        default_threads = ll::selectHierGeometry(group->ll_hier.numLogicalCtas, d.max_tokens_per_rank).threads;
    } else if (d.dispatch_algo != dev::ll::LlDispatchAlgo::kGeneral && c.threads_per_cta == 0) {
        const auto groups = nccl_ep::ceil_div(d.num_experts, static_cast<int>(group->fwd_sms.dispatch));
        if (groups > 0 && static_cast<unsigned>(groups) <= dev::kMaxWarpsPerCta) {
            int group_warps = dev::kMaxWarpsPerCta / groups;
            if (d.dispatch_quant == NCCL_EP_DISP_QUANT_DS_FP8E3M4 &&
                ll::ll_dispatch_stage_quant(d.hidden, group->max_dynamic_smem)) {
                const int compact = ll::kLlDsFp8CompactWarps / groups;
                if (compact >= 2 && compact * groups >= d.num_topk + ll::kLlDispatchControlWarps) {
                    group_warps = compact;
                }
            }
            if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa) {
                group_warps = ll::ll_lsa_cft_choose_warps_per_group(
                    group_warps, d.max_tokens_per_rank, d.num_local_experts);
            }
            default_threads = group_warps * groups * dev::kThreadsPerWarp;
        }
    }
    if ((two_sided || forced_pull || auto_combine) && lsa_geometry.feasible) {
        const unsigned warps = std::clamp(default_threads / dev::kThreadsPerWarp, decode_warps,
                                          static_cast<unsigned>(lsa_geometry.num_warps));
        default_threads = warps * dev::kThreadsPerWarp;
    }
    if (lamport) {
        namespace smem = ll::combine_smem;
        const int bytes = ncclTypeSize(d.return_in_datatype);
        const int chunk = smem::kWarpSize * smem::send_unrolls(d.hidden, bytes) * sizeof(int4);
        const int chunks = d.hidden * bytes / chunk;
        const int items = d.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR ? d.num_topk : 1;
        const int max_workers = dev::kMaxWarpsPerCta * group->device_sm_count;
        if (!d.nvlink_only || group->num_attn_ranks != 0 || d.combine_quant != NCCL_EP_COMB_QUANT_NONE ||
            storeChannelGroupWarps(d) == 0 || smem::recv_unrolls(d.hidden, bytes) == 0 ||
            chunks == 0 || d.max_tokens_per_rank > (INT_MAX - max_workers) / chunks / items) {
            fprintf(stderr, "ncclEpPrepareDevHandle: Lamport Combine requires unquantized NVLink, "
                            "complete warp tiles and no separate attention ranks\n");
            return ncclInvalidUsage;
        }
        if (group->env.combine_lamport_cta_warps.is_set &&
            group->env.combine_lamport_cta_warps.value.ul > dev::kMaxWarpsPerCta) {
            return ncclInvalidArgument;
        }
        // Every role shares the CTA width. Preserve an explicitly placed
        // Dispatch width and otherwise use the Host Lamport batch heuristic.
        if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kGeneral && c.threads_per_cta == 0) {
            const int forced = group->env.combine_lamport_cta_warps.is_set ?
                static_cast<int>(group->env.combine_lamport_cta_warps.value.ul) : -1;
            const auto shape = ll::lamport_combine_shape(
                std::max(d.num_ranks, static_cast<int>(group->fwd_sms.combine)), d.num_ranks, parent->num_tokens,
                d.hidden, d.return_in_datatype, forced, 1, group->max_dynamic_smem);
            if (!shape.feasible) {
                return ncclInvalidArgument;
            }
            default_threads = shape.num_warps * dev::kThreadsPerWarp;
        }
    }
    if (d.dispatch_cft && d.dispatch_algo == dev::ll::LlDispatchAlgo::kGeneral) {
        default_threads = std::max(default_threads, (d.num_topk + 1u) * dev::kThreadsPerWarp);
    }
    if (d.tma_quant_warps != 0) {
        namespace smem = ll::dispatch_tma_smem;
        const unsigned required = smem::kControlWarps + d.tma_quant_warps + smem::kCleanupWarps;
        default_threads = std::max(default_threads, required * dev::kThreadsPerWarp);
    }
    d.threads_per_cta = c.threads_per_cta;
    d.dispatch_ctas = c.dispatch_ctas;
    d.recv_ctas = c.recv_ctas;
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa && d.zero_copy) {
        NCCLCHECK(planCompactCft(group, record, parent->num_tokens, data_bytes + scale_bytes));
    }
    if (d.threads_per_cta == 0) {
        d.threads_per_cta = default_threads;
    }
    if (counted_combine && c.threads_per_cta == 0) {
        // Compact Dispatch can select fewer warps than one counted
        // reduction group. The two operations share the caller's CTA width.
        namespace smem = ll::combine_smem;
        const int warps = smem::recv_decode_warps(d.hidden, sizeof(uint16_t)) + smem::kNumRecvTmaWarps;
        d.threads_per_cta = std::max(d.threads_per_cta, warps * dev::kThreadsPerWarp);
    }
    d.return_ctas = c.return_ctas;
    d.combine_ctas = c.combine_ctas;
    unsigned dispatch_limit = group->device_sm_count;
    if (hierarchical) {
        const auto geometry = ll::selectHierGeometry(group->ll_hier.numLogicalCtas, d.max_tokens_per_rank);
        dispatch_limit = std::max(dispatch_limit, static_cast<unsigned>(geometry.blocks));
        d.dispatch_ctas = c.dispatch_ctas == 0 ? geometry.blocks : c.dispatch_ctas;
        d.recv_ctas = c.recv_ctas == 0 ? geometry.blocks : c.recv_ctas;
    }
    if (!dev::ctaThreadsValid(d.threads_per_cta) || d.dispatch_ctas > dispatch_limit ||
        d.recv_ctas > dispatch_limit || d.return_ctas > group->device_sm_count ||
        d.combine_ctas > group->device_sm_count) {
        fprintf(stderr, "ncclEpPrepareDevHandle: use 32 to 1024 threads in whole warps and at most %u Dispatch/Recv "
                        "or %u Return/Combine CTAs\n", dispatch_limit, group->device_sm_count);
        return ncclInvalidArgument;
    }
    b.gin_contexts = d.nvlink_only ? 0 : group->ll_gin_context_count;
    if (d.recv_tile_tokens != 0 &&
        (d.recv_tile_tokens < 32 || d.recv_tile_tokens > 1024 ||
         (d.recv_tile_tokens & (d.recv_tile_tokens - 1)) != 0)) {
        fprintf(stderr, "ncclEpPrepareDevHandle: recv_tile_tokens must be zero or a power of two in [32, 1024]\n");
        return ncclInvalidArgument;
    }
    if (!d.nvlink_only && b.gin_contexts <= 0) {
        fprintf(stderr, "ncclEpPrepareDevHandle: unsupported general LL transport\n");
        return ncclInvalidUsage;
    }

    const dev::ll::StoreWorkspaceShape shape{
        d.layout, static_cast<unsigned>(d.num_ranks), static_cast<unsigned>(group->num_attn_ranks),
        static_cast<unsigned>(d.num_local_experts), static_cast<unsigned>(d.max_tokens_per_rank),
        static_cast<unsigned>(d.num_topk), d.streaming_return == NCCL_EP_DEV_RETURN_ALLOW_PARTIAL, d.recv_tile_tokens,
        channel_group_warps != 0, d.dispatch_cft != 0, hierarchical, counted_combine, d.variant.records_dst != 0,
    };
    // Both LSA layouts carry rank-major headers. Recv expands expert-major rows.
    const auto wire_layout = d.dispatch_algo == dev::ll::LlDispatchAlgo::kGeneral ?
        d.layout : NCCL_EP_LAYOUT_RANK_MAJOR;
    const size_t dispatch_header_bytes = ll::get_dispatch_hdr_sz(d.num_topk, wire_layout);
    const size_t dispatch_stride = dispatch_header_bytes + data_bytes + scale_bytes;
    const size_t return_stride = d.combine_quant == NCCL_EP_COMB_QUANT_NVFP4 ?
        ll::combine_wire::nvfp4_slot_bytes(d.hidden) :
        ll::combine_wire::none_slot_bytes(d.hidden, ncclTypeSize(d.return_in_datatype));
    // Channel Return assigns a distinct VA signal to every local expert,
    // including empty stripes. GIN contexts can service many such signals.
    const unsigned channels = hierarchical && channel_group_warps != 0 ? d.num_local_experts :
        std::min(b.gin_contexts, d.num_local_experts);
    b.banks = buffered_nvlink || direct_channels ? dev::ll::kStoreMaxWaves : d.waves_in_flight;
    if (!dev::ll::resolveStoreWorkspace(shape, dispatch_header_bytes, dispatch_stride, return_stride,
                                       b.banks, channels, b.workspace_layout, b.local_layout)) {
        fprintf(stderr, "ncclEpPrepareDevHandle: general LL shape exceeds transport limits\n");
        return ncclInvalidArgument;
    }
    if (hierarchical) {
        NCCLCHECK(planStoreHierarchy(group, d, b));
    }
    d.recv_block_rows = shape.layout == NCCL_EP_LAYOUT_RANK_MAJOR ? shape.capacity : shape.ranks * shape.capacity;
    if (d.recv_tile_tokens != 0) {
        d.recv_tiles_per_block = nccl_ep::ceil_div(d.recv_block_rows, d.recv_tile_tokens);
    }

    const size_t capacity = shape.capacity;
    const size_t waves = d.waves_in_flight;
    size_t rows = capacity * shape.ranks;
    if (d.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        rows *= shape.local_experts;
    }
    const size_t input_row_bytes = d.hidden * ncclTypeSize(d.dispatch_in_datatype);
    const size_t return_row_bytes = d.hidden * ncclTypeSize(d.return_in_datatype);
    if (std::max({input_row_bytes, data_bytes + scale_bytes, return_row_bytes}) > group->config.max_token_bytes) {
        fprintf(stderr, "ncclEpPrepareDevHandle: token row exceeds max_token_bytes\n");
        return ncclInvalidArgument;
    }
    const bool indexed = d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_INDEXED;
    const size_t recv_row_bytes = indexed ? sizeof(ncclEpDevRecvRef_t) : data_bytes;
    const size_t sources_bytes = indexed ? shape.ranks * sizeof(ncclEpDevRecvSource_t) : 0;
    if (rows > (SIZE_MAX - sources_bytes) / recv_row_bytes || rows > SIZE_MAX / return_row_bytes) {
        return ncclInvalidArgument;
    }
    const size_t receive_bytes = rows * recv_row_bytes + sources_bytes;
    const size_t return_bytes = rows * return_row_bytes;
    const size_t receive_alignment = indexed ? alignof(ncclEpDevRecvSource_t) : dev::ll::kStoreTmaAlignment;
    d.wave_window_strides.recv_out_slot_bytes = c.recv_out_window_bytes / waves;
    d.wave_window_strides.return_in_slot_bytes = c.return_in_window_bytes / waves;
    if (c.recv_out_window_bytes % waves != 0 || c.return_in_window_bytes % waves != 0 ||
        d.wave_window_strides.recv_out_slot_bytes < receive_bytes ||
        d.wave_window_strides.return_in_slot_bytes < return_bytes ||
        d.wave_window_strides.recv_out_slot_bytes % receive_alignment != 0 ||
        d.wave_window_strides.return_in_slot_bytes % dev::ll::kStoreTmaAlignment != 0) {
        fprintf(stderr, "ncclEpPrepareDevHandle: each receive and return slot must be aligned and hold %zu and %zu bytes\n",
                receive_bytes, return_bytes);
        return ncclInvalidArgument;
    }
    NCCLCHECK(bindStoreWindow(group, c.dispatch_in_window, c.dispatch_in_window_bytes,
                             capacity * input_row_bytes, dev::ll::kStoreTmaAlignment, "dispatch_in_window", d.dispatch_in));
    NCCLCHECK(bindStoreWindow(group, c.recv_out_window, c.recv_out_window_bytes, receive_bytes,
                             receive_alignment, "recv_out_window", d.recv_out));
    NCCLCHECK(bindStoreWindow(group, c.return_in_window, c.return_in_window_bytes,
                             return_bytes, dev::ll::kStoreTmaAlignment, "return_in_window", d.return_in));
    NCCLCHECK(bindStoreWindow(group, c.combine_out_window, c.combine_out_window_bytes,
                             capacity * return_row_bytes, dev::ll::kStoreTmaAlignment, "combine_out_window", d.combine_out));
    if (d.variant.records_dst && !dev::memoryExtentsDisjoint(
            {reinterpret_cast<uintptr_t>(d.return_in.base), return_bytes},
            {reinterpret_cast<uintptr_t>(d.combine_out.base), capacity * return_row_bytes})) {
        fprintf(stderr, "ncclEpPrepareDevHandle: one-sided Combine output overlaps live Return rows\n");
        return ncclInvalidArgument;
    }
    const auto receive_base = reinterpret_cast<uintptr_t>(d.recv_out.base);
    if (waves == 2) {
        const auto return_base = reinterpret_cast<uintptr_t>(d.return_in.base);
        if (c.recv_out_window_bytes > UINTPTR_MAX - receive_base ||
            c.return_in_window_bytes > UINTPTR_MAX - return_base ||
            !dev::memoryExtentsDisjoint({receive_base, receive_bytes},
                {return_base + d.wave_window_strides.return_in_slot_bytes, return_bytes}) ||
            !dev::memoryExtentsDisjoint({return_base, return_bytes},
                {receive_base + d.wave_window_strides.recv_out_slot_bytes, receive_bytes})) {
            fprintf(stderr, "ncclEpPrepareDevHandle: receive and return storage overlaps across wave slots\n");
            return ncclInvalidArgument;
        }
    }
    if (d.zero_copy != 0 || (d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa && !indexed)) {
        // Staged LSA CFT also places the local rank's rows in the output.
        const dev::MemoryExtent dispatch_input{reinterpret_cast<uintptr_t>(d.dispatch_in.base),
                                                capacity * input_row_bytes};
        for (size_t slot = 0; slot < waves; ++slot) {
            const size_t offset = slot * d.wave_window_strides.recv_out_slot_bytes;
            if (!dev::memoryExtentsDisjoint(dispatch_input, {receive_base + offset, receive_bytes})) {
                fprintf(stderr, "ncclEpPrepareDevHandle: direct receive overlaps Dispatch input\n");
                return ncclInvalidArgument;
            }
        }
    }
    d.recv_row_bytes = recv_row_bytes;
    if (indexed) {
        d.recv_sources = reinterpret_cast<ncclEpDevRecvSource_t*>(static_cast<uint8_t*>(d.recv_out.base) +
                                                                 rows * recv_row_bytes);
    }

    if (!tensorIsInitialised(c.topk_weights) ||
        (c.topk_weights->datatype != ncclFloat32 && c.topk_weights->datatype != ncclBfloat16)) {
        return ncclInvalidArgument;
    }
    void* ptr = nullptr;
    d.topk_weights_datatype = c.topk_weights->datatype;
    NCCLCHECK(bindStoreTensor(group, c.topk_weights, d.topk_weights_datatype, 1, {capacity, shape.topk},
                              "topk_weights", ptr));
    d.topk_weights = ptr;
    NCCLCHECK(bindStoreTensor(group, &route, route.datatype, 1, {static_cast<size_t>(parent->num_tokens), shape.topk},
                             "parent routing", ptr));
    d.routing = {ptr, parent->num_tokens, route.datatype == ncclInt64};
    NCCLCHECK(planStoreGeometry(group, record, channel_group_warps, c.threads_per_cta == 0));
    if (c.dispatch_in_scales != nullptr) {
        const size_t scales = d.scales_per_token;
        NCCLCHECK(bindStoreTensor(group, c.dispatch_in_scales, d.scale_datatype, 1, {capacity, scales},
                                  "dispatch_in_scales", ptr));
        if (reinterpret_cast<uintptr_t>(ptr) % dev::ll::kStoreTmaAlignment != 0) {
            return ncclInvalidArgument;
        }
        d.dispatch_in_scales = ptr;
    }
    NCCLCHECK(bindStoreOutputs(group, c, d));
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa && !indexed && scale_bytes != 0) {
        const dev::MemoryExtent scales_in{reinterpret_cast<uintptr_t>(d.dispatch_in_scales), capacity * scale_bytes};
        const dev::MemoryExtent scales_out{reinterpret_cast<uintptr_t>(d.recv_out_scales), rows * waves * scale_bytes};
        const dev::MemoryExtent data_in{reinterpret_cast<uintptr_t>(d.dispatch_in.base), capacity * input_row_bytes};
        const dev::MemoryExtent data_out{receive_base, c.recv_out_window_bytes};
        if (!dev::memoryExtentsDisjoint(scales_in, scales_out) ||
            !dev::memoryExtentsDisjoint(scales_in, data_out) ||
            !dev::memoryExtentsDisjoint(data_in, scales_out) ||
            !dev::memoryExtentsDisjoint(data_out, scales_out)) {
            fprintf(stderr, "ncclEpPrepareDevHandle: CFT token or scale output aliases a live buffer\n");
            return ncclInvalidArgument;
        }
    }

    setStoreInfo(d, group->num_attn_ranks, record.info);
    return ncclSuccess;
}

// The Device protocol owns the LL payload banks. Mask recovery also
// resets the Host signal prefix and the optional Lamport landing region.
// Keep recovery and every live descriptor disjoint from those writes.
static ncclResult_t planGroupWorkspace(ncclEpHandle_t parent, EpPreparedDeviceHandle& record) {
    const auto group = parent->group;
    const auto& layout = record.binding.workspace_layout;
    constexpr size_t alignment = 256; // Both hierarchy banks and CFT counter lines.
    static_assert(alignment % dev::ll::kStoreCftCounterStride == 0);
    static_assert(alignment % dev::ll::kStoreWindowAlignment == 0);
    const size_t contexts = std::max(1, group->ll_gin_context_count);
    const size_t ranks = group->nRanks;
    if (ranks > SIZE_MAX / sizeof(uint64_t) / 2 / contexts) {
        return ncclInvalidArgument;
    }
    record.recovery_phase_bytes = ranks * contexts * sizeof(uint64_t);
    const size_t recovery_bytes = 2 * record.recovery_phase_bytes;
    const size_t prefix = group->config.enable_mask ? 2 * parent->ll.layout.signal_slot_stride : 0;
    const auto& lamport = group->ll_lamport_region;
    const size_t limit = group->config.enable_mask && lamport.valid() ?
        lamport.round_offset : group->rdma_buffer_size_alloc;
    record.recovery_offset = prefix;
    record.window_bytes = group->rdma_buffer_size_alloc;
    if (prefix > SIZE_MAX - recovery_bytes) {
        return ncclInvalidArgument;
    }

    // First fit in address order. The parent returns its slices on destruction.
    size_t next = prefix + recovery_bytes;
    for (auto* live = group->prepared_device_handles; ; live = live->group_next) {
        if (next > SIZE_MAX - (alignment - 1)) {
            return ncclInvalidArgument;
        }
        const size_t begin = nccl_ep::align(next, alignment);
        if (layout.total_bytes > SIZE_MAX - begin) {
            return ncclInvalidArgument;
        }
        const size_t end = begin + layout.total_bytes;
        if (live == nullptr) {
            if (end > limit) {
                const size_t tail = group->config.enable_mask ? lamport.reserved_bytes : 0;
                if (tail > SIZE_MAX - end || end + tail > SIZE_MAX - (alignment - 1)) {
                    return ncclInvalidArgument;
                }
                const size_t required = nccl_ep::align(end + tail, alignment);
                if (group->config.rdma_buffer_size != NCCL_EP_AUTO || group->prepared_device_handles != nullptr) {
                    fprintf(stderr, "ncclEpPrepareDevHandle: LL window needs %zu bytes, has %zu. "
                                    "Increase rdma_buffer_size or release unused parents.\n",
                            required, group->rdma_buffer_size_alloc);
                    return ncclInvalidUsage;
                }
                record.window_bytes = required;
            }
            record.workspace_begin = begin;
            break;
        }
        if (end <= live->workspace_begin) {
            record.workspace_begin = begin;
            break;
        }
        next = live->workspace_begin + live->binding.workspace_layout.total_bytes;
    }
    return ncclSuccess;
}

// AUTO growth only, before publishing any descriptor. Keep the current window
// intact until all ranks have storage and the replacement is registered.
static ncclResult_t growDeviceWindow(ncclEpGroup_t group, EpPreparedDeviceHandle& record) {
    void* buffer = nullptr;
    const auto stream = group->dev_prepare_stream;
    auto local = ncclMemAlloc(&buffer, record.window_bytes);
    if (local == ncclSuccess && cudaMemsetAsync(buffer, 0, record.window_bytes, stream) != cudaSuccess) {
        local = ncclUnhandledCudaError;
    }
    const auto result = agreeStorePreparation(group, local, record);
    if (result != ncclSuccess) {
        if (buffer != nullptr && ncclMemFree(buffer) != ncclSuccess) {
            group->retained_ll_buffer = buffer;
        }
        return result;
    }

    ncclWindow_t window = nullptr;
    const int flags = ll_window_flags(group->ll_cft_buffers.initialized);
    local = ncclCommWindowRegister(group->comm, buffer, record.window_bytes, &window, flags);
    if (local != ncclSuccess) {
        // A failed collective may leave a registration on some ranks.
        group->retained_ll_buffer = buffer;
        return local;
    }

    // No Host exchange or live descriptor can reference the previous window.
    std::swap(group->ll_window, window);
    std::swap(group->rdma_buffer, buffer);
    group->rdma_buffer_size_alloc = record.window_bytes;
    if (group->ll_lamport_region.valid()) {
        const auto shape = nccl_ep::lamport_region_shape(
            group->config.max_dispatch_tokens_per_rank, group->config.max_token_bytes, group->nMaxRanks,
            group->ll_lamport_region.capacity_topk);
        group->ll_lamport_region = nccl_ep::lamport_region_at_tail(shape, record.window_bytes);
    }
    if (group->ll_hier.numLogicalCtas != 0) {
        group->ll_hier.buffer = static_cast<uint8_t*>(group->rdma_buffer);
        group->ll_hier.window = group->ll_window;
    }
    local = ncclCommWindowDeregister(group->comm, window);
    if (local == ncclSuccess) {
        local = ncclMemFree(buffer);
    }
    if (local != ncclSuccess) {
        group->retained_ll_buffer = buffer;
    }
    if (cudaMemcpy(group->nccl_wins, &group->ll_window, sizeof(ncclWindow_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        local = ncclUnhandledCudaError;
    }
    return agreeStorePreparation(group, local, record);
}

// All offsets passed to the kernels are relative to the group registration.
static void bindGroupWorkspace(ncclEpGroup_t group, EpPreparedDeviceHandle& record) {
    auto& b = record.binding;
    auto& layout = b.workspace_layout;
    auto& hierarchy = record.descriptor.hierarchy;
    auto& hier = hierarchy.resources;
    if (hier.numLogicalCtas != 0) {
        hierarchy.send_offset += record.workspace_begin;
        hierarchy.relay_signal_offset += record.workspace_begin;
        hier.relayOffset += record.workspace_begin;
        hier.finalOffset += record.workspace_begin;
        hier.readyOffset += record.workspace_begin;
        hier.doneOffset += record.workspace_begin;
        hier.arrivalsOffset += record.workspace_begin;
        hier.flatCompletionOffset += record.workspace_begin;
    }
    b.window = group->ll_window;
    b.workspace = static_cast<uint8_t*>(group->rdma_buffer);
    for (auto* region : {&layout.dispatch_staging, &layout.dispatch_receive, &layout.dispatch_flags,
                         &layout.return_staging, &layout.return_receive, &layout.return_flags,
                         &layout.read_done, &layout.total_tokens, &layout.retirement_flags,
                         &layout.dispatch_signals, &layout.return_signals, &layout.cft_byte_counters,
                         &layout.cft_return_counters, &layout.cft_completion_counters,
                         &layout.cft_completion_markers}) {
        region->offset_bytes += record.workspace_begin;
    }
}

static ncclResult_t releaseStoreHandle(ncclEpGroup_t group, EpPreparedDeviceHandle& record) {
    ncclResult_t result = ncclSuccess;
    if (record.device != nullptr) {
        if (group->alloc.free_fn(record.device, group->alloc.context) != cudaSuccess) {
            result = ncclUnhandledCudaError;
        } else {
            record.device = nullptr;
        }
    }
    if (record.error_host != nullptr) {
        if (cudaFreeHost(record.error_host) == cudaSuccess) {
            record.error_host = nullptr;
        } else if (result == ncclSuccess) {
            result = ncclUnhandledCudaError;
        }
    }
    return result;
}

static void attachStoreHandle(ncclEpHandle_t parent, EpPreparedDeviceHandle* record) {
    record->next = parent->prepared_device_handles;
    parent->prepared_device_handles = record;
    auto** link = &parent->group->prepared_device_handles;
    while (*link != nullptr && (*link)->workspace_begin < record->workspace_begin) {
        link = &(*link)->group_next;
    }
    record->group_next = *link;
    *link = record;
}

// One local allocation per descriptor. The transport window is borrowed from
// the group and never deregistered when a parent releases its handles.
static ncclResult_t allocateStoreHandle(ncclEpGroup_t group, EpPreparedDeviceHandle& record) {
    auto& d = record.descriptor;
    auto& b = record.binding;
    constexpr size_t alignment = dev::ll::kStoreWindowAlignment;
    constexpr size_t binding = nccl_ep::align(sizeof(d), alignment);
    constexpr size_t control = nccl_ep::align(binding + sizeof(b), alignment);
    constexpr size_t local = nccl_ep::align(control + sizeof(*b.control), alignment);
    if (b.local_layout.total_bytes > SIZE_MAX - local) {
        return ncclInvalidArgument;
    }
    void* allocation = nullptr;
    if (group->alloc.alloc_fn(&allocation, local + b.local_layout.total_bytes, group->alloc.context) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    auto* base = static_cast<uint8_t*>(allocation);
    record.device = reinterpret_cast<ncclEpDevHandle_t*>(base);
    record.device_binding = reinterpret_cast<dev::ll::StoreBinding*>(base + binding);
    b.control = reinterpret_cast<dev::ll::StoreControl*>(base + control);
    b.local = base + local;
    if (cudaHostAlloc(reinterpret_cast<void**>(&record.error_host), sizeof(int), cudaHostAllocMapped) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    *record.error_host = 0;
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d.async_error_flag), record.error_host, 0) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    return ncclSuccess;
}

static ncclResult_t resetStoreWaveState(const EpPreparedDeviceHandle& record, cudaStream_t stream) {
    const auto& b = record.binding;
    const auto& layout = b.workspace_layout;
    const auto& hier = record.descriptor.hierarchy.resources;
    if (hier.numLogicalCtas != 0 &&
        cudaMemsetAsync(b.workspace + hier.readyOffset, 0, 2 * hier.controlBankStride, stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    const dev::ll::StoreBufferRegion flags[] = {
        layout.dispatch_flags, layout.return_flags, layout.retirement_flags, layout.dispatch_signals,
        layout.return_signals, layout.cft_byte_counters, layout.cft_return_counters,
        layout.cft_completion_counters, layout.read_done,
    };
    for (unsigned slot = 0; slot < b.banks; ++slot) {
        if (record.descriptor.combine_kernel == dev::ll::LlCombineKernel::k2SidedLamportRmLsa &&
            cudaMemsetAsync(b.workspace + slot * layout.bytes_per_wave + layout.return_receive.offset_bytes,
                            nccl_ep::lamport::kSentinelByte, layout.return_receive.size_bytes, stream) != cudaSuccess) {
            return ncclUnhandledCudaError;
        }
        if (record.descriptor.cft[slot].lamportHdr &&
            cudaMemsetAsync(b.workspace + slot * layout.bytes_per_wave + layout.dispatch_receive.offset_bytes,
                            nccl_ep::lamport::kSentinelByte, layout.dispatch_receive.size_bytes, stream) != cudaSuccess) {
            return ncclUnhandledCudaError;
        }
        if (record.descriptor.dev_slot.channel_dispatch &&
            cudaMemsetAsync(b.workspace + slot * layout.bytes_per_wave + layout.dispatch_staging.offset_bytes,
                            0, layout.dispatch_staging.size_bytes, stream) != cudaSuccess) {
            return ncclUnhandledCudaError;
        }
        for (const auto& region : flags) {
            if (region.size_bytes != 0 &&
                cudaMemsetAsync(b.workspace + slot * layout.bytes_per_wave + region.offset_bytes,
                                0, region.size_bytes, stream) != cudaSuccess) {
                return ncclUnhandledCudaError;
            }
        }
    }
    if (cudaMemsetAsync(b.local, 0, b.local_layout.total_bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(b.control, 0, sizeof(*b.control), stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    auto* control = reinterpret_cast<uint8_t*>(b.control);
    for (unsigned slot = 0; slot < dev::ll::kStoreMaxWaves; ++slot) {
        const size_t offset = offsetof(dev::ll::StoreControl, waves) +
                              slot * sizeof(dev::ll::StoreControl::Wave) + offsetof(dev::ll::StoreControl::Wave, active);
        if (cudaMemsetAsync(control + offset, 0xff, sizeof(uint64_t), stream) != cudaSuccess) {
            return ncclUnhandledCudaError;
        }
    }
    return ncclSuccess;
}

// Keep the bank-zero addresses in the kernel arguments. A channel worker
// only needs the epoch parity to select its local and peer-visible banks.
static void bindStoreChannelArguments(ncclEpDevHandle& d, const dev::ll::StoreBinding& b) {
    const auto& w = b.workspace_layout;
    const auto& l = b.local_layout;
    auto local = [&](const dev::ll::StoreBufferRegion& region) {
        return reinterpret_cast<int*>(b.local + region.offset_bytes);
    };
    d.dev_slot.workspace_window = b.window;
    d.dev_slot.local_stride_bytes = l.bytes_per_wave;
    d.dev_slot.expected = local(l.expected);
    d.dev_slot.expert_mask = reinterpret_cast<uint64_t*>(b.local + l.expert_mask.offset_bytes);
    d.dev_slot.skip_stale_fill = b.skip_stale_fill;
    const int warps = d.threads_per_cta / dev::kThreadsPerWarp;
    d.dispatch.numWarpGroups = nccl_ep::ceil_div(d.num_experts, static_cast<int>(d.dispatch_ctas));
    d.dispatch.numWarpsPerGroup = std::max(1, warps / d.dispatch.numWarpGroups);
    const int recv_channels = d.cft[0].countedPayload ? d.num_ranks : d.num_experts;
    d.dev_slot.recv_channels_per_worker = nccl_ep::ceil_div(recv_channels, static_cast<int>(d.recv_ctas));
    d.dev_slot.recv_warps_per_channel = std::max(1, warps / d.dev_slot.recv_channels_per_worker);
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa) {
        d.cft_recv.groups = warps / d.dev_slot.recv_warps_per_channel;
        d.cft_recv.group_reciprocal = nccl_ep::ceil_div(
            dev::DevCftRecvGeometry::kWarpScale, d.dev_slot.recv_warps_per_channel);
    }
    // Return and Combine can have different worker counts. Each group
    // services additional channels in strides when there are fewer warps.
    auto groups = [&](unsigned workers) {
        return std::min(warps, nccl_ep::ceil_div(d.num_experts, static_cast<int>(workers)));
    };
    d.dev_slot.return_channels_per_worker = groups(d.return_ctas);
    d.dev_slot.return_warps_per_channel = warps / d.dev_slot.return_channels_per_worker;
    d.combine.numWarpGroups = groups(d.combine_ctas);
    d.combine.numWarpsPerGroup = warps / d.combine.numWarpGroups;
    d.dispatch.rdmaBuf = b.workspace;
    d.dispatch.payloadSlotStride = w.bytes_per_wave;
    d.dispatch.sendOff = w.dispatch_staging.offset_bytes;
    d.dispatch.recvOff = w.dispatch_receive.offset_bytes;
    d.dispatch.recvCntOff = w.dispatch_flags.offset_bytes;
    d.dispatch.rankSentCnt = local(l.sent);
    d.dispatch.rankDone = local(l.completed);
    d.dispatch.rankArrivedCnt = local(l.ready);
    d.dispatch.outSrcInfo = local(l.source_info);
    d.combine.recvOff = w.return_receive.offset_bytes;
    d.combine.recvFlagOff = w.return_flags.offset_bytes;
    d.combine.combineSync = local(l.return_arrived);
    if (d.variant.records_dst) {
        d.dst_info = local(l.destinations);
        d.combine.readDoneOffBase = w.read_done.offset_bytes;
        d.dispatch.totalTokenOff = w.total_tokens.offset_bytes;
        // LSA consumes per-rank workspace flags directly, leaving the
        // local Return readiness cache available for the per-wave pick.
        d.want_1sided = local(l.return_ready);
    }
}

// Share the group's fabric endpoints. Keep the counters, cumulative targets
// and payload banks private to this handle until its parent is destroyed.
static ncclResult_t bindCountedDispatch(ncclEpGroup_t group, EpPreparedDeviceHandle& record) {
    const auto& b = record.binding;
    const auto& layout = b.workspace_layout;
    auto& d = record.descriptor;
    const char* reason = nullptr;
    uint64_t endpoint = 0;
    const auto result = nccl_ep_cft_window_offset(
        &group->ll_cft_buffers, d.rank, group->nMaxRanks, b.window, record.workspace_begin, 1,
        layout.total_bytes, &endpoint, &reason);
    if (result != ncclSuccess || endpoint % 256 != 0 || endpoint > UINT64_MAX - layout.total_bytes) {
        fprintf(stderr, "ncclEpPrepareDevHandle: invalid counted workspace: %s\n",
                reason == nullptr ? "unaligned or overflowing endpoint offset" : reason);
        return ncclInvalidUsage;
    }
    uint64_t output = 0;
    uint64_t scales = 0;
    if (d.zero_copy) {
        const auto bind = [&](ncclWindow_t window, size_t offset, size_t stride, uint64_t& destination) {
            const auto status = nccl_ep_cft_window_offset(&group->ll_cft_buffers, d.rank, group->nMaxRanks,
                window, offset, d.waves_in_flight, stride, &destination, &reason);
            if (status != ncclSuccess || destination > UINT64_MAX - d.waves_in_flight * stride) {
                fprintf(stderr, "ncclEpPrepareDevHandle: invalid CFT output window: %s\n",
                        reason == nullptr ? "endpoint range overflow" : reason);
                return ncclInvalidUsage;
            }
            return ncclSuccess;
        };
        NCCLCHECK(bind(d.recv_out.window, 0, d.wave_window_strides.recv_out_slot_bytes, output));
        if (d.dispatch_quant == NCCL_EP_DISP_QUANT_FWD) {
            NCCLCHECK(bind(d.recv_out_scales_window, d.recv_out_scales_offset,
                           d.wave_window_strides.recv_out_scales_slot_bytes, scales));
        }
    }
    if (d.combine_kernel == dev::ll::LlCombineKernel::kCftRm) {
        const auto inbox = layout.dispatch_receive.offset_bytes;
        const auto& local = b.local_layout;
        d.counted_combine = {
            layout.return_receive.offset_bytes - inbox,
            layout.cft_return_counters.offset_bytes - inbox,
            layout.cft_completion_markers.offset_bytes - inbox,
            layout.cft_completion_counters.offset_bytes - inbox,
            local.cft_return_targets.offset_bytes - local.cft_byte_targets.offset_bytes,
        };
    }
    for (unsigned bank = 0; bank < b.banks; ++bank) {
        auto& cft = d.cft[bank];
        if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kCftRmLsa) {
            const unsigned slot = bank % d.waves_in_flight;
            cft.outputOffset = output + slot * d.wave_window_strides.recv_out_slot_bytes;
            cft.scaleOutputOffset = scales + slot * d.wave_window_strides.recv_out_scales_slot_bytes;
            cft.recvLanesPerRank = cft.countedPayload ? 1 : d.num_local_experts;
            cft.expertRankReciprocal = UINT32_MAX / static_cast<uint32_t>(d.num_local_experts);
        }
        const size_t offset = bank * layout.bytes_per_wave;
        const size_t receive = offset + layout.dispatch_receive.offset_bytes;
        cft.peerLeIds = group->ll_cft_buffers.peer_le_dev;
        cft.recvBase = b.workspace + receive;
        cft.parityOff = endpoint + (receive - record.workspace_begin);
        cft.srcRankRegionBytes = layout.dispatch_receive.size_bytes / d.num_ranks;
        cft.bytesCntrBaseOff = layout.cft_byte_counters.offset_bytes - layout.dispatch_receive.offset_bytes;
        cft.recvByteCounters = reinterpret_cast<uint64_t*>(b.workspace + offset + layout.cft_byte_counters.offset_bytes);
        cft.cumulByteExpect = reinterpret_cast<uint64_t*>(
            b.local + bank * b.local_layout.bytes_per_wave + b.local_layout.cft_byte_targets.offset_bytes);
    }
    return ncclSuccess;
}

static ncclResult_t initializeStoreHandle(EpPreparedDeviceHandle& record, cudaStream_t stream) {
    auto& d = record.descriptor;
    const auto& b = record.binding;
    d.store = record.device_binding;
    d.dev_slot.control = b.control;
    if (d.dispatch_algo == dev::ll::LlDispatchAlgo::kHierarchical) {
        d.hierarchy.resources.window = b.window;
        d.hierarchy.resources.buffer = b.workspace;
        d.hierarchy.return_signal_offset = b.workspace_layout.return_signals.offset_bytes;
        // The actual CTA width is chosen by the caller, independently of Dispatch.
        const auto channels = [&](unsigned workers) {
            return std::min(dev::kMaxWarpsPerCta + 1, nccl_ep::ceil_div(static_cast<unsigned>(d.num_experts), workers));
        };
        d.hierarchy.ordered_channels =
            d.waves_in_flight == 1 && d.rank_mask == nullptr && d.lsa_shared_stride_per_warp != 0;
        d.hierarchy.rank_reciprocal = UINT32_MAX / static_cast<unsigned>(d.num_ranks);
        d.hierarchy.return_channels = channels(d.return_ctas);
        d.hierarchy.combine_channels = channels(d.combine_ctas);
        d.combine.sendOff = b.workspace_layout.return_staging.offset_bytes;
    }
    if (d.dev_slot.channel_dispatch || d.dispatch_algo == dev::ll::LlDispatchAlgo::kHierarchical) {
        bindStoreChannelArguments(d, b);
    }
    if (resetStoreWaveState(record, stream) != ncclSuccess ||
        cudaMemcpyAsync(record.device_binding, &b, sizeof(b), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(record.device, &d, sizeof(d), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaStreamSynchronize(stream);
        return ncclUnhandledCudaError;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    return ncclSuccess;
}

static ncclResult_t prepareDeviceRecovery(ncclEpGroup_t group, const EpPreparedDeviceHandle& record) {
    if (group->device_recovery.phase_bytes != 0) {
        return ncclSuccess;
    }
    // CUDA can synchronize the context on the first launch of a lazy-loaded kernel.
    ncclResult_t local = dev::ll::preloadRecoveryKernels();
    if (local == ncclSuccess && group->config.enable_mask) {
        try {
            local = nccl_ep::ll::preload_clean_low_latency_buffer(
                group->device_sm, nccl_ep_env_flag_on(group->env.nucs));
        } catch (const std::exception& error) {
            fprintf(stderr, "ncclEpPrepareDevHandle: LL mask cleanup preload failed: %s\n", error.what());
            local = ncclSystemError;
        }
    }
    auto* base = record.binding.workspace + record.recovery_offset;
    if (local == ncclSuccess && cudaMemsetAsync(base, 0, 2 * record.recovery_phase_bytes,
                                                 group->dev_prepare_stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    return local;
}

ncclResult_t ncclEpPrepareDevHandle(
    const ncclEpDevHandle_t** output, ncclEpHandle_t parent, const ncclEpDevHandleConfig_t* config, cudaStream_t stream) {
    if (output != nullptr) {
        *output = nullptr;
    }
    if (parent == nullptr || parent->group == nullptr) {
        return ncclInvalidArgument;
    }
    auto* group = parent->group;
    if (group->config.algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
        return ncclInvalidUsage;
    }
    auto* record = new (std::nothrow) EpPreparedDeviceHandle;
    EpPreparedDeviceHandle empty{};
    ncclResult_t local = ncclInvalidArgument;
    const auto recovery_status = deviceRecoveryStatus(group->device_recovery);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (record == nullptr) {
        local = ncclSystemError;
    } else if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
        local = ncclUnhandledCudaError;
    } else if (capture != cudaStreamCaptureStatusNone) {
        fprintf(stderr, "ncclEpPrepareDevHandle: preparation requires a stream outside graph capture\n");
        local = ncclInvalidUsage;
    } else if (group->config.elasticity_mode == NCCL_EP_ELASTICITY_ON) {
        fprintf(stderr, "ncclEpPrepareDevHandle: device handles require a fixed-membership group\n");
        local = ncclInvalidUsage;
    } else if (group->retained_ll_buffer != nullptr) {
        local = ncclSystemError;
    } else if (group->ll_execution == LlExecution::Host) {
        fprintf(stderr, "ncclEpPrepareDevHandle: use a separate LL group for Device execution.\n");
        local = ncclInvalidUsage;
    } else if (recovery_status != ncclSuccess) {
        local = recovery_status;
    } else if (output != nullptr) {
        local = planStoreHandle(parent, config, *record);
        if (local == ncclSuccess) {
            local = planGroupWorkspace(parent, *record);
        }
    }
    auto result = agreeStorePreparation(group, local, record == nullptr ? empty : *record);
    if (result != ncclSuccess) {
        delete record;
        return result;
    }
    // Initialization can overwrite Host signal words. Commit the protocol
    // after plan agreement, before any rank can start initializing banks.
    group->ll_execution = LlExecution::Device;
    // No new registration for a fitting plan or an existing descriptor.
    if (record->window_bytes > group->rdma_buffer_size_alloc) {
        result = growDeviceWindow(group, *record);
        if (result != ncclSuccess) {
            delete record;
            return result;
        }
    }
    bindGroupWorkspace(group, *record);
    local = allocateStoreHandle(group, *record);
    if (local == ncclSuccess && record->descriptor.dispatch_cft) {
        local = bindCountedDispatch(group, *record);
    }
    if (local == ncclSuccess) {
        local = initializeStoreHandle(*record, stream);
    }
    if (local == ncclSuccess) {
        local = prepareDeviceRecovery(group, *record);
    }
    // Also orders first-use recovery initialization on dev_prepare_stream.
    result = agreeStorePreparation(group, local, *record);
    if (result != ncclSuccess) {
        const auto cleanup = releaseStoreHandle(group, *record);
        if (cleanup != ncclSuccess) {
            fprintf(stderr, "ncclEpPrepareDevHandle: cleanup failed: %s\n", ncclGetErrorString(cleanup));
            attachStoreHandle(parent, record);
        } else {
            delete record;
        }
        return result;
    }
    group->device_recovery.offset = record->recovery_offset;
    group->device_recovery.phase_bytes = record->recovery_phase_bytes;
    record->published = true;
    attachStoreHandle(parent, record);
    *output = record->device;
    return ncclSuccess;
}

static const EpPreparedDeviceHandle* findStoreHandle(ncclEpHandle_t parent, const ncclEpDevHandle_t* device) {
    if (parent == nullptr || device == nullptr) {
        return nullptr;
    }
    for (auto* record = parent->prepared_device_handles; record != nullptr; record = record->next) {
        if (record->published && record->device == device) {
            return record;
        }
    }
    return nullptr;
}

ncclResult_t ncclEpGetDevHandleInfo(
    ncclEpHandle_t parent, const ncclEpDevHandle_t* device, ncclEpDevHandleInfo_t* info) {
    EP_VALIDATE_STRUCT(info, NCCL_EP_DEV_HANDLE_INFO);
    const auto* record = findStoreHandle(parent, device);
    if (record == nullptr) {
        return ncclInvalidArgument;
    }
    *info = record->info;
    return ncclSuccess;
}

ncclResult_t ncclEpQueryDevGeometry(
    ncclEpHandle_t parent, const ncclEpDevHandle_t* device, ncclEpDevOperation_t operation,
    ncclEpDevWarpGroupConfig_t* config) {
    const auto* record = findStoreHandle(parent, device);
    if (record == nullptr || config == nullptr) {
        return ncclInvalidArgument;
    }
    return dev::resolveDeviceGeometry(record->geometry, operation, *config) ? ncclSuccess : ncclInvalidArgument;
}

ncclResult_t ncclEpHandleDestroy(ncclEpHandle_t handle) {
    if (!handle) return ncclSuccess;

    if (handle->prepared_device_handles != nullptr) {
        NCCLCHECK(deviceRecoveryStatus(handle->group->device_recovery));
        if (cudaDeviceSynchronize() != cudaSuccess) {
            return ncclUnhandledCudaError;
        }
        bool drain_sources = false;
        for (auto* record = handle->prepared_device_handles; record != nullptr; record = record->next) {
            if (!record->published) {
                continue;
            }
            dev::ll::StoreControl control{};
            if (cudaMemcpy(&control, record->binding.control, sizeof(control), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return ncclUnhandledCudaError;
            }
            const auto& d = record->descriptor;
            // A hierarchical sender can post before worker zero publishes
            // active. A failed wave still owns its window until recovery.
            const bool hierarchical = d.dispatch_algo == dev::ll::LlDispatchAlgo::kHierarchical;
            if (hierarchical && control.error != 0) {
                fprintf(stderr, "ncclEpHandleDestroy: recover failed hierarchical exchange before destruction\n");
                return ncclRemoteError;
            }
            drain_sources |= control.oldest != 0 && hierarchical &&
                             d.lsa_shared_stride_per_warp != 0 && d.waves_in_flight == 1 && d.rank_mask == nullptr;
            for (const auto& wave : control.waves) {
                if (wave.active != UINT64_MAX && wave.active >= control.oldest) {
                    if (__atomic_load_n(record->error_host, __ATOMIC_ACQUIRE) != 0) {
                        fprintf(stderr, "ncclEpHandleDestroy: failed device wave still owns peer-visible storage\n");
                        return ncclRemoteError;
                    }
                    fprintf(stderr, "ncclEpHandleDestroy: release outstanding device waves first\n");
                    return ncclInvalidUsage;
                }
            }
        }
        if (drain_sources) {
            // A final channel Return may still be reading private staging.
            // Drain all descriptors before returning their slices to the group.
            auto* group = handle->group;
            uint64_t timeout_ns = 0;
            NCCLCHECK(ncclEpGroupGetTimeout(group, &timeout_ns));
            const auto result = dev::ll::drainStoreSources(
                group->nccl_dev_comm, group->nRanks, group->dev_prepare_stream, group->comm, timeout_ns);
            if (result != ncclSuccess) {
                // The drain may still be live. Only communicator abort is safe.
                group->device_recovery.phase = DeviceRecoveryPhase::Failed;
                group->device_recovery.terminal_error = result;
                fprintf(stderr, "ncclEpHandleDestroy: rank %d failed to drain GIN (%s), abort communicator\n",
                        group->rank, ncclGetErrorString(result));
                return result;
            }
        }
        while (handle->prepared_device_handles != nullptr) {
            auto* record = handle->prepared_device_handles;
            record->published = false;
            NCCLCHECK(releaseStoreHandle(handle->group, *record));
            handle->prepared_device_handles = record->next;
            auto** link = &handle->group->prepared_device_handles;
            while (*link != record) {
                link = &(*link)->group_next;
            }
            *link = record->group_next;
            delete record;
        }
        if (handle->group->prepared_device_handles == nullptr) {
            handle->group->device_recovery = {};
        }
    }

    if (handle->group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        if (handle->ll.owns_handle_mem && handle->ll.handle_mem) {
            handle->group->alloc.free_fn(handle->ll.handle_mem, handle->group->alloc.context);
            handle->ll.handle_mem = nullptr;
        }
    } else if (handle->group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        if (handle->ht.owns_handle_mem) {
            if (handle->ht.preprocessing_block) {
                handle->group->alloc.free_fn(handle->ht.preprocessing_block, handle->group->alloc.context);
                handle->ht.preprocessing_block = nullptr;
            }
        }
    }

    delete[] handle->topk_idx.sizes;
    delete handle;
    return ncclSuccess;
}

// EP Operations

// Stream-ordered variant: the readback runs after prior work on `stream`
// (e.g. the ncclEpUpdateHandle scan), so callers on the same stream need no
// separate synchronization.
static ncclResult_t ht_query_num_recv_tokens(ncclEpHandle_t handle, cudaStream_t stream, unsigned int* num_recv_tokens) {
    if (handle->group->config.algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        return ncclInvalidUsage;
    }
    // EM modes: total padded slots is the user-visible recv-token count.
    // em_scan_kernel publishes it as em_internal_offsets[experts_per_rank].
    // FLAT mode: num_tokens_for_experts holds the raw recv count.
    if (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        int64_t em_padded_total;
        CUDA_CHECK(cudaMemcpyAsync(
            &em_padded_total,
            handle->ht.expert_token_offsets + handle->group->num_local_experts,
            sizeof(em_padded_total),
            cudaMemcpyDeviceToHost,
            stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        assert(em_padded_total >= 0);
        *num_recv_tokens = static_cast<unsigned int>(em_padded_total);
        return ncclSuccess;
    }
    int32_t actual_recv_tokens;
    CUDA_CHECK(cudaMemcpyAsync(
        &actual_recv_tokens,
        handle->ht.num_tokens_for_experts,
        sizeof(actual_recv_tokens),
        cudaMemcpyDeviceToHost,
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    assert(actual_recv_tokens >= 0);
    *num_recv_tokens = static_cast<unsigned int>(actual_recv_tokens);
    return ncclSuccess;
}

namespace {

// Maps env.dispatch_lsa (NCCL_EP_DISPATCH_LSA, choices {"simt", "tma", "universal"} indexed
// 0/1/2) to NcclEpDispatchLsaMode; unset defaults to kTma (the TMA kernel is the default LSA
// dispatch path -- see NcclEpDispatchLsaMode's doc comment in device/ll_ep_adapter.cuh).
nccl_ep::ll::NcclEpDispatchLsaMode resolve_dispatch_lsa_mode(const ncclEpEnvConfig& env) {
    if (!env.dispatch_lsa.is_set) return nccl_ep::ll::NcclEpDispatchLsaMode::kTma;
    switch (env.dispatch_lsa.value.ul) {
        case 0: return nccl_ep::ll::NcclEpDispatchLsaMode::kSimt;
        case 1: return nccl_ep::ll::NcclEpDispatchLsaMode::kTma;
        default: return nccl_ep::ll::NcclEpDispatchLsaMode::kUniversal;
    }
}

// The LSA-CFT dispatch settings of a group: the NCCL_EP_LL_CFT_* tuning variables with the default for each unset
// one. nccl_ep_env_init has parsed and checked them; a malformed or out-of-range value is unset there, with a
// warning. 0 means off in every variable; a destination split of 0 is the same as 1, one CTA per token.
// To add a variable: a field in ncclEpEnvConfig with its parse and print lines (nccl_ep_env.h, nccl_ep_env.cc), a
// field in LlCftDispatchSettings (device/ll_ep_adapter.cuh), and its line here.
nccl_ep::ll::LlCftDispatchSettings resolve_ll_cft_dispatch_settings(const ncclEpEnvConfig& env) {
    nccl_ep::ll::LlCftDispatchSettings settings;
    settings.lsa = nccl_ep_env_flag_not_off(env.ll_cft_lsa);
    if (env.ll_cft_counted_max_tokens.is_set) {
        settings.countedMaxTokens = static_cast<int>(env.ll_cft_counted_max_tokens.value.ul);
    }
    if (env.ll_cft_mixed_sources.is_set) {
        settings.mixedSources = env.ll_cft_mixed_sources.value.flag ? 1 : 0;
    }
    if (env.ll_cft_tail_fill_ctas.is_set) {
        settings.tailFillCtas = static_cast<int>(env.ll_cft_tail_fill_ctas.value.ul);
    }
    settings.countCta = nccl_ep_env_flag_not_off(env.ll_cft_count_cta);
    if (env.ll_cft_dest_split.is_set) {
        settings.destSplit = std::max(1, static_cast<int>(env.ll_cft_dest_split.value.ul));
    }
    if (env.ll_cft_counted_max_mb.is_set) {
        settings.countedMaxBytes = static_cast<long long>(env.ll_cft_counted_max_mb.value.ul) * 1024 * 1024;
    }
    if (env.ll_cft_min_ctas.is_set) {
        settings.minCtas = static_cast<int>(env.ll_cft_min_ctas.value.ul);
    }
    settings.lamportHdr = nccl_ep_env_flag_on(env.ll_cft_lamport_hdr);
    return settings;
}

// NCCL_EP_LL_FLAT_PLACEMENT, indexed as ncclEpEnvConfig::ll_flat_placements. *kernel_default: unset, so the
// launched kernel picks (ll_dispatch_flat_placement). NCCL_EP_DETERMINISTIC: prefix, see ll_flat_placement.
static_assert(std::string_view(ncclEpEnvConfig::ll_flat_placements[1]) == "atomic", "ll_flat_placements[1]");
ll::LlFlatPlacement resolve_ll_flat_placement(const ncclEpEnvConfig& env, bool* kernel_default) {
    const bool atomic = env.ll_flat_placement.is_set && env.ll_flat_placement.value.ul == 1;
    *kernel_default = false;
    if (nccl_ep_env_deterministic(env)) {
        static std::atomic<bool> warned{false};
        if (atomic && !warned.exchange(true)) {
            fprintf(stderr, "NCCL EP WARN: %s is set: %s=atomic is ignored, the flat LL output uses prefix\n",
                    env.deterministic.name, env.ll_flat_placement.name);
        }
        return ll::LlFlatPlacement::kPrefix;
    }
    if (atomic) {
        return ll::LlFlatPlacement::kAtomic;
    }
    *kernel_default = !env.ll_flat_placement.is_set;
    return ll::LlFlatPlacement::kPrefix;
}

// The name of the compact output of an LL handle (ncclEpHandle::ll_flat) in messages: the mode it was created with.
const char* ll_compact_output_name(const ncclEpHandle* handle) {
    return handle->ll_rank_order ? "compact rank-major" : "flat";
}

// Maps env.combine_lsa choices to the requested kernel; unset is kNone (see
// combine_lsa's doc comment in nccl_ep_env.h). The case labels below are positions in
// ncclEpEnvConfig::combine_lsa_modes; the assertions keep them tied to it.
static_assert(std::string_view(ncclEpEnvConfig::combine_lsa_modes[0]) == "2sided", "combine_lsa_modes[0]");
static_assert(std::string_view(ncclEpEnvConfig::combine_lsa_modes[1]) == "1sided", "combine_lsa_modes[1]");
static_assert(std::string_view(ncclEpEnvConfig::combine_lsa_modes[3]) == "lamport", "combine_lsa_modes[3]");
static_assert(std::string_view(ncclEpEnvConfig::combine_lsa_modes[4]) == "cft_counted", "combine_lsa_modes[4]");
static_assert(std::string_view(ncclEpEnvConfig::combine_lsa_modes[5]) == "cft_rank_ready", "combine_lsa_modes[5]");
static_assert(std::string_view(ncclEpEnvConfig::combine_lsa_modes[6]) == "cft_auto", "combine_lsa_modes[6]");
ll::LlCombineKernel resolve_combine_enforced_kernel(const ncclEpEnvConfig& env) {
    if (!env.combine_lsa.is_set) return ll::LlCombineKernel::kNone;
    switch (env.combine_lsa.value.ul) {
        case 0: return ll::LlCombineKernel::k2SidedLsa;
        case 1: return ll::LlCombineKernel::k1SidedLsa;
        case 3: return ll::LlCombineKernel::k2SidedLamportLsa;
        case 4: return ll::LlCombineKernel::kCftRm;
        case 5: return ll::LlCombineKernel::kCftRmReady;
        case 6: return ll::LlCombineKernel::kCftAuto;
        default: return ll::LlCombineKernel::kDefault;
    }
}


ncclResult_t prepare_ll_cft_output(
    ncclEpHandle* handle, const ncclEpTensor_t& output, const ncclEpTensor_t* scale_output,
    ncclEpDispQuant_t recipe,
    int hidden, ncclDataType_t token_dtype, cudaStream_t stream) {
    auto* group = handle->group;
    auto& buffers = group->ll_cft_buffers;
    const bool nvlink_only = group->lsa_team_size == group->nRanks;
    const bool active = buffers.initialized;
    const bool unquantized = recipe == NCCL_EP_DISP_QUANT_NONE &&
        (token_dtype == ncclBfloat16 || token_dtype == ncclFloat16);
    const bool forward_common = recipe == NCCL_EP_DISP_QUANT_FWD &&
        scale_output != nullptr &&
        scale_output->ndim == 3 &&
        scale_output->sizes[0] == output.sizes[0] &&
        scale_output->sizes[1] == output.sizes[1] &&
        scale_output->sizes[2] <= group->config.max_token_bytes / ncclTypeSize(scale_output->datatype);
    const size_t token_row_bytes = static_cast<size_t>(hidden) * ncclTypeSize(token_dtype);
    const size_t scale_row_bytes = forward_common
        ? scale_output->sizes[2] * ncclTypeSize(scale_output->datatype) : 0;
    const bool supported_forward = forward_common &&
        ll::ll_cft_forward_rows_supported(token_row_bytes, scale_row_bytes);
    const bool geometry_ok = nvlink_only && handle->layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
        (unquantized || supported_forward) &&
        (!active || ll::ll_cft_zero_copy_supported(
            nvlink_only, recipe, handle->layout, resolve_dispatch_lsa_mode(group->env), hidden, token_dtype,
            resolve_ll_cft_dispatch_settings(group->env).lsa));
    const bool wanted = active && group->config.zero_copy == NCCL_EP_ZERO_COPY_ON;
    if (wanted && !geometry_ok) {
        fprintf(stderr,
                "NCCL EP: CFT zero-copy requires the LSA dispatch kernel; general CFT zero-copy "
                "is unsupported (including NCCL_EP_LL_CFT_LSA=0, universal mode, partial tiles, "
                "or forwarded token/scale rows that are not multiples of 16 bytes: dtype=%d, "
                "physical_hidden=%d, scale_dtype=%d, scales_per_token=%zu)\n",
                static_cast<int>(token_dtype), hidden,
                scale_output == nullptr ? -1 : static_cast<int>(scale_output->datatype),
                scale_output == nullptr || scale_output->ndim != 3 ? 0 : scale_output->sizes[2]);
    }
    if (!wanted) {
        return ncclSuccess;
    }
    if (!geometry_ok) {
        return ncclInvalidUsage;
    }
    // NCCL bound the output windows into its endpoints when the caller
    // registered them. Check that the full rank-major extent fits before
    // passing each plane's endpoint offset to the kernel.
    const size_t rows = output.sizes[0] * output.sizes[1];
    const char* reason = nullptr;
    uint64_t token_off = 0;
    uint64_t scale_off = 0;
    ncclResult_t res = output.data == nullptr
        ? ncclInvalidUsage
        : nccl_ep_cft_window_offset(
              &buffers, group->rank, group->nMaxRanks, output.win_hdl, output.win_offset,
              rows, token_row_bytes, &token_off, &reason);
    const char* which = "token";
    if (res == ncclSuccess && supported_forward) {
        which = "scale";
        res = scale_output->data == nullptr
            ? ncclInvalidUsage
            : nccl_ep_cft_window_offset(
                  &buffers, group->rank, group->nMaxRanks, scale_output->win_hdl, scale_output->win_offset,
                  rows, scale_row_bytes, &scale_off, &reason);
    }
    if (res != ncclSuccess) {
        fprintf(stderr, "NCCL EP: CFT zero-copy dispatch cannot use the %s output: %s\n",
                which, reason != nullptr ? reason : "it has no data pointer");
        return res;
    }
    buffers.zc_data_off = token_off;
    buffers.zc_scale_data_off = supported_forward ? scale_off : 0;
    (void)stream;
    return ncclSuccess;
}

const char* ll_dispatch_zero_copy_reason(
    bool nvlink_only, ncclEpLayout_t layout, bool recipe_ok, bool cft_active) {
    if (!nvlink_only) {
        return "requires nvlink-only topology (the comm is one LSA team)";
    }
    if (layout != NCCL_EP_LAYOUT_RANK_MAJOR) {
        return "requires NCCL_EP_LAYOUT_RANK_MAJOR";
    }
    if (!recipe_ok) {
        return "is unsupported by this LL dispatch recipe";
    }
    if (cft_active) {
        return "requires zero_copy=ON and a compatible output window on every CFT rank";
    }
    return "requires outputs->tokens or outputs->scales to be backed by an NCCL window";
}

} // namespace

static ncclResult_t validate_ht_flat_dispatch_outputs(
    const ncclEpTensor_t* weights, const ncclEpTensor_t* indices, int top_k) {
    if (weights == nullptr || indices == nullptr || weights->ndim != 2 || indices->ndim != 2 ||
        weights->datatype != ncclFloat32 || indices->datatype != ncclInt64 ||
        weights->sizes[1] != static_cast<size_t>(top_k) || indices->sizes[1] != static_cast<size_t>(top_k) ||
        weights->sizes[0] != indices->sizes[0]) {
        fprintf(stderr, "NCCL EP: HT flat forward dispatch requires float32 weights and int64 indices "
                        "with matching [num_recv_slots, handle top_k] shapes\n");
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}

static ncclResult_t validate_ht_backward_weights(
    const ncclEpTensor_t* input, const ncclEpTensor_t* output, bool expert_major,
    int num_tokens, int top_k) {
    if (input == nullptr || output == nullptr || input->datatype != ncclFloat32 ||
        output->datatype != ncclFloat32 || output->ndim != 2 ||
        output->sizes[0] != static_cast<size_t>(num_tokens) ||
        output->sizes[1] != static_cast<size_t>(top_k)) {
        fprintf(stderr, "NCCL EP: HT backward combine requires float32 weights and "
                        "output shape [num_tokens, handle top_k]\n");
        return ncclInvalidArgument;
    }
    const bool valid_input = expert_major ? input->ndim == 1
        : input->ndim == 2 && input->sizes[1] == static_cast<size_t>(top_k);
    if (!valid_input) {
        fprintf(stderr, "NCCL EP: HT backward combine weights must match the forward output layout\n");
        return ncclInvalidArgument;
    }
    return ncclSuccess;
}


template <typename Launch>
static ncclResult_t launch_ll_with_weight_type(
    ncclDataType_t dtype, const void* input, void* output, Launch&& launch) {
    switch (dtype) {
    case ncclFloat32:
        return launch(
            static_cast<const float*>(input),
            static_cast<float*>(output));
    case ncclBfloat16:
        return launch(
            static_cast<const __nv_bfloat16*>(input),
            static_cast<__nv_bfloat16*>(output));
    default:
        return ncclInvalidArgument;
    }
}

// The signals need one NVLink domain: a group of several LSA teams has no pull-push flow.
static ncclResult_t requireSignalSingleLsaTeam(ncclEpGroup_t group, const char* call, const char* signal) {
    if (!is_internode_available(group)) {
        return ncclSuccess;
    }
    fprintf(stderr, "%s: %s requires one NVLink domain (one LSA team); this group has %d LSA teams of %d ranks\n",
            call, signal, group->rdma_team_size, group->lsa_team_size);
    return ncclInvalidUsage;
}

// Admissibility of a dispatch_signal request, checked before any kernel: HT expert-major pull on one LSA team, not
// under NCCL_EP_HT_UNFUSED_SYNC. Resolution of the tile size and tensor is separate (resolveDispatchSignal).
static ncclResult_t requireDispatchSignalSupported(
    ncclEpGroup_t group, ncclEpHandle_t handle, ncclEpPassDir_t pass_direction) {
    if (group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        NCCLCHECK(requireSignalSingleLsaTeam(group, "ncclEpDispatch", "outputs->dispatch_signal"));
    }
    if (!(group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && ht_pull_enabled(group, handle) &&
          handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR)) {
        fprintf(stderr,
                "ncclEpDispatch: outputs->dispatch_signal requires the HT pull-push flow "
                "(ncclEpGroupConfig_t::ht_flow) and the expert-major layout.\n");
        return ncclInvalidArgument;
    }
    if (nccl_ep_env_flag_on(group->env.ht_unfused_sync)) {
        fprintf(stderr, "ncclEpDispatch: outputs->dispatch_signal does not support NCCL_EP_HT_UNFUSED_SYNC.\n");
        return ncclInvalidArgument;
    }
    // A forward that builds its maps orders tiles through a pool sized from group settings alone.
    if (pass_direction == NCCL_EP_FWD_PASS && dispatch_pull_count_active(group, handle)) {
        const size_t bucket_bytes = nccl_ep::ht::dispatch_pull_order_bucket_bytes(
            group->lsa_team_size, static_cast<int>(group->config.max_dispatch_tokens_per_rank));
        if (bucket_bytes > nccl_ep::ht::dispatch_pull_order_pool_cap_bytes()) {
            fprintf(stderr,
                    "ncclEpDispatch: outputs->dispatch_signal needs %zu bytes of ordered-pull pool per expert bucket, "
                    "over the %zu-byte cap (lsa_team_size %d, max_dispatch_tokens_per_rank %u); reduce one of them.\n",
                    bucket_bytes, nccl_ep::ht::dispatch_pull_order_pool_cap_bytes(), group->lsa_team_size,
                    static_cast<unsigned>(group->config.max_dispatch_tokens_per_rank));
            return ncclInvalidArgument;
        }
    }
    return ncclSuccess;
}

// Reserve the group's signal workspace at group creation, so every signaled dispatch of a fixed-budget group finds its
// scratch already there and can be captured, including the first. An eager group grows it instead, before a
// dispatch that pads past it. Zeroed here on stream: the row map stays zero between dispatches. The caller has
// drained the stream when it replaces a workspace.
static ncclResult_t reserveDispatchSignalScratch(ncclEpGroup_t group, size_t words, cudaStream_t stream) {
    auto& scratch = group->ht_buffers.dispatch_signal_scratch;
    uint32_t* fresh = nullptr;
    const size_t bytes = words * sizeof(uint32_t);
    cudaError_t err = group->alloc.alloc_fn(reinterpret_cast<void**>(&fresh), bytes, group->alloc.context);
    if (err == cudaSuccess) {
        err = cudaMemsetAsync(fresh, 0, bytes, stream);
        if (err != cudaSuccess) {
            group->alloc.free_fn(fresh, group->alloc.context);
        }
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "NCCL EP: dispatch signal workspace of %zu bytes failed: %s\n", bytes, cudaGetErrorString(err));
        return ncclSystemError;
    }
    if (scratch.words != nullptr && group->alloc.free_fn(scratch.words, group->alloc.context) != cudaSuccess) {
        fprintf(stderr, "NCCL EP: freeing the old dispatch signal workspace failed\n");
    }
    scratch.words = fresh;
    scratch.capacity = words;
    return ncclSuccess;
}

// Validate outputs->dispatch_signal and resolve it into pull-dispatch args.
static ncclResult_t resolveDispatchSignal(
    ncclEpGroup_t group,
    ncclEpHandle_t handle,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpTensor_t* recv_x,
    nccl_ep::dispatch_signal_param_t& args) {
    const ncclEpSignal_t* dispatch_signal = outputs->dispatch_signal;
    if (dispatch_signal == nullptr) {
        return ncclSuccess;
    }
    EP_VALIDATE_STRUCT(dispatch_signal, NCCL_EP_SIGNAL);
    const ncclEpSignal_t parsed = epDecodeStruct(dispatch_signal, NCCL_EP_SIGNAL_INIT);
    if (parsed.tile_rows == NCCL_EP_SIGNAL_TILE_FULL || parsed.tile_cols != NCCL_EP_SIGNAL_TILE_FULL) {
        fprintf(stderr,
                "ncclEpDispatch: dispatch_signal must be a (tile_rows, NCCL_EP_SIGNAL_TILE_FULL) tile (got %d, %d).\n",
                parsed.tile_rows, parsed.tile_cols);
        return ncclInvalidArgument;
    }
    const int tile_size = parsed.tile_rows;
    // The device tile math shifts by log2(tile_size) and a tile's row count packs into 16 bits.
    if (tile_size <= 0 || tile_size > nccl_ep::kDispatchSignalMaxTileRows || (tile_size & (tile_size - 1)) != 0 ||
        handle->ht.dispatch_output_per_expert_alignment % static_cast<size_t>(tile_size) != 0) {
        fprintf(stderr, "ncclEpDispatch: dispatch_signal.tile_rows must be a power of two <= %d that divides the "
                        "handle alignment %zu (got %d).\n",
                nccl_ep::kDispatchSignalMaxTileRows,
                static_cast<size_t>(handle->ht.dispatch_output_per_expert_alignment), tile_size);
        return ncclInvalidArgument;
    }
    const size_t rows = recv_x->sizes[0];
    ncclEpTensor_t signal_tensor;
    NCCLCHECK(resolveLocalSignalTensor(group, "ncclEpDispatch: dispatch_signal.signal", parsed.signal,
                                       nccl_ep::ceil_div<size_t>(rows, static_cast<size_t>(tile_size)),
                                       signal_tensor));
    args.tile_size = tile_size;
    args.signal = static_cast<int32_t*>(signal_tensor.data);
    return ncclSuccess;
}

// The output windows that an LL dispatch let peers write directly, for the overlap warning of ncclEpCombine
// (warnLlCombineOutputInZeroCopyWindow): `token` and `scale` are the outputs the dispatch passed to peers as
// windows, null for an output that went through library staging buffers. A dispatch that used no output window
// clears the record. Only a call that succeeds records; one that returns an error leaves the previous record.
static void recordLlZeroCopyWindows(ncclEpHandle_t handle, const ncclEpTensor_t* token, const ncclEpTensor_t* scale) {
    handle->ll.zero_copy_windows = {};
    handle->ll.zero_copy_windows.token = tensorLocalByteRange(handle->group, token);
    handle->ll.zero_copy_windows.scale = tensorLocalByteRange(handle->group, scale);
}

static ncclResult_t selectHostLlExecution(ncclEpGroup_t group) {
    if (group->ll_execution == LlExecution::Device) {
        fprintf(stderr, "NCCL EP: use separate LL groups for Host and Device execution.\n");
        return ncclInvalidUsage;
    }
    if (group->ll_execution == LlExecution::Unused) {
        group->ll_execution = LlExecution::Host;
    }
    return ncclSuccess;
}

ncclResult_t ncclEpDispatch(
    ncclEpHandle_t handle,
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpDispatchConfig_t* config,
    cudaStream_t stream) {
    EP_VALIDATE_STRUCT(inputs, NCCL_EP_DISPATCH_INPUTS);
    EP_VALIDATE_STRUCT(outputs, NCCL_EP_DISPATCH_OUTPUTS);
    if (layout_info != nullptr) {
        EP_VALIDATE_STRUCT(layout_info, NCCL_EP_LAYOUT_INFO);
    }
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_DISPATCH_CONFIG);
    }

    ncclEpDispatchInputs_t parsed_inputs =
        epDecodeStruct(inputs, NCCL_EP_DISPATCH_INPUTS_INIT);
    ncclEpDispatchOutputs_t parsed_outputs =
        epDecodeStruct(outputs, NCCL_EP_DISPATCH_OUTPUTS_INIT);
    inputs = &parsed_inputs;
    outputs = &parsed_outputs;

    ncclEpLayoutInfo_t parsed_layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    if (layout_info != nullptr) {
        parsed_layout_info = epDecodeStruct(layout_info, NCCL_EP_LAYOUT_INFO_INIT);
        layout_info = &parsed_layout_info;
    }

    ncclEpDispatchConfig_t parsed_config = NCCL_EP_DISPATCH_CONFIG_INIT;
    if (config != nullptr) {
        parsed_config = epDecodeStruct(config, NCCL_EP_DISPATCH_CONFIG_INIT);
        config = &parsed_config;
    }

    const unsigned int send_only = config ? config->send_only : 0;
    const ncclEpPassDir_t pass_direction = config ? config->pass_direction : NCCL_EP_FWD_PASS;
    if (pass_direction != NCCL_EP_FWD_PASS && pass_direction != NCCL_EP_BWD_PASS) {
        fprintf(stderr, "ncclEpDispatch: invalid pass_direction=%d\n", (int)pass_direction);
        return ncclInvalidArgument;
    }
    const ncclEpDispQuant_t recipe =
        config ? config->quant_recipe : NCCL_EP_DISP_QUANT_NONE;
    ncclEpGroup_t group = handle->group;
    if (group->config.elasticity_mode == NCCL_EP_ELASTICITY_ON &&
        anyTensorWindowBacked({inputs->tokens, inputs->topk_weights, inputs->scales, outputs->tokens,
                               outputs->topk_weights, outputs->scales, outputs->topk_idx})) {
        fprintf(stderr, "ncclEpDispatch: elasticity mode does not support window-backed tensors\n");
        return ncclInvalidUsage;
    }
    // Reject an unsupported dispatch_signal request up front, before any kernel.
    if (outputs->dispatch_signal != nullptr) {
        NCCLCHECK(requireDispatchSignalSupported(group, handle, pass_direction));
    }
    if (group->num_attn_ranks > 0 && recipe != NCCL_EP_DISP_QUANT_NONE) {
        fprintf(stderr, "ncclEpDispatch: AFD supports only NCCL_EP_DISP_QUANT_NONE\n");
        return ncclInvalidUsage;
    }
    const bool owns_experts =
        group->num_attn_ranks == 0 || group->rank >= group->num_attn_ranks;
    const bool owns_tokens =
        group->num_attn_ranks == 0 || group->rank < group->num_attn_ranks;
    const ncclEpTensor_t* recipe_tokens = tensor_required(inputs->tokens);
    if (recipe_tokens->ndim != 2) return ncclInvalidArgument;
    const DispatchRecipeLaunchContext recipe_launch{
        .algorithm = group->config.algorithm,
        .layout = handle->layout,
        .ll_flat = handle->ll_flat,
        .requires_output = owns_experts,
        .hidden = static_cast<int>(recipe_tokens->sizes[1]),
        .num_local_experts = group->num_local_experts,
        .num_ranks = group->nMaxRanks,
        .max_tokens_per_rank = group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY
            ? handle->ll_recv_tokens_per_rank : static_cast<int>(group->config.max_dispatch_tokens_per_rank),
        .max_token_bytes = group->config.max_token_bytes,
    };
    NCCLCHECK(validateDispatchRecipe(inputs, outputs, config, recipe_launch));
    NCCLCHECK(validateDispatchAuxDtypes(inputs, outputs, layout_info, group->config.algorithm));
    if (pass_direction != NCCL_EP_FWD_PASS && handle->group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        fprintf(stderr, "ncclEpDispatch: backward pass (pass_direction=%d) is not supported in LL mode\n",
                (int)pass_direction);
        return ncclInvalidUsage;
    }

    // num_tokens == 0 is a legitimate empty-rank value, so this can't be an
    // assert (NDEBUG builds would silently treat "unbound" as "bound to zero").
    if (!handle->num_tokens_set) {
        fprintf(stderr,
                "ncclEpDispatch: handle has no num_tokens; call ncclEpUpdateHandle first\n");
        return ncclInvalidUsage;
    }

    if (group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        NCCLCHECK(selectHostLlExecution(group));
        const ncclEpTensor_t* x = tensor_required(inputs->tokens);
        if (x->ndim != 2 || x->sizes[0] != static_cast<size_t>(handle->num_tokens) ||
            x->sizes[0] > group->config.max_dispatch_tokens_per_rank) {
            fprintf(stderr, "ncclEpDispatch: LL input rows must equal the handle count and fit the group capacity %u\n",
                    group->config.max_dispatch_tokens_per_rank);
            return ncclInvalidArgument;
        }
        // QUANT_FWD transports the physical byte row. Multi-byte wire
        // dtypes therefore need byte, rather than element-count, alignment.
        const size_t x_row_units = recipe == NCCL_EP_DISP_QUANT_FWD
            ? x->sizes[1] * ncclTypeSize(x->datatype)
            : x->sizes[1];
        if (x_row_units % sizeof(int4) != 0 ||
            x->sizes[1] * ncclTypeSize(x->datatype) > group->config.max_token_bytes) {
            fprintf(stderr, "ncclEpDispatch: LL token row must be a multiple of %zu and fit max_token_bytes=%u\n",
                    sizeof(int4), group->config.max_token_bytes);
            return ncclInvalidArgument;
        }
        const int hidden = static_cast<int>(x->sizes[1]);

        // Find and validate output tensors
        const ncclEpTensor_t* recv_x = owns_experts ? tensor_required(outputs->tokens) : tensor_ptr(outputs->tokens);
        const ncclEpTensor_t* scales = tensor_ptr(outputs->scales);
        // Resolve window-only descriptors before staged fallback.
        ncclEpTensor_t recv_x_local = NCCL_EP_TENSOR_INIT;
        ncclEpTensor_t scales_local = NCCL_EP_TENSOR_INIT;
        if (recv_x != nullptr) {
            NCCLCHECK(resolveTensorWindowBinding(group, recv_x, &recv_x_local, 0, &recv_x));
        }
        if (scales != nullptr) {
            NCCLCHECK(resolveTensorWindowBinding(group, scales, &scales_local, 0, &scales));
        }

        // Read rank-major-specific tensors unconditionally so we can assert
        // their presence (rank-major) or absence (expert-major) in the switch below.
        const ncclEpTensor_t* topk_weights_in = tensor_ptr(inputs->topk_weights);
        const ncclEpTensor_t* recv_topk_weights = tensor_ptr(outputs->topk_weights);
        ncclEpTensor_t topk_weights_in_local = NCCL_EP_TENSOR_INIT;
        ncclEpTensor_t recv_topk_weights_local = NCCL_EP_TENSOR_INIT;
        if (topk_weights_in != nullptr && topk_weights_in->data == nullptr) {
            NCCLCHECK(resolveTensorWindowBinding(group, topk_weights_in, &topk_weights_in_local, 0, &topk_weights_in));
        }
        if (recv_topk_weights != nullptr && recv_topk_weights->data == nullptr) {
            NCCLCHECK(resolveTensorWindowBinding(group, recv_topk_weights, &recv_topk_weights_local, 0, &recv_topk_weights));
        }
        const ncclEpTensor_t* recv_topk_idx = tensor_ptr(outputs->topk_idx);
        const ncclEpTensor_t* src_rank_counter = layout_info ? tensor_ptr(layout_info->src_rank_counters) : nullptr;

        const auto* dispatch_weights = topk_weights_in ? topk_weights_in : recv_topk_weights;
        const ncclDataType_t weight_dtype = dispatch_weights ? dispatch_weights->datatype : ncclFloat32;

        const size_t recv_tokens_per_rank = handle->ll_recv_tokens_per_rank;
        const size_t num_recv_tokens = static_cast<size_t>(group->nMaxRanks) * recv_tokens_per_rank;
        switch (handle->layout) {
        case NCCL_EP_LAYOUT_RANK_MAJOR:
            if ((owns_tokens && topk_weights_in == nullptr) || (owns_experts && recv_topk_weights == nullptr)) {
                fprintf(stderr, "NCCL EP: LL rank-major dispatch requires routing weight tensors\n");
                return ncclInvalidArgument;
            }
            // Rank-major output is 3D so the per-rank, per-slot structure is
            // explicit in the descriptor: the caller must acknowledge it. Flat output is 2D.
            if (owns_experts) {
                // Shapes only: the datatypes were validated above.
                auto valid_output = [&](const ncclEpTensor_t* t, size_t width) {
                    return ll_output_shape_ok(t, handle->ll_flat, static_cast<size_t>(group->nMaxRanks),
                                              recv_tokens_per_rank, width);
                };
                if (!valid_output(recv_x, hidden) ||
                    !valid_output(recv_topk_weights, handle->num_topk) ||
                    !valid_output(recv_topk_idx, handle->num_topk)) {
                    if (handle->ll_flat) {
                        fprintf(stderr, "ncclEpDispatch: %s token, weight and ID outputs must have shape "
                                        "[ranks * %zu, width]\n",
                                ll_compact_output_name(handle), recv_tokens_per_rank);
                    } else {
                        fprintf(stderr, "ncclEpDispatch: rank-major token, weight and ID outputs must have "
                                        "shape [ranks, %zu, width]\n", recv_tokens_per_rank);
                    }
                    return ncclInvalidArgument;
                }
            }
            if (owns_tokens) {
                if (topk_weights_in == nullptr || topk_weights_in->ndim != 2 ||
                    topk_weights_in->sizes[0] != static_cast<size_t>(handle->num_tokens) ||
                    topk_weights_in->sizes[1] != static_cast<size_t>(handle->num_topk)) {
                    fprintf(stderr, "ncclEpDispatch: rank-major input weights must match the handle routing shape\n");
                    return ncclInvalidArgument;
                }
            }
            if (owns_experts && src_rank_counter != nullptr &&
                (src_rank_counter->ndim != 1 || src_rank_counter->sizes[0] != static_cast<size_t>(group->nMaxRanks))) {
                fprintf(stderr, "ncclEpDispatch: the rank-major source counter must have shape [ranks]\n");
                return ncclInvalidArgument;
            }
            break;
        default:
            if (recv_x->ndim != 3 || recv_x->sizes[0] != group->num_local_experts ||
                recv_x->sizes[1] != num_recv_tokens || recv_x->sizes[2] != static_cast<size_t>(hidden)) {
                fprintf(stderr, "ncclEpDispatch: expert-major output must have shape [local_experts, %zu, hidden]\n",
                        num_recv_tokens);
                return ncclInvalidArgument;
            }
            assert(topk_weights_in == nullptr);
            assert(recv_topk_weights == nullptr);
            assert(recv_topk_idx == nullptr);
            assert(src_rank_counter == nullptr);
            break;
        }

        // LL flat: the receiver places the rows, so no output window (a sender would write it rank-major; a
        // zero_copy = ON group is refused by ncclEpInitHandle); recv_total_counter is optional.
        const ncclEpTensor_t* recv_total =
            (handle->ll_flat && layout_info) ? tensor_ptr(layout_info->recv_total_counter) : nullptr;
        const ncclEpTensor_t* src_rank_offsets =
            (handle->ll_flat && layout_info) ? tensor_ptr(layout_info->src_rank_offsets) : nullptr;
        if (handle->ll_flat) {
            const bool output_window = (recv_x != nullptr && recv_x->win_hdl != ncclWindow_t{}) ||
                (scales != nullptr && scales->win_hdl != ncclWindow_t{});
            if (output_window) {
                fprintf(stderr, "ncclEpDispatch: the LL %s output is staged only; zero-copy output windows are "
                                "not supported\n",
                        ll_compact_output_name(handle));
                return ncclInvalidUsage;
            }
            if (recv_total != nullptr &&
                (recv_total->ndim != 1 || recv_total->sizes[0] < 1 || recv_total->data == nullptr ||
                 (recv_total->datatype != ncclInt32 && recv_total->datatype != ncclInt64))) {
                fprintf(stderr, "ncclEpDispatch: recv_total_counter must be int32 or int64 [1] or larger\n");
                return ncclInvalidArgument;
            }
            if (handle->ll_rank_order && (src_rank_counter == nullptr || src_rank_counter->data == nullptr)) {
                fprintf(stderr, "ncclEpDispatch: compact rank-major needs layout_info->src_rank_counters, int32 "
                                "[ranks]\n");
                return ncclInvalidArgument;
            }
            if (src_rank_offsets != nullptr &&
                (src_rank_offsets->ndim != 1 || src_rank_offsets->sizes[0] != static_cast<size_t>(group->nMaxRanks) ||
                 src_rank_offsets->data == nullptr)) {
                fprintf(stderr, "ncclEpDispatch: src_rank_offsets must be int32 [ranks]\n");
                return ncclInvalidArgument;
            }
        }

        const ncclEpTensor_t* in_scales_outer = tensor_ptr(inputs->scales);

        // RECV_EXPERT_COUNTER_DEVICE is required for expert-major (per-expert atomic slot allocator)
        // and must be absent for rank-major (outCnt is unused in the rank-major kernel path).
        const ncclEpTensor_t* recv_count = layout_info ? tensor_ptr(layout_info->expert_counters) : nullptr;
        if (handle->layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            assert(recv_count == nullptr);
        } else {
            assert(recv_count != nullptr);
            assert(recv_count->ndim == 1);
            assert(recv_count->sizes[0] == group->num_local_experts);
        }

        const auto& buffer = handle->ll.layout.buffer;

        unsigned signal_base = 0;
        // LL rank-major zero-copy writes each available peer payload window directly.
        const bool nvlink_only = (group->lsa_team_size == group->nRanks);
        const bool recipe_zcopy_ok =
            recipe == NCCL_EP_DISP_QUANT_NONE || recipe == NCCL_EP_DISP_QUANT_FWD ||
            recipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4;
        const bool cft_active = group->ll_cft_buffers.initialized;
        if (cft_active) {
            NCCLCHECK(prepare_ll_cft_output(
                handle, *recv_x, scales, recipe, hidden, x->datatype, stream));
        }
        const bool cft_zc_live = cft_active && group->ll_cft_buffers.zc_active;
        const bool zcopy_ok =
            nvlink_only &&
            handle->layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
            recipe_zcopy_ok &&
            (!cft_active || cft_zc_live);
        // DS FP8 on the TMA kernel, as the launch selects it (a ring that cannot fit runs the SIMT kernel).
        const bool tma_quant = !cft_active && recipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4 &&
            ll::ll_dispatch_launches_tma(
                nvlink_only, recipe, handle->layout, resolve_dispatch_lsa_mode(group->env), hidden, x->datatype,
                group->num_attn_ranks, /*scaleBytesPerToken=*/0, handle->num_topk, group->max_dynamic_smem,
                group->nMaxRanks);
        if (tma_quant && group->env.ll_tma_quant_warps.is_set) {
            const auto workers = group->env.ll_tma_quant_warps.value.ul;
            if (workers < nccl_ep::ll::dispatch_tma_smem::kMinQuantWarps ||
                workers > nccl_ep::ll::dispatch_tma_smem::kMaxQuantWarps) {
                std::fprintf(stderr, "NCCL EP: %s must be an integer in %d..%d (parsed %lu)\n",
                             group->env.ll_tma_quant_warps.name,
                             nccl_ep::ll::dispatch_tma_smem::kMinQuantWarps,
                             nccl_ep::ll::dispatch_tma_smem::kMaxQuantWarps, workers);
                return ncclInvalidArgument;
            }
        }
        const bool zcopy_rcv_x = zcopy_ok && recv_x != nullptr && recv_x->win_hdl != ncclWindow_t{};
        const bool zcopy_rcv_scales =
            zcopy_ok && (recipe == NCCL_EP_DISP_QUANT_FWD || recipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) &&
            scales != nullptr && scales->win_hdl != ncclWindow_t{};
        const bool zcopy_any = zcopy_rcv_x || zcopy_rcv_scales;
        const char* zcopy_reason = ll_dispatch_zero_copy_reason(
            nvlink_only, handle->layout, recipe_zcopy_ok, cft_active);
        const char* zcopy_detail = zcopy_reason;
        if (zcopy_rcv_x) {
            zcopy_detail = zcopy_rcv_scales ? "token and scale windows selected" : "token window selected";
        } else if (zcopy_rcv_scales) {
            zcopy_detail = "scale window selected";
        }
        if (nccl_ep_env_flag_on(group->env.debug)) {
            fprintf(
                stderr,
                "[nccl_ep][debug][rank %d] LL dispatch zero-copy %s: %s "
                "(recipe=%d, requested=%d, nvlink_only=%d, rank_major=%d, token_window=%d, scale_window=%d)\n",
                group->rank,
                zcopy_any ? "enabled" : "disabled",
                zcopy_detail,
                static_cast<int>(recipe),
                static_cast<int>(group->config.zero_copy),
                static_cast<int>(nvlink_only),
                static_cast<int>(handle->layout == NCCL_EP_LAYOUT_RANK_MAJOR),
                static_cast<int>(recv_x != nullptr && recv_x->win_hdl != ncclWindow_t{}),
                static_cast<int>(zcopy_rcv_scales));
        }
        // Strict zero_copy=ON contract: at least one eligible payload window
        // must be present. AUTO/OFF stay opportunistic
        // (matches pre-enum behavior; missing windows just stage through
        // library buffers).
        if (group->config.zero_copy == NCCL_EP_ZERO_COPY_ON && !zcopy_any) {
            fprintf(stderr, "NCCL EP: zero_copy=ON on LL dispatch %s\n", zcopy_reason);
            return ncclInvalidArgument;
        }
        const ncclWindow_t recv_data_window = zcopy_rcv_x ? recv_x->win_hdl : ncclWindow_t{};
        const size_t recv_data_offset = zcopy_rcv_x ? static_cast<size_t>(recv_x->win_offset) : 0;
        const ncclWindow_t recv_scales_window = zcopy_rcv_scales ? scales->win_hdl : ncclWindow_t{};
        const size_t recv_scales_offset = zcopy_rcv_scales ? static_cast<size_t>(scales->win_offset) : 0;
        const bool round_scale = config ? config->round_scales : false;
        const ncclEpExpertIdKind_t recv_topk_idx_kind =
            resolveRecvTopkIdxKind(
                layout_info != nullptr
                    ? layout_info->recv_topk_idx_kind
                    : NCCL_EP_EXPERT_ID_AUTO);
        // NCCL_EP_COMBINE_LSA={1sided,auto(unset)} requests dispatch ALSO record the sender-side
        // srcInfo combine_kernel_impl_1sided_lsa needs, alongside (never instead of) the
        // receiver-side write below, AND track/publish the consensus max-token-count auto mode's
        // device-side wrapper compares against its threshold -- combine still decides per-call
        // (statically when forced, dynamically on-device when auto) whether it actually goes
        // 1-sided; all of this must be valid whenever 1-sided could possibly be selected at
        // combine time. Not needed for "2sided"/"universal" (1-sided is never selected in either).
        // See nccl_ep_env.h's combine_lsa doc comment.
        const ll::LlCombineKernel combine_enforced_kernel = resolve_combine_enforced_kernel(group->env);
        // NCCL_EP_DISPATCH_LSA=universal always runs the general dispatch kernel (see
        // NcclEpDispatchLsaMode's doc comment), which has no dstInfo/max-token-count machinery at
        // all -- collecting it would be wasted work the general kernel never reads.
        ll::NcclEpDispatchLsaMode dispatch_lsa_mode = resolve_dispatch_lsa_mode(group->env);
        if (ll_general_kernels_only(group, handle->layout)) {
            dispatch_lsa_mode = ll::NcclEpDispatchLsaMode::kUniversal;
        }
        // Resolved here, at dispatch time, since dispatch itself now makes the want-1-sided
        // decision (see dispatch_kernel_args_t::combineLsaThreshold's doc comment). Default
        // resolved here, next to where it's used, rather than in nccl_ep_env.cc's parser (see
        // combine_lsa_threshold's doc comment in nccl_ep_env.h).
        const int combine_lsa_threshold = group->env.combine_lsa_threshold.is_set
            ? static_cast<int>(group->env.combine_lsa_threshold.value.ul)
            : 512;
        // Statically unreachable: no round can ever dispatch more than max_dispatch_tokens_per_rank
        // tokens for a given rank, so if even that ceiling can't clear the auto-mode threshold, no
        // actual per-round count can either -- 1-sided is disqualified regardless of what this call's
        // dispatch kernel selection ends up being. <=, not <: computeAndPublishWant1SidedLsa's
        // on-device check is strict "count > threshold" (a count equal to the threshold still goes
        // 2-sided), so a ceiling equal to the threshold is just as unreachable as one below it.
        // Seeded into the initial value below (see DispatchParams::dstInfoDisqualifiedOut's doc
        // comment: the kernel-selection result can only add disqualifying reasons on top of this,
        // never clear it).
        const bool max_tokens_below_threshold =
            static_cast<int>(group->config.max_dispatch_tokens_per_rank) <= combine_lsa_threshold;
        // One-sided combine is rank-major only; its puller derives remote rows from that layout, so never
        // with LL flat.
        handle->ll.dispatch_1sided_disqualified = max_tokens_below_threshold || cft_active ||
            handle->layout != NCCL_EP_LAYOUT_RANK_MAJOR || handle->ll_flat;
        // In auto mode a call already disqualified from 1-sided (seeded just above) can never go
        // 1-sided, so dispatch must not record dstInfo or publish want-1-sided for a combine that
        // will never read them. A forced "1sided" request still records for STORE only.
        const bool want_1sided_combine =
            group->num_attn_ranks == 0 && handle->layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
            ((combine_enforced_kernel == ll::LlCombineKernel::kNone &&
              !handle->ll.dispatch_1sided_disqualified) ||
             combine_enforced_kernel == ll::LlCombineKernel::k1SidedLsa) &&
            dispatch_lsa_mode != ll::NcclEpDispatchLsaMode::kUniversal && !cft_active && !handle->ll_flat;
        // Window resolution can use stack descriptors; the receive continuation
        // must retain their data pointers rather than the descriptors themselves.
        void* const recv_x_data = recv_x ? recv_x->data : nullptr;
        void* const scales_data = scales ? scales->data : nullptr;
        const void* const topk_weights_in_data = topk_weights_in ? topk_weights_in->data : nullptr;
        void* const recv_topk_weights_data = recv_topk_weights ? recv_topk_weights->data : nullptr;
        void* const recv_total_data = recv_total ? recv_total->data : nullptr;
        const bool recv_total_is_int64 = recv_total != nullptr && recv_total->datatype == ncclInt64;
        int* const src_rank_offsets_data = src_rank_offsets ? static_cast<int*>(src_rank_offsets->data) : nullptr;
        auto dispatch_fn = [=](int phases) -> ncclResult_t {
            void* const rdma_buf = group->rdma_buffer;
            // Prepare data pointers
            auto* expert_recv_source_indices_data = static_cast<int*>(handle->ll.expert_recv_source_indices.data);
            auto* dispatch_dst_info_data = want_1sided_combine ? handle->ll.dispatch_dst_info : nullptr;
            auto* dispatch_want_1sided_data = want_1sided_combine ? handle->ll.dispatch_want_1sided : nullptr;
            // Rank-major only: an expert-major dispatch never writes it.
            auto* src_rank_counter_data = (src_rank_counter && handle->layout == NCCL_EP_LAYOUT_RANK_MAJOR)
                ? static_cast<int*>(src_rank_counter->data)
                : nullptr;
            auto* expert_dispatch_layout_data = static_cast<int64_t*>(handle->ll.expert_dispatch_layout.data);
            auto* recv_count_data = recv_count ? static_cast<int*>(recv_count->data) : nullptr;
            auto* x_data = x->data;
            auto* recv_topk_idx_data = recv_topk_idx ? static_cast<int32_t*>(recv_topk_idx->data) : nullptr;

            // LL accepts int32 or int64 topk_idx; the cached dtype picks the JIT
            // kernel specialization (TopkIdxT). The lambda packs the shared
            // DispatchParams and threads recipe-specific state through.
            auto launch_dispatch = [&](auto* topk_idx_data, bool topk_is_int64, auto* in_weights, auto* recv_weights) -> ncclResult_t {
                using WeightT = std::remove_cv_t<std::remove_pointer_t<decltype(in_weights)>>;
                auto* in_scales_data =
                    (recipe == NCCL_EP_DISP_QUANT_FWD)
                    ? static_cast<const uint8_t*>(in_scales_outer->data) : nullptr;
                nccl_ep::ll::DispatchParams<WeightT> params{};
                params.hier = group->ll_hier;
                params.roundRobinReceiveSupported =
                    group->lsa_team_size == ll::hier_receive_policy::kLsaRanks &&
                    group->nMaxRanks == ll::hier_receive_policy::kRanks &&
                    !group->ll_gin_contexts_restricted;
                params.maxDynamicSmem = handle->group->max_dynamic_smem;
                params.inData = x_data;
                params.inScalesBuf = in_scales_data;
                params.inTopkIdx = topk_idx_data;
                params.topkIdxIsInt64 = topk_is_int64;
                // This is a launch stride derived from the validated 2D input
                // tensor, never an independent user recipe parameter.
                params.scalesPerToken =
                    recipe == NCCL_EP_DISP_QUANT_FWD
                    ? static_cast<int>(in_scales_outer->sizes[1])
                    : 0;
                params.scaleDtype = (recipe == NCCL_EP_DISP_QUANT_FWD)
                    ? in_scales_outer->datatype : ncclUint8;
                params.scaleBytesPerToken = recipe == NCCL_EP_DISP_QUANT_FWD
                    ? params.scalesPerToken * static_cast<int>(ncclTypeSize(in_scales_outer->datatype))
                    : 0;
                params.inTopkWeights = in_weights;
                params.outDataBuf = recv_x_data;
                params.outScalesBuf = scales_data;
                params.outSrcInfo = expert_recv_source_indices_data;
                params.outDstInfo = dispatch_dst_info_data;
                params.outWant1Sided = dispatch_want_1sided_data;
                params.recordDstInfo = want_1sided_combine;
                params.combineLsaThreshold = combine_lsa_threshold;
                params.dstInfoDisqualifiedOut = &handle->ll.dispatch_1sided_disqualified;
                params.selectedAlgoOut = &group->last_ll_dispatch_algo;
                params.flatPlacementOut = &group->last_ll_dispatch_flat_placement;
                params.outRecvRankCounter = src_rank_counter_data;
                params.outLayout = expert_dispatch_layout_data;
                params.outCnt = recv_count_data;
                params.outRecvTopkWeights = recv_weights;
                params.outRecvTopkIdx = recv_topk_idx_data;
                params.rdmaBuf = rdma_buf;
                params.sendOff = buffer.dispatch_rdma_send_buffer_offset;
                params.recvOff = buffer.dispatch_rdma_recv_data_buffer_offset;
                params.recvCntOff = buffer.dispatch_rdma_recv_count_buffer_offset;
                params.totalTokenOff = buffer.dispatch_rdma_total_token_buffer_offset;
                params.recvStats = nullptr;
                params.waitStats = nullptr;
                params.epochState = group->ll_epoch_state;
                params.payloadSlotStride = handle->group->ll_payload_slot_stride;
                params.signalSlotStride = handle->ll.layout.signal_slot_stride;
                params.numTokens = handle->num_tokens;
                params.hidden = hidden;
                params.maxTokensPerRank = group->config.max_dispatch_tokens_per_rank;
                params.recvTokensPerRank = static_cast<int>(recv_tokens_per_rank);
                params.tokenBoundExplicit = handle->ll_token_bound_explicit;
                params.numTopk = handle->num_topk;
                params.numExperts = group->config.num_experts;
                params.currRank = group->rank;
                params.numRanks = group->nMaxRanks;
                params.numAttnRanks = group->num_attn_ranks;
                params.layout = handle->layout;
                params.devComm = group->nccl_dev_comm;
                params.windows = group->nccl_wins;
                params.signalsBase = signal_base;
                params.rankSentCnt = group->ws_dispatch_rankSentCnt;
                params.rankArrivedCnt = group->ws_dispatch_rankArrivedCnt;
                params.rankDone = group->ws_dispatch_rankDone;
                if (handle->ll_flat) {
                    params.flatPlacement = resolve_ll_flat_placement(group->env, &params.flatKernelDefault);
                    if (handle->ll_rank_order) {
                        params.flatPlacement = ll::LlFlatPlacement::kRankOrder;
                    }
                    params.flatState = group->ws_dispatch_flat;
                    params.outRecvTotal = recv_total_data;
                    params.outRecvTotalIs64 = recv_total_is_int64;
                    params.outRecvRankOffsets = src_rank_offsets_data;
                }
                params.numDeviceSms = group->fwd_sms.dispatch;
                params.deviceSm = group->device_sm;
                params.deviceSmCount = group->device_sm_count;
                params.rankMask = group->mask_buffer;
                params.asyncErrorFlag = group->async_error_flag;
                params.timeoutCycles = group->timeout_cycles;
                params.roundScale = round_scale;
                params.nvlinkOnly = nvlink_only;
                params.recvDataWindow = recv_data_window;
                params.recvDataOffset = recv_data_offset;
                params.rcvScalesWin = recv_scales_window;
                params.rcvScalesOffs = recv_scales_offset;
                params.recvTopkIdxKind = recv_topk_idx_kind;
                params.phases = phases;
                params.tokenDtype = x->datatype;
                // These are collective call properties, never rank-local occupancy or window presence.
                if (!group->env.ll_hier_dispatch.is_set &&
                    (params.layout != NCCL_EP_LAYOUT_RANK_MAJOR || handle->ll_flat ||
                     recipe != NCCL_EP_DISP_QUANT_NONE ||
                     params.tokenDtype != ncclBfloat16 ||
                     params.hidden % nccl_ep::kBf16PerInt4 != 0 ||
                     !ll::llUseHierarchicalDispatch(group->nMaxRanks / group->lsa_team_size,
                         group->lsa_team_size, params.maxTokensPerRank, params.numExperts, params.numTopk,
                         uint64_t(params.hidden) * ncclTypeSize(ncclBfloat16), group->ll_gin_contexts_restricted) ||
                     params.phases != (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE))) {
                    params.hier = {};
                }
                params.resolvedCftOut = &group->last_ll_dispatch_cft;
                // The receive region, its byte counters, the byte targets and the row cache exist in two parity
                // copies. The host passes copy 0 and the distance to copy 1; the kernel uses the copy of its LL
                // epoch bank, read on the device (cftDispatchArgsOfBank). A captured dispatch therefore selects
                // its copy in every replay, and the senders and receivers of one dispatch agree.
                if (group->ll_cft_buffers.initialized) {
                    auto& lb = group->ll_cft_buffers;
                    // Endpoint offsets start at the receive window's place in NCCL's endpoint.
                    params.cftParityOff = lb.le_base_off;
                    params.cftParityStride = lb.parity_stride;
                    params.cftPeerLeIds = lb.peer_le_dev;
                    params.cftUnusedTopkRowsFill = lb.unused_topk_rows_fill_dev;
                    params.cftSettings = resolve_ll_cft_dispatch_settings(group->env);
                    params.explicitDispatchSms =
                        group->fwd_dispatch_sms_explicit ? static_cast<int>(group->fwd_sms.dispatch) : 0;
                    params.debug = nccl_ep_env_flag_on(group->env.debug);
                    params.cftLaunchOut = &group->last_ll_cft_dispatch_launch;
                    params.cftLamportHdrOff = lb.lamport_hdr_off;
                    params.cftLamportHdrStride = lb.lamport_hdr_stride;
                    params.cftRecvBase = lb.recv_base;
                    params.cftBytesCntrBaseOff  = lb.byte_cntr_base_off;
                    params.cftSrcRankRegionBytes = lb.src_rank_region_bytes;
                    // Reject messages that would overflow the reserved source region.
                    const size_t cft_msg_bytes =
                        nccl_ep::ll::get_dispatch_hdr_sz(handle->num_topk, handle->layout) +
                        static_cast<size_t>(hidden) * ncclTypeSize(x->datatype) +
                        (recipe == NCCL_EP_DISP_QUANT_FWD
                             ? static_cast<size_t>(in_scales_outer->sizes[1]) *
                                   ncclTypeSize(in_scales_outer->datatype)
                             : 0);
                    if (cft_msg_bytes > lb.slot_stride_bound) {
                        fprintf(stderr,
                                "NCCL EP: LL CFT dispatch message of %zu bytes (top-k %d, hidden %d) exceeds "
                                "the %zu-byte fabric slot stride reserved at group creation\n",
                                cft_msg_bytes, handle->num_topk, hidden, lb.slot_stride_bound);
                        return ncclInvalidArgument;
                    }
                    params.cftRecvByteCounters = reinterpret_cast<uint64_t*>(
                        reinterpret_cast<uint8_t*>(lb.recv_base) + lb.byte_cntr_base_off);
                    // Each (source, expert, parity) keeps a cumulative byte target.
                    params.cftCumulByteExpect = lb.cumul_byte_expect_dev;
                    // All ranks select the same JIT specialization.
                    params.cftZeroCopy = cft_zc_live;
                    params.cftOutputOffset = lb.zc_data_off;
                    params.cftScaleOutputOffset = lb.zc_scale_data_off;
                }
                if (group->ll_cft_return_rows != nullptr) {
                    // Both copies of the row cache; the kernel publishes in the copy of its epoch bank.
                    params.cftExpectedReturnRows = group->ll_cft_return_rows;
                    params.cftReturnRowsState = group->ll_cft_return_rows_state;
                    params.cftReturnRowsOwner = handle->ll.cft_return_rows_owner;
                }
                params.lsaMode = dispatch_lsa_mode;
                params.pdl = nccl_ep_env_flag_on(group->env.ll_pdl);
                if (tma_quant && group->env.ll_tma_quant_warps.is_set) {
                    params.tmaQuantWarps = static_cast<int>(group->env.ll_tma_quant_warps.value.ul);
                }
                // Keep recipe dispatch explicit at the kernel launch boundary. The
                // selected branch becomes the JIT kernel's quantization variant.
                switch (recipe) {
                    case NCCL_EP_DISP_QUANT_NONE:
                        return nccl_ep::ll::call_dispatch(
                            params, NCCL_EP_DISP_QUANT_NONE, stream, nccl_ep_env_flag_on(group->env.nucs));
                    case NCCL_EP_DISP_QUANT_FWD:
                        return nccl_ep::ll::call_dispatch(
                            params, NCCL_EP_DISP_QUANT_FWD, stream, nccl_ep_env_flag_on(group->env.nucs));
                    case NCCL_EP_DISP_QUANT_DS_FP8E3M4:
                        return nccl_ep::ll::call_dispatch(
                            params, NCCL_EP_DISP_QUANT_DS_FP8E3M4, stream, nccl_ep_env_flag_on(group->env.nucs));
                    default:
                        std::fprintf(stderr,
                                     "NCCL EP warning: unsupported LL dispatch recipe %d\n",
                                     static_cast<int>(recipe));
                        return ncclInvalidArgument;
                }
            };
            return launch_ll_with_weight_type(
                weight_dtype, topk_weights_in_data, recv_topk_weights_data,
                [&](auto* in_weights, auto* recv_weights) -> ncclResult_t {
                    switch (handle->topk_idx.datatype) {
                    case ncclInt32:
                        return launch_dispatch(
                            static_cast<const int32_t*>(handle->topk_idx.data), false, in_weights, recv_weights);
                    case ncclInt64:
                        return launch_dispatch(
                            static_cast<const int64_t*>(handle->topk_idx.data), true, in_weights, recv_weights);
                    default:
                        std::fprintf(stderr, "NCCL EP warning: LL topk_idx has unsupported dtype %d\n",
                                     static_cast<int>(handle->topk_idx.datatype));
                        return ncclInvalidArgument;
                    }
                });
        };

        // dispatch_want_1sided is handle-owned and touched only by this rank's own kernels:
        // dispatch's RECV phase overwrites it fresh each round (see
        // computeAndPublishWant1SidedLsa's doc comment in ll/ll_dispatch_lsa.cuh), and combine
        // just reads it -- no epoch-parity double-buffering or reset needed.

        // Execute dispatch with appropriate phase flags
        const int dispatch_phases =
            send_only ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
        NCCLCHECK(dispatch_fn(dispatch_phases));

        if (send_only) {
            handle->ll.continue_fn = dispatch_fn;
        }
        // A rank without experts receives nothing, so it records no window.
        recordLlZeroCopyWindows(handle, owns_experts && zcopy_rcv_x ? recv_x : nullptr,
                                owns_experts && zcopy_rcv_scales ? scales : nullptr);
    } else { // HT

        bool is_lsa_only = !is_internode_available(group);

        const bool flat_deferred = flat_pull_maps_deferred(group, handle);
        FlatPullLayoutOutputs flat_pull_outputs;
        if (flat_deferred) {
            if (pass_direction == NCCL_EP_BWD_PASS && !handle->ht.dispatch_push_count.fwd_maps_built) {
                fprintf(stderr, "ncclEpDispatch: flat pull/push backward requires a forward dispatch "
                                "after ncclEpUpdateHandle\n");
                return ncclInvalidUsage;
            }
            if (pass_direction == NCCL_EP_FWD_PASS) {
                NCCLCHECK(resolve_flat_pull_layout_outputs(group, layout_info, &flat_pull_outputs));
            }
        }

        const bool expert_major = (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);

        const ncclEpTensor_t* x = tensor_required(inputs->tokens);
        const ncclEpTensor_t* topk_weights = tensor_ptr(inputs->topk_weights);
        const ncclEpTensor_t* scales = tensor_ptr(inputs->scales);
        // Local copies for tensors that need window resolution; only populated when used.
        ncclEpTensor_t x_local, scales_local, topk_weights_local;
        ncclEpTensor_t recv_x_local, recv_scales_local, recv_topk_weights_local, recv_topk_idx_local;

        if (x->ndim == 0) {
            return ncclInvalidArgument;
        }
        assert(x->ndim == 2);
        assert(x->sizes[0] == handle->num_tokens);
        assert(x->sizes[0] <= group->config.max_dispatch_tokens_per_rank);
        assert(
            x->sizes[1] * ncclTypeSize(x->datatype) <= group->config.max_token_bytes &&
            "HT dispatch token bytes must not exceed group's max_token_bytes");
        const int hidden = static_cast<int>(x->sizes[1]);
        const size_t token_bytes = static_cast<size_t>(hidden) * ncclTypeSize(x->datatype);
        const bool scales_forward = recipe == NCCL_EP_DISP_QUANT_FWD;
        const size_t token_staging_region_bytes =
            static_cast<size_t>(group->config.max_dispatch_tokens_per_rank) * token_bytes;
        NCCLCHECK(resolveTensorWindowBinding(
            group,
            x,
            &x_local,
            static_cast<uint64_t>(group->gin_config.token_staging_offset),
            &x));
        int scale_elem_bytes = 0;
        bool scales_use_external_window = false;
        if (scales_forward) {
            scale_elem_bytes = static_cast<int>(ncclTypeSize(scales->datatype));
            NCCLCHECK(resolveTensorWindowBinding(
                group,
                scales,
                &scales_local,
                group->gin_config.token_staging_offset + token_staging_region_bytes,
                &scales));
            scales_use_external_window = tensorUsesExternalWindow(group, scales);
        }

        // For multi-LSA-team: copy user buffers to pre-registered staging buffers
        // The staging buffers were allocated and GIN-registered during Group Create
        // This avoids ~60ms GIN registration overhead on the dispatch hot path
        void* token_ptr = x->data; // Default: use user buffer directly
        const bool token_uses_external_window = tensorUsesExternalWindow(group, x);
        // Unordered multi-node dispatch packs the input into its own send staging, so it reads the
        // input in place and needs no registered copy of it -- unless a row is not 16B aligned,
        // which the pack's and G2S's TMA cannot read; then it is staged, even when window-backed.
        // The check reads the token and scale pointers after their windows are resolved above.
        const bool unordered_dispatch =
            nccl_ep::ht::ht_select_kernel_impl(&group->env) == nccl_ep::ht::HtKernelImpl::kUnordered;
        const auto tma_aligned = [](const void* p) {
            return reinterpret_cast<uintptr_t>(p) % NCCL_EP_HT_TMA_ALIGN == 0;
        };
        const bool tokens_tma_aligned = tma_aligned(x->data);
        const bool scales_tma_aligned = !scales_forward || tma_aligned(scales->data);
        const bool force_stage = unordered_dispatch && !(tokens_tma_aligned && scales_tma_aligned);
        if (!is_lsa_only && force_stage && !group->unordered_unaligned_input_warned) {
            group->unordered_unaligned_input_warned = true;
            const char* unaligned_inputs =
                tokens_tma_aligned ? "scales" : (scales_tma_aligned ? "tokens" : "tokens and scales");
            fprintf(stderr,
                    "[nccl_ep] rank %d: dispatch %s are not 16B aligned; copying the inputs to aligned staging "
                    "before the unordered pack (slower)\n",
                    group->rank,
                    unaligned_inputs);
        }
        const bool staging_available = !is_lsa_only && (!unordered_dispatch || force_stage) &&
                                       handle->ht.token_staging_buffer != nullptr;
        const bool stage_regular_tokens =
            staging_available && !scales_forward && (!token_uses_external_window || force_stage);
        if (stage_regular_tokens) {
            // Copy user tokens to pre-registered staging buffer (D2D copy is ~0.1ms vs ~30ms GIN registration)
            size_t token_size = x->sizes[0] * x->sizes[1] * ncclTypeSize(x->datatype);
            CUDA_CHECK(cudaMemcpyAsync(
                handle->ht.token_staging_buffer,
                x->data,
                token_size,
                cudaMemcpyDeviceToDevice,
                stream));
            token_ptr = handle->ht.token_staging_buffer;
        }

        void* scales_ptr = nullptr;
        if (scales_forward) {
            scales_ptr = scales->data;
        }
        // HT dispatch kernel uses TMA for token/prob/scaling-factor payloads.
        // Keep these constraints at API-entry to fail fast on unsupported shapes.
        const int experts_per_lsa_team = group->num_local_experts * group->lsa_team_size;
        assert(
            (experts_per_lsa_team * static_cast<int>(sizeof(float))) % 16 == 0 &&
            "HT dispatch requires experts_per_lsa_team to be multiple of 4 (16B prob TMA alignment)");

        assert(
            (token_bytes % 16) == 0 &&
            "HT dispatch requires token bytes per token to be 16B aligned for TMA");

        int num_scales_per_token = 0;
        size_t forwarded_scale_bytes_per_token = 0;
        if (scales_forward) {
            num_scales_per_token = static_cast<int>(scales->sizes[1]);
            forwarded_scale_bytes_per_token =
                static_cast<size_t>(num_scales_per_token) * scale_elem_bytes;
        }

        const bool stage_forward_tokens =
            staging_available && scales_forward && (!token_uses_external_window || force_stage);
        const bool stage_forward_scales =
            staging_available && scales_forward && (!scales_use_external_window || force_stage);
        if (stage_forward_tokens || stage_forward_scales) {
            uint8_t* staging = static_cast<uint8_t*>(handle->ht.token_staging_buffer);
            uint8_t* scale_staging = staging + token_staging_region_bytes;

            if (stage_forward_tokens) {
                CUDA_CHECK(cudaMemcpyAsync(
                    staging, x->data, x->sizes[0] * token_bytes, cudaMemcpyDeviceToDevice, stream));
                token_ptr = staging;
            }
            if (stage_forward_scales) {
                CUDA_CHECK(cudaMemcpyAsync(
                    scale_staging,
                    scales->data,
                    x->sizes[0] * forwarded_scale_bytes_per_token,
                    cudaMemcpyDeviceToDevice,
                    stream));
                scales_ptr = scale_staging;
            }
        }

        // Output tensors
        const ncclEpTensor_t* recv_x = tensor_required(outputs->tokens);
        const ncclEpTensor_t* recv_topk_weights = tensor_ptr(outputs->topk_weights);
        const ncclEpTensor_t* recv_topk_idx = tensor_ptr(outputs->topk_idx);
        if (handle->layout == NCCL_EP_LAYOUT_FLAT && pass_direction == NCCL_EP_FWD_PASS) {
            NCCLCHECK(validate_ht_flat_dispatch_outputs(recv_topk_weights, recv_topk_idx, handle->num_topk));
        }
        const ncclEpTensor_t* recv_scales = nullptr;
        if (recv_x->ndim == 0) {
            return ncclInvalidArgument;
        }
        const bool recv_x_external_window = tensorUsesExternalWindow(group, recv_x);
        NCCLCHECK(resolveTensorWindowBinding(group, recv_x, &recv_x_local, 0, &recv_x));
        if (recv_x->ndim < 2) {
            return ncclInvalidArgument;
        }
        // Eager mode sizes recv buffers per routing, which requires the actual
        // recv count on host and is unavailable during CUDA Graph capture.
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        const bool is_capturing = (capture_status == cudaStreamCaptureStatusActive);
        if (group->eager_mode && is_capturing) {
            fprintf(
                stderr,
                "NCCL EP: eager mode (max_recv_tokens_per_rank = NCCL_EP_AUTO) does not support "
                "CUDA Graph capture of ncclEpDispatch; use a fixed max_recv_tokens_per_rank\n");
            return ncclInvalidUsage;
        }
        // Fixed budget: dispatch indexes recv slots up to max_recv_tokens; recv_x
        // must cover it in full. Eager mode is checked against the actual recv
        // count below, before any kernel writes caller memory.
        if (!group->eager_mode && recv_x->sizes[0] < static_cast<unsigned>(group->max_recv_tokens)) {
            return ncclInvalidArgument;
        }
        if (recipe == NCCL_EP_DISP_QUANT_FWD) {
            recv_scales = tensor_ptr(outputs->scales);
            if (recv_scales == nullptr) {
                return ncclInvalidArgument;
            }
            const bool recv_scales_external_window = tensorUsesExternalWindow(group, recv_scales);
            if (recv_x_external_window != recv_scales_external_window) {
                fprintf(stderr,
                        "NCCL EP: HT scales-forward requires outputs->tokens and outputs->scales "
                        "to be either both window-backed or both ordinary tensors\n");
                return ncclInvalidArgument;
            }
            NCCLCHECK(resolveTensorWindowBinding(group, recv_scales, &recv_scales_local, 0, &recv_scales));
        }

        // Pass direction is the source of truth (default FWD via zero-init).
        // FWD: topk_weights required (routing live). BWD: topk_weights forbidden.
        const bool forward_dispatch = (pass_direction == NCCL_EP_FWD_PASS);

        if (forward_dispatch) {
            if (topk_weights == nullptr) {
                return ncclInvalidArgument;
            }
            assert(topk_weights->ndim == 2);
            assert(topk_weights->sizes[0] == handle->num_tokens);
            assert(topk_weights->sizes[1] == handle->num_topk);
            NCCLCHECK(resolveTensorWindowBinding(
                group,
                topk_weights,
                &topk_weights_local,
                static_cast<uint64_t>(group->gin_config.dense_prob_offset),
                &topk_weights));
        } else {
            if (topk_weights != nullptr || recv_topk_weights != nullptr || recv_topk_idx != nullptr) {
                return ncclInvalidArgument;
            }
        }

        // Pull writes the caller's layout directly from peer tokens and sparse
        // weights, skipping push dispatch, receive staging, and prob conversion.
        const bool pull_active = ht_pull_enabled(group, handle);

        // Pull dispatch forwards per-token scales (NONE and FWD recipes only).
        if (pull_active && recipe != NCCL_EP_DISP_QUANT_NONE &&
            recipe != NCCL_EP_DISP_QUANT_FWD) {
            fprintf(stderr,
                    "ncclEpDispatch: NCCL_EP_HT_PULL_PUSH pull dispatch "
                    "supports only NCCL_EP_DISP_QUANT_NONE and NCCL_EP_DISP_QUANT_FWD (recipe=%d unsupported).\n",
                    static_cast<int>(recipe));
            return ncclInvalidArgument;
        }

        nccl_ep::dispatch_signal_param_t signal_args{};  // tile_size 0: the dispatch is not signaled
        NCCLCHECK(resolveDispatchSignal(group, handle, outputs, recv_x, signal_args));
        if (signal_args.tile_size > 0) {
            // A fixed budget is covered by the group's reservation. An eager group cannot be captured, so it grows
            // the workspace, before this call enqueues anything, when this handle's padded budget exceeds it.
            const auto& signal_scratch = group->ht_buffers.dispatch_signal_scratch;
            const size_t needed = nccl_ep::dispatch_signal_scratch_words(handle->ht.recv_row_limit, 1, true);
            if (needed > signal_scratch.capacity) {
                if (!group->eager_mode) {
                    fprintf(stderr,
                            "ncclEpDispatch: internal error: dispatch signal workspace of %zu words is below the %zu "
                            "this call needs\n",
                            signal_scratch.capacity, needed);
                    return ncclInternalError;
                }
                CUDACHECK_RET(cudaStreamSynchronize(stream));
                NCCLCHECK(reserveDispatchSignalScratch(group, needed, stream));
            }
        }

        // Prob wire format for this dispatch (must resolve identically on every rank).
        const HtProbWire prob_wire = ht_prob_wire_mode(group, handle->num_topk);
        const bool compact_dispatch_prob = forward_dispatch && prob_wire == HtProbWire::kCompact;
        const auto& recv_topk_order = group->env.ht_recv_topk_order;
        const bool compact_topk_order = compact_dispatch_prob &&
            (!recv_topk_order.is_set || recv_topk_order.value.ul == 0);
        const int wire_prob_floats =
            compact_dispatch_prob ? nccl_ep::ht::dispatch_compact_prob_row_floats(handle->num_topk) :
            (prob_wire == HtProbWire::kCompact) ? combine_compact_prob_row_floats(handle->num_topk) : 0;
        // em_permute always writes to staging (the permute kernel below copies
        // staging -> recv_x->data); external-window vs. plain recv_x is irrelevant
        // since the permute kernel just dereferences recv_x->data.
        const bool em_permute_active = em_local_permute_enabled(group, handle);
        // Count-exchange path selector (stable per group/handle); computed once and reused below.
        const bool count_mode = dispatch_push_count_active(group, handle);
        // The local permute's shared memory must fit one block; reject before any work is enqueued.
        if (em_permute_active && !pull_active) {
            const bool rebuild = (forward_dispatch && count_mode) || compact_topk_order;
            const int row_bytes = static_cast<int>(recv_x->sizes[1]) * ncclTypeSize(recv_x->datatype);
            const int scale_row_bytes = recipe == NCCL_EP_DISP_QUANT_FWD && !tensorIsEmpty(recv_x)
                ? static_cast<int>(recv_scales->sizes[1]) * ncclTypeSize(recv_scales->datatype) : 0;
            const size_t permute_smem = nccl_ep::ht::dispatch_permute_smem_bytes(
                row_bytes, scale_row_bytes, group->num_local_experts, rebuild);
            if (permute_smem > group->device_smem_optin) {
                fprintf(stderr,
                        "ncclEpDispatch: EM local permute needs %zu B shared memory per block (hidden row = %d B, "
                        "%d local experts) but the device opt-in cap is %zu B.\n",
                        permute_smem, row_bytes, group->num_local_experts, group->device_smem_optin);
                return ncclInvalidArgument;
            }
        }
        // FWD only: rebuild the wire prob rows from cached topk_idx + caller topk_weights.
        float* prob_buffer = handle->ht.prob_buffer;
        if (forward_dispatch && !pull_active) {
            assert(
                handle->ht.topk_idx != nullptr &&
                "HT FWD dispatch: ht.topk_idx missing (ncclEpUpdateHandle not called?)");
            const size_t wire_row_floats = (prob_wire == HtProbWire::kCompact)
                                               ? static_cast<size_t>(wire_prob_floats)
                                               : static_cast<size_t>(group->config.num_experts);
            if (!compact_dispatch_prob) {
                CUDA_CHECK(cudaMemsetAsync(
                    prob_buffer, 0, static_cast<size_t>(handle->num_tokens) * wire_row_floats * sizeof(float), stream));
            }
            const auto build_wire_prob = [&](const auto* cached_topk_idx) {
                if (compact_dispatch_prob) {
                    nccl_ep::ht::dispatch_prob_input_to_compact(
                        cached_topk_idx, static_cast<const float*>(topk_weights->data), prob_buffer,
                        handle->num_tokens, handle->num_topk, group->config.num_experts,
                        wire_prob_floats, stream);
                } else {
                    nccl_ep::ht::sparse_to_dense_prob(
                        cached_topk_idx,
                        static_cast<const float*>(topk_weights->data),
                        prob_buffer,
                        handle->num_tokens,
                        handle->num_topk,
                        group->config.num_experts,
                        stream);
                }
            };
            build_wire_prob(static_cast<const int32_t*>(handle->ht.topk_idx));
        }

        /* ===== Build DispatchParams ===== */
        // DispatchParams encapsulates all buffers and metadata needed by HT dispatch kernel:
        //   - Input buffers: attn_input_token, attn_input_prob, attn_input_scaling_factor
        //   - Intra-LSA output buffers: expert_output_token_ptrs, expert_output_prob_ptrs (per-rank pointers)
        //   - RDMA staging buffers: dispatch_gin_G2S_flags (for multi-LSA-team only)
        //   - Metadata: sparse_to_dense_map, rdma_to_attn_map, attn_to_rdma_map
        //   - Sync flags: expected_*_flag_val, lsa_S2G_flags
        nccl_ep::ht::DispatchParams params{};
        params.hidden_dim = hidden;
        params.experts_per_rank = group->num_local_experts;
        params.lsa_team_size = group->lsa_team_size;
        params.attn_input_token = token_ptr;
        params.attn_input_prob = forward_dispatch ? prob_buffer : nullptr;
        params.compact_prob = (prob_wire == HtProbWire::kCompact);
        params.wire_prob_floats = wire_prob_floats;
        params.attn_input_scaling_factor =
            recipe == NCCL_EP_DISP_QUANT_FWD ? static_cast<const uint8_t*>(scales_ptr) : nullptr;
        // Use HOST pointer arrays - these get copied into the kernel param struct for fast __grid_constant__ access.
        // For external output tensors with windows, resolve full per-rank output pointers
        // (local + same-node peers) so all writers target user buffers directly.
        std::vector<void*> dispatch_output_token_ptrs;
        const bool rcv_x_zcopy = recv_x_external_window;
        if (group->config.zero_copy == NCCL_EP_ZERO_COPY_ON && !rcv_x_zcopy) {
            fprintf(
                stderr,
                "NCCL EP: zero_copy requires ncclEpDispatch outputs->tokens to be backed by a "
                "user-registered NCCL window (ncclCommWindowRegister)\n");
            return ncclInvalidArgument;
        }
        // Pull-count: the recv-map rebuild always runs inside dispatch_pull's MAP warp group.
        // Requested layout outputs make UpdateHandle gather count rows ahead of dispatch.
        const bool pull_count_dispatch = dispatch_pull_count_active(group, handle);
        // Only forward rebuilds the recv-map (Phase 0 + Phase 1 MAP warps use a per-call atomic
        // cursor, so re-running them on backward would reassign rows nondeterministically);
        // backward reuses flat2em_slot_map/srcpos_map/recv_slot_to_src persisted from forward,
        // same convention as count_lean_build below.
        const bool pull_count_rebuild = pull_count_dispatch && forward_dispatch;
        if (signal_args.tile_size > 0 && pull_count_rebuild && group->ht_buffers.pull_chunk_table == nullptr) {
            fprintf(stderr, "ncclEpDispatch: internal error: a signaled forward map has no pull chunk table\n");
            return ncclInternalError;
        }

        if (rcv_x_zcopy && !em_permute_active && !pull_active) {
            NCCLCHECK(buildIntranodePtrArray<void>(group, recv_x, dispatch_output_token_ptrs));
            params.expert_output_token_ptrs = dispatch_output_token_ptrs.data();
        } else {
            params.expert_output_token_ptrs = group->ht_buffers.dispatch_expert_output_token_buffer_ptrs;
        }
        params.expert_output_prob_ptrs = group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs;
        // QUANT_FWD scales are carved from each token slot's tail slack, at an offset that
        // depends on this call's hidden/dtype (not fixed group config, so group init can't
        // precompute it); recompute dispatch_expert_output_scaling_factor_buffer_ptrs here every
        // call. Skipped when token staging is elided (zero_copy=ON, non pull-push): outputs->scales
        // must be windowed then, so rcv_scales_zcopy below always resolves true and skips this
        // array too.
        if (recipe == NCCL_EP_DISP_QUANT_FWD && group->ht_buffers.expert_output_token != nullptr) {
            const size_t token_region_slots = (group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush)
                ? static_cast<size_t>(group->config.max_dispatch_tokens_per_rank)
                : group->ht_buffers.token_staging_slots;
            const size_t sf_carve_offset =
                token_region_slots * static_cast<size_t>(hidden) * ncclTypeSize(x->datatype);
            for (int i = 0; i < group->lsa_team_size; ++i) {
                group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[i] =
                    static_cast<uint8_t*>(group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[i]) +
                    sf_carve_offset;
            }
        }
        std::vector<void*> dispatch_output_sf_ptrs;
        const bool rcv_scales_zcopy =
            recipe == NCCL_EP_DISP_QUANT_FWD &&
            tensorUsesExternalWindow(group, recv_scales) && !em_permute_active;
        if (rcv_scales_zcopy) {
            NCCLCHECK(buildIntranodePtrArray<void>(group, recv_scales, dispatch_output_sf_ptrs));
            params.expert_output_scaling_factor_ptrs = dispatch_output_sf_ptrs.data();
        } else {
            params.expert_output_scaling_factor_ptrs = recipe == NCCL_EP_DISP_QUANT_FWD
                ? group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs : nullptr;
        }
        if (nccl_ep_env_flag_on(group->env.debug)) {
            const bool token_direct = rcv_x_zcopy && !em_permute_active;
            const bool dispatch_direct = token_direct &&
                (recipe != NCCL_EP_DISP_QUANT_FWD || rcv_scales_zcopy);
            const char* reason = dispatch_direct
                ? (recipe == NCCL_EP_DISP_QUANT_FWD
                       ? "token and scale windows selected"
                       : "token window selected")
                : em_permute_active && rcv_x_zcopy
                    ? "expert-major local_permute stages before writing caller windows"
                    : !rcv_x_zcopy
                        ? "outputs->tokens is not backed by a compatible external window"
                        : "outputs->scales is not backed by a compatible external window";
            fprintf(
                stderr,
                "[nccl_ep][debug][rank %d] HT dispatch zero-copy %s: %s "
                "(recipe=%d, requested=%d, token_window=%d, scale_window=%d)\n",
                group->rank,
                dispatch_direct ? "enabled" : "disabled",
                reason,
                static_cast<int>(recipe),
                static_cast<int>(group->config.zero_copy),
                static_cast<int>(rcv_x_zcopy),
                static_cast<int>(rcv_scales_zcopy));
        }

        const bool copy_tokens = !rcv_x_zcopy && !em_permute_active && !pull_active;
        const bool copy_scales = recipe == NCCL_EP_DISP_QUANT_FWD && !rcv_scales_zcopy &&
                                 !em_permute_active && !pull_active;
        auto copy_mode = group->dispatch_copy_mode;
        if (!group->eager_mode && copy_mode == nccl_ep::ht::DispatchCopyMode::kTma) {
            const auto aligned = [](const void* src, const void* dst, size_t row_bytes) {
                return ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | row_bytes) & 15) == 0;
            };
            if ((copy_tokens && !aligned(
                    group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[group->lsa_rank],
                    recv_x->data, recv_x->sizes[1] * ncclTypeSize(recv_x->datatype))) ||
                (copy_scales && !aligned(
                    group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[group->lsa_rank],
                    recv_scales->data, recv_scales->sizes[1] * ncclTypeSize(recv_scales->datatype)))) {
                copy_mode = nccl_ep::ht::DispatchCopyMode::kCe;
            }
        }
        const bool use_sm_copy = !group->eager_mode && copy_mode != nccl_ep::ht::DispatchCopyMode::kCe;
        // CE copies outside capture move exactly the routed rows, so they need the recv count on
        // the host. Fused count mode produces that count inside the forward dispatch kernel, so
        // querying it here (before the kernel is enqueued) would read a stale value; those calls
        // read it right after the kernel launch below instead (see late_recv_count_query).
        const bool want_recv_counts = !use_sm_copy && !is_capturing && (copy_tokens || copy_scales);
        const bool recv_count_in_kernel =
            count_mode && forward_dispatch && handle->ht.dispatch_push_count.fused_meta_dispatch;
        const bool need_recv_counts = want_recv_counts && !recv_count_in_kernel;
        const bool late_recv_count_query = want_recv_counts && recv_count_in_kernel;

        // CE copies use actual rows outside capture and bounded capacity during capture.
        unsigned int recv_copy_rows = static_cast<unsigned int>(group->max_recv_tokens);
        if (em_permute_active || (pull_active && !group->eager_mode)) {
            // Direct kernels read the routed count from device, so recv_x's row count is the
            // caller capacity here and no device->host sync is needed.
            recv_copy_rows = static_cast<unsigned int>(recv_x->sizes[0]);
        } else if (group->eager_mode || need_recv_counts) {
            NCCLCHECK(ht_query_num_recv_tokens(handle, stream, &recv_copy_rows));
            if (recv_x->sizes[0] < recv_copy_rows) {
                fprintf(
                    stderr,
                    "NCCL EP: eager dispatch recv buffer too small: %u tokens < %u required "
                    "(size from ncclEpLayoutInfo_t::recv_total_counter)\n",
                    static_cast<unsigned>(recv_x->sizes[0]),
                    recv_copy_rows);
                return ncclInvalidArgument;
            }
        }
        // In late-query mode recv_copy_rows is still the capacity bound here; the routed-count
        // check for both recv_x and recv_scales runs after the kernel (see late_recv_count_query).
        if (!late_recv_count_query && recipe == NCCL_EP_DISP_QUANT_FWD &&
            recv_scales->sizes[0] < recv_copy_rows) {
            fprintf(
                stderr,
                "NCCL EP: dispatch recv scale buffer too small: %u rows < %u required\n",
                static_cast<unsigned>(recv_scales->sizes[0]),
                recv_copy_rows);
            return ncclInvalidArgument;
        }
        // Zero-recv FWD (eager): recv outputs may be legally empty (data == nullptr),
        // but token and weight outputs must agree on emptiness — they are rows of the
        // same recv set.
        if (forward_dispatch && recv_topk_weights != nullptr &&
            tensorIsEmpty(recv_topk_weights) != tensorIsEmpty(recv_x)) {
            return ncclInvalidArgument;
        }

        // EM-permute path runs the dispatch kernel in FLAT layout and reshuffles
        // FLAT staging into EM zones via the local permute kernel below. BWD
        // reuses the FWD-populated handle maps; only the FWD-only weight scatter
        // is skipped (recv_topk_weights is null for BWD).
        params.rdma_to_attn_map = handle->ht.rdma_to_attn_map;
        params.rdma_to_attn_map_wo_drop = handle->ht.rdma_to_attn_map_wo_drop;
        params.attn_to_rdma_map = handle->ht.attn_to_rdma_map;
        params.sparse_to_dense_map = handle->ht.sparse_to_dense_map;
        params.s2d_inner_dim = (expert_major && !em_permute_active) ? handle->num_topk : group->lsa_team_size;
        params.layout = em_permute_active ? NCCL_EP_LAYOUT_RANK_MAJOR : handle->layout;
        // s2d_inner_dim must pair with layout (mismatch → OOB in combine reduction).
        assert(
            (params.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) ? (params.s2d_inner_dim == handle->num_topk) :
                                                             (params.s2d_inner_dim == group->lsa_team_size));
        // Expert-major zero-padding inputs for the in-kernel PAD warp; suppressed
        // in EM-permute mode (permute kernel writes pads after dispatch).
        const bool fused_em_pad = expert_major && !em_permute_active;
        params.pad_actual_counts = fused_em_pad ? handle->ht.per_expert_counts_active : nullptr;
        params.pad_expert_token_offsets = fused_em_pad ? handle->ht.expert_token_offsets : nullptr;
        params.pad_alignment =
            fused_em_pad ? static_cast<int>(handle->ht.dispatch_output_per_expert_alignment) : 0;
        // Per-handle recv bound (padded in eager expert-major): count mode's recv_max_slots, the S2G
        // backstop bound and the pull dispatch's EM budget.
        const int recv_row_limit = handle->ht.recv_row_limit;
        // Fused-meta-dispatch path: build the rank-major s2d inside the dispatch kernel from the
        // histogram-published per-rank count rows (FWD only; BWD reuses the FWD-populated s2d).
        // No host collective or kernel runs between the histogram and dispatch.
        if ((count_mode || pull_count_dispatch) && !forward_dispatch &&
            !handle->ht.dispatch_push_count.fwd_maps_built) {
            fprintf(stderr,
                    "ncclEpDispatch: fused metadata builds the recv maps in the forward dispatch; "
                    "a backward dispatch needs one after ncclEpUpdateHandle\n");
            return ncclInvalidUsage;
        }
        const bool count_mode_dispatch = count_mode && forward_dispatch;
        params.dispatch_push_count.active = count_mode_dispatch;
        if (count_mode_dispatch) {
            params.dispatch_push_count.own_row = handle->ht.dispatch_push_count.own_row;
            // Unfused path: MAP warps read the per-handle AllGather buffer instead of the
            // fanned-out landing (set in UpdateHandle when the caller supplies layout_info).
            params.dispatch_push_count.fused_meta_dispatch = handle->ht.dispatch_push_count.fused_meta_dispatch;
            params.dispatch_push_count.cached_cnt_rows = handle->ht.dispatch_push_count.cached_cnt_rows;
            params.dispatch_push_count.s2d_out = handle->ht.sparse_to_dense_map;
            params.dispatch_push_count.published_offset = group->ht_buffers.published_offset;
            params.dispatch_push_count.per_src_lteam_chunk_rank = handle->ht.dispatch_push_count.own_chunk_rank;
            params.dispatch_push_count.cached_topk_idx = static_cast<const int32_t*>(handle->ht.topk_idx);
            params.dispatch_push_count.num_recv_out = handle->ht.num_tokens_for_experts;
            params.dispatch_push_count.per_src_lteam_num_tokens = handle->ht.dispatch_push_count.per_src_lteam_num_tokens;
            params.dispatch_push_count.num_topk = handle->num_topk;
            params.dispatch_push_count.num_src_ranks = group->nRanks;
            params.dispatch_push_count.lsa_team_size = group->lsa_team_size;
            params.dispatch_push_count.token_dst_rank_bitmap = handle->ht.dispatch_push_count.token_dst_rank_bitmap;
            params.dispatch_push_count.recv_tables_ptrs =
                reinterpret_cast<uint8_t* const*>(group->ht_buffers.dispatch_push_count_meta_table_ptrs);
            params.dispatch_push_count.recv_max_slots = recv_row_limit;
            // Only NCCL_EP_OVERFLOW_DROP sets this; TRAP still traps on overflow (see the
            // DROP-contract doc). When set, the fused meta build clamps published per-expert
            // offsets/counts to the recv budget so over-budget tokens drop instead of trapping.
            params.dispatch_push_count.allow_overflow_drop = group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP;
            params.dispatch_push_count.expert_token_offsets_out = handle->ht.expert_token_offsets;
            params.dispatch_push_count.per_expert_counts_out = handle->ht.per_expert_counts_active;
            // Info-layout at dispatch time is only wired for HT EM local-permute and Flat;
            // other HT paths still write it in UpdateHandle. Remove once every HT mode
            // supports it here.
            EP_HOST_ASSERT(
                (em_permute_active || handle->layout == NCCL_EP_LAYOUT_FLAT) &&
                "HT dispatch info-layout wiring is only supported for EM local permute and Flat");
            // Caller's per-expert offsets/counts, wired from the dispatch-time layout_info
            // when provided. EM: padded, written post-build by the permute (receiver-local).
            // Flat: expert_offsets is EM-only (ignored, as ncclEpUpdateHandle does) and
            // expert_counters is int32 (see ncclEpLayoutInfo_t), filled by the post-dispatch
            // LERM recount rather than the MAP-warp publish.
            const bool flat_layout = handle->layout == NCCL_EP_LAYOUT_FLAT;
            params.dispatch_push_count.is_flat = flat_layout;
            const ncclEpTensor_t* caller_offsets_tensor =
                (layout_info && !flat_layout) ? tensor_ptr(layout_info->expert_offsets) : nullptr;
            const ncclEpTensor_t* count_caller_counts_tensor =
                layout_info ? tensor_ptr(layout_info->expert_counters) : nullptr;
            // Flat expert_counters may be window-bound, as ncclEpUpdateHandle accepts.
            ncclEpTensor_t flat_counts_local;
            if (count_caller_counts_tensor && flat_layout) {
                NCCLCHECK(resolveTensorWindowBinding(
                    group, count_caller_counts_tensor, &flat_counts_local, 0, &count_caller_counts_tensor));
            }
            auto check_count_caller_tensor = [&](const ncclEpTensor_t* t) {
                EP_HOST_ASSERT(t->ndim == 1 && "tensor must be 1D");
                EP_HOST_ASSERT((t->datatype == ncclInt32 || t->datatype == ncclInt64) && "tensor must be ncclInt32 or ncclInt64");
                EP_HOST_ASSERT(
                    t->sizes[0] >= static_cast<size_t>(group->num_local_experts) &&
                    "tensor size must be >= num_local_experts");
                EP_HOST_ASSERT(t->data != nullptr && "tensor data must not be null");
            };
            if (caller_offsets_tensor) {
                check_count_caller_tensor(caller_offsets_tensor);
                params.dispatch_push_count.caller_offsets_has_total =
                    ht_em_expert_offsets_has_total(caller_offsets_tensor, group->num_local_experts);
            }
            if (count_caller_counts_tensor) {
                check_count_caller_tensor(count_caller_counts_tensor);
                EP_HOST_ASSERT(
                    (!flat_layout || count_caller_counts_tensor->datatype == ncclInt32) &&
                    "HT flat: expert_counters must be ncclInt32");
            }
            // EM offsets and counts must share dtype; default int64 when neither tensor is given.
            if (caller_offsets_tensor && count_caller_counts_tensor) {
                EP_HOST_ASSERT(
                    caller_offsets_tensor->datatype == count_caller_counts_tensor->datatype &&
                    "expert_offsets and expert_counters must share dtype");
            }
            params.dispatch_push_count.caller_offsets = caller_offsets_tensor ? caller_offsets_tensor->data : nullptr;
            params.dispatch_push_count.caller_counts = count_caller_counts_tensor ? count_caller_counts_tensor->data : nullptr;
            // Caller's scalar recv_total_counter (pre-drop total), written by the MAP-warp
            // publish. Its int width must match the EM counts/offsets it is published with;
            // Flat counts are written separately as int32, so they do not constrain it.
            const ncclEpTensor_t* recv_total_tensor =
                layout_info ? tensor_ptr(layout_info->recv_total_counter) : nullptr;
            // Infer the shared dtype from whichever optional output the caller actually gave;
            // default int64 only when none of them were requested.
            bool caller_out_is_int64 = true;
            if (count_caller_counts_tensor && !flat_layout) {
                caller_out_is_int64 = count_caller_counts_tensor->datatype == ncclInt64;
            } else if (caller_offsets_tensor) {
                caller_out_is_int64 = caller_offsets_tensor->datatype == ncclInt64;
            } else if (recv_total_tensor) {
                caller_out_is_int64 = recv_total_tensor->datatype == ncclInt64;
            }
            params.dispatch_push_count.caller_out_is_int64 = caller_out_is_int64;
            params.dispatch_push_count.em_alignment =
                static_cast<int>(handle->ht.dispatch_output_per_expert_alignment);
            if (recv_total_tensor) {
                EP_HOST_ASSERT(recv_total_tensor->ndim == 1 && "recv_total_counter must be 1D");
                EP_HOST_ASSERT(recv_total_tensor->sizes[0] >= 1 && "recv_total_counter size must be >= 1");
                EP_HOST_ASSERT((recv_total_tensor->datatype == ncclInt32 || recv_total_tensor->datatype == ncclInt64) &&
                       "recv_total_counter must be ncclInt32 or ncclInt64");
                EP_HOST_ASSERT(recv_total_tensor->data != nullptr && "recv_total_counter data must not be null");
                EP_HOST_ASSERT((recv_total_tensor->datatype == ncclInt64) == params.dispatch_push_count.caller_out_is_int64 &&
                       "recv_total_counter dtype must match expert_counters/offsets");
            }
            params.dispatch_push_count.caller_recv_total = recv_total_tensor ? recv_total_tensor->data : nullptr;
            // Always publish whatever the caller requested via this call's layout_info: it may
            // name different tensors than ncclEpUpdateHandle's layout_info (or none at all), so
            // UpdateHandle having already published its own tensors doesn't cover this call's.
            // The recompute is deterministic from the same count rows, so re-publishing into a
            // tensor UpdateHandle already wrote is redundant but not wrong.
        }
        // Always pass a valid device pointer — the kernel unconditionally
        // dereferences this even in single-LSA-team mode (the value is just unused).
        params.expected_gin_flag_val = group->ht_buffers.dispatch_expected_gin_flag_val;
        const bool backward_grid = ht_backward_pass(pass_direction);
        params.expected_tail_signal_val = backward_grid ? group->ht_buffers.dispatch_bwd_tail_signal_val
                                                        : group->ht_buffers.dispatch_fwd_tail_signal_val;
        const unsigned signals_tail_base = static_cast<unsigned>(
            backward_grid ? group->gin_config.signals_tail_bwd_base : group->gin_config.signals_tail_base);
        params.gin_G2S_flags = is_lsa_only ? nullptr : group->ht_buffers.dispatch_gin_G2S_flags;
        params.expected_lsa_flag_val = group->ht_buffers.dispatch_expected_lsa_flag_val;
        params.lsa_S2G_flags = group->ht_buffers.dispatch_lsa_S2G_flags;
        params.dispatch_grid_barrier_counter = group->ht_buffers.dispatch_grid_barrier_counter;
        params.guard_enabled = !nccl_ep_env_flag_on(group->env.disable_guard);
        params.unordered_share_signals_across_lsa_teams = group->gin_config.share_signals_across_lsa_teams;
        // Pass device communicator and windows
        // Always pass a valid devComm (single-LSA-team too): the HT LSA sync-guard uses the NCCL LSA
        // barrier (needs comm.lsaBarrier). GIN/RDMA paths stay if-constexpr-gated (out single-LSA-team).
        // TODO: remove multiple gin comm notion from group
        params.dcomm = group->gin_config.d_dcomm;
        params.nccl_token_window = x->win_hdl;
        params.nccl_prob_window = forward_dispatch ? group->gin_config.nccl_window : ncclWindow_t{};
        params.nccl_sf_window = ncclWindow_t{};
        if (scales_forward) {
            params.nccl_sf_window = scales->win_hdl;
        }
        params.nccl_internal_window = group->gin_config.nccl_window;
        params.num_ctx_per_comm = is_lsa_only ? 0 : group->gin_config.num_ctx_per_comm;
        params.gin_base_ptr = is_lsa_only ? nullptr : group->gin_config.gin_base_ptr;
        // Use offsets relative to gin_base_ptr
        // All buffers are part of one large registered window
        // Calculate bytes_per_entry for batched staging
        const bool unordered =
            nccl_ep::ht::ht_select_kernel_impl(&group->env) == nccl_ep::ht::HtKernelImpl::kUnordered;
        // Ordered keeps the group-wide stride. Unordered sends each batch of entries in one put, so its
        // entry takes the call's real token + scale width: max_token_bytes also sizes the combine output,
        // so it is wider than a quantized row. The API already bounds this by max_token_bytes, 16B
        // aligned, and every rank passes the same widths (see ncclEpDispatch).
        size_t bytes_per_token_entry = group->config.max_token_bytes;
        if (unordered) {
            bytes_per_token_entry = token_bytes + forwarded_scale_bytes_per_token;
        }
        // Compact shrinks only the FWD wire entry; ordered BWD dispatch keeps the
        // dense-sized stride (its prob hole is never filled). Unordered BWD drops the
        // hole: it sends each batch of entries in one put, so a hole would go on the wire,
        // and its pack kernel and G2S place the scales right after the token without it.
        // Allocation-side sizing (group create) stays conservative at the dense size,
        // which is always >= this launch-side value.
        size_t bytes_per_prob_entry = (group->num_local_experts * group->lsa_team_size) * sizeof(float);
        if (forward_dispatch && prob_wire == HtProbWire::kCompact) {
            bytes_per_prob_entry = static_cast<size_t>(wire_prob_floats) * sizeof(float);
        } else if (!forward_dispatch && unordered) {
            bytes_per_prob_entry = 0;
        }
        size_t bytes_per_entry = bytes_per_token_entry + bytes_per_prob_entry;

        params.mr_info.attn_input_token_offset = 0;
        if (!is_lsa_only) {
            params.mr_info.attn_input_token_offset = x->win_offset;
        }
        params.mr_info.attn_input_prob_offset =
            (is_lsa_only || !forward_dispatch) ? 0 : group->gin_config.dense_prob_offset;
        params.mr_info.attn_input_scaling_factor_offset = 0;
        if (!is_lsa_only && scales_forward) {
            params.mr_info.attn_input_scaling_factor_offset = scales->win_offset;
        }
        params.mr_info.gin_send_staging_offset =
            is_lsa_only ? 0 : group->gin_config.gin_send_staging_offset;
        params.mr_info.gin_recv_staging_offset =
            is_lsa_only ? 0 : group->gin_config.gin_recv_staging_offset;
        params.mr_info.guard_offset = is_lsa_only ? 0 : group->gin_config.dispatch_guard_offset;
        params.mr_info.bytes_per_entry = bytes_per_entry;
        params.mr_info.max_tokens_per_dest = static_cast<size_t>(group->config.max_dispatch_tokens_per_rank);
        params.mr_info.signals_tail_base = is_lsa_only ? 0 : signals_tail_base;
        params.mr_info.num_max_rdma_chunked_send_tokens =
            is_lsa_only ? 0 : group->gin_config.num_max_rdma_chunked_send_tokens;
        params.local_rank = group->lsa_rank;
        params.lsa_team = group->rdma_rank;
        params.tokens_per_lsa = group->config.max_dispatch_tokens_per_rank;
        params.work_tokens_per_rank = (is_lsa_only) ? handle->num_tokens : params.tokens_per_lsa;
        // EM local-fanout: dispatch dedups S2G; receiver local_dup fills secondaries.
        const bool em_unfused_active = em_local_dup_active(group, handle->layout);
        params.local_dup_num_sms = em_unfused_active ? static_cast<int>(group->shuffle_sms) : 0;
        params.local_dispatch_pack_num_sms = static_cast<int>(group->preprocess_num_sms);
        // Device-side backstop bound for recv slot indices: the fixed budget or the derived
        // eager bound (computed above). The scan/count build produces slots below it (DROP
        // masks the rest), so the S2G assert only fires on corrupted or stale routing maps.
        params.max_recv_tokens_per_rank = recv_row_limit;

        // Call dispatch kernel
        int sf_bytes_per_token = 0;
        if (scales_forward) {
            sf_bytes_per_token = num_scales_per_token * scale_elem_bytes;
            params.scale_dtype = scales->datatype;
        }
        // Pull writes EM directly from the source buffers; the push dispatch (FLAT
        // staging) is unused. Inputs are read straight from the source windows.
        if (!pull_active) {
            NCCLCHECK(
                nccl_ep::ht::call_dispatch(
                    params,
                    group->ht_aligned_max_tokens,
                    handle->ht.dispatch_tokens_per_chunk,
                    group->ht_unordered_dispatch_tokens_per_batch,
                    group->rdma_team_size,
                    recipe,
                    pass_direction,
                    static_cast<int>(ht_dispatch_num_sms(group, handle->layout, pass_direction)),
                    group->max_dynamic_smem,
                    sf_bytes_per_token,
                    &group->env,
                    stream,
                    x->datatype));
        }
        // Fan primaries out to secondary em_slots in this rank's recv buffer.
        // Use the resolved output array (user window under zero_copy, IPC staging otherwise).
        if (em_unfused_active) {
            nccl_ep::ht::call_local_dup(
                /*expert_output_token=*/
                params.expert_output_token_ptrs[group->lsa_rank],
                /*expert_output_prob=*/
                forward_dispatch
                    ? group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[group->lsa_rank]
                    : nullptr,
                handle->ht.emuf_group_buf,
                handle->ht.emuf_group_count,
                handle->ht.emuf_group_stride,
                group->ht_buffers.dispatch_lsa_S2G_flags,
                /*expected_lsa_flag_val=*/params.expected_lsa_flag_val,
                /*grid_barrier_counter=*/params.dispatch_grid_barrier_counter,
                params.hidden_dim,
                params.experts_per_rank,
                params.lsa_team_size,
                /*prob_row_floats=*/
                (prob_wire == HtProbWire::kCompact) ? wire_prob_floats
                                                    : params.experts_per_rank * params.lsa_team_size,
                forward_dispatch,
                params.local_dup_num_sms,
                stream,
                x->datatype,
                recipe,
                /*expert_output_scale=*/
                (recipe == NCCL_EP_DISP_QUANT_FWD)
                    ? static_cast<uint8_t*>(params.expert_output_scaling_factor_ptrs[group->lsa_rank])
                    : nullptr,
                /*scale_row_bytes=*/sf_bytes_per_token);
        }
        // Fused count: the forward kernel enqueued above publishes num_tokens_for_experts, so a
        // stream-ordered read here returns the routed count and the CE copies below move exactly
        // those rows, as the scan and unfused paths do (they read it before the kernel). Unlike
        // those paths, the host sync here waits for the whole dispatch kernel, not just the
        // metadata, and the undersized-buffer rejection below fires after the kernel has run.
        // CE copies outside capture only; capture and SM copies never query.
        if (late_recv_count_query) {
            NCCLCHECK(ht_query_num_recv_tokens(handle, stream, &recv_copy_rows));
            if (recv_x->sizes[0] < recv_copy_rows ||
                (copy_scales && recv_scales->sizes[0] < recv_copy_rows)) {
                fprintf(
                    stderr,
                    "NCCL EP: dispatch recv buffer too small: %u rows < %u routed tokens\n",
                    static_cast<unsigned>(recv_x->sizes[0]),
                    recv_copy_rows);
                return ncclInvalidArgument;
            }
        }

        /* ===== Copy intra-LSA staging → caller outputs ===== */
        // External-window outputs are written directly by the kernel; regular tensors
        // need a D2D copy from the shared intra-LSA staging buffers. On the
        // EM-permute path (HT + EM + zero_copy != ON), the copy is deferred until
        // after dense_to_sparse_prob has populated recv_topk_idx_flat, since the
        // permute kernel uses that table to map FLAT slots to EM zones.
        assert(recv_x->ndim == 2);
        const int caller_num_recv_tokens = static_cast<int>(recv_x->sizes[0]);
        if (use_sm_copy && (copy_tokens || copy_scales)) {
            if (recv_x->sizes[0] < recv_copy_rows) return ncclInvalidArgument;
            const bool em = handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR;
            const unsigned int copy_sms = copy_mode == nccl_ep::ht::DispatchCopyMode::kTma
                ? nccl_ep::ht::dispatch_copy_tma_sms(group->device_sm, group->device_sm_count)
                : group->shuffle_sms;
            nccl_ep::ht::launch_dispatch_copy_epilogue(
                em ? nullptr : handle->ht.num_tokens_for_experts,
                em ? handle->ht.expert_token_offsets + group->num_local_experts : nullptr,
                recv_copy_rows, group->ht_buffers.token_staging_slots,
                copy_tokens ? group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[group->lsa_rank] : nullptr,
                copy_tokens ? recv_x->data : nullptr,
                recv_x->sizes[1] * ncclTypeSize(recv_x->datatype),
                copy_scales ? group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[group->lsa_rank] : nullptr,
                copy_scales ? recv_scales->data : nullptr,
                copy_scales ? recv_scales->sizes[1] * ncclTypeSize(recv_scales->datatype) : 0,
                copy_sms, copy_mode, stream);
            CUDA_CHECK(cudaGetLastError());
        } else if (copy_tokens) {
            if (recv_x->sizes[0] < recv_copy_rows) {
                return ncclInvalidArgument;
            }
            // Clamp to staging capacity (see token_staging_slots).
            const unsigned int clamped_rows =
                static_cast<unsigned int>(std::min<size_t>(recv_copy_rows, group->ht_buffers.token_staging_slots));
            size_t copy_size = static_cast<size_t>(clamped_rows) * recv_x->sizes[1] * ncclTypeSize(recv_x->datatype);
            void* src = group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[group->lsa_rank];
            CUDA_CHECK(cudaMemcpyAsync(recv_x->data, src, copy_size, cudaMemcpyDeviceToDevice, stream));
        }

        /* ===== Convert dense output → sparse format ===== */
        if (forward_dispatch) {
            // recv_topk_weights required; shape depends on layout:
            //   EM: 1D [N] (each slot is per-(token, local_expert), at most 1 weight).
            //   FLAT: 2D [N, top_k] paired with required recv_topk_idx [N, top_k].
            if (recv_topk_weights == nullptr) {
                return ncclInvalidArgument;
            }
            NCCLCHECK(
                resolveTensorWindowBinding(group, recv_topk_weights, &recv_topk_weights_local, 0, &recv_topk_weights));
            const bool em = (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
            if (em) {
                if (recv_topk_idx != nullptr) {
                    return ncclInvalidArgument;
                }
            } else {
                if (recv_topk_idx == nullptr) {
                    return ncclInvalidArgument;
                }
                NCCLCHECK(resolveTensorWindowBinding(group, recv_topk_idx, &recv_topk_idx_local, 0, &recv_topk_idx));
            }
            if (em) {
                assert(recv_topk_weights->ndim == 1 && "HT EM recv_topk_weights must be 1D [num_recv_tokens]");
            }
            if (recv_topk_weights->sizes[0] < recv_copy_rows) {
                return ncclInvalidArgument;
            }

            // FLAT prob/LERM staging is sized to the flat recv capacity, so clamp the row count
            // there; any extra caller rows under a larger recv budget are undefined padding the
            // consumer skips via the routed recv count. EM-slot dup modes keep the full recv
            // budget. em-permute writes the flat recv_topk_weights_flat scratch (also flat cap)
            // here and the caller buffer later in launch_dispatch_permute.
            const size_t flat_recv_cap = ht_max_flat_recv_tokens(group);
            int num_recv_tokens =
                em_permute_active
                    ? static_cast<int>(flat_recv_cap)
                    : static_cast<int>(em_staging_indexed_by_em_slot(group, handle->layout)
                                           ? static_cast<size_t>(recv_copy_rows)
                                           : std::min<size_t>(recv_copy_rows, flat_recv_cap));
            int experts_per_lsa_team = group->num_local_experts * group->lsa_team_size;
            // recv_topk_idx numbering selector (matches LL rank-major path).
            // The normalized layout_info supplies AUTO when the caller did not
            // provide a value.
            const ncclEpExpertIdKind_t recv_topk_idx_kind =
                resolveRecvTopkIdxKind(
                    layout_info != nullptr
                        ? layout_info->recv_topk_idx_kind
                        : NCCL_EP_EXPERT_ID_AUTO);
            const int global_expert_offset = group->rank * group->num_local_experts;

            // EM local-permute decodes into FLAT weight scratch. Source top-k order also
            // stages packed local expert IDs in flat2em; the permute replaces
            // them with matching EM slots. Dense retains the scan's slot map,
            // or builds it from LERM in count mode. No public IDs are emitted for EM.
            {
                const bool dsp_em = em && !em_permute_active;
                float* dsp_topk_weights = em_permute_active ? group->ht_buffers.count_scratch.recv_topk_weights_flat :
                                                              static_cast<float*>(recv_topk_weights->data);
                int64_t* dsp_topk_idx =
                    em_permute_active ? nullptr : (recv_topk_idx ? static_cast<int64_t*>(recv_topk_idx->data) : nullptr);
                // Pull relocates weights directly from the source topk_weights row, so it
                // needs no FLAT weight staging (prob buffer is not populated under pull).
                if (!pull_active && compact_dispatch_prob) {
                    nccl_ep::ht::dispatch_prob_compact_to_output(
                        group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[group->lsa_rank],
                        count_mode ? handle->ht.dispatch_push_count.lerm_landing
                                   : handle->ht.local_expert_routing_map,
                        handle->ht.wire_prob_pos,
                        dsp_topk_weights, dsp_topk_idx, num_recv_tokens,
                        handle->ht.num_tokens_for_experts, handle->num_topk,
                        group->num_local_experts, wire_prob_floats, global_expert_offset,
                        recv_topk_idx_kind, dsp_em, count_mode,
                        handle->ht.expert_token_offsets, handle->ht.per_expert_counts_active,
                        em_permute_active && compact_topk_order ? handle->ht.flat2em_slot_map : nullptr,
                        compact_topk_order, stream);
                } else if (!pull_active) {
                    nccl_ep::ht::dense_to_sparse_prob(
                        group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs[group->lsa_rank],
                        // Count mode reads the IPC LERM landing zone here (pre-permute); the
                        // per-handle copy is not populated until the permute runs below.
                        count_mode ? handle->ht.dispatch_push_count.lerm_landing
                                   : handle->ht.local_expert_routing_map,
                        dsp_topk_weights,
                        dsp_topk_idx,
                        num_recv_tokens,
                        handle->ht.num_tokens_for_experts,
                        handle->num_topk,
                        group->num_local_experts,
                        experts_per_lsa_team,
                        group->lsa_rank,
                        global_expert_offset,
                        recv_topk_idx_kind,
                        dsp_em,
                        count_mode, // count mode: LERM is a packed bitmap
                        stream);
                }
            }

            // Flat count-mode: no per-expert zones to permute into (launch_dispatch_permute
            // below is EM-only), so persist the MAP-warp-published LERM row directly into
            // the handle's private copy, mirroring what the permute's lerm_in/lerm_out does
            // for EM. The same pass tallies the caller's dispatch-time expert_counters
            // (delivered per-expert hit counts; see launch_lerm_flat_copy).
            if (count_mode && handle->layout == NCCL_EP_LAYOUT_FLAT) {
                int32_t* flat_caller_counts =
                    static_cast<int32_t*>(params.dispatch_push_count.caller_counts);
                if (flat_caller_counts) {
                    CUDA_CHECK(cudaMemsetAsync(
                        flat_caller_counts, 0, group->num_local_experts * sizeof(int32_t), stream));
                }
                nccl_ep::ht::launch_lerm_flat_copy(
                    handle->ht.local_expert_routing_map,
                    handle->ht.dispatch_push_count.lerm_landing,
                    handle->ht.num_tokens_for_experts,
                    group->num_local_experts,
                    num_recv_tokens,
                    flat_caller_counts,
                    stream);
            }
        }

        // EM-permute path: FLAT staging now holds rank-major token rows, the
        // FLAT scratch holds recv_topk_idx/weights. Run the local permute kernel
        // to write the caller's EM recv_x + EM 1D recv_topk_weights with the
        // correct per-expert zone offsets and zero-pad rows.
        if (em_permute_active || pull_active) {
            // BWD passes recv_topk_weights == nullptr (weights are FWD-only).
            assert(forward_dispatch ? (recv_topk_weights != nullptr) : (recv_topk_weights == nullptr));
            // Zero-recv FWD (eager): the caller's outputs are legally empty
            // (data == nullptr; emptiness consistency validated pre-kernel above).
            // There are no weights to deliver, so drop BOTH halves of the
            // FLAT->EM weight pair.
            const bool deliver_weights = forward_dispatch && !tensorIsEmpty(recv_x);
            if (recipe == NCCL_EP_DISP_QUANT_NONE) {
                if (!validate_dtype(recv_x->datatype)) {
                    // local_permute_dup is a byte-relocation kernel: any NONE-mode wire
                    // dtype (bf16/fp16/fp32) works; QUANT_FWD rows are 1B (fp8) or
                    // 4B (fp32) and relocate the same way via row_bytes.
                    return ncclInvalidArgument;
                }
            }
            const int row_bytes = static_cast<int>(recv_x->sizes[1]) * ncclTypeSize(recv_x->datatype);
            if (row_bytes <= 0 || (row_bytes % 16) != 0) {
                return ncclInvalidArgument; // int4-vectorized row copy requires 16B-aligned row
            }
            // QUANT_FWD: relocate the FLAT scale rows into EM order alongside the
            // tokens (replaces the straight FLAT->caller scale copy below).
            void* perm_recv_scales_em = nullptr;
            const void* perm_flat_scale_staging = nullptr;
            int perm_scale_row_bytes = 0;
            // Zero-recv FWD (eager): recv_scales is legally empty (data == nullptr)
            // whenever recv_x is — the recipe validation ties their row counts — so
            // there are no scale rows to relocate.
            const bool deliver_scales =
                recipe == NCCL_EP_DISP_QUANT_FWD && !tensorIsEmpty(recv_x);
            if (deliver_scales) {
                if (recv_scales->sizes[0] < recv_copy_rows) {
                    return ncclInvalidArgument; // EM scale slots, like recv_x
                }
                perm_recv_scales_em = recv_scales->data;
                perm_flat_scale_staging =
                    group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[group->lsa_rank];
                perm_scale_row_bytes =
                    static_cast<int>(recv_scales->sizes[1]) * ncclTypeSize(recv_scales->datatype);
            }
            if (pull_active) {
                // Pull staging holds one full smem row per warp. The launch already
                // scales its warp count down to the device opt-in smem cap, so only a
                // hidden size whose single row exceeds the cap is unsupported. Reject
                // cleanly here rather than letting the JIT launch abort the process.
                // TODO: fall back to the local-permute (kLocalPermute) dispatch path for
                // this hidden size instead of failing the dispatch under NCCL_EP_HT_PULL_PUSH.
                const size_t pull_smem =
                    nccl_ep::ht::dispatch_pull_smem_bytes(row_bytes / 16, handle->layout == NCCL_EP_LAYOUT_FLAT);
                if (pull_smem > group->device_smem_optin) {
                    fprintf(stderr,
                            "ncclEpDispatch: NCCL_EP_HT_PULL_PUSH pull dispatch needs %zu B "
                            "shared memory for a single pull warp (hidden row = %d B) but the "
                            "device opt-in cap is %zu B; disable NCCL_EP_HT_PULL_PUSH for this "
                            "hidden size.\n",
                            pull_smem, row_bytes, group->device_smem_optin);
                    return ncclInvalidArgument;
                }
                // Pull: each receiver reads the source token + topk-weight rows from peers
                // over NVLink into EM zones. Peer base pointers ride the kernel launch arg
                // (marshaled per call), so there is no shared host staging to race.
                const int lsa_ranks = group->lsa_team_size;
                std::vector<void*> win_tokens;
                std::vector<float*> win_weights;
                std::vector<void*> win_scales;
                const void* const* peer_in = nullptr;
                const float* const* peer_w = nullptr;
                const void* const* peer_scale = nullptr;
                // Each source operand can independently use its registered window
                // or the group staging region. Copies are ordered before the LSA
                // head gate, which makes them visible before any peer pulls them.
                if (x->win_hdl != ncclWindow_t{}) {
                    NCCLCHECK(buildIntranodePtrArray<void>(group, x, win_tokens));
                    peer_in = win_tokens.data();
                } else {
                    assert(group->ht_buffers.expert_output_token != nullptr);
                    if (handle->num_tokens > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(group->ht_buffers.expert_output_token, x->data,
                                                   static_cast<size_t>(handle->num_tokens) * row_bytes,
                                                   cudaMemcpyDeviceToDevice, stream));
                    }
                    peer_in = group->ht_buffers.dispatch_expert_output_token_buffer_ptrs;
                }
                // Publish source weights even when this rank receives no rows:
                // its tokens can still be routed to other ranks.
                // The fused head sync stages them in-kernel, ahead of its gate.
                const bool fused_head = pull_count_rebuild && !nccl_ep_env_flag_on(group->env.ht_unfused_sync);
                const float* stage_weights_src = nullptr;
                int stage_weights_count = 0;
                if (forward_dispatch && topk_weights != nullptr) {
                    if (topk_weights->win_hdl != ncclWindow_t{}) {
                        if (deliver_weights) {
                            NCCLCHECK(buildIntranodePtrArray<float>(group, topk_weights, win_weights));
                            peer_w = win_weights.data();
                        }
                    } else {
                        if (fused_head) {
                            stage_weights_src = static_cast<const float*>(topk_weights->data);
                            stage_weights_count = static_cast<int>(handle->num_tokens) * handle->num_topk;
                        } else if (handle->num_tokens > 0) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                group->ht_buffers.expert_output_prob, topk_weights->data,
                                static_cast<size_t>(handle->num_tokens) * handle->num_topk * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
                        }
                        if (deliver_weights) {
                            peer_w = group->ht_buffers.dispatch_expert_output_prob_buffer_ptrs;
                        }
                    }
                }
                // Scale backing is independent of token and weight backing too.
                if (recipe == NCCL_EP_DISP_QUANT_FWD && scales != nullptr) {
                    if (scales->win_hdl != ncclWindow_t{}) {
                        if (deliver_scales) {
                            NCCLCHECK(buildIntranodePtrArray<void>(group, scales, win_scales));
                            peer_scale = win_scales.data();
                        }
                    } else {
                        void* scale_staging =
                            group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[group->lsa_rank];
                        assert(scale_staging != nullptr);
                        if (handle->num_tokens > 0) {
                            const size_t send_scale_row_bytes = scales->sizes[1] * ncclTypeSize(scales->datatype);
                            CUDA_CHECK(cudaMemcpyAsync(
                                scale_staging, scales->data,
                                static_cast<size_t>(handle->num_tokens) * send_scale_row_bytes,
                                cudaMemcpyDeviceToDevice, stream));
                        }
                        if (deliver_scales) {
                            peer_scale = const_cast<const void* const*>(
                                group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs);
                        }
                    }
                }
                // Pull-count: the recv-map rebuild (Phase 0 + Phase 1) runs inside this dispatch
                // launch's MAP warp group, never in UpdateHandle, so the cursors/flags it claims
                // through need a fresh per-call zero (done by the fused head gate in-kernel).
                const uint8_t* const* pull_meta_ptrs = nullptr;
                int pull_topk_off_bytes = 0;
                int32_t* pull_rank_cursor = nullptr;
                int32_t* pull_expert_cursor = nullptr;
                int32_t* pull_layout_ready = nullptr;
                if (pull_count_rebuild) {
                    const size_t count_row_ints = ht_pull_count_row_ints(group, handle->layout);
                    pull_meta_ptrs = reinterpret_cast<const uint8_t* const*>(group->ht_buffers.pull_meta_ptrs);
                    pull_topk_off_bytes = static_cast<int>(count_row_ints * sizeof(int32_t));
                    pull_rank_cursor = group->ht_buffers.pull_recv_cursor;
                    pull_expert_cursor = group->ht_buffers.pull_recv_cursor + lsa_ranks;
                    pull_layout_ready = pull_expert_cursor + group->num_local_experts + 1;
                    // Flat builds no cursors; inline EM resets them in its head gate.
                    if (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR &&
                        nccl_ep_env_flag_on(group->env.ht_unfused_sync)) {
                        // Cursors, the phantom-row fixup's arrival counter, layout_ready and, when used, the EM
                        // look-back words.
                        const bool lookback =
                            nccl_ep_env_deterministic(group->env) &&
                            nccl_ep::ht::dispatch_pull_lookback_used(
                                lsa_ranks, static_cast<int>(group->config.max_dispatch_tokens_per_rank),
                                static_cast<int>(ht_dispatch_num_sms(group, handle->layout, pass_direction)));
                        CUDA_CHECK(cudaMemsetAsync(
                            pull_rank_cursor, 0,
                            pullCursorBytes(lsa_ranks, group->num_local_experts,
                                            group->config.max_dispatch_tokens_per_rank, lookback), stream));
                    }
                }
                // Pull-count builds recv_slot_to_src/srcpos_map in-kernel (the scan never runs),
                // so their FLAT-slot capacity must be recomputed here to match HtBlockLayout's
                // sizing of those handle buffers exactly (single-LSA-team only: rdma_team_size == 1).
                const int flat_slot_capacity = pull_count_dispatch
                    ? static_cast<int>(std::min<size_t>(
                          static_cast<size_t>(group->max_recv_tokens),
                          static_cast<size_t>(group->config.max_dispatch_tokens_per_rank) *
                              static_cast<size_t>(lsa_ranks) * static_cast<size_t>(group->rdma_team_size)))
                    : 0;
                // Caller's padded per-expert offsets/counts + recv_total, wired from this call's
                // layout_info when provided; the MAP warps publish them post-build (receiver-local).
                // Only wired on the rebuild pass (forward): backward reuses the persisted maps and
                // never re-runs the MAP warps that would publish these.
                void* pull_caller_offsets = nullptr;
                bool pull_caller_offsets_has_total = false;
                void* pull_caller_counts = nullptr;
                void* pull_caller_recv_total = nullptr;
                bool pull_caller_out_is_int64 = true;
                if (pull_count_rebuild) {
                    const bool flat = handle->layout == NCCL_EP_LAYOUT_FLAT;
                    const ncclEpTensor_t* caller_offsets_tensor =
                        (layout_info && !flat) ? tensor_ptr(layout_info->expert_offsets) : nullptr;
                    const ncclEpTensor_t* caller_counts_tensor = nullptr;
                    const ncclEpTensor_t* recv_total_tensor = nullptr;
                    if (flat) {
                        caller_counts_tensor = flat_pull_outputs.counts;
                        recv_total_tensor = flat_pull_outputs.total;
                    } else if (layout_info != nullptr) {
                        caller_counts_tensor = tensor_ptr(layout_info->expert_counters);
                        recv_total_tensor = tensor_ptr(layout_info->recv_total_counter);
                    }
                    auto check_pull_caller_tensor = [&](const ncclEpTensor_t* t) {
                        EP_HOST_ASSERT(t->ndim == 1 && "tensor must be 1D");
                        EP_HOST_ASSERT((t->datatype == ncclInt32 || t->datatype == ncclInt64) && "tensor must be ncclInt32 or ncclInt64");
                        EP_HOST_ASSERT(
                            t->sizes[0] >= static_cast<size_t>(group->num_local_experts) &&
                            "tensor size must be >= num_local_experts");
                        EP_HOST_ASSERT(t->data != nullptr && "tensor data must not be null");
                    };
                    if (caller_offsets_tensor) {
                        check_pull_caller_tensor(caller_offsets_tensor);
                        pull_caller_offsets_has_total =
                            ht_em_expert_offsets_has_total(caller_offsets_tensor, group->num_local_experts);
                    }
                    if (caller_counts_tensor) {
                        check_pull_caller_tensor(caller_counts_tensor);
                    }
                    if (caller_offsets_tensor && caller_counts_tensor) {
                        EP_HOST_ASSERT(
                            caller_offsets_tensor->datatype == caller_counts_tensor->datatype &&
                            "expert_offsets and expert_counters must share dtype");
                    }
                    pull_caller_offsets = caller_offsets_tensor ? caller_offsets_tensor->data : nullptr;
                    pull_caller_counts = caller_counts_tensor ? caller_counts_tensor->data : nullptr;
                    if (caller_counts_tensor && !flat) {
                        pull_caller_out_is_int64 = caller_counts_tensor->datatype == ncclInt64;
                    } else if (caller_offsets_tensor) {
                        pull_caller_out_is_int64 = caller_offsets_tensor->datatype == ncclInt64;
                    } else if (recv_total_tensor) {
                        pull_caller_out_is_int64 = recv_total_tensor->datatype == ncclInt64;
                    }
                    if (flat && pull_caller_counts != nullptr) {
                        CUDA_CHECK(cudaMemsetAsync(pull_caller_counts, 0,
                            static_cast<size_t>(group->num_local_experts) * sizeof(int32_t), stream));
                    }
                    if (recv_total_tensor) {
                        EP_HOST_ASSERT(recv_total_tensor->ndim == 1 && "recv_total_counter must be 1D");
                        EP_HOST_ASSERT(recv_total_tensor->sizes[0] >= 1 && "recv_total_counter size must be >= 1");
                        EP_HOST_ASSERT((recv_total_tensor->datatype == ncclInt32 || recv_total_tensor->datatype == ncclInt64) &&
                               "recv_total_counter must be ncclInt32 or ncclInt64");
                        EP_HOST_ASSERT(recv_total_tensor->data != nullptr && "recv_total_counter data must not be null");
                        EP_HOST_ASSERT((recv_total_tensor->datatype == ncclInt64) == pull_caller_out_is_int64 &&
                               "recv_total_counter dtype must match expert_counters/offsets");
                    }
                    pull_caller_recv_total = recv_total_tensor ? recv_total_tensor->data : nullptr;
                }
                const auto output_id_kind = resolveRecvTopkIdxKind(
                    layout_info ? layout_info->recv_topk_idx_kind : NCCL_EP_EXPERT_ID_AUTO);
                if (signal_args.tile_size > 0) {
                    // Only the tile counters are zeroed per call: the row map is zero between calls.
                    const auto& signal_scratch = group->ht_buffers.dispatch_signal_scratch;
                    signal_args.scratch = signal_scratch.words;
                    signal_args.scratch_words = static_cast<int>(signal_scratch.capacity);
                    // A signaled forward map: payload warps pull pooled chunks lowest expert first.
                    signal_args.chunk_table = pull_count_rebuild ? group->ht_buffers.pull_chunk_table : nullptr;
                }
                // A signaled forward waits at entry, so it may launch beside the kernel before it.
                const bool signaled_pdl = signal_args.tile_size > 0 && forward_dispatch;
                if (forward_dispatch) {
                    group->ht_buffers.last_forward_used_pdl = signaled_pdl;
                }
                const bool dispatch_pdl =
                    signaled_pdl || (signal_args.tile_size == 0 && ht_backward_pdl(group, handle, pass_direction));
                group->last_dispatch_pull_used_pdl = dispatch_pdl;
                NCCLCHECK(nccl_ep::ht::launch_dispatch_pull(
                    recv_x->data,
                    deliver_weights ? static_cast<float*>(recv_topk_weights->data) : nullptr,
                    deliver_scales ? perm_recv_scales_em : nullptr,
                    handle->ht.flat2em_slot_map,
                    handle->ht.srcpos_map,
                    handle->ht.recv_slot_to_src,
                    peer_in,
                    deliver_weights ? peer_w : nullptr,
                    deliver_scales ? peer_scale : nullptr,
                    handle->ht.num_tokens_for_experts,
                    handle->ht.expert_token_offsets,
                    handle->ht.per_expert_counts_active,
                    handle->num_topk,
                    group->num_local_experts,
                    row_bytes,
                    deliver_scales ? perm_scale_row_bytes : 0,
                    caller_num_recv_tokens,
                    static_cast<int>(group->config.max_dispatch_tokens_per_rank),
                    lsa_ranks,
                    // Pull is the dispatch, so it uses this pass's dispatch budget.
                    static_cast<int>(ht_dispatch_num_sms(group, handle->layout, pass_direction)),
                    0u,
                    recipe,
                    group->gin_config.d_dcomm,
                    group->ht_buffers.combine_grid_barrier_counter,  // head gate (idle during dispatch)
                    group->ht_buffers.dispatch_grid_barrier_counter, // tail elect-last-block
                    stream,
                    nccl_ep_env_flag_on(group->env.ht_unfused_sync),
                    pull_meta_ptrs,
                    pull_topk_off_bytes,
                    pull_rank_cursor,
                    pull_expert_cursor,
                    pull_layout_ready,
                    group->lsa_rank,
                    recv_row_limit,
                    flat_slot_capacity,
                    static_cast<int>(handle->ht.dispatch_output_per_expert_alignment),
                    group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP,
                    pull_count_rebuild ? handle->ht.dispatch_push_count.own_row : nullptr,
                    pull_count_rebuild ? static_cast<const uint16_t*>(handle->ht.topk_idx) : nullptr,
                    handle->num_tokens,
                    pull_count_rebuild ? group->ht_buffers.pull_meta_staging : nullptr,
                    pull_count_rebuild && !handle->ht.dispatch_push_count.fused_meta_dispatch
                        ? handle->ht.dispatch_push_count.cached_cnt_rows : nullptr,
                    pull_caller_offsets,
                    pull_caller_offsets_has_total,
                    pull_caller_counts,
                    pull_caller_recv_total,
                    pull_caller_out_is_int64,
                    nccl_ep_env_flag_on(group->env.nucs),
                    handle->layout == NCCL_EP_LAYOUT_FLAT,
                    forward_dispatch && recv_topk_idx ? static_cast<int64_t*>(recv_topk_idx->data) : nullptr,
                    output_id_kind == NCCL_EP_EXPERT_ID_GLOBAL ? group->rank * group->num_local_experts : 0,
                    handle->layout == NCCL_EP_LAYOUT_FLAT ? handle->ht.sparse_to_dense_map : nullptr,
                    // Dynamic MAP chunk claiming from the handle's token count; threshold defaults to 2048 here.
                    static_cast<unsigned long>(handle->num_tokens) >=
                        (group->env.ht_dispatch_dynamic_claim_min_tokens.is_set
                             ? group->env.ht_dispatch_dynamic_claim_min_tokens.value.ul
                             : 2048UL),
                    nccl_ep_env_deterministic(group->env),
                    signal_args,
                    dispatch_pdl,
                    stage_weights_src,
                    group->ht_buffers.expert_output_prob,
                    stage_weights_count));
            } else {
                // Compact decode fills flat2em with packed local IDs. The permute
                // replaces them with EM slots in the same weight order. Dense count
                // mode builds from LERM; backward reuses the persisted slot map.
                const bool count_lean_build = forward_dispatch && count_mode;
                const bool rebuild_em_map = count_lean_build || compact_topk_order;
                int32_t* em_permute_scratch = nullptr;
                if (rebuild_em_map) {
                    em_permute_scratch = group->ht_buffers.count_scratch.em_permute_scratch;
                    // Zero only the hits rows of the blocks this launch runs.
                    const size_t tiles = static_cast<size_t>(nccl_ep::ht::dispatch_permute_num_blocks(
                        static_cast<int>(group->device_sm_count), group->shuffle_sms, row_bytes, perm_scale_row_bytes,
                        group->num_local_experts, true));
                    EP_HOST_ASSERT(tiles <= em_permute_tiles(group));
                    CUDA_CHECK(cudaMemsetAsync(
                        em_permute_scratch, 0,
                        em_permute_scratch_ints(group, tiles) * sizeof(int32_t), stream));
                }
                nccl_ep::ht::launch_dispatch_permute(
                    recv_x->data,
                    deliver_weights ? static_cast<float*>(recv_topk_weights->data) : nullptr,
                    group->ht_buffers.dispatch_expert_output_token_buffer_ptrs[group->lsa_rank],
                    deliver_weights ? group->ht_buffers.count_scratch.recv_topk_weights_flat : nullptr,
                    handle->ht.flat2em_slot_map,
                    handle->ht.num_tokens_for_experts,
                    handle->ht.expert_token_offsets,
                    handle->ht.per_expert_counts_active,
                    handle->num_topk,
                    group->num_local_experts,
                    row_bytes,
                    static_cast<int>(group->device_sm_count),
                    group->shuffle_sms,
                    caller_num_recv_tokens,
                    stream,
                    recipe,
                    perm_recv_scales_em,
                    perm_flat_scale_staging,
                    perm_scale_row_bytes,
                    rebuild_em_map ? handle->ht.flat2em_slot_map : nullptr,
                    count_lean_build ? handle->ht.dispatch_push_count.lerm_landing : nullptr,
                    count_lean_build ? handle->ht.local_expert_routing_map : nullptr,
                    em_permute_scratch,
                    rebuild_em_map && group->config.overflow_policy == NCCL_EP_OVERFLOW_DROP,
                    compact_topk_order);
            }
        }

        // QUANT_FWD output scales (async D2D, sized by caller). On the EM-permute
        // path the scales are already relocated into EM order by local_permute_dup above.
        if (copy_scales && !use_sm_copy) {
            assert(recv_scales->ndim == 2);
            if (!rcv_scales_zcopy) {
                if (recv_scales->sizes[0] < recv_copy_rows) {
                    return ncclInvalidArgument;
                }
                size_t copy_size =
                    static_cast<size_t>(recv_copy_rows) * recv_scales->sizes[1] * ncclTypeSize(recv_scales->datatype);
                CUDA_CHECK(cudaMemcpyAsync(
                    recv_scales->data,
                    group->ht_buffers.dispatch_expert_output_scaling_factor_buffer_ptrs[group->lsa_rank],
                    copy_size,
                    cudaMemcpyDeviceToDevice,
                    stream));
            }
        }

        // Fused metadata: the recv maps BWD dispatch and combine read are finished by the
        // epilogues above (lerm_flat_copy for Flat, dispatch_permute for EM), so only
        // mark them built once every step has been enqueued without an early return.
        if (count_mode_dispatch || pull_count_rebuild || (flat_deferred && forward_dispatch)) {
            handle->ht.dispatch_push_count.fwd_maps_built = true;
        }
    }
    return ncclSuccess;
}

// Rows the push combine reduce skips under overflow drop: Flat its scan map, expert-major its pushed-row flags.
static int32_t* ht_combine_retained_slots(ncclEpGroup_t group, ncclEpHandle_t handle) {
    if (group->config.overflow_policy != NCCL_EP_OVERFLOW_DROP) {
        return nullptr;
    }
    if (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        return reinterpret_cast<int32_t*>(group->ht_buffers.expert_input_prob);
    }
    if (handle->layout == NCCL_EP_LAYOUT_FLAT) {
        return handle->ht.sparse_to_dense_map;
    }
    return nullptr;
}

// A resolved inputs->combine_signal: ready is null when the combine is not signaled.
struct CombineSignalArgs {
    const int32_t* ready = nullptr;
    int chunk_int4 = 0;  // chunk width in int4, whole tiles of combine_push_tile_bytes
    int num_chunks = 1;
};

static ncclResult_t combineSignalFail(const char* message) {
    fprintf(stderr, "ncclEpCombine: combine_signal %s\n", message);
    return ncclInvalidArgument;
}

// Validate and resolve inputs->combine_signal before the LL/HT branch, so no combine path ignores it.
static ncclResult_t resolveCombineSignal(
    ncclEpHandle_t handle,
    const ncclEpCombineInputs_t* inputs,
    ncclEpCombQuant_t quantization_recipe,
    unsigned int send_only,
    CombineSignalArgs& signal_args) {
    const ncclEpSignal_t* combine_signal = inputs->combine_signal;
    if (combine_signal == nullptr) {
        return ncclSuccess;
    }
    EP_VALIDATE_STRUCT(combine_signal, NCCL_EP_SIGNAL);
    const ncclEpSignal_t signal = epDecodeStruct(combine_signal, NCCL_EP_SIGNAL_INIT);
    ncclEpGroup_t group = handle->group;
    // handle->ht is a union with handle->ll, so read it only once HT is known.
    if (group->config.algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        return combineSignalFail("requires NCCL_EP_ALGO_HIGH_THROUGHPUT");
    }
    NCCLCHECK(requireSignalSingleLsaTeam(group, "ncclEpCombine", "combine_signal"));
    if (handle->layout != NCCL_EP_LAYOUT_EXPERT_MAJOR || !ht_comb_push_enabled(group, handle)) {
        return combineSignalFail("requires the HT pull-push flow (ncclEpGroupConfig_t::ht_flow) and the expert-major "
                                 "layout");
    }
    if (quantization_recipe != NCCL_EP_COMB_QUANT_NONE) {
        return combineSignalFail("requires NCCL_EP_COMB_QUANT_NONE");
    }
    if (send_only != 0) {
        return combineSignalFail("does not support send_only");
    }
    if (nccl_ep_env_flag_on(group->env.ht_unfused_sync)) {
        return combineSignalFail("does not support NCCL_EP_HT_UNFUSED_SYNC");
    }
    if (signal.tile_rows != NCCL_EP_SIGNAL_TILE_FULL || signal.tile_cols == NCCL_EP_SIGNAL_TILE_FULL) {
        fprintf(stderr,
                "ncclEpCombine: combine_signal must be a (NCCL_EP_SIGNAL_TILE_FULL, tile_cols) tile (got %d, %d)\n",
                signal.tile_rows, signal.tile_cols);
        return ncclInvalidArgument;
    }
    // tokens is absent on a rank that owns no experts, where the chunk width has no source.
    const ncclEpTensor_t* x = tensor_ptr(inputs->tokens);
    if (x == nullptr || x->ndim != 2) {
        return combineSignalFail("requires a 2D inputs->tokens");
    }
    const int row_bytes = static_cast<int>(x->sizes[1] * ncclTypeSize(x->datatype));
    if (row_bytes <= 0 || row_bytes % 16 != 0) {
        return combineSignalFail("requires a token row that is a multiple of 16 bytes");
    }
    const int elem_bytes = static_cast<int>(ncclTypeSize(x->datatype));
    // A chunk that divides the push tile in whole 512-byte columns is a push tile of its own width.
    const int chunk_bytes =
        static_cast<int>(std::min<int64_t>(static_cast<int64_t>(signal.tile_cols) * elem_bytes, row_bytes));
    const int tile_elems = nccl_ep::ht::combine_push_tile_bytes(row_bytes, chunk_bytes) / elem_bytes;
    if (signal.tile_cols <= 0 || signal.tile_cols % tile_elems != 0) {
        fprintf(stderr,
                "ncclEpCombine: combine_signal.tile_cols must be a positive multiple of the %d-element push tile, "
                "or a divisor of it in whole 512 bytes (got %d)\n",
                nccl_ep::ht::combine_push_tile_bytes(row_bytes, 0) / elem_bytes, signal.tile_cols);
        return ncclInvalidArgument;
    }
    const int num_chunks = static_cast<int>(nccl_ep::ceil_div<int64_t>(x->sizes[1], signal.tile_cols));
    const int max_chunks = nccl_ep::ht::combine_push_max_signal_chunks(row_bytes, chunk_bytes, handle->num_topk);
    if (num_chunks > max_chunks) {
        fprintf(stderr,
                "ncclEpCombine: combine_signal.tile_cols %d splits the row into %d chunks; at most %d at top_k %d\n",
                signal.tile_cols, num_chunks, max_chunks, handle->num_topk);
        return ncclInvalidArgument;
    }
    ncclEpTensor_t signal_tensor;
    NCCLCHECK(resolveLocalSignalTensor(group, "ncclEpCombine: combine_signal.signal", signal.signal, num_chunks,
                                       signal_tensor));
    signal_args.ready = static_cast<const int32_t*>(signal_tensor.data);
    // A tile wider than the row is one chunk: clamp it to the tile-rounded row so its bytes fit in int.
    const int row_elems = nccl_ep::ceil_div(static_cast<int>(x->sizes[1]), tile_elems) * tile_elems;
    signal_args.chunk_int4 = std::min(signal.tile_cols, row_elems) * elem_bytes / 16;
    signal_args.num_chunks = num_chunks;
    return ncclSuccess;
}

// Peers write the output windows of an LL zero-copy dispatch directly and wait for nothing on this rank, so their
// writes for the next dispatch can land while this rank is still before ncclEpComplete() of a staged combine, or
// still using its combine output. Warns, once per group, when the combine output overlaps an output window that
// this handle's last dispatch let peers write (docs/documentation/zero_copy.md#reusing-memory-across-operations).
// Limits: it catches only a combine output that overlaps such a window, not other kernels or buffers that use
// window memory. It takes the windows of this handle's previous dispatch as a stand-in for those of the next one:
// it does not check windows that only other handles' dispatches use, and ranks may switch windows or offsets
// between dispatches. It runs on the host when the combine is enqueued, so a combine captured in a CUDA graph is
// checked once, at capture, and not at each replay.
// Never an error: the overlap may exist on some ranks only, and a rank that failed the call would leave its peers
// waiting in the collective.
static void warnLlCombineOutputInZeroCopyWindow(ncclEpHandle_t handle, const ncclEpTensor_t* output) {
    ncclEpGroup_t group = handle->group;
    const ll::ZeroCopyWindows& windows = handle->ll.zero_copy_windows;
    if (group->ll_zero_copy_overlap_warned || (windows.token.bytes == 0 && windows.scale.bytes == 0)) {
        return;
    }
    const ll::ByteRange range = tensorLocalByteRange(group, output);
    const ll::ByteRange* window = ll::zeroCopyWindowOverlapping(windows, range);
    if (window == nullptr) {
        return;
    }
    group->ll_zero_copy_overlap_warned = true;
    fprintf(stderr,
            "NCCL EP warning: rank %d: ncclEpCombine outputs->tokens (%p, %zu bytes) overlaps the %s output window "
            "(%p, %zu bytes) of the last LL zero-copy dispatch on this handle. Peers may write that window for the "
            "next dispatch before this rank has finished with its combine output; see "
            "docs/documentation/zero_copy.md#reusing-memory-across-operations. Reported once per group.\n",
            group->rank, range.begin, range.bytes, window == &windows.token ? "token" : "scale", window->begin,
            window->bytes);
}

ncclResult_t ncclEpCombine(
    ncclEpHandle_t handle,
    const ncclEpCombineInputs_t* inputs,
    const ncclEpCombineOutputs_t* outputs,
    const ncclEpCombineConfig_t* config,
    cudaStream_t stream) {
    EP_VALIDATE_STRUCT(inputs, NCCL_EP_COMBINE_INPUTS);
    EP_VALIDATE_STRUCT(outputs, NCCL_EP_COMBINE_OUTPUTS);
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_COMBINE_CONFIG);
    }

    ncclEpCombineInputs_t parsed_inputs =
        epDecodeStruct(inputs, NCCL_EP_COMBINE_INPUTS_INIT);
    ncclEpCombineOutputs_t parsed_outputs =
        epDecodeStruct(outputs, NCCL_EP_COMBINE_OUTPUTS_INIT);
    inputs = &parsed_inputs;
    outputs = &parsed_outputs;

    ncclEpCombineConfig_t parsed_config = NCCL_EP_COMBINE_CONFIG_INIT;
    if (config != nullptr) {
        parsed_config = epDecodeStruct(config, NCCL_EP_COMBINE_CONFIG_INIT);
        config = &parsed_config;
    }

    const unsigned int send_only = config ? config->send_only : 0;
    const ncclEpPassDir_t pass_direction = config ? config->pass_direction : NCCL_EP_FWD_PASS;
    if (pass_direction != NCCL_EP_FWD_PASS && pass_direction != NCCL_EP_BWD_PASS) {
        fprintf(stderr, "ncclEpCombine: invalid pass_direction=%d\n", (int)pass_direction);
        return ncclInvalidArgument;
    }
    const ncclEpCombQuant_t quantization_recipe =
        config ? config->quant_recipe : NCCL_EP_COMB_QUANT_NONE;
    ncclEpGroup_t group = handle->group;
    if (group->config.elasticity_mode == NCCL_EP_ELASTICITY_ON &&
        anyTensorWindowBacked({inputs->tokens, inputs->topk_weights, inputs->scales, outputs->tokens,
                               outputs->topk_weights})) {
        fprintf(stderr, "ncclEpCombine: elasticity mode does not support window-backed tensors\n");
        return ncclInvalidUsage;
    }
    if (group->num_attn_ranks > 0 && quantization_recipe != NCCL_EP_COMB_QUANT_NONE) {
        fprintf(stderr, "ncclEpCombine: AFD supports only NCCL_EP_COMB_QUANT_NONE\n");
        return ncclInvalidUsage;
    }
    const bool owns_experts =
        group->num_attn_ranks == 0 || group->rank >= group->num_attn_ranks;
    NCCLCHECK(validateCombineRecipe(
        inputs, outputs, config, group->config.algorithm, group->device_sm,
        is_internode_available(group), owns_experts));
    if (pass_direction != NCCL_EP_FWD_PASS && handle->group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        fprintf(stderr, "ncclEpCombine: backward pass (pass_direction=%d) is not supported in LL mode\n",
                (int)pass_direction);
        return ncclInvalidUsage;
    }

    // num_tokens == 0 is a legitimate empty-rank value, so this can't be an
    // assert (NDEBUG builds would silently treat "unbound" as "bound to zero").
    if (!handle->num_tokens_set) {
        fprintf(stderr,
                "ncclEpCombine: handle has no num_tokens; call ncclEpUpdateHandle first\n");
        return ncclInvalidUsage;
    }

    // Consolidated token-dtype gate for the NONE recipe on all combine paths (LL/HT):
    // bf16/fp16/fp32. Quantized recipes state their own, stricter dtype contract in
    // validateCombineRecipe above -- MXFP8 requires BF16 tokens and a null scales tensor --
    // so they skip this check rather than repeat it. Checked once here.
    {
        const ncclEpCombQuant_t gate_recipe =
            config ? config->quant_recipe : NCCL_EP_COMB_QUANT_NONE;
        const ncclEpTensor_t* xt = owns_experts
            ? tensor_required(inputs->tokens)
            : tensor_required(outputs->tokens);
        if (gate_recipe == NCCL_EP_COMB_QUANT_NONE && !validate_dtype(xt->datatype)) {
            fprintf(stderr, "NCCL EP: combine unsupported token dtype %d\n", static_cast<int>(xt->datatype));
            return ncclInvalidArgument;
        }
        if (group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY && handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
            NCCLCHECK(validate_ll_weight_dtypes(tensor_ptr(outputs->topk_weights), nullptr));
        }
    }

    CombineSignalArgs signal_args;
    NCCLCHECK(resolveCombineSignal(handle, inputs, quantization_recipe, send_only, signal_args));

    if (handle->group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        NCCLCHECK(selectHostLlExecution(group));
        // Find and validate input tensors
        const ncclEpTensor_t* x = owns_experts ? tensor_required(inputs->tokens) : tensor_ptr(inputs->tokens);
        const ncclEpTensor_t* global_scales = tensor_ptr(inputs->scales);
        const ncclEpTensor_t* out = tensor_required(outputs->tokens);
        if (out->ndim != 2 || out->sizes[0] != static_cast<size_t>(handle->num_tokens)) {
            fprintf(stderr, "ncclEpCombine: LL output must be 2D with the handle's routing row count\n");
            return ncclInvalidArgument;
        }

        // LSA-eligibility input to ll_combine_lsa_eligible (called by call_combine in
        // device/ll_ep_adapter.cu), which picks the RDMA-staged 2-sided kernel for eligible calls
        // unless CFT requires the general combine kernel.
        const bool nvlink_only = (handle->group->lsa_team_size == handle->group->nRanks);

        // Resolve x's own window binding (if any) -- combine_kernel_impl_1sided_lsa pulls
        // directly from peer ranks' inData via ncclGetPeerPointer, which requires x (inputs->
        // tokens, typically the same window-backed tensor ncclEpDispatch wrote its zero-copy
        // output into) to carry a window handle. AFD attention ranks do not own experts and may
        // omit inputs->tokens; they use the universal 2-sided path, which does not consume these
        // window fields.
        ncclEpTensor_t x_local;
        if (x != nullptr) {
            NCCLCHECK(resolveTensorWindowBinding(handle->group, x, &x_local, 0, &x));
        }

        const ncclEpTensor_t* topk_idx = &handle->topk_idx;
        const ncclEpTensor_t* src_info = &handle->ll.expert_recv_source_indices;
        const ncclEpTensor_t* layout_range = &handle->ll.expert_dispatch_layout;

        // topk_weights: expert-major requires it in outputs; rank-major does not
        // (weights are applied by the caller in preReduceRankMajor before ncclEpCombine).
        const ncclEpTensor_t* topk_weights;
        ncclEpTensor_t topk_weights_local = NCCL_EP_TENSOR_INIT;
        if (handle->layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            topk_weights = nullptr;
        } else {
            topk_weights = tensor_ptr(outputs->topk_weights);
            EP_HOST_ASSERT(topk_weights != nullptr && "expert-major combine requires topk_weights in outputs");
            if (topk_weights->data == nullptr) {
                NCCLCHECK(resolveTensorWindowBinding(handle->group, topk_weights, &topk_weights_local, 0, &topk_weights));
            }
        }

        // Extract configuration values
        const int num_experts = handle->group->config.num_experts;
        const int num_ranks = handle->group->nMaxRanks;
        const int num_max_dispatch_tokens_per_rank = handle->group->config.max_dispatch_tokens_per_rank;
        const size_t recv_tokens_per_rank = handle->ll_recv_tokens_per_rank;
        const size_t num_recv_tokens = static_cast<size_t>(num_ranks) * recv_tokens_per_rank;

        // Extract hidden dimension (index differs by layout).
        size_t hidden_size;
        if (!owns_experts) {
            hidden_size = out->sizes[1];
            // The kernel moves rows in 16-byte units, so the row width is
            // checked in bytes, not in elements.
            if (out->sizes[1] * ncclTypeSize(out->datatype) % sizeof(int4) != 0) {
                fprintf(stderr, "ncclEpCombine: LL output row must be a multiple of %zu bytes\n", sizeof(int4));
                return ncclInvalidArgument;
            }
        } else {
            switch (handle->layout) {
            case NCCL_EP_LAYOUT_RANK_MAJOR:
                // Rank-major input is 3D so the per-rank, per-slot structure is
                // explicit in the descriptor — the caller must acknowledge it.
                if (handle->ll_flat) {
                    if (x->ndim != 2 ||
                        x->sizes[0] != num_recv_tokens ||
                        x->sizes[1] * ncclTypeSize(x->datatype) % sizeof(int4) != 0) {
                        fprintf(stderr,
                                "ncclEpCombine: %s input must have shape [ranks * %zu, hidden] with rows of a "
                                "multiple of %zu bytes\n",
                                ll_compact_output_name(handle), recv_tokens_per_rank, sizeof(int4));
                        return ncclInvalidArgument;
                    }
                    hidden_size = x->sizes[1];
                    break;
                }
                if (x->ndim != 3 || x->sizes[0] != static_cast<size_t>(num_ranks) ||
                    x->sizes[1] != recv_tokens_per_rank ||
                    x->sizes[2] * ncclTypeSize(x->datatype) % sizeof(int4) != 0) {
                    fprintf(stderr,
                            "ncclEpCombine: rank-major input must have shape [ranks, %zu, hidden] with rows of a "
                            "multiple of %zu bytes\n",
                            recv_tokens_per_rank, sizeof(int4));
                    return ncclInvalidArgument;
                }
                hidden_size = x->sizes[2];
                break;
            default:
                if (x->ndim != 3 || x->sizes[0] != static_cast<size_t>(num_experts / num_ranks) ||
                    x->sizes[1] != num_recv_tokens) {
                    fprintf(stderr, "ncclEpCombine: expert-major input must have shape [local_experts, %zu, hidden]\n",
                            num_recv_tokens);
                    return ncclInvalidArgument;
                }
                assert(x->sizes[2] % sizeof(int4) == 0);
                hidden_size = x->sizes[2];
                break;
            }
        }

        if (hidden_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
            fprintf(stderr, "ncclEpCombine: LL hidden size %zu is outside the supported integer range\n", hidden_size);
            return ncclInvalidArgument;
        }
        const int hidden = static_cast<int>(hidden_size);

        // The kernel writes `hidden` elements per output row.
        if (out->sizes[0] != 0 && out->sizes[1] != static_cast<size_t>(hidden)) {
            fprintf(stderr, "ncclEpCombine: LL output width %zu does not match the hidden size %d of the input\n",
                    out->sizes[1], hidden);
            return ncclInvalidArgument;
        }

        // NCCL_EP_COMBINE_LSA, resolved to the kernel it enforces (see resolve_combine_enforced_kernel's
        // doc comment); eligibility and the enforced-but-unreachable error are call_combine's job.
        // combine_lsa_threshold itself is resolved at dispatch time now, not here -- dispatch makes
        // the want-1-sided decision (see dispatch_kernel_args_t::combineLsaThreshold's doc comment).
        const ll::LlCombineKernel combine_enforced_kernel = resolve_combine_enforced_kernel(handle->group->env);

        if (quantization_recipe == NCCL_EP_COMB_QUANT_NVFP4 && owns_experts) {
            constexpr int kNvfp4WarpSize = 32;
            constexpr int kNvfp4MaxSendUnrolls = 4;
            constexpr int kNvfp4ElementsPerInt4 = sizeof(int4) / sizeof(nv_bfloat16);
            const int nvfp4_send_unrolls =
                hidden % (kNvfp4WarpSize * kNvfp4MaxSendUnrolls * kNvfp4ElementsPerInt4) == 0
                ? kNvfp4MaxSendUnrolls : 2;
            const int nvfp4_send_iteration_elements =
                kNvfp4WarpSize * nvfp4_send_unrolls * kNvfp4ElementsPerInt4;
            const bool expert_major_scales =
                global_scales != nullptr && global_scales->ndim == 3 && global_scales->datatype == ncclFloat32 &&
                global_scales->sizes[0] == static_cast<size_t>(num_experts / num_ranks) &&
                global_scales->sizes[1] == num_recv_tokens && global_scales->sizes[2] == 1;
            const bool rank_major_scales =
                global_scales != nullptr && global_scales->ndim == 3 && global_scales->datatype == ncclFloat32 &&
                global_scales->sizes[0] == static_cast<size_t>(num_ranks) &&
                global_scales->sizes[1] == recv_tokens_per_rank &&
                global_scales->sizes[2] == 1;
            const bool valid_scales = handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR
                ? expert_major_scales : rank_major_scales;
            if (hidden % nvfp4_send_iteration_elements != 0 || (global_scales != nullptr && !valid_scales)) {
                fprintf(stderr, "NCCL EP: LL NVFP4 combine requires a hidden dimension with whole send iterations; "
                                "optional legacy FP32 scales must be [local_experts, recv_slots, 1] (expert-major) "
                                "or [ranks, max_tokens, 1] (rank-major)\n");
                return ncclInvalidArgument;
            }
            if (global_scales != nullptr) {
                static std::once_flag legacy_scales_warning;
                std::call_once(legacy_scales_warning, []() {
                    fprintf(stderr,
                            "NCCL EP warning: passing global scales via inputs->scales to NVFP4 combine is deprecated; "
                            "set inputs->scales to NULL to derive global scales internally. "
                            "Caller-provided scales are still honored for compatibility.\n");
                });
            }
        }

        // Validate topk_idx tensor (LL: int32 or int64; dtype must
        // match what ncclEpUpdateHandle saw).
        assert(topk_idx->ndim == 2);
        assert(
            (topk_idx->datatype == ncclInt32 || topk_idx->datatype == ncclInt64) &&
            "LL topk_idx must be ncclInt32 or ncclInt64");

        // Validate src_info tensor
        assert(src_info->ndim == 1);
        assert(src_info->datatype == ncclInt32);

        const ncclDataType_t weight_dtype = topk_weights ? topk_weights->datatype : ncclFloat32;

        // Validate topk_weights tensor (expert-major only; rank-major applies weights before combine)
        if (topk_weights != nullptr) {
            assert(topk_weights->ndim == 2);
            assert(topk_weights->sizes[0] == topk_idx->sizes[0]);
            assert(topk_weights->sizes[1] == topk_idx->sizes[1]);
            assert(topk_weights->sizes[0] <= num_max_dispatch_tokens_per_rank);
        }

        // Extract dimensions (hidden already set in the layout switch above)
        const int num_topk = static_cast<int>(topk_idx->sizes[1]);
        const int num_combined_tokens = static_cast<int>(topk_idx->sizes[0]);

        // Manage double-buffering
        const auto& buffer = handle->ll.layout.buffer;

        // Validate buffer layout
        assert(handle->ll.layout.total_bytes <= handle->group->rdma_buffer_size_alloc);

        if (nccl_ep_env_flag_on(handle->group->env.debug)) {
            fprintf(
                stderr,
                "[nccl_ep][debug][rank %d] LL combine zero-copy disabled: "
                "LL combine does not expose a direct-window path (requested=%d)\n",
                handle->group->rank,
                static_cast<int>(handle->group->config.zero_copy));
        }

        // Define combine lambda
        unsigned signal_base = 0;
        // The receive continuation may outlive the stack descriptors used by window resolution.
        const void* const x_data = x ? x->data : nullptr;
        const ncclWindow_t in_data_window = x ? x->win_hdl : ncclWindow_t{};
        const size_t in_data_window_offset = x ? static_cast<size_t>(x->win_offset) : 0;
        const ncclDataType_t token_dtype = owns_experts ? x->datatype : out->datatype;
        const void* const topk_weights_data = topk_weights ? topk_weights->data : nullptr;
        auto combine_fn = [=](int phases) -> ncclResult_t {
            void* const rdma_buf = handle->group->rdma_buffer;
            // Prepare data pointers
            auto* out_data = out->data;
            auto* src_info_data = static_cast<int*>(src_info->data);
            // Passed through unconditionally -- call_combine decides whether 1-sided is actually
            // reachable (forced, or auto mode's on-device wrapper picking it at runtime) and only
            // dereferences these if so; see its doc comment.
            auto* dst_info_data = handle->ll.dispatch_dst_info;
            auto* layout_range_data = static_cast<int64_t*>(layout_range->data);

            // LL accepts int32 or int64 topk_idx; the cached dtype picks the JIT
            // combine specialization (TopkIdxT), same as dispatch. zeroCopy stays
            // false: combine reads inData directly and uses windows only to
            // translate peer recv-buffer ptrs; the kernel's zeroCopy mode is
            // dispatch-shaped, so config.zero_copy is a dispatch-only switch.
            auto launch_combine = [&](auto* topk_idx_data, bool topk_is_int64, auto* weights) -> ncclResult_t {
                using WeightT = std::remove_cv_t<std::remove_pointer_t<decltype(weights)>>;
                nccl_ep::ll::CombineParams<WeightT> params{};
                params.inData = x_data;
                params.inGlobalScales = global_scales ? static_cast<const float*>(global_scales->data) : nullptr;
                params.srcInfo = src_info_data;
                params.dstInfo = dst_info_data;
                params.inDataWindow = in_data_window;
                params.inDataWindowOffset = in_data_window_offset;
                params.layoutRange = layout_range_data;
                params.inTopkIdx = topk_idx_data;
                params.topkIdxIsInt64 = topk_is_int64;
                params.topkWeights = weights;
                params.outData = out_data;
                params.rdmaBuf = rdma_buf;
                params.sendOff = buffer.combine_rdma_send_buffer_offset;
                params.recvOff = buffer.combine_rdma_recv_data_buffer_offset;
                // The group's region, not the handle's layout: the offsets do not depend on the handle.
                params.lamport = nccl_ep::LamportView(handle->group->ll_lamport_region, handle->group->ll_lamport_state);
                if (handle->group->env.combine_lamport_cta_warps.is_set) {
                    params.lamportCtaWarps = static_cast<int>(handle->group->env.combine_lamport_cta_warps.value.ul);
                }
                if (handle->group->env.combine_lamport_ctas_per_sm.is_set) {
                    params.lamportCtasPerSm = static_cast<int>(handle->group->env.combine_lamport_ctas_per_sm.value.ul);
                }
                params.recvFlagOff = buffer.combine_rdma_recv_flag_buffer_offset;
                params.readDoneOffBase = buffer.combine_rdma_read_done_buffer_offset;
                params.signalResetInts = static_cast<int>(buffer.signaling_reset_bytes / sizeof(int));
                params.waitStats = nullptr;
                params.epochState = handle->group->ll_epoch_state;
                params.payloadSlotStride = handle->group->ll_payload_slot_stride;
                params.signalSlotStride = handle->ll.layout.signal_slot_stride;
                params.numCombinedTokens = num_combined_tokens;
                params.hidden = hidden;
                // Combine indexes packed caller rows and matching handle-local receive records.
                params.maxTokensPerRank = static_cast<int>(recv_tokens_per_rank);
                params.numTopk = num_topk;
                params.numExperts = num_experts;
                params.currRank = handle->group->rank;
                params.numRanks = handle->group->nMaxRanks;
                params.numAttnRanks = handle->group->num_attn_ranks;
                params.elastic = handle->group->config.elasticity_mode == NCCL_EP_ELASTICITY_ON;
                params.layout = handle->layout;
                params.devComm = handle->group->nccl_dev_comm;
                params.windows = handle->group->nccl_wins;
                params.signalsBase = signal_base;
                params.combineSync = handle->group->ws_combine_sync;
                params.want1SidedBuf = handle->ll.dispatch_want_1sided;
                params.numDeviceSms = handle->group->fwd_sms.combine;
                params.deviceSm = handle->group->device_sm;
                params.maxDynamicSmem = handle->group->max_dynamic_smem;
                params.resolvedWarpsPerGroup = &handle->group->last_ll_combine_warps_per_group;
                params.resolvedKernelOut = &handle->group->last_ll_combine_kernel;
                params.logFallback = nccl_ep_env_flag_on(handle->group->env.debug);
                params.rankMask = handle->group->mask_buffer;
                params.asyncErrorFlag = handle->group->async_error_flag;
                params.timeoutCycles = handle->group->timeout_cycles;
                // LogFMT compression is not wired into the LL combine API or call flow;
                // keep the retained JIT template path disabled until that integration exists.
                params.useLogFmt = false;
                params.zeroCopy = false;
                params.phases = phases;
                params.tokenDtype = token_dtype;
                params.quantizationRecipe = quantization_recipe;
                params.nvlinkOnly = nvlink_only;
                params.enforced = combine_enforced_kernel;
                params.groupZeroCopyOn = handle->group->config.zero_copy == NCCL_EP_ZERO_COPY_ON;
                params.dispatch1SidedDisqualified = handle->ll.dispatch_1sided_disqualified;
                // A forced 1-sided combine on a flat handle: refused where it would run (call_combine).
                params.llFlat = handle->ll_flat;
                params.cftEnabled = handle->group->ll_cft_buffers.initialized;
                params.cftLsa = resolve_ll_cft_dispatch_settings(handle->group->env).lsa;
                params.maxTokenBytes = handle->group->config.max_token_bytes;
                // cft_auto compares the step bound (maxTokensPerRank above) with the voted threshold.
                params.cftReadyThreshold = handle->group->ll_cft_ready_threshold;
                params.lsaMode = resolve_dispatch_lsa_mode(handle->group->env);
                params.pdl = nccl_ep_env_flag_on(handle->group->env.ll_pdl);
                if (params.cftEnabled && handle->group->ll_cft_buffers.combine_slot_capacity != 0) {
                    auto& lb = handle->group->ll_cft_buffers;
                    // Copy 0 of the inbox, its byte counters and the byte targets, and the distance to copy 1:
                    // the kernel uses the copy of its LL epoch bank (cftCombineArgsOfBank).
                    params.cft.peerLeIds = lb.peer_le_dev;
                    params.cft.recvBase = lb.recv_base;
                    params.cft.parityOff = lb.le_base_off;
                    params.cft.parityStride = lb.parity_stride;
                    params.cft.dataBaseOff = lb.combine_data_base_off;
                    params.cft.bytesCntrBaseOff = lb.combine_byte_cntr_base_off;
                    params.cft.cumulByteExpect = lb.combine_cumul_byte_expect_dev;
                    params.cft.completionMarkerOff = lb.le_base_off + lb.combine_completion_marker_off;
                    params.cft.completionCounterOff = lb.le_base_off + lb.combine_completion_counter_off;
                    params.cft.completionCounters = reinterpret_cast<const uint64_t*>(
                        static_cast<const uint8_t*>(lb.recv_base) + lb.combine_completion_counter_off);
                    params.cft.completionEpoch = lb.combine_completion_epoch_dev;
                    if (handle->group->ll_cft_return_rows != nullptr) {
                        // Both copies of the row cache: the kernel reads the one this handle's dispatch published.
                        params.cft.expectedReturnRows = handle->group->ll_cft_return_rows;
                        params.cft.returnRowsState = handle->group->ll_cft_return_rows_state;
                        params.cft.returnRowsOwner = handle->ll.cft_return_rows_owner;
                    }
                }
                return nccl_ep::ll::call_combine(
                    params, stream, nccl_ep_env_flag_on(handle->group->env.nucs));
            };
            return launch_ll_with_weight_type(
                weight_dtype, topk_weights_data, nullptr,
                [&](auto* weights, auto*) -> ncclResult_t {
                    switch (topk_idx->datatype) {
                    case ncclInt32:
                        return launch_combine(static_cast<const int32_t*>(topk_idx->data), false, weights);
                    case ncclInt64:
                        return launch_combine(static_cast<const int64_t*>(topk_idx->data), true, weights);
                    default:
                        std::fprintf(stderr, "NCCL EP warning: LL topk_idx has unsupported dtype %d\n",
                                     static_cast<int>(topk_idx->datatype));
                        return ncclInvalidArgument;
                    }
                });
        };

        // Execute combine with appropriate phase flags
        const int combine_phases =
            send_only ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
        NCCLCHECK(combine_fn(combine_phases));

        if (send_only) {
            handle->ll.continue_fn = combine_fn;
        }
        warnLlCombineOutputInZeroCopyWindow(handle, out);
    } else if (handle->group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        // ===== HT mode =====
        // Combine: gather expert outputs back to original token positions
        // Forward combine: just tokens (inference)
        // Backward combine: tokens + gradients (training, topk_weights provided)
        ncclEpGroup_t group = handle->group;
        bool is_lsa_only = !is_internode_available(group);
        if (flat_pull_maps_deferred(group, handle) && !handle->ht.dispatch_push_count.fwd_maps_built) {
            fprintf(stderr, "ncclEpCombine: flat pull/push requires a forward dispatch "
                            "after ncclEpUpdateHandle\n");
            return ncclInvalidUsage;
        }
        // assert(is_lsa_only && "HT mode only supports single-node");

        /* ===== Inputs validation ===== */
        const ncclEpTensor_t* x = tensor_required(inputs->tokens);
        if (x->ndim == 0) {
            return ncclInvalidArgument;
        }
        assert(x->ndim == 2);
        // Local copies for tensors that need window resolution; only populated when used.
        ncclEpTensor_t x_local, topk_weights_local, combined_topk_weights_local, combined_x_local;
        NCCLCHECK(resolveTensorWindowBinding(
            group,
            x,
            &x_local,
            static_cast<uint64_t>(group->gin_config.combine_red_token_offset),
            &x));

        // Get dimensions from input tensor
        auto num_tokens = static_cast<int>(x->sizes[0]);
        auto hidden = static_cast<int>(x->sizes[1]);

        const ncclEpCombQuant_t combine_recipe =
            config ? config->quant_recipe : NCCL_EP_COMB_QUANT_NONE;
        const bool mxfp8_combine = (combine_recipe == NCCL_EP_COMB_QUANT_MXFP8);

        // Validate int4 alignment for TMA
        assert((hidden * ncclTypeSize(x->datatype)) % sizeof(int4) == 0);

        // Number of tokens to combine back (original token count from this rank)
        auto num_combined_tokens = handle->num_tokens;

        // Top-k checks (for backward mode)
        // Output combined_topk_weights is always 2D [num_combined_tokens, source_top_k].
        // Input topk_weights shape MUST match the FWD recv_topk_weights shape by layout:
        //   FLAT/RM: 2D [num_recv_tokens, source_top_k]
        //   EM:      1D [num_recv_tokens]
        // The scatter kernel sparse_to_dense_prob_combine_kernel scans local experts per
        // recv slot; under EM each slot maps to exactly one local expert, so the inner
        // stride is 1.
        int num_topk = 0;
        int input_topk_stride = 0;
        const ncclEpTensor_t* topk_weights = tensor_ptr(inputs->topk_weights);
        const ncclEpTensor_t* combined_topk_weights = tensor_ptr(outputs->topk_weights);

        // Pass direction is the source of truth (default FWD via zero-init).
        // BWD combine requires inputs->topk_weights and outputs->topk_weights;
        // FWD combine forbids inputs->topk_weights (outputs->topk_weights is unused).
        const bool backward_combine = (pass_direction == NCCL_EP_BWD_PASS);
        const bool expert_major_in = (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);

        if (backward_combine) {
            NCCLCHECK(validate_ht_backward_weights(
                topk_weights, combined_topk_weights, expert_major_in, num_combined_tokens, handle->num_topk));
            num_topk = handle->num_topk;
            // Zero-recv BWD (eager): grad rows and their weight grads are rows of
            // the same recv set, so their emptiness must agree; a mismatch is a
            // malformed call, not a zero-work one.
            if (tensorIsEmpty(topk_weights) != tensorIsEmpty(x)) {
                return ncclInvalidArgument;
            }
            input_topk_stride = expert_major_in ? 1 : num_topk;
            NCCLCHECK(resolveTensorWindowBinding(
                group,
                topk_weights,
                &topk_weights_local,
                static_cast<uint64_t>(group->gin_config.combine_red_prob_offset),
                &topk_weights));
            NCCLCHECK(resolveTensorWindowBinding(
                group,
                combined_topk_weights,
                &combined_topk_weights_local,
                0,
                &combined_topk_weights));
        } else {
            // FWD combine: input topk_weights forbidden. outputs->topk_weights is unused
            // by the kernel here and left to caller bookkeeping (not validated).
            if (topk_weights != nullptr) {
                return ncclInvalidArgument;
            }
        }

        /* ===== Output tensors ===== */
        const ncclEpTensor_t* combined_x = tensor_required(outputs->tokens);
        if (combined_x->ndim == 0) {
            return ncclInvalidArgument;
        }
        assert(combined_x->ndim == 2);
        assert(combined_x->sizes[0] == num_combined_tokens); // Output should match original token count
        assert(combined_x->sizes[1] == hidden); // Should match input hidden dimension
        NCCLCHECK(resolveTensorWindowBinding(group, combined_x, &combined_x_local, 0, &combined_x));

        /* ===== Copy input to IPC staging buffers ===== */
        // Expert MLP output needs to be in IPC buffer so other ranks can read it
        const bool combine_x_uses_external_window = tensorUsesExternalWindow(group, x);
        if (group->config.zero_copy == NCCL_EP_ZERO_COPY_ON && !combine_x_uses_external_window) {
            fprintf(
                stderr,
                "NCCL EP: zero_copy requires ncclEpCombine inputs->tokens to be backed by a "
                "user-registered NCCL window (ncclCommWindowRegister)\n");
            return ncclInvalidArgument;
        }
        // em-permute path: gather caller EM x into FLAT staging via
        // local_permute_reduce so combine can run with FLAT layout. The kernel
        // also fuses a 1D EM to [num_flat, top_k] FLAT weight gather on BWD.
        const bool em_permute_combine = em_local_permute_enabled(group, handle);
        const bool direct_window_combine =
            combine_x_uses_external_window && !em_permute_combine;
        if (nccl_ep_env_flag_on(group->env.debug)) {
            fprintf(
                stderr,
                "[nccl_ep][debug][rank %d] HT combine zero-copy %s: %s "
                "(requested=%d, token_window=%d, expert_major_permute=%d)\n",
                group->rank,
                direct_window_combine ? "enabled" : "disabled",
                direct_window_combine
                    ? "inputs->tokens external window selected"
                    : combine_x_uses_external_window && em_permute_combine
                    ? "expert-major local_permute gathers the external window into staging"
                    : "inputs->tokens is not backed by a compatible external window",
                static_cast<int>(group->config.zero_copy),
                static_cast<int>(combine_x_uses_external_window),
                static_cast<int>(em_permute_combine));
        }
        // Zero-recv BWD: no weight grads to gather — drop BOTH halves of the
        // EM->FLAT pair so the launcher's null-pairing assert keeps guarding
        // half-pairs on nonempty calls. The FLAT scratch's only consumer is the
        // dense-prob scatter below, which is a no-op at num_tokens == 0.
        const bool em_permute_bwd_weights =
            em_permute_combine && backward_combine && expert_major_in && !tensorIsEmpty(x);
        // em-permute combine always runs the local_permute_reduce gather
        // (caller EM x -> FLAT staging), regardless of external-window — x->data
        // is the resolved device pointer either way.
        // Hoisted above the push/pull branch: used by the BWD scatter after call_combine.
        float* prob_buffer = handle->ht.prob_buffer;
        // Prob wire format for this combine (must match dispatch and resolve
        // identically on every rank; both derive from the same group geometry
        // and handle->num_topk). The non-compact enum bypasses these adapters
        // for pull-push, whose actual weight payload remains sparse-direct.
        const HtProbWire prob_wire = ht_prob_wire_mode(group, handle->num_topk);
        const int wire_prob_floats =
            (prob_wire == HtProbWire::kCompact) ? combine_compact_prob_row_floats(handle->num_topk) : 0;
        if (backward_combine && prob_wire == HtProbWire::kCompact) {
            assert(num_topk == handle->num_topk &&
                   "HT compact BWD combine: output width must match handle top-k");
        }
        const bool comb_push = ht_comb_push_enabled(group, handle);
        // Push combine is single-LSA-team only (kPullPush enforces this at group creation).
        // Fail loudly if a multi-team handle reaches here instead of silently running a
        // different combine path.
        if (comb_push && !is_lsa_only) {
            fprintf(stderr, "ncclEpCombine: NCCL_EP_HT_PULL_PUSH push combine is single-LSA-team only\n");
            return ncclInvalidUsage;
        }
        // MXFP8 quantization is fused into the expert-major reduce: local_permute_reduce
        // (local-permute) or combine_push (push combine). Any other layout or EM mode has no
        // kernel that could produce FP8+E8M0, so reject instead of silently transporting BF16.
        if (mxfp8_combine && !em_permute_combine) {
            fprintf(
                stderr,
                "NCCL EP error: MXFP8 combine requires the expert-major local-permute or push path. "
                "Set group ht_flow=NCCL_EP_HT_FLOW_PUSH_PULL and zero_copy=AUTO or OFF "
                "without EM duplication overrides "
                "(layout=%d, em_permute=%d, push_combine=%d)\n",
                static_cast<int>(handle->layout),
                static_cast<int>(em_permute_combine),
                static_cast<int>(comb_push));
            return ncclInvalidArgument;
        }
        // Fused metadata (push-count and pull-count alike): flat2em_slot_map and
        // local_expert_routing_map are built by the forward dispatch, so a combine
        // issued straight after ncclEpUpdateHandle would read unbuilt maps. Checked after
        // the argument validation above so an invalid call is still reported as such.
        if ((dispatch_push_count_active(group, handle) || dispatch_pull_count_active(group, handle)) &&
            !handle->ht.dispatch_push_count.fwd_maps_built) {
            fprintf(stderr,
                    "ncclEpCombine: fused metadata builds the recv maps in the forward dispatch; "
                    "combine needs one after ncclEpUpdateHandle\n");
            return ncclInvalidUsage;
        }
        if (comb_push) {
            // Push EM combine (single LSA team): each expert rank locally reduces its K em
            // copies and pushes the row (MXFP8: quantized to the packed row) into the destination
            // attn rank's staging over NVLink; a final team_size reduce writes attn_output.
            const int row_bytes = hidden * ncclTypeSize(x->datatype);
            if (row_bytes <= 0 || (row_bytes % 16) != 0) {
                return ncclInvalidArgument; // int4-vectorized row copy requires 16B-aligned row
            }
            const int team_size = group->lsa_team_size;
            void* staging = group->ht_buffers.expert_input_token;
            // Present partials come from this rank's own routing (uint16 topk snapshot); see em_drop below for drop.
            assert(handle->ht.topk_idx != nullptr &&
                   "HT push combine: topk_idx snapshot missing (ncclEpUpdateHandle not called?)");
            const uint16_t* self_topk_idx = static_cast<const uint16_t*>(handle->ht.topk_idx);
            // TODO(em-pp): forward combine_reduce could read present_ranks straight from
            // this rank's slice of handle->ht.token_rank_mask and skip the per-lane topk
            // decode + __match_any_sync dedup entirely; backward still needs the per-lane
            // src_rank_of_lane for the srcpos pad lookup.
            // Expert-major drop: combine_push flags pushed rows; the reduce skips unflagged ones.
            int32_t* retained_slots = ht_combine_retained_slots(group, handle);
            const bool em_drop = handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR && retained_slots != nullptr;
            // Peer staging + flag (+ backward prob-staging) base pointers ride the kernel
            // launch arg (marshaled per call), so there is no shared host staging to race.
            // NCCL_EP_HT_COMBINE_PEER_GATE (pull/push + unfused sync): per-peer staging-free flags,
            // published after every push-combine reduce below, replace the expert-major push head
            // barrier. Flat and expert-major pushes share the staging, so the count advances after
            // every reduce, flat included; only the flat push keeps its head barrier. The gate needs
            // unfused sync, so the push here is never signaled (no split) and never PDL.
            const bool comb_peer_gate = group->comb_peer_gate;
            const bool comb_peer_gate_push = comb_peer_gate && handle->layout != NCCL_EP_LAYOUT_FLAT;
            if (comb_peer_gate && handle->layout == NCCL_EP_LAYOUT_FLAT && group->rank == 0) {
                static std::once_flag flat_gate_note;
                std::call_once(flat_gate_note, [] {
                    fprintf(stderr, "NCCL EP: NCCL_EP_HT_COMBINE_PEER_GATE: the flat push keeps the head "
                                    "barrier (expert-major pushes use the peer gate)\n");
                });
            }
            // Once a push has launched, peers may wait on this rank's count, so publish it after the reduce even
            // if a reduce launch fails, then report that failure.
            const auto publish_gate = [&]() -> ncclResult_t {
                if (!comb_peer_gate) return ncclSuccess;
                return nccl_ep::ht::launch_comb_peer_signal(
                    group->ht_buffers.comb_gate_peer_slots, group->ht_buffers.comb_gate_count, team_size, stream);
            };
            // The push closes with the LSA tail barrier, so a reduce that waits for the push to complete reads staging
            // rows every team member has finished writing. A signaled push lets its reduce in at entry and frees its
            // SMs as its blocks finish; the reduce counts its call, lets the next launch in, waits on the push's done
            // word and completes after the push.
            uint32_t* const push_done = signal_args.ready != nullptr ? group->ht_buffers.combine_push_done : nullptr;
            if (push_done != nullptr && group->ht_buffers.combine_push_done_stale) {
                fprintf(stderr, "ncclEpCombine: a signaled combine reduce failed to launch on this group; "
                                "recreate the group\n");
                return ncclInternalError;
            }
            const auto push = [&](int chunk_begin, int chunk_end, int push_sms, uint32_t* done) {
                return nccl_ep::ht::launch_combine_push(
                    reinterpret_cast<void* const*>(group->ht_buffers.combine_expert_input_token_buffer_ptrs),
                    x->data,
                    handle->ht.flat2em_slot_map,
                    handle->ht.recv_slot_to_src,
                    handle->ht.num_tokens_for_experts,
                    group->gin_config.d_dcomm,
                    group->ht_buffers.dispatch_grid_barrier_counter, // head gate (idle during combine)
                    group->ht_buffers.combine_grid_barrier_counter,  // tail elect-last-block
                    handle->num_topk,
                    row_bytes,
                    num_tokens,  // caller EM buffer rows: slot backstop in the kernel
                    group->lsa_rank,
                    static_cast<int>(group->config.max_dispatch_tokens_per_rank),
                    team_size,
                    group->nRanks,
                    group->device_sm,
                    push_sms,
                    0u,
                    stream,
                    x->datatype,
                    mxfp8_combine ? NCCL_EP_COMB_QUANT_MXFP8 : NCCL_EP_COMB_QUANT_NONE,
                    signal_args.ready,
                    signal_args.chunk_int4,
                    chunk_begin,
                    chunk_end,
                    backward_combine ? static_cast<const float*>(topk_weights->data) : nullptr,
                    backward_combine ? handle->ht.srcpos_map : nullptr,
                    backward_combine,
                    nccl_ep_env_flag_on(group->env.ht_unfused_sync),
                    // Dynamic row claiming from the handle's token count; threshold defaults to 512 here.
                    static_cast<unsigned long>(handle->num_tokens) >=
                        (group->env.ht_combine_dynamic_claim_min_tokens.is_set
                             ? group->env.ht_combine_dynamic_claim_min_tokens.value.ul
                             : 512UL),
                    nccl_ep_env_flag_on(group->env.nucs),
                    handle->layout == NCCL_EP_LAYOUT_FLAT,
                    em_drop ? group->ht_buffers.ipc_combine_prob_offset - group->ht_buffers.ipc_combine_token_offset
                            : 0,
                    group->combine_push_store,
                    group->force_combine_push_ring,
                    &group->last_combine_push_launch,
                    done,
                    // The push of a row's first chunk counts the call and stamps its rows.
                    em_drop && chunk_begin == 0 ? group->ht_buffers.combine_push_call : nullptr,
                    signal_args.ready == nullptr && ht_backward_pdl(group, handle, pass_direction),
                    comb_peer_gate_push ? group->ht_buffers.comb_gate_inbox : nullptr,
                    comb_peer_gate_push ? group->ht_buffers.comb_gate_count : nullptr,
                    comb_peer_gate_push ? group->comb_peer_gate_timeout_ns : 0);
            };
            const auto reduce = [&](int col_begin_int4, int col_end_int4, unsigned int shuffle_sms, bool gather_weights,
                                    uint32_t* done) {
                return nccl_ep::ht::launch_combine_reduce_stage(
                    combined_x->data,
                    staging,
                    self_topk_idx,
                    handle->num_topk,
                    group->num_local_experts,
                    group->lsa_team_size * group->num_local_experts,
                    num_combined_tokens,
                    team_size,
                    row_bytes,
                    static_cast<int>(group->device_sm_count),
                    shuffle_sms,
                    stream,
                    x->datatype,
                    mxfp8_combine ? NCCL_EP_COMB_QUANT_MXFP8 : NCCL_EP_COMB_QUANT_NONE,
                    backward_combine && gather_weights ? static_cast<float*>(combined_topk_weights->data) : nullptr,
                    backward_combine ? handle->num_topk : 0,
                    backward_combine,
                    retained_slots,
                    handle->layout == NCCL_EP_LAYOUT_FLAT,
                    col_begin_int4,
                    col_end_int4,
                    done,
                    em_drop ? group->ht_buffers.combine_push_call : nullptr);
            };
            const int row_int4 = row_bytes / 16;
            // Push combine is a comm kernel (NVLink push), so it uses the combine SM budget.
            const int comb_sms = static_cast<int>(ht_combine_num_sms(group, handle->layout, pass_direction));
            // Split, only with NCCL_EP_HT_COMBINE_PUSH_LAST_CHUNK_SMS set: the push of the last chunk and the reduce of
            // the other chunks run together once the push of the other chunks has passed its LSA tail barrier; the
            // reduce of the last chunk then waits on push_done. A split runs one more LSA barrier, so group creation
            // requires it to take effect on every rank or on none.
            const bool split = push_done != nullptr && signal_args.num_chunks > 1 && group->ht_push_last_chunk_sms != 0;
            int last_col_int4 = 0;
            // The last chunk's reduce grid; see NCCL_EP_HT_COMBINE_REDUCE_LAST_CHUNK_SMS.
            const unsigned int last_reduce_sms =
                split && group->ht_reduce_last_chunk_sms != 0 ? group->ht_reduce_last_chunk_sms : group->shuffle_sms;
            if (split) {
                const int last = signal_args.num_chunks - 1;
                const int last_push_sms = static_cast<int>(group->ht_push_last_chunk_sms);
                uint32_t* const head_done = push_done + nccl_ep::kCombineHeadDoneWord;
                last_col_int4 = signal_args.chunk_int4 * last;
                NCCLCHECK(push(0, last, comb_sms, head_done));
                // The head reduce waits on head_done, which the first push adds to once its LSA tail barrier has seen
                // every peer's head columns land in staging.
                ncclResult_t head_status = push(last, signal_args.num_chunks, last_push_sms, push_done);
                if (head_status == ncclSuccess) {
                    head_status = reduce(0, last_col_int4, group->shuffle_sms, true, head_done);
                }
                if (head_status != ncclSuccess) {
                    group->ht_buffers.combine_push_done_stale = true;
                    (void)publish_gate();
                }
                NCCLCHECK(head_status);
            } else {
                NCCLCHECK(push(0, signal_args.num_chunks, comb_sms, push_done));
            }
            const ncclResult_t reduce_status = reduce(last_col_int4, row_int4, last_reduce_sms, !split, push_done);
            if (push_done != nullptr && reduce_status != ncclSuccess) {
                group->ht_buffers.combine_push_done_stale = true;
            }
            NCCLCHECK(publish_gate());
            NCCLCHECK(reduce_status);
        } else {
            if (em_permute_combine) {
                // MXFP8: app provides BF16; local_permute_reduce accumulates and quantizes to
                // packed [FP8 H | E8M0 H/32] (same layout as the RDMA wire) in expert_input,
                // and the combine kernel dequantizes in the RED warp.
                // NONE: output row matches the caller's dtype (bf16/fp16/fp32).
                // Bytes of the row the reduce kernel reads. What it writes is the recipe's
                // packed width, derived in the adapter where the device geometry lives.
                const int input_row_bytes = hidden * static_cast<int>(ncclTypeSize(x->datatype));
                if (input_row_bytes <= 0 || (input_row_bytes % 16) != 0) {
                    return ncclInvalidArgument;
                }
                // Count mode reads the per-handle flat2em built by the dispatch permute, same
                // as the scan path.
                NCCLCHECK(nccl_ep::ht::launch_combine_reduce(
                    group->ht_buffers.expert_input_token,
                    x->data,
                    handle->ht.flat2em_slot_map,
                    handle->ht.num_tokens_for_experts,
                    em_permute_bwd_weights ? static_cast<const float*>(topk_weights->data) : nullptr,
                    em_permute_bwd_weights ? group->ht_buffers.count_scratch.recv_topk_weights_flat : nullptr,
                    handle->num_topk,
                    hidden,
                    input_row_bytes,
                    num_tokens,  // caller EM buffer rows: slot backstop in the kernel
                    static_cast<int>(group->device_sm_count),
                    group->shuffle_sms,
                    stream,
                    x->datatype,
                    mxfp8_combine ? NCCL_EP_COMB_QUANT_MXFP8 : NCCL_EP_COMB_QUANT_NONE));
            } else if (!combine_x_uses_external_window) {
                // Clamp to staging capacity (nvlink_dup/local_dup EM only).
                const size_t clamped_tokens =
                    std::min<size_t>(static_cast<size_t>(num_tokens), group->ht_buffers.token_staging_slots);
                size_t token_copy_size = clamped_tokens * hidden * ncclTypeSize(x->datatype);
                CUDA_CHECK(cudaMemcpyAsync(
                    group->ht_buffers.expert_input_token,
                    x->data,
                    token_copy_size,
                    cudaMemcpyDeviceToDevice,
                    stream));
                // No scale copy: MXFP8 is rejected above unless em_permute_combine, and its
                // E8M0 scales ride in the packed token row, not a separate buffer.
            }

            /* ===== Convert sparse topk_weights to wire prob rows for backward combine ===== */
            if (backward_combine) {
                int experts_per_lsa_team = group->num_local_experts * group->lsa_team_size;
                // Group staging can exceed FLAT's handle-owned maps; clamp both scatter paths
                // to the layout's capacity, matching FWD decoding and scratch allocation.
                const size_t prob_staging_rows = em_staging_indexed_by_em_slot(group, handle->layout)
                    ? group->ht_buffers.token_staging_slots : ht_max_flat_recv_tokens(group);
                const int conv_rows = em_permute_combine
                    ? static_cast<int>(prob_staging_rows)
                    : static_cast<int>(std::min<size_t>(
                          static_cast<size_t>(num_tokens), prob_staging_rows));
                const int in_prob_row_floats =
                    (prob_wire == HtProbWire::kCompact) ? wire_prob_floats : experts_per_lsa_team;
                size_t wire_prob_size = static_cast<size_t>(conv_rows) * in_prob_row_floats * sizeof(float);

                // Zero-initialize the wire prob buffer before scattering
                CUDA_CHECK(cudaMemsetAsync(
                    group->ht_buffers.combine_expert_input_prob_buffer_ptrs[group->lsa_rank],
                    0,
                    wire_prob_size,
                    stream));

                // Scatter sparse weights into dense prob [num_recv, experts_per_lsa_team].
                // em-permute uses FLAT inputs (gathered above for EM, or passed
                // through for FLAT) keyed by the FLAT main LERM; nvlink_dup/local_dup EM keeps
                // the 1D EM input keyed by the EM-shape LERM scratch.
                const bool use_flat_inputs = em_permute_combine;
                const float* prob_input = (use_flat_inputs && expert_major_in) ?
                                              group->ht_buffers.count_scratch.recv_topk_weights_flat :
                                              static_cast<const float*>(topk_weights->data);
                const int prob_stride = use_flat_inputs ? num_topk : input_topk_stride;
                const bool* lerm_for_combine = handle->ht.local_expert_routing_map;
                const bool lerm_bitmap = dispatch_push_count_active(group, handle);
                // FWD inline decoding saved this handle's original source top-k
                // positions. The gradient row uses that same order on all ranks.
                if (prob_wire == HtProbWire::kCompact) {
                    assert(
                        handle->ht.wire_prob_pos != nullptr &&
                        "HT compact prob: handle position map is missing");
                    nccl_ep::ht::combine_prob_input_to_compact(
                        prob_input,
                        handle->ht.wire_prob_pos,
                        group->ht_buffers.combine_expert_input_prob_buffer_ptrs[group->lsa_rank],
                        conv_rows,
                        prob_stride,
                        handle->num_topk,
                        wire_prob_floats,
                        stream);
                } else {
                    nccl_ep::ht::sparse_to_dense_prob_combine(
                        prob_input,
                        lerm_for_combine,
                        group->ht_buffers.combine_expert_input_prob_buffer_ptrs[group->lsa_rank],
                        conv_rows,
                        prob_stride,
                        group->num_local_experts, // experts_per_rank
                        experts_per_lsa_team,
                        group->lsa_rank,
                        lerm_bitmap,
                        stream);
                }
            }

            // Dense output still needs a gather from expert-indexed staging.
            // Compact combine writes all K caller columns directly, including
            // zero-contribution columns, so it needs neither staging nor a clear.
            if (backward_combine && prob_wire == HtProbWire::kDense) {
                const size_t out_row_floats = static_cast<size_t>(group->config.num_experts);
                size_t prob_buffer_size =
                    static_cast<size_t>(num_combined_tokens) * out_row_floats * sizeof(float);
                CUDA_CHECK(cudaMemsetAsync(prob_buffer, 0, prob_buffer_size, stream));
            }

            /* ===== Build CombineParams ===== */
            // CombineParams encapsulates all buffers and metadata needed by HT combine kernel:
            //   - IPC input buffers: expert_input_token_ptrs, expert_input_prob_ptrs (per-rank pointers)
            //   - Output buffers: attn_output_token, attn_output_prob (user-provided)
            //   - RDMA buffers: combine_gin_RED_*, combine_gin_G2S_* (for multi-LSA-team)
            //   - Metadata: sparse_to_dense_map, rdma_to_attn_map, attn_to_rdma_map, local_expert_routing_map
            //   - Sync flags: expected_*_flag_val, lsa_S2G_flags
            nccl_ep::ht::CombineParams params;
            params.hidden_dim = hidden;
            params.experts_per_rank = group->num_local_experts;
            params.lsa_team_size = group->lsa_team_size;
            // Use HOST pointer arrays - these get copied into the kernel param struct for fast __grid_constant__ access
            std::vector<uint16_t*> combine_input_token_ptrs;
            // em-permute combine always reads the FLAT staging, not the caller tensor.
            if (combine_x_uses_external_window && !em_permute_combine) {
                NCCLCHECK(buildIntranodePtrArray<uint16_t>(group, x, combine_input_token_ptrs));
                params.expert_input_token_ptrs = combine_input_token_ptrs.data();
            } else {
                params.expert_input_token_ptrs = group->ht_buffers.combine_expert_input_token_buffer_ptrs;
            }
            params.expert_input_prob_ptrs =
                backward_combine ? group->ht_buffers.combine_expert_input_prob_buffer_ptrs : nullptr;
            params.combine_recipe = mxfp8_combine ? NCCL_EP_COMB_QUANT_MXFP8 : NCCL_EP_COMB_QUANT_NONE;
            params.attn_output_token = combined_x->data;
            params.attn_output_prob = backward_combine
                ? (prob_wire == HtProbWire::kCompact ? static_cast<float*>(combined_topk_weights->data) : prob_buffer)
                : nullptr;
            params.output_prob_floats = backward_combine ? num_topk : 0;
            params.combine_gin_RED_tokens = is_lsa_only ? nullptr : group->ht_buffers.combine_gin_RED_tokens;
            params.combine_gin_RED_prob =
                (!is_lsa_only && backward_combine) ? group->ht_buffers.combine_gin_RED_prob : nullptr;
            params.combine_gin_G2S_tokens =
                is_lsa_only ? nullptr : group->ht_buffers.combine_gin_G2S_tokens;
            params.combine_gin_G2S_prob =
                (!is_lsa_only && backward_combine) ? group->ht_buffers.combine_gin_G2S_prob : nullptr;
            // Unified s2d: FLAT-shape for FLAT layout and EM em-permute mode;
            // EM-shape (packed rank/slot) only for EM kNvlinkDup / kLocalDup modes.
            params.sparse_to_dense_map = handle->ht.sparse_to_dense_map;
            const bool expert_major = (handle->layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
            params.s2d_inner_dim = (expert_major && !em_permute_combine) ? handle->num_topk : group->lsa_team_size;
            params.layout = em_permute_combine ? NCCL_EP_LAYOUT_RANK_MAJOR : handle->layout;
            assert(
                (params.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) ? (params.s2d_inner_dim == handle->num_topk) :
                                                                 (params.s2d_inner_dim == group->lsa_team_size));
            params.rdma_to_attn_map = handle->ht.rdma_to_attn_map;
            params.rdma_to_attn_map_wo_drop = handle->ht.rdma_to_attn_map_wo_drop;
            params.attn_to_rdma_map = handle->ht.attn_to_rdma_map;
            params.local_expert_routing_map = handle->ht.local_expert_routing_map;
            // Always pass a valid device pointer — see dispatch path comment.
            // Shared ids mean a shared round: both phases advance and wait on one counter, so a
            // phase waits for whichever phase ran last on the peer, not just its own kind.
            params.expected_gin_flag_val = group->gin_config.share_data_signals
                                               ? group->ht_buffers.dispatch_expected_gin_flag_val
                                               : group->ht_buffers.combine_expected_gin_flag_val;
            params.gin_G2S_flags =
                is_lsa_only ? nullptr : group->ht_buffers.combine_gin_G2S_flags;
            params.expected_lsa_flag_val = group->ht_buffers.combine_expected_lsa_flag_val;
            params.combine_grid_barrier_counter = group->ht_buffers.combine_grid_barrier_counter;
            params.lsa_S2G_flags = group->ht_buffers.combine_lsa_S2G_flags;
            params.guard_enabled = !nccl_ep_env_flag_on(group->env.disable_guard);
            params.unordered_share_signals_across_lsa_teams = group->gin_config.share_signals_across_lsa_teams;
            params.combine_barrier_offset = ht_dispatch_sms_capacity(group);
            const ncclWindow_t combine_token_window =
                !combine_x_uses_external_window ? x->win_hdl : group->gin_config.nccl_window;
            // The unordered kernel always sends the packed slots it staged in the group buffer.
            const bool combine_packed_slots =
                nccl_ep::ht::ht_select_kernel_impl(&group->env) == nccl_ep::ht::HtKernelImpl::kUnordered;
            const size_t combine_token_offset =
                is_lsa_only ? 0 :
                (!combine_x_uses_external_window && !combine_packed_slots) ? static_cast<size_t>(x->win_offset) :
                                                                             group->gin_config.combine_red_token_offset;
            // Pass device communicators and windows
            // Always pass the devComm (single-LSA-team too): the HT LSA sync-guard now uses the
            // NCCL LSA barrier (needs comm.lsaBarrier). RDMA paths stay if-constexpr-gated.
            params.dcomm = group->gin_config.d_dcomm;
            params.nccl_token_window = combine_token_window;
            params.nccl_prob_window = !backward_combine ? ncclWindow_t{} : group->gin_config.nccl_window;
            params.nccl_internal_window = group->gin_config.nccl_window;
            params.num_ctx_per_comm = is_lsa_only ? 0 : group->gin_config.num_ctx_per_comm;
            params.gin_base_ptr = is_lsa_only ? nullptr : group->gin_config.gin_base_ptr;
            params.signals_base = group->gin_config.signals_base;
            params.combine_signal_offset = group->gin_config.combine_signal_offset;
            // Use offsets relative to gin_base_ptr
            params.mr_info = {
                .combine_red_token_offset = combine_token_offset,
                .combine_g2s_token_offset =
                    is_lsa_only ? 0 : group->gin_config.combine_g2s_token_offset,
                .combine_red_prob_offset = is_lsa_only ? 0 : group->gin_config.combine_red_prob_offset,
                .combine_g2s_prob_offset =
                    is_lsa_only ? 0 : group->gin_config.combine_g2s_prob_offset,
                .guard_offset = is_lsa_only ? 0 : group->gin_config.combine_guard_offset,
            };
            params.local_rank = group->lsa_rank;
            params.lsa_team = group->rdma_rank;
            params.tokens_per_lsa = group->config.max_dispatch_tokens_per_rank;
            params.num_real_tokens = num_combined_tokens;
            params.num_recv_tokens = num_tokens;
            params.combine_local_reduce_enabled = em_local_dup_active(group, handle->layout);
            params.compact_prob = (prob_wire == HtProbWire::kCompact);
            params.wire_prob_floats = wire_prob_floats;

            // Pre-sum secondary em_slots into primaries before combine reads them.
            if (params.combine_local_reduce_enabled) {
                assert(
                    handle->ht.emuf_group_buf != nullptr && handle->ht.emuf_group_count != nullptr &&
                    "unfused combine requires emuf dup-group buf from dispatch scan");
                nccl_ep::ht::call_local_reduce(
                    /*expert_input_token=*/
                    params.expert_input_token_ptrs[group->lsa_rank],
                    /*expert_input_prob=*/
                    backward_combine ? params.expert_input_prob_ptrs[group->lsa_rank] : nullptr,
                    handle->ht.emuf_group_buf,
                    handle->ht.emuf_group_count,
                    handle->ht.emuf_group_stride,
                    params.hidden_dim,
                    params.experts_per_rank,
                    params.lsa_team_size,
                    /*prob_dim=*/
                    (prob_wire == HtProbWire::kCompact) ? wire_prob_floats
                                                        : params.experts_per_rank * params.lsa_team_size,
                    backward_combine,
                    static_cast<int>(group->shuffle_sms),
                    stream,
                    x->datatype);
            }

            /* ===== Call combine kernel ===== */
            // MXFP8: kTokenDtype drives the BF16 output path; the FP8 wire format is
            // driven by params.combine_recipe, not x->datatype.
            params.token_dtype = mxfp8_combine ? ncclBfloat16 : x->datatype;
            NCCLCHECK(
                nccl_ep::ht::call_combine(
                    params,
                    group->ht_aligned_max_tokens, // chunk-aligned stride
                    ht_combine_chunk(group, handle->layout), // tokens per combine chunk
                    group->ht_unordered_combine_tokens_per_batch, // tokens per gin.put
                    group->rdma_team_size, // num_lsa_teams (RDMA domain size)
                    backward_combine, // backward mode flag
                    static_cast<int>(ht_combine_num_sms(group, handle->layout, pass_direction)),
                    group->max_dynamic_smem,
                    &group->env,
                    stream));
        } // end pull/push combine branch

        // Compact and pull-push combine write caller weights directly. Dense
        // fallback gathers the selected expert columns from its staging row.
        if (backward_combine && !comb_push && prob_wire == HtProbWire::kDense) {
            assert(handle->ht.topk_idx != nullptr &&
                   "HT BWD combine: ht.topk_idx missing (ncclEpUpdateHandle not called?)");
            nccl_ep::ht::dense_to_sparse_prob_combine(
                prob_buffer,
                static_cast<const int32_t*>(handle->ht.topk_idx),
                static_cast<float*>(combined_topk_weights->data),
                num_combined_tokens, num_topk, group->config.num_experts, stream);
        }

        handle->cached_mode = true;
    }

    return ncclSuccess;
}

ncclResult_t ncclEpComplete(ncclEpHandle_t handle, const ncclEpCompleteConfig_t* config, cudaStream_t stream) {
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_COMPLETE_CONFIG);
    }
    if (handle->group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        if (handle->ll.continue_fn) {
                NCCLCHECK(handle->ll.continue_fn(LOW_LATENCY_RECV_PHASE));
            handle->ll.continue_fn = nullptr;
        }
    } else if (handle->group->config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        // HT mode - no continue needed (synchronous)
    }
    return ncclSuccess;
}

ncclResult_t ncclEpMaskQuery(ncclEpGroup_t ep_group, int* mask_status, cudaStream_t stream) {
    EP_HOST_ASSERT(ep_group != nullptr);
    if (!ep_group->config.enable_mask) {
        return ncclInvalidUsage;
    }
    EP_HOST_ASSERT(ep_group->mask_buffer != nullptr && "ncclEpMaskQuery: enable_mask must be true");
    EP_HOST_ASSERT(mask_status != nullptr);
    CUDA_CHECK(cudaMemcpyAsync(
        mask_status,
        ep_group->mask_buffer,
        ep_group->nMaxRanks * sizeof(int),
        cudaMemcpyDeviceToDevice,
        stream));
    return ncclSuccess;
}

ncclResult_t ncclEpMaskUpdate(ncclEpGroup_t ep_group, const int* mask, cudaStream_t stream) {
    EP_HOST_ASSERT(ep_group != nullptr);
    if (!ep_group->config.enable_mask) {
        return ncclInvalidUsage;
    }
    NCCLCHECK(deviceRecoveryStatus(ep_group->device_recovery));
    EP_HOST_ASSERT(ep_group->mask_buffer != nullptr && "ncclEpMaskUpdate: enable_mask must be true");
    EP_HOST_ASSERT(mask != nullptr);
    // Slots past the comm have no rank to send to.
    for (int r = ep_group->nRanks; r < ep_group->nMaxRanks; ++r) {
        if (mask[r] != 0) {
            fprintf(stderr, "ncclEpMaskUpdate: slot %d is beyond the comm's %d ranks and must stay masked\n", r,
                    ep_group->nRanks);
            return ncclInvalidArgument;
        }
    }
    CUDA_CHECK(
        cudaMemcpyAsync(ep_group->mask_buffer, mask, ep_group->nMaxRanks * sizeof(int), cudaMemcpyHostToDevice, stream));
    return ncclSuccess;
}

static ncclResult_t cleanHostLlMaskState(ncclEpGroup_t ep_group, cudaStream_t stream) {
    EP_HOST_ASSERT(ep_group->mask_buffer != nullptr && "ncclEpMaskClean: enable_mask must be true");
    EP_HOST_ASSERT(ep_group->config.algorithm == NCCL_EP_ALGO_LOW_LATENCY);
    EP_HOST_ASSERT(
        ep_group->rdma_buffer != nullptr &&
        "ncclEpMaskClean: rdma_buffer not yet allocated; create at least one LL handle first");
    EP_HOST_ASSERT(ep_group->sync_buffer != nullptr && ep_group->sync_window != nullptr);

    // Reset internal RDMA recv-count/flag counters for both double-buffer slots
    // via a GPU kernel that includes a cross-rank barrier, then clear the mask.
    // Query the layout to read the clean_meta_offset values.
    nccl_ep::LowLatencyLayout layout(
        ep_group->config.max_dispatch_tokens_per_rank,
        ep_group->config.max_token_bytes,
        ep_group->nMaxRanks,
        ep_group->config.num_experts,
        MAX_NUM_TOPK,
        NCCL_EP_LAYOUT_RANK_MAJOR,
        ep_group->num_attn_ranks,
        NCCL_EP_LAYOUT_RANK_MAJOR);
    char* rdma_base = static_cast<char*>(ep_group->rdma_buffer);
    const auto clean_0 = layout.buffer.clean_meta_offset();
    const auto clean_1 = std::pair{clean_0.first + layout.signal_slot_stride, clean_0.second};
    int* clean_0_ptr = reinterpret_cast<int*>(rdma_base + clean_0.first);
    int* clean_1_ptr = reinterpret_cast<int*>(rdma_base + clean_1.first);

    nccl_ep::ll::CleanLowLatencyBufferParams clean_params{};
    clean_params.clean_0 = clean_0_ptr;
    clean_params.num_clean_int_0 = clean_0.second;
    clean_params.clean_1 = clean_1_ptr;
    clean_params.num_clean_int_1 = clean_1.second;
    clean_params.rankMask = ep_group->mask_buffer;
    clean_params.syncBuffer = static_cast<int*>(ep_group->sync_buffer);
    clean_params.syncWindow = ep_group->sync_window;
    clean_params.devComm = ep_group->nccl_dev_comm;
    clean_params.barrierSignalBase = ep_group->clean_barrier_signal_base;
    clean_params.timeoutCycles = ep_group->timeout_cycles;
    clean_params.deviceSm = ep_group->device_sm;

    // Lamport combine: the clean kernel re-poisons both landing segments (byte lamport::kSentinelByte), zeroes the round
    // words and restarts the round counter in its zero step, between its two mask-aware barriers: a rank that never
    // arrives is skipped after the timeout, like for the cleaning itself, and the post-clean barrier orders the poison
    // against every unmasked rank's next combine. (A communicator-wide barrier here would hang the survivors when a
    // masked rank never arrives, which is the situation this function recovers from.) The region is the group's, not
    // derived from the layout above, which is only used for the clean offsets.
    if (ep_group->ll_lamport_region.valid()) {
        const nccl_ep::LamportRegion& region = ep_group->ll_lamport_region;
        clean_params.lamport = nccl_ep::LamportReset(rdma_base, region, ep_group->ll_lamport_state);
    }

    NCCLCHECK(nccl_ep::ll::call_clean_low_latency_buffer(
        clean_params, stream, nccl_ep_env_flag_on(ep_group->env.nucs)));

    // Reset every rank of comm to active (1 = active).
    // Sync the stream before returning so all_active outlives the async copy.
    std::vector<int> all_active(ep_group->nMaxRanks, 0);
    std::fill_n(all_active.begin(), ep_group->nRanks, 1);
    CUDA_CHECK(cudaMemcpyAsync(
        ep_group->mask_buffer,
        all_active.data(),
        ep_group->nMaxRanks * sizeof(int),
        cudaMemcpyHostToDevice,
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    return ncclSuccess;
}

ncclResult_t ncclEpGroupPrepareResize(
    ncclEpGroup_t ep_group, ncclComm_t new_comm, const ncclEpGroupPrepareResizeConfig_t* config) {
    if (ep_group == nullptr || new_comm == nullptr) return ncclInvalidArgument;
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_GROUP_PREPARE_RESIZE_CONFIG);
    }
    if (ep_group->config.elasticity_mode != NCCL_EP_ELASTICITY_ON) {
        fprintf(stderr, "ncclEpGroupPrepareResize: requires elasticity_mode = NCCL_EP_ELASTICITY_ON\n");
        return ncclInvalidUsage;
    }
    if (ep_group->ll_left) {
        fprintf(stderr, "ncclEpGroupPrepareResize: group is retired\n");
        return ncclInvalidUsage;
    }
    if (ep_group->ll_staged.comm != nullptr) {
        fprintf(stderr, "ncclEpGroupPrepareResize: a membership is already staged\n");
        return ncclInvalidUsage;
    }
    if (new_comm == ep_group->comm) {
        fprintf(stderr, "ncclEpGroupPrepareResize: new_comm is the group's current comm\n");
        return ncclInvalidUsage;
    }

    // Device handles, buffers and layouts are fixed at create, so new_comm must fit them.
    int n_ranks = 0;
    int rank = -1;
    int cuda_device = -1;
    NCCLCHECK(ncclCommCount(new_comm, &n_ranks));
    NCCLCHECK(ncclCommUserRank(new_comm, &rank));
    NCCLCHECK(ncclCommCuDevice(new_comm, &cuda_device));
    const char* broken = nullptr;
    if (n_ranks <= 0 || n_ranks > ep_group->nMaxRanks) {
        broken = "has more than max_num_ranks ranks";
    } else if (rank != ep_group->rank) {
        broken = "changes this rank's comm rank; staying ranks must keep the rank they have in the current comm";
    } else if (cuda_device != ep_group->cuda_device_id) {
        broken = "uses a different CUDA device than the group";
    }
    if (broken != nullptr) {
        fprintf(stderr, "ncclEpGroupPrepareResize: new_comm %s\n", broken);
        return ncclInvalidUsage;
    }

    return ll_bind_comm(ep_group, new_comm, &ep_group->ll_staged, false);
}

// Synchronizes stream, then runs a device barrier over the group's current comm. Collective over that comm.
// Returns ncclTimeout if a rank did not reach it within the group's timeout.
static ncclResult_t ll_comm_barrier(ncclEpGroup_t ep_group, cudaStream_t stream, const char* caller) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    *ep_group->comm_barrier_timed_out = 0;
    const nccl_ep::ll::comm_barrier_kernel_args_t args{
        ep_group->nccl_dev_comm, ep_group->lsa_team_size < ep_group->nRanks, ep_group->timeout_cycles,
        ep_group->comm_barrier_timed_out};
    NCCLCHECK(nccl_ep::ll::call_comm_barrier(args, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (*ep_group->comm_barrier_timed_out) {
        fprintf(stderr, "NCCL EP WARN %s: rank %d timed out in the device barrier over a comm of %d ranks\n", caller,
                ep_group->rank, ep_group->nRanks);
        return ncclTimeout;
    }
    return ncclSuccess;
}

ncclResult_t ncclEpGroupLeave(ncclEpGroup_t ep_group, const ncclEpGroupLeaveConfig_t* config, cudaStream_t stream) {
    if (ep_group == nullptr) return ncclInvalidArgument;
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_GROUP_LEAVE_CONFIG);
    }
    if (ep_group->config.elasticity_mode != NCCL_EP_ELASTICITY_ON) {
        fprintf(stderr, "ncclEpGroupLeave: requires elasticity_mode = NCCL_EP_ELASTICITY_ON\n");
        return ncclInvalidUsage;
    }
    if (ep_group->ll_left) {
        fprintf(stderr, "ncclEpGroupLeave: group is retired\n");
        return ncclInvalidUsage;
    }

    // Leaves even if the barrier fails: a destroy that did not skip its barrier would wait for ranks that went on.
    const ncclResult_t barrier = ll_comm_barrier(ep_group, stream, __func__);
    ep_group->ll_left = true;
    return barrier;
}

ncclResult_t ncclEpGroupFinishResize(
    ncclEpGroup_t ep_group, const ncclEpGroupFinishResizeConfig_t* config, cudaStream_t stream) {
    if (ep_group == nullptr) return ncclInvalidArgument;
    if (config != nullptr) {
        EP_VALIDATE_STRUCT(config, NCCL_EP_GROUP_FINISH_RESIZE_CONFIG);
    }
    if (ep_group->config.elasticity_mode != NCCL_EP_ELASTICITY_ON) {
        fprintf(stderr, "ncclEpGroupFinishResize: requires elasticity_mode = NCCL_EP_ELASTICITY_ON\n");
        return ncclInvalidUsage;
    }
    if (ep_group->ll_left) {
        fprintf(stderr, "ncclEpGroupFinishResize: group is retired\n");
        return ncclInvalidUsage;
    }

    // Only staying ranks have an old comm: joiners' current comm is already the new one.
    if (ep_group->ll_staged.comm != nullptr) {
        const ncclResult_t barrier = ll_comm_barrier(ep_group, stream, __func__);
        if (barrier != ncclSuccess) {
            ep_group->ll_left = true;
            return barrier;
        }
    }

    // The old comm's binding, released once the staged one is installed. ncclCommDestroy
    // frees leftover windows but not a devComm's GIN contexts, so they must go through
    // ncclDevCommDestroy here.
    LlCommBinding retired;
    if (ep_group->ll_staged.comm != nullptr) {
        retired.comm = ep_group->comm;
        retired.dev_comm_host = ep_group->ll_dev_comm_host[ep_group->ll_dev_comm_active];
        if (ep_group->nccl_wins != nullptr) {
            CUDA_CHECK(
                cudaMemcpy(&retired.rdma_win, ep_group->nccl_wins, sizeof(ncclWindow_t), cudaMemcpyDeviceToHost));
        }
        if (ep_group->sync_window != nullptr) {
            CUDA_CHECK(
                cudaMemcpy(&retired.sync_win, ep_group->sync_window, sizeof(ncclWindow_t), cudaMemcpyDeviceToHost));
        }

        const ncclComm_t staged_comm = ep_group->ll_staged.comm;
        NCCLCHECK(ll_install_binding(ep_group, &ep_group->ll_staged, stream));
        ep_group->comm = staged_comm;
        NCCLCHECK(ncclCommCount(staged_comm, &ep_group->nRanks));
        const ncclTeam lsa_team = ncclTeamLsa(staged_comm);
        ep_group->lsa_team_size = lsa_team.nRanks;
        ep_group->lsa_rank = lsa_team.rank;
    }

    // The signal cells carry epoch tags and the epoch restarts here: zero both banks, so no cell of an
    // earlier run of the epoch counter reads as arrived.
    nccl_ep::LowLatencyLayout layout(
        ep_group->config.max_dispatch_tokens_per_rank,
        ep_group->config.max_token_bytes,
        ep_group->nMaxRanks,
        ep_group->config.num_experts,
        MAX_NUM_TOPK,
        NCCL_EP_LAYOUT_RANK_MAJOR,
        ep_group->num_attn_ranks,
        NCCL_EP_LAYOUT_RANK_MAJOR);
    const auto clean_0 = layout.buffer.clean_meta_offset();
    for (size_t bank = 0; bank < 2; ++bank) {
        CUDA_CHECK(cudaMemsetAsync(
            static_cast<char*>(ep_group->rdma_buffer) + clean_0.first + bank * layout.signal_slot_stride,
            0,
            layout.buffer.signaling_reset_bytes,
            stream));
    }
    CUDA_CHECK(cudaMemsetAsync(ep_group->ll_epoch_state, 0, sizeof(nccl_ep::LowLatencyEpochState), stream));
    CUDA_CHECK(cudaMemsetAsync(ep_group->sync_buffer, 0, ep_group->sync_buffer_bytes, stream));
    const size_t counter_bytes =
        (static_cast<size_t>(2) * ep_group->nMaxRanks + ep_group->config.num_experts + NCCL_EP_COMBINE_SYNC_COUNT) *
        sizeof(int);
    CUDA_CHECK(cudaMemsetAsync(ep_group->ws_dispatch_rankSentCnt, 0, counter_bytes, stream));
    // The flat placement words are stamped with the dispatch epoch, which restarts here.
    CUDA_CHECK(cudaMemsetAsync(
        ep_group->ws_dispatch_flat,
        0,
        static_cast<size_t>(ll::ll_flat_state_ints(ep_group->nMaxRanks)) * sizeof(int),
        stream));
    // Lamport keeps its own round counter, which both sides of a transfer index by, so every rank of the new comm
    // restarts it with the round words and poison, as a new group does (ll_lamport_poison).
    if (ep_group->ll_lamport_region.valid()) {
        const nccl_ep::LamportRegion& region = ep_group->ll_lamport_region;
        char* const base = static_cast<char*>(ep_group->rdma_buffer);
        CUDA_CHECK(cudaMemsetAsync(
            base + region.recv_offset, nccl_ep::lamport::kSentinelByte, 2 * region.segment_stride, stream));
        CUDA_CHECK(cudaMemsetAsync(base + region.round_offset, 0, region.recv_offset - region.round_offset, stream));
        CUDA_CHECK(cudaMemsetAsync(ep_group->ll_lamport_state, 0, sizeof(nccl_ep::LamportEpochState), stream));
    }

    std::vector<int> all_active(ep_group->nMaxRanks, 0);
    std::fill_n(all_active.begin(), ep_group->nRanks, 1);
    CUDA_CHECK(cudaMemcpyAsync(
        ep_group->mask_buffer,
        all_active.data(),
        ep_group->nMaxRanks * sizeof(int),
        cudaMemcpyHostToDevice,
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const ncclResult_t released = ll_release_binding(&retired);
    if (released != ncclSuccess) {
        fprintf(stderr,
                "NCCL EP WARN ncclEpGroupFinishResize: releasing the previous comm's devComm and windows "
                "failed: %s\n",
                ncclGetErrorString(released));
    }
    const ncclResult_t barrier = ll_comm_barrier(ep_group, stream, __func__);
    if (barrier != ncclSuccess) {
        ep_group->ll_left = true;
        return barrier;
    }
    return ncclSuccess;
}

static bool hasTerminalDeviceError(ncclEpGroup_t group) {
    for (auto* record = group->prepared_device_handles; record != nullptr; record = record->group_next) {
        if (record->published && __atomic_load_n(record->error_host, __ATOMIC_ACQUIRE) == dev::ll::kStoreDeviceError) {
            return true;
        }
    }
    return false;
}

static ncclResult_t recoverDeviceWaves(ncclEpGroup_t group, cudaStream_t stream) {
    auto& recovery = group->device_recovery;
    if (recovery.phase == DeviceRecoveryPhase::Failed) {
        return recovery.terminal_error;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    if (capture != cudaStreamCaptureStatusNone || recovery.generation == UINT64_MAX) {
        return ncclInvalidUsage;
    }
    const dev::ll::RecoveryBarrier barrier{group->nccl_dev_comm, group->ll_window, group->rank, group->nRanks,
                                           group->ll_gin_context_count, group->timeout_cycles};
    auto* status = reinterpret_cast<int*>(group->dev_prepare_vote);
    const auto check = [&](ncclResult_t result) {
        if (result != ncclSuccess && result != ncclInProgress) {
            recovery.terminal_error = result;
            recovery.phase = DeviceRecoveryPhase::Failed;
        }
        return result;
    };
    const auto wait = [&](size_t offset) {
        const auto result = dev::ll::waitRecovery(barrier, offset, recovery.generation, status, stream);
        if (result != ncclInProgress) {
            return check(result);
        }
        // A failed communicator cannot deliver the remaining peer signals.
        ncclResult_t async_error = ncclSuccess;
        const auto query = ncclCommGetAsyncError(group->comm, &async_error);
        if (query != ncclSuccess) {
            return check(query);
        }
        return check(async_error == ncclSuccess ? ncclInProgress : async_error);
    };
    if (recovery.phase == DeviceRecoveryPhase::Idle) {
        // The caller has completed local EP work before entering recovery.
        if (hasTerminalDeviceError(group)) {
            return check(ncclUnhandledCudaError);
        }
        NCCLCHECK(check(dev::ll::publishRecovery(barrier, recovery.offset, recovery.generation, stream)));
        recovery.phase = DeviceRecoveryPhase::WaitForFences;
    }
    if (recovery.phase == DeviceRecoveryPhase::WaitForFences) {
        NCCLCHECK(wait(recovery.offset));
        recovery.phase = DeviceRecoveryPhase::Reset;
    }
    if (recovery.phase == DeviceRecoveryPhase::Reset) {
        for (auto* record = group->prepared_device_handles; record != nullptr; record = record->group_next) {
            if (record->published) {
                NCCLCHECK(check(resetStoreWaveState(*record, stream)));
            }
        }
        if (group->config.enable_mask) {
            // The host clean has its own barrier counters. A failure cannot be replayed safely.
            try {
                const auto result = cleanHostLlMaskState(group, stream);
                if (result != ncclSuccess) {
                    recovery.terminal_error = result == ncclInProgress ? ncclRemoteError : result;
                    recovery.phase = DeviceRecoveryPhase::Failed;
                    return recovery.terminal_error;
                }
            } catch (const EPException& error) {
                fprintf(stderr, "ncclEpMaskClean: %s\n", error.what());
                return check(ncclUnhandledCudaError);
            } catch (const std::exception& error) {
                fprintf(stderr, "ncclEpMaskClean: %s\n", error.what());
                return check(ncclSystemError);
            }
        }
        NCCLCHECK(check(dev::ll::publishRecovery(
            barrier, recovery.offset + recovery.phase_bytes, recovery.generation, stream)));
        recovery.phase = DeviceRecoveryPhase::WaitForReady;
    }
    NCCLCHECK(wait(recovery.offset + recovery.phase_bytes));
    for (auto* record = group->prepared_device_handles; record != nullptr; record = record->group_next) {
        if (record->published) {
            __atomic_store_n(record->error_host, 0, __ATOMIC_RELEASE);
        }
    }
    ++recovery.generation;
    recovery.phase = DeviceRecoveryPhase::Idle;
    return ncclSuccess;
}

ncclResult_t ncclEpMaskClean(ncclEpGroup_t ep_group, cudaStream_t stream) {
    if (ep_group == nullptr) {
        return ncclInvalidArgument;
    }
    if (ep_group->device_recovery.phase_bytes != 0) {
        return recoverDeviceWaves(ep_group, stream);
    }
    if (!ep_group->config.enable_mask) {
        return ncclInvalidUsage;
    }
    return cleanHostLlMaskState(ep_group, stream);
}

ncclResult_t ncclEpGetAsyncError(ncclEpGroup_t ep_group, int* error_out) {
    EP_HOST_ASSERT(ep_group != nullptr);
    if (ep_group->prepared_device_handles != nullptr) {
        if (error_out == nullptr) {
            return ncclInvalidArgument;
        }
        int error = ep_group->async_error_flag == nullptr ? 0 :
            __atomic_load_n(ep_group->async_error_flag, __ATOMIC_ACQUIRE);
        for (auto* record = ep_group->prepared_device_handles; record != nullptr; record = record->group_next) {
            if (record->published) {
                error = std::max(error, __atomic_load_n(record->error_host, __ATOMIC_ACQUIRE));
            }
        }
        *error_out = error;
        return ncclSuccess;
    }
    if (!ep_group->config.enable_mask) {
        return ncclInvalidUsage;
    }
    EP_HOST_ASSERT(ep_group->async_error_flag != nullptr && "ncclEpGetAsyncError: enable_mask must be true");
    EP_HOST_ASSERT(error_out != nullptr);
    *error_out = __atomic_load_n(ep_group->async_error_flag, __ATOMIC_ACQUIRE);
    return ncclSuccess;
}

ncclResult_t ncclEpErrorClear(ncclEpGroup_t ep_group) {
    EP_HOST_ASSERT(ep_group != nullptr);
    if (!ep_group->config.enable_mask) {
        return ncclInvalidUsage;
    }
    EP_HOST_ASSERT(ep_group->async_error_flag != nullptr && "ncclEpErrorClear: enable_mask must be true");
    __atomic_store_n(ep_group->async_error_flag, 0, __ATOMIC_RELEASE);
    return ncclSuccess;
}

ncclResult_t ncclEpGroupSetTimeout(ncclEpGroup_t ep_group, uint64_t timeout_ns) {
    if (ep_group == nullptr) {
        return ncclInvalidArgument;
    }
    if (ep_group->config.algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
        return ncclInvalidUsage;
    }
    if (ep_group->clock_khz == 0) {
        return ncclInternalError;
    }

    if (timeout_ns == 0) {
        ep_group->timeout_cycles = ep_group->creation_timeout_cycles;
    } else {
        uint64_t timeout_cycles = epTimeoutNsToCycles(ep_group->clock_khz, timeout_ns);
        if (timeout_cycles == 0) {
            timeout_cycles = 1;
        }
        ep_group->timeout_cycles = timeout_cycles;
    }
    return ncclSuccess;
}

ncclResult_t ncclEpGroupGetTimeout(ncclEpGroup_t ep_group, uint64_t* timeout_ns) {
    if (ep_group == nullptr || timeout_ns == nullptr) {
        return ncclInvalidArgument;
    }
    if (ep_group->config.algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
        return ncclInvalidUsage;
    }
    if (ep_group->clock_khz == 0) {
        return ncclInternalError;
    }

    *timeout_ns = epTimeoutCyclesToNs(ep_group->clock_khz, ep_group->timeout_cycles);
    return ncclSuccess;
}

static ncclResult_t ncclEpAfValidateRole(ncclEpHandle_t handle, bool expect_attn, const char* api_name) {
    if (handle == nullptr || handle->group == nullptr) {
        fprintf(stderr, "%s: handle and group must be valid\n", api_name);
        return ncclInvalidArgument;
    }
    if (handle->group->num_attn_ranks == 0) {
        fprintf(stderr, "%s: group was not created with num_attn_ranks > 0\n", api_name);
        return ncclInvalidUsage;
    }
    const bool is_attn = handle->group->rank < handle->group->num_attn_ranks;
    if (is_attn != expect_attn) {
        fprintf(stderr, "%s must be called on an %s rank\n", api_name, expect_attn ? "attention" : "expert");
        return ncclInvalidUsage;
    }
    // Expert ranks receive/return attention-owned tokens but never contribute
    // source-token rows of their own. Require an explicitly bound zero-row
    // routing tensor so a lazy handle cannot adopt a nonzero input later.
    if (!expect_attn && (!handle->num_tokens_set || handle->num_tokens != 0)) {
        fprintf(stderr, "%s requires an expert-rank handle bound to zero source tokens\n", api_name);
        return ncclInvalidUsage;
    }
    return ncclSuccess;
}

ncclResult_t ncclEpAfDispatch(
    ncclEpHandle_t handle,
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpDispatchConfig_t* config,
    cudaStream_t stream) {
    const ncclResult_t role_result = ncclEpAfValidateRole(handle, true, "ncclEpAfDispatch");
    if (role_result != ncclSuccess) return role_result;
    return ncclEpDispatch(handle, inputs, outputs, layout_info, config, stream);
}

ncclResult_t ncclEpAfCombine(
    ncclEpHandle_t handle,
    const ncclEpCombineInputs_t* inputs,
    const ncclEpCombineOutputs_t* outputs,
    const ncclEpCombineConfig_t* config,
    cudaStream_t stream) {
    const ncclResult_t role_result = ncclEpAfValidateRole(handle, true, "ncclEpAfCombine");
    if (role_result != ncclSuccess) return role_result;
    return ncclEpCombine(handle, inputs, outputs, config, stream);
}

ncclResult_t ncclEpAfRecv(
    ncclEpHandle_t handle,
    const ncclEpDispatchInputs_t* inputs,
    const ncclEpDispatchOutputs_t* outputs,
    const ncclEpLayoutInfo_t* layout_info,
    const ncclEpDispatchConfig_t* config,
    cudaStream_t stream) {
    const ncclResult_t role_result = ncclEpAfValidateRole(handle, false, "ncclEpAfRecv");
    if (role_result != ncclSuccess) return role_result;
    return ncclEpDispatch(handle, inputs, outputs, layout_info, config, stream);
}

ncclResult_t ncclEpAfReturn(
    ncclEpHandle_t handle,
    const ncclEpCombineInputs_t* inputs,
    const ncclEpCombineOutputs_t* outputs,
    const ncclEpCombineConfig_t* config,
    cudaStream_t stream) {
    const ncclResult_t role_result = ncclEpAfValidateRole(handle, false, "ncclEpAfReturn");
    if (role_result != ncclSuccess) return role_result;
    return ncclEpCombine(handle, inputs, outputs, config, stream);
}

// ── Test-only internal helpers (declared in nccl_ep_test_internal.h) ─────────
// Exposed via a separate test header so library consumers cannot accidentally
// depend on these implementation details.

const int32_t* ncclEpHandle_test_getSparseToDenseMap(ncclEpHandle_t handle) {
    return handle->ht.sparse_to_dense_map;
}

int ncclEpHandle_test_getMetadataMode(ncclEpHandle_t handle) {
    if (handle == nullptr || handle->group == nullptr ||
        handle->group->config.algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        return 0;
    }
    if (!dispatch_push_count_active(handle->group, handle) &&
        !dispatch_pull_count_active(handle->group, handle)) {
        return 0;
    }
    return handle->ht.dispatch_push_count.fused_meta_dispatch ? 2 : 1;
}

int ncclEpHandle_test_getCompactProbWireFloats(ncclEpHandle_t handle) {
    if (handle == nullptr || handle->group == nullptr ||
        handle->group->config.algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT ||
        ht_prob_wire_mode(handle->group, handle->num_topk) != HtProbWire::kCompact) return 0;
    return nccl_ep::ht::dispatch_compact_prob_row_floats(handle->num_topk);
}

void ncclEpHandle_test_getScanScratch(
    ncclEpHandle_t handle,
    const void** token_rank_mask,
    const void** preprocessing_scan_tmp,
    const int32_t** token_to_recv_slot) {
    if (token_rank_mask != nullptr) *token_rank_mask = handle->ht.token_rank_mask;
    if (preprocessing_scan_tmp != nullptr) *preprocessing_scan_tmp = handle->ht.preprocessing_scan_tmp;
    if (token_to_recv_slot != nullptr) *token_to_recv_slot = handle->ht.token_to_recv_slot;
}

int ncclEpHandle_test_getNumTopk(ncclEpHandle_t handle) {
    return handle->num_topk;
}

int ncclEpHandle_test_getMaxTokensPerRank(ncclEpHandle_t handle) {
    return static_cast<int>(handle->group->config.max_dispatch_tokens_per_rank);
}

int ncclEpHandle_test_getNRanksPerNode(ncclEpHandle_t handle) {
    return handle->group->lsa_team_size;
}

int ncclEpHandle_test_getExpertsPerRank(ncclEpHandle_t handle) {
    return handle->group->num_local_experts;
}


ncclResult_t ncclEpHandle_test_getNumRecvTokens(ncclEpHandle_t handle, unsigned int* num_recv_tokens) {
    return ht_query_num_recv_tokens(handle, /*stream=*/nullptr, num_recv_tokens);
}

void ncclEpHandle_test_clearTopkIdx(ncclEpHandle_t handle) {
    handle->topk_idx.data = nullptr;
}

int ncclEpHandle_test_getDispatchTokensPerChunk(ncclEpHandle_t handle) {
    return handle->ht.dispatch_tokens_per_chunk;
}

ncclResult_t ncclEpGroup_test_setMaxDynamicSmem(ncclEpGroup_t group, int max_dynamic_smem) {
    if (group == nullptr || max_dynamic_smem <= 0) return ncclInvalidArgument;
    group->max_dynamic_smem = max_dynamic_smem;
    group->last_ll_combine_warps_per_group = 0;
    return ncclSuccess;
}

ncclResult_t ncclEpGroup_test_setTimeoutCycles(ncclEpGroup_t group, unsigned long long cycles) {
    if (group == nullptr || cycles == 0) {
        return ncclInvalidArgument;
    }
    group->timeout_cycles = cycles;
    return ncclSuccess;
}

unsigned long long ncclEpGroup_test_getTimeoutCycles(ncclEpGroup_t group) {
    return group == nullptr ? 0 : group->timeout_cycles;
}

ncclResult_t ncclEpGroup_test_getLamportSegments(
    ncclEpGroup_t group, const void** segment0, size_t* segment_stride, size_t* slot_bytes) {
    if (group == nullptr || !group->ll_lamport_region.valid() || group->rdma_buffer == nullptr) {
        return ncclInvalidUsage;
    }
    const nccl_ep::LamportRegion& region = group->ll_lamport_region;
    *segment0 = static_cast<const char*>(group->rdma_buffer) + region.recv_offset;
    *segment_stride = region.segment_stride;
    *slot_bytes = region.slot_bytes;
    return ncclSuccess;
}

// TODO: Revise the naming and formatting of LL dispatch and combine test diagnostics.
int ncclEpGroup_test_getLastLlCombineKernel(ncclEpGroup_t group) {
    return group == nullptr ? -1 : group->last_ll_combine_kernel;
}

ncclResult_t ncclEpGroup_test_copyLlCftByteState(
    ncclEpGroup_t group, int* ranks, int* lanes, uint64_t* counters, uint64_t* targets) {
    if (group == nullptr || !group->ll_cft_buffers.initialized) return ncclInvalidUsage;
    const auto& lb = group->ll_cft_buffers;
    const int num_ranks = group->nMaxRanks;
    const int num_lanes = static_cast<int>(lb.cumul_slots_per_parity / static_cast<size_t>(num_ranks));
    if (ranks != nullptr) *ranks = num_ranks;
    if (lanes != nullptr) *lanes = num_lanes;
    if (targets != nullptr &&
        cudaMemcpy(targets, lb.cumul_byte_expect_dev, 2 * lb.cumul_slots_per_parity * sizeof(uint64_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    if (counters != nullptr) {
        // One counter per source rank at the head of a 256-byte slot (cftRecvChannel).
        constexpr size_t kCounterStride = 256;
        std::vector<uint8_t> slots(static_cast<size_t>(num_ranks) * kCounterStride);
        for (int parity = 0; parity < 2; ++parity) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(lb.recv_base) +
                static_cast<uint64_t>(parity) * lb.parity_stride + lb.byte_cntr_base_off;
            if (cudaMemcpy(slots.data(), base, slots.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return ncclUnhandledCudaError;
            }
            for (int source = 0; source < num_ranks; ++source) {
                memcpy(&counters[parity * num_ranks + source], slots.data() + source * kCounterStride, sizeof(uint64_t));
            }
        }
    }
    return ncclSuccess;
}

int ncclEpGroup_test_getLastLlCftDispatchLamportHdr(ncclEpGroup_t group) {
    return group == nullptr ? 0 : group->last_ll_cft_dispatch_launch.lamportHdr;
}

void ncclEpGroup_test_getLastLlCftDispatchLaunch(
    ncclEpGroup_t group, int* compact, int* tail_fill_ctas, int* mixed_sources, int* num_blocks,
    int* count_cta, int* dest_split, int* compact_not_resident, int* recv_only_ctas) {
    const nccl_ep::ll::LlCftDispatchLaunch launch =
        group == nullptr ? nccl_ep::ll::LlCftDispatchLaunch{} : group->last_ll_cft_dispatch_launch;
    if (compact != nullptr) *compact = launch.compact;
    if (tail_fill_ctas != nullptr) *tail_fill_ctas = launch.tailFillCtas;
    if (mixed_sources != nullptr) *mixed_sources = launch.mixedSources;
    if (num_blocks != nullptr) *num_blocks = launch.numBlocks;
    if (count_cta != nullptr) *count_cta = launch.countCta;
    if (dest_split != nullptr) *dest_split = launch.destSplit;
    if (compact_not_resident != nullptr) *compact_not_resident = launch.compactNotResident;
    if (recv_only_ctas != nullptr) *recv_only_ctas = launch.recvOnlyCtas;
}

void ncclEp_test_getLlCftDispatchSettings(
    int* lsa, int* counted_max_tokens, int* tail_fill_ctas, int* count_cta, int* dest_split, int* mixed_sources,
    long long* counted_max_bytes, int* min_ctas) {
    ncclEpEnvConfig env;
    nccl_ep_env_init(&env);
    const nccl_ep::ll::LlCftDispatchSettings settings = resolve_ll_cft_dispatch_settings(env);
    if (lsa != nullptr) *lsa = settings.lsa ? 1 : 0;
    if (counted_max_tokens != nullptr) *counted_max_tokens = settings.countedMaxTokens;
    if (tail_fill_ctas != nullptr) *tail_fill_ctas = settings.tailFillCtas;
    if (count_cta != nullptr) *count_cta = settings.countCta ? 1 : 0;
    if (dest_split != nullptr) *dest_split = settings.destSplit;
    if (mixed_sources != nullptr) *mixed_sources = settings.mixedSources;
    if (counted_max_bytes != nullptr) *counted_max_bytes = settings.countedMaxBytes;
    if (min_ctas != nullptr) *min_ctas = settings.minCtas;
}

int ncclEpGroup_test_getLastLlDispatchAlgo(ncclEpGroup_t group) {
    return group == nullptr ? -1 : group->last_ll_dispatch_algo;
}

int ncclEpGroup_test_getLastLlDispatchFlatPlacement(ncclEpGroup_t group) {
    return group == nullptr ? -1 : group->last_ll_dispatch_flat_placement;
}

void ncclEpGroup_test_getLastLlDispatch(ncclEpGroup_t group, int* algo, bool* cft) {
    if (algo != nullptr) *algo = group == nullptr ? -1 : group->last_ll_dispatch_algo;
    if (cft != nullptr) *cft = group != nullptr && group->last_ll_dispatch_cft;
}

ncclResult_t ncclEpHandle_test_getCftReturnRows(
    ncclEpHandle_t handle, int** rows, void** state, uint64_t* owner) {
    if (handle == nullptr || handle->group->config.algorithm != NCCL_EP_ALGO_LOW_LATENCY ||
        rows == nullptr || state == nullptr || owner == nullptr) return ncclInvalidArgument;
    auto* group = handle->group;
    if (group->ll_cft_return_rows == nullptr) return ncclInvalidUsage;
    // A dispatch publishes its rows in the copy of its LL epoch bank, which only the device knows: find the copy
    // this handle owns once the launched kernels have finished. Copy 0 when it owns neither.
    ll::cft_return_rows_state_t states[2];
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(states, group->ll_cft_return_rows_state, sizeof(states), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    // A dispatch retires its handle's entry in the other copy, so at most one copy names the handle.
    const bool owns0 = states[0].owner == handle->ll.cft_return_rows_owner;
    const bool owns1 = states[1].owner == handle->ll.cft_return_rows_owner;
    if (owns0 && owns1) return ncclInternalError;
    const int bank = owns1 ? 1 : 0;
    *rows = group->ll_cft_return_rows + bank * group->nMaxRanks;
    *state = group->ll_cft_return_rows_state + bank;
    *owner = handle->ll.cft_return_rows_owner;
    return ncclSuccess;
}

ncclResult_t ncclEpGroup_test_copyLlCftEntries(ncclEpGroup_t group, uint64_t* epoch, uint64_t* entries, int ranks) {
    if (group == nullptr || epoch == nullptr || entries == nullptr || ranks != group->nRanks) {
        return ncclInvalidArgument;
    }
    if (group->ll_epoch_state == nullptr || group->ll_cft_buffers.combine_slot_capacity == 0) {
        return ncclInvalidUsage;
    }
    nccl_ep::LowLatencyEpochState state{};
    if (cudaMemcpy(&state, group->ll_epoch_state, sizeof(state), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    // Each peer's credit occupies one word in a separate 256-byte completion slot.
    if (cudaMemcpy2D(entries, sizeof(*entries), state.cft_credits, 256, sizeof(*entries), ranks,
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    *epoch = state.epoch;
    return ncclSuccess;
}

ncclResult_t ncclEpHandle_test_getLlControlBanks(
    ncclEpHandle_t handle, const int** bank0, size_t* stride, int* count) {
    if (handle == nullptr || handle->group->config.algorithm != NCCL_EP_ALGO_LOW_LATENCY ||
        bank0 == nullptr || stride == nullptr || count == nullptr) return ncclInvalidArgument;
    const auto& layout = handle->ll.layout;
    *bank0 = reinterpret_cast<const int*>(static_cast<const char*>(handle->group->rdma_buffer) +
        layout.buffer.dispatch_rdma_recv_count_buffer_offset);
    *stride = layout.signal_slot_stride;
    *count = static_cast<int>(layout.buffer.signaling_reset_bytes / sizeof(int));
    return ncclSuccess;
}

int ncclEpGroup_test_getLastLlCombineWarpsPerGroup(ncclEpGroup_t group) {
    return group == nullptr ? 0 : group->last_ll_combine_warps_per_group;
}

uint64_t ncclEpGroup_test_getCftCombineSlotCapacity(ncclEpGroup_t group) {
    return group == nullptr || !group->ll_cft_buffers.initialized
        ? 0 : static_cast<uint64_t>(group->ll_cft_buffers.combine_slot_capacity);
}

ncclResult_t ncclEpGroup_test_forceCombinePushRing(ncclEpGroup_t group, bool force) {
    if (group == nullptr) {
        return ncclInvalidArgument;
    }
    group->force_combine_push_ring = force;
    return ncclSuccess;
}

ncclResult_t ncclEpGroup_test_setCombinePushStore(ncclEpGroup_t group, int store) {
    if (group == nullptr || store < 0 || store > static_cast<int>(nccl_ep::CombinePushStore::kDirect)) {
        return ncclInvalidArgument;
    }
    group->combine_push_store = static_cast<nccl_ep::CombinePushStore>(store);
    return ncclSuccess;
}

int ncclEpGroup_test_getCombinePushStore(ncclEpGroup_t group) {
    return group == nullptr ? -1 : static_cast<int>(group->combine_push_store);
}

void ncclEpGroup_test_getLastCombinePushLaunch(
    ncclEpGroup_t group, int* chunk_int4, unsigned int* device_sm, int* ring, bool* direct_store) {
    if (group == nullptr) return;
    if (chunk_int4 != nullptr) *chunk_int4 = group->last_combine_push_launch.chunk_int4;
    if (device_sm != nullptr) *device_sm = group->last_combine_push_launch.device_sm;
    if (ring != nullptr) {
        *ring = group->last_combine_push_launch.ring;
    }
    if (direct_store != nullptr) {
        *direct_store = group->last_combine_push_launch.direct_store;
    }
}

bool ncclEpGroup_test_getLastCombinePushUsedPdl(ncclEpGroup_t group) {
    return group != nullptr && group->last_combine_push_launch.use_pdl;
}

bool ncclEpGroup_test_getLastDispatchPullUsedPdl(ncclEpGroup_t group) {
    return group != nullptr && group->last_dispatch_pull_used_pdl;
}

void ncclEpGroup_test_getSmBudgets(
    ncclEpGroup_t group, ncclEpPassDir_t pass_direction, unsigned int* dispatch_num_sms,
    unsigned int* combine_num_sms) {
    if (group == nullptr) return;
    const HtSmBudgets& sms = ht_pass_sms(group, pass_direction);
    if (dispatch_num_sms != nullptr) {
        *dispatch_num_sms = sms.dispatch;
    }
    if (combine_num_sms != nullptr) {
        *combine_num_sms = sms.combine;
    }
}

void ncclEpHandle_test_getSmBudgets(
    ncclEpHandle_t handle, ncclEpPassDir_t pass_direction, unsigned int* dispatch_num_sms,
    unsigned int* combine_num_sms) {
    if (dispatch_num_sms) {
        *dispatch_num_sms = ht_dispatch_num_sms(handle->group, handle->layout, pass_direction);
    }
    if (combine_num_sms) {
        *combine_num_sms = ht_combine_num_sms(handle->group, handle->layout, pass_direction);
    }
}

int ncclEpHandle_test_getCombineTokensPerChunk(ncclEpHandle_t handle) {
    return ht_combine_chunk(handle->group, handle->layout);
}

ncclResult_t ncclEpGroup_test_getCombinePushDone(ncclEpGroup_t group, uint32_t words[4]) {
    CUDACHECK_RET(
        cudaMemcpy(words, group->ht_buffers.combine_push_done, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return ncclSuccess;
}

ncclEpHtFlow_t ncclEpGroup_test_getHtFlow(ncclEpGroup_t group) {
    return group->ht_em_mode == ncclEpGroup::HtEmMode::kPullPush
               ? NCCL_EP_HT_FLOW_PULL_PUSH : NCCL_EP_HT_FLOW_PUSH_PULL;
}
