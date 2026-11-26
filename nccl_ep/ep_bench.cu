/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */
// Throughput and validation methodology aligned with DeepEP (https://github.com/deepseek-ai/DeepEP).

#include <getopt.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <tuple>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_profiler_api.h>
#ifdef HAVE_CUPTI
#include <cupti.h>
#endif
#include <nvtx3/nvToolsExt.h>
#include <nccl.h>
#include <nccl_device.h>
#include "nccl_ep.h"
#include "ep_bench_recv_budget.hpp"

#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define NCCL_EP_BENCH_HAS_CUDA_FP4_TYPES 1
#endif
#endif
#ifndef NCCL_EP_BENCH_HAS_CUDA_FP4_TYPES
#define NCCL_EP_BENCH_HAS_CUDA_FP4_TYPES 0
#endif

static constexpr bool kNvfp4BenchmarkSupported =
    NCCL_EP_BENCH_HAS_CUDA_FP4_TYPES && CUDART_VERSION >= 12090;

#define MPICHECK(cmd) \
    do { \
        int e = cmd; \
        if (e != MPI_SUCCESS) { \
            printf("Failed: MPI error %s:%d '%d'\n", __FILE__, __LINE__, e); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CUDACHECK(cmd) \
    do { \
        cudaError_t e = cmd; \
        if (e != cudaSuccess) { \
            printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define NCCLCHECK(cmd) \
    do { \
        ncclResult_t r = cmd; \
        if (r != ncclSuccess) { \
            printf("Failed: NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(r)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// After the check macros, which ep_elasticity_test_helper.hpp needs.
#include "ep_elasticity_test_helper.hpp"

// ============================================================================
// KernelTimer: per-kernel GPU timing (requires CUPTI)
// ============================================================================
// When HAVE_CUPTI is defined, uses the CUPTI Activity API to record per-kernel
// GPU execution times by matching kernel name substrings.  Entirely
// benchmark-side — zero impact on the production nccl_ep library.
//
// Without CUPTI, a no-op stub is provided so ep_bench still compiles and runs;
// kernel-level timing simply reports 0.

#ifdef HAVE_CUPTI

#define CUPTI_CALL(call) \
    do { \
        CUptiResult _s = (call); \
        if (_s != CUPTI_SUCCESS) { \
            const char* _e; \
            cuptiGetResultString(_s, &_e); \
            fprintf(stderr, "CUPTI error %s:%d: %s\n", __FILE__, __LINE__, _e); \
        } \
    } while (0)

static const size_t CUPTI_BUF_SIZE = 8 * 1024 * 1024;  // 8 MB per buffer

struct KernelStat {
    uint64_t total_ns = 0;
    int count = 0;
};
// Global accumulator populated by CUPTI buffer-completed callback
static std::map<std::string, KernelStat> g_kernel_stats;
// Unfused-sync phase split (head/tail sync of dispatch/combine): the same launches as their kernel entries in
// g_kernel_stats, kept apart so that kernel totals and enumeration count each launch once.
static std::map<std::string, KernelStat> g_split_stats;
// Last major kernel seen by the CUPTI callback, for the unfused-sync phase split (reset per session).
static int g_last_major = 0;  // 1 = dispatch pull, 2 = combine push, 0 = other

static void CUPTIAPI cuptiBufferRequested(uint8_t** buf, size_t* sz, size_t* maxRecords) {
    // aligned_alloc requires size to be a multiple of alignment
    *buf = static_cast<uint8_t*>(aligned_alloc(8, CUPTI_BUF_SIZE));
    *sz = CUPTI_BUF_SIZE;
    *maxRecords = 0;
}

static void CUPTIAPI
cuptiBufferCompleted(CUcontext /*ctx*/, uint32_t /*streamId*/, uint8_t* buf, size_t /*sz*/, size_t validSz) {
    CUpti_Activity* record = nullptr;
    while (cuptiActivityGetNextRecord(buf, validSz, &record) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto* k = reinterpret_cast<CUpti_ActivityKernel5*>(record);
            if (k->name) {
                g_kernel_stats[k->name].total_ns += k->end - k->start;
                g_kernel_stats[k->name].count++;
                // Phase split of the unfused syncs (single stream: records arrive in order).
                int& last_major = g_last_major;
                const std::string nm(k->name);
                const char* split = nullptr;
                if (nm.find("dispatch_pull") != std::string::npos) last_major = 1;
                else if (nm.find("combine_push") != std::string::npos) last_major = 2;
                else if (nm.find("epi_reduce") != std::string::npos) last_major = 0;
                else if (nm.find("lsa_head_sync") != std::string::npos) split = last_major == 1 ? "head_comb" : "head_disp";
                else if (nm.find("lsa_tail_sync") != std::string::npos) split = last_major == 1 ? "tail_disp" : "tail_comb";
                if (split) {
                    g_split_stats[split].total_ns += k->end - k->start;
                    g_split_stats[split].count++;
                }
            }
        }
    }
    free(buf);
}

class KernelTimer {
public:
    KernelTimer() {
        CUPTI_CALL(cuptiActivityFlushAll(0));
    }
    // Enable CUPTI kernel activity recording and clear accumulated stats.
    void start() {
        g_kernel_stats.clear();
        g_split_stats.clear();
        g_last_major = 0;
        CUPTI_CALL(cuptiActivityRegisterCallbacks(cuptiBufferRequested, cuptiBufferCompleted));
        CUPTI_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    }

    // Flush all pending CUPTI buffers and disable recording.
    void stop() {
        CUPTI_CALL(cuptiActivityFlushAll(0));
        CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    }

    // Average GPU execution time (microseconds) across all kernels whose
    // mangled name contains substr.  Returns 0 if no matching kernel found.
    double get_avg_us(const char* substr) const {
        uint64_t total_ns = 0;
        int count = 0;
        for (const auto& kv : g_kernel_stats) {
            if (kv.first.find(substr) != std::string::npos) {
                total_ns += kv.second.total_ns;
                count += kv.second.count;
            }
        }
        return count ? static_cast<double>(total_ns) / count / 1000.0 : 0.0;
    }

    // Average time (microseconds) of one unfused-sync phase (head_disp, head_comb, tail_disp, tail_comb); 0 if it
    // did not run.
    double get_split_avg_us(const char* phase) const {
        const auto it = g_split_stats.find(phase);
        return it == g_split_stats.end() || it->second.count == 0
            ? 0.0
            : static_cast<double>(it->second.total_ns) / it->second.count / 1000.0;
    }

    // Print all captured kernel names and their stats to stdout (debug helper).
    void dump(int rank) const {
        if (rank != 0) return;
        printf("[KernelTimer] Captured %zu distinct kernel(s):\n", g_kernel_stats.size());
        for (const auto& kv : g_kernel_stats) {
            double avg_us = static_cast<double>(kv.second.total_ns) / kv.second.count / 1000.0;
            printf("  count=%3d  avg=%.2f us  %s\n", kv.second.count, avg_us, kv.first.c_str());
        }
        fflush(stdout);
    }

    // Sum of per-launch averages across all captured kernels (per-iter GPU time).
    double sum_per_launch_us() const {
        double sum = 0.0;
        for (const auto& kv : g_kernel_stats) {
            if (kv.second.count == 0) continue;
            sum += static_cast<double>(kv.second.total_ns) / kv.second.count / 1000.0;
        }
        return sum;
    }

    inline bool is_valid() {
        return true;
    }
};

#else // !HAVE_CUPTI

class KernelTimer {
public:
    void start() {}
    void stop() {}
    double get_avg_us(const char*) const {
        return 0.0;
    }
    double get_split_avg_us(const char*) const {
        return 0.0;
    }
    void dump(int) const {}
    double sum_per_launch_us() const {
        return 0.0;
    }
    inline bool is_valid() {
        return false;
    }
};

#endif // HAVE_CUPTI

static uint64_t getHostHash(const char* string) {
    uint64_t result = 5381;
    for (int c = 0; string[c] != '\0'; c++) {
        result = ((result << 5) + result) + string[c];
    }
    return result;
}

static void getHostName(char* hostname, int maxlen) {
    gethostname(hostname, maxlen);
    for (int i = 0; i < maxlen; i++) {
        if (hostname[i] == '.') {
            hostname[i] = '\0';
            return;
        }
    }
}

// CUDA allocator callbacks for ncclEpCreateGroup
static cudaError_t cudaAllocCallback(void** ptr, size_t size, void* /*context*/) {
    return cudaMalloc(ptr, size);
}

static cudaError_t cudaFreeCallback(void* ptr, void* /*context*/) {
    return cudaFree(ptr);
}

// Resource setup follows the documented HT defaults and explicit benchmark options.
static bool g_ht_pull_push_enabled = false;
// LL with -L fl (flat): 2D [R * B, width] tensors and an NCCL_EP_LAYOUT_FLAT handle; the rest of the
// benchmark treats it as rank-major.
static bool g_ll_flat = false;
// LL with -L rmc (compact rank-major): g_ll_flat on a rank-major handle with dispatch_output_compact, whose blocks
// are in source-rank order at src_rank_offsets.
static bool g_ll_rank_order = false;
static bool htPullPushEnabled() {
    return g_ht_pull_push_enabled;
}

static bool envFlagEnabled(const char* name) {
    const char* value = std::getenv(name);
    return value && (strcasecmp(value, "1") == 0 || strcasecmp(value, "on") == 0 ||
                     strcasecmp(value, "true") == 0);
}

static bool resolveHtPullPushEnabled(
    ncclComm_t comm, int num_ranks, ncclEpHtFlow_t flow, unsigned int topk, unsigned int num_experts) {
    const char* flow_env = std::getenv("NCCL_EP_HT_PULL_PUSH");
    const bool flow_env_valid = flow_env &&
        (envFlagEnabled("NCCL_EP_HT_PULL_PUSH") || strcasecmp(flow_env, "0") == 0 ||
         strcasecmp(flow_env, "off") == 0 || strcasecmp(flow_env, "false") == 0);
    constexpr unsigned int max_pull_ranks = 128;
    constexpr unsigned int max_pull_topk = 32;
    constexpr unsigned int max_pull_experts = 65535;
    const bool default_pull_push = ncclTeamLsa(comm).nRanks == num_ranks &&
        num_ranks <= max_pull_ranks && topk > 0 && topk <= max_pull_topk && num_experts <= max_pull_experts &&
        !envFlagEnabled("NCCL_EP_HT_EM_LOCAL_DUP") && !envFlagEnabled("NCCL_EP_HT_EM_NVLINK_DUP");
    return flow == NCCL_EP_HT_FLOW_PULL_PUSH ||
        (flow == NCCL_EP_HT_FLOW_AUTO &&
         (flow_env_valid ? envFlagEnabled("NCCL_EP_HT_PULL_PUSH") : default_pull_push));
}

static bool htDispatchMetadataCapable(
    ncclComm_t comm, int num_ranks, const ncclEpGroupConfig_t& config,
    ncclEpLayout_t layout, unsigned int num_local_experts) {
    constexpr unsigned int max_pull_count_local_experts = 2048;
    const bool expert_major = layout == NCCL_EP_LAYOUT_EXPERT_MAJOR;
    const bool scan_metadata = config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_FORCE_SCAN ||
        (config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_AUTO && envFlagEnabled("NCCL_EP_HT_AG_SCAN_MODE"));
    const bool unfused_metadata = config.meta_exchange_policy == NCCL_EP_META_EXCHANGE_AUTO &&
        (!expert_major || !htPullPushEnabled()) && envFlagEnabled("NCCL_EP_HT_COUNT_UNFUSED");
    const bool duplicate_mode = envFlagEnabled("NCCL_EP_HT_EM_LOCAL_DUP") ||
        envFlagEnabled("NCCL_EP_HT_EM_NVLINK_DUP");
    return config.algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT &&
        config.max_recv_tokens_per_rank != NCCL_EP_AUTO && ncclTeamLsa(comm).nRanks == num_ranks &&
        !scan_metadata && !unfused_metadata &&
        (htPullPushEnabled() ? (!expert_major || num_local_experts <= max_pull_count_local_experts)
                             : (config.zero_copy != NCCL_EP_ZERO_COPY_ON && !duplicate_mode));
}

static std::optional<unsigned int> benchmarkRecvBudget(
    const ncclEpGroupConfig_t& config, ncclEpLayout_t layout, size_t alignment,
    unsigned int num_ranks, unsigned int requested) {
    const bool expert_major = layout == NCCL_EP_LAYOUT_EXPERT_MAJOR;
    const bool staged_dup = expert_major && config.zero_copy != NCCL_EP_ZERO_COPY_ON &&
        config.ht_flow != NCCL_EP_HT_FLOW_PULL_PUSH &&
        (envFlagEnabled("NCCL_EP_HT_EM_LOCAL_DUP") || envFlagEnabled("NCCL_EP_HT_EM_NVLINK_DUP"));
    return ep_bench_recv_budget(
        requested, config.max_dispatch_tokens_per_rank, config.num_topk,
        expert_major ? config.num_experts / num_ranks : 0u,
        expert_major ? alignment : 0u, staged_dup ? num_ranks : 0u);
}

// Element size for the dtypes used in this benchmark. ncclTypeSize is internal to the EP library.
static size_t epDtypeBytes(ncclDataType_t dt) {
    switch (dt) {
    case ncclInt8:
    case ncclUint8:
    case ncclFloat4x2:
        return 1;
    case ncclFloat8e4m3:
    case ncclFloat8e5m2:
        return 1;
    case ncclFloat16:
    case ncclBfloat16:
        return 2;
    case ncclFloat32:
    case ncclInt32:
    case ncclUint32:
        return 4;
    case ncclInt64:
    case ncclUint64:
    case ncclFloat64:
        return 8;
    default:
        return 0;
    }
}

struct RegisteredWindowEntry {
    ncclComm_t comm;
    ncclWindow_t win;
};

struct EpTensorAllocOptions {
    bool use_nccl_mem = false;
    bool use_window = false;
    int window_flags = NCCL_WIN_COLL_SYMMETRIC;
    ncclComm_t window_comm = nullptr;
    std::vector<RegisteredWindowEntry>* registered_windows = nullptr;
    std::vector<void*>* nccl_mem_ptrs = nullptr;
    std::map<ncclEpTensor_t*, void*>* tensor_data_ptrs = nullptr;
};

// Allocate storage and create an EP tensor via ncclEpTensorAlloc, then
// bind it to either the freshly-allocated device buffer or an NCCL window.
// Optionally uses ncclMemAlloc with a registered window for the benchmark's
// HT zero-copy path. The returned descriptor lives on the heap and must be
// released via epFreeTensor (which calls ncclEpTensorDestroy).
static ncclResult_t epMakeTensor(
    ncclEpTensor_t** out_tensor,
    unsigned int ndim,
    ncclDataType_t dt,
    unsigned int s0,
    unsigned int s1 = 1,
    unsigned int s2 = 1,
    unsigned int s3 = 1,
    unsigned int s4 = 1,
    const EpTensorAllocOptions* opts = nullptr) {
    if (out_tensor == nullptr) return ncclInvalidArgument;
    *out_tensor = nullptr;

    size_t dims[5] = {s0, s1, s2, s3, s4};
    size_t total = 1;
    for (unsigned int i = 0; i < ndim; i++) total *= dims[i];
    const size_t bytes = total * epDtypeBytes(dt);

    void* data = nullptr;
    const bool use_nccl_mem = opts != nullptr && opts->use_nccl_mem;
    if (use_nccl_mem) {
        ncclResult_t r = ncclMemAlloc(&data, bytes);
        if (r != ncclSuccess) {
            printf("epMakeTensor: failed to allocate NCCL buffer\n");
            fprintf(stderr, "ncclMemAlloc failed at %s:%d: %s — requested %zu bytes (%.2f MiB)\n", __FILE__, __LINE__,
                    ncclGetErrorString(r), bytes, bytes / (1024.0 * 1024.0));
            exit(EXIT_FAILURE);
        }
        if (opts->nccl_mem_ptrs) opts->nccl_mem_ptrs->push_back(data);
    } else {
        cudaError_t e = cudaMalloc(&data, bytes);
        if (e != cudaSuccess) {
            printf("epMakeTensor: failed to allocate CUDA buffer\n");
            fprintf(stderr, "cudaMalloc failed at %s:%d: %s (%s) — requested %zu bytes (%.2f MiB)\n", __FILE__,
                    __LINE__, cudaGetErrorString(e), cudaGetErrorName(e), bytes, bytes / (1024.0 * 1024.0));
            exit(EXIT_FAILURE);
        }
    }

    auto free_data = [&]() {
        if (data == nullptr) return;
        if (use_nccl_mem) {
            if (opts->nccl_mem_ptrs) {
                auto it = std::find(opts->nccl_mem_ptrs->begin(), opts->nccl_mem_ptrs->end(), data);
                if (it != opts->nccl_mem_ptrs->end()) opts->nccl_mem_ptrs->erase(it);
            }
            ncclMemFree(data);
        } else {
            cudaFree(data);
        }
        data = nullptr;
    };

    const bool use_win = opts != nullptr && opts->use_window;
    ncclWindow_t win{};
    if (use_win) {
        if (opts->window_comm == nullptr || opts->registered_windows == nullptr) {
            free_data();
            return ncclInvalidArgument;
        }
        ncclResult_t r = ncclCommWindowRegister(opts->window_comm, data, bytes, &win, opts->window_flags);
        if (r != ncclSuccess) {
            free_data();
            return r;
        }
    }

    ncclEpTensor_t* t = nullptr;
    ncclResult_t r = ncclEpTensorAlloc(&t, ndim, dt, dims, /*config=*/nullptr);
    if (r != ncclSuccess) {
        if (use_win) ncclCommWindowDeregister(opts->window_comm, win);
        free_data();
        return r;
    }

    if (use_win) {
        // Window-backed tensor: leave data unset; the EP library resolves the
        // device pointer via win_hdl/win_offset. The raw buffer is remembered
        // in tensor_data_ptrs so epGetTensorData can still hand the benchmark
        // a usable address.
        t->win_hdl = win;
        t->win_offset = 0;
        opts->registered_windows->push_back({opts->window_comm, win});
    } else {
        t->data = data;
    }
    if (opts != nullptr && opts->tensor_data_ptrs) (*opts->tensor_data_ptrs)[t] = data;

    *out_tensor = t;
    return ncclSuccess;
}

// Inverse of epMakeTensor: free the backing buffer and release the descriptor
// via ncclEpTensorDestroy. Sets *field to nullptr.
static void epFreeTensor(
    ncclEpTensor_t** field,
    std::vector<void*>* nccl_mem_ptrs = nullptr,
    std::map<ncclEpTensor_t*, void*>* tensor_data_ptrs = nullptr) {
    if (field == nullptr || *field == nullptr) return;
    ncclEpTensor_t* tensor = *field;

    void* data = tensor->data;
    if (data == nullptr && tensor_data_ptrs != nullptr) {
        auto data_it = tensor_data_ptrs->find(tensor);
        if (data_it != tensor_data_ptrs->end()) {
            data = data_it->second;
            tensor_data_ptrs->erase(data_it);
        }
    } else if (tensor_data_ptrs != nullptr) {
        tensor_data_ptrs->erase(tensor);
    }

    ncclEpTensorDestroy(tensor);
    *field = nullptr;

    if (data == nullptr) return;

    if (nccl_mem_ptrs != nullptr) {
        auto it = std::find(nccl_mem_ptrs->begin(), nccl_mem_ptrs->end(), data);
        if (it != nccl_mem_ptrs->end()) {
            NCCLCHECK(ncclMemFree(data));
            nccl_mem_ptrs->erase(it);
            return;
        }
    }
    cudaFree(data);
}

// Bookkeeping for tensors that were allocated via the zero-copy path
// (ncclMemAlloc + window registration). Lives at the top of main() and
// is threaded through setup / cleanup helpers so they can record and
// release the bound memory.
struct BenchmarkAllocState {
    std::vector<RegisteredWindowEntry> registered_windows;
    std::vector<void*> external_data_ptrs;
    std::map<ncclEpTensor_t*, void*> tensor_data_ptrs;
};

static ncclResult_t epGetTensorData(const BenchmarkAllocState& alloc, const ncclEpTensor_t* tensor, void** data) {
    if (data == nullptr || tensor == nullptr) return ncclInvalidArgument;
    if (tensor->data != nullptr) {
        *data = tensor->data;
        return ncclSuccess;
    }
    auto it = alloc.tensor_data_ptrs.find(const_cast<ncclEpTensor_t*>(tensor));
    if (it != alloc.tensor_data_ptrs.end()) {
        *data = it->second;
        return ncclSuccess;
    }
    // Empty tensor (zero-extent in some dimension) is allowed to carry a
    // null data pointer -- a zero-byte buffer has no element to address.
    // Hand back nullptr so callers can pass it to cudaMemset/cudaMemcpy
    // with count=0 (both are no-ops on a NULL pointer when count is 0).
    for (unsigned int i = 0; i < tensor->ndim; ++i) {
        if (tensor->sizes != nullptr && tensor->sizes[i] == 0) {
            *data = nullptr;
            return ncclSuccess;
        }
    }
    return ncclInvalidUsage;
}

// ============================================================================
// Token dtype helpers (CPU-side encoding/decoding for validation)
// ============================================================================

static uint16_t floatToBf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t exponent = bits & 0x7f800000u;
    if (exponent == 0x7f800000u) {
        uint16_t upper = static_cast<uint16_t>(bits >> 16);
        if ((bits & 0x007fffffu) != 0) upper |= 0x0040u;
        return upper;
    }
    // Match CUDA's default FP32-to-BF16 round-to-nearest-even conversion.
    const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

static float bf16ToFloat(uint16_t bf16) {
    uint32_t bits = (static_cast<uint32_t>(bf16)) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static size_t tokenElemBytes(ncclDataType_t dtype) {
    switch (dtype) {
        case ncclFloat8e4m3:
        case ncclFloat8e5m2:
        case ncclUint8:
        case ncclFloat4x2:
            return 1u;
        case ncclBfloat16:
        case ncclFloat16:
            return 2u;
        case ncclFloat32:
            return 4u;
        default:
            fprintf(stderr, "NCCL EP benchmark warning: unsupported token dtype %d\n",
                    static_cast<int>(dtype));
            return 0;
    }
}

static ncclDataType_t dispatchTokenDtype(
    ncclEpDispQuant_t dispatch_quantization,
    ncclDataType_t none_dtype,
    ncclDataType_t scales_forward_dtype) {
    switch (dispatch_quantization) {
        case NCCL_EP_DISP_QUANT_NONE: return none_dtype;
        case NCCL_EP_DISP_QUANT_FWD: return scales_forward_dtype;
        case NCCL_EP_DISP_QUANT_DS_FP8E3M4: return ncclFloat8e4m3;
        default:
            fprintf(stderr, "NCCL EP benchmark warning: unsupported dispatch recipe %d\n",
                    static_cast<int>(dispatch_quantization));
            return none_dtype;
    }
}

static const char* dispatchRecipeName(ncclEpDispQuant_t dispatch_quantization) {
    switch (dispatch_quantization) {
        case NCCL_EP_DISP_QUANT_NONE: return "none";
        case NCCL_EP_DISP_QUANT_FWD: return "scales-forward";
        case NCCL_EP_DISP_QUANT_DS_FP8E3M4: return "ds-fp8e3m4";
        default:
            fprintf(stderr, "NCCL EP benchmark warning: unsupported dispatch recipe %d\n",
                    static_cast<int>(dispatch_quantization));
            return "invalid";
    }
}

static const char* combineRecipeName(ncclEpCombQuant_t combine_quantization) {
    switch (combine_quantization) {
        case NCCL_EP_COMB_QUANT_NONE: return "none";
        case NCCL_EP_COMB_QUANT_MXFP8: return "mxfp8";
        case NCCL_EP_COMB_QUANT_NVFP4: return "nvfp4";
        default:
            fprintf(stderr, "NCCL EP benchmark warning: unsupported combine recipe %d\n",
                    static_cast<int>(combine_quantization));
            return "invalid";
    }
}

static const char* wireDtypeName(ncclDataType_t dtype) {
    switch (dtype) {
        case ncclFloat32: return "fp32";
        case ncclFloat16: return "fp16";
        case ncclBfloat16: return "bf16";
        case ncclFloat8e4m3: return "fp8e4m3";
        case ncclFloat8e5m2: return "fp8e5m2";
        case ncclUint8: return "uint8";
        case ncclFloat4x2: return "fp4x2";
        default: return "unsupported";
    }
}

static bool parseScalesForwardDtype(const char* value, bool token_dtype, ncclDataType_t* dtype) {
    if (strcmp(value, "fp32") == 0) *dtype = ncclFloat32;
    else if (strcmp(value, "fp16") == 0) *dtype = ncclFloat16;
    else if (strcmp(value, "bf16") == 0) *dtype = ncclBfloat16;
    else if (strcmp(value, "fp8e4m3") == 0) *dtype = ncclFloat8e4m3;
    else if (strcmp(value, "fp8e5m2") == 0) *dtype = ncclFloat8e5m2;
    else if (strcmp(value, "uint8") == 0 && !token_dtype) *dtype = ncclUint8;
    else if (strcmp(value, "fp4x2") == 0 && token_dtype) *dtype = ncclFloat4x2;
    else return false;
    return true;
}

static bool usesPackedFp4Shape(ncclDataType_t scales_forward_token_dtype) {
    return scales_forward_token_dtype == ncclFloat4x2;
}

static float tokenElemToFloat(const void* data, size_t idx, ncclDataType_t dtype) {
    if (dtype == ncclFloat32) return ((const float*)data)[idx];
    uint16_t bits = ((const uint16_t*)data)[idx];
    if (dtype == ncclFloat16) {
        __half h;
        memcpy(&h, &bits, 2);
        return __half2float(h);
    }
    return bf16ToFloat(bits);
}

static void floatToTokenElem(void* data, size_t idx, float val, ncclDataType_t dtype) {
    if (dtype == ncclFloat32) {
        ((float*)data)[idx] = val;
        return;
    }
    if (dtype == ncclFloat16) {
        __half h = __float2half_rn(val);
        memcpy((uint16_t*)data + idx, &h, 2);
        return;
    }
    ((uint16_t*)data)[idx] = floatToBf16(val);
}

static void readRoutingWeights(
    const BenchmarkAllocState& alloc, const ncclEpTensor_t* tensor, float* values, size_t count) {
    void* data = nullptr;
    NCCLCHECK(epGetTensorData(alloc, tensor, &data));
    if (tensor->datatype == ncclFloat32) {
        CUDACHECK(cudaMemcpy(values, data, count * sizeof(float), cudaMemcpyDeviceToHost));
        return;
    }
    std::vector<uint16_t> packed(count);
    CUDACHECK(cudaMemcpy(packed.data(), data, packed.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
        values[i] = tokenElemToFloat(packed.data(), i, tensor->datatype);
    }
}

static void roundRoutingWeights(float* values, size_t count, ncclDataType_t dtype) {
    if (dtype == ncclBfloat16) {
        for (size_t i = 0; i < count; ++i) {
            values[i] = bf16ToFloat(floatToBf16(values[i]));
        }
    }
}

// LL benchmark — layout-independent dispatch inputs.
//
// Initializes:
//   dispatch_inputs.tokens                          [num_tokens, hidden]
//   topk_weights                                    [num_tokens, top_k]
//                                                    (LL combine reads via outputs.topk_weights;
//                                                     rank-major also aliases to dispatch_inputs.topk_weights)
//   dispatch_layout_info.expert_counters            [num_local_experts] (LL expert-major only)
static void setupLowLatencyTensorsSharedInputs(
    ncclEpDispatchInputs_t& dispatch_inputs,
    ncclEpLayoutInfo_t& dispatch_layout_info,
    bool& has_dispatch_layout_info,
    ncclEpTensor_t*& topk_weights,
    unsigned int num_tokens,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_local_experts,
    ncclDataType_t token_dtype,
    ncclDataType_t weight_dtype) {
    NCCLCHECK(epMakeTensor(&dispatch_inputs.tokens, 2, token_dtype, num_tokens, hidden));

    NCCLCHECK(epMakeTensor(&topk_weights, 2, weight_dtype, num_tokens, top_k));

    NCCLCHECK(epMakeTensor(&dispatch_layout_info.expert_counters, 1, ncclInt32, num_local_experts));
    has_dispatch_layout_info = true;
}

// LL benchmark — NCCL_EP_LAYOUT_EXPERT_MAJOR dispatch outputs + combine input shape.
static void setupLowLatencyTensorsExpertMajLayout(
    ncclEpDispatchOutputs_t& dispatch_outputs,
    ncclEpCombineInputs_t& combine_inputs,
    unsigned int hidden,
    unsigned int num_local_experts,
    unsigned int max_dispatch_tokens_per_rank,
    int nRanks,
    ncclDataType_t token_dtype = ncclBfloat16) {
    NCCLCHECK(epMakeTensor(
        &dispatch_outputs.tokens,
        3,
        token_dtype,
        num_local_experts,
        (unsigned)nRanks * max_dispatch_tokens_per_rank,
        hidden));

    NCCLCHECK(epMakeTensor(
        &combine_inputs.tokens,
        3,
        token_dtype,
        num_local_experts,
        (unsigned)nRanks * max_dispatch_tokens_per_rank,
        hidden));
}

// LL benchmark — NCCL_EP_LAYOUT_RANK_MAJOR dispatch outputs + combine input shape.
//
// Dispatch sends topk_weights so the receiving rank knows routing metadata.
// Combine receives pre-reduced expert outputs (application applies weights before combine).
static void setupLowLatencyTensorsRankMajLayout(
    ncclEpDispatchInputs_t& dispatch_inputs,
    ncclEpDispatchOutputs_t& dispatch_outputs,
    ncclEpLayoutInfo_t& dispatch_layout_info,
    ncclEpCombineInputs_t& combine_inputs,
    ncclEpTensor_t* topk_weights,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_local_experts,
    unsigned int max_dispatch_tokens_per_rank,
    int nRanks,
    const EpTensorAllocOptions* dispatch_out_window_opts,
    ncclDataType_t token_dtype,
    ncclDataType_t weight_dtype) {
    // Rank-major uses per-source-rank counter, not the per-expert counter that
    // setupLowLatencyTensorsSharedInputs created. Swap expert_counters out for
    // src_rank_counters on the layout_info.
    epFreeTensor(&dispatch_layout_info.expert_counters);

    dispatch_inputs.topk_weights = topk_weights;  // alias

    NCCLCHECK(epMakeTensor(&dispatch_layout_info.src_rank_counters, 1, ncclInt32, (unsigned)nRanks));
    if (g_ll_flat) {
        NCCLCHECK(epMakeTensor(&dispatch_layout_info.recv_total_counter, 1, ncclInt32, 1u));
        NCCLCHECK(epMakeTensor(&dispatch_layout_info.src_rank_offsets, 1, ncclInt32, (unsigned)nRanks));
    }

    // Flat: the same rows as 2D [R * B, width] tensors.
    if (g_ll_flat) {
        const unsigned int slots = (unsigned)nRanks * max_dispatch_tokens_per_rank;
        NCCLCHECK(
            epMakeTensor(&dispatch_outputs.tokens, 2, token_dtype, slots, hidden, 1, 1, 1, dispatch_out_window_opts));
        NCCLCHECK(epMakeTensor(&dispatch_outputs.topk_weights, 2, weight_dtype, slots, top_k));
        NCCLCHECK(epMakeTensor(&dispatch_outputs.topk_idx, 2, ncclInt32, slots, top_k));
        NCCLCHECK(epMakeTensor(&combine_inputs.tokens, 2, token_dtype, slots, hidden));
        return;
    }

    // Optionally window-back the dispatch output tokens to exercise the LL
    // rank-major zero-copy dispatch path (sender writes payload directly to
    // peer's recv_x via P2P; QUANT_FWD also windows output scales).
    NCCLCHECK(epMakeTensor(
        &dispatch_outputs.tokens,
        3,
        token_dtype,
        (unsigned)nRanks,
        max_dispatch_tokens_per_rank,
        hidden,
        1,
        1,
        dispatch_out_window_opts));

    NCCLCHECK(epMakeTensor(
        &dispatch_outputs.topk_weights,
        3,
        weight_dtype,
        (unsigned)nRanks,
        max_dispatch_tokens_per_rank,
        top_k));

    NCCLCHECK(
        epMakeTensor(&dispatch_outputs.topk_idx, 3, ncclInt32, (unsigned)nRanks, max_dispatch_tokens_per_rank, top_k));

    NCCLCHECK(
        epMakeTensor(&combine_inputs.tokens, 3, token_dtype, (unsigned)nRanks, max_dispatch_tokens_per_rank, hidden));
}

// LL benchmark — full tensor graph for ncclEpDispatch / ncclEpCombine.
//
// topk_idx is read from handle on the LL path (signature matches setupHighThroughputTensors).
void setupLowLatencyTensors(
    ncclEpDispatchInputs_t& dispatch_inputs,
    ncclEpDispatchOutputs_t& dispatch_outputs,
    ncclEpLayoutInfo_t& dispatch_layout_info,
    bool& has_dispatch_layout_info,
    ncclEpCombineInputs_t& combine_inputs,
    ncclEpCombineOutputs_t& combine_outputs,
    ncclEpTensor_t*& topk_weights,
    unsigned int num_tokens,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_local_experts,
    unsigned int max_dispatch_tokens_per_rank,
    int nRanks,
    ncclEpLayout_t layout,
    const EpTensorAllocOptions* dispatch_out_window_opts,
    ncclDataType_t token_dtype,
    ncclDataType_t weight_dtype) {
    setupLowLatencyTensorsSharedInputs(
        dispatch_inputs,
        dispatch_layout_info,
        has_dispatch_layout_info,
        topk_weights,
        num_tokens,
        hidden,
        top_k,
        num_local_experts,
        token_dtype,
        weight_dtype);

    switch (layout) {
    case NCCL_EP_LAYOUT_EXPERT_MAJOR:
        setupLowLatencyTensorsExpertMajLayout(
            dispatch_outputs,
            combine_inputs,
            hidden,
            num_local_experts,
            max_dispatch_tokens_per_rank,
            nRanks,
            token_dtype);
        break;
    case NCCL_EP_LAYOUT_RANK_MAJOR:
        setupLowLatencyTensorsRankMajLayout(
            dispatch_inputs,
            dispatch_outputs,
            dispatch_layout_info,
            combine_inputs,
            topk_weights,
            hidden,
            top_k,
            num_local_experts,
            max_dispatch_tokens_per_rank,
            nRanks,
            dispatch_out_window_opts,
            token_dtype,
            weight_dtype);
        break;
    default:
        fprintf(stderr, "setupLowLatencyTensors: unsupported layout %d\n", (int)layout);
        exit(EXIT_FAILURE);
    }

    NCCLCHECK(epMakeTensor(&combine_outputs.tokens, 2, token_dtype, num_tokens, hidden));

    // LL expert-major: per-token routing weights read on receive side from
    // combine_outputs.topk_weights (see nccl_ep.h).
    if (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        combine_outputs.topk_weights = topk_weights;
    }
}

// Setup tensors for HIGH_THROUGHPUT mode using epMakeTensor
void setupHighThroughputTensors(
    ncclComm_t comm,
    BenchmarkAllocState& alloc,
    ncclEpDispatchInputs_t& dispatch_inputs,
    ncclEpDispatchOutputs_t& dispatch_outputs,
    ncclEpLayoutInfo_t& dispatch_layout_info,
    bool& has_dispatch_layout_info,
    ncclEpCombineInputs_t& combine_inputs,
    ncclEpCombineOutputs_t& combine_outputs,
    ncclEpTensor_t*& topk_weights,
    unsigned int num_tokens,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_local_experts,
    unsigned int num_recv_tokens,
    ncclEpLayout_t layout,
    bool zcopy,
    ncclDataType_t token_dtype,
    unsigned int combine_hidden,
    ncclDataType_t combine_token_dtype) {
    const bool em = (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
    size_t token_eb = tokenElemBytes(token_dtype);

    EpTensorAllocOptions zc_comm;
    zc_comm.use_nccl_mem = zcopy;
    zc_comm.use_window = zcopy;
    zc_comm.window_comm = comm;
    zc_comm.registered_windows = &alloc.registered_windows;
    zc_comm.nccl_mem_ptrs = &alloc.external_data_ptrs;
    zc_comm.tensor_data_ptrs = &alloc.tensor_data_ptrs;

    EpTensorAllocOptions zc_no_window = zc_comm;
    zc_no_window.use_window = false;
    zc_no_window.window_comm = nullptr;
    zc_no_window.registered_windows = nullptr;

    const EpTensorAllocOptions* comm_window_opts = zcopy ? &zc_comm : nullptr;
    const EpTensorAllocOptions* no_window_opts = zcopy ? &zc_no_window : nullptr;

    // Pull inputs use peer windows even when output staging is enabled.
    EpTensorAllocOptions zc_in = zc_comm;
    zc_in.use_nccl_mem = true;
    zc_in.use_window = true;
    const bool pull_inputs = em && htPullPushEnabled();
    const EpTensorAllocOptions* input_window_opts =
        (zcopy ? &zc_comm : (pull_inputs ? &zc_in : nullptr));

    NCCLCHECK(epMakeTensor(&dispatch_inputs.tokens, 2, token_dtype, num_tokens, hidden, 1, 1, 1, input_window_opts));
    {
        void* input0_data;
        NCCLCHECK(epGetTensorData(alloc, dispatch_inputs.tokens, &input0_data));
        CUDACHECK(cudaMemset(input0_data, 0, num_tokens * hidden * token_eb));
    }

    // Dispatch input: topk_weights - initialize with equal weights
    NCCLCHECK(
        epMakeTensor(&dispatch_inputs.topk_weights, 2, ncclFloat32, num_tokens, top_k, 1, 1, 1, input_window_opts));
    {
        float* topk_weights_host = new float[num_tokens * top_k];
        for (unsigned int i = 0; i < num_tokens * top_k; i++) {
            topk_weights_host[i] = 1.0f / top_k;
        }
        void* dtw_data;
        NCCLCHECK(epGetTensorData(alloc, dispatch_inputs.topk_weights, &dtw_data));
        CUDACHECK(cudaMemcpy(dtw_data, topk_weights_host, num_tokens * top_k * sizeof(float), cudaMemcpyHostToDevice));
        delete[] topk_weights_host;
    }

    NCCLCHECK(
        epMakeTensor(&dispatch_outputs.tokens, 2, token_dtype, num_recv_tokens, hidden, 1, 1, 1, comm_window_opts));

    // Dispatch output: recv_topk_weights — EM: 1D [N]; FLAT: 2D [N, top_k].
    if (em) {
        NCCLCHECK(
            epMakeTensor(&dispatch_outputs.topk_weights, 1, ncclFloat32, num_recv_tokens, 1, 1, 1, 1, no_window_opts));
    } else {
        NCCLCHECK(epMakeTensor(
            &dispatch_outputs.topk_weights,
            2,
            ncclFloat32,
            num_recv_tokens,
            top_k,
            1,
            1,
            1,
            no_window_opts));
        // Dispatch output: recv_topk_idx (FLAT only)
        NCCLCHECK(
            epMakeTensor(&dispatch_outputs.topk_idx, 2, ncclInt64, num_recv_tokens, top_k, 1, 1, 1, no_window_opts));
    }

    // Local: expert_counters — populated by upstream dispatch metadata path.
    // (HT FLAT writes unpadded int32; HT EM writes padded.)
    NCCLCHECK(epMakeTensor(
        &dispatch_layout_info.expert_counters,
        1,
        ncclInt32,
        num_local_experts,
        1,
        1,
        1,
        1,
        no_window_opts));
    has_dispatch_layout_info = true;

    // Combine geometry is independent of dispatch's: a quantized dispatch recipe puts a
    // narrow wire dtype (and, for packed FP4, a narrower row) on the dispatch tensors, while
    // combine still takes and returns the caller dtype. They coincide for every unquantized
    // run, so this only diverges when a dispatch recipe is in play.
    NCCLCHECK(epMakeTensor(&combine_inputs.tokens, 2, combine_token_dtype, num_recv_tokens, combine_hidden, 1, 1, 1, comm_window_opts));
    {
        void* eo_data;
        NCCLCHECK(epGetTensorData(alloc, combine_inputs.tokens, &eo_data));
        CUDACHECK(cudaMemset(eo_data, 0, num_recv_tokens * combine_hidden * tokenElemBytes(combine_token_dtype)));
    }

    // MXFP8 quantizes internally, so the combine output is the caller dtype either way.
    NCCLCHECK(epMakeTensor(&combine_outputs.tokens, 2, combine_token_dtype, num_tokens, combine_hidden, 1, 1, 1, comm_window_opts));

    // topk_weights kept around for HT combine validation
    NCCLCHECK(epMakeTensor(&topk_weights, 2, ncclFloat32, num_tokens, top_k, 1, 1, 1, comm_window_opts));

    // HT backward combine output: per-token topk_weights aligned with combine output tokens.
    NCCLCHECK(epMakeTensor(&combine_outputs.topk_weights, 2, ncclFloat32, num_tokens, top_k, 1, 1, 1, no_window_opts));
}

// Cleanup benchmark tensors created via epMakeTensor.
void cleanupBenchmarkTensors(
    BenchmarkAllocState& alloc,
    ncclEpDispatchInputs_t& dispatch_inputs,
    ncclEpDispatchOutputs_t& dispatch_outputs,
    ncclEpLayoutInfo_t& dispatch_layout_info,
    ncclEpCombineInputs_t& combine_inputs,
    ncclEpCombineOutputs_t& combine_outputs,
    ncclEpTensor_t*& topk_weights,
    ncclEpTensor_t*& topk_idx,
    bool is_ll_mode) {
    epFreeTensor(&topk_idx);

    for (const auto& entry : alloc.registered_windows) {
        NCCLCHECK(ncclCommWindowDeregister(entry.comm, entry.win));
    }
    alloc.registered_windows.clear();

    epFreeTensor(&dispatch_inputs.tokens, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&dispatch_inputs.scales, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);

    if (!is_ll_mode) {
        epFreeTensor(&dispatch_inputs.topk_weights, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    }

    epFreeTensor(&dispatch_outputs.tokens, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&dispatch_outputs.scales, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&dispatch_outputs.topk_weights, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&dispatch_outputs.topk_idx, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);

    epFreeTensor(&dispatch_layout_info.expert_counters, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&dispatch_layout_info.src_rank_counters, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&dispatch_layout_info.recv_total_counter, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&dispatch_layout_info.src_rank_offsets, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&combine_inputs.tokens, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&combine_outputs.tokens, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    epFreeTensor(&topk_weights, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);

    if (!is_ll_mode) {
        epFreeTensor(&combine_outputs.topk_weights, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
    }

    for (auto ptr : alloc.external_data_ptrs) {
        if (ptr) NCCLCHECK(ncclMemFree(ptr));
    }
    alloc.external_data_ptrs.clear();
    alloc.tensor_data_ptrs.clear();
}

// ============================================================================
// Data Validation Support (similar to DeepEP test_internode.py / test_low_latency.py)
//
// Methodology:
//   - Input tokens are fingerprinted with (source_rank, token_id) in BF16.
//   - Dispatch validation recomputes expected routing deterministically and
//     verifies each received token's identity and integrity.
//   - Combine validation computes expected weighted sums analytically and
//     compares against actual output using a cosine-similarity metric (calc_diff).
// ============================================================================

// Rank offset for BF16 precision: integers > 256 lose precision in BF16
// Using negative values (rank - 128) allows up to 256 ranks
static const int RANK_OFFSET = 128;

// Number of columns to embed token index (for full traceability)
// Matches DeepEP's approach: last 128 columns store token index
static const int TOKEN_ID_COLS = 128;

static constexpr unsigned DS_FP8E3M4_ELEMENTS_PER_SCALE = 128;
static const unsigned PACKED_FP4_ELEMENTS_PER_SCALE = 16;

// --mxfp8 overrides the QUANT_FWD test shape to MXFP8: scale block 32 (numScales =
// hidden/32) and Uint8 (E8M0) scales. g_scaleBlockOverride == 0 keeps the recipe default.
static unsigned g_scaleBlockOverride = 0;
static ncclDataType_t g_scaleDtype = ncclFloat32;
static bool g_scaleDtypeExplicit = false;
static inline unsigned scaleElemBytes() {
    return static_cast<unsigned>(tokenElemBytes(g_scaleDtype));
}

static unsigned int benchmarkScalesPerToken(
    ncclEpDispQuant_t dispatch_quantization,
    unsigned int hidden) {
    switch (dispatch_quantization) {
        case NCCL_EP_DISP_QUANT_FWD:
            // Keep the synthetic default scale row exactly one int4 wide.
            return g_scaleBlockOverride > 0 ? (hidden / g_scaleBlockOverride)
                                            : (16u / scaleElemBytes());
        case NCCL_EP_DISP_QUANT_DS_FP8E3M4:
            return hidden / DS_FP8E3M4_ELEMENTS_PER_SCALE;
        case NCCL_EP_DISP_QUANT_NONE:
            return 0;
        default:
            fprintf(stderr, "NCCL EP benchmark warning: unsupported dispatch recipe %d\n",
                    static_cast<int>(dispatch_quantization));
            return 0;
    }
}

static inline uint8_t scalesForwardTokenByte(int rank, unsigned int t, size_t h) {
    if (h == 0) return static_cast<uint8_t>(rank);
    if (h == 1) return static_cast<uint8_t>(t / 256u);
    if (h == 2) return static_cast<uint8_t>(t % 256u);
    return static_cast<uint8_t>((static_cast<unsigned>(rank) * 131u + t * 17u + h) & 0xFFu);
}

// QUANT_FWD validation uses an opaque byte pattern.
static inline uint8_t scalesForwardScaleByte(int rank, unsigned int t, size_t byte) {
    return static_cast<uint8_t>((rank * 73 + t * 29 + byte * 11 + 7) & 0xff);
}
// DS_FP8E3M4 benchmark-only wire pattern. This is the single source of truth
// for both input construction and output validation.
struct DsFp8E3M4IdentityPattern {
    static constexpr unsigned kIdentityBytes = 4;       // rank16 + token16
    static constexpr unsigned kBitsPerSymbol = 2;
    static constexpr unsigned kSentinelSymbols = 32 / kBitsPerSymbol;
    static constexpr unsigned kAmaxAnchorElement = kSentinelSymbols;
    static constexpr unsigned kPayloadPatternElements = kAmaxAnchorElement + 1;
    static constexpr unsigned kIdentityScaleCount = kIdentityBytes;
    static constexpr float kFp8Max = 448.0f;
    static constexpr float kPayloadTolerance = 1e-3f;
    // Scale values are hundreds in this pattern; this is far below the
    // smallest adjacent table entry (512 / 448), but accommodates FP32 math.
    static constexpr float kScaleTolerance = 1e-3f;
    static constexpr uint8_t kFirstAmaxBandBytes = 128;
    static constexpr float kFirstAmaxBase = 65536.0f;
    static constexpr float kFirstAmaxStep = 512.0f;
    static constexpr float kSecondAmaxBase = 131072.0f;
    static constexpr float kSecondAmaxStep = 1024.0f;
    // Whiten the packed source identity before turning it into scale bytes and
    // payload symbols. The golden-ratio pattern has four varied, non-zero
    // bytes (b9 79 37 9e in wire order); XOR preserves one-to-one identity.
    static constexpr uint32_t kIdentityXorPattern = 0x9e3779b9u;

    static constexpr uint32_t packIdentity(int rank, unsigned int token) {
        return static_cast<uint32_t>(rank) | (static_cast<uint32_t>(token) << 16);
    }
    static constexpr uint32_t encodeIdentity(int rank, unsigned int token) {
        return packIdentity(rank, token) ^ kIdentityXorPattern;
    }
    static constexpr uint32_t decodeIdentity(uint32_t encoded_identity) {
        return encoded_identity ^ kIdentityXorPattern;
    }
    static uint8_t encodedIdentityByte(int rank, unsigned int token, unsigned int byte_index) {
        return static_cast<uint8_t>(
            encodeIdentity(rank, token) >> (8 * (byte_index % kIdentityBytes)));
    }
    static float amaxForByte(uint8_t byte) {
        return byte < kFirstAmaxBandBytes
            ? kFirstAmaxBase + kFirstAmaxStep * byte
            : kSecondAmaxBase + kSecondAmaxStep * (byte - kFirstAmaxBandBytes);
    }
    static float amax(int rank, unsigned int token, unsigned int block_index) {
        return amaxForByte(encodedIdentityByte(rank, token, block_index));
    }
    static float scaleInv(int rank, unsigned int token, unsigned int block_index) {
        return amax(rank, token, block_index) / kFp8Max;
    }
    static unsigned symbol(uint32_t source_identity, unsigned int symbol_index) {
        return (source_identity >> (kBitsPerSymbol * symbol_index)) &
            ((1u << kBitsPerSymbol) - 1);
    }
    static float symbolInputFactor(unsigned int symbol) {
        // Pick exactly representable normalized E4M3 values: 0, 112, 224, 448.
        return symbol == 3 ? 1.0f : static_cast<float>(symbol) / 4.0f;
    }
    static float payloadInputFactor(uint32_t encoded_identity, unsigned int element) {
        const unsigned int pattern_element = element % kPayloadPatternElements;
        return pattern_element == kAmaxAnchorElement
            ? 1.0f
            : symbolInputFactor(symbol(encoded_identity, pattern_element));
    }
};

static_assert(
    DsFp8E3M4IdentityPattern::decodeIdentity(
        DsFp8E3M4IdentityPattern::encodeIdentity(0x1234, 0xabcdu)) == 0xabcd1234u,
    "DS_FP8E3M4 identity whitening must round-trip");
static_assert(
    DS_FP8E3M4_ELEMENTS_PER_SCALE > DsFp8E3M4IdentityPattern::kPayloadPatternElements,
    "DS_FP8E3M4 blocks must be longer than one complete identity payload pattern");

// LL references model the output dtype conversions, so validate every element.
static constexpr double kCombineLLAtol = 1e-4;
static constexpr double kCombineLLThreshold = 1e-5;
static constexpr double kCombineHTThreshold = 2.5e-5;

// Cosine-similarity-based discrepancy metric in double precision
// Returns 0 for perfect match, larger values for worse match
static double calc_diff(const double* x, const double* y, size_t n) {
    double dot_xy = 0, dot_xx = 0, dot_yy = 0;
    for (size_t i = 0; i < n; i++) {
        double xi = x[i] + 1.0;
        double yi = y[i] + 1.0;
        dot_xy += xi * yi;
        dot_xx += xi * xi;
        dot_yy += yi * yi;
    }
    double denom = dot_xx + dot_yy;
    if (denom == 0) return 0;
    return 1.0 - 2.0 * dot_xy / denom;
}

// Initialize dispatch input tensors with validation-friendly patterns.
// When dispatch_inputs.tokens is BF16: fills with rank value + token ID in last TOKEN_ID_COLS cols.
// When dispatch_inputs.tokens is scales-forward: fills with scalesForwardTokenByte pattern; fills scales if present.
// topk_weights are filled the same way for both.
// Deterministic per-rank topk_weights: mt19937(42 + rank), abs(normal), clamped
// to >= 1e-6f. THE single definition of the weight pattern -- used by source
// generation AND every validator that regenerates expectations; keep in sync
// by calling this, never by re-inlining the triple.
static void generateTopkWeights(float* out, size_t count, int rank) {
    std::mt19937 rng(42 + rank);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (size_t i = 0; i < count; i++) {
        float w = std::abs(normal(rng));
        out[i] = (w < 1e-6f) ? 1e-6f : w;
    }
}


void initializeValidationData(
    const BenchmarkAllocState& alloc,
    ncclEpDispatchInputs_t& dispatch_inputs,
    ncclEpTensor_t* topk_weights,
    unsigned int num_tokens,
    unsigned int hidden,
    unsigned int top_k,
    int myRank,
    bool is_ht_mode,
    ncclEpDispQuant_t dispatch_quantization,
    ncclDataType_t token_dtype = ncclBfloat16) {
    if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD) {
        // QUANT_FWD dispatch: fill every physical token byte with the
        // validation pattern; forwarding does not interpret token values.
        const unsigned int token_hidden = static_cast<unsigned int>(dispatch_inputs.tokens->sizes[1]);
        const size_t token_bytes = tokenElemBytes(dispatch_inputs.tokens->datatype);
        size_t token_size = static_cast<size_t>(num_tokens) * token_hidden * token_bytes;
        uint8_t* token_data_host = new uint8_t[token_size];
        for (unsigned int t = 0; t < num_tokens; t++)
            for (size_t b = 0; b < static_cast<size_t>(token_hidden) * token_bytes; b++)
                token_data_host[static_cast<size_t>(t) * token_hidden * token_bytes + b] =
                    scalesForwardTokenByte(myRank, t, b);
        {
            void* input0_data;
            NCCLCHECK(epGetTensorData(alloc, dispatch_inputs.tokens, &input0_data));
            CUDACHECK(cudaMemcpy(input0_data, token_data_host, token_size * sizeof(uint8_t), cudaMemcpyHostToDevice));
        }
        delete[] token_data_host;

        // Fill input scales as opaque bytes for any supported scale tensor dtype.
        if (dispatch_inputs.scales) {
            const unsigned int numScales = static_cast<unsigned int>(dispatch_inputs.scales->sizes[1]);
            const size_t scale_bytes = tokenElemBytes(dispatch_inputs.scales->datatype);
            size_t scale_size = static_cast<size_t>(num_tokens) * numScales * scale_bytes;
            uint8_t* scale_data_host = new uint8_t[scale_size];
            for (unsigned int t = 0; t < num_tokens; t++)
                for (size_t b = 0; b < static_cast<size_t>(numScales) * scale_bytes; b++)
                    scale_data_host[static_cast<size_t>(t) * numScales * scale_bytes + b] =
                        scalesForwardScaleByte(myRank, t, b);
            {
                void* scales_data;
                NCCLCHECK(epGetTensorData(alloc, dispatch_inputs.scales, &scales_data));
                CUDACHECK(cudaMemcpy(scales_data, scale_data_host, scale_size, cudaMemcpyHostToDevice));
            }
            delete[] scale_data_host;
        }
    } else if (dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        // Fill every DS block by repeating a 17-element identity pattern. Its
        // first 16 values encode the XOR-whitened rank16/token16 identity in
        // 2-bit FP8 symbols, and the last value anchors amax for the scale.
        // The final repetition is truncated at the 128-element block boundary.
        size_t token_size = num_tokens * hidden;
        size_t eb = tokenElemBytes(token_dtype);
        char* token_data_host = new char[token_size * eb];
        for (unsigned int t = 0; t < num_tokens; ++t) {
            const uint32_t encoded_identity =
                DsFp8E3M4IdentityPattern::encodeIdentity(myRank, t);
            for (unsigned int h = 0; h < hidden; ++h) {
                const unsigned int block = h / DS_FP8E3M4_ELEMENTS_PER_SCALE;
                const unsigned int in_block = h % DS_FP8E3M4_ELEMENTS_PER_SCALE;
                const float amax = DsFp8E3M4IdentityPattern::amax(myRank, t, block);
                const float val = amax * DsFp8E3M4IdentityPattern::payloadInputFactor(
                    encoded_identity, in_block);
                floatToTokenElem(token_data_host, t * hidden + h, val, token_dtype);
            }
        }
        {
            void* input0_data;
            NCCLCHECK(epGetTensorData(alloc, dispatch_inputs.tokens, &input0_data));
            CUDACHECK(cudaMemcpy(input0_data, token_data_host, token_size * eb, cudaMemcpyHostToDevice));
        }
        delete[] token_data_host;
    } else {
        // NONE inputs are BF16/FP16/FP32 tensors. Fill with a
        // rank value and a token ID in the final TOKEN_ID_COLS columns.
        float rank_value = static_cast<float>(myRank - RANK_OFFSET);
        size_t token_size = num_tokens * hidden;
        size_t eb = tokenElemBytes(token_dtype);
        char* token_data_host = new char[token_size * eb];
        for (unsigned int t = 0; t < num_tokens; t++) {
            float token_hi_f = static_cast<float>(t / 256);
            float token_lo_f = static_cast<float>(t % 256);
            for (unsigned int h = 0; h < hidden; h++) {
                float val;
                if (h == hidden - TOKEN_ID_COLS) val = token_hi_f;
                else if (h > hidden - TOKEN_ID_COLS) val = token_lo_f;
                else val = rank_value;
                floatToTokenElem(token_data_host, t * hidden + h, val, token_dtype);
            }
        }
        {
            void* input0_data;
            NCCLCHECK(epGetTensorData(alloc, dispatch_inputs.tokens, &input0_data));
            CUDACHECK(cudaMemcpy(input0_data, token_data_host, token_size * eb, cudaMemcpyHostToDevice));
        }
        delete[] token_data_host;
    }

    // topk_weights — shared by both NONE and scales-forward paths.
    // Generate random positive topk_weights: abs(randn)
    // LL: weights applied during combine → affects combined output
    // HT: weights forwarded during dispatch → does NOT affect combined output
    float* topk_weights_host = new float[num_tokens * top_k];
    generateTopkWeights(topk_weights_host, static_cast<size_t>(num_tokens) * top_k, myRank);
    if (is_ht_mode && dispatch_inputs.topk_weights) {
        void* dtw_data;
        NCCLCHECK(epGetTensorData(alloc, dispatch_inputs.topk_weights, &dtw_data));
        CUDACHECK(cudaMemcpy(dtw_data, topk_weights_host, num_tokens * top_k * sizeof(float), cudaMemcpyHostToDevice));
    }
    {
        void* tw_data;
        NCCLCHECK(epGetTensorData(alloc, topk_weights, &tw_data));
        const size_t count = static_cast<size_t>(num_tokens) * top_k;
        if (topk_weights->datatype == ncclFloat32) {
            CUDACHECK(cudaMemcpy(tw_data, topk_weights_host, count * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            std::vector<uint16_t> packed(count);
            for (size_t i = 0; i < count; ++i) {
                floatToTokenElem(packed.data(), i, topk_weights_host[i], topk_weights->datatype);
            }
            CUDACHECK(cudaMemcpy(tw_data, packed.data(), packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
    }
    delete[] topk_weights_host;
}  // initializeValidationData

// QUANT_FWD dispatch validation — simple byte-transport check.
// Token row: byte[0]=rank, byte[1]=t/256, byte[2]=t%256, rest=(rank*131+t*17+h)&0xFF.
// Identity is read from bytes 0-2; scales use a deterministic raw-byte pattern.
// Dispatch is pure byte transport — we just verify the bytes arrive unchanged.

// Validation result structure
struct ValidationResult {
    bool passed;
    int errors;
    double max_diff;
    std::string message;
    bool warning = false;
};

// When true, generateRandomTopkIndicesLL() skips the random -1 masking that
// simulates dropped tokens. Set once from --disable-token-dropping after option
// parsing, before any topk generation. A file-scope flag (rather than a function
// argument) keeps the real-run generation and the --validate regeneration paths
// in lock-step, since the latter live inside validation helpers that do not
// otherwise carry benchmark options.
static bool g_disable_token_dropping = false;

// Forward declaration (defined later in the file)
void generateRandomTopkIndicesLL(
    int64_t* topk_idx_host,
    unsigned int num_tokens,
    unsigned int num_experts,
    unsigned int top_k,
    int rank,
    int seed = 1);

// Generate HT topk_idx for a given rank (deterministic)
// Randperm routing (uniform), consistent with HT reference (test_ht.py)
static void generateTopkIndicesHT(
    int64_t* topk_idx_host,
    unsigned int num_tokens,
    unsigned int num_experts,
    unsigned int top_k,
    int rank) {
    std::mt19937 gen(rank + 42);
    std::vector<int64_t> expert_perm(num_experts);
    std::iota(expert_perm.begin(), expert_perm.end(), 0);
    for (unsigned int i = 0; i < num_tokens; i++) {
        std::shuffle(expert_perm.begin(), expert_perm.end(), gen);
        for (unsigned int j = 0; j < top_k; j++) {
            topk_idx_host[i * top_k + j] = expert_perm[j];
        }
    }
}

// Extract (source_rank, token_id) from a received token row using first and last columns.
// `max_token_id` is the upper bound on encoded token id used as a sanity check; pass the
// group-wide max_tokens_per_rank (== num_tokens under uniform; >= every rank's count under
// non-uniform).
static bool extractTokenIdentity(
    const void* data,
    size_t row_elem_offset,
    unsigned int hidden,
    ncclDataType_t token_dtype,
    int nRanks,
    unsigned int max_token_id,
    int* out_source_rank,
    int* out_token_id) {
    float rank_val = tokenElemToFloat(data, row_elem_offset + 0, token_dtype);
    *out_source_rank = static_cast<int>(rank_val + RANK_OFFSET + 0.5f);

    float token_hi = tokenElemToFloat(data, row_elem_offset + hidden - TOKEN_ID_COLS, token_dtype);
    float token_lo = tokenElemToFloat(data, row_elem_offset + hidden - 1, token_dtype);
    *out_token_id = static_cast<int>(token_hi + 0.5f) * 256 + static_cast<int>(token_lo + 0.5f);

    return (
        *out_source_rank >= 0 && *out_source_rank < nRanks && *out_token_id >= 0 &&
        *out_token_id < static_cast<int>(max_token_id));
}

// Verify a received token row has consistent data (all rank cols match, all token_id cols match)
static bool
verifyTokenIntegrity(const void* data, size_t row_elem_offset, unsigned int hidden, ncclDataType_t token_dtype) {
    size_t eb = tokenElemBytes(token_dtype);
    const char* base = static_cast<const char*>(data) + row_elem_offset * eb;
    for (unsigned int h = 1; h < hidden - TOKEN_ID_COLS; h++) {
        if (memcmp(base + h * eb, base, eb) != 0) return false;
    }
    const char* expected_token_lo = base + (hidden - 1) * eb;
    for (unsigned int h = hidden - TOKEN_ID_COLS + 1; h < hidden - 1; h++) {
        if (memcmp(base + h * eb, expected_token_lo, eb) != 0) return false;
    }
    return true;
}

// Caps error-print volume while still counting every error.
struct ErrorReporter {
    int errors = 0;
    int printed = 0;
    int max_print;
    explicit ErrorReporter(int cap = 10) : max_print(cap) {}
    __attribute__((format(printf, 2, 3))) void error(const char* fmt, ...) {
        if (printed < max_print) {
            va_list ap;
            va_start(ap, fmt);
            vprintf(fmt, ap);
            va_end(ap);
            printed++;
        }
        errors++;
    }
};

// Weight comparison tolerance used by every HT weight check: the bench's existing
// convention (LL rank-major and expert-major validators), 1e-5 relative with a
// 1e-6 floor so zero-valued pads compare sensibly.
static bool htWeightMismatch(float got, float expected) {
    return !std::isfinite(got) || std::abs(got - expected) > 1e-5f * (std::abs(expected) + 1e-6f);
}

// First expert id that appears twice in a source top-k row, or -1. A duplicate
// violates the top-k contract (ids must be distinct) and has no defined wire
// expectation, so every HT validator reports it as an error instead of guessing.
static int64_t firstDuplicateExpertId(const int64_t* row, unsigned int top_k) {
    std::set<int64_t> seen;
    for (unsigned int k = 0; k < top_k; k++) {
        if (row[k] < 0) continue;
        if (!seen.insert(row[k]).second) return row[k];
    }
    return -1;
}

// Check a packed HT FLAT ID/weight row without assuming expert order. Both
// ascending and source top-k order must preserve the ID-to-weight association,
// complete local membership, and -1/zero padding. Shared by BF16 and scales-forward.
static void checkHTFlatRecvWeights(
    ErrorReporter& rep,
    const char* tag,
    int myRank,
    unsigned int slot,
    int src_rank,
    int token_id,
    const int64_t* src_topk_row,
    const float* src_weight_row,
    const float* recv_weight_row,
    const int64_t* recv_idx_row,
    ncclEpExpertIdKind_t recv_idx_kind,
    unsigned int top_k,
    unsigned int num_local_experts) {
    const int64_t dup = firstDuplicateExpertId(src_topk_row, top_k);
    if (dup >= 0) {
        rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) duplicate expert id %lld in the source top-k row "
                  "(invalid routing: top-k ids must be distinct)\n",
                  myRank, tag, slot, src_rank, token_id, static_cast<long long>(dup));
        return;
    }
    if (recv_idx_row == nullptr) {
        rep.error("[Rank %d] %s: slot %u cannot validate weights without returned expert IDs\n",
                  myRank, tag, slot);
        return;
    }
    std::map<int64_t, float> weight_by_expert;
    for (unsigned int k = 0; k < top_k; k++) {
        const int64_t eid = src_topk_row[k];
        if (eid < 0 || eid / num_local_experts != myRank) {
            continue;
        }
        weight_by_expert.emplace(eid, src_weight_row[k]);
    }
    bool padding = false;
    for (unsigned int k = 0; k < top_k; k++) {
        const int64_t id = recv_idx_row[k];
        const float got = recv_weight_row[k];
        if (id == -1) {
            padding = true;
            if (htWeightMismatch(got, 0.0f)) {
                rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) pad weight non-zero at k=%u (got=%.9g)\n",
                          myRank, tag, slot, src_rank, token_id, k, got);
            }
            continue;
        }
        if (padding || id < 0) {
            rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) invalid packed expert ID at k=%u (id=%lld)\n",
                      myRank, tag, slot, src_rank, token_id, k, static_cast<long long>(id));
        }
        if (id < 0) {
            continue;
        }
        if (recv_idx_kind != NCCL_EP_EXPERT_ID_GLOBAL && id >= num_local_experts) {
            rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) local expert out of range at k=%u (id=%lld)\n",
                      myRank, tag, slot, src_rank, token_id, k, static_cast<long long>(id));
            continue;
        }
        const int64_t expert = recv_idx_kind == NCCL_EP_EXPERT_ID_GLOBAL
            ? id : static_cast<int64_t>(myRank) * num_local_experts + id;
        const auto expected = weight_by_expert.find(expert);
        if (expected == weight_by_expert.end()) {
            rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) unexpected or duplicate expert at k=%u "
                      "(expert=%lld)\n",
                      myRank, tag, slot, src_rank, token_id, k, static_cast<long long>(expert));
            continue;
        }
        if (htWeightMismatch(got, expected->second)) {
            rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) weight mismatch at k=%u (expert=%lld expected=%.9g "
                      "got=%.9g)\n",
                      myRank, tag, slot, src_rank, token_id, k, static_cast<long long>(expert), expected->second, got);
        }
        weight_by_expert.erase(expected);
    }
    if (!weight_by_expert.empty()) {
        rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) missing local experts (remaining=%zu)\n",
                  myRank, tag, slot, src_rank, token_id, weight_by_expert.size());
    }
}

// Check of one HT expert-major received weight (1-D [slot] weights): the slot
// sits in local expert e's zone and must carry the source token's weight for global
// expert myRank * num_local_experts + e. Used by the scales-forward validator for EM.
static void checkHTExpertMajorRecvWeight(
    ErrorReporter& rep,
    const char* tag,
    int myRank,
    unsigned int slot,
    int src_rank,
    int token_id,
    const int64_t* src_topk_row,
    const float* src_weight_row,
    float got,
    unsigned int local_expert,
    unsigned int top_k,
    unsigned int num_local_experts) {
    const int64_t dup = firstDuplicateExpertId(src_topk_row, top_k);
    if (dup >= 0) {
        rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) duplicate expert id %lld in the source top-k row "
                  "(invalid routing: top-k ids must be distinct)\n",
                  myRank, tag, slot, src_rank, token_id, static_cast<long long>(dup));
        return;
    }
    const int64_t ge = static_cast<int64_t>(myRank) * num_local_experts + local_expert;
    int p = -1;
    for (unsigned int k = 0; k < top_k; k++) {
        if (src_topk_row[k] == ge) { p = static_cast<int>(k); break; }
    }
    if (p < 0) {
        rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) local expert %u absent from the source top-k row\n",
                  myRank, tag, slot, src_rank, token_id, local_expert);
        return;
    }
    if (htWeightMismatch(got, src_weight_row[p])) {
        rep.error("[Rank %d] %s: slot %u (rank=%d token=%d) weight mismatch (expert=%lld expected=%.9g got=%.9g)\n",
                  myRank, tag, slot, src_rank, token_id, static_cast<long long>(ge), src_weight_row[p], got);
    }
}

// Decode+integrity+expected-match over [zone_offset, zone_offset+zone_count); returns decoded keys.
//   skip_invalid_identity=true  → invalid rows silently skipped (HT-EM padding).
//   skip_invalid_identity=false → invalid identity reported as error (LL-EM).
static std::set<std::pair<int, int>> scanExpertZone(
    const void* recv_data,
    int64_t zone_offset,
    int64_t zone_count,
    unsigned int hidden,
    ncclDataType_t token_dtype,
    int nRanks,
    unsigned int max_token_id,
    const std::set<std::pair<int, int>>& expected,
    bool skip_invalid_identity,
    const char* tag,
    int myRank,
    unsigned int expert_idx,
    ErrorReporter& rep) {
    std::set<std::pair<int, int>> found;
    for (int64_t s = 0; s < zone_count; s++) {
        size_t row_elem_offset = static_cast<size_t>(zone_offset + s) * hidden;
        int source_rank = -1, token_id = -1;
        if (!extractTokenIdentity(
                recv_data,
                row_elem_offset,
                hidden,
                token_dtype,
                nRanks,
                max_token_id,
                &source_rank,
                &token_id)) {
            if (!skip_invalid_identity) {
                rep.error(
                    "[Rank %d] %s: expert %u slot %ld: invalid identity (rank=%d, token=%d)\n",
                    myRank,
                    tag,
                    expert_idx,
                    (long)s,
                    source_rank,
                    token_id);
            }
            continue;
        }
        if (!verifyTokenIntegrity(recv_data, row_elem_offset, hidden, token_dtype)) {
            rep.error(
                "[Rank %d] %s: expert %u slot %ld: data corruption (rank=%d, token=%d)\n",
                myRank,
                tag,
                expert_idx,
                (long)s,
                source_rank,
                token_id);
        }
        auto key = std::make_pair(source_rank, token_id);
        if (expected.find(key) == expected.end()) {
            rep.error(
                "[Rank %d] %s: expert %u slot %ld: unexpected token (rank=%d, token=%d)\n",
                myRank,
                tag,
                expert_idx,
                (long)s,
                source_rank,
                token_id);
        }
        found.insert(key);
    }
    return found;
}

// ==================== LL expert-major dispatch validation ====================
// Output: 3D [num_local_experts, max_tokens_per_expert, hidden].
// Token counts per expert come from local_tensors[0] (RECV_EXPERT_COUNTER_DEVICE).
static ValidationResult validateDispatchOutputLLExpertMaj(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks,
    ncclDataType_t token_dtype = ncclBfloat16) {
    ValidationResult result = {true, 0, 0.0, ""};
    ErrorReporter rep;
    int64_t* src_topk = new int64_t[max_tokens_per_rank * top_k];

    const size_t* out0_sizes = dispatch_outputs.tokens->sizes;
    unsigned int max_tpe = out0_sizes[1];
    size_t total_size = static_cast<size_t>(num_local_experts) * max_tpe * hidden;
    size_t eb = tokenElemBytes(token_dtype);
    char* recv_data = new char[total_size * eb];
    void* output0_data;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &output0_data));
    CUDACHECK(cudaMemcpy(recv_data, output0_data, total_size * eb, cudaMemcpyDeviceToHost));

    int* tokens_per_expert = new int[num_local_experts];
    void* local0_data;
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.expert_counters, &local0_data));
    CUDACHECK(cudaMemcpy(tokens_per_expert, local0_data, num_local_experts * sizeof(int), cudaMemcpyDeviceToHost));

    // Build expected set: expected[local_expert] = set of (source_rank, token_id)
    std::vector<std::set<std::pair<int, int>>> expected(num_local_experts);
    for (int r = 0; r < nRanks; r++) {
        unsigned int r_tokens = num_tokens_per_rank[r];
        generateRandomTopkIndicesLL(src_topk, r_tokens, num_experts, top_k, r);
        for (unsigned int t = 0; t < r_tokens; t++) {
            for (unsigned int k = 0; k < top_k; k++) {
                int64_t expert_id = src_topk[t * top_k + k];
                if (expert_id < 0) continue;
                int expert_rank = static_cast<int>(expert_id) / static_cast<int>(num_local_experts);
                int local_expert = static_cast<int>(expert_id) % static_cast<int>(num_local_experts);
                if (expert_rank == myRank) expected[local_expert].insert({r, static_cast<int>(t)});
            }
        }
    }

    // Scan output and match against expected
    for (unsigned int e = 0; e < num_local_experts; e++) {
        int count = tokens_per_expert[e];
        if (count < 0 || count > static_cast<int>(max_tpe)) {
            rep.error("[Rank %d] LL-EM dispatch: expert %u has invalid count %d (max %u)\n", myRank, e, count, max_tpe);
            continue;
        }
        auto found = scanExpertZone(
            recv_data,
            static_cast<int64_t>(e) * max_tpe,
            count,
            hidden,
            token_dtype,
            nRanks,
            max_tokens_per_rank,
            expected[e],
            /*skip_invalid_identity=*/false,
            "LL-EM dispatch",
            myRank,
            e,
            rep);
        for (const auto& key : expected[e]) {
            if (found.find(key) == found.end()) {
                rep.error(
                    "[Rank %d] LL-EM dispatch: expert %u: missing token (rank=%d, token=%d)\n",
                    myRank,
                    e,
                    key.first,
                    key.second);
            }
        }
    }

    delete[] tokens_per_expert;
    delete[] recv_data;
    delete[] src_topk;

    result.errors = rep.errors;
    result.passed = (rep.errors == 0);
    if (!result.passed) {
        char buf[256];
        snprintf(buf, sizeof(buf), "LL-EM dispatch validation: %d errors", rep.errors);
        result.message = buf;
    }
    return result;
}

// ==================== LL expert-major QUANT_FWD validation ====================
// Output tokens/scales are [local_expert, recv_slot, hidden/scales]. Verify
// every populated expert slot carries the exact token bytes and opaque scale row
// from its routed source token.
static ValidationResult validateDispatchOutputLLExpertMajScalesForward(
    const BenchmarkAllocState&     alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t&      dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int*            num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks
) {
    ValidationResult result = {true, 0, 0.0, ""};
    ErrorReporter rep;
    const unsigned int num_scales = static_cast<unsigned int>(dispatch_outputs.scales->sizes[2]);
    const size_t scale_bytes = tokenElemBytes(dispatch_outputs.scales->datatype);
    const size_t token_row_bytes =
        static_cast<size_t>(hidden) * tokenElemBytes(dispatch_outputs.tokens->datatype);
    const size_t* token_sizes = dispatch_outputs.tokens->sizes;
    const unsigned int slots_per_expert = static_cast<unsigned int>(token_sizes[1]);
    const size_t total_slots = static_cast<size_t>(num_local_experts) * slots_per_expert;

    std::vector<uint8_t> recv_tokens(total_slots * token_row_bytes);
    std::vector<uint8_t> recv_scales(total_slots * num_scales * scale_bytes);
    std::vector<int> received_per_expert(num_local_experts);
    void* output_tokens = nullptr;
    void* output_scales = nullptr;
    void* expert_counters = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &output_tokens));
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.scales, &output_scales));
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.expert_counters, &expert_counters));
    CUDACHECK(cudaMemcpy(recv_tokens.data(), output_tokens, recv_tokens.size(), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_scales.data(), output_scales, recv_scales.size(), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(received_per_expert.data(), expert_counters,
                         received_per_expert.size() * sizeof(int), cudaMemcpyDeviceToHost));

    std::vector<std::set<std::pair<int, int>>> expected(num_local_experts);
    std::vector<int64_t> source_topk(static_cast<size_t>(max_tokens_per_rank) * top_k);
    for (int rank = 0; rank < nRanks; ++rank) {
        generateRandomTopkIndicesLL(source_topk.data(), num_tokens_per_rank[rank],
                                    num_experts, top_k, rank);
        for (unsigned int token = 0; token < num_tokens_per_rank[rank]; ++token) {
            for (unsigned int topk = 0; topk < top_k; ++topk) {
                const int64_t expert = source_topk[token * top_k + topk];
                if (expert >= 0 && expert / static_cast<int>(num_local_experts) == myRank) {
                    expected[expert % static_cast<int>(num_local_experts)].insert(
                        {rank, static_cast<int>(token)});
                }
            }
        }
    }

    std::vector<uint8_t> expected_token(token_row_bytes);
    std::vector<uint8_t> expected_scale(num_scales * scale_bytes);
    for (unsigned int expert = 0; expert < num_local_experts; ++expert) {
        const int count = received_per_expert[expert];
        if (count < 0 || count > static_cast<int>(slots_per_expert)) {
            rep.error("[Rank %d] LL QUANT_FWD: expert %u has invalid count %d (max %u)\n",
                      myRank, expert, count, slots_per_expert);
            continue;
        }
        std::set<std::pair<int, int>> found;
        for (int slot = 0; slot < count; ++slot) {
            const size_t row = static_cast<size_t>(expert) * slots_per_expert + slot;
            const uint8_t* token_row = recv_tokens.data() + row * token_row_bytes;
            const uint8_t* scale_row = recv_scales.data() + row * num_scales * scale_bytes;
            const int source_rank = static_cast<int>(token_row[0]);
            const int source_token = static_cast<int>(token_row[1]) * 256 + token_row[2];
            if (source_rank < 0 || source_rank >= nRanks || source_token < 0 ||
                source_token >= static_cast<int>(max_tokens_per_rank)) {
                rep.error("[Rank %d] LL QUANT_FWD: expert %u slot %d has invalid identity (%d, %d)\n",
                          myRank, expert, slot, source_rank, source_token);
                continue;
            }
            const auto key = std::make_pair(source_rank, source_token);
            if (expected[expert].find(key) == expected[expert].end()) {
                rep.error("[Rank %d] LL QUANT_FWD: expert %u slot %d has unexpected token (%d, %d)\n",
                          myRank, expert, slot, source_rank, source_token);
            }
            found.insert(key);
            for (size_t byte = 0; byte < token_row_bytes; ++byte)
                expected_token[byte] = scalesForwardTokenByte(source_rank, source_token, byte);
            if (memcmp(token_row, expected_token.data(), token_row_bytes) != 0) {
                rep.error("[Rank %d] LL QUANT_FWD: expert %u slot %d token bytes differ\n",
                          myRank, expert, slot);
            }
            for (size_t scale = 0; scale < expected_scale.size(); ++scale)
                expected_scale[scale] = scalesForwardScaleByte(source_rank, source_token, scale);
            if (memcmp(scale_row, expected_scale.data(), expected_scale.size()) != 0) {
                rep.error("[Rank %d] LL QUANT_FWD: expert %u slot %d scale row differs\n",
                          myRank, expert, slot);
            }
        }
        for (const auto& key : expected[expert]) {
            if (found.find(key) == found.end()) {
                rep.error("[Rank %d] LL QUANT_FWD: expert %u is missing token (%d, %d)\n",
                          myRank, expert, key.first, key.second);
            }
        }
    }

    result.errors = rep.errors;
    result.passed = result.errors == 0;
    if (!result.passed) {
        char message[256];
        snprintf(message, sizeof(message), "LL QUANT_FWD dispatch validation: %d errors", result.errors);
        result.message = message;
    }
    return result;
}

static float dsFp8E3M4ScaleValue(
    int source_rank,
    unsigned int source_token,
    unsigned int scale_idx,
    unsigned int num_scales) {
    (void)num_scales;
    return DsFp8E3M4IdentityPattern::scaleInv(source_rank, source_token, scale_idx);
}

static int dsFp8E3M4DecodeIdentityByteFromScale(float scale_value) {
    for (unsigned int byte = 0; byte <= UINT8_MAX; ++byte) {
        if (std::abs(scale_value - DsFp8E3M4IdentityPattern::amaxForByte(byte) /
                DsFp8E3M4IdentityPattern::kFp8Max) <= DsFp8E3M4IdentityPattern::kScaleTolerance) {
            return static_cast<int>(byte);
        }
    }
    return -1;
}

// Decode an E4M3 finite FP8 byte on the host. Validation only uses positive
// finite sentinel values, but reject non-finite encodings defensively.
static bool dsFp8E3M4DecodeFinite(uint8_t bits, float* value) {
    const int sign = (bits & 0x80) ? -1 : 1;
    const int exponent = (bits >> 3) & 0xf;
    const int mantissa = bits & 0x7;
    if (exponent == 0) {
        *value = sign * std::ldexp(static_cast<float>(mantissa), -9);
        return true;
    }
    if (exponent == 0xf && mantissa == 0x7) return false;
    *value = sign * std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
    return true;
}

static bool validateDsFp8E3M4PayloadIdentity(
    const uint8_t* block, float scale_inv, int source_rank, unsigned int source_token,
    unsigned int block_index) {
    const float amax = DsFp8E3M4IdentityPattern::amax(source_rank, source_token, block_index);
    const uint32_t encoded_identity =
        DsFp8E3M4IdentityPattern::encodeIdentity(source_rank, source_token);
    bool valid = true;
    for (unsigned int element = 0; element < DS_FP8E3M4_ELEMENTS_PER_SCALE; ++element) {
        const float input_factor =
            DsFp8E3M4IdentityPattern::payloadInputFactor(encoded_identity, element);
        float fp8_value;
        // The four expected values are exactly representable and have unique
        // positive E4M3 encodings. Reject the sign bit to distinguish -0 from
        // +0, then exact value comparison validates the complete payload byte.
        bool element_valid = !(block[element] & 0x80u) &&
            dsFp8E3M4DecodeFinite(block[element], &fp8_value);
        if (element_valid) {
            element_valid = fp8_value == DsFp8E3M4IdentityPattern::kFp8Max * input_factor &&
                std::abs(fp8_value * scale_inv - amax * input_factor) <=
                    amax * DsFp8E3M4IdentityPattern::kPayloadTolerance;
        }
        valid &= element_valid;
    }
    return valid;
}

// DS_FP8E3M4 source-validation strategy:
//
// Pack rank16/token16 into a 32-bit identity and XOR-whiten it. Each 128-element
// input block repeats a 17-element pattern. The first 16 elements encode the
// complete identity as sixteen 2-bit symbols; sixteen elements are needed
// because each quantized FP8 payload value carries only one 2-bit symbol. The
// 17th element is an amax anchor, and the final repetition may be partial.
//
// Block i selects encoded identity byte (i % 4). amaxForByte() maps that byte
// to a unique BF16-exact amax, which the quantizer reports directly through
// scaleInv = amax / 448. Thus four consecutive scale blocks recover all four
// identity bytes. The FP8 payload independently repeats the complete identity
// in every block, while each 17th anchor binds that payload block to its scale.
//
// Validation decodes the first four scales into rank/token, verifies every
// scale and all 128 payload bytes against that same identity, then checks the
// decoded source against the locally generated expected (rank, token) routing.
static ValidationResult validateDispatchOutputLLExpertMajDsFp8E3M4(
    const BenchmarkAllocState&     alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t&      dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int*            num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks
) {
    ValidationResult result = {true, 0, 0.0, ""};
    ErrorReporter rep;
    const unsigned int num_scales = hidden / DS_FP8E3M4_ELEMENTS_PER_SCALE;
    const unsigned int slots_per_expert =
        static_cast<unsigned int>(dispatch_outputs.tokens->sizes[1]);
    const size_t total_slots = static_cast<size_t>(num_local_experts) * slots_per_expert;

    std::vector<uint8_t> recv_tokens(total_slots * hidden);
    std::vector<float> recv_scales(total_slots * num_scales);
    std::vector<int> received_per_expert(num_local_experts);
    void* output_tokens = nullptr;
    void* output_scales = nullptr;
    void* expert_counters = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &output_tokens));
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.scales, &output_scales));
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.expert_counters, &expert_counters));
    CUDACHECK(cudaMemcpy(recv_tokens.data(), output_tokens, recv_tokens.size(), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_scales.data(), output_scales,
                         recv_scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(received_per_expert.data(), expert_counters,
                         received_per_expert.size() * sizeof(int), cudaMemcpyDeviceToHost));

    std::vector<std::set<std::pair<int, int>>> expected(num_local_experts);
    std::vector<int64_t> source_topk(static_cast<size_t>(max_tokens_per_rank) * top_k);
    for (int rank = 0; rank < nRanks; ++rank) {
        generateRandomTopkIndicesLL(source_topk.data(), num_tokens_per_rank[rank],
                                    num_experts, top_k, rank);
        for (unsigned int token = 0; token < num_tokens_per_rank[rank]; ++token) {
            for (unsigned int topk = 0; topk < top_k; ++topk) {
                const int64_t expert = source_topk[token * top_k + topk];
                if (expert >= 0 && expert / static_cast<int>(num_local_experts) == myRank) {
                    expected[expert % static_cast<int>(num_local_experts)].insert(
                        {rank, static_cast<int>(token)});
                }
            }
        }
    }

    for (unsigned int expert = 0; expert < num_local_experts; ++expert) {
        const int count = received_per_expert[expert];
        if (count < 0 || count > static_cast<int>(slots_per_expert)) {
            rep.error("[Rank %d] LL DS_FP8E3M4: expert %u has invalid count %d (max %u)\n",
                      myRank, expert, count, slots_per_expert);
            continue;
        }
        std::set<std::pair<int, int>> found;
        for (int slot = 0; slot < count; ++slot) {
            const size_t row = static_cast<size_t>(expert) * slots_per_expert + slot;
            const uint8_t* token_row = recv_tokens.data() + row * hidden;
            const float* scale_row = recv_scales.data() + row * num_scales;
            int identity_bytes[DsFp8E3M4IdentityPattern::kIdentityScaleCount];
            bool valid_identity_prefix = true;
            for (unsigned int byte = 0; byte < DsFp8E3M4IdentityPattern::kIdentityScaleCount; ++byte) {
                identity_bytes[byte] = dsFp8E3M4DecodeIdentityByteFromScale(scale_row[byte]);
                valid_identity_prefix &= identity_bytes[byte] >= 0;
            }
            if (!valid_identity_prefix) {
                rep.error("[Rank %d] LL DS_FP8E3M4: expert %u slot %d has an invalid identity scale prefix "
                          "[%g, %g, %g, %g]\n",
                          myRank, expert, slot, scale_row[0], scale_row[1], scale_row[2], scale_row[3]);
                continue;
            }
            const uint32_t encoded_identity =
                static_cast<uint32_t>(identity_bytes[0]) |
                (static_cast<uint32_t>(identity_bytes[1]) << 8) |
                (static_cast<uint32_t>(identity_bytes[2]) << 16) |
                (static_cast<uint32_t>(identity_bytes[3]) << 24);
            const uint32_t source_identity =
                DsFp8E3M4IdentityPattern::decodeIdentity(encoded_identity);
            const int source_rank = static_cast<int>(source_identity & 0xffffu);
            const int source_token = static_cast<int>(source_identity >> 16);
            for (unsigned int scale = 0; scale < num_scales; ++scale) {
                const float expected_scale =
                    dsFp8E3M4ScaleValue(source_rank, source_token, scale, num_scales);
                if (std::abs(scale_row[scale] - expected_scale) >
                    DsFp8E3M4IdentityPattern::kScaleTolerance) {
                    rep.error("[Rank %d] LL DS_FP8E3M4: expert %u slot %d scale %u does not match source identity\n",
                              myRank, expert, slot, scale);
                }
                const uint8_t* block = token_row + scale * DS_FP8E3M4_ELEMENTS_PER_SCALE;
                if (!validateDsFp8E3M4PayloadIdentity(
                        block, scale_row[scale], source_rank, source_token, scale)) {
                    rep.error("[Rank %d] LL DS_FP8E3M4: expert %u slot %d block %u payload does not match scale identity\n",
                              myRank, expert, slot, scale);
                }
            }
            const auto source = std::make_pair(source_rank, source_token);
            if (source_rank < 0 || source_rank >= nRanks || source_token < 0 ||
                source_token >= static_cast<int>(num_tokens_per_rank[source_rank]) ||
                expected[expert].find(source) == expected[expert].end()) {
                rep.error("[Rank %d] LL DS_FP8E3M4: expert %u slot %d has unexpected source (%d, %d)\n",
                          myRank, expert, slot, source_rank, source_token);
            } else if (!found.insert(source).second) {
                rep.error("[Rank %d] LL DS_FP8E3M4: expert %u has duplicate source (%d, %d)\n",
                          myRank, expert, source_rank, source_token);
            }
        }
        for (const auto& source : expected[expert]) {
            if (found.find(source) == found.end()) {
                rep.error("[Rank %d] LL DS_FP8E3M4: expert %u is missing token (%d, %d)\n",
                          myRank, expert, source.first, source.second);
            }
        }
    }

    result.errors = rep.errors;
    result.passed = result.errors == 0;
    if (!result.passed) {
        char message[256];
        snprintf(message, sizeof(message), "LL DS_FP8E3M4 dispatch validation: %d errors", result.errors);
        result.message = message;
    }
    return result;
}

// ==================== LL rank-major DS_FP8E3M4 validation ====================
// Rank-major keeps one compacted row per (source rank, token). Decode the source
// identity from the first four generated scales, validate every FP8 payload byte
// and scale, then verify the rank-major routing metadata against the regenerated
// source top-k table.
// Rows per source rank and row width of an LL rank-major ([R, B, W]) or flat ([R * B, W]) output tensor.
static size_t llSlotsPerRank(const ncclEpTensor_t* tensor, int nRanks) {
    return tensor->ndim == 2 ? tensor->sizes[0] / static_cast<size_t>(nRanks) : tensor->sizes[1];
}

static size_t llRowWidth(const ncclEpTensor_t* tensor) {
    return tensor->sizes[tensor->ndim - 1];
}

static size_t tensorElements(const ncclEpTensor_t* tensor) {
    size_t elements = 1;
    for (unsigned int d = 0; d < tensor->ndim; d++) {
        elements *= tensor->sizes[d];
    }
    return elements;
}

// First row of each source rank's block in an LL rank-major dispatch output. Rank-major: r * max_tpr. Compact
// (g_ll_flat): the blocks are back to back from row 0 in an unspecified order, so each one is located through the
// source rank of its first row (row_source(row), -1 when it cannot be decoded); the caller then checks every row
// against its block's rank. Also checks recv_total_counter, src_rank_offsets and the -1 fill of the unused
// topk_idx rows.
// Returns the number of errors.
template <typename RowSourceFn>
static int llSourceBlockBases(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    const int32_t* recv_cnt,
    unsigned int top_k,
    int nRanks,
    size_t max_tpr,
    int myRank,
    RowSourceFn row_source,
    std::vector<size_t>* bases) {
    bases->resize(nRanks);
    for (int r = 0; r < nRanks; r++) {
        (*bases)[r] = static_cast<size_t>(r) * max_tpr;
    }
    if (!g_ll_flat) {
        return 0;
    }
    int errors = 0;
    size_t live = 0;
    for (int r = 0; r < nRanks; r++) {
        if (recv_cnt[r] < 0 || static_cast<size_t>(recv_cnt[r]) > max_tpr) {
            printf("[Rank %d] LL flat dispatch: src_rank_counters[%d]=%d is out of range\n", myRank, r, recv_cnt[r]);
            return 1;
        }
        live += static_cast<size_t>(recv_cnt[r]);
    }
    void* total_data = nullptr;
    int32_t total = -1;
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.recv_total_counter, &total_data));
    CUDACHECK(cudaMemcpy(&total, total_data, sizeof(total), cudaMemcpyDeviceToHost));
    if (total < 0 || static_cast<size_t>(total) != live) {
        printf("[Rank %d] LL flat dispatch: recv_total_counter=%d, the source counters sum to %zu\n", myRank, total,
               live);
        errors++;
    }
    std::vector<bool> seen(nRanks, false);
    int prev_rank = -1;
    for (size_t row = 0; row < live;) {
        const int r = row_source(row);
        if (r < 0 || r >= nRanks || seen[r] || recv_cnt[r] == 0) {
            printf("[Rank %d] LL flat dispatch: the block at row %zu has unexpected source rank %d\n", myRank, row, r);
            return errors + 1;
        }
        if (g_ll_rank_order && r < prev_rank) {
            printf("[Rank %d] LL compact rank-major dispatch: the block of source rank %d follows that of rank %d\n",
                   myRank, r, prev_rank);
            errors++;
        }
        prev_rank = r;
        seen[r] = true;
        (*bases)[r] = row;
        row += static_cast<size_t>(recv_cnt[r]);
    }
    std::vector<int32_t> offsets(nRanks);
    void* offsets_data = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.src_rank_offsets, &offsets_data));
    CUDACHECK(cudaMemcpy(offsets.data(), offsets_data, offsets.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int32_t prefix = 0;
    for (int r = 0; r < nRanks; r++) {
        if (g_ll_rank_order && offsets[r] != prefix) {
            printf("[Rank %d] LL compact rank-major dispatch: src_rank_offsets[%d]=%d, the counters before it "
                   "sum to %d\n",
                   myRank, r, offsets[r], prefix);
            errors++;
        }
        // Flat: the first row of the block; for a source without rows any row in [0, total].
        const bool flat_ok = recv_cnt[r] == 0
            ? offsets[r] >= 0 && static_cast<size_t>(offsets[r]) <= live
            : static_cast<size_t>(offsets[r]) == (*bases)[r];
        if (!g_ll_rank_order && !flat_ok) {
            printf("[Rank %d] LL flat dispatch: src_rank_offsets[%d]=%d, the block of %d rows starts at row %zu of "
                   "%zu\n",
                   myRank, r, offsets[r], recv_cnt[r], (*bases)[r], live);
            errors++;
        }
        prefix += recv_cnt[r];
    }
    const size_t total_entries = static_cast<size_t>(nRanks) * max_tpr * top_k;
    std::vector<int32_t> recv_idx(total_entries);
    void* idx_data = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_idx, &idx_data));
    CUDACHECK(cudaMemcpy(recv_idx.data(), idx_data, total_entries * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (size_t i = live * top_k; i < total_entries; i++) {
        if (recv_idx[i] != -1) {
            printf("[Rank %d] LL flat dispatch: topk_idx row %zu past the %zu live rows holds %d, expected -1\n",
                   myRank, i / top_k, live, recv_idx[i]);
            errors++;
            break;
        }
    }
    return errors;
}

static ValidationResult validateDispatchOutputLLRankMajDsFp8E3M4(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks) {
    ValidationResult result = {true, 0, 0.0, ""};
    ErrorReporter rep;
    const size_t max_tpr = llSlotsPerRank(dispatch_outputs.tokens, nRanks);
    const size_t total_slots = static_cast<size_t>(nRanks) * max_tpr;
    const unsigned int num_scales = hidden / DS_FP8E3M4_ELEMENTS_PER_SCALE;
    if (num_scales < DsFp8E3M4IdentityPattern::kIdentityScaleCount) {
        return {false, 1, 0.0, "LL rank-major DS_FP8E3M4 has too few scales to decode identity"};
    }

    std::vector<uint8_t> recv_tokens(total_slots * hidden);
    std::vector<float> recv_scales(total_slots * num_scales);
    std::vector<float> recv_weights(total_slots * top_k);
    std::vector<int32_t> recv_indices(total_slots * top_k);
    std::vector<int32_t> recv_counts(nRanks);
    void *tokens = nullptr, *scales = nullptr, *indices = nullptr, *counters = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &tokens));
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.scales, &scales));
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_idx, &indices));
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.src_rank_counters, &counters));
    CUDACHECK(cudaMemcpy(recv_tokens.data(), tokens, recv_tokens.size(), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_scales.data(), scales,
                         recv_scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
    readRoutingWeights(alloc, dispatch_outputs.topk_weights, recv_weights.data(), recv_weights.size());
    CUDACHECK(cudaMemcpy(recv_indices.data(), indices,
                         recv_indices.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_counts.data(), counters,
                         recv_counts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<size_t> block_base;
    rep.errors += llSourceBlockBases(
        alloc, dispatch_outputs, dispatch_layout_info, recv_counts.data(), top_k, nRanks, max_tpr, myRank,
        [&](size_t row) {
            uint32_t encoded_identity = 0;
            for (unsigned int byte = 0; byte < DsFp8E3M4IdentityPattern::kIdentityScaleCount; ++byte) {
                const int value = dsFp8E3M4DecodeIdentityByteFromScale(recv_scales[row * num_scales + byte]);
                if (value < 0) {
                    return -1;
                }
                encoded_identity |= static_cast<uint32_t>(value) << (8 * byte);
            }
            return static_cast<int>(DsFp8E3M4IdentityPattern::decodeIdentity(encoded_identity) & 0xffffu);
        },
        &block_base);

    ncclEpExpertIdKind_t kind = dispatch_layout_info.recv_topk_idx_kind;
    if (kind == NCCL_EP_EXPERT_ID_AUTO) kind = NCCL_EP_EXPERT_ID_LOCAL;
    std::vector<int64_t> source_topk(static_cast<size_t>(max_tokens_per_rank) * top_k);
    std::vector<float> source_weights(static_cast<size_t>(max_tokens_per_rank) * top_k);

    for (int source_rank = 0; source_rank < nRanks; ++source_rank) {
        generateRandomTopkIndicesLL(source_topk.data(), num_tokens_per_rank[source_rank],
                                    num_experts, top_k, source_rank);
        generateTopkWeights(source_weights.data(),
                            static_cast<size_t>(num_tokens_per_rank[source_rank]) * top_k,
                            source_rank);
        roundRoutingWeights(source_weights.data(),
                            static_cast<size_t>(num_tokens_per_rank[source_rank]) * top_k,
                            dispatch_outputs.topk_weights->datatype);
        std::set<int> expected;
        for (unsigned int token = 0; token < num_tokens_per_rank[source_rank]; ++token) {
            for (unsigned int k = 0; k < top_k; ++k) {
                const int64_t expert = source_topk[token * top_k + k];
                if (expert >= 0 && expert / static_cast<int>(num_local_experts) == myRank) {
                    expected.insert(static_cast<int>(token));
                    break;
                }
            }
        }

        const int count = recv_counts[source_rank];
        if (count != static_cast<int>(expected.size())) {
            rep.error("[Rank %d] LL RM DS_FP8E3M4: source rank %d count=%d expected=%zu\n",
                      myRank, source_rank, count, expected.size());
        }
        if (count < 0 || static_cast<size_t>(count) > max_tpr) continue;

        std::set<int> found;
        for (int slot = 0; slot < count; ++slot) {
            const size_t row = block_base[source_rank] + slot;
            const uint8_t* token_row = recv_tokens.data() + row * hidden;
            const float* scale_row = recv_scales.data() + row * num_scales;
            const float* weight_row = recv_weights.data() + row * top_k;
            const int32_t* index_row = recv_indices.data() + row * top_k;

            int identity_bytes[DsFp8E3M4IdentityPattern::kIdentityScaleCount];
            bool valid_identity_prefix = true;
            for (unsigned int byte = 0; byte < DsFp8E3M4IdentityPattern::kIdentityScaleCount; ++byte) {
                identity_bytes[byte] = dsFp8E3M4DecodeIdentityByteFromScale(scale_row[byte]);
                valid_identity_prefix &= identity_bytes[byte] >= 0;
            }
            if (!valid_identity_prefix) {
                rep.error("[Rank %d] LL RM DS_FP8E3M4: source rank %d slot %d has invalid identity scales\n",
                          myRank, source_rank, slot);
                continue;
            }
            const uint32_t encoded_identity =
                static_cast<uint32_t>(identity_bytes[0]) |
                (static_cast<uint32_t>(identity_bytes[1]) << 8) |
                (static_cast<uint32_t>(identity_bytes[2]) << 16) |
                (static_cast<uint32_t>(identity_bytes[3]) << 24);
            const uint32_t source_identity = DsFp8E3M4IdentityPattern::decodeIdentity(encoded_identity);
            const int decoded_rank = static_cast<int>(source_identity & 0xffffu);
            const int decoded_token = static_cast<int>(source_identity >> 16);
            if (decoded_rank != source_rank || decoded_token < 0 ||
                decoded_token >= static_cast<int>(num_tokens_per_rank[source_rank]) ||
                expected.find(decoded_token) == expected.end()) {
                rep.error("[Rank %d] LL RM DS_FP8E3M4: source rank %d slot %d has unexpected source (%d, %d)\n",
                          myRank, source_rank, slot, decoded_rank, decoded_token);
                continue;
            }
            if (!found.insert(decoded_token).second) {
                rep.error("[Rank %d] LL RM DS_FP8E3M4: source rank %d has duplicate token %d\n",
                          myRank, source_rank, decoded_token);
            }

            for (unsigned int scale = 0; scale < num_scales; ++scale) {
                const float expected_scale =
                    dsFp8E3M4ScaleValue(source_rank, decoded_token, scale, num_scales);
                if (std::abs(scale_row[scale] - expected_scale) >
                    DsFp8E3M4IdentityPattern::kScaleTolerance) {
                    rep.error("[Rank %d] LL RM DS_FP8E3M4: rank %d slot %d scale %u mismatch\n",
                              myRank, source_rank, slot, scale);
                }
                if (!validateDsFp8E3M4PayloadIdentity(
                        token_row + scale * DS_FP8E3M4_ELEMENTS_PER_SCALE,
                        scale_row[scale], source_rank, decoded_token, scale)) {
                    rep.error("[Rank %d] LL RM DS_FP8E3M4: rank %d slot %d block %u payload mismatch\n",
                              myRank, source_rank, slot, scale);
                }
            }

            for (unsigned int k = 0; k < top_k; ++k) {
                const int64_t expert = source_topk[static_cast<size_t>(decoded_token) * top_k + k];
                int32_t expected_idx = -1;
                if (expert >= 0 && expert / static_cast<int>(num_local_experts) == myRank) {
                    expected_idx = kind == NCCL_EP_EXPERT_ID_GLOBAL
                        ? static_cast<int32_t>(expert)
                        : static_cast<int32_t>(expert % num_local_experts);
                }
                if (index_row[k] != expected_idx) {
                    rep.error("[Rank %d] LL RM DS_FP8E3M4: rank %d token %d topk[%u] idx=%d expected=%d\n",
                              myRank, source_rank, decoded_token, k, index_row[k], expected_idx);
                }
                const float expected_weight =
                    source_weights[static_cast<size_t>(decoded_token) * top_k + k];
                if (std::abs(weight_row[k] - expected_weight) > 1e-5f * expected_weight) {
                    rep.error("[Rank %d] LL RM DS_FP8E3M4: rank %d token %d weight[%u] mismatch\n",
                              myRank, source_rank, decoded_token, k);
                }
            }
        }
        if (found != expected) {
            rep.error("[Rank %d] LL RM DS_FP8E3M4: source rank %d received token set differs\n",
                      myRank, source_rank);
        }
    }

    result.errors = rep.errors;
    result.passed = result.errors == 0;
    if (!result.passed) result.message = "LL rank-major DS_FP8E3M4 dispatch validation failed";
    return result;
}

// ==================== LL rank-major QUANT_FWD validation ====================
// Rank-major stores received rows contiguously by source rank.  The recipe is
// pure byte forwarding, so validate both the packed token row and opaque scale
// row without interpreting either quantized format.
static ValidationResult validateDispatchOutputLLRankMajScalesForward(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks) {
    ValidationResult result = {true, 0, 0.0, ""};
    ErrorReporter rep;
    const size_t max_tpr = llSlotsPerRank(dispatch_outputs.tokens, nRanks);
    const size_t total_slots = static_cast<size_t>(nRanks) * max_tpr;
    const size_t num_scales = llRowWidth(dispatch_outputs.scales);
    const size_t scale_bytes = tokenElemBytes(dispatch_outputs.scales->datatype);
    const size_t token_row_bytes =
        static_cast<size_t>(hidden) * tokenElemBytes(dispatch_outputs.tokens->datatype);
    std::vector<uint8_t> recv_tokens(total_slots * token_row_bytes);
    std::vector<uint8_t> recv_scales(total_slots * num_scales * scale_bytes);
    std::vector<int32_t> recv_counts(nRanks);
    void *tokens = nullptr, *scales = nullptr, *counters = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &tokens));
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.scales, &scales));
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.src_rank_counters, &counters));
    CUDACHECK(cudaMemcpy(recv_tokens.data(), tokens, recv_tokens.size(), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_scales.data(), scales, recv_scales.size(), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_counts.data(), counters, recv_counts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<size_t> block_base;
    rep.errors += llSourceBlockBases(
        alloc, dispatch_outputs, dispatch_layout_info, recv_counts.data(), top_k, nRanks, max_tpr, myRank,
        [&](size_t row) { return static_cast<int>(recv_tokens[row * token_row_bytes]); }, &block_base);

    std::vector<int64_t> source_topk(static_cast<size_t>(max_tokens_per_rank) * top_k);
    std::vector<uint8_t> expected_token(token_row_bytes);
    std::vector<uint8_t> expected_scale(num_scales * scale_bytes);
    for (int source_rank = 0; source_rank < nRanks; ++source_rank) {
        generateRandomTopkIndicesLL(source_topk.data(), num_tokens_per_rank[source_rank], num_experts,
                                    top_k, source_rank);
        std::set<int> expected;
        for (unsigned int token = 0; token < num_tokens_per_rank[source_rank]; ++token) {
            for (unsigned int k = 0; k < top_k; ++k) {
                const int64_t expert = source_topk[token * top_k + k];
                if (expert >= 0 && expert / static_cast<int>(num_local_experts) == myRank) {
                    expected.insert(static_cast<int>(token));
                    break;
                }
            }
        }
        if (recv_counts[source_rank] != static_cast<int32_t>(expected.size())) {
            rep.error("[Rank %d] LL RM QUANT_FWD: source rank %d count=%d expected=%zu\n",
                      myRank, source_rank, recv_counts[source_rank], expected.size());
        }
        if (recv_counts[source_rank] < 0 || static_cast<size_t>(recv_counts[source_rank]) > max_tpr) continue;
        std::set<int> found;
        for (int slot = 0; slot < recv_counts[source_rank]; ++slot) {
            const size_t row = block_base[source_rank] + slot;
            const uint8_t* token_row = recv_tokens.data() + row * token_row_bytes;
            const uint8_t* scale_row = recv_scales.data() + row * num_scales * scale_bytes;
            const int decoded_rank = token_row[0];
            const int decoded_token = static_cast<int>(token_row[1]) * 256 + token_row[2];
            if (decoded_rank != source_rank || decoded_token < 0 ||
                decoded_token >= static_cast<int>(num_tokens_per_rank[source_rank])) {
                rep.error("[Rank %d] LL RM QUANT_FWD: rank %d slot %d invalid identity (%d, %d)\n",
                          myRank, source_rank, slot, decoded_rank, decoded_token);
                continue;
            }
            found.insert(decoded_token);
            for (size_t byte = 0; byte < token_row_bytes; ++byte)
                expected_token[byte] = scalesForwardTokenByte(source_rank, decoded_token, byte);
            for (size_t b = 0; b < expected_scale.size(); ++b)
                expected_scale[b] = scalesForwardScaleByte(source_rank, decoded_token, b);
            if (memcmp(token_row, expected_token.data(), token_row_bytes) != 0)
                rep.error("[Rank %d] LL RM QUANT_FWD: rank %d slot %d token bytes differ\n",
                          myRank, source_rank, slot);
            if (memcmp(scale_row, expected_scale.data(), expected_scale.size()) != 0)
                rep.error("[Rank %d] LL RM QUANT_FWD: rank %d slot %d scale bytes differ\n",
                          myRank, source_rank, slot);
        }
        if (found != expected)
            rep.error("[Rank %d] LL RM QUANT_FWD: source rank %d received token set differs\n",
                      myRank, source_rank);
    }
    result.errors = rep.errors;
    result.passed = rep.errors == 0;
    if (!result.passed) result.message = "LL rank-major scales-forward dispatch validation failed";
    return result;
}

// ==================== LL rank-major dispatch validation ====================
// Output: 3D [nRanks, max_dispatch_tokens_per_rank, hidden], one slot per received token packed by source rank.
// outputs[1] = recv_topk_weights [nRanks, max_tpr, top_k]: all top-k weights from the source token.
// outputs[2] = recv_topk_idx     [nRanks, max_tpr, top_k]: LOCAL (default) or GLOBAL expert id if
//                                                        routed to myRank, or -1. Numbering is selected
//                                                        by dispatch_layout_info.recv_topk_idx_kind.
// Slots within each rank's block are contiguous from index 0; first invalid slot ends the block.
static ValidationResult validateDispatchOutputLLRankMaj(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks,
    ncclDataType_t token_dtype = ncclBfloat16) {
    ValidationResult result = {true, 0, 0.0, ""};
    int errors = 0;
    const int max_errors_to_print = 10;
    int errors_printed = 0;

    const size_t max_tpr = llSlotsPerRank(dispatch_outputs.tokens, nRanks);
    const size_t total_slots = static_cast<size_t>(nRanks) * max_tpr;
    size_t eb = tokenElemBytes(token_dtype);

    char* recv_data = new char[total_slots * hidden * eb];
    float* recv_wgt = new float[total_slots * top_k];
    int32_t* recv_idx = new int32_t[total_slots * top_k];
    int32_t* recv_cnt = new int32_t[(size_t)nRanks];

    void *out0_data, *out2_data, *local0_data;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &out0_data));
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_idx, &out2_data));
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.src_rank_counters, &local0_data));
    CUDACHECK(cudaMemcpy(recv_data, out0_data, total_slots * hidden * eb, cudaMemcpyDeviceToHost));
    readRoutingWeights(alloc, dispatch_outputs.topk_weights, recv_wgt, total_slots * top_k);
    CUDACHECK(cudaMemcpy(recv_idx, out2_data, total_slots * top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_cnt, local0_data, (size_t)nRanks * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int64_t* src_topk = new int64_t[max_tokens_per_rank * top_k];
    float* src_wgt = new float[max_tokens_per_rank * top_k];

    std::vector<size_t> block_base;
    errors += llSourceBlockBases(
        alloc, dispatch_outputs, dispatch_layout_info, recv_cnt, top_k, nRanks, max_tpr, myRank,
        [&](size_t row) {
            int source_rank = -1, token_id = -1;
            const bool valid = extractTokenIdentity(
                recv_data, row * hidden, hidden, token_dtype, nRanks, max_tokens_per_rank, &source_rank, &token_id);
            return valid ? source_rank : -1;
        },
        &block_base);

    for (int r = 0; r < nRanks; r++) {
        unsigned int r_tokens = num_tokens_per_rank[r];
        // Regenerate expected topk indices and weights for rank r (must match initializeValidationData)
        generateRandomTopkIndicesLL(src_topk, r_tokens, num_experts, top_k, r);
        generateTopkWeights(src_wgt, static_cast<size_t>(r_tokens) * top_k, r);
        roundRoutingWeights(src_wgt, static_cast<size_t>(r_tokens) * top_k,
                            dispatch_outputs.topk_weights->datatype);

        // Build ordered list of tokens from rank r that map at least one expert to myRank
        std::vector<int> expected_tokens;
        for (unsigned int t = 0; t < r_tokens; t++) {
            for (unsigned int k = 0; k < top_k; k++) {
                int64_t eid = src_topk[t * top_k + k];
                if (eid >= 0 && (int)(eid / num_local_experts) == myRank) {
                    expected_tokens.push_back((int)t);
                    break;
                }
            }
        }

        // Scan exactly recv_cnt[r] slots — the authoritative count written by the dispatch kernel.
        const int expected_slot_count = recv_cnt[r];
        if (expected_slot_count < 0 || static_cast<size_t>(expected_slot_count) > max_tpr) {
            if (errors_printed++ < max_errors_to_print) {
                printf("[Rank %d] LL-RM dispatch: rank %d count %d is out of range\n", myRank, r,
                       expected_slot_count);
            }
            errors++;
            continue;
        }
        int slot_count = 0;
        std::set<int> found_tokens;

        for (int s = 0; s < expected_slot_count; s++) {
            unsigned int slot = (unsigned)block_base[r] + (unsigned)s;
            size_t row_elem_offset = static_cast<size_t>(slot) * hidden;
            const int32_t* idx = recv_idx + slot * top_k;
            const float* wgt = recv_wgt + slot * top_k;

            int source_rank = -1, token_id = -1;
            if (!extractTokenIdentity(
                    recv_data,
                    row_elem_offset,
                    hidden,
                    token_dtype,
                    nRanks,
                    max_tokens_per_rank,
                    &source_rank,
                    &token_id)) {
                if (errors_printed++ < max_errors_to_print)
                    printf("[Rank %d] LL-RM dispatch: rank %d slot %d: invalid token identity\n", myRank, r, s);
                errors++;
                continue;
            }
            slot_count++;

            if (source_rank != r) {
                if (errors_printed++ < max_errors_to_print)
                    printf("[Rank %d] LL-RM dispatch: rank %d slot %u: wrong source rank %d\n", myRank, r, s,
                           source_rank);
                errors++;
                continue;
            }
            if (!verifyTokenIntegrity(recv_data, row_elem_offset, hidden, token_dtype)) {
                if (errors_printed++ < max_errors_to_print)
                    printf("[Rank %d] LL-RM dispatch: rank %d slot %u (token %d): data corruption\n", myRank, r, s,
                           token_id);
                errors++;
            }

            // Verify recv_topk_idx: LOCAL or GLOBAL expert id for experts on myRank, -1 otherwise.
            // Mirrors the kernel's resolution: AUTO collapses to LOCAL.
            ncclEpExpertIdKind_t kind = dispatch_layout_info.recv_topk_idx_kind;
            if (kind == NCCL_EP_EXPERT_ID_AUTO) kind = NCCL_EP_EXPERT_ID_LOCAL;
            for (unsigned int k = 0; k < top_k; k++) {
                int64_t eid = src_topk[token_id * top_k + k];
                int32_t expected_idx;
                if (eid < 0) {
                    expected_idx = -1;
                } else {
                    int expert_rank = (int)(eid / num_local_experts);
                    if (expert_rank != myRank) {
                        expected_idx = (int32_t)-1;
                    } else if (kind == NCCL_EP_EXPERT_ID_GLOBAL) {
                        expected_idx = (int32_t)eid;
                    } else {
                        expected_idx = (int32_t)(eid % num_local_experts);
                    }
                }
                if (idx[k] != expected_idx) {
                    if (errors_printed++ < max_errors_to_print)
                        printf(
                            "[Rank %d] LL-RM dispatch: rank %d slot %u token %d: topk[%u] idx=%d expected=%d "
                            "(kind=%d)\n",
                            myRank,
                            r,
                            s,
                            token_id,
                            k,
                            idx[k],
                            expected_idx,
                            (int)kind);
                    errors++;
                }
            }

            // Verify recv_topk_weights: should exactly match source weights (float, no precision loss)
            for (unsigned int k = 0; k < top_k; k++) {
                float expected_w = src_wgt[token_id * top_k + k];
                if (std::abs(wgt[k] - expected_w) > 1e-5f * expected_w) {
                    if (errors_printed++ < max_errors_to_print)
                        printf("[Rank %d] LL-RM dispatch: rank %d slot %u token %d: weight[%u]=%.6f expected=%.6f\n",
                               myRank, r, s, token_id, k, wgt[k], expected_w);
                    errors++;
                }
            }

            found_tokens.insert(token_id);
        }

        // Verify token count: recv_cnt[r] must match expected
        if (expected_slot_count != (int)expected_tokens.size()) {
            if (errors_printed++ < max_errors_to_print)
                printf("[Rank %d] LL-RM dispatch: rank %d: recv_cnt=%d, expected %d\n", myRank, r, expected_slot_count,
                       (int)expected_tokens.size());
            errors++;
        } else if (slot_count != expected_slot_count) {
            if (errors_printed++ < max_errors_to_print)
                printf("[Rank %d] LL-RM dispatch: rank %d: decoded %d valid slots of %d\n", myRank, r, slot_count,
                       expected_slot_count);
            errors++;
        }

        // Verify coverage: all expected tokens were received
        for (int t : expected_tokens) {
            if (found_tokens.find(t) == found_tokens.end()) {
                if (errors_printed++ < max_errors_to_print)
                    printf("[Rank %d] LL-RM dispatch: rank %d: missing token %d\n", myRank, r, t);
                errors++;
            }
        }
    }

    delete[] src_wgt;
    delete[] src_topk;
    delete[] recv_cnt;
    delete[] recv_idx;
    delete[] recv_wgt;
    delete[] recv_data;

    result.errors = errors;
    result.passed = (errors == 0);
    if (!result.passed) {
        char buf[256];
        snprintf(buf, sizeof(buf), "LL-RM dispatch: %d errors", errors);
        result.message = buf;
    }
    return result;
}

// ==================== LL rank-major pre-reduction ====================
// Multiplies each received expert output slot by the per-rank weight sum before combine.
// The rank-major combine kernel uses weight=1; the caller is responsible for applying
// the weights so that combined[t] = sum_R(weight_sum_R * expert_output_R).
//
// For each valid slot s from source rank r:
//   weight_sum = sum of recv_topk_weights[slot, k] for all k where recv_topk_idx[slot, k] >= 0
//   expert_outputs[slot] *= weight_sum
//
// Uses RECV_RANK_COUNTER_DEVICE (local_tensors[0]) as the authoritative per-rank slot count.
static void preReduceRankMajor(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    const ncclEpCombineInputs_t& combine_inputs,
    unsigned int top_k,
    int nRanks,
    ncclDataType_t token_dtype = ncclBfloat16) {
    // size_t: nRanks * max_tpr * hidden passes 2^32 at the large batch sizes, and a 32-bit
    // product here under-allocates eo_host while the loop below still walks the full extent.
    const size_t max_tpr = llSlotsPerRank(dispatch_outputs.tokens, nRanks);
    const size_t hidden = llRowWidth(dispatch_outputs.tokens);
    const size_t total_slots = static_cast<size_t>(nRanks) * max_tpr;
    size_t eb = tokenElemBytes(token_dtype);

    void *out2_data, *local0_data;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_idx, &out2_data));
    NCCLCHECK(epGetTensorData(alloc, dispatch_layout_info.src_rank_counters, &local0_data));

    float* recv_wgt = new float[total_slots * top_k];
    int32_t* recv_idx = new int32_t[total_slots * top_k];
    int32_t* recv_cnt = new int32_t[nRanks];
    readRoutingWeights(alloc, dispatch_outputs.topk_weights, recv_wgt, total_slots * top_k);
    CUDACHECK(cudaMemcpy(recv_idx, out2_data, total_slots * top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(recv_cnt, local0_data, (size_t)nRanks * sizeof(int32_t), cudaMemcpyDeviceToHost));

    void* eo_data;
    NCCLCHECK(epGetTensorData(alloc, combine_inputs.tokens, &eo_data));
    const size_t data_bytes = total_slots * hidden * eb;
    char* eo_host = new char[data_bytes];
    CUDACHECK(cudaMemcpy(eo_host, eo_data, data_bytes, cudaMemcpyDeviceToHost));

    // Compact layout (g_ll_flat): the blocks cover rows [0, sum of the counts), whatever their order.
    size_t flat_base = 0;
    for (int r = 0; r < nRanks; r++) {
        // A count past max_tpr would take slot beyond total_slots and walk off eo_host.
        if (recv_cnt[r] < 0 || static_cast<size_t>(recv_cnt[r]) > max_tpr) {
            printf(
                "Failed: src_rank_counters[%d]=%d exceeds %zu slots per rank %s:%d\n",
                r,
                recv_cnt[r],
                max_tpr,
                __FILE__,
                __LINE__);
            exit(EXIT_FAILURE);
        }
        for (int s = 0; s < recv_cnt[r]; s++) {
            const size_t slot = (g_ll_flat ? flat_base : static_cast<size_t>(r) * max_tpr) + static_cast<size_t>(s);
            float weight_sum = 0.0f;
            for (unsigned int k = 0; k < top_k; k++) {
                if (recv_idx[slot * top_k + k] >= 0) weight_sum += recv_wgt[slot * top_k + k];
            }
            for (size_t h = 0; h < hidden; h++) {
                const size_t idx = slot * hidden + h;
                float val = tokenElemToFloat(eo_host, idx, token_dtype);
                floatToTokenElem(eo_host, idx, val * weight_sum, token_dtype);
            }
        }
        flat_base += static_cast<size_t>(recv_cnt[r]);
    }

    CUDACHECK(cudaMemcpy(eo_data, eo_host, data_bytes, cudaMemcpyHostToDevice));

    delete[] eo_host;
    delete[] recv_cnt;
    delete[] recv_idx;
    delete[] recv_wgt;
}

// ==================== HT QUANT_FWD dispatch byte-equality validation ====================
// Tokens and scales are opaque physical rows. For each valid recv slot we recover the
// source (rank, token) from the first three token bytes, then memcmp the full token byte row and the
// full scale row against the deterministic byte recompute. Routing replay
// (generateTopkIndicesHT) gives the expected (rank, token, local expert) rows for expert-major output;
// FLAT output has one row per (rank, token), represented by local expert -1.
// Mirrors validateDispatchOutputHTFlat's valid-slot scan via recv_topk_idx.
static ValidationResult validateDispatchOutputHTScalesForward(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks,
    const int64_t* meta_expert_counts_padded = nullptr,
    const int64_t* meta_expert_offsets = nullptr) {
    ValidationResult result = {true, 0, 0.0, ""};
    ErrorReporter rep;

    const unsigned int numScales = static_cast<unsigned int>(dispatch_outputs.scales->sizes[1]);
    const size_t scale_bytes = tokenElemBytes(dispatch_outputs.scales->datatype);
    const size_t token_row_bytes =
        static_cast<size_t>(hidden) * tokenElemBytes(dispatch_outputs.tokens->datatype);

    const size_t* out0_sizes = dispatch_outputs.tokens->sizes;
    unsigned int buf_rows = out0_sizes[0];

    size_t recv_tok_size = static_cast<size_t>(buf_rows) * token_row_bytes;
    uint8_t* recv_tok = new uint8_t[recv_tok_size];
    void* recv_tokens = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &recv_tokens));
    CUDACHECK(
        cudaMemcpy(recv_tok, recv_tokens, recv_tok_size * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    // Recv opaque scale payload bytes.
    size_t recv_sf_size = static_cast<size_t>(buf_rows) * numScales * scale_bytes;
    uint8_t* recv_sf_raw = new uint8_t[recv_sf_size];
    void* recv_scales = nullptr;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.scales, &recv_scales));
    CUDACHECK(
        cudaMemcpy(recv_sf_raw, recv_scales, recv_sf_size, cudaMemcpyDeviceToHost));

    const bool expert_major = meta_expert_counts_padded != nullptr && meta_expert_offsets != nullptr;
    std::vector<int> slot_expert(buf_rows, -1);
    bool* valid_slot = new bool[buf_rows]();
    std::vector<int64_t> recv_topk_idx;
    if (expert_major) {
        for (unsigned int e = 0; e < num_local_experts; ++e) {
            const int64_t begin = meta_expert_offsets[e];
            const int64_t end = begin + meta_expert_counts_padded[e];
            for (int64_t j = begin; j < end && j < static_cast<int64_t>(buf_rows); ++j) {
                slot_expert[j] = static_cast<int>(e);
                const uint8_t* row = recv_tok + static_cast<size_t>(j) * token_row_bytes;
                valid_slot[j] =
                    std::any_of(row, row + token_row_bytes, [](uint8_t value) { return value != 0; });
            }
        }
    } else if (dispatch_outputs.topk_idx != nullptr) {
        recv_topk_idx.resize(static_cast<size_t>(buf_rows) * top_k);
        void* output_indices = nullptr;
        NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_idx, &output_indices));
        CUDACHECK(cudaMemcpy(
            recv_topk_idx.data(),
            output_indices,
            static_cast<size_t>(buf_rows) * top_k * sizeof(int64_t),
            cudaMemcpyDeviceToHost));
        for (unsigned int j = 0; j < buf_rows; j++) {
            for (unsigned int k = 0; k < top_k; k++) {
                if (recv_topk_idx[j * top_k + k] >= 0) {
                    valid_slot[j] = true;
                    break;
                }
            }
        }
    } else {
        for (unsigned int j = 0; j < buf_rows; j++) valid_slot[j] = true;
    }

    // Include every local expert copy in the routing replay, independently of optional weights.
    // FLAT rows use expert -1 so multiple local routes still require only one received row.
    using RowKey = std::tuple<int, int, int>;
    std::vector<std::vector<int64_t>> topk_by_rank(nRanks);
    std::vector<std::vector<float>> weights_by_rank(nRanks);
    std::set<RowKey> expected;
    for (int r = 0; r < nRanks; r++) {
        unsigned int r_tokens = num_tokens_per_rank[r];
        topk_by_rank[r].resize(static_cast<size_t>(r_tokens) * top_k);
        generateTopkIndicesHT(topk_by_rank[r].data(), r_tokens, num_experts, top_k, r);
        weights_by_rank[r].resize(static_cast<size_t>(r_tokens) * top_k);
        generateTopkWeights(weights_by_rank[r].data(), weights_by_rank[r].size(), r);
        for (unsigned int t = 0; t < r_tokens; t++) {
            for (unsigned int k = 0; k < top_k; k++) {
                int64_t expert_id = topk_by_rank[r][static_cast<size_t>(t) * top_k + k];
                int expert_rank = static_cast<int>(expert_id) / static_cast<int>(num_local_experts);
                if (expert_rank == myRank) {
                    const int local_expert = expert_major
                        ? static_cast<int>(expert_id % num_local_experts) : -1;
                    expected.emplace(r, static_cast<int>(t), local_expert);
                    if (!expert_major) break;
                }
            }
        }
    }

    // recv_topk_weights [buf_rows, top_k] (FLAT shape): same check as the bf16 HT
    // validator -- quantizing the tokens must leave the fp32 weights untouched.
    float* recv_topk_w = nullptr;
    if (dispatch_outputs.topk_weights != nullptr && dispatch_outputs.topk_weights->ndim == 2) {
        void* outw_data = nullptr;
        NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_weights, &outw_data));
        if (outw_data != nullptr) {
            recv_topk_w = new float[static_cast<size_t>(buf_rows) * top_k];
            CUDACHECK(cudaMemcpy(
                recv_topk_w,
                outw_data,
                static_cast<size_t>(buf_rows) * top_k * sizeof(float),
                cudaMemcpyDeviceToHost));
        }
    }
    // Expert-major: 1-D [buf_rows] weights, one per slot; slot -> local expert via the
    // zone table (meta offsets/counts), then the same source comparison.
    float* recv_w_em = nullptr;
    if (dispatch_outputs.topk_weights != nullptr && dispatch_outputs.topk_weights->ndim == 1 &&
        expert_major) {
        void* outw_data = nullptr;
        NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_weights, &outw_data));
        if (outw_data != nullptr) {
            recv_w_em = new float[buf_rows];
            CUDACHECK(cudaMemcpy(recv_w_em, outw_data, static_cast<size_t>(buf_rows) * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        }
    }

    if (!expert_major && dispatch_outputs.topk_idx != nullptr) {
        std::fill(valid_slot, valid_slot + buf_rows, false);
        const unsigned int populated = std::min<unsigned int>(buf_rows, expected.size());
        for (unsigned int j = 0; j < populated; ++j) valid_slot[j] = true;
    }

    // Per valid slot: decode identity from token bytes 0-2, memcmp token + scale rows.
    std::set<RowKey> found;
    std::vector<uint8_t> exp_tok(token_row_bytes);
    std::vector<uint8_t> exp_sf(numScales * scale_bytes);
    for (unsigned int j = 0; j < buf_rows; j++) {
        if (!valid_slot[j]) continue;

        const uint8_t* tok_row = recv_tok + static_cast<size_t>(j) * token_row_bytes;
        const uint8_t* sf_row = recv_sf_raw + static_cast<size_t>(j) * numScales * scale_bytes;

        // Identity is in the first 3 bytes of the token row.
        int src_rank = static_cast<int>(tok_row[0]);
        int token_id = static_cast<int>(tok_row[1]) * 256 + static_cast<int>(tok_row[2]);

        if (src_rank < 0 || src_rank >= nRanks || token_id < 0 || token_id >= static_cast<int>(max_tokens_per_rank)) {
            rep.error(
                "[Rank %d] QUANT_FWD dispatch: slot %u: invalid identity (rank=%d, token=%d)\n",
                myRank,
                j,
                src_rank,
                token_id);
            continue;
        }

        const auto key = std::make_tuple(src_rank, token_id, slot_expert[j]);
        if (expected.find(key) == expected.end()) {
            rep.error(
                "[Rank %d] QUANT_FWD dispatch: slot %u: unexpected token (rank=%d, token=%d, local_expert=%d)\n",
                myRank,
                j,
                src_rank,
                token_id,
                slot_expert[j]);
        }
        found.insert(key);

        if (recv_topk_w != nullptr && token_id < static_cast<int>(num_tokens_per_rank[src_rank])) {
            checkHTFlatRecvWeights(
                rep, "HT QUANT_FWD dispatch", myRank, j, src_rank, token_id,
                topk_by_rank[src_rank].data() + static_cast<size_t>(token_id) * top_k,
                weights_by_rank[src_rank].data() + static_cast<size_t>(token_id) * top_k,
                recv_topk_w + static_cast<size_t>(j) * top_k,
                recv_topk_idx.empty() ? nullptr : recv_topk_idx.data() + static_cast<size_t>(j) * top_k,
                dispatch_layout_info.recv_topk_idx_kind, top_k, num_local_experts);
        }
        if (recv_w_em != nullptr && slot_expert[j] >= 0 && token_id < static_cast<int>(num_tokens_per_rank[src_rank])) {
            checkHTExpertMajorRecvWeight(
                rep, "HT QUANT_FWD dispatch", myRank, j, src_rank, token_id,
                topk_by_rank[src_rank].data() + static_cast<size_t>(token_id) * top_k,
                weights_by_rank[src_rank].data() + static_cast<size_t>(token_id) * top_k,
                recv_w_em[j], static_cast<unsigned int>(slot_expert[j]), top_k, num_local_experts);
        }

        // Recompute and byte-compare the full token row.
        for (size_t byte = 0; byte < token_row_bytes; byte++)
            exp_tok[byte] = scalesForwardTokenByte(src_rank, static_cast<unsigned>(token_id), byte);
        if (memcmp(tok_row, exp_tok.data(), token_row_bytes) != 0) {
            size_t bad = 0;
            for (; bad < token_row_bytes; bad++)
                if (tok_row[bad] != exp_tok[bad]) break;
            rep.error(
                "[Rank %d] QUANT_FWD dispatch: slot %u (rank=%d, token=%d): token mismatch "
                "at byte=%zu (got 0x%02x exp 0x%02x)\n",
                myRank,
                j,
                src_rank,
                token_id,
                bad,
                tok_row[bad],
                exp_tok[bad]);
        }

        for (size_t b = 0; b < exp_sf.size(); b++)
            exp_sf[b] = scalesForwardScaleByte(src_rank, static_cast<unsigned>(token_id), b);
        if (memcmp(sf_row, exp_sf.data(), exp_sf.size()) != 0) {
            unsigned int bad = 0;
            for (; bad < exp_sf.size(); bad++)
                if (sf_row[bad] != exp_sf[bad]) break;
            rep.error(
                "[Rank %d] QUANT_FWD dispatch: slot %u (rank=%d, token=%d): scale mismatch "
                "at byte=%u (got 0x%02x exp 0x%02x)\n",
                myRank,
                j,
                src_rank,
                token_id,
                bad,
                static_cast<unsigned>(sf_row[bad]),
                static_cast<unsigned>(exp_sf[bad]));
        }
    }

    for (const auto& key : expected) {
        if (found.find(key) == found.end()) {
            rep.error("[Rank %d] HT QUANT_FWD dispatch: missing token (rank=%d, token=%d, local_expert=%d)\n",
                      myRank, std::get<0>(key), std::get<1>(key), std::get<2>(key));
        }
    }

    delete[] recv_w_em;
    delete[] recv_topk_w;
    delete[] valid_slot;
    delete[] recv_sf_raw;
    delete[] recv_tok;

    result.errors = rep.errors;
    result.passed = (rep.errors == 0);
    if (!result.passed) {
        char buf[256];
        snprintf(buf, sizeof(buf), "HT scales-forward dispatch validation: %d errors", rep.errors);
        result.message = buf;
    }
    return result;
}

// ==================== HT FLAT dispatch validation ====================
// Output: 2D [nRanks*max_tokens_per_rank, hidden]; row valid iff any recv_topk_idx[k] >= 0.
// FIXME: ncclEpHandleGetNumRecvTokens returns buffer max, not actual count -- scan recv_topk_idx as workaround.
// recv_topk_idx numbering: LOCAL (default) or GLOBAL per dispatch_layout_info.recv_topk_idx_kind.
static ValidationResult validateDispatchOutputHTFlat(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks,
    ncclDataType_t token_dtype = ncclBfloat16) {
    ValidationResult result = {true, 0, 0.0, ""};
    int errors = 0;
    const int max_errors_to_print = 10;
    int errors_printed = 0;

    const size_t* out0_sizes = dispatch_outputs.tokens->sizes;
    unsigned int buf_rows = out0_sizes[0];

    // recv_topk_idx numbering. Mirrors the kernel's AUTO -> LOCAL collapse.
    ncclEpExpertIdKind_t kind = dispatch_layout_info.recv_topk_idx_kind;
    if (kind == NCCL_EP_EXPERT_ID_AUTO) kind = NCCL_EP_EXPERT_ID_LOCAL;

    // Deterministic per-source routing. Built up-front so we can derive the
    // actual populated recv range (expected.size()) and bound the scan to it.
    // For HT/Eager mode (max_recv_tokens_per_rank = AUTO), the library only
    // writes recv_topk_idx / recv_data for [0, actual_recv).
    // The trailing [actual_recv, buf_rows) is undefined and should be ignored.
    std::vector<std::vector<int64_t>> topk_by_rank(nRanks);
    // Source-side topk_weights are deterministic per rank (mt19937(42 + rank),
    // see initializeValidationData); regenerate them so recv_topk_weights can be
    // validated exactly (float transport, no precision loss).
    std::vector<std::vector<float>> weights_by_rank(nRanks);
    std::set<std::pair<int, int>> expected;
    for (int r = 0; r < nRanks; r++) {
        unsigned int r_tokens = num_tokens_per_rank[r];
        topk_by_rank[r].resize(static_cast<size_t>(r_tokens) * top_k);
        generateTopkIndicesHT(topk_by_rank[r].data(), r_tokens, num_experts, top_k, r);
        weights_by_rank[r].resize(static_cast<size_t>(r_tokens) * top_k);
        generateTopkWeights(weights_by_rank[r].data(), weights_by_rank[r].size(), r);
        for (unsigned int t = 0; t < r_tokens; t++) {
            for (unsigned int k = 0; k < top_k; k++) {
                int64_t expert_id = topk_by_rank[r][static_cast<size_t>(t) * top_k + k];
                int expert_rank = static_cast<int>(expert_id) / static_cast<int>(num_local_experts);
                if (expert_rank == myRank) {
                    expected.insert({r, static_cast<int>(t)});
                    break;
                }
            }
        }
    }
    const unsigned int actual_recv = static_cast<unsigned int>(expected.size());
    // recv_x must be sufficient to cover the actual recv count (expected.size()).
    if (buf_rows < actual_recv) {
        result.passed = false;
        result.errors = 1;
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "HT dispatch: recv buffer undersized: buf_rows=%u < expected actual_recv=%u",
                 buf_rows, actual_recv);
        result.message = msg;
        printf("[Rank %d] %s\n", myRank, msg);
        return result;
    }
    const unsigned int scan_rows = actual_recv;

    size_t recv_size = static_cast<size_t>(buf_rows) * hidden;
    size_t eb = tokenElemBytes(token_dtype);
    char* recv_data = new char[recv_size * eb];
    void* output0_data;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &output0_data));
    CUDACHECK(cudaMemcpy(recv_data, output0_data, recv_size * eb, cudaMemcpyDeviceToHost));

    bool* valid_slot = new bool[buf_rows]();
    int64_t* recv_topk_idx = new int64_t[static_cast<size_t>(buf_rows) * top_k];
    void* output2_data;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_idx, &output2_data));
    CUDACHECK(cudaMemcpy(
        recv_topk_idx,
        output2_data,
        static_cast<size_t>(buf_rows) * top_k * sizeof(int64_t),
        cudaMemcpyDeviceToHost));
    for (unsigned int j = 0; j < scan_rows; j++) {
        for (unsigned int k = 0; k < top_k; k++) {
            if (recv_topk_idx[j * top_k + k] >= 0) {
                valid_slot[j] = true;
                break;
            }
        }
    }

    // recv_topk_weights [buf_rows, top_k]: match against regenerated source
    // weights (kernel emits them in ascending local-expert order).
    ErrorReporter weight_rep(max_errors_to_print);
    float* recv_topk_w = nullptr;
    if (dispatch_outputs.topk_weights != nullptr) {
        recv_topk_w = new float[static_cast<size_t>(buf_rows) * top_k];
        void* outw_data;
        NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_weights, &outw_data));
        CUDACHECK(cudaMemcpy(
            recv_topk_w,
            outw_data,
            static_cast<size_t>(buf_rows) * top_k * sizeof(float),
            cudaMemcpyDeviceToHost));
    }

    std::set<std::pair<int, int>> found;
    for (unsigned int j = 0; j < scan_rows; j++) {
        if (!valid_slot[j]) continue;

        size_t row_elem_offset = static_cast<size_t>(j) * hidden;
        int source_rank = -1, token_id = -1;

        if (!extractTokenIdentity(
                recv_data,
                row_elem_offset,
                hidden,
                token_dtype,
                nRanks,
                max_tokens_per_rank,
                &source_rank,
                &token_id)) {
            if (errors_printed < max_errors_to_print) {
                printf("[Rank %d] HT dispatch: slot %u: invalid identity (rank=%d, token=%d)\n", myRank, j, source_rank,
                       token_id);
                errors_printed++;
            }
            errors++;
            continue;
        }

        if (!verifyTokenIntegrity(recv_data, row_elem_offset, hidden, token_dtype)) {
            if (errors_printed < max_errors_to_print) {
                printf("[Rank %d] HT dispatch: slot %u: data corruption (rank=%d, token=%d)\n", myRank, j, source_rank,
                       token_id);
                errors_printed++;
            }
            errors++;
        }

        unsigned int sr_tokens = num_tokens_per_rank[source_rank];
        if ((unsigned int)token_id >= sr_tokens) {
            if (errors_printed < max_errors_to_print) {
                printf("[Rank %d] HT dispatch: slot %u: token %d outside source rank %d count %u\n",
                       myRank, j, token_id, source_rank, sr_tokens);
                errors_printed++;
            }
            errors++;
            continue;
        }

        auto key = std::make_pair(source_rank, token_id);
        if (expected.find(key) == expected.end()) {
            if (errors_printed < max_errors_to_print) {
                printf("[Rank %d] HT dispatch: slot %u: unexpected token (rank=%d, token=%d)\n", myRank, j, source_rank,
                       token_id);
                errors_printed++;
            }
            errors++;
        }
        found.insert(key);

        // Compare the set of expert ids written into recv_topk_idx[j, ...]
        // against the set expected from src_topk[token_id, ...] restricted to
        // myRank's experts. The weight check below verifies the corresponding
        // ID/weight pairs without assuming ascending or source top-k order.
        const std::vector<int64_t>& sr_topk = topk_by_rank[source_rank];
        std::set<int64_t> expected_ids;
        for (unsigned int k = 0; k < top_k; k++) {
            int64_t eid = sr_topk[static_cast<size_t>(token_id) * top_k + k];
            if (eid < 0) continue;
            int expert_rank = static_cast<int>(eid) / static_cast<int>(num_local_experts);
            if (expert_rank != myRank) continue;
            int64_t expected_id = (kind == NCCL_EP_EXPERT_ID_GLOBAL)
                ? eid
                : (eid % num_local_experts);
            expected_ids.insert(expected_id);
        }
        std::set<int64_t> found_ids;
        for (unsigned int k = 0; k < top_k; k++) {
            int64_t v = recv_topk_idx[(size_t)j * top_k + k];
            if (v >= 0) found_ids.insert(v);
        }
        if (found_ids != expected_ids) {
            if (errors_printed < max_errors_to_print) {
                auto print_ids = [](const std::set<int64_t>& ids) {
                    bool first = true;
                    for (int64_t id : ids) {
                        printf("%s%lld", first ? "" : ",", static_cast<long long>(id));
                        first = false;
                    }
                };
                printf("[Rank %d] HT dispatch: slot %u (rank=%d token=%d) topk_idx set mismatch "
                       "(kind=%d expected={",
                       myRank, j, source_rank, token_id, (int)kind);
                print_ids(expected_ids);
                printf("} found={");
                print_ids(found_ids);
                printf("})\n");
                errors_printed++;
            }
            errors++;
        }

        // Verify each returned ID's weight and the packed -1/zero tail.
        if (recv_topk_w != nullptr) {
            checkHTFlatRecvWeights(
                weight_rep, "HT dispatch", myRank, j, source_rank, token_id,
                sr_topk.data() + static_cast<size_t>(token_id) * top_k,
                weights_by_rank[source_rank].data() + static_cast<size_t>(token_id) * top_k,
                recv_topk_w + static_cast<size_t>(j) * top_k,
                recv_topk_idx + static_cast<size_t>(j) * top_k, kind,
                top_k, num_local_experts);
        }
    }

    for (const auto& key : expected) {
        if (found.find(key) == found.end()) {
            if (errors_printed < max_errors_to_print) {
                printf("[Rank %d] HT dispatch: missing token (rank=%d, token=%d)\n", myRank, key.first, key.second);
                errors_printed++;
            }
            errors++;
        }
    }

    errors += weight_rep.errors;
    delete[] recv_topk_w;
    delete[] recv_topk_idx;
    delete[] valid_slot;
    delete[] recv_data;

    result.errors = errors;
    result.passed = (errors == 0);
    if (!result.passed) {
        char buf[256];
        snprintf(buf, sizeof(buf), "HT dispatch validation: %d errors", errors);
        result.message = buf;
    }
    return result;
}

// ==================== HT expert-major dispatch validation ====================
// Output: 2D [budget, hidden] split into per-expert zones (meta_expert_offsets[e], counts_padded[e]).
// Phase A: pad slots (decode rank=128) must be all-zero. Phase B: dup tokens across zones byte-identical.
static ValidationResult validateDispatchOutputHTExpertMaj(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks,
    const int64_t* meta_expert_counts_padded,
    const int64_t* meta_expert_offsets,
    ncclDataType_t token_dtype = ncclBfloat16) {
    ValidationResult result = {true, 0, 0.0, ""};
    ErrorReporter rep;
    int64_t* src_topk = new int64_t[max_tokens_per_rank * top_k];

    const size_t* out0_sizes = dispatch_outputs.tokens->sizes;
    unsigned int buf_rows = out0_sizes[0];
    size_t recv_size = static_cast<size_t>(buf_rows) * hidden;
    size_t eb = tokenElemBytes(token_dtype);
    char* recv_data = new char[recv_size * eb];
    void* output0_data;
    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &output0_data));
    CUDACHECK(cudaMemcpy(recv_data, output0_data, recv_size * eb, cudaMemcpyDeviceToHost));

    // Each routed local expert must receive its own copy of (src_rank, token_id).
    std::vector<std::set<std::pair<int, int>>> expected(num_local_experts);
    for (int r = 0; r < nRanks; r++) {
        unsigned int r_tokens = num_tokens_per_rank[r];
        generateTopkIndicesHT(src_topk, r_tokens, num_experts, top_k, r);
        for (unsigned int t = 0; t < r_tokens; t++) {
            for (unsigned int k = 0; k < top_k; k++) {
                int64_t expert_id = src_topk[t * top_k + k];
                int expert_rank = static_cast<int>(expert_id) / static_cast<int>(num_local_experts);
                if (expert_rank == myRank) {
                    expected[expert_id % num_local_experts].insert({r, static_cast<int>(t)});
                }
            }
        }
    }

    for (unsigned int e = 0; e < num_local_experts; e++) {
        const auto found = scanExpertZone(
            recv_data,
            meta_expert_offsets[e],
            meta_expert_counts_padded[e],
            hidden,
            token_dtype,
            nRanks,
            max_tokens_per_rank,
            expected[e],
            /*skip_invalid_identity=*/true,
            "HT dispatch",
            myRank,
            e,
            rep);
        for (const auto& key : expected[e]) {
            if (found.find(key) == found.end()) {
                rep.error("[Rank %d] HT dispatch: expert %u missing token (rank=%d, token=%d)\n",
                          myRank, e, key.first, key.second);
            }
        }
    }

    // Phase C setup: the dispatched EM weight for each slot must equal the source token's
    // topk_weight for the expert owning that slot (order-preserving). Catches topk-position
    // misalignment (the pull weight-scatter bug) that token/routing checks cannot see.
    std::vector<float> recv_wgt;
    std::vector<std::vector<int64_t>> topk_by_rank;
    std::vector<std::vector<float>> wgt_by_rank;
    bool check_weights = (dispatch_outputs.topk_weights != nullptr);
    if (check_weights) {
        void* w_data = nullptr;
        NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_weights, &w_data));
        check_weights = (w_data != nullptr);
        if (check_weights) {
            recv_wgt.resize(buf_rows);
            CUDACHECK(cudaMemcpy(recv_wgt.data(), w_data, static_cast<size_t>(buf_rows) * sizeof(float),
                                 cudaMemcpyDeviceToHost));
            topk_by_rank.resize(nRanks);
            wgt_by_rank.resize(nRanks);
            for (int r = 0; r < nRanks; r++) {
                topk_by_rank[r].resize(static_cast<size_t>(max_tokens_per_rank) * top_k);
                wgt_by_rank[r].resize(static_cast<size_t>(max_tokens_per_rank) * top_k);
                generateTopkIndicesHT(topk_by_rank[r].data(), max_tokens_per_rank, num_experts, top_k, r);
                generateTopkWeights(wgt_by_rank[r].data(), static_cast<size_t>(max_tokens_per_rank) * top_k, r);
            }
        }
    }

    // Phase A/B: per-expert-zone padding zero-check and dup-token cross-zone consistency.
    using TokenKey = std::pair<int, int>;
    std::map<TokenKey, std::vector<std::pair<unsigned int, int64_t>>> locs;
    for (unsigned int e = 0; e < num_local_experts; e++) {
        int64_t off = meta_expert_offsets[e];
        int64_t cnt = meta_expert_counts_padded[e];
        for (int64_t s = 0; s < cnt; s++) {
            size_t row_elem_offset = static_cast<size_t>(off + s) * hidden;
            int src_rank = -1, tok_id = -1;
            if (!extractTokenIdentity(
                    recv_data,
                    row_elem_offset,
                    hidden,
                    token_dtype,
                    nRanks,
                    max_tokens_per_rank,
                    &src_rank,
                    &tok_id)) {
                const char* row_bytes = static_cast<const char*>(recv_data) + row_elem_offset * eb;
                for (unsigned int h = 0; h < hidden; h++) {
                    bool nonzero = false;
                    for (size_t b = 0; b < eb; b++) nonzero |= (row_bytes[h * eb + b] != 0);
                    if (nonzero) {
                        rep.error(
                            "[Rank %d] HT dispatch: expert %u pad slot %ld: non-zero at h=%u\n",
                            myRank,
                            e,
                            (long)s,
                            h);
                        break;
                    }
                }
                continue;
            }
            locs[{src_rank, tok_id}].push_back({e, s});

            // Phase C: the weight for this slot must be the source token's topk_weight
            // for the expert owning the slot (order-preserving). Same shared check the
            // scales-forward validator uses for expert-major runs.
            if (check_weights) {
                checkHTExpertMajorRecvWeight(
                    rep, "HT dispatch", myRank, static_cast<unsigned int>(off + s), src_rank, tok_id,
                    topk_by_rank[src_rank].data() + static_cast<size_t>(tok_id) * top_k,
                    wgt_by_rank[src_rank].data() + static_cast<size_t>(tok_id) * top_k,
                    recv_wgt[static_cast<size_t>(off + s)], e, top_k, num_local_experts);
            }
        }
    }

    // Phase B: duplicated tokens must be data-identical across all expert zones.
    for (const auto& kv : locs) {
        if (kv.second.size() < 2) continue;
        const auto& ref = kv.second[0];
        const char* base =
            static_cast<const char*>(recv_data) + (meta_expert_offsets[ref.first] + ref.second) * hidden * eb;
        for (size_t i = 1; i < kv.second.size(); i++) {
            const auto& loc = kv.second[i];
            const char* cmp =
                static_cast<const char*>(recv_data) + (meta_expert_offsets[loc.first] + loc.second) * hidden * eb;
            if (memcmp(base, cmp, hidden * eb) != 0) {
                rep.error(
                    "[Rank %d] HT dispatch: dup-zone mismatch token (src=%d tok=%d) E%u[%ld]!=E%u[%ld]\n",
                    myRank,
                    kv.first.first,
                    kv.first.second,
                    ref.first,
                    (long)ref.second,
                    loc.first,
                    (long)loc.second);
            }
        }
    }

    delete[] recv_data;
    delete[] src_topk;

    result.errors = rep.errors;
    result.passed = (rep.errors == 0);
    if (!result.passed) {
        char buf[256];
        snprintf(buf, sizeof(buf), "HT dispatch validation: %d errors", rep.errors);
        result.message = buf;
    }
    return result;
}

// Dispatcher: routes to the appropriate per-mode validation function.
ValidationResult validateDispatchOutput(
    const BenchmarkAllocState& alloc,
    const ncclEpDispatchOutputs_t& dispatch_outputs,
    const ncclEpLayoutInfo_t& dispatch_layout_info,
    unsigned int max_tokens_per_rank,
    const unsigned int* num_tokens_per_rank,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int num_local_experts,
    int myRank,
    int nRanks,
    bool is_ht_mode,
    bool is_expert_major,
    size_t expert_major_alignment,
    ncclEpDispQuant_t dispatch_quantization,
    const int64_t* meta_expert_counts_padded = nullptr,
    const int64_t* meta_expert_offsets = nullptr,
    ncclDataType_t token_dtype = ncclBfloat16) {
    (void)expert_major_alignment;
    switch (dispatch_quantization) {
        case NCCL_EP_DISP_QUANT_NONE:
            break;
        case NCCL_EP_DISP_QUANT_FWD:
            if (is_ht_mode) {
                return validateDispatchOutputHTScalesForward(
                alloc, dispatch_outputs, dispatch_layout_info,
                max_tokens_per_rank,
                num_tokens_per_rank,
                hidden,
                top_k,
                num_experts,
                num_local_experts,
                myRank,
                nRanks,
                is_expert_major ? meta_expert_counts_padded : nullptr,
                is_expert_major ? meta_expert_offsets : nullptr);
            }
            if (is_expert_major) {
                return validateDispatchOutputLLExpertMajScalesForward(
                    alloc, dispatch_outputs, dispatch_layout_info,
                    max_tokens_per_rank, num_tokens_per_rank,
                    hidden, top_k, num_experts, num_local_experts, myRank, nRanks);
            }
            return validateDispatchOutputLLRankMajScalesForward(
                alloc, dispatch_outputs, dispatch_layout_info,
                max_tokens_per_rank, num_tokens_per_rank,
                hidden, top_k, num_experts, num_local_experts, myRank, nRanks);
        case NCCL_EP_DISP_QUANT_DS_FP8E3M4:
            if (is_ht_mode) {
                fprintf(stderr,
                        "NCCL EP benchmark warning: DS_FP8E3M4 validation is unavailable for HT output.\n");
                return {true, 0, 0.0, "skipped (DS_FP8E3M4 validation unavailable for HT)"};
            }
            if (is_expert_major) {
                return validateDispatchOutputLLExpertMajDsFp8E3M4(
                    alloc, dispatch_outputs, dispatch_layout_info,
                    max_tokens_per_rank, num_tokens_per_rank,
                    hidden, top_k, num_experts, num_local_experts, myRank, nRanks);
            }
            return validateDispatchOutputLLRankMajDsFp8E3M4(
                alloc, dispatch_outputs, dispatch_layout_info,
                max_tokens_per_rank, num_tokens_per_rank,
                hidden, top_k, num_experts, num_local_experts, myRank, nRanks);
        default:
            return {false, 1, 0.0, "unsupported dispatch quantization recipe"};
    }
    if (is_ht_mode) {
        // EM requires both meta arrays; fall back to RM scan if missing.
        if (is_expert_major && meta_expert_offsets != nullptr && meta_expert_counts_padded != nullptr) {
            return validateDispatchOutputHTExpertMaj(
                alloc,
                dispatch_outputs,
                max_tokens_per_rank,
                num_tokens_per_rank,
                hidden,
                top_k,
                num_experts,
                num_local_experts,
                myRank,
                nRanks,
                meta_expert_counts_padded,
                meta_expert_offsets,
                token_dtype);
        }
        return validateDispatchOutputHTFlat(
            alloc,
            dispatch_outputs,
            dispatch_layout_info,
            max_tokens_per_rank,
            num_tokens_per_rank,
            hidden,
            top_k,
            num_experts,
            num_local_experts,
            myRank,
            nRanks,
            token_dtype);
    } else {
        if (is_expert_major) {
            return validateDispatchOutputLLExpertMaj(
                alloc,
                dispatch_outputs,
                dispatch_layout_info,
                max_tokens_per_rank,
                num_tokens_per_rank,
                hidden,
                top_k,
                num_experts,
                num_local_experts,
                myRank,
                nRanks,
                token_dtype);
        } else {
            return validateDispatchOutputLLRankMaj(
                alloc,
                dispatch_outputs,
                dispatch_layout_info,
                max_tokens_per_rank,
                num_tokens_per_rank,
                hidden,
                top_k,
                num_experts,
                num_local_experts,
                myRank,
                nRanks,
                token_dtype);
        }
    }
}

// Compute is_token_in_rank.sum() - count of unique ranks each token is sent to
// This matches DeepEP's validation approach
// Returns array of size num_tokens with unique rank count per token
int* countUniqueRanksPerToken(
    const int64_t* topk_idx_host,
    unsigned int num_tokens,
    unsigned int num_experts,
    unsigned int top_k,
    int nRanks) {
    int* unique_ranks = new int[num_tokens]();  // Zero-initialized
    unsigned int num_local_experts = num_experts / nRanks;

    for (unsigned int t = 0; t < num_tokens; t++) {
        std::set<int> ranks_set;
        for (unsigned int k = 0; k < top_k; k++) {
            int64_t expert_id = topk_idx_host[t * top_k + k];
            if (expert_id >= 0) {
                int target_rank = expert_id / num_local_experts;
                ranks_set.insert(target_rank);
            }
        }
        unique_ranks[t] = ranks_set.size();
    }
    return unique_ranks;
}

// Count valid experts for each token (experts with topk_idx >= 0)
int countValidExperts(const int64_t* topk_idx_host, unsigned int token_idx, unsigned int top_k) {
    int count = 0;
    for (unsigned int k = 0; k < top_k; k++) {
        if (topk_idx_host[token_idx * top_k + k] >= 0) {
            count++;
        }
    }
    return count;
}

// Round-trips one row through MXFP8 exactly as the combine path does: block-32 amax ->
// E8M0 exponent -> E4M3 payload -> dequantize. Written from the format definition rather
// than by calling nccl_ep::mxfp8, so a bug in the production quantizer cannot hide behind
// an identical bug in the reference (same reasoning as the NVFP4 round trip above).
// Operates in place on FP32 rows.
__global__ void mxfp8ValidationRoundTripKernel(float* rows, size_t num_rows, unsigned int hidden) {
    constexpr int kBlock = 32;
    const unsigned int blocks_per_row = hidden / kBlock;
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= num_rows * blocks_per_row) return;
    float* v = rows + (blk / blocks_per_row) * hidden + (blk % blocks_per_row) * kBlock;

    float amax = 0.0f;
    for (int i = 0; i < kBlock; ++i) amax = fmaxf(amax, fabsf(v[i]));

    // E8M0 biased exponent = ceil(log2(amax / 448)), capped at 0xFE because 0xFF is the
    // E8M0 NaN code.
    const unsigned int bits = __float_as_uint(amax * (1.0f / 448.0f));
    unsigned int e = (bits >> 23) & 0xFFu;
    if (bits & 0x7FFFFFu) ++e;
    if (e > 0xFEu) e = 0xFEu;

    // Encode scales by 2^-(e-127); ldexpf reaches the subnormal the top of the range needs.
    // Decode mirrors the kernel's bit-cast, which yields +0 at e == 0.
    const float enc = ldexpf(1.0f, 127 - static_cast<int>(e));
    const float dec = __uint_as_float(e << 23);
    for (int i = 0; i < kBlock; i += 2) {
        const __nv_fp8x2_storage_t q = __nv_cvt_float2_to_fp8x2(
            make_float2(v[i] * enc, v[i + 1] * enc), __NV_SATFINITE, __NV_E4M3);
        const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(q, __NV_E4M3);
        const float2 d = __half22float2(reinterpret_cast<const __half2&>(h2));
        v[i] = d.x * dec;
        v[i + 1] = d.y * dec;
    }
}

#if NCCL_EP_BENCH_HAS_CUDA_FP4_TYPES
// Keep the device-only FP4 instructions out of the host reference.
__device__ __forceinline__ float nvfp4ValidationRcp(float value) {
    float reciprocal;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(reciprocal) : "f"(value));
    return reciprocal;
}

__device__ __forceinline__ uint32_t nvfp4ValidationPack(float (&v)[8]) {
    uint32_t out = 0;
    for (int pair = 0; pair < 4; ++pair) {
        const float2 values = make_float2(v[2 * pair], v[2 * pair + 1]);
        const __nv_fp4x2_storage_t packed =
            __nv_cvt_float2_to_fp4x2(values, __NV_E2M1, cudaRoundNearest);
        out |= static_cast<uint32_t>(packed) << (8 * pair);
    }
    return out;
}

__device__ __forceinline__ void nvfp4ValidationUnpack(uint32_t in, float (&v)[8]) {
    for (int pair = 0; pair < 4; ++pair) {
        const __nv_fp4x2_storage_t packed =
            static_cast<__nv_fp4x2_storage_t>(in >> (8 * pair));
        const __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
        __half2 values;
        memcpy(&values, &raw, sizeof(values));
        const float2 decoded = __half22float2(values);
        v[2 * pair] = decoded.x;
        v[2 * pair + 1] = decoded.y;
    }
}

// One thread per 16-value block: BF16 -> FP4 -> BF16, with production rcp instructions.
__global__ void nvfp4ValidationRoundTripKernel(
    const nv_bfloat16* input,
    const float* global_scales,
    nv_bfloat16* decoded_values,
    float* decode_factors,
    size_t rows,
    unsigned int hidden) {
    const size_t blocks_per_row = hidden / 16;
    const size_t block = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block >= rows * blocks_per_row) return;
    const size_t row = block / blocks_per_row;
    const unsigned int first = (block % blocks_per_row) * 16;
    const nv_bfloat16* source = input + row * hidden + first;
    float max_value = 0.0f;
    for (int i = 0; i < 16; ++i) {
        max_value = fmaxf(max_value, fabsf(static_cast<float>(source[i])));
    }
    const float global = global_scales[row];
    // The production send and receive paths intentionally use different
    // reciprocals. Quantization uses rcp.approx, while decode uses ordinary
    // FP32 division before accumulating the unpacked FP4 values.
    const float send_global_rcp = global == 0.0f ? 0.0f : nvfp4ValidationRcp(global);
    const float decode_global_rcp = global == 0.0f ? 1.0f : 1.0f / global;
    const __nv_fp8_e4m3 scale(global * (max_value * nvfp4ValidationRcp(6.0f)));
    const float send_factor = static_cast<float>(scale) * send_global_rcp;
    decode_factors[block] = static_cast<float>(scale) * decode_global_rcp;
    for (int vec = 0; vec < 2; ++vec) {
        float values[8];
        const float inverse =
            static_cast<float>(scale) == 0.0f ? 0.0f : nvfp4ValidationRcp(send_factor);
        for (int i = 0; i < 8; ++i) {
            values[i] = static_cast<float>(source[vec * 8 + i]) * inverse;
        }
        nvfp4ValidationUnpack(nvfp4ValidationPack(values), values);
        for (int i = 0; i < 8; ++i) {
            decoded_values[row * hidden + first + vec * 8 + i] = __float2bfloat16(values[i]);
        }
    }
}

struct Nvfp4ValidationReference {
    std::vector<nv_bfloat16> decoded_values;
    std::vector<float> decode_factors;
    unsigned int rows_per_token;
};

static Nvfp4ValidationReference buildNvfp4ValidationReference(
    const float* weights,
    unsigned int tokens,
    unsigned int hidden,
    unsigned int experts,
    unsigned int top_k,
    int rank,
    int ranks,
    const int64_t* indices,
    bool expert_major) {
    const unsigned int rows_per_token = expert_major ? 1 : ranks;
    const unsigned int local_experts = experts / ranks;
    const size_t rows = static_cast<size_t>(tokens) * rows_per_token;
    const size_t blocks_per_row = hidden / 16;
    // CPU: prepare the per-rank BF16 contributions and their global scales.
    std::vector<nv_bfloat16> bf16_contributions(rows * hidden);
    std::vector<float> global_scales(rows);

    for (unsigned int t = 0; t < tokens; ++t) {
        std::vector<float> rank_weight_sums(ranks, 0.0f);
        for (unsigned int k = 0; k < top_k; ++k) {
            if (indices[t * top_k + k] >= 0) {
                rank_weight_sums[indices[t * top_k + k] / local_experts] += weights[t * top_k + k];
            }
        }

        for (unsigned int r = 0; r < rows_per_token; ++r) {
            const size_t row = t * rows_per_token + r;
            float amax = 0.0f;
            for (unsigned int h = 0; h < hidden; ++h) {
                const float value =
                    h < hidden - TOKEN_ID_COLS
                        ? static_cast<float>(rank - RANK_OFFSET)
                        : static_cast<float>(h == hidden - TOKEN_ID_COLS ? t / 256 : t % 256);
                const float contribution = expert_major ? value : value * rank_weight_sums[r];
                bf16_contributions[row * hidden + h] = __float2bfloat16(contribution);
                amax = std::max(amax, std::abs(static_cast<float>(bf16_contributions[row * hidden + h])));
            }
            global_scales[row] = amax == 0.0f ? 0.0f : 2688.0f / amax;
        }
    }

    // GPU: run only the device-specific FP4 pack/unpack path.
    Nvfp4ValidationReference ref{{}, {}, rows_per_token};
    ref.decoded_values.resize(rows * hidden);
    ref.decode_factors.resize(rows * blocks_per_row);

    nv_bfloat16* d_bf16_contributions;
    nv_bfloat16* d_decoded_values;
    float* d_global_scales;
    float* d_decode_factors;
    CUDACHECK(cudaMalloc(
        &d_bf16_contributions, bf16_contributions.size() * sizeof(*d_bf16_contributions)));
    CUDACHECK(cudaMalloc(&d_decoded_values, ref.decoded_values.size() * sizeof(*d_decoded_values)));
    CUDACHECK(cudaMalloc(&d_global_scales, global_scales.size() * sizeof(*d_global_scales)));
    CUDACHECK(cudaMalloc(&d_decode_factors, ref.decode_factors.size() * sizeof(*d_decode_factors)));

    CUDACHECK(cudaMemcpy(
        d_bf16_contributions,
        bf16_contributions.data(),
        bf16_contributions.size() * sizeof(*d_bf16_contributions),
        cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(
        d_global_scales,
        global_scales.data(),
        global_scales.size() * sizeof(*d_global_scales),
        cudaMemcpyHostToDevice));
    nvfp4ValidationRoundTripKernel<<<(ref.decode_factors.size() + 255) / 256, 256>>>(
        d_bf16_contributions, d_global_scales, d_decoded_values, d_decode_factors, rows, hidden);
    CUDACHECK(cudaGetLastError());
    CUDACHECK(cudaMemcpy(
        ref.decoded_values.data(),
        d_decoded_values,
        ref.decoded_values.size() * sizeof(*d_decoded_values),
        cudaMemcpyDeviceToHost));
    CUDACHECK(cudaMemcpy(
        ref.decode_factors.data(),
        d_decode_factors,
        ref.decode_factors.size() * sizeof(*d_decode_factors),
        cudaMemcpyDeviceToHost));

    CUDACHECK(cudaFree(d_decode_factors));
    CUDACHECK(cudaFree(d_global_scales));
    CUDACHECK(cudaFree(d_decoded_values));
    CUDACHECK(cudaFree(d_bf16_contributions));
    return ref;
}
#endif

// Validate combine output for Low Latency mode.
// For NVFP4, validation mirrors the transport quantization: derive one global scale
// per post-expert row, quantize/dequantize each 16-element block with its E4M3
// scale, then apply routing weights and compare against the combined BF16 output.
// DeepEP formula: check = combined / is_token_in_rank.sum()
// LL combine applies a weighted sum. Expert-major applies every routing weight in
// the combine kernel. Rank-major first reduces weights per destination rank in
// FP32, narrows every per-rank contribution to the token dtype, then combines
// those narrowed contributions in FP32. NVFP4 applies the same layout-specific
// weighting around per-row quantization. The reference mirrors each path.
ValidationResult validateCombineOutputLL(
    const BenchmarkAllocState& alloc,
    const ncclEpCombineOutputs_t& combine_outputs,
    ncclEpTensor_t* topk_weights,
    unsigned int num_tokens,
    unsigned int hidden,
    unsigned int num_experts,
    unsigned int top_k,
    int myRank,
    int nRanks,
    int64_t* topk_idx_host,
    bool expert_major,
    ncclDataType_t token_dtype,
    ncclEpCombQuant_t combine_quantization) {
    ValidationResult result = {true, 0, 0.0, ""};

    size_t output_size = num_tokens * hidden;
    size_t eb = tokenElemBytes(token_dtype);
    char* combined_data = new char[output_size * eb];
    {
        void* co_data;
        NCCLCHECK(epGetTensorData(alloc, combine_outputs.tokens, &co_data));
        CUDACHECK(cudaMemcpy(combined_data, co_data, output_size * eb, cudaMemcpyDeviceToHost));
    }

    float* topk_weights_host = new float[num_tokens * top_k];
    readRoutingWeights(alloc, topk_weights, topk_weights_host, static_cast<size_t>(num_tokens) * top_k);

    float original_rank_val = static_cast<float>(myRank - RANK_OFFSET);

    size_t num_elements = 0;
    for (unsigned int t = 0; t < num_tokens; t++) {
        if (countValidExperts(topk_idx_host, t, top_k) > 0) num_elements += hidden;
    }

    double* ref = new double[num_elements];
    double* actual = new double[num_elements];
    size_t idx = 0;
    unsigned int worst_token = 0, worst_hidden = 0;
    double worst_ref = 0.0, worst_actual = 0.0, worst_abs_error = -1.0;
    double worst_error_ratio = -1.0;
    uint32_t worst_expected_bits = 0, worst_actual_bits = 0;
    const bool require_exact = true;
    const bool verbose_validation = getenv("NCCL_EP_BENCH_VERBOSE_VALIDATION") != nullptr;
    const double atol = 0.0;
    const double rtol = 0.0;
    std::vector<unsigned int> failing_tokens;
#if NCCL_EP_BENCH_HAS_CUDA_FP4_TYPES
    Nvfp4ValidationReference nvfp4_reference;
    if (combine_quantization == NCCL_EP_COMB_QUANT_NVFP4) {
        nvfp4_reference = buildNvfp4ValidationReference(
            topk_weights_host, num_tokens, hidden, num_experts, top_k, myRank, nRanks, topk_idx_host, expert_major);
    }
#endif

    for (unsigned int t = 0; t < num_tokens; t++) {
        int nv = countValidExperts(topk_idx_host, t, top_k);
        if (nv == 0) continue;

        std::vector<float> rank_weight_sums;
        std::vector<bool> rank_seen;
        // CPU equivalent of warpMarkFirstOccurrence(): each top-k slot contains
        // its destination rank only when it is that rank's first occurrence.
        std::vector<int> first_rank_by_topk;
        const unsigned int num_local_experts = num_experts / static_cast<unsigned int>(nRanks);
        if (!expert_major) {
            rank_weight_sums.assign(nRanks, 0.0f);
            rank_seen.assign(nRanks, false);
            first_rank_by_topk.assign(top_k, -1);
        }
        for (unsigned int k = 0; k < top_k; ++k) {
            const int64_t expert = topk_idx_host[t * top_k + k];
            if (expert < 0) continue;
            const float weight = topk_weights_host[t * top_k + k];
            if (!expert_major) {
                const int rank = static_cast<int>(expert / num_local_experts);
                rank_weight_sums[rank] += weight;
                if (!rank_seen[rank]) {
                    rank_seen[rank] = true;
                    first_rank_by_topk[k] = rank;
                }
            }
        }

        // Round-trip through wire dtype to match precision of encoded data
        char tmp[4];
        floatToTokenElem(tmp, 0, static_cast<float>(t / 256), token_dtype);
        double token_hi_val = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));
        floatToTokenElem(tmp, 0, static_cast<float>(t % 256), token_dtype);
        double token_lo_val = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));
        floatToTokenElem(tmp, 0, original_rank_val, token_dtype);
        double rank_val = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));

        auto input_value = [&](unsigned int column) {
            if (column < hidden - TOKEN_ID_COLS) return rank_val;
            return column == hidden - TOKEN_ID_COLS ? token_hi_val : token_lo_val;
        };

        // Expert-major combine visits valid contributions in their original top-k
        // order and performs one FP32 multiply-accumulate for each of them.
        auto accumulate_expert_major = [&](float value, float contribution_scale = 1.f) {
            float combined = 0.f;
            for (unsigned int k = 0; k < top_k; ++k) {
                if (topk_idx_host[t * top_k + k] < 0) continue;
                const float factor = contribution_scale * topk_weights_host[t * top_k + k];
                combined = std::fma(value, factor, combined);
            }
            return combined;
        };

        bool token_failed = false;
        for (unsigned int h = 0; h < hidden; h++) {
            double orig = input_value(h);
#if NCCL_EP_BENCH_HAS_CUDA_FP4_TYPES
            if (combine_quantization == NCCL_EP_COMB_QUANT_NVFP4) {
                constexpr unsigned int kNvfp4BlockSize = 16;
                const unsigned int num_blocks = (hidden + kNvfp4BlockSize - 1) / kNvfp4BlockSize;
                const unsigned int block = h / kNvfp4BlockSize;
                if (expert_major) {
                    const size_t row = static_cast<size_t>(t) * nvfp4_reference.rows_per_token;
                    const float decoded = static_cast<float>(nvfp4_reference.decoded_values[row * hidden + h]);
                    ref[idx] = accumulate_expert_major(
                        decoded, nvfp4_reference.decode_factors[row * num_blocks + block]);
                } else {
                    float combined = 0.f;
                    for (unsigned int k = 0; k < top_k; ++k) {
                        const int rank = first_rank_by_topk[k];
                        if (rank < 0) continue;
                        const size_t row = static_cast<size_t>(t) * nvfp4_reference.rows_per_token + rank;
                        combined = std::fma(static_cast<float>(nvfp4_reference.decoded_values[row * hidden + h]),
                                            nvfp4_reference.decode_factors[row * num_blocks + block], combined);
                    }
                    ref[idx] = combined;
                }
            } else
#endif
            if (expert_major) {
                ref[idx] = accumulate_expert_major(static_cast<float>(orig));
            } else if (combine_quantization != NCCL_EP_COMB_QUANT_NVFP4) {
                // The RM benchmark pre-reduction stores BF16/FP16 values into
                // combine_inputs.tokens. Model that intermediate narrowing before
                // reproducing the combine kernel's FP32 accumulation and final store.
                float combined = 0.0f;
                char tmp[4];
                for (unsigned int k = 0; k < top_k; ++k) {
                    const int rank = first_rank_by_topk[k];
                    if (rank < 0) continue;
                    float partial = static_cast<float>(input_value(h)) * rank_weight_sums[rank];
                    floatToTokenElem(tmp, 0, partial, token_dtype);
                    combined += tokenElemToFloat(tmp, 0, token_dtype);
                }
                floatToTokenElem(tmp, 0, combined, token_dtype);
                ref[idx] = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));
            }
            floatToTokenElem(tmp, 0, static_cast<float>(ref[idx]), token_dtype);
            ref[idx] = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));
            const size_t output_idx = static_cast<size_t>(t) * hidden + h;
            const bool exact_match = memcmp(tmp, combined_data + output_idx * eb, eb) == 0;
            float actual_f = tokenElemToFloat(combined_data, output_idx, token_dtype);
            actual[idx] = static_cast<double>(actual_f);
            const double abs_error = std::abs(ref[idx] - actual[idx]);
            const double tolerance = atol + rtol * std::abs(ref[idx]);
            const double error_ratio = require_exact
                                           ? (exact_match ? 0.0
                                                          : std::max(abs_error,
                                                                     std::numeric_limits<double>::denorm_min()))
                                           : abs_error / tolerance;
            if (!std::isfinite(actual_f) || (require_exact ? !exact_match : abs_error > tolerance)) {
                ++result.errors;
                token_failed = true;
            }
            if (!std::isfinite(actual_f) || error_ratio > worst_error_ratio) {
                worst_token = t;
                worst_hidden = h;
                worst_ref = ref[idx];
                worst_actual = actual[idx];
                worst_abs_error = abs_error;
                worst_error_ratio = error_ratio;
                memcpy(&worst_expected_bits, tmp, eb);
                memcpy(&worst_actual_bits, combined_data + output_idx * eb, eb);
            }
            idx++;
        }
        if (token_failed) failing_tokens.push_back(t);
    }

    const double legacy_diff = calc_diff(ref, actual, num_elements);
    const double legacy_threshold = kCombineLLThreshold;
    const bool legacy_passed = std::isfinite(legacy_diff) && legacy_diff < legacy_threshold;
    result.max_diff = legacy_diff;
    // Elementwise validation is authoritative. Keep the legacy cosine metric
    // in diagnostics, but do not let its shape-dependent threshold reject valid rounding.
    result.passed = result.errors == 0;

    if (result.passed && verbose_validation) {
        char buf[384];
        snprintf(buf,
                 sizeof(buf),
                 "LL combine diagnostic (%s): cosine_diff=%.6e; worst[t=%u, h=%u]: expected=%.7g (0x%08x) actual=%.7g (0x%08x) abs=%.7g rel=%.7g tolerance_ratio=%.7g",
                 require_exact ? "byte-exact" : "NVFP4 tolerance",
                 legacy_diff,
                 worst_token,
                 worst_hidden,
                 worst_ref,
                 worst_expected_bits,
                 worst_actual,
                 worst_actual_bits,
                 worst_abs_error,
                 worst_abs_error / std::max(kCombineLLAtol, std::abs(worst_ref)),
                 worst_error_ratio);
        result.message = buf;
        result.warning = true;
    } else if (result.passed && !legacy_passed) {
        char buf[256];
        snprintf(buf,
                 sizeof(buf),
                 "LL combine elementwise validation passed; legacy cosine_diff=%.6e exceeds threshold=%.1e",
                 legacy_diff,
                 legacy_threshold);
        result.message = buf;
        result.warning = true;
    } else if (!result.passed) {
        char buf[512];
        snprintf(buf,
                 sizeof(buf),
                 "LL combine (%s): %d/%zu elements failed (atol=%.1e, rtol=%.1e); cosine_diff=%.6e (diagnostic, previous threshold=%.1e); worst[t=%u, h=%u]: expected=%.7g (0x%08x) actual=%.7g (0x%08x) abs=%.7g rel=%.7g tolerance_ratio=%.7g",
                 require_exact ? "byte-exact" : "NVFP4 tolerance",
                 result.errors,
                 num_elements,
                 atol,
                 rtol,
                 legacy_diff,
                 legacy_threshold,
                 worst_token,
                 worst_hidden,
                 worst_ref,
                 worst_expected_bits,
                 worst_actual,
                 worst_actual_bits,
                 worst_abs_error,
                 worst_abs_error / std::max(kCombineLLAtol, std::abs(worst_ref)),
                 worst_error_ratio);
        result.message = buf;
        result.message += "; failing tokens:";
        if (failing_tokens.empty()) result.message += " none";
        for (unsigned int token : failing_tokens) result.message += " " + std::to_string(token);
    }

    delete[] ref;
    delete[] actual;
    delete[] topk_weights_host;
    delete[] combined_data;
    return result;
}

// Validate combine output for High Throughput mode
// rank-major:    combined[t] = x[t] * num_unique_ranks  (one slot per dest rank)
// Expert-major: combined[t] = x[t] * num_valid_experts (one slot per expert, S2G-driven dup)
// Compared using calc_diff in double precision against kCombineHTThreshold. MXFP8 uses
// the same threshold: its reference predicts the quantization instead of tolerating it.
ValidationResult validateCombineOutputHT(
    const BenchmarkAllocState& alloc,
    const ncclEpCombineOutputs_t& combine_outputs,
    unsigned int num_tokens,
    unsigned int hidden,
    unsigned int num_experts,
    unsigned int top_k,
    int myRank,
    int nRanks,
    int64_t* topk_idx_host,
    bool expert_major,
    ncclDataType_t token_dtype,
    bool is_mxfp8) {
    ValidationResult result = {true, 0, 0.0, ""};

    size_t output_size = num_tokens * hidden;
    size_t eb = tokenElemBytes(token_dtype);
    char* combined_data = new char[output_size * eb];
    {
        void* co_data;
        NCCLCHECK(epGetTensorData(alloc, combine_outputs.tokens, &co_data));
        CUDACHECK(cudaMemcpy(combined_data, co_data, output_size * eb, cudaMemcpyDeviceToHost));
    }

    // rank-major: one dispatch slot per destination rank → scale by unique ranks.
    // Expert-major: one dispatch slot per expert (S2G-driven dup) → scale by valid experts.
    int* unique_ranks = countUniqueRanksPerToken(topk_idx_host, num_tokens, num_experts, top_k, nRanks);

    float original_rank_val = static_cast<float>(myRank - RANK_OFFSET);

    size_t num_elements = 0;
    for (unsigned int t = 0; t < num_tokens; t++) {
        int nr = expert_major ? countValidExperts(topk_idx_host, t, top_k) : unique_ranks[t];
        if (nr > 0) num_elements += hidden;
    }

    double* ref = new double[num_elements];
    double* actual = new double[num_elements];
    size_t idx = 0;

    // MXFP8 reference scratch: one FP32 row per contributing source rank, round-tripped
    // through the quantizer on the device and then summed. Sized for the worst case of one
    // row per top-k slot and reused across tokens.
    const unsigned int local_experts =
        (nRanks > 0) ? num_experts / static_cast<unsigned int>(nRanks) : 0;
    const unsigned int max_rows =
        std::min<unsigned int>(top_k, static_cast<unsigned int>(nRanks > 0 ? nRanks : 1));
    const bool mxfp8_reference = is_mxfp8 && local_experts > 0 && (hidden % 32) == 0;
    std::vector<float> mx_rows;
    std::vector<double> mx_expected;
    float* d_mx_rows = nullptr;
    if (mxfp8_reference) {
        mx_rows.resize(static_cast<size_t>(max_rows) * hidden);
        mx_expected.resize(hidden);
        CUDACHECK(cudaMalloc(&d_mx_rows, mx_rows.size() * sizeof(float)));
    }

    bool has_nan = false;
    for (unsigned int t = 0; t < num_tokens; t++) {
        int nr = expert_major ? countValidExperts(topk_idx_host, t, top_k) : unique_ranks[t];
        if (nr == 0) continue;

        char tmp[4];
        floatToTokenElem(tmp, 0, static_cast<float>(t / 256), token_dtype);
        double token_hi_val = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));
        floatToTokenElem(tmp, 0, static_cast<float>(t % 256), token_dtype);
        double token_lo_val = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));
        floatToTokenElem(tmp, 0, original_rank_val, token_dtype);
        double rank_val = static_cast<double>(tokenElemToFloat(tmp, 0, token_dtype));
        double scale = static_cast<double>(nr);

        auto orig_at = [&](unsigned int h) -> double {
            if (h == hidden - TOKEN_ID_COLS) return token_hi_val;
            if (h > hidden - TOKEN_ID_COLS) return token_lo_val;
            return rank_val;
        };

        // MXFP8 predicts the quantization rather than widening the tolerance. The combine
        // path sums each source rank's contributions in FP32, quantizes that sum once, and
        // dequantizes before the cross-rank reduction; mirror exactly that. Every slot holds
        // the source token's row, so a rank's sum is orig * (experts of this token there).
        if (mxfp8_reference) {
            std::vector<int> per_rank(nRanks, 0);
            for (unsigned int k = 0; k < top_k; ++k) {
                const int64_t e = topk_idx_host[static_cast<size_t>(t) * top_k + k];
                if (e >= 0) per_rank[static_cast<size_t>(e) / local_experts]++;
            }
            unsigned int rows_used = 0;
            for (int r = 0; r < nRanks; ++r) {
                if (per_rank[r] == 0) continue;
                float* row = mx_rows.data() + static_cast<size_t>(rows_used) * hidden;
                for (unsigned int hh = 0; hh < hidden; ++hh)
                    row[hh] = static_cast<float>(orig_at(hh) * per_rank[r]);
                ++rows_used;
            }
            const size_t bytes = static_cast<size_t>(rows_used) * hidden * sizeof(float);
            CUDACHECK(cudaMemcpy(d_mx_rows, mx_rows.data(), bytes, cudaMemcpyHostToDevice));
            const size_t total_blocks = static_cast<size_t>(rows_used) * (hidden / 32);
            mxfp8ValidationRoundTripKernel<<<(total_blocks + 255) / 256, 256>>>(
                d_mx_rows, rows_used, hidden);
            CUDACHECK(cudaGetLastError());
            CUDACHECK(cudaMemcpy(mx_rows.data(), d_mx_rows, bytes, cudaMemcpyDeviceToHost));
            std::fill(mx_expected.begin(), mx_expected.end(), 0.0);
            for (unsigned int r = 0; r < rows_used; ++r)
                for (unsigned int hh = 0; hh < hidden; ++hh)
                    mx_expected[hh] += static_cast<double>(mx_rows[static_cast<size_t>(r) * hidden + hh]);
        }

        for (unsigned int h = 0; h < hidden; h++) {
            const double orig = orig_at(h);
            ref[idx] = mxfp8_reference ? mx_expected[h] : orig * scale;
            float actual_f = tokenElemToFloat(combined_data, t * hidden + h, token_dtype);
            actual[idx] = static_cast<double>(actual_f);
            if (std::isnan(actual_f)) has_nan = true;
            idx++;
        }
    }

    double diff = calc_diff(ref, actual, num_elements);
    result.max_diff = diff;
    const double threshold = kCombineHTThreshold;
    result.passed = (diff < threshold) && !has_nan;

    if (!result.passed) {
        char buf[256];
        snprintf(buf, sizeof(buf), "HT combine%s: calc_diff=%.6e (threshold=%.2e)%s",
                 is_mxfp8 ? " (MXFP8)" : "", diff, threshold,
                 has_nan ? ", NaN detected" : "");
        result.message = buf;
    }

    if (d_mx_rows != nullptr) CUDACHECK(cudaFree(d_mx_rows));
    delete[] ref;
    delete[] actual;
    delete[] unique_ranks;
    delete[] combined_data;
    return result;
}

// Backward combine weight-grad validation (round-trip identity). Forward dispatch delivers
// recv_topk_weights = each source token's weights placed at their source top-k position; feeding
// those back as the backward-combine input means grad_topk_weights[t,k] must reproduce the
// original topk_weights[t,k]. Compares over routed (valid) positions with the combine metric.
ValidationResult validateBackwardCombineWeightsHT(
    const BenchmarkAllocState& alloc,
    const ncclEpCombineOutputs_t& combine_outputs,
    ncclEpTensor_t* ref_topk_weights,
    unsigned int num_tokens,
    unsigned int top_k,
    const int64_t* topk_idx_host,
    unsigned int num_experts) {
    ValidationResult result = {true, 0, 0.0, ""};
    const size_t n = static_cast<size_t>(num_tokens) * top_k;
    std::vector<float> grad_host(n), ref_host(n);
    {
        void* grad_ptr;
        void* ref_ptr;
        NCCLCHECK(epGetTensorData(alloc, combine_outputs.topk_weights, &grad_ptr));
        NCCLCHECK(epGetTensorData(alloc, ref_topk_weights, &ref_ptr));
        CUDACHECK(cudaMemcpy(grad_host.data(), grad_ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDACHECK(cudaMemcpy(ref_host.data(), ref_ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    std::vector<double> ref, actual;
    ref.reserve(n);
    actual.reserve(n);
    bool has_nan = false;
    for (unsigned int t = 0; t < num_tokens; t++) {
        for (unsigned int k = 0; k < top_k; k++) {
            const int64_t e = topk_idx_host[static_cast<size_t>(t) * top_k + k];
            if (e < 0 || e >= static_cast<int64_t>(num_experts)) continue;  // unrouted slot
            const float gv = grad_host[static_cast<size_t>(t) * top_k + k];
            if (std::isnan(gv)) has_nan = true;
            ref.push_back(static_cast<double>(ref_host[static_cast<size_t>(t) * top_k + k]));
            actual.push_back(static_cast<double>(gv));
        }
    }
    double diff = ref.empty() ? 0.0 : calc_diff(ref.data(), actual.data(), ref.size());
    result.max_diff = diff;
    result.passed = (diff < kCombineHTThreshold) && !has_nan;
    if (!result.passed) {
        char buf[256];
        snprintf(buf, sizeof(buf), "HT backward combine weights: calc_diff=%.6e (threshold=%.2e)%s", diff,
                 kCombineHTThreshold, has_nan ? ", NaN detected" : "");
        result.message = buf;
    }
    return result;
}

// Wrapper that calls appropriate validation based on mode.
// When combine_quantization == NCCL_EP_COMB_QUANT_MXFP8 the HT reference emulates the
// quantization; MXFP8 + LL is unsupported and returns an explicit failure rather than a
// silent wrong check.
ValidationResult validateCombineOutput(
    const BenchmarkAllocState& alloc,
    const ncclEpCombineOutputs_t& combine_outputs,
    ncclEpTensor_t* topk_weights,
    unsigned int num_tokens,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int num_experts,
    int myRank,
    int nRanks,
    bool is_ht_mode,
    int64_t* topk_idx_host,
    bool expert_major,
    ncclDataType_t token_dtype,
    ncclEpCombQuant_t combine_quantization) {
    const bool is_mxfp8 = (combine_quantization == NCCL_EP_COMB_QUANT_MXFP8);
    if (is_mxfp8 && !is_ht_mode) {
        return {false, 0, 0.0,
                "MXFP8 combine validation is only supported for HT mode (--ht / high-throughput algorithm)"};
    }
    if (is_ht_mode) {
        return validateCombineOutputHT(
            alloc,
            combine_outputs,
            num_tokens,
            hidden,
            num_experts,
            top_k,
            myRank,
            nRanks,
            topk_idx_host,
            expert_major,
            token_dtype,
            is_mxfp8);
    } else {
        return validateCombineOutputLL(
            alloc,
            combine_outputs,
            topk_weights,
            num_tokens,
            hidden,
            num_experts,
            top_k,
            myRank,
            nRanks,
            topk_idx_host,
            expert_major,
            token_dtype,
            combine_quantization);
    }
}

// Benchmark result structure
struct BenchResult {
    double avg_ms;
    double min_ms;
    double max_ms;
    double p50_ms = 0;   // nearest-rank percentiles over the timed iterations (first one trimmed)
    double p99_ms = 0;
    double throughput_gbps;
};

// Structure to hold paired dispatch+combine benchmark results
struct PairedBenchResult {
    BenchResult dispatch;
    BenchResult combine;
    BenchResult total;
};

// Run paired dispatch+combine benchmark with separate timing for each phase
// This ensures dispatch and combine are always paired (required for correctness)
// while still measuring individual performance
PairedBenchResult runPairedBenchmark(
    std::function<void()> update_fn,
    std::function<void()> dispatch_fn,
    std::function<void()> combine_fn,
    int num_warmup,
    int num_iters,
    size_t dispatch_bytes,
    size_t combine_bytes,
    KernelTimer& ktimer,
    cudaStream_t stream,
    bool use_cuda_graph,
    bool has_combine) {
    // Warmup with paired dispatch+combine
    // Note: cudaStreamSynchronize between dispatch and combine is required for HT mode
    // MPI_Barrier at end of each iteration ensures all ranks stay in sync (critical for HT mode)
    for (int i = 0; i < num_warmup; i++) {
        update_fn();
        dispatch_fn();
        CUDACHECK(cudaStreamSynchronize(stream));
        combine_fn();
        CUDACHECK(cudaStreamSynchronize(stream));
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    // Capture dispatch and combine as child graphs, then compose one executable
    // parent graph with embedded events so per-phase GPU timings remain available.
    // The warmup above primes JIT kernels and lazy/cached state; update_fn stays
    // outside the measured path.
    cudaGraph_t dispatch_phase_graph = nullptr;
    cudaGraph_t combine_phase_graph = nullptr;
    cudaGraph_t replay_graph = nullptr;
    cudaGraphExec_t replay_graph_exec = nullptr;
    cudaEvent_t captured_dispatch_start = nullptr;
    cudaEvent_t captured_dispatch_end = nullptr;
    cudaEvent_t captured_combine_start = nullptr;
    cudaEvent_t captured_combine_end = nullptr;
    // A rank with no local combine bytes still participates in the collective.
    if (use_cuda_graph) {
        CUDACHECK(cudaEventCreate(&captured_dispatch_start));
        CUDACHECK(cudaEventCreate(&captured_dispatch_end));
        CUDACHECK(cudaEventCreate(&captured_combine_start));
        CUDACHECK(cudaEventCreate(&captured_combine_end));

        CUDACHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        dispatch_fn();
        CUDACHECK(cudaStreamEndCapture(stream, &dispatch_phase_graph));
        if (has_combine) {
            CUDACHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            combine_fn();
            CUDACHECK(cudaStreamEndCapture(stream, &combine_phase_graph));
        }

        // Compose one executable parent graph from the captured phase graphs.
        // Explicit event-record nodes retain phase timing without adding a
        // host synchronization boundary between dispatch and combine.
        cudaGraphNode_t dispatch_start_node;
        cudaGraphNode_t dispatch_node;
        cudaGraphNode_t dispatch_end_node;
        cudaGraphNode_t combine_start_node;
        cudaGraphNode_t combine_node;
        cudaGraphNode_t combine_end_node;
        CUDACHECK(cudaGraphCreate(&replay_graph, 0));
        CUDACHECK(cudaGraphAddEventRecordNode(
            &dispatch_start_node, replay_graph, nullptr, 0, captured_dispatch_start));
        CUDACHECK(cudaGraphAddChildGraphNode(
            &dispatch_node, replay_graph, &dispatch_start_node, 1, dispatch_phase_graph));
        CUDACHECK(cudaGraphAddEventRecordNode(
            &dispatch_end_node, replay_graph, &dispatch_node, 1, captured_dispatch_end));
        CUDACHECK(cudaGraphAddEventRecordNode(
            &combine_start_node, replay_graph, &dispatch_end_node, 1, captured_combine_start));
        if (has_combine) {
            CUDACHECK(cudaGraphAddChildGraphNode(
                &combine_node, replay_graph, &combine_start_node, 1, combine_phase_graph));
        } else {
            combine_node = combine_start_node;
        }
        CUDACHECK(cudaGraphAddEventRecordNode(
            &combine_end_node, replay_graph, &combine_node, 1, captured_combine_end));
        CUDACHECK(cudaGraphInstantiate(&replay_graph_exec, replay_graph, nullptr, nullptr, 0));

        // Graph construction can finish at different times on different ranks.
        // Do not let an early rank enter a communication graph while peers are
        // still capturing or instantiating theirs.
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    // Create events for dispatch, combine, and total timing
    std::vector<cudaEvent_t> dispatch_start(num_iters);
    std::vector<cudaEvent_t> dispatch_end(num_iters);
    std::vector<cudaEvent_t> combine_start(num_iters);
    std::vector<cudaEvent_t> combine_end(num_iters);

    if (!use_cuda_graph) {
        for (int i = 0; i < num_iters; i++) {
            CUDACHECK(cudaEventCreate(&dispatch_start[i]));
            CUDACHECK(cudaEventCreate(&dispatch_end[i]));
            CUDACHECK(cudaEventCreate(&combine_start[i]));
            CUDACHECK(cudaEventCreate(&combine_end[i]));
        }
    }

    std::vector<float> dispatch_times(num_iters);
    std::vector<float> combine_times(num_iters);
    std::vector<float> total_times(num_iters);

    // Start CUPTI kernel timer
    ktimer.start();

    // Run paired benchmark with individual timing
    // Events are recorded immediately after kernel launch (before sync) to measure GPU time only
    // Sync happens after event recording to not affect timing
    // MPI_Barrier at end of each iteration ensures all ranks stay in sync (critical for HT mode)
    // update_fn() is excluded from timed iters; its cost is reported by the UpdateHandle micro-bench.
    for (int i = 0; i < num_iters; i++) {
        if (use_cuda_graph) {
            CUDACHECK(cudaGraphLaunch(replay_graph_exec, stream));
            CUDACHECK(cudaStreamSynchronize(stream));
            CUDACHECK(cudaEventElapsedTime(
                &dispatch_times[i], captured_dispatch_start, captured_dispatch_end));
            CUDACHECK(cudaEventElapsedTime(
                &combine_times[i], captured_combine_start, captured_combine_end));
            CUDACHECK(cudaEventElapsedTime(
                &total_times[i], captured_dispatch_start, captured_combine_end));
            MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
            continue;
        }

        CUDACHECK(cudaEventRecord(dispatch_start[i], stream));
        dispatch_fn();
        CUDACHECK(cudaEventRecord(dispatch_end[i], stream));    // Record before sync
        CUDACHECK(cudaStreamSynchronize(stream));              // Sync outside timing
        CUDACHECK(cudaEventRecord(combine_start[i], stream));  // Record after sync, before combine
        combine_fn();
        CUDACHECK(cudaEventRecord(combine_end[i], stream));    // Record before sync
        CUDACHECK(cudaStreamSynchronize(stream));             // Sync outside timing
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    // Stop CUPTI kernel timer
    ktimer.stop();

    // Collect times recorded outside the graph. CUDA graph timings were
    // collected per replay above before the reusable event nodes were overwritten.
    if (!use_cuda_graph) {
        for (int i = 0; i < num_iters; i++) {
            CUDACHECK(cudaEventElapsedTime(&dispatch_times[i], dispatch_start[i], dispatch_end[i]));
            CUDACHECK(cudaEventElapsedTime(&combine_times[i], combine_start[i], combine_end[i]));
            CUDACHECK(cudaEventElapsedTime(&total_times[i], dispatch_start[i], combine_end[i]));
        }

        for (int i = 0; i < num_iters; i++) {
            CUDACHECK(cudaEventDestroy(dispatch_start[i]));
            CUDACHECK(cudaEventDestroy(dispatch_end[i]));
            CUDACHECK(cudaEventDestroy(combine_start[i]));
            CUDACHECK(cudaEventDestroy(combine_end[i]));
        }
    }

    if (replay_graph_exec != nullptr) CUDACHECK(cudaGraphExecDestroy(replay_graph_exec));
    if (replay_graph != nullptr) CUDACHECK(cudaGraphDestroy(replay_graph));
    if (combine_phase_graph != nullptr) CUDACHECK(cudaGraphDestroy(combine_phase_graph));
    if (dispatch_phase_graph != nullptr) CUDACHECK(cudaGraphDestroy(dispatch_phase_graph));
    if (captured_dispatch_start != nullptr) CUDACHECK(cudaEventDestroy(captured_dispatch_start));
    if (captured_dispatch_end != nullptr) CUDACHECK(cudaEventDestroy(captured_dispatch_end));
    if (captured_combine_start != nullptr) CUDACHECK(cudaEventDestroy(captured_combine_start));
    if (captured_combine_end != nullptr) CUDACHECK(cudaEventDestroy(captured_combine_end));

    // Helper to calculate stats from times vector (skip first iteration if we have more than 1)
    auto calc_stats = [](const std::vector<float>& times, size_t data_bytes) -> BenchResult {
        // For HT mode with only 1 iteration, don't skip any - use all data
        // For LL mode with multiple iterations, skip the first (warmup outlier)
        std::vector<float> times_trimmed;
        if (times.size() > 1) {
            times_trimmed.assign(times.begin() + 1, times.end());
        } else {
            times_trimmed = times;  // Use all data when we only have 1 iteration
        }

        BenchResult result;
        if (times_trimmed.empty()) {
            result.avg_ms = 0;
            result.min_ms = 0;
            result.max_ms = 0;
            result.throughput_gbps = 0;
        } else {
            result.avg_ms = std::accumulate(times_trimmed.begin(), times_trimmed.end(), 0.0) / times_trimmed.size();
            result.min_ms = *std::min_element(times_trimmed.begin(), times_trimmed.end());
            result.max_ms = *std::max_element(times_trimmed.begin(), times_trimmed.end());
            std::vector<float> sorted(times_trimmed);
            std::sort(sorted.begin(), sorted.end());
            auto pct = [&](double q) {
                size_t k = static_cast<size_t>(std::ceil(q * sorted.size()));
                if (k == 0) {
                    k = 1;
                }
                if (k > sorted.size()) {
                    k = sorted.size();
                }
                return static_cast<double>(sorted[k - 1]);
            };
            result.p50_ms = pct(0.50);
            result.p99_ms = pct(0.99);
            result.throughput_gbps = data_bytes == 0 || result.avg_ms <= 0
                ? 0
                : (data_bytes / 1e9) / (result.avg_ms / 1000.0);
        }
        return result;
    };

    PairedBenchResult result;
    result.dispatch = calc_stats(dispatch_times, dispatch_bytes);
    result.combine = calc_stats(combine_times, combine_bytes);
    result.total = calc_stats(total_times, dispatch_bytes + combine_bytes);

    return result;
}

// LL wire-payload bytes: excludes transport/protocol headers but includes
// recipe-owned packet metadata (such as NVFP4 block and global scales).
struct LowLatencyBytes {
    size_t dispatch_bytes; // physical recipe bytes carried by the transport
    size_t combine_bytes;
    size_t dispatch_algorithm_bytes; // unquantized token bytes represented by the algorithm
    size_t combine_algorithm_bytes;
    unsigned int num_valid_selections;
    unsigned int num_dispatch_messages;
    unsigned int num_combine_messages;
};

// Calculate bytes for Low Latency mode.
// Dispatch can be scales-forward or NONE-mode (bf16/fp16/fp32).
LowLatencyBytes calculateLowLatencyBytes(
    const int64_t* topk_idx_host,
    unsigned int num_tokens,
    unsigned int top_k,
    unsigned int hidden,
    unsigned int num_experts,
    int nRanks,
    ncclEpLayout_t layout,
    ncclEpDispQuant_t dispatch_quantization,
    ncclEpCombQuant_t combine_quantization,
    ncclDataType_t token_dtype,
    ncclDataType_t scales_forward_token_dtype) {
    LowLatencyBytes bytes = {0, 0, 0, 0, 0, 0, 0};

    const unsigned int num_local_experts = num_experts / static_cast<unsigned int>(nRanks);
    for (unsigned int token = 0; token < num_tokens; ++token) {
        std::set<int> destination_ranks;
        for (unsigned int k = 0; k < top_k; ++k) {
            const int64_t expert = topk_idx_host[token * top_k + k];
            if (expert >= 0 && expert < static_cast<int64_t>(num_experts)) {
                bytes.num_valid_selections++;
                destination_ranks.insert(static_cast<int>(expert / num_local_experts));
            }
        }
        bytes.num_dispatch_messages += static_cast<unsigned int>(destination_ranks.size());
    }
    bytes.num_combine_messages = layout == NCCL_EP_LAYOUT_RANK_MAJOR
        ? bytes.num_dispatch_messages : bytes.num_valid_selections;

    const bool packed_fp4 = dispatch_quantization == NCCL_EP_DISP_QUANT_FWD &&
        usesPackedFp4Shape(scales_forward_token_dtype);
    size_t quantized_payload_bytes = 0;
    if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD) {
        quantized_payload_bytes = packed_fp4
            ? hidden / 2 + hidden / PACKED_FP4_ELEMENTS_PER_SCALE * scaleElemBytes()
            : hidden * tokenElemBytes(scales_forward_token_dtype) +
                  benchmarkScalesPerToken(dispatch_quantization, hidden) * scaleElemBytes();
    } else if (dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        quantized_payload_bytes = hidden + hidden / DS_FP8E3M4_ELEMENTS_PER_SCALE * sizeof(float);
    }
    const size_t none_payload_bytes = hidden * tokenElemBytes(token_dtype);

    // Dispatch: scales-forward or NONE-mode based on config
    switch (dispatch_quantization) {
        case NCCL_EP_DISP_QUANT_NONE:
            bytes.dispatch_bytes = static_cast<size_t>(bytes.num_dispatch_messages) * none_payload_bytes;
            break;
        case NCCL_EP_DISP_QUANT_FWD:
        case NCCL_EP_DISP_QUANT_DS_FP8E3M4:
            bytes.dispatch_bytes = static_cast<size_t>(bytes.num_dispatch_messages) * quantized_payload_bytes;
            break;
        default:
            fprintf(stderr, "NCCL EP benchmark warning: unsupported dispatch recipe %d\n",
                    static_cast<int>(dispatch_quantization));
            return bytes;
    }
    size_t combine_payload_bytes = none_payload_bytes;
    if (combine_quantization == NCCL_EP_COMB_QUANT_NVFP4) {
        const size_t nvfp4_packet_bytes = hidden / 2 + hidden / 16 + sizeof(float);
        combine_payload_bytes = (nvfp4_packet_bytes + sizeof(int4) - 1) & ~(sizeof(int4) - 1);
    }
    bytes.combine_bytes = static_cast<size_t>(bytes.num_combine_messages) * combine_payload_bytes;
    bytes.dispatch_algorithm_bytes = static_cast<size_t>(bytes.num_dispatch_messages) * none_payload_bytes;
    bytes.combine_algorithm_bytes = static_cast<size_t>(bytes.num_combine_messages) * none_payload_bytes;

    return bytes;
}

// Six bandwidth metrics for High Throughput mode, all dividing by measured time t. All six are
// measured, never derived from one another: they count at different granularities (destination rank
// vs destination node, consumed vs landed), so no one of them is the difference of two others.
// See docs/documentation/benchmark_analysis.md for the topology model and worked examples.
//
//  Send-side (this rank dispatching tokens to experts):
//   total_send     — every destination rank, whichever path carries the token
//   nvl_send       — every NVLink write this rank issues: destinations on this node for its own
//                    tokens, plus the fan-out it performs as landing rank
//   scale_out_send — one entry per remote destination node, plus the rail-self entry unless
//                    --ignore-local-traffic
//
//  Recv-side (this rank's experts receiving tokens):
//   total_recv     — every token this rank's experts consume, from any source
//   nvl_recv       — the tokens of total_recv that arrived over NVLink
//   scale_out_recv — tokens landed from a rail team member on another node, plus this rank's own
//                    tokens for its own experts unless --ignore-local-traffic
//
// Summed across ranks each send counter equals its recv counter; a mismatch is an accounting bug.
struct HtByteTotals {
    size_t total_send;
    size_t nvl_send;
    size_t scale_out_send;
    size_t total_recv;
    size_t nvl_recv;
    size_t scale_out_recv;
};

struct HighThroughputBytes {
    HtByteTotals dispatch;
    HtByteTotals combine;
    unsigned int total_send_tokens;
    unsigned int nvl_send_tokens;
    unsigned int scale_out_send_tokens;
    unsigned int total_recv_tokens;
    unsigned int nvl_recv_tokens;
    unsigned int scale_out_recv_tokens;
    // Routing weights, counted per top-k pick rather than per token copy: a destination needs one
    // fp32 per pick it hosts, not a row sized to the caller's full top-k. Six counters mirroring
    // the token ones, since a copy's weight share depends on which destination it is.
    unsigned int total_send_picks;
    unsigned int nvl_send_picks;
    unsigned int scale_out_send_picks;
    unsigned int total_recv_picks;
    unsigned int nvl_recv_picks;
    unsigned int scale_out_recv_picks;
};

// Takes a total summed over all ranks and returns MB per rank.
static double htMbPerRank(size_t total, int nRanks) {
    return static_cast<double>(total) / nRanks / 1e6;
}

// Takes totals summed over all ranks and prints GB/s per rank.
static void printHtBandwidthLine(const char* direction, size_t total, size_t nvl, size_t scale_out,
                                 int nRanks, double seconds) {
    const double per_rank_gb = 1.0 / (static_cast<double>(nRanks) * 1e9 * seconds);
    printf("             %s: total_bw=%.2f  nvl_bw=%.2f  scale_out_bw=%.2f GB/s\n", direction,
           static_cast<double>(total) * per_rank_gb, static_cast<double>(nvl) * per_rank_gb,
           static_cast<double>(scale_out) * per_rank_gb);
}

// Sum one pass's two legs across ranks.
static void htReduceLegs(const HighThroughputBytes& local, HtByteTotals* dispatch_out,
                         HtByteTotals* combine_out) {
    // One reduce per leg, over the struct as a flat array of the MPI element type. Two asserts
    // are needed: every member must BE that type, or the element count below is wrong; and the
    // struct must hold nothing else, or a member is silently dropped from the reduction.
    using ReduceWord = unsigned long;  // must match MPI_UNSIGNED_LONG
    static_assert(std::is_same_v<decltype(HtByteTotals::total_send), ReduceWord> &&
                      std::is_same_v<decltype(HtByteTotals::nvl_send), ReduceWord> &&
                      std::is_same_v<decltype(HtByteTotals::scale_out_send), ReduceWord> &&
                      std::is_same_v<decltype(HtByteTotals::total_recv), ReduceWord> &&
                      std::is_same_v<decltype(HtByteTotals::nvl_recv), ReduceWord> &&
                      std::is_same_v<decltype(HtByteTotals::scale_out_recv), ReduceWord>,
                  "every HtByteTotals member must match MPI_UNSIGNED_LONG");
    static_assert(sizeof(HtByteTotals) ==
                      sizeof(HtByteTotals::total_send) + sizeof(HtByteTotals::nvl_send) +
                          sizeof(HtByteTotals::scale_out_send) + sizeof(HtByteTotals::total_recv) +
                          sizeof(HtByteTotals::nvl_recv) + sizeof(HtByteTotals::scale_out_recv),
                  "HtByteTotals must hold exactly these members, padding-free");
    constexpr int kLegFields = static_cast<int>(sizeof(HtByteTotals) / sizeof(ReduceWord));
    MPI_Reduce(&local.dispatch, dispatch_out, kLegFields, MPI_UNSIGNED_LONG, MPI_SUM, 0,
               MPI_COMM_WORLD);
    MPI_Reduce(&local.combine, combine_out, kLegFields, MPI_UNSIGNED_LONG, MPI_SUM, 0,
               MPI_COMM_WORLD);
}

// Adds the routing-weight term: one fp32 per top-k pick the destination hosts. Separate from
// htTokensToBytes because it scales with picks, not with token copies.
static void htAddPickBytes(const HighThroughputBytes& b, HtByteTotals* t, size_t bytes_per_pick) {
    t->total_send += b.total_send_picks * bytes_per_pick;
    t->nvl_send += b.nvl_send_picks * bytes_per_pick;
    t->scale_out_send += b.scale_out_send_picks * bytes_per_pick;
    t->total_recv += b.total_recv_picks * bytes_per_pick;
    t->nvl_recv += b.nvl_recv_picks * bytes_per_pick;
    t->scale_out_recv += b.scale_out_recv_picks * bytes_per_pick;
}

static HtByteTotals htTokensToBytes(const HighThroughputBytes& b, size_t bytes_per_token) {
    HtByteTotals t = {};
    t.total_send = b.total_send_tokens * bytes_per_token;
    t.nvl_send = b.nvl_send_tokens * bytes_per_token;
    t.scale_out_send = b.scale_out_send_tokens * bytes_per_token;
    t.total_recv = b.total_recv_tokens * bytes_per_token;
    t.nvl_recv = b.nvl_recv_tokens * bytes_per_token;
    t.scale_out_recv = b.scale_out_recv_tokens * bytes_per_token;
    return t;
}

// Calculate all six byte metrics from topk_idx for High Throughput mode. The send loop walks this
// rank's own routing; the recv loop replays every source rank's randperm routing (deterministic
// from seed = src_rank + 42) and also credits nvl_send with the fan-out myRank issues as a landing
// rank. Token and pick counts are direction-independent, so the pass only picks which leg carries
// the routing weights.
HighThroughputBytes calculateHighThroughputBytes(
    const int64_t* topk_idx_host,
    unsigned int num_tokens,
    const unsigned int* num_tokens_per_rank,
    unsigned int top_k,
    unsigned int num_experts,
    unsigned int hidden,
    int myRank,
    int nRanks,
    ncclEpDispQuant_t dispatch_quantization,
    int lsa_team_size,
    ncclDataType_t token_dtype,
    ncclDataType_t scales_forward_token_dtype,
    ncclEpPassDir_t pass,
    bool ignore_local_traffic) {
    HighThroughputBytes bytes = {};

    int local_node = myRank / lsa_team_size;
    unsigned int num_experts_per_rank = num_experts / static_cast<unsigned int>(nRanks);

    // Send side: walk this rank's own routing.
    for (unsigned int t = 0; t < num_tokens; t++) {
        // Tally this token's picks per destination before emitting, because a destination's weight
        // share is how many picks it hosts -- which the old dedup-and-continue shape discarded.
        std::map<int, unsigned int> picks_per_rank;
        std::map<int, unsigned int> picks_per_node;
        for (unsigned int k = 0; k < top_k; k++) {
            int64_t expert_id = topk_idx_host[t * top_k + k];
            if (expert_id < 0) continue;
            int target_rank = static_cast<int>(expert_id / num_experts_per_rank);
            picks_per_rank[target_rank]++;
            picks_per_node[target_rank / lsa_team_size]++;
        }

        // Per destination rank: two experts on one rank are a single token copy on the wire, but
        // that copy still carries both their weights.
        for (const auto& [target_rank, picks] : picks_per_rank) {
            bytes.total_send_tokens++;
            bytes.total_send_picks += picks;
            if (target_rank / lsa_team_size == local_node) {
                // Every peer on this node gets its own NVLink copy from this rank.
                bytes.nvl_send_tokens++;
                bytes.nvl_send_picks += picks;
            }
        }

        // Per destination node: one put per node, the landing rank fans it out from there. The
        // local node is included -- those entries are NVLink writes, not NIC traffic, and are also
        // counted in nvl_send. --ignore-local-traffic drops them; use that form whenever the column
        // is compared against RDMA line rate.
        for (const auto& [target_node, picks] : picks_per_node) {
            if (target_node == local_node && ignore_local_traffic) continue;
            bytes.scale_out_send_tokens++;
            bytes.scale_out_send_picks += picks;
        }
    }

    // Recv side: replay every source rank's routing, deterministic because each rank uses the same
    // seed (src_rank + 42) and shuffle. Which link carried a token follows from its source: a rank
    // puts to another node once, addressed to the rank sharing its index within the node -- its rail
    // team member -- which then fans the token out over NVLink to the experts on its node.
    std::vector<int64_t> src_perm(num_experts);
    // Per-token dedup of destination ranks on this node, stamped rather than cleared to keep the
    // inner loop allocation-free. Indexed by slot within the node, so any node size works.
    std::vector<unsigned int> local_dst_stamp(lsa_team_size, 0);
    unsigned int stamp = 0;
    for (int src_rank = 0; src_rank < nRanks; src_rank++) {
        const bool src_is_on_my_node = (src_rank / lsa_team_size == local_node);
        // src_is_on_my_node && in_my_rail_team means src_rank == myRank, since a node holds one
        // member of each rail team.
        const bool in_my_rail_team = (src_rank % lsa_team_size == myRank % lsa_team_size);

        const bool i_land_from_another_node = in_my_rail_team && src_rank != myRank;
        // myRank is its own rail-team member on this node, so it is the landing rank for its own
        // node, mirroring the send side's one entry per destination node including the local one.
        const bool count_my_own_tokens = in_my_rail_team && src_rank == myRank && !ignore_local_traffic;
        // The only consumed tokens that did not travel over NVLink are the ones myRank landed itself.
        const bool consumed_tokens_came_over_nvlink = src_is_on_my_node || !in_my_rail_team;
        // Landing a token also obliges myRank to fan it out over NVLink, which belongs in nvl_send.
        // myRank's own tokens are excluded: the send loop already counted their local destinations.
        const bool i_fan_out_for_this_source = i_land_from_another_node;

        unsigned int src_tokens = num_tokens_per_rank[src_rank];
        std::mt19937 src_gen(src_rank + 42);
        std::iota(src_perm.begin(), src_perm.end(), 0);
        for (unsigned int t = 0; t < src_tokens; t++) {
            std::shuffle(src_perm.begin(), src_perm.end(), src_gen);
            // Counted once per (src_rank, token), however many experts picked it. The fan-out is
            // per destination rank, so dedup those: two experts on one local rank share one write.
            stamp++;
            bool targets_me = false;
            unsigned int local_dst_ranks = 0;
            // Picks are tallied alongside the dedup: my experts' own share, and the share for every
            // expert on this node, which is what a landing rank must receive and fan out.
            unsigned int picks_for_me = 0;
            unsigned int picks_for_my_node = 0;
            for (unsigned int k = 0; k < top_k; k++) {
                int target_rank = static_cast<int>(src_perm[k] / num_experts_per_rank);
                if (target_rank == myRank) {
                    targets_me = true;
                    picks_for_me++;
                }
                if (target_rank / lsa_team_size != local_node) continue;
                picks_for_my_node++;
                unsigned int slot = static_cast<unsigned int>(target_rank % lsa_team_size);
                if (local_dst_stamp[slot] == stamp) continue;
                local_dst_stamp[slot] = stamp;
                local_dst_ranks++;
            }
            if (targets_me) {
                bytes.total_recv_tokens++;
                bytes.total_recv_picks += picks_for_me;
                if (consumed_tokens_came_over_nvlink) {
                    bytes.nvl_recv_tokens++;
                    bytes.nvl_recv_picks += picks_for_me;
                }
            }
            // The same predicate on both arms -- "this node wanted the token" -- because myRank
            // lands for its own node exactly as a rail peer lands for theirs. Using targets_me on
            // the local arm would pair a per-node send entry with a per-rank recv one.
            if (i_land_from_another_node ? local_dst_ranks > 0
                                         : (count_my_own_tokens && local_dst_ranks > 0)) {
                bytes.scale_out_recv_tokens++;
                // A landing rank receives the whole node's share, not just its own experts'.
                bytes.scale_out_recv_picks += picks_for_my_node;
            }
            // One NVLink copy to every local destination except myRank: a landing rank takes its own
            // share straight off the landing buffer, which is a local store and not an NVLink hop.
            if (i_fan_out_for_this_source) {
                bytes.nvl_send_tokens += local_dst_ranks - (targets_me ? 1u : 0u);
                bytes.nvl_send_picks += picks_for_my_node - picks_for_me;
            }
        }
    }

    // NONE-mode token bytes: hidden * elem_bytes (2 for bf16/fp16, 4 for fp32).
    const size_t none_bytes_per_token = hidden * tokenElemBytes(token_dtype);
    size_t dispatch_bytes_per_token = 0;
    switch (dispatch_quantization) {
        case NCCL_EP_DISP_QUANT_NONE:
            dispatch_bytes_per_token = none_bytes_per_token;
            break;
        case NCCL_EP_DISP_QUANT_FWD:
            dispatch_bytes_per_token = usesPackedFp4Shape(scales_forward_token_dtype)
                ? hidden / 2 + hidden / PACKED_FP4_ELEMENTS_PER_SCALE * scaleElemBytes()
                : hidden * tokenElemBytes(scales_forward_token_dtype) +
                      benchmarkScalesPerToken(dispatch_quantization, hidden) * scaleElemBytes();
            break;
        default:
            fprintf(stderr, "NCCL EP benchmark warning: unsupported dispatch recipe %d\n",
                    static_cast<int>(dispatch_quantization));
            return bytes;
    }

    // Combine moves the caller dtype; dispatch follows the dispatch recipe, so its per-token size
    // is a different number and is computed above.
    const size_t combine_bytes_per_token = none_bytes_per_token;

    // Count only the data expected to be routed over the hardware bus (NVLink / RDMA): the token,
    // its routing weight on the legs that carry one -- forward dispatch and backward combine -- and
    // the quantization the user configured. Nothing here peeks into the application side: no routing
    // metadata, no internal dense/compact decode, because we do not want to mix the layers.
    // More details in docs/documentation/benchmark_analysis.md, linked from the README.
    const size_t weight_bytes = sizeof(float);
    const bool dispatch_carries_weights = (pass == NCCL_EP_FWD_PASS);
    const bool combine_carries_weights = (pass == NCCL_EP_BWD_PASS);

    bytes.dispatch = htTokensToBytes(bytes, dispatch_bytes_per_token);
    bytes.combine = htTokensToBytes(bytes, combine_bytes_per_token);
    if (dispatch_carries_weights) htAddPickBytes(bytes, &bytes.dispatch, weight_bytes);
    if (combine_carries_weights) htAddPickBytes(bytes, &bytes.combine, weight_bytes);

    return bytes;
}

// Print LL benchmark results with MPI aggregation across ranks.
void printLowLatencyResults(
    int myRank,
    int nRanks,
    const BenchResult& dispatch_result,
    const BenchResult& combine_result,
    const BenchResult& combined_result,
    KernelTimer& ktimer,
    const LowLatencyBytes& ll_bytes,
    bool dispatch_only) {
    // Uncomment for detailed per-rank results
    // // Print per-rank results
    // printf("[Rank %d] Dispatch:         avg=%.2f us, min=%.2f us, max=%.2f us, throughput=%.2f GB/s\n",
    //        myRank,
    //        dispatch_result.avg_ms * 1000, dispatch_result.min_ms * 1000, dispatch_result.max_ms * 1000,
    //        dispatch_result.throughput_gbps);

    // printf("[Rank %d] Combine:          avg=%.2f us, min=%.2f us, max=%.2f us, throughput=%.2f GB/s\n",
    //        myRank,
    //        combine_result.avg_ms * 1000, combine_result.min_ms * 1000, combine_result.max_ms * 1000,
    //        combine_result.throughput_gbps);

    // printf("[Rank %d] Dispatch+Combine: avg=%.2f us, min=%.2f us, max=%.2f us, throughput=%.2f GB/s\n",
    //        myRank,
    //        combined_result.avg_ms * 1000, combined_result.min_ms * 1000, combined_result.max_ms * 1000,
    //        combined_result.throughput_gbps);

    // Aggregate latency results across ranks
    double local_dispatch_avg = dispatch_result.avg_ms;
    double local_dispatch_min = dispatch_result.min_ms;
    double local_dispatch_max = dispatch_result.max_ms;
    double local_combine_avg = combine_result.avg_ms;
    double local_combine_min = combine_result.min_ms;
    double local_combine_max = combine_result.max_ms;
    double local_total_avg = combined_result.avg_ms;
    double local_total_min = combined_result.min_ms;
    double local_total_max = combined_result.max_ms;

    const unsigned long long local_dispatch_bytes = ll_bytes.dispatch_bytes;
    const unsigned long long local_combine_bytes = ll_bytes.combine_bytes;
    const unsigned long long local_dispatch_algorithm_bytes = ll_bytes.dispatch_algorithm_bytes;
    const unsigned long long local_combine_algorithm_bytes = ll_bytes.combine_algorithm_bytes;
    const double dispatch_algorithm_factor = local_dispatch_bytes == 0 ? 0.0 :
        static_cast<double>(local_dispatch_algorithm_bytes) / local_dispatch_bytes;
    const double combine_algorithm_factor = local_combine_bytes == 0 ? 0.0 :
        static_cast<double>(local_combine_algorithm_bytes) / local_combine_bytes;
    const double total_algorithm_factor = local_dispatch_bytes + local_combine_bytes == 0 ? 0.0 :
        static_cast<double>(local_dispatch_algorithm_bytes + local_combine_algorithm_bytes) /
        (local_dispatch_bytes + local_combine_bytes);
    const unsigned long long local_dispatch_messages = ll_bytes.num_dispatch_messages;
    const unsigned long long local_combine_messages = ll_bytes.num_combine_messages;
    const unsigned long long local_valid_selections = ll_bytes.num_valid_selections;
    unsigned long long global_dispatch_bytes = 0, global_combine_bytes = 0;
    unsigned long long global_dispatch_messages = 0, global_combine_messages = 0;
    unsigned long long global_valid_selections = 0;
    MPI_Reduce(
        &local_dispatch_bytes, &global_dispatch_bytes, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(
        &local_combine_bytes, &global_combine_bytes, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(
        &local_dispatch_messages,
        &global_dispatch_messages,
        1,
        MPI_UNSIGNED_LONG_LONG,
        MPI_SUM,
        0,
        MPI_COMM_WORLD);
    MPI_Reduce(
        &local_combine_messages,
        &global_combine_messages,
        1,
        MPI_UNSIGNED_LONG_LONG,
        MPI_SUM,
        0,
        MPI_COMM_WORLD);
    MPI_Reduce(
        &local_valid_selections,
        &global_valid_selections,
        1,
        MPI_UNSIGNED_LONG_LONG,
        MPI_SUM,
        0,
        MPI_COMM_WORLD);

    double global_dispatch_avg, global_dispatch_min, global_dispatch_max;
    double global_combine_avg, global_combine_min, global_combine_max;
    double global_total_avg, global_total_min, global_total_max;
    // Percentiles: mean over ranks of each rank's per-iteration percentile.
    double local_pct[6] = {dispatch_result.p50_ms, dispatch_result.p99_ms, combine_result.p50_ms,
                           combine_result.p99_ms, combined_result.p50_ms, combined_result.p99_ms};
    double global_pct[6] = {0, 0, 0, 0, 0, 0};
    MPI_Reduce(local_pct, global_pct, 6, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    for (double& v : global_pct) {
        v /= nRanks;
    }

    MPI_Reduce(&local_dispatch_avg, &global_dispatch_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_dispatch_min, &global_dispatch_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_dispatch_max, &global_dispatch_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_avg, &global_combine_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_min, &global_combine_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_max, &global_combine_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_avg, &global_total_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_min, &global_total_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_max, &global_total_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Gather throughput min/max with rank info using MPI_MINLOC/MPI_MAXLOC
    struct {
        double value;
        int rank;
    } local_dispatch_tp, local_combine_tp, local_total_tp;
    struct {
        double value;
        int rank;
    } global_dispatch_tp_min, global_dispatch_tp_max;
    struct {
        double value;
        int rank;
    } global_combine_tp_min, global_combine_tp_max;
    struct {
        double value;
        int rank;
    } global_total_tp_min, global_total_tp_max;

    local_dispatch_tp.value = dispatch_result.throughput_gbps;
    local_dispatch_tp.rank = myRank;
    local_combine_tp.value = combine_result.throughput_gbps;
    local_combine_tp.rank = myRank;
    local_total_tp.value = combined_result.throughput_gbps;
    local_total_tp.rank = myRank;

    double global_dispatch_tp_sum = 0.0;
    double global_combine_tp_sum = 0.0;
    double global_total_tp_sum = 0.0;
    MPI_Reduce(
        &local_dispatch_tp.value, &global_dispatch_tp_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(
        &local_combine_tp.value, &global_combine_tp_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(
        &local_total_tp.value, &global_total_tp_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_dispatch_tp, &global_dispatch_tp_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_dispatch_tp, &global_dispatch_tp_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_tp, &global_combine_tp_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_tp, &global_combine_tp_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_tp, &global_total_tp_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_tp, &global_total_tp_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);

    double dispatch_kernel_avg = 0.0, combine_kernel_avg = 0.0;
    double dispatch_kernel_min = 0.0, combine_kernel_min = 0.0;
    double dispatch_kernel_max = 0.0, combine_kernel_max = 0.0;
    double dispatch_kernel_tp_sum = 0.0, combine_kernel_tp_sum = 0.0;
    double dispatch_kernel_tp_min = 0.0, combine_kernel_tp_min = 0.0;
    double dispatch_kernel_tp_max = 0.0, combine_kernel_tp_max = 0.0;
    if (ktimer.is_valid()) {
        double local_disp_kern = ktimer.get_avg_us("dispatch");
        double local_comb_kern = ktimer.get_avg_us("combine");
        const double local_disp_kern_tp = local_disp_kern <= 0 || local_dispatch_bytes == 0
            ? 0
            : (local_dispatch_bytes / 1e9) / (local_disp_kern / 1e6);
        const double local_comb_kern_tp = local_comb_kern <= 0 || local_combine_bytes == 0
            ? 0
            : (local_combine_bytes / 1e9) / (local_comb_kern / 1e6);
        double global_disp_kern = 0.0, global_comb_kern = 0.0;
        MPI_Reduce(&local_disp_kern, &global_disp_kern, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_comb_kern, &global_comb_kern, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        dispatch_kernel_avg = global_disp_kern / nRanks;
        combine_kernel_avg = global_comb_kern / nRanks;
        MPI_Reduce(&local_disp_kern, &dispatch_kernel_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_comb_kern, &combine_kernel_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_disp_kern, &dispatch_kernel_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_comb_kern, &combine_kernel_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(
            &local_disp_kern_tp, &dispatch_kernel_tp_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(
            &local_comb_kern_tp, &combine_kernel_tp_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(
            &local_disp_kern_tp, &dispatch_kernel_tp_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(
            &local_comb_kern_tp, &combine_kernel_tp_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(
            &local_disp_kern_tp, &dispatch_kernel_tp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(
            &local_comb_kern_tp, &combine_kernel_tp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    // Print summary on rank 0
    if (myRank == 0) {
        global_dispatch_avg /= nRanks;
        global_combine_avg /= nRanks;
        global_total_avg /= nRanks;

        const double mean_dispatch_bytes = static_cast<double>(global_dispatch_bytes) / nRanks;
        const double mean_combine_bytes = static_cast<double>(global_combine_bytes) / nRanks;
        const double mean_dispatch_messages = static_cast<double>(global_dispatch_messages) / nRanks;
        const double mean_combine_messages = static_cast<double>(global_combine_messages) / nRanks;
        const double mean_valid_selections = static_cast<double>(global_valid_selections) / nRanks;
        const double avg_dispatch_tp = global_dispatch_tp_sum / nRanks;
        const double avg_combine_tp = global_combine_tp_sum / nRanks;
        const double avg_total_tp = global_total_tp_sum / nRanks;

        printf("\n=== Summary (Low Latency, across %d ranks) ===\n", nRanks);

        printf("\n--- Host-observed performance ---\n");

        printf("Dispatch:  avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n", global_dispatch_avg * 1000,
               global_dispatch_min * 1000, global_dispatch_max * 1000, global_pct[0] * 1000, global_pct[1] * 1000);
        printf("          bus bandwidth (excl. protocol headers): avg=%.2f GB/s, min=%.2f GB/s (rank %d), max=%.2f GB/s (rank %d)\n",
               avg_dispatch_tp, global_dispatch_tp_min.value, global_dispatch_tp_min.rank, global_dispatch_tp_max.value,
               global_dispatch_tp_max.rank);
        printf("          algorithm bandwidth: avg=%.2f GB/s, min=%.2f GB/s, max=%.2f GB/s\n",
               avg_dispatch_tp * dispatch_algorithm_factor, global_dispatch_tp_min.value * dispatch_algorithm_factor,
               global_dispatch_tp_max.value * dispatch_algorithm_factor);
        if (!dispatch_only) {
            printf("Combine:   avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n", global_combine_avg * 1000,
                   global_combine_min * 1000, global_combine_max * 1000, global_pct[2] * 1000, global_pct[3] * 1000);
            printf("          bus bandwidth (excl. protocol headers): avg=%.2f GB/s, min=%.2f GB/s (rank %d), max=%.2f GB/s (rank %d)\n",
                   avg_combine_tp, global_combine_tp_min.value, global_combine_tp_min.rank,
                   global_combine_tp_max.value, global_combine_tp_max.rank);
            printf("          algorithm bandwidth: avg=%.2f GB/s, min=%.2f GB/s, max=%.2f GB/s\n",
                   avg_combine_tp * combine_algorithm_factor, global_combine_tp_min.value * combine_algorithm_factor,
                   global_combine_tp_max.value * combine_algorithm_factor);
            printf("Total (D+C):      avg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n", global_total_avg * 1000,
                   global_total_min * 1000, global_total_max * 1000, global_pct[4] * 1000, global_pct[5] * 1000);
            printf("          bus bandwidth (excl. protocol headers): avg=%.2f GB/s, min=%.2f GB/s (rank %d), max=%.2f GB/s (rank %d)\n",
                   avg_total_tp, global_total_tp_min.value, global_total_tp_min.rank,
                   global_total_tp_max.value, global_total_tp_max.rank);
            printf("          algorithm bandwidth: avg=%.2f GB/s, min=%.2f GB/s, max=%.2f GB/s\n",
                   avg_total_tp * total_algorithm_factor, global_total_tp_min.value * total_algorithm_factor,
                   global_total_tp_max.value * total_algorithm_factor);
        }

        printf("\n--- Kernel-only performance ---\n");
        if (ktimer.is_valid()) {
            printf("Dispatch:    avg=%.2f us, min=%.2f us, max=%.2f us\n", dispatch_kernel_avg, dispatch_kernel_min,
                   dispatch_kernel_max);
            printf("          bus bandwidth (excl. protocol headers): avg=%.2f GB/s, min=%.2f GB/s, max=%.2f GB/s\n",
                   dispatch_kernel_tp_sum / nRanks,
                   dispatch_kernel_tp_min,
                   dispatch_kernel_tp_max);
            printf("          algorithm bandwidth: avg=%.2f GB/s, min=%.2f GB/s, max=%.2f GB/s\n",
                   dispatch_kernel_tp_sum / nRanks * dispatch_algorithm_factor,
                   dispatch_kernel_tp_min * dispatch_algorithm_factor,
                   dispatch_kernel_tp_max * dispatch_algorithm_factor);
            if (!dispatch_only) {
                printf("Combine:     avg=%.2f us, min=%.2f us, max=%.2f us\n", combine_kernel_avg,
                       combine_kernel_min, combine_kernel_max);
                printf("          bus bandwidth (excl. protocol headers): avg=%.2f GB/s, min=%.2f GB/s, max=%.2f GB/s\n",
                       combine_kernel_tp_sum / nRanks,
                       combine_kernel_tp_min,
                       combine_kernel_tp_max);
                printf("          algorithm bandwidth: avg=%.2f GB/s, min=%.2f GB/s, max=%.2f GB/s\n",
                       combine_kernel_tp_sum / nRanks * combine_algorithm_factor,
                       combine_kernel_tp_min * combine_algorithm_factor,
                       combine_kernel_tp_max * combine_algorithm_factor);
            }
        } else {
            printf("  NOTE: CUPTI support was not compiled.\n");
        }

        printf("\nMean payload/rank: dispatch=%.2f MB (%.1f messages), combine=%.2f MB (%.1f messages), "
               "valid selections=%.1f\n",
               mean_dispatch_bytes / 1e6,
               mean_dispatch_messages,
               mean_combine_bytes / 1e6,
               mean_combine_messages,
               mean_valid_selections);
        fflush(stdout);
    }
}

// Print results for High Throughput mode.
// local_kernel_dk_us / local_kernel_ck_us: per-rank CUPTI kernel times for the per-rank lines.
// All "global_*" parameters are raw MPI_SUM across all ranks (rank 0 only; 0 on other ranks).
// The function averages them by nRanks before use.
void printHighThroughputResults(
    int myRank,
    int nRanks,
    const BenchResult& dispatch_result,
    const BenchResult& combine_result,
    const BenchResult& combined_result,
    KernelTimer& ktimer,
    const HighThroughputBytes& ht_bytes,
    const HtByteTotals& dispatch_totals,
    const HtByteTotals& combine_totals,
    ncclEpDispQuant_t dispatch_quantization,
    ncclEpCombQuant_t combine_quantization,
    bool dispatch_only) {
    const bool combine_bw_unavailable = (combine_quantization == NCCL_EP_COMB_QUANT_MXFP8);
    const char* kCombineBwNote =
        "             (combine BW withheld: MXFP8 repacks rows internally, so counted bytes are "
        "not what crosses the link)\n";
    double local_dispatch_avg = dispatch_result.avg_ms;
    double local_dispatch_min = dispatch_result.min_ms;
    double local_dispatch_max = dispatch_result.max_ms;
    double local_combine_avg = combine_result.avg_ms;
    double local_combine_min = combine_result.min_ms;
    double local_combine_max = combine_result.max_ms;
    double local_total_avg = combined_result.avg_ms;
    double local_total_min = combined_result.min_ms;
    double local_total_max = combined_result.max_ms;

    double global_dispatch_avg, global_dispatch_min, global_dispatch_max;
    double global_combine_avg, global_combine_min, global_combine_max;
    double global_total_avg, global_total_min, global_total_max;

    MPI_Reduce(&local_dispatch_avg, &global_dispatch_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_dispatch_min, &global_dispatch_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_dispatch_max, &global_dispatch_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_avg, &global_combine_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_min, &global_combine_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_combine_max, &global_combine_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_avg, &global_total_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_min, &global_total_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total_max, &global_total_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Obtain kernel times from CUPTI if available
    double global_kernel_dk_us = 0.0, global_kernel_ck_us = 0.0;
    double global_kernel_pk_us = 0.0, global_kernel_lr_us = 0.0;
    double global_dispatch_pro_us = 0.0;
    double global_dispatch_epi_us = 0.0;
    double global_combine_pro_us = 0.0;
    double global_combine_epi_us = 0.0;
    double local_combine_epi_us = 0.0;
    double local_dispatch_kernel_us = 0.0;
    double local_combine_kernel_us = 0.0;
    double local_dup_kernel_us = 0.0;
    double local_reduce_kernel_us = 0.0;
    double local_dispatch_pro_us = 0.0;
    double local_dispatch_epi_us = 0.0;
    double local_combine_pro_us = 0.0;
    // Unfused EM pull/push sync (NCCL_EP_HT_UNFUSED_SYNC): head/tail sync run as
    // standalone kernels, so CUPTI reports them separately here. Zero when fused.
    double global_head_sync_us = 0.0, global_tail_sync_us = 0.0;
    double local_head_sync_us = 0.0, local_tail_sync_us = 0.0;
    // Per-phase sync launches and the peer-gate signal kernel (NCCL_EP_HT_COMBINE_PEER_GATE), summed over ranks:
    // head_disp, head_comb, tail_disp, tail_comb, peer_signal. A phase that does not run adds 0.
    double global_phase_sync_us[5] = {0, 0, 0, 0, 0};
    if (ktimer.is_valid()) {
        // The pull-push variant (ht_dispatch_pull/ht_combine_push) never co-runs with the shared
        // main kernel (ht_dispatch/ht_combine), so sum the two disjoint buckets for the active time.
        local_dispatch_kernel_us =
            ktimer.get_avg_us("ht_dispatch_kernel") + ktimer.get_avg_us("ht_dispatch_pull_kernel");
        local_combine_kernel_us =
            ktimer.get_avg_us("ht_combine_kernel") + ktimer.get_avg_us("ht_combine_push_kernel");
        local_dup_kernel_us = ktimer.get_avg_us("local_dup_kernel");
        local_reduce_kernel_us = ktimer.get_avg_us("local_reduce_kernel");
        // Unordered multi-node pack prologue; 0.0 when inactive.
        local_dispatch_pro_us = ktimer.get_avg_us("local_dispatch_pack_kernel");
        // Local EM permute copy kernels (HT + EM + zero_copy != ON path); 0.0 when inactive.
        local_dispatch_epi_us = ktimer.get_avg_us("local_permute_dup");
        local_combine_pro_us = ktimer.get_avg_us("local_permute_reduce");
        // Push EM combine epilogue: the final team_size reduce.
        local_combine_epi_us = ktimer.get_avg_us("ht_combine_epi_reduce_kernel");
        // Standalone head/tail sync kernels (unfused EM pull/push); 0.0 when fused.
        local_head_sync_us = ktimer.get_avg_us("lsa_head_sync");
        local_tail_sync_us = ktimer.get_avg_us("lsa_tail_sync");
        MPI_Reduce(&local_head_sync_us, &global_head_sync_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        const double local_phase_sync_us[5] = {
            ktimer.get_split_avg_us("head_disp"), ktimer.get_split_avg_us("head_comb"),
            ktimer.get_split_avg_us("tail_disp"), ktimer.get_split_avg_us("tail_comb"),
            ktimer.get_avg_us("comb_peer_signal")};
        MPI_Reduce(local_phase_sync_us, global_phase_sync_us, 5, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_tail_sync_us, &global_tail_sync_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_dispatch_kernel_us, &global_kernel_dk_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_combine_kernel_us, &global_kernel_ck_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_dup_kernel_us, &global_kernel_pk_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_reduce_kernel_us, &global_kernel_lr_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_dispatch_pro_us, &global_dispatch_pro_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_dispatch_epi_us, &global_dispatch_epi_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_combine_pro_us, &global_combine_pro_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_combine_epi_us, &global_combine_epi_us, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    }

    // Uncomment for debugging
    // printf("[Rank %d] Dispatch:         total=%.2f us  kernel=%.2f us\n",
    //     myRank, dispatch_result.avg_ms * 1000, local_dispatch_kernel_us);
    // printf("[Rank %d] Combine:          total=%.2f us  kernel=%.2f us\n",
    //     myRank, combine_result.avg_ms * 1000, local_combine_kernel_us);
    // printf("[Rank %d] Dispatch+Combine: total=%.2f us\n", myRank, combined_result.avg_ms * 1000);

    if (myRank == 0) {
        global_dispatch_avg /= nRanks;
        global_combine_avg /= nRanks;
        global_total_avg /= nRanks;

        double dk_total_s = global_dispatch_avg * 1e-3;  // avg total dispatch time in seconds
        double ck_total_s = global_combine_avg * 1e-3;

        printf("\n=== Summary (High Throughput recipe %s, across %d ranks) ===\n",
               dispatchRecipeName(dispatch_quantization), nRanks);
        printf("NOTE: total time = kernel time + memcpyD2D + misc\n");

        // --- BW based on total time ---
        printf("--- BW based on total time ---\n");
        printf("Dispatch:    total=%.2f us (min=%.2f, max=%.2f)\n", global_dispatch_avg * 1000,
               global_dispatch_min * 1000, global_dispatch_max * 1000);
        if (dk_total_s > 0) {
            printHtBandwidthLine("recv", dispatch_totals.total_recv, dispatch_totals.nvl_recv,
                                 dispatch_totals.scale_out_recv, nRanks, dk_total_s);
            printHtBandwidthLine("send", dispatch_totals.total_send, dispatch_totals.nvl_send,
                                 dispatch_totals.scale_out_send, nRanks, dk_total_s);
        }
        if (!dispatch_only) {
            printf("Combine:     total=%.2f us (min=%.2f, max=%.2f)\n", global_combine_avg * 1000,
                   global_combine_min * 1000, global_combine_max * 1000);
            if (combine_bw_unavailable) {
                printf("%s", kCombineBwNote);
            } else if (ck_total_s > 0) {
                printHtBandwidthLine("send", combine_totals.total_recv, combine_totals.nvl_recv,
                                     combine_totals.scale_out_recv, nRanks, ck_total_s);
                printHtBandwidthLine("recv", combine_totals.total_send, combine_totals.nvl_send,
                                     combine_totals.scale_out_send, nRanks, ck_total_s);
            }
            printf("Total (D+C): avg=%.2f us, min=%.2f us, max=%.2f us\n", global_total_avg * 1000,
                   global_total_min * 1000, global_total_max * 1000);
        }

        // --- BW based on kernel time ---
        printf("\n--- BW based on kernel time ---\n");
        if (ktimer.is_valid()) {
            double avg_kernel_dk_us = global_kernel_dk_us / nRanks;
            double avg_kernel_ck_us = global_kernel_ck_us / nRanks;
            double avg_dispatch_pro_us = global_dispatch_pro_us / nRanks;
            double avg_dispatch_epi_us = (global_kernel_pk_us + global_dispatch_epi_us) / nRanks;
            double avg_combine_pro_us = (global_kernel_lr_us + global_combine_pro_us) / nRanks;
            double avg_combine_epi_us = global_combine_epi_us / nRanks;
            double dk_s = avg_kernel_dk_us / 1e6;
            double ck_s = avg_kernel_ck_us / 1e6;
            printf("Dispatch:    kernel=%.2f us\n", avg_kernel_dk_us);
            if (dk_s > 0) {
                printHtBandwidthLine("recv", dispatch_totals.total_recv, dispatch_totals.nvl_recv,
                                     dispatch_totals.scale_out_recv, nRanks, dk_s);
                printHtBandwidthLine("send", dispatch_totals.total_send, dispatch_totals.nvl_send,
                                     dispatch_totals.scale_out_send, nRanks, dk_s);
            }
            if (avg_dispatch_pro_us > 0.0) {
                printf("DispatchPrologue: kernel=%.2f us\n", avg_dispatch_pro_us);
            }
            if (avg_dispatch_epi_us > 0.0) {
                printf("DispatchEpilogue: kernel=%.2f us\n", avg_dispatch_epi_us);
            }

            if (!dispatch_only) {
                printf("Combine:     kernel=%.2f us\n", avg_kernel_ck_us);
                if (combine_bw_unavailable) {
                    printf("%s", kCombineBwNote);
                } else if (ck_s > 0) {
                    printHtBandwidthLine("send", combine_totals.total_recv, combine_totals.nvl_recv,
                                         combine_totals.scale_out_recv, nRanks, ck_s);
                    printHtBandwidthLine("recv", combine_totals.total_send, combine_totals.nvl_send,
                                         combine_totals.scale_out_send, nRanks, ck_s);
                }
                if (avg_combine_pro_us > 0.0) {
                    printf("CombinePrologue: kernel=%.2f us\n", avg_combine_pro_us);
                }
                if (avg_combine_epi_us > 0.0) {
                    printf("CombineEpilogue: kernel=%.2f us\n", avg_combine_epi_us);
                }
                double avg_head_sync_us = global_head_sync_us / nRanks;
                double avg_tail_sync_us = global_tail_sync_us / nRanks;
                double avg_sync_us = avg_head_sync_us + avg_tail_sync_us;
                // One launch per phase that runs: the peer gate drops the combine head sync and adds its signal.
                double avg_phase_sync_us[5];
                double sum_phase_sync_us = 0.0;
                for (int i = 0; i < 5; i++) {
                    avg_phase_sync_us[i] = global_phase_sync_us[i] / nRanks;
                    sum_phase_sync_us += avg_phase_sync_us[i];
                }
                if (avg_sync_us > 0.0) {
                    printf("UnfusedSync: head=%.2f us  tail=%.2f us  (per launch)\n",
                           avg_head_sync_us, avg_tail_sync_us);
                    printf("SyncSplit: head_disp=%.2f head_comb=%.2f tail_disp=%.2f tail_comb=%.2f peer_signal=%.2f us\n",
                           avg_phase_sync_us[0], avg_phase_sync_us[1], avg_phase_sync_us[2], avg_phase_sync_us[3],
                           avg_phase_sync_us[4]);
                }
                printf("Total (D+C): kernel=%.2f us\n", avg_kernel_dk_us + avg_kernel_ck_us + sum_phase_sync_us);
            }
        } else {
            printf("  NOTE: CUPTI support was not compiled.\n");
        }

        printf(
            "\nEffective bus payload bytes, dispatch leg (tokens + configured quantization + one "
            "fp32 routing weight per top-k pick where this leg carries them, per-rank avg): "
            "total_send=%.2f MB (%u tokens), nvl_send=%.2f MB (%u tokens), "
            "scale_out_send=%.2f MB (%u tokens), total_recv=%.2f MB (%u tokens), "
            "nvl_recv=%.2f MB (%u tokens), scale_out_recv=%.2f MB (%u tokens)\n",
            htMbPerRank(dispatch_totals.total_send, nRanks),
            ht_bytes.total_send_tokens,
            htMbPerRank(dispatch_totals.nvl_send, nRanks),
            ht_bytes.nvl_send_tokens,
            htMbPerRank(dispatch_totals.scale_out_send, nRanks),
            ht_bytes.scale_out_send_tokens,
            htMbPerRank(dispatch_totals.total_recv, nRanks),
            ht_bytes.total_recv_tokens,
            htMbPerRank(dispatch_totals.nvl_recv, nRanks),
            ht_bytes.nvl_recv_tokens,
            htMbPerRank(dispatch_totals.scale_out_recv, nRanks),
            ht_bytes.scale_out_recv_tokens);
    }
}

// Run NVTX profiling with labeled ranges for nsys analysis.
// Profiles one HandleCreate (to see AG + metadata processing) followed by
// num_iters paired Dispatch+Combine iterations.
void runNvtxProfiling(
    int myRank,
    int num_iters,
    std::function<void()> dispatch_fn,
    std::function<void()> combine_fn,
    std::function<void()> handle_create_fn,
    cudaStream_t stream) {
    if (myRank == 0) {
        printf("\n=== NVTX Profiling Mode ===\n");
        printf("Run with: nsys profile --stats=true mpirun ...\n\n");
    }

    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    CUDACHECK(cudaStreamSynchronize(stream));

    // Start CUDA profiler (for nsys --capture-range=cudaProfilerApi)
    cudaProfilerStart();

    // Profile HandleCreate to expose AG and metadata processing phases
    nvtxRangePush("HandleCreate");
    handle_create_fn();
    CUDACHECK(cudaStreamSynchronize(stream));
    nvtxRangePop();

    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Profile paired dispatch+combine iterations with individual labels
    // Note: cudaStreamSynchronize between dispatch and combine is required for HT mode
    // MPI_Barrier at end of each iteration ensures all ranks stay in sync (critical for HT mode)
    nvtxRangePush("Paired Dispatch+Combine Benchmark");
    for (int i = 0; i < num_iters; i++) {
        nvtxRangePush("Dispatch");
        dispatch_fn();
        CUDACHECK(cudaStreamSynchronize(stream));
        nvtxRangePop();
        nvtxRangePush("Combine");
        combine_fn();
        CUDACHECK(cudaStreamSynchronize(stream));
        nvtxRangePop();
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }
    nvtxRangePop();  // Paired Dispatch+Combine Benchmark

    cudaProfilerStop();

    if (myRank == 0) {
        printf("Profiling complete. Analyze with nsys-ui or nsys stats.\n");
    }
}

// Generate topk indices for LL mode (consistent with DeepEP test_low_latency.py)
// abs(randn)+1 scores → topk selection → random -1 masking (simulates dropped tokens)
void generateRandomTopkIndicesLL(
    int64_t* topk_idx_host,
    unsigned int num_tokens,
    unsigned int num_experts,
    unsigned int top_k,
    int rank,
    int seed) {
    // Seed with (seed + rank) for reproducibility across ranks
    std::mt19937 gen(seed + rank);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<std::pair<float, int>> score_idx(num_experts);

    for (unsigned int i = 0; i < num_tokens; i++) {
        // Generate random scores: abs(randn) + 1
        for (unsigned int e = 0; e < num_experts; e++) {
            float score = std::abs(dist(gen)) + 1.0f;
            score_idx[e] = {score, static_cast<int>(e)};
        }

        // Partial sort to get top-k (largest scores first)
        std::partial_sort(
            score_idx.begin(),
            score_idx.begin() + top_k,
            score_idx.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

        // Extract top-k expert indices (sorted by score, descending)
        for (unsigned int j = 0; j < top_k; j++) {
            topk_idx_host[i * top_k + j] = score_idx[j].second;
        }
    }

    // Randomly mask 10 positions with -1 (simulates dropped tokens).
    // Guarded on num_tokens > 0: zero-token ranks have no slots to mask, and
    // the distribution upper bound `num_tokens - 1` would underflow to
    // UINT_MAX on an unsigned 0, then index out-of-bounds into the empty
    // topk_idx_host buffer.
    // Skipped entirely under --disable-token-dropping for deterministic, drop-free runs.
    if (num_tokens > 0 && !g_disable_token_dropping) {
        std::uniform_int_distribution<unsigned int> token_dist(0, num_tokens - 1);
        std::uniform_int_distribution<unsigned int> topk_dist(0, top_k - 1);
        for (int i = 0; i < 10; i++) {
            unsigned int token_idx = token_dist(gen);
            unsigned int k_idx = topk_dist(gen);
            topk_idx_host[token_idx * top_k + k_idx] = -1;
        }
    }
}

// Per-rank token counts for the non-uniform-tokens sub-test.
// Same seed on every rank so all ranks agree without MPI exchange.
// Rank 0 is pinned to max_tokens and the last rank to zero.
static std::vector<unsigned int>
computeNonUniformTokensPerRank(unsigned int max_tokens, int nRanks, unsigned int seed = 0xEB12345u) {
    std::vector<unsigned int> out(nRanks);
    if (max_tokens == 0) {
        std::fill(out.begin(), out.end(), 0u);
        return out;
    }
    std::mt19937 rng(seed);
    // Sample inclusive of 0 so the asymmetric zero-tokens path is exercised.
    // The kernel's per-token loops degrade to no-ops at num_tokens=0 and
    // tensorHasBinding now accepts empty tensors, so a zero-tokens rank is
    // a valid configuration that must not regress.
    std::uniform_int_distribution<unsigned int> dist(0u, max_tokens);
    for (int r = 0; r < nRanks; r++) {
        out[r] = dist(rng);
    }
    out[0] = max_tokens;
    // Force at least one rank to 0 so the regression case is always exercised
    // (the random sample alone may not hit 0 for small nRanks).
    if (nRanks > 1) out[nRanks - 1] = 0u;
    return out;
}

// ep_bench side of the dispatch signal: the flags and their capacity.
struct DispatchSignalBench {
    ncclEpSignal_t sig = NCCL_EP_SIGNAL_INIT;
    int32_t* d_signal = nullptr;
    int total_tiles = 0;
    unsigned int output_rows = 0;
};

// Allocates the flags for --dispatch-signal; ncclEpDispatch rejects a lane that cannot signal.
static void setupDispatchSignal(DispatchSignalBench& bench, int tile, unsigned int num_recv_tokens, int rank) {
    // Buffer capacity: ceil(worst-case rows / tile). The actual fired tile count is the
    // padded-active total (<= capacity), derived from per-expert counts after the run.
    bench.total_tiles = static_cast<int>((num_recv_tokens + static_cast<unsigned int>(tile) - 1) / tile);
    bench.output_rows = num_recv_tokens;
    NCCLCHECK(epMakeTensor(&bench.sig.signal, 1, ncclInt32, bench.total_tiles));
    bench.d_signal = static_cast<int32_t*>(bench.sig.signal->data);
    bench.sig.tile_rows = tile;
    if (rank == 0) {
        printf("[DispatchSignal] enabled: tile=%d rows, signal capacity=%d tiles (recv capacity=%u rows); timed "
               "dispatches reuse the set flags\n",
               tile, bench.total_tiles, num_recv_tokens);
        fflush(stdout);
    }
}

// Checks the flags against the padded per-expert counts; every tile of the padded layout carries its own id and later
// entries stay at the reset value. Returns the all-rank verdict.
static bool validateDispatchSignal(
    DispatchSignalBench& bench, const char* label, unsigned int num_local_experts, bool counts_int32,
    const void* counts_dev, int rank) {
    std::vector<int32_t> h_signal(bench.total_tiles);
    CUDACHECK(cudaMemcpy(h_signal.data(), bench.d_signal, bench.total_tiles * sizeof(int32_t),
                         cudaMemcpyDeviceToHost));
    std::vector<int64_t> h_counts(num_local_experts);
    if (counts_int32) {
        // Fused dispatch writes the padded counts (int32) into the dispatch layout info.
        std::vector<int32_t> h_counts32(num_local_experts);
        CUDACHECK(cudaMemcpy(h_counts32.data(), counts_dev, num_local_experts * sizeof(int32_t),
                             cudaMemcpyDeviceToHost));
        h_counts.assign(h_counts32.begin(), h_counts32.end());
    } else {
        CUDACHECK(cudaMemcpy(h_counts.data(), counts_dev, num_local_experts * sizeof(int64_t),
                             cudaMemcpyDeviceToHost));
    }
    int64_t padded_total = 0;
    for (unsigned int e = 0; e < num_local_experts; ++e) {
        padded_total += h_counts[e];
    }
    const int tile = bench.sig.tile_rows;
    // Under overflow drop the padded total is pre-drop and the output ends at the budget, possibly inside a tile.
    const int64_t published_rows = std::min<int64_t>(padded_total, bench.output_rows);
    const int expected_tiles = static_cast<int>((published_rows + tile - 1) / tile);
    bool ok = expected_tiles <= bench.total_tiles;
    int fired = 0;
    for (int t = 0; t < bench.total_tiles; ++t) {
        fired += h_signal[t] >= 0;
        ok = ok && h_signal[t] == (t < expected_tiles ? t : -1);
    }
    int rank_ok = ok ? 1 : 0, all_ok = 0;
    MPICHECK(MPI_Allreduce(&rank_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (rank == 0) {
        printf("\n=== DispatchSignal validation (%s) ===\n", label);
        printf("padded EM rows=%ld -> expect %d tiles\n", static_cast<long>(padded_total), expected_tiles);
        printf("flagged tiles=%d, signal[t] == t over the padded layout=%s -> %s\n", fired, ok ? "valid" : "INVALID",
               all_ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    return all_ok != 0;
}

// ============================================================================
// Elasticity mode (--elasticity_mode on)
// ============================================================================
// Runs the LL benchmark on each phase of the plan (ep_elasticity_test_helper.hpp) and times each membership
// change, including the dispatch and combine served on the old communicator during it. Tokens go only to the
// active slots' experts, so the validators run for n_k ranks. runPairedBenchmark and printLowLatencyResults
// synchronize over MPI_COMM_WORLD, so a phase uses elasticPairedBenchmark and printElasticPhaseResults.

// The options of main that elasticity mode uses.
struct ElasticBenchOptions {
    ncclEpLayout_t layout = NCCL_EP_LAYOUT_EXPERT_MAJOR;
    ncclEpLayout_t handle_layout = NCCL_EP_LAYOUT_EXPERT_MAJOR;  // of the handle: differs for LL flat, see g_ll_flat
    unsigned int max_tokens_per_rank = 0;
    unsigned int num_tokens = 0;  // dispatched by every active slot
    unsigned int hidden = 0;
    unsigned int top_k = 0;
    unsigned int num_experts = 0;  // of all slots
    int num_warmup = 0;
    int num_iters = 0;
    bool use_cuda_graph = false;
    bool validate_data = false;
    bool dispatch_only = false;
    bool topk_idx_int32 = false;
    ncclEpExpertIdKind_t recv_topk_idx_kind = NCCL_EP_EXPERT_ID_AUTO;
    ncclDataType_t token_dtype = ncclBfloat16;
    ncclDataType_t weight_dtype = ncclFloat32;
    unsigned int max_num_sms = NCCL_EP_AUTO;
    unsigned int dispatch_num_sms = NCCL_EP_AUTO;
    unsigned int combine_num_sms = NCCL_EP_AUTO;
    ElasticCommMode comm_mode = ElasticCommMode::kGrowShrink;
    std::string plan;
};

// A slot's graphs, with --cuda-graph. Dispatch and combine are captured as child graphs of a parent graph
// with event nodes, as in runPairedBenchmark; --validate also replays each alone, to stage the combine
// input between them.
struct ElasticBenchGraphs {
    cudaGraph_t dispatch_graph = nullptr;
    cudaGraph_t combine_graph = nullptr;
    cudaGraph_t paired_graph = nullptr;
    cudaGraphExec_t paired_exec = nullptr;
    cudaGraphExec_t dispatch_exec = nullptr;
    cudaGraphExec_t combine_exec = nullptr;
};

// A slot's handle, tensors and graphs, from the phase it becomes active until it leaves.
struct ElasticBenchSlot {
    ncclEpHandle_t handle = nullptr;
    ncclEpTensor_t* topk_idx = nullptr;
    std::vector<int64_t> topk_idx_host;
    BenchmarkAllocState alloc;
    ncclEpDispatchInputs_t dispatch_inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t dispatch_outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    ncclEpLayoutInfo_t dispatch_layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    bool has_dispatch_layout_info = false;
    ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    ncclEpTensor_t* topk_weights = nullptr;
    ncclEpDispatchConfig_t dispatch_config = NCCL_EP_DISPATCH_CONFIG_INIT;
    ncclEpCombineConfig_t combine_config = NCCL_EP_COMBINE_CONFIG_INIT;
    ElasticBenchGraphs graphs;
    cudaEvent_t dispatch_start = nullptr;
    cudaEvent_t dispatch_end = nullptr;
    cudaEvent_t combine_start = nullptr;
    cudaEvent_t combine_end = nullptr;
};

static void elasticBenchDispatch(ElasticBenchSlot* st, cudaStream_t stream) {
    NCCLCHECK(ncclEpDispatch(
        st->handle,
        &st->dispatch_inputs,
        &st->dispatch_outputs,
        st->has_dispatch_layout_info ? &st->dispatch_layout_info : nullptr,
        &st->dispatch_config,
        stream));
    NCCLCHECK(ncclEpComplete(st->handle, nullptr, stream));
}

static void elasticBenchCombine(ElasticBenchSlot* st, cudaStream_t stream) {
    NCCLCHECK(ncclEpCombine(st->handle, &st->combine_inputs, &st->combine_outputs, &st->combine_config, stream));
    NCCLCHECK(ncclEpComplete(st->handle, nullptr, stream));
}

// One dispatch and combine (no combine with --dispatch-only), as an iteration of runPairedBenchmark's
// timed loop, with the GPU time of each read once the stream is idle.
static void elasticBenchTimedStep(
    const ElasticBenchOptions& o, ElasticBenchSlot* st, cudaStream_t stream, float* dispatch_ms, float* combine_ms,
    float* total_ms) {
    if (o.use_cuda_graph) {
        CUDACHECK(cudaGraphLaunch(st->graphs.paired_exec, stream));
        CUDACHECK(cudaStreamSynchronize(stream));
    } else {
        CUDACHECK(cudaEventRecord(st->dispatch_start, stream));
        elasticBenchDispatch(st, stream);
        CUDACHECK(cudaEventRecord(st->dispatch_end, stream));
        CUDACHECK(cudaStreamSynchronize(stream));
        CUDACHECK(cudaEventRecord(st->combine_start, stream));
        if (!o.dispatch_only) elasticBenchCombine(st, stream);
        CUDACHECK(cudaEventRecord(st->combine_end, stream));
        CUDACHECK(cudaStreamSynchronize(stream));
    }
    CUDACHECK(cudaEventElapsedTime(dispatch_ms, st->dispatch_start, st->dispatch_end));
    CUDACHECK(cudaEventElapsedTime(combine_ms, st->combine_start, st->combine_end));
    CUDACHECK(cudaEventElapsedTime(total_ms, st->dispatch_start, st->combine_end));
}

// Routes the slot's tokens over the experts of slots 0 to num_active - 1, as generateRandomTopkIndicesLL
// does for num_active ranks, and updates the handle. With self_only (a joiner's warmup), routes each token
// to min(top_k, num_local_experts) of the slot's own experts.
static void elasticBenchRoute(
    const ElasticBenchOptions& o, int capacity, int slot, int num_active, bool self_only, ElasticBenchSlot* st,
    cudaStream_t stream) {
    const unsigned int nle = o.num_experts / capacity;
    int64_t* topk = st->topk_idx_host.data();
    if (self_only) {
        for (unsigned int i = 0; i < o.num_tokens; i++) {
            for (unsigned int j = 0; j < o.top_k; j++) {
                topk[i * o.top_k + j] = j < nle ? static_cast<int64_t>(slot) * nle + (i + j) % nle : -1;
            }
        }
    } else {
        generateRandomTopkIndicesLL(topk, o.num_tokens, num_active * nle, o.top_k, slot);
    }
    const size_t count = st->topk_idx_host.size();
    if (o.topk_idx_int32) {
        std::vector<int32_t> narrow(topk, topk + count);
        CUDACHECK(cudaMemcpy(st->topk_idx->data, narrow.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice));
    } else {
        CUDACHECK(cudaMemcpy(st->topk_idx->data, topk, count * sizeof(int64_t), cudaMemcpyHostToDevice));
    }
    NCCLCHECK(ncclEpUpdateHandle(st->handle, st->topk_idx, nullptr, stream));
}

// With --cuda-graph, captures the slot's graphs into *g. Capture launches nothing, so a joiner captures
// before the commit.
static void elasticBenchCapture(
    const ElasticBenchOptions& o, cudaStream_t stream, ElasticBenchSlot* st, ElasticBenchGraphs* g) {
    if (!o.use_cuda_graph) return;
    CUDACHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    elasticBenchDispatch(st, stream);
    CUDACHECK(cudaStreamEndCapture(stream, &g->dispatch_graph));
    if (!o.dispatch_only) {
        CUDACHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        elasticBenchCombine(st, stream);
        CUDACHECK(cudaStreamEndCapture(stream, &g->combine_graph));
    }
    cudaGraphNode_t dispatch_start_node;
    cudaGraphNode_t dispatch_node;
    cudaGraphNode_t dispatch_end_node;
    cudaGraphNode_t combine_start_node;
    cudaGraphNode_t combine_node;
    cudaGraphNode_t combine_end_node;
    CUDACHECK(cudaGraphCreate(&g->paired_graph, 0));
    CUDACHECK(cudaGraphAddEventRecordNode(&dispatch_start_node, g->paired_graph, nullptr, 0, st->dispatch_start));
    CUDACHECK(cudaGraphAddChildGraphNode(&dispatch_node, g->paired_graph, &dispatch_start_node, 1, g->dispatch_graph));
    CUDACHECK(cudaGraphAddEventRecordNode(&dispatch_end_node, g->paired_graph, &dispatch_node, 1, st->dispatch_end));
    CUDACHECK(cudaGraphAddEventRecordNode(
        &combine_start_node, g->paired_graph, &dispatch_end_node, 1, st->combine_start));
    if (g->combine_graph != nullptr) {
        CUDACHECK(cudaGraphAddChildGraphNode(
            &combine_node, g->paired_graph, &combine_start_node, 1, g->combine_graph));
    } else {
        combine_node = combine_start_node;
    }
    CUDACHECK(cudaGraphAddEventRecordNode(&combine_end_node, g->paired_graph, &combine_node, 1, st->combine_end));
    CUDACHECK(cudaGraphInstantiate(&g->paired_exec, g->paired_graph, nullptr, nullptr, 0));
    if (o.validate_data) {
        CUDACHECK(cudaGraphInstantiate(&g->dispatch_exec, g->dispatch_graph, nullptr, nullptr, 0));
        if (g->combine_graph != nullptr) {
            CUDACHECK(cudaGraphInstantiate(&g->combine_exec, g->combine_graph, nullptr, nullptr, 0));
        }
    }
}

// Makes the slot's tensors and handle on `group` and, with --cuda-graph, captures its graphs. LL
// UpdateHandle only records topk_idx, which the kernels read when they run, so the routing can change after
// capture.
static void elasticBenchCreateSlot(
    const ElasticBenchOptions& o, int capacity, int slot, ncclEpGroup_t group, cudaStream_t stream,
    ElasticBenchSlot* st) {
    const unsigned int nle = o.num_experts / capacity;
    NCCLCHECK(epMakeTensor(&st->topk_idx, 2, o.topk_idx_int32 ? ncclInt32 : ncclInt64, o.num_tokens, o.top_k));
    st->topk_idx_host.assign(static_cast<size_t>(o.num_tokens) * o.top_k, -1);
    setupLowLatencyTensors(
        st->dispatch_inputs,
        st->dispatch_outputs,
        st->dispatch_layout_info,
        st->has_dispatch_layout_info,
        st->combine_inputs,
        st->combine_outputs,
        st->topk_weights,
        o.num_tokens,
        o.hidden,
        o.top_k,
        nle,
        o.max_tokens_per_rank,
        capacity,
        o.layout,
        nullptr,
        o.token_dtype,
        o.weight_dtype);
    st->dispatch_layout_info.recv_topk_idx_kind = o.recv_topk_idx_kind;
    if (o.recv_topk_idx_kind != NCCL_EP_EXPERT_ID_AUTO && o.layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        st->has_dispatch_layout_info = true;
    }
    st->dispatch_config.round_scales = 0;
    st->dispatch_config.quant_recipe = NCCL_EP_DISP_QUANT_NONE;
    st->combine_config.quant_recipe = NCCL_EP_COMB_QUANT_NONE;
    initializeValidationData(
        st->alloc, st->dispatch_inputs, st->topk_weights, o.num_tokens, o.hidden, o.top_k, slot, false,
        NCCL_EP_DISP_QUANT_NONE, o.token_dtype);
    ncclEpHandleConfig_t handle_cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    const ncclEpHandleConfig_t* cfg_ptr = nullptr;
    if (g_ll_rank_order) {
        handle_cfg.dispatch_output_compact = 1;
        cfg_ptr = &handle_cfg;
    }
    NCCLCHECK(ncclEpInitHandle(&st->handle, group, o.handle_layout, cfg_ptr, static_cast<int>(o.top_k), nullptr));
    NCCLCHECK(ncclEpUpdateHandle(st->handle, st->topk_idx, nullptr, stream));
    CUDACHECK(cudaEventCreate(&st->dispatch_start));
    CUDACHECK(cudaEventCreate(&st->dispatch_end));
    CUDACHECK(cudaEventCreate(&st->combine_start));
    CUDACHECK(cudaEventCreate(&st->combine_end));
    elasticBenchCapture(o, stream, st, &st->graphs);
}

static void elasticBenchDestroyGraphs(ElasticBenchGraphs* g) {
    for (cudaGraphExec_t exec : {g->paired_exec, g->dispatch_exec, g->combine_exec}) {
        if (exec != nullptr) CUDACHECK(cudaGraphExecDestroy(exec));
    }
    for (cudaGraph_t graph : {g->paired_graph, g->dispatch_graph, g->combine_graph}) {
        if (graph != nullptr) CUDACHECK(cudaGraphDestroy(graph));
    }
    *g = ElasticBenchGraphs();
}

static void elasticBenchDestroySlot(ElasticBenchSlot* st) {
    elasticBenchDestroyGraphs(&st->graphs);
    for (cudaEvent_t event : {st->dispatch_start, st->dispatch_end, st->combine_start, st->combine_end}) {
        if (event != nullptr) CUDACHECK(cudaEventDestroy(event));
    }
    if (st->handle != nullptr) NCCLCHECK(ncclEpHandleDestroy(st->handle));
    cleanupBenchmarkTensors(
        st->alloc,
        st->dispatch_inputs,
        st->dispatch_outputs,
        st->dispatch_layout_info,
        st->combine_inputs,
        st->combine_outputs,
        st->topk_weights,
        st->topk_idx,
        /*is_ll_mode=*/true);
    *st = ElasticBenchSlot();
}

// The statistics of runPairedBenchmark: the first iteration is trimmed when there are more.
static BenchResult elasticBenchStats(const std::vector<float>& times, size_t data_bytes) {
    std::vector<float> sorted(times.size() > 1 ? times.begin() + 1 : times.begin(), times.end());
    BenchResult result = {0, 0, 0, 0, 0, 0};
    if (sorted.empty()) return result;
    std::sort(sorted.begin(), sorted.end());
    result.avg_ms = std::accumulate(sorted.begin(), sorted.end(), 0.0) / sorted.size();
    result.min_ms = sorted.front();
    result.max_ms = sorted.back();
    auto pct = [&](double q) {
        size_t k = static_cast<size_t>(std::ceil(q * sorted.size()));
        k = std::min(std::max<size_t>(k, 1), sorted.size());
        return static_cast<double>(sorted[k - 1]);
    };
    result.p50_ms = pct(0.50);
    result.p99_ms = pct(0.99);
    result.throughput_gbps = data_bytes == 0 || result.avg_ms <= 0 ? 0 : (data_bytes / 1e9) / (result.avg_ms / 1000.0);
    return result;
}

// runPairedBenchmark over the ranks of `comm`, replaying the slot's graphs with --cuda-graph.
// after_warmup runs between the warmup and the timed iterations.
static PairedBenchResult elasticPairedBenchmark(
    const ElasticBenchOptions& o, ElasticBenchSlot* st, MPI_Comm comm, size_t dispatch_bytes, size_t combine_bytes,
    KernelTimer& ktimer, cudaStream_t stream, const std::function<void()>& after_warmup) {
    float dispatch_ms = 0, combine_ms = 0, total_ms = 0;
    for (int i = 0; i < o.num_warmup; i++) {
        elasticBenchTimedStep(o, st, stream, &dispatch_ms, &combine_ms, &total_ms);
        MPICHECK(MPI_Barrier(comm));
    }
    after_warmup();
    std::vector<float> dispatch_times(o.num_iters), combine_times(o.num_iters), total_times(o.num_iters);
    ktimer.start();
    for (int i = 0; i < o.num_iters; i++) {
        elasticBenchTimedStep(o, st, stream, &dispatch_times[i], &combine_times[i], &total_times[i]);
        MPICHECK(MPI_Barrier(comm));
    }
    ktimer.stop();
    PairedBenchResult result;
    result.dispatch = elasticBenchStats(dispatch_times, dispatch_bytes);
    result.combine = elasticBenchStats(combine_times, combine_bytes);
    result.total = elasticBenchStats(total_times, dispatch_bytes + combine_bytes);
    return result;
}

// The main lines of printLowLatencyResults, over the ranks of `comm`: latencies and bandwidths are the
// ranks' average (min and max over the ranks), and payloads the mean per rank.
static void printElasticPhaseResults(
    MPI_Comm comm, int phase, const PairedBenchResult& r, KernelTimer& ktimer, const LowLatencyBytes& bytes,
    bool dispatch_only) {
    int rank = 0, size = 0;
    MPICHECK(MPI_Comm_rank(comm, &rank));
    MPICHECK(MPI_Comm_size(comm, &size));
    const BenchResult* results[3] = {&r.dispatch, &r.combine, &r.total};
    double sums[14], mins[3], maxs[3];
    for (int i = 0; i < 3; i++) {
        sums[i] = results[i]->avg_ms;
        sums[3 + i] = results[i]->p50_ms;
        sums[6 + i] = results[i]->p99_ms;
        sums[9 + i] = results[i]->throughput_gbps;
        mins[i] = results[i]->min_ms;
        maxs[i] = results[i]->max_ms;
    }
    sums[12] = ktimer.get_avg_us("dispatch");
    sums[13] = ktimer.get_avg_us("combine");
    double sums_all[14], mins_all[3], maxs_all[3];
    unsigned long long payload[2] = {bytes.dispatch_bytes, bytes.combine_bytes}, payload_all[2];
    MPICHECK(MPI_Reduce(sums, sums_all, 14, MPI_DOUBLE, MPI_SUM, 0, comm));
    MPICHECK(MPI_Reduce(mins, mins_all, 3, MPI_DOUBLE, MPI_MIN, 0, comm));
    MPICHECK(MPI_Reduce(maxs, maxs_all, 3, MPI_DOUBLE, MPI_MAX, 0, comm));
    MPICHECK(MPI_Reduce(payload, payload_all, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, comm));
    if (rank != 0) return;
    const char* labels[3] = {"Dispatch:  ", "Combine:   ", "Total (D+C):      "};
    printf("\n=== Phase %d: Summary (Low Latency, across %d ranks) ===\n", phase, size);
    for (int i = 0; i < 3; i++) {
        if (dispatch_only && i > 0) break;
        printf("%savg=%.2f us, min=%.2f us, max=%.2f us, p50=%.2f us, p99=%.2f us\n", labels[i],
               sums_all[i] / size * 1000, mins_all[i] * 1000, maxs_all[i] * 1000, sums_all[3 + i] / size * 1000,
               sums_all[6 + i] / size * 1000);
        printf("          bus bandwidth (excl. protocol headers): avg=%.2f GB/s\n", sums_all[9 + i] / size);
    }
    if (ktimer.is_valid()) {
        printf("Kernel-only: dispatch avg=%.2f us", sums_all[12] / size);
        if (!dispatch_only) printf(", combine avg=%.2f us", sums_all[13] / size);
        printf("\n");
    }
    printf("Mean payload/rank: dispatch=%.2f MB, combine=%.2f MB\n", payload_all[0] / 1e6 / size,
           payload_all[1] / 1e6 / size);
    fflush(stdout);
}

// --validate for one phase: the validation of main, over the n active slots of `comm`.
static bool elasticValidatePhase(
    const ElasticBenchOptions& o, int capacity, int slot, int n, int phase, ElasticBenchSlot* st, MPI_Comm comm,
    cudaStream_t stream) {
    const unsigned int nle = o.num_experts / capacity;
    const unsigned int num_experts = n * nle;
    initializeValidationData(
        st->alloc, st->dispatch_inputs, st->topk_weights, o.num_tokens, o.hidden, o.top_k, slot, false,
        NCCL_EP_DISP_QUANT_NONE, o.token_dtype);
    if (o.use_cuda_graph) {
        CUDACHECK(cudaGraphLaunch(st->graphs.dispatch_exec, stream));
    } else {
        elasticBenchDispatch(st, stream);
    }
    CUDACHECK(cudaStreamSynchronize(stream));
    MPICHECK(MPI_Barrier(comm));
    const std::vector<unsigned int> tokens_per_rank(n, o.num_tokens);
    const ValidationResult dispatch_valid = validateDispatchOutput(
        st->alloc,
        st->dispatch_outputs,
        st->dispatch_layout_info,
        o.max_tokens_per_rank,
        tokens_per_rank.data(),
        o.hidden,
        o.top_k,
        num_experts,
        nle,
        slot,
        n,
        false,
        o.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR,
        0,
        NCCL_EP_DISP_QUANT_NONE,
        nullptr,
        nullptr,
        o.token_dtype);

    ValidationResult combine_valid = {true, 0, 0.0, "skipped (dispatch-only)"};
    if (!o.dispatch_only) {
        // Stage the combine input, then apply per-rank weight sums for rank-major (the kernel uses weight=1).
        void* eo_data;
        void* output0_data;
        NCCLCHECK(epGetTensorData(st->alloc, st->combine_inputs.tokens, &eo_data));
        NCCLCHECK(epGetTensorData(st->alloc, st->dispatch_outputs.tokens, &output0_data));
        const size_t* out0_sizes = st->dispatch_outputs.tokens->sizes;
        // Flat outputs are 2D.
        const size_t out0_width = st->dispatch_outputs.tokens->ndim == 3 ? out0_sizes[2] : 1;
        const size_t data_size = out0_sizes[0] * out0_sizes[1] * out0_width * tokenElemBytes(o.token_dtype);
        CUDACHECK(cudaMemcpy(eo_data, output0_data, data_size, cudaMemcpyDeviceToDevice));
        if (o.layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            preReduceRankMajor(
                st->alloc, st->dispatch_outputs, st->dispatch_layout_info, st->combine_inputs, o.top_k, n,
                o.token_dtype);
        }
        if (o.use_cuda_graph) {
            CUDACHECK(cudaGraphLaunch(st->graphs.combine_exec, stream));
        } else {
            elasticBenchCombine(st, stream);
        }
        CUDACHECK(cudaStreamSynchronize(stream));
        MPICHECK(MPI_Barrier(comm));
        combine_valid = validateCombineOutput(
            st->alloc,
            st->combine_outputs,
            st->topk_weights,
            o.num_tokens,
            o.hidden,
            o.top_k,
            num_experts,
            slot,
            n,
            false,
            st->topk_idx_host.data(),
            o.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR,
            o.token_dtype,
            NCCL_EP_COMB_QUANT_NONE);
    }

    if (!dispatch_valid.passed || !combine_valid.passed) {
        const std::string& detail = !dispatch_valid.passed ? dispatch_valid.message : combine_valid.message;
        fprintf(stderr, "Rank %d phase %d validation failure: Dispatch=%s, Combine=%s, %s\n", slot, phase,
                dispatch_valid.passed ? "PASSED" : "FAILED", combine_valid.passed ? "PASSED" : "FAILED",
                detail.c_str());
        fflush(stderr);
    }
    if (combine_valid.warning) {
        fprintf(stderr, "Rank %d phase %d validation warning: %s\n", slot, phase, combine_valid.message.c_str());
        fflush(stderr);
    }
    int local_pass[2] = {dispatch_valid.passed ? 1 : 0, combine_valid.passed ? 1 : 0};
    int global_pass[2];
    MPICHECK(MPI_Allreduce(local_pass, global_pass, 2, MPI_INT, MPI_MIN, comm));
    if (slot == 0) {
        if (o.dispatch_only) {
            printf("Phase %d validation: Dispatch=%s\n", phase, global_pass[0] ? "PASSED" : "FAILED");
        } else {
            printf("Phase %d validation: Dispatch=%s, Combine=%s\n", phase, global_pass[0] ? "PASSED" : "FAILED",
                   global_pass[1] ? "PASSED" : "FAILED");
        }
        fflush(stdout);
    }
    return global_pass[0] && global_pass[1];
}

// For each value, the number of ranks of `comm` where it is not negative, and its average and maximum
// over them, on rank 0 of `comm`.
struct ElasticStat {
    int ranks;
    double avg;
    double max;
};

static std::vector<ElasticStat> reduceElasticStats(MPI_Comm comm, const std::vector<double>& values) {
    const int n = static_cast<int>(values.size());
    std::vector<int> ranks(n), ranks_all(n);
    std::vector<double> sums(n), sums_all(n), maxs_all(n);
    for (int i = 0; i < n; i++) {
        ranks[i] = values[i] >= 0 ? 1 : 0;
        sums[i] = std::max(values[i], 0.0);
    }
    MPICHECK(MPI_Reduce(ranks.data(), ranks_all.data(), n, MPI_INT, MPI_SUM, 0, comm));
    MPICHECK(MPI_Reduce(sums.data(), sums_all.data(), n, MPI_DOUBLE, MPI_SUM, 0, comm));
    MPICHECK(MPI_Reduce(values.data(), maxs_all.data(), n, MPI_DOUBLE, MPI_MAX, 0, comm));
    std::vector<ElasticStat> stats(n);
    for (int i = 0; i < n; i++) {
        stats[i] = {ranks_all[i], ranks_all[i] > 0 ? sums_all[i] / ranks_all[i] : 0.0, maxs_all[i]};
    }
    return stats;
}

// The step times of membership change k over the ranks of phases k - 1 and k, and the latency of the
// dispatch and combine that phase k - 1 served on the old communicator during the change, next to its
// latency in phase k - 1. serve_us and phase_us are this rank's averages, or -1.
static void printElasticChangeTimes(
    MPI_Comm comm, int k, int prev, int next, ElasticCommMode mode, const ElasticChangeTimes& t, double serve_us,
    double phase_us) {
    const bool init = mode == ElasticCommMode::kInitRank;
    const std::string survivor_call = init ? "ncclCommInitRankConfig" : next > prev ? "ncclCommGrow" : "ncclCommShrink";
    const std::string joiner_call = init ? "ncclCommInitRankConfig" : "ncclCommGrow";
    const std::vector<std::pair<std::string, double>> steps = {
        {"survivors: " + survivor_call + " (background)", t.stage_comm_ms},
        {"survivors: ncclEpGroupPrepareResize (background)", t.prepare_resize_ms},
        {"joiners: " + joiner_call, t.join_comm_ms},
        {"joiners: ncclEpGroupJoin", t.join_ms},
        {"joiners: tensors, handle, graph capture, warmup", t.prepare_ms},
        {"phase " + std::to_string(k - 1) + ": serving on the old communicator", t.serve_ms},
        {"phase " + std::to_string(k) + ": ncclEpGroupFinishResize", t.finish_resize_ms},
        {"survivors: graph capture for B (class change)", t.recapture_ms},
        {"phase " + std::to_string(k) + ": MPI barrier after the commits", t.barrier_ms},
        {"survivors: switch (barriers, commit, capture)", t.switch_total_ms},
        {"survivors: downtime (last old step to first new)", t.downtime_ms},
        {"leaving: ncclEpGroupLeave, ncclEpGroupDestroy, ncclCommDestroy", t.release_ms},
        {"survivors: ncclCommDestroy(old comm) (background)", t.destroy_old_ms},
    };
    std::vector<double> values;
    for (const auto& step : steps) values.push_back(step.second);
    values.push_back(t.serve_iters > 0 ? t.serve_iters : -1);
    values.push_back(serve_us);
    values.push_back(phase_us);
    const std::vector<ElasticStat> stats = reduceElasticStats(comm, values);
    int rank = 0;
    MPICHECK(MPI_Comm_rank(comm, &rank));
    if (rank != 0) return;
    printf("\n=== Membership change %d: slots %s -> %s, times in ms over the ranks that ran each step ===\n", k,
           slotPrefixString(prev).c_str(), slotPrefixString(next).c_str());
    printf("  %-52s %6s %10s %10s\n", "step", "ranks", "avg", "max");
    for (size_t i = 0; i < steps.size(); i++) {
        if (stats[i].ranks == 0) continue;
        printf("  %-52s %6d %10.2f %10.2f\n", steps[i].first.c_str(), stats[i].ranks, stats[i].avg, stats[i].max);
    }
    const ElasticStat& iters = stats[steps.size()];
    const ElasticStat& serve = stats[steps.size() + 1];
    const ElasticStat& phase = stats[steps.size() + 2];
    printf("  Serving on the old communicator: %.1f dispatch+combine iterations per rank, D+C avg=%.2f us "
           "(phase %d: %.2f us)\n", iters.avg, serve.avg, k - 1, phase.avg);
    fflush(stdout);
}

// Runs the LL benchmark on every phase of the plan and times each membership change. Every MPI rank calls
// it. Returns 0, or 2 if --validate failed.
static int runElasticityBenchmark(
    const ElasticBenchOptions& o, const std::vector<int>& sizes, int myRank, int nRanks, cudaStream_t stream) {
    const int capacity = nRanks;
    const int slot = myRank;
    const unsigned int nle = o.num_experts / capacity;
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.num_experts = o.num_experts;
    config.num_topk = o.top_k;
    config.max_dispatch_tokens_per_rank = o.max_tokens_per_rank;
    config.max_token_bytes = o.hidden * tokenElemBytes(o.token_dtype);
    config.num_qp_per_rank = nle;
    config.num_channels = NCCL_EP_AUTO;
    config.max_num_sms = o.max_num_sms;
    config.zero_copy = NCCL_EP_ZERO_COPY_AUTO;
    config.max_recv_tokens_per_rank = NCCL_EP_AUTO;
    config.dispatch_num_sms = o.dispatch_num_sms;
    config.combine_num_sms = o.combine_num_sms;
    config.alloc.alloc_fn = cudaAllocCallback;
    config.alloc.free_fn = cudaFreeCallback;
    config.alloc.context = nullptr;
    applyElasticityConfig(&config, capacity);

    ncclUniqueId id;
    if (myRank == 0) NCCLCHECK(ncclGetUniqueId(&id));
    MPICHECK(MPI_Bcast(static_cast<void*>(&id), sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    if (myRank == 0) {
        printFlush("Elasticity mode: plan %s (active slots %s of %d), comm B by %s, RDMA buffer %lu bytes\n",
                   o.plan.c_str(), planSizesString(sizes).c_str(), capacity, elasticCommModeName(o.comm_mode),
                   static_cast<unsigned long>(config.rdma_buffer_size));
    }

    ElasticMembership membership(sizes, capacity, slot, o.comm_mode, config, stream);
    ElasticBenchSlot st;
    double serve_total_ms = 0;
    int serve_steps = 0;
    ElasticHooks hooks;
    hooks.serve = [&] {
        float dispatch_ms = 0, combine_ms = 0, total_ms = 0;
        elasticBenchTimedStep(o, &st, stream, &dispatch_ms, &combine_ms, &total_ms);
        serve_total_ms += total_ms;
        serve_steps++;
    };
    hooks.prepare = [&] {
        elasticBenchCreateSlot(o, capacity, slot, membership.group(), stream, &st);
        elasticBenchRoute(o, capacity, slot, /*num_active=*/1, /*self_only=*/true, &st, stream);
        float dispatch_ms = 0, combine_ms = 0, total_ms = 0;
        for (int i = 0; i < o.num_warmup; i++) elasticBenchTimedStep(o, &st, stream, &dispatch_ms, &combine_ms, &total_ms);
    };
    if (o.use_cuda_graph) {
        hooks.recapture = [&] {
            elasticBenchDestroyGraphs(&st.graphs);
            elasticBenchCapture(o, stream, &st, &st.graphs);
        };
    }
    hooks.release = [&] { elasticBenchDestroySlot(&st); };

    membership.found(id);
    if (membership.active(0)) elasticBenchCreateSlot(o, capacity, slot, membership.group(), stream, &st);
    bool passed = true;
    double phase_us = -1; // this rank's D+C average in the previous phase, or -1
    ElasticChangeTimes times;
    for (int k = 0; k < membership.phases(); k++) {
        double serve_us = -1;
        if (k > 0) {
            serve_total_ms = 0;
            serve_steps = 0;
            membership.change(k, hooks, &times);
            serve_us = serve_steps > 0 ? serve_total_ms / serve_steps * 1000 : -1;
        }
        const double prev_phase_us = phase_us;
        phase_us = -1;
        // Change k's times are printed after phase k: a survivor's downtime ends at its first step on B, and
        // its destroy of A ends during phase k's warmup.
        auto printChange = [&] {
            if (k == 0 || membership.changeComm(k) == MPI_COMM_NULL) return;
            printElasticChangeTimes(membership.changeComm(k), k, membership.size(k - 1), membership.size(k),
                                    o.comm_mode, times, serve_us, membership.active(k - 1) ? prev_phase_us : -1);
        };
        if (!membership.active(k)) {
            printChange();
            continue;
        }

        const int n = membership.size(k);
        const MPI_Comm phase_comm = membership.phaseComm(k);
        elasticBenchRoute(o, capacity, slot, n, /*self_only=*/false, &st, stream);
        if (k > 0) {
            membership.firstStep([&] {
                float dispatch_ms = 0, combine_ms = 0, total_ms = 0;
                elasticBenchTimedStep(o, &st, stream, &dispatch_ms, &combine_ms, &total_ms);
            }, &times);
        }
        LowLatencyBytes bytes = calculateLowLatencyBytes(
            st.topk_idx_host.data(), o.num_tokens, o.top_k, o.hidden, n * nle, n, o.layout, NCCL_EP_DISP_QUANT_NONE,
            NCCL_EP_COMB_QUANT_NONE, o.token_dtype, o.token_dtype);
        if (o.dispatch_only) {
            bytes.combine_bytes = 0;
            bytes.num_combine_messages = 0;
        }
        MPICHECK(MPI_Barrier(phase_comm));
        KernelTimer ktimer;
        const PairedBenchResult result =
            elasticPairedBenchmark(o, &st, phase_comm, bytes.dispatch_bytes, bytes.combine_bytes, ktimer, stream,
                                   [&] { membership.joinOldCommDestroy(&times); });
        phase_us = result.total.avg_ms * 1000;
        printElasticPhaseResults(phase_comm, k, result, ktimer, bytes, o.dispatch_only);
        if (o.validate_data && !elasticValidatePhase(o, capacity, slot, n, k, &st, phase_comm, stream)) passed = false;
        checkNoAsyncError(membership.group(), slot, "phase " + std::to_string(k));
        checkEpMask(membership.group(), capacity, 0, n, slot, stream, "at the end of phase " + std::to_string(k));
        printChange();
    }
    membership.finish(hooks);

    int local_pass = passed ? 1 : 0, global_pass = 0;
    MPICHECK(MPI_Allreduce(&local_pass, &global_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (myRank == 0) {
        printf("\n=== Elasticity plan %s: %d phases%s ===\n", o.plan.c_str(), membership.phases(),
               !o.validate_data ? " done" : global_pass ? ", validation PASSED" : ", validation FAILED");
        fflush(stdout);
    }
    return global_pass ? 0 : 2;
}

void printUsage(const char* programName, int myRank) {
    if (myRank == 0) {
        printf("Usage: %s [OPTIONS]\n", programName);
        printf("Performance benchmark for NCCL EP operations\n\n");
        printf("Options:\n");
        printf("  --algorithm <mode>      Algorithm mode (default: ll)\n");
        printf("                          ll or low-latency:  Low latency mode\n");
        printf("                          ht or high-throughput:  High throughput mode\n");
        printf("  --layout <layout>       Buffer layout\n");
        printf("                          em or expert-major:  Expert-major layout (LL only, default for LL)\n");
        printf("                          rm or rank-major:    Rank-major layout (LL only)\n");
        printf("                          rmc or rank-major-compact: rank-major with the source blocks back to "
               "back\n");
        printf("                                               in rank order in 2D tensors (LL only)\n");
        printf("                          fl or flat:          Flat layout (HT, default for HT; LL: the rank-major "
               "rows\n");
        printf("                                               back to back in 2D tensors)\n");
        printf("  --tokens <num>          Number of tokens (default: LL=128, HT=4096)\n");
        printf(
            "  --dispatch-less-than-max-tokens <M>  Per-rank dispatch count M (M in [1, --tokens]; default = "
            "--tokens)\n");
        printf(
            "  --non-uniform-tokens    Vary dispatch rows by rank, including zero. With an explicit LL bound, "
            "--dispatch-less-than-max-tokens can lower the maximum.\n");
        printf("  --explicit-num-tokens     Set an explicit input bound shared by all ranks\n");
        printf("  --hidden <num>          Hidden dimension (default: 7168)\n");
        printf("  --top-k <num>           Top-k experts per token (default: 8)\n");
        printf("  --experts <num>         Total number of experts (default: 256)\n");
        printf("  --weight-dtype <dtype>  Routing weights: fp32 (default) or bf16 (LL only)\n");
        printf("  --num-qp-per-rank <auto|num>  API QP/context budget (default: auto; 0 = auto)\n");
        printf("  --warmup <num>          Warmup iterations (default: 10)\n");
        printf("  --iters <num>           Benchmark iterations (default: 50)\n");
        printf("  --cuda-graph            Replay one graph containing dispatch+combine during measurement\n");
        printf("  --user-handle-mem       Use caller-owned buffer via ncclEpInitHandle+ncclEpUpdateHandle\n");
        printf("  --profile               Enable NVTX profiling mode (use with nsys)\n");
        printf("  --disable-nvlink        Disable NVLink, force RDMA for intranode communication (LL only)\n");
        printf("  --validate              Validate dispatch/combine data correctness\n");
        printf("  --dispatch-only         With --validate, run and validate dispatch only (skip combine)\n");
        printf("  --dynamic-tokens        Enable dynamic token allocation (HT only, required for random topk)\n");
        printf(
            "  --expert-major-alignment <N>      Per-expert zone alignment in tokens (Expert-major only, power of "
            "2)\n");
        printf(
            "  --dispatch-signal <N>             HT EM pull dispatch: per-tile completion signaling with N rows\n"
            "                                    per tile (default 0 = off; N: a power of two <= 32768 that divides\n"
            "                                    --expert-major-alignment).\n"
            "                                    Validates the per-tile flags.\n"
            "  --combine-signal                  Forward and backward combine with chunk readiness signaling\n"
            "                                    (HT EM pull/push); every chunk is published up front.\n"
            "  --signal-chunk-size <N>           --combine-signal chunk width in hidden elements, a multiple of\n"
            "                                    the push tile or a divisor of it in whole 512 bytes (default 0 = one\n"
            "                                    push tile).\n");
        printf(
            "  --max-recv-token-slots-per-rank <N>  Per-rank recv-slot budget\n"
            "                             HT default: ceil(1.15*top_k*tokens), plus expert-major alignment slack.\n"
            "                             Staged duplication retains its worst-case staging bound.\n"
            "                             0 = library eager sizing; explicit budgets override the default. "
            "Ignored in LL.\n");
        printf(
            "  --ignore-local-traffic     scale_out_send/recv count only what crosses the NIC, so the\n"
            "                             column can be compared against RDMA line rate. By default\n"
            "                             they also count the rail-self entry: a token this rank\n"
            "                             delivers to its OWN experts (not one bound for a peer on\n"
            "                             this node, which never reaches the NIC). nvl_bw is\n"
            "                             unaffected either way. HT only.\n");
        printf("  --zcopy                 Use ncclMemAlloc buffers + windows for supported direct token/scale paths\n");
        printf("  --overflow-drop          HT: NCCL_EP_OVERFLOW_DROP instead of trapping on overflow\n");
        printf("  --ht-flow <f>            HT flow: auto (default) | push-pull | pull-push\n");
        printf("  --meta-exchange-policy <p>  HT: metadata exchange policy: auto (default) | require-fused | force-scan\n");
        printf("  --max-num-sms <N>       Shared dispatch/combine SM fallback (0 = auto, default: 0)\n");
        printf("  --dispatch-num-sms <N>  Dispatch SM budget (0 = inherit shared budget)\n");
        printf("  --combine-num-sms <N>   Combine SM budget (0 = inherit shared budget)\n");
        printf("  --dispatch-bwd-num-sms <N>  HT backward dispatch SM budget (0 = inherit forward budget)\n");
        printf("  --combine-bwd-num-sms <N>   HT backward combine SM budget (0 = inherit forward budget)\n");
        printf("  --shuffle-sms <N> SMs for the token permutation (shuffle) kernels (0 = auto, default: 0)\n");
        printf("  --preprocess-num-sms <N> SMs for the preprocessing scan kernels (0 = auto, default: 0)\n");
        printf(
            "  --ht-em-mode <mode>     HT + Expert-major only: select the dispatch/combine code path (default: "
            "local_permute)\n"
            "                          local_permute: tokens are delivered in the FLAT layout (single instance per "
            "rank);\n"
            "                                         a separate permutation kernel then distributes each token to "
            "its\n"
            "                                         eligible experts (duplicating as needed).\n"
            "                          local_dup:     a single instance of each token is delivered to the first "
            "eligible\n"
            "                                         expert slot; a local duplication kernel then fans it out to all\n"
            "                                         remaining eligible experts on the same rank.\n"
            "                          nvlink_dup:    token data is delivered to each eligible expert slot directly "
            "over\n"
            "                                         NVLink by the forwarding GPU (no separate local fan-out "
            "kernel).\n");
        printf("  --mask-test             Simulate rank failures and test active-mask (LL only, implies --validate)\n");
        printf("  --topk-idx-int32        LL only: pass ncclInt32 topk_idx instead of ncclInt64\n");
        printf("  --dispatch-quantization <recipe>  Dispatch quantization recipe: none|scales-forward|ds-fp8e3m4.\n");
        printf("  --combine-quantization <recipe>   Combine quantization recipe: none|mxfp8|nvfp4 (experimental).\n");
        printf("                                      mxfp8 is HT only: the library quantizes the BF16 combine\n");
        printf("                                      input to FP8 E4M3 + E8M0 block-32 internally.\n");
        printf("  --mxfp8                 End-to-end MXFP8: MXFP8-shaped scales-forward dispatch (FP8 E4M3\n");
        printf("                          tokens, Uint8 block-32 scales) plus the mxfp8 combine recipe.\n");
        printf("                          Equivalent to --dispatch-quantization scales-forward\n");
        printf("                          --scales-forward-token-dtype fp8e4m3 --scales-forward-scale-dtype uint8\n");
        printf("                          --combine-quantization mxfp8 (the block-32 scale count has no\n");
        printf("                          long-form option). HT expert-major for the combine leg.\n");
        printf("  --scales-forward-token-dtype <t>  scales-forward wire type: fp32|fp16|bf16|fp8e4m3|fp8e5m2|fp4x2|uint8.\n");
        printf("                                      fp4x2/uint8 are packed FP4: physical H/2 bytes, two values per byte.\n");
        printf("  --scales-forward-scale-dtype <t>  scales-forward scale type: fp32|fp16|bf16|fp8e4m3|fp8e5m2|uint8.\n");
        printf(
            "  --expert-id-kind <k>    Numbering for recv_topk_idx writes: auto|local|global (LL-RM/HT-FLAT only; "
            "default: auto)\n");
        printf("  --datatype <dtype>      Wire dtype for token tensors: bf16 (default), fp16, fp32\n");
        printf("  --disable-token-dropping LL only: do not insert random -1 sentinels in the topk table\n");
        printf("                          (drop-free, deterministic routing; useful for debugging/validation)\n");
        printf("  --fused-meta-dispatch   HT: build metadata inside dispatch (default where supported)\n");
        printf("  --unfused-meta-dispatch HT: request metadata before dispatch for comparison runs\n");
        printf("  -B, --backward          HT only: also benchmark the backward dispatch/combine ops\n");
        printf("                          (reuses the forward routing state; combine consumes topk_weights)\n");
        printf("  --elasticity_mode <on|off>  Elastic LL EP (default: off). on benchmarks each phase of\n");
        printf("                          --elasticity_plan in a group of nRanks slots, and times each membership\n");
        printf("                          change and the dispatch+combine served on the old communicator during\n");
        printf("                          it. With --cuda-graph, a slot captures its graphs once, when it becomes\n");
        printf("                          active, and survivors replay them after each change\n");
        printf("  --elasticity_plan <file>  JSON array of phases, each the slots active in it; phase k is slots\n");
        printf("                          0 to n_k - 1, such as [[0,1,2,3],[0,1,2,3,4,5,6,7],[0,1,2,3]].\n");
        printf("                          Required by --elasticity_mode on\n");
        printf("  --elasticity_comm <grow|init>  How a change makes the new communicator (default: grow):\n");
        printf("                          grow: ncclCommGrow to add ranks, ncclCommShrink to remove them\n");
        printf("                          init: ncclCommInitRankConfig on a new unique ID\n");
        printf("  --help                  Show this help message\n");
    }
}

int main(int argc, char* argv[]) {
    int myRank, nRanks, localRank = 0;

    // Default parameters
    ncclEpAlgorithm_t algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    ncclEpLayout_t layout = NCCL_EP_LAYOUT_EXPERT_MAJOR;
    bool layout_set = false;
    unsigned int max_tokens_per_rank = 0;  // 0 means use algorithm-specific default
    bool explicit_num_tokens = false;
    unsigned int num_dispatch_tokens = UINT_MAX;  // UINT_MAX = unset
    unsigned int hidden = 7168;
    unsigned int top_k = 8;
    unsigned int num_experts = 256;
    int num_warmup = 10;
    int num_iters = 50;
    bool use_cuda_graph = false;  // Replay one captured dispatch+combine graph during measurement
    bool profile_mode = false;  // Enable NVTX profiling with nsys
    bool disable_nvlink = false;  // Force RDMA instead of NVLink
    bool user_handle_mem = false;  // Use caller-owned buffer via ncclEpInitHandle+ncclEpUpdateHandle
    bool validate_data = false;  // Validate dispatch/combine correctness
    bool validation_passed = true;  // Aggregated across ranks when validation is enabled
    bool dispatch_only = false;  // Skip combine run and validation (use with --validate)
    bool fused_meta_dispatch = true;  // HT: defer metadata to dispatch by default
    bool dynamic_tokens = false;  // Enable dynamic token allocation (HT only, for random topk)
    bool run_backward = false;  // Also benchmark the HT backward dispatch/combine ops
    size_t expert_major_alignment = 0;  // 0 = no padding; >1 aligns each expert zone
    int dispatch_signal_tile = 0;  // HT EM pull only: >0 enables per-tile completion signaling (rows/tile)
    bool combine_signal = false;  // HT EM pull/push: chunk readiness signaling on every combine
    int combine_signal_chunk_size = 0;  // --signal-chunk-size: combine signal tile_cols (0 = one push tile)
    unsigned int max_recv_tokens_per_rank = UINT_MAX; // HT: UINT_MAX = benchmark default, 0 = eager sizing.
    bool overflow_drop = false;  // HT only; NCCL_EP_OVERFLOW_DROP instead of the library default (trap)
    ncclEpHtFlow_t ht_flow = NCCL_EP_HT_FLOW_AUTO;  // HT only; --ht-flow
    ncclEpMetaExchangePolicy_t meta_exchange_policy = NCCL_EP_META_EXCHANGE_AUTO;  // HT only; --meta-exchange-policy
    bool zcopy = false;  // Use ncclMemAlloc + windows for supported direct token/scale paths
    unsigned int max_num_sms = NCCL_EP_AUTO;  // Automatic SM assignment for different EP stages
    unsigned int dispatch_num_sms = NCCL_EP_AUTO;
    unsigned int combine_num_sms = NCCL_EP_AUTO;
    unsigned int num_qp_per_rank = NCCL_EP_AUTO;
    unsigned int dispatch_bwd_num_sms = NCCL_EP_AUTO;
    unsigned int combine_bwd_num_sms = NCCL_EP_AUTO;
    bool ht_em_local_dup = false;
    bool ht_em_mode_explicit = false;
    bool ht_em_local_permute_explicit = false;
    unsigned int shuffle_sms = NCCL_EP_AUTO;  // 0 = auto (all SMs) for local EM permute kernels
    unsigned int preprocess_num_sms = NCCL_EP_AUTO;  // 0 = auto for the preprocessing scan kernels
    bool mask_test = false;       // Simulate rank failures and test active-mask (LL only)
    bool include_uniform_less_than_max = false;
    bool include_non_uniform_tokens = false;
    bool topk_idx_int32 = false;  // LL only: pass ncclInt32 topk_idx instead of ncclInt64
    bool em_nvlink_dup = false;       // HT+EM only: force nvlink_dup path (sender duplicates per-expert over NVLink)
    bool ignore_local_traffic = false;  // HT only: drop the rail-self entry from both scale_out counters
    ncclEpDispQuant_t dispatch_quantization = NCCL_EP_DISP_QUANT_NONE;
    ncclEpCombQuant_t combine_quantization = NCCL_EP_COMB_QUANT_NONE;
    // Numbering selector for recv_topk_idx writes (LL rank-major / HT FLAT only).
    // AUTO leaves the lib at its default (resolves to LOCAL today); LOCAL / GLOBAL pin
    // a stable contract end-to-end.
    ncclEpExpertIdKind_t recv_topk_idx_kind = NCCL_EP_EXPERT_ID_AUTO;
    ncclDataType_t weight_dtype = ncclFloat32;
    ncclDataType_t token_dtype = ncclBfloat16;  // wire dtype for token tensors
    ncclDataType_t scales_forward_token_dtype = ncclFloat8e4m3;
    bool scales_forward_token_dtype_explicit = false;
    bool elasticity_mode = false;  // Benchmark each phase of elasticity_plan (LL only)
    std::string elasticity_plan;  // JSON file of the active slots of each phase
    ElasticCommMode elasticity_comm = ElasticCommMode::kGrowShrink;
    // Initialize MPI
    MPICHECK(MPI_Init(&argc, &argv));
    MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &myRank));
    MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &nRanks));

    // Parse command line arguments
    static struct option long_options[] = {
        {"algorithm", required_argument, 0, 'a'},
        {"layout", required_argument, 0, 'L'},
        {"tokens", required_argument, 0, 't'},
        {"hidden", required_argument, 0, 'd'},
        {"top-k", required_argument, 0, 'k'},
        {"experts", required_argument, 0, 'e'},
        {"warmup", required_argument, 0, 'w'},
        {"iters", required_argument, 0, 'i'},
        {"profile", no_argument, 0, 'p'},
        {"cuda-graph", no_argument, 0, 1009},
        {"disable-nvlink", no_argument, 0, 'n'},
        {"user-handle-mem", no_argument, 0, 'U'},
        {"validate", no_argument, 0, 'V'},
        {"dispatch-only", no_argument, 0, 'D'},
        {"dynamic-tokens", no_argument, 0, 'M'},
        {"expert-major-alignment", required_argument, 0, 'A'},
        {"dispatch-signal", required_argument, 0, 0},
        {"combine-signal", no_argument, 0, 0},
        {"signal-chunk-size", required_argument, 0, 0},
        {"max-recv-token-slots-per-rank", required_argument, 0, 'R'},
        {"zcopy", no_argument, 0, 'z'},
        {"max-num-sms", required_argument, 0, 'S'},
        {"ht-em-mode", required_argument, 0, 'm'},
        {"dispatch-num-sms", required_argument, 0, 1006},
        {"combine-num-sms", required_argument, 0, 1007},
        {"dispatch-bwd-num-sms", required_argument, 0, 1015},
        {"combine-bwd-num-sms", required_argument, 0, 1017},
        {"shuffle-sms", required_argument, 0, 'X'},
        {"preprocess-num-sms", required_argument, 0, 'P'},
        {"mask-test", no_argument, 0, 'T'},
        {"dispatch-less-than-max-tokens", required_argument, 0, 'l'},
        {"explicit-num-tokens", no_argument, 0, 1021},
        {"non-uniform-tokens", no_argument, 0, 'N'},
        {"topk-idx-int32", no_argument, 0, 'I'},
        {"dispatch-quantization", required_argument, 0, 0},
        {"combine-quantization", required_argument, 0, 1004},
        {"mxfp8", no_argument, 0, 0},
        {"scales-forward-token-dtype", required_argument, 0, 1002},
        {"scales-forward-scale-dtype", required_argument, 0, 1003},
        {"expert-id-kind", required_argument, 0, 1000},
        {"datatype", required_argument, 0, 0},
        {"weight-dtype", required_argument, 0, 1014},
        {"disable-token-dropping", no_argument, 0, 1001},
        {"fused-meta-dispatch", no_argument, 0, 1005},
        {"unfused-meta-dispatch", no_argument, 0, 1012},
        {"ignore-local-traffic", no_argument, 0, 1013},
        {"backward", no_argument, 0, 'B'},
        {"overflow-drop", no_argument, 0, 1008},
        {"meta-exchange-policy", required_argument, 0, 1010},
        {"ht-flow", required_argument, 0, 1011},
        {"num-qp-per-rank", required_argument, 0, 1016},
        {"elasticity_mode", required_argument, 0, 1018},
        {"elasticity_plan", required_argument, 0, 1019},
        {"elasticity_comm", required_argument, 0, 1020},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    int option_index = 0;
    while ((opt = getopt_long(argc, argv, "a:L:t:d:k:e:w:i:pnfUVDMA:R:zS:X:P:m:Tl:NIBh", long_options, &option_index)) !=
           -1) {
        switch (opt) {
        case 'a':
            if (strcmp(optarg, "ll") == 0 || strcmp(optarg, "low-latency") == 0) {
                algorithm = NCCL_EP_ALGO_LOW_LATENCY;
            } else if (strcmp(optarg, "ht") == 0 || strcmp(optarg, "high-throughput") == 0) {
                algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
            } else {
                if (myRank == 0) {
                    printf("Error: Invalid algorithm '%s'. Use 'll', 'low-latency', 'ht', or 'high-throughput'\n",
                           optarg);
                }
                MPI_Finalize();
                return 1;
            }
            break;
        case 'L':
            layout_set = true;
            if (strcmp(optarg, "em") == 0 || strcmp(optarg, "expert-major") == 0) {
                layout = NCCL_EP_LAYOUT_EXPERT_MAJOR;
            } else if (strcmp(optarg, "rm") == 0 || strcmp(optarg, "rank-major") == 0) {
                layout = NCCL_EP_LAYOUT_RANK_MAJOR;
            } else if (strcmp(optarg, "fl") == 0 || strcmp(optarg, "flat") == 0) {
                layout = NCCL_EP_LAYOUT_FLAT;
            } else if (strcmp(optarg, "rmc") == 0 || strcmp(optarg, "rank-major-compact") == 0) {
                layout = NCCL_EP_LAYOUT_RANK_MAJOR;
                g_ll_rank_order = true;
            } else {
                if (myRank == 0) {
                    printf("Error: Invalid layout '%s'. Use 'em'/'expert-major', 'rm'/'rank-major', "
                           "'rmc'/'rank-major-compact' or 'fl'/'flat'\n",
                           optarg);
                }
                MPI_Finalize();
                return 1;
            }
            layout_set = true;
            break;
        case 't':
            max_tokens_per_rank = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'd':
            hidden = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'k':
            top_k = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'e':
            num_experts = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'w':
            num_warmup = atoi(optarg);
            break;
        case 'n':
            disable_nvlink = true;
            break;
        case 'i':
            num_iters = atoi(optarg);
            break;
        case 'p':
            profile_mode = true;
            break;
        case 'U':
            user_handle_mem = true;
            break;
        case 'V':
            validate_data = true;
            break;
        case 'D':
            dispatch_only = true;
            break;
        case 'M':
            dynamic_tokens = true;
            break;
        case 'A':
            expert_major_alignment = static_cast<size_t>(atoi(optarg));
            break;
        case 'R':
            max_recv_tokens_per_rank = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'z':
            zcopy = true;
            break;
        case 'S':
            max_num_sms = static_cast<unsigned int>(atoi(optarg));
            break;
        case 1006:
            dispatch_num_sms = static_cast<unsigned int>(atoi(optarg));
            break;
        case 1007:
            combine_num_sms = static_cast<unsigned int>(atoi(optarg));
            break;
        case 1016: {
            if (strcasecmp(optarg, "auto") == 0) {
                num_qp_per_rank = NCCL_EP_AUTO;
                break;
            }
            char* end = nullptr;
            errno = 0;
            const unsigned long value = strtoul(optarg, &end, 10);
            if (optarg[0] == '-' || end == optarg || *end != '\0' || errno == ERANGE || value > UINT_MAX) {
                if (myRank == 0) {
                    fprintf(stderr, "Error: --num-qp-per-rank requires auto or an unsigned integer\n");
                }
                MPI_Finalize();
                return 1;
            }
            num_qp_per_rank = static_cast<unsigned int>(value);
            break;
        }
        case 1021:
            explicit_num_tokens = true;
            break;
        case 1015:
            dispatch_bwd_num_sms = static_cast<unsigned int>(atoi(optarg));
            break;
        case 1017:
            combine_bwd_num_sms = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'm':
            ht_em_mode_explicit = true;
            ht_em_local_dup = false;
            em_nvlink_dup = false;
            ht_em_local_permute_explicit = false;
            if (strcmp(optarg, "local_permute") == 0) {
                ht_em_local_permute_explicit = true;
            } else if (strcmp(optarg, "local_dup") == 0) {
                ht_em_local_dup = true;
            } else if (strcmp(optarg, "nvlink_dup") == 0) {
                em_nvlink_dup = true;
            } else {
                if (myRank == 0) {
                    printf("Error: --ht-em-mode must be one of {local_permute, local_dup, nvlink_dup}, got '%s'\n",
                           optarg);
                }
                MPI_Finalize();
                return 1;
            }
            break;
        case 'X':
            shuffle_sms = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'P':
            preprocess_num_sms = static_cast<unsigned int>(atoi(optarg));
            break;
        case 'T':
            mask_test = true;
            validate_data = true;
            break;
        case 'l':
            num_dispatch_tokens = static_cast<unsigned int>(atoi(optarg));
            include_uniform_less_than_max = true;
            break;
        case 'N':
            include_non_uniform_tokens = true;
            break;
        case 'I':
            topk_idx_int32 = true;
            break;
        case 'B':
            run_backward = true;
            break;
        case 0:
            {
                // Long-only options dispatched by name.
                const char* name = long_options[option_index].name;
                if (strcmp(name, "dispatch-quantization") == 0) {
                    if (strcmp(optarg, "none") == 0) {
                        dispatch_quantization = NCCL_EP_DISP_QUANT_NONE;
                    } else if (strcmp(optarg, "scales-forward") == 0) {
                        dispatch_quantization = NCCL_EP_DISP_QUANT_FWD;
                    } else if (strcmp(optarg, "ds-fp8e3m4") == 0) {
                        dispatch_quantization = NCCL_EP_DISP_QUANT_DS_FP8E3M4;
                    } else {
                        if (myRank == 0)
                            printf("Error: --dispatch-quantization must be none, scales-forward, or ds-fp8e3m4, got '%s'\n", optarg);
                        MPI_Finalize();
                        return 1;
                    }
                } else if (strcmp(name, "mxfp8") == 0) {
                    // End-to-end MXFP8: MXFP8-shaped scales-forward on dispatch (E4M3 tokens,
                    // block 32, E8M0 (Uint8) scales -- the caller quantizes) and the MXFP8
                    // combine recipe (the library quantizes internally). Equivalent to
                    //   --dispatch-quantization scales-forward --scales-forward-token-dtype fp8e4m3
                    //   --scales-forward-scale-dtype uint8 --combine-quantization mxfp8
                    // except that the block-32 scale count has no long form of its own.
                    dispatch_quantization = NCCL_EP_DISP_QUANT_FWD;
                    scales_forward_token_dtype = ncclFloat8e4m3;
                    scales_forward_token_dtype_explicit = true;
                    g_scaleBlockOverride = 32;
                    g_scaleDtype = ncclUint8;
                    g_scaleDtypeExplicit = true;
                    combine_quantization = NCCL_EP_COMB_QUANT_MXFP8;
                } else if (strcmp(name, "dispatch-signal") == 0) {
                    dispatch_signal_tile = atoi(optarg);
                    if (dispatch_signal_tile <= 0) {
                        if (myRank == 0) {
                            printf("Error: --dispatch-signal must be a positive tile size, got '%s'\n", optarg);
                        }
                        MPI_Finalize();
                        return 1;
                    }
                } else if (strcmp(name, "combine-signal") == 0) {
                    combine_signal = true;
                } else if (strcmp(name, "signal-chunk-size") == 0) {
                    combine_signal_chunk_size = atoi(optarg);
                } else if (strcmp(name, "datatype") == 0) {
                    if (strcmp(optarg, "bf16") == 0) token_dtype = ncclBfloat16;
                    else if (strcmp(optarg, "fp16") == 0) token_dtype = ncclFloat16;
                    else if (strcmp(optarg, "fp32") == 0) token_dtype = ncclFloat32;
                    else {
                        if (myRank == 0) {
                            printf("Error: Invalid datatype '%s'. Use 'bf16', 'fp16', or 'fp32'\n", optarg);
                        }
                        MPI_Finalize();
                        return 1;
                    }
                }
                break;
            }
        case 1014:  // --weight-dtype
            if (strcmp(optarg, "fp32") == 0) {
                weight_dtype = ncclFloat32;
            } else if (strcmp(optarg, "bf16") == 0) {
                weight_dtype = ncclBfloat16;
            } else {
                if (myRank == 0) {
                    printf("Error: --weight-dtype must be fp32 or bf16\n");
                }
                MPI_Finalize();
                return 1;
            }
            break;
        case 1000:  // --expert-id-kind
            if (strcmp(optarg, "auto") == 0) {
                recv_topk_idx_kind = NCCL_EP_EXPERT_ID_AUTO;
            } else if (strcmp(optarg, "local") == 0) {
                recv_topk_idx_kind = NCCL_EP_EXPERT_ID_LOCAL;
            } else if (strcmp(optarg, "global") == 0) {
                recv_topk_idx_kind = NCCL_EP_EXPERT_ID_GLOBAL;
            } else {
                if (myRank == 0) {
                    printf("Error: Invalid --expert-id-kind '%s'. Use 'auto', 'local', or 'global'\n", optarg);
                }
                MPI_Finalize();
                return 1;
            }
            break;
        case 1002:  // --scales-forward-token-dtype
            if (!parseScalesForwardDtype(optarg, /*token_dtype=*/true, &scales_forward_token_dtype)) {
                if (myRank == 0) {
                    printf("Error: --scales-forward-token-dtype must be fp32, fp16, bf16, fp8e4m3, fp8e5m2, or fp4x2, got '%s'\n", optarg);
                }
                MPI_Finalize();
                return 1;
            }
            scales_forward_token_dtype_explicit = true;
            break;
        case 1003:  // --scales-forward-scale-dtype
            if (!parseScalesForwardDtype(optarg, /*token_dtype=*/false, &g_scaleDtype)) {
                if (myRank == 0) {
                    printf("Error: --scales-forward-scale-dtype must be fp32, fp16, bf16, fp8e4m3, fp8e5m2, or uint8, got '%s'\n", optarg);
                }
                MPI_Finalize();
                return 1;
            }
            g_scaleDtypeExplicit = true;
            break;
        case 1004:  // --combine-quantization
            if (strcmp(optarg, "none") == 0) {
                combine_quantization = NCCL_EP_COMB_QUANT_NONE;
            } else if (strcmp(optarg, "mxfp8") == 0) {
                combine_quantization = NCCL_EP_COMB_QUANT_MXFP8;
            } else if (strcmp(optarg, "nvfp4") == 0) {
                combine_quantization = NCCL_EP_COMB_QUANT_NVFP4;
            } else {
                if (myRank == 0) printf("Error: --combine-quantization must be none, mxfp8 or nvfp4\n");
                MPI_Finalize();
                return 1;
            }
            break;
        case 1009:  // --cuda-graph
            use_cuda_graph = true;
            break;
        case 1001:  // --disable-token-dropping
            g_disable_token_dropping = true;
            break;
        case 1008:  // --overflow-drop
            overflow_drop = true;
            break;
        case 1010:  // --meta-exchange-policy
            if (strcmp(optarg, "auto") == 0) {
                meta_exchange_policy = NCCL_EP_META_EXCHANGE_AUTO;
            } else if (strcmp(optarg, "require-fused") == 0) {
                meta_exchange_policy = NCCL_EP_META_EXCHANGE_REQUIRE_FUSED;
            } else if (strcmp(optarg, "force-scan") == 0) {
                meta_exchange_policy = NCCL_EP_META_EXCHANGE_FORCE_SCAN;
            } else {
                if (myRank == 0) {
                    printf("Error: Invalid --meta-exchange-policy '%s'. Use 'auto', 'require-fused', or 'force-scan'\n", optarg);
                }
                MPI_Finalize();
                return 1;
            }
            break;
        case 1011:  // --ht-flow
            if (strcmp(optarg, "auto") == 0) {
                ht_flow = NCCL_EP_HT_FLOW_AUTO;
            } else if (strcmp(optarg, "push-pull") == 0) {
                ht_flow = NCCL_EP_HT_FLOW_PUSH_PULL;
            } else if (strcmp(optarg, "pull-push") == 0) {
                ht_flow = NCCL_EP_HT_FLOW_PULL_PUSH;
            } else {
                if (myRank == 0) {
                    printf("Error: Invalid --ht-flow '%s'. Use 'auto', 'push-pull', or 'pull-push'\n", optarg);
                }
                MPI_Finalize();
                return 1;
            }
            break;
        case 1005:  // --fused-meta-dispatch
            fused_meta_dispatch = true;
            break;
        case 1012:  // --unfused-meta-dispatch
            fused_meta_dispatch = false;
            break;
        case 1013:  // --ignore-local-traffic
            ignore_local_traffic = true;
            break;
        case 1018:  // --elasticity_mode
            if (strcmp(optarg, "on") == 0) {
                elasticity_mode = true;
            } else if (strcmp(optarg, "off") == 0) {
                elasticity_mode = false;
            } else {
                if (myRank == 0) printf("Error: Invalid elasticity_mode '%s'. Use 'on' or 'off'\n", optarg);
                MPI_Finalize();
                return 1;
            }
            break;
        case 1019:  // --elasticity_plan
            elasticity_plan = optarg;
            break;
        case 1020:  // --elasticity_comm
            if (!parseElasticCommMode(optarg, &elasticity_comm)) {
                if (myRank == 0) printf("Error: Invalid elasticity_comm '%s'. Use 'grow' or 'init'\n", optarg);
                MPI_Finalize();
                return 1;
            }
            break;
        case 'h':
            printUsage(argv[0], myRank);
            MPI_Finalize();
            return 0;
        default:
            printUsage(argv[0], myRank);
            MPI_Finalize();
            return 1;
        }
    }

    if (algorithm != NCCL_EP_ALGO_LOW_LATENCY && weight_dtype != ncclFloat32) {
        if (myRank == 0) {
            printf("Error: BF16 routing weights require --algorithm low-latency\n");
        }
        MPI_Finalize();
        return 1;
    }

    // Packed FP4 uses Uint8 scales by default unless the caller
    // explicitly selects another compile-time scale type.
    if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD &&
        usesPackedFp4Shape(scales_forward_token_dtype) && !g_scaleDtypeExplicit) {
        g_scaleDtype = ncclUint8;
    }

    if (dispatch_quantization != NCCL_EP_DISP_QUANT_FWD &&
        (scales_forward_token_dtype_explicit || g_scaleDtypeExplicit || g_scaleBlockOverride > 0)) {
        if (myRank == 0) {
            printf("Error: scales-forward dtype/block options require --dispatch-quantization scales-forward\n");
        }
        MPI_Finalize();
        return 1;
    }

    if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD) {
        const bool packed_fp4 = usesPackedFp4Shape(scales_forward_token_dtype);
        if (packed_fp4 && hidden % 32u != 0) {
            if (myRank == 0) {
                printf("Error: fp4x2 uses physical H/2-byte rows; logical hidden (%u) must be divisible by 32 "
                       "so the token row is 16-byte aligned\n", hidden);
            }
            MPI_Finalize();
            return 1;
        }
        if (g_scaleBlockOverride > 0 && hidden % g_scaleBlockOverride != 0) {
            if (myRank == 0) {
                printf("Error: scales-forward hidden (%u) must be divisible by the scale block (%u)\n",
                       hidden, g_scaleBlockOverride);
            }
            MPI_Finalize();
            return 1;
        }
        const size_t token_elements = packed_fp4 ? hidden / 2u : hidden;
        const size_t scale_elements = packed_fp4 ? hidden / PACKED_FP4_ELEMENTS_PER_SCALE
                                                 : benchmarkScalesPerToken(dispatch_quantization, hidden);
        const size_t token_row_bytes = token_elements * tokenElemBytes(scales_forward_token_dtype);
        const size_t scale_row_bytes = scale_elements * scaleElemBytes();
        if (token_row_bytes == 0 || scale_row_bytes == 0 || token_row_bytes % 16u != 0 ||
            scale_row_bytes % 16u != 0) {
            if (myRank == 0) {
                printf("Error: scales-forward requires non-empty 16-byte-aligned physical rows "
                       "(token=%zu bytes, scale=%zu bytes)\n", token_row_bytes, scale_row_bytes);
            }
            MPI_Finalize();
            return 1;
        }
    }

    if (combine_quantization == NCCL_EP_COMB_QUANT_NVFP4 &&
        (algorithm != NCCL_EP_ALGO_LOW_LATENCY || token_dtype != ncclBfloat16 || dispatch_only)) {
        if (myRank == 0) {
            printf("Error: NVFP4 combine requires LL BF16 with combine enabled.\n");
        }
        MPI_Finalize();
        return 1;
    }

    if (combine_quantization == NCCL_EP_COMB_QUANT_NVFP4 && !kNvfp4BenchmarkSupported) {
        if (myRank == 0) {
            printf("Error: NVFP4 combine requires CUDA 12.9+ with cuda_fp4.h.\n");
        }
        MPI_Finalize();
        return 1;
    }

    if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && !fused_meta_dispatch &&
        meta_exchange_policy == NCCL_EP_META_EXCHANGE_REQUIRE_FUSED) {
        if (myRank == 0) {
            printf("Error: --unfused-meta-dispatch conflicts with "
                   "--meta-exchange-policy require-fused.\n");
        }
        MPI_Finalize();
        return 1;
    }

    if (use_cuda_graph && algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT &&
        max_recv_tokens_per_rank == NCCL_EP_AUTO) {
        if (myRank == 0) {
            printf("Error: --cuda-graph cannot be combined with HT eager receive sizing "
                   "(--max-recv-token-slots-per-rank 0); use a fixed receive-slot budget.\n");
        }
        MPI_Finalize();
        return 1;
    }

    // Set algorithm-specific default for max_tokens_per_rank if not explicitly provided
    if (max_tokens_per_rank == 0) {
        max_tokens_per_rank = (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) ? 4096 : 128;
    }

    if (include_uniform_less_than_max && include_non_uniform_tokens &&
        !(explicit_num_tokens && algorithm == NCCL_EP_ALGO_LOW_LATENCY)) {
        if (myRank == 0) {
            printf("Error: --dispatch-less-than-max-tokens and --non-uniform-tokens are mutually exclusive\n");
        }
        MPI_Finalize();
        return 1;
    }
    if (include_uniform_less_than_max && (num_dispatch_tokens == 0 || num_dispatch_tokens > max_tokens_per_rank)) {
        if (myRank == 0) {
            printf("Error: --dispatch-less-than-max-tokens (%u) must be > 0 and <= --tokens (%u)\n",
                   num_dispatch_tokens, max_tokens_per_rank);
        }
        MPI_Finalize();
        return 1;
    }

    // Set algorithm-specific default layout if user didn't specify
    if (!layout_set) {
        layout = (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) ? NCCL_EP_LAYOUT_FLAT : NCCL_EP_LAYOUT_EXPERT_MAJOR;
    }

    if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD) {
        // The combine leg would normally have to consume the dispatch output, which is
        // quantized here and so unusable as a combine input in the caller dtype. HT does not
        // consume it: the bench rebuilds each slot from the (src_rank, token) the delivered
        // row carries, and the combine tensors keep the caller dtype and row width whatever
        // the dispatch recipe put on the wire. So both legs can run in one pass there.
        const bool rebuilds_combine_input = algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT;
        if (!dispatch_only && !rebuilds_combine_input) {
            if (myRank == 0) {
                printf("Error: --dispatch-quantization scales-forward has no combine recipe "
                       "outside HT (where the bench rebuilds its own combine input); "
                       "pass --dispatch-only.\n");
            }
            MPI_Finalize();
            return 1;
        }
    } else if (dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        if (algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
            if (myRank == 0) {
                printf("Error: ds-fp8e3m4 is supported only in low-latency mode.\n");
            }
            MPI_Finalize();
            return 1;
        }
        if (hidden % (4 * DS_FP8E3M4_ELEMENTS_PER_SCALE) != 0) {
            if (myRank == 0) {
                printf("Error: ds-fp8e3m4 requires hidden %% %u == 0 (got hidden=%u)\n",
                       4 * DS_FP8E3M4_ELEMENTS_PER_SCALE, hidden);
            }
            MPI_Finalize();
            return 1;
        }
        if (token_dtype != ncclBfloat16) {
            if (myRank == 0) {
                printf("Error: ds-fp8e3m4 requires --datatype bf16.\n");
            }
            MPI_Finalize();
            return 1;
        }
        if (!dispatch_only) {
            if (myRank == 0) {
                printf("Error: --dispatch-quantization ds-fp8e3m4 has no combine recipe; "
                       "pass --dispatch-only.\n");
            }
            MPI_Finalize();
            return 1;
        }
    }

    // Validate parameters
    if (num_experts % nRanks != 0) {
        if (myRank == 0) {
            printf("Error: num_experts (%u) must be divisible by nRanks (%d)\n", num_experts, nRanks);
        }
        MPI_Finalize();
        return 1;
    }

    // --ht-em-mode is only meaningful for HT + EM layout
    if (ht_em_mode_explicit) {
        if (algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT || layout != NCCL_EP_LAYOUT_EXPERT_MAJOR) {
            if (myRank == 0) {
                printf("Error: --ht-em-mode is only supported for HT algorithm with expert-major layout\n");
            }
            MPI_Finalize();
            return 1;
        }
    }
    if (ht_em_local_permute_explicit && zcopy) {
        if (myRank == 0) {
            printf("Error: --ht-em-mode local_permute cannot be combined with --zcopy; "
                   "zero_copy=ON selects the direct local_dup path\n");
        }
        MPI_Finalize();
        return 1;
    }

    // --mask-test is only supported for LL mode and requires at least 4 ranks
    if (mask_test) {
        if (algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
            if (myRank == 0) printf("Error: --mask-test is only supported for LL mode\n");
            MPI_Finalize();
            return 1;
        }
        if (nRanks < 4) {
            if (myRank == 0)
                printf("Error: --mask-test requires at least 4 ranks (simulates failures on ranks 1 and 3)\n");
            MPI_Finalize();
            return 1;
        }
    }

    // --dynamic-tokens (NCCL_EP_AUTO for max_dispatch_tokens_per_rank) is intended for HT mode only.
    // Not yet supported in the current release; code paths are kept for future use.
    if (dynamic_tokens) {
        if (myRank == 0) {
            if (algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT)
                printf("Error: --dynamic-tokens is only applicable to HT mode (--algorithm ht)\n");
            else
                printf(
                    "Error: --dynamic-tokens (NCCL_EP_AUTO for max_dispatch_tokens_per_rank) is not yet supported.\n"
                    "       This feature will be available in a future release for HT mode.\n");
        }
        MPI_Finalize();
        return 1;
    }

    // Validate user-specified layout against algorithm.
    // HT supports flat and expert-major; LL supports expert-major and rank-major.
    if (layout_set) {
        if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && layout != NCCL_EP_LAYOUT_FLAT &&
            layout != NCCL_EP_LAYOUT_EXPERT_MAJOR) {
            if (myRank == 0) printf("Error: HT mode supports flat or expert-major layout.\n");
            MPI_Finalize();
            return 1;
        }
        if (algorithm == NCCL_EP_ALGO_LOW_LATENCY &&
            (layout != NCCL_EP_LAYOUT_EXPERT_MAJOR && layout != NCCL_EP_LAYOUT_RANK_MAJOR &&
             layout != NCCL_EP_LAYOUT_FLAT)) {
            if (myRank == 0) {
                printf("Error: LL mode supports expert-major, rank-major or flat layout.\n");
            }
            MPI_Finalize();
            return 1;
        }
    }
    // LL flat: the handle is created with api_layout; see g_ll_flat.
    const ncclEpLayout_t api_layout = layout;
    if (algorithm == NCCL_EP_ALGO_LOW_LATENCY && layout == NCCL_EP_LAYOUT_FLAT) {
        g_ll_flat = true;
        layout = NCCL_EP_LAYOUT_RANK_MAJOR;
    }
    if (g_ll_rank_order) {
        if (algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
            if (myRank == 0) {
                printf("Error: -L rmc (compact rank-major) is an LL layout.\n");
            }
            MPI_Finalize();
            return 1;
        }
        g_ll_flat = true;
    }
    if (zcopy && algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT &&
        !(algorithm == NCCL_EP_ALGO_LOW_LATENCY && layout == NCCL_EP_LAYOUT_RANK_MAJOR)) {
        if (myRank == 0) printf("Error: Zero-copy is only applicable to HT mode or LL rank-major mode\n");
        MPI_Finalize();
        return 1;
    }

    // Elastic LL EP: LL only, with the options that its per-phase benchmark supports.
    std::vector<int> elasticity_sizes;  // elasticity mode: the active slot count of each phase
    if (elasticity_mode) {
        std::string error;
        if (algorithm != NCCL_EP_ALGO_LOW_LATENCY) {
            error = "--elasticity_mode on is only applicable to LL mode (--algorithm ll)";
        } else if (explicit_num_tokens) {
            error = "--elasticity_mode on cannot be combined with --explicit-num-tokens";
        } else if (elasticity_plan.empty()) {
            error = "--elasticity_mode on requires --elasticity_plan <file>";
        } else if (mask_test) {
            error = "--elasticity_mode on cannot be combined with --mask-test";
        } else if (zcopy) {
            error = "--elasticity_mode on cannot be combined with --zcopy: elasticity mode rejects window-backed LL tensors";
        } else if (profile_mode || disable_nvlink || user_handle_mem || include_non_uniform_tokens || run_backward) {
            error = "--elasticity_mode on cannot be combined with --profile, --disable-nvlink, --user-handle-mem, "
                    "--non-uniform-tokens or --backward";
        } else if (dispatch_quantization != NCCL_EP_DISP_QUANT_NONE ||
                   combine_quantization != NCCL_EP_COMB_QUANT_NONE) {
            error = "--elasticity_mode on supports only unquantized dispatch and combine";
        } else if (num_experts % nRanks != 0) {
            error = "--elasticity_mode on requires --experts to be a multiple of the number of ranks";
        } else {
            error = loadPlan(elasticity_plan, nRanks, elasticity_comm, &elasticity_sizes);
        }
        for (size_t k = 0; error.empty() && k < elasticity_sizes.size(); k++) {
            if (static_cast<unsigned int>(elasticity_sizes[k]) * (num_experts / nRanks) < top_k) {
                error = "phase " + std::to_string(k) + " of the plan has fewer experts than --top-k";
            }
        }
        if (!error.empty()) {
            if (myRank == 0) printf("Error: %s\n", error.c_str());
            MPI_Finalize();
            return 1;
        }
    }

    unsigned int num_local_experts = num_experts / nRanks;

    // Calculate local rank based on hostname
    uint64_t hostHashs[nRanks];
    char hostname[1024];
    getHostName(hostname, 1024);
    hostHashs[myRank] = getHostHash(hostname);
    MPICHECK(MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, hostHashs, sizeof(uint64_t), MPI_BYTE, MPI_COMM_WORLD));
    for (int p = 0; p < nRanks; p++) {
        if (p == myRank) break;
        if (hostHashs[p] == hostHashs[myRank]) localRank++;
    }

    // Print configuration
    if (myRank == 0) {
        const char* algo_name = (algorithm == NCCL_EP_ALGO_LOW_LATENCY) ? "LOW_LATENCY" : "HIGH_THROUGHPUT";
        printf("=== NCCL EP Performance Benchmark ===\n");
        printf("Configuration:\n");
        printf("  Algorithm:       %s\n", algo_name);
        const char* layout_name = "expert-major";
        if (api_layout == NCCL_EP_LAYOUT_FLAT) {
            layout_name = "flat";
        } else if (g_ll_rank_order) {
            layout_name = "compact rank-major";
        } else if (api_layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            layout_name = "rank-major";
        }
        printf("  Layout:          %s\n", layout_name);
        printf("  Ranks:           %d\n", nRanks);
        if (num_qp_per_rank == NCCL_EP_AUTO) {
            printf("  QP/context budget: auto\n");
        } else {
            printf("  QP/context budget: %u\n", num_qp_per_rank);
        }
        if (max_num_sms != NCCL_EP_AUTO) {
            printf("  Shared SMs:      %u\n", max_num_sms);
        } else {
            printf("  Shared SMs:      auto\n");
        }
        if (dispatch_num_sms == NCCL_EP_AUTO) printf("  Dispatch SMs:    inherit\n");
        else printf("  Dispatch SMs:    %u\n", dispatch_num_sms);
        if (combine_num_sms == NCCL_EP_AUTO) printf("  Combine SMs:     inherit\n");
        else printf("  Combine SMs:     %u\n", combine_num_sms);
        if (dispatch_bwd_num_sms == NCCL_EP_AUTO) {
            printf("  Dispatch bwd SMs: inherit\n");
        } else {
            printf("  Dispatch bwd SMs: %u\n", dispatch_bwd_num_sms);
        }
        if (combine_bwd_num_sms == NCCL_EP_AUTO) {
            printf("  Combine bwd SMs: inherit\n");
        } else {
            printf("  Combine bwd SMs: %u\n", combine_bwd_num_sms);
        }
        printf("  Tokens:          %u\n", max_tokens_per_rank);
        if (explicit_num_tokens) printf("  Input row bound: explicit handle update\n");
        if (include_uniform_less_than_max && !include_non_uniform_tokens) {
            printf("  Sub-test:        Uniform tokens (num<max=%u)\n", num_dispatch_tokens);
        } else if (include_non_uniform_tokens) {
            printf("  Sub-test:        Non-uniform tokens in [0, %u] (last rank forced to 0)\n",
                   include_uniform_less_than_max ? num_dispatch_tokens : max_tokens_per_rank);
        }
        printf("  Hidden:          %u\n", hidden);
        printf("  Top-k:           %u\n", top_k);
        printf("  Experts:         %u (local: %u)\n", num_experts, num_local_experts);
        printf("  Warmup iters:    %d\n", num_warmup);
        printf("  Benchmark iters: %d\n", num_iters);
        printf("  CUDA Graph:      %s\n",
               use_cuda_graph ? "enabled (paired dispatch/combine replay)" : "disabled");
        printf("  Dispatch recipe: %s\n", dispatchRecipeName(dispatch_quantization));
        const ncclDataType_t printed_token_dtype =
            dispatchTokenDtype(dispatch_quantization, token_dtype, scales_forward_token_dtype);
        printf("  Dispatch dtype:  %s\n", wireDtypeName(printed_token_dtype));
        printf("  Weight dtype:    %s\n", wireDtypeName(weight_dtype));
        if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD) {
            if (usesPackedFp4Shape(scales_forward_token_dtype)) {
                printf("  Packed FP4:      yes (fp4x2 physical H/2, two logical values/byte)\n");
            }
            const unsigned int scale_count = usesPackedFp4Shape(scales_forward_token_dtype)
                ? hidden / PACKED_FP4_ELEMENTS_PER_SCALE
                : benchmarkScalesPerToken(dispatch_quantization, hidden);
            printf("  Scale dtype:     %s (%u elements/token, %zu bytes/token)\n",
                   wireDtypeName(g_scaleDtype), scale_count,
                   static_cast<size_t>(scale_count) * scaleElemBytes());
        }
        // Combine tokens stay at the caller dtype whatever the recipe does on the wire:
        // mxfp8 and nvfp4 both quantize inside the library.
        printf("  Combine recipe:  %s\n", combineRecipeName(combine_quantization));
        printf("  Profile mode:    %s\n", profile_mode ? "enabled" : "disabled");
        printf("  NVLink:          %s\n", disable_nvlink ? "disabled (force RDMA intranode, LL only)" : "enabled");
        printf("  Validate mode:   %s\n", validate_data ? "enabled" : "disabled");
        printf("  HT flow:         %s\n",
               ht_flow == NCCL_EP_HT_FLOW_PUSH_PULL ? "push-pull" :
               ht_flow == NCCL_EP_HT_FLOW_PULL_PUSH ? "pull-push" : "auto");
        printf("  Meta exchange:   %s\n",
               meta_exchange_policy == NCCL_EP_META_EXCHANGE_REQUIRE_FUSED ? "require-fused" :
               meta_exchange_policy == NCCL_EP_META_EXCHANGE_FORCE_SCAN    ? "force-scan" : "auto");
        printf("  Dynamic tokens:  %s\n", dynamic_tokens ? "enabled (NCCL_EP_AUTO)" : "disabled");
#ifdef HAVE_CUPTI
        printf("  CUPTI:           enabled (kernel-level GPU timing available)\n");
#else
        printf(
            "  CUPTI:           not available (kernel timing will report 0; ensure CUDA Toolkit with CUPTI headers is "
            "installed)\n");
#endif
        if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
            const char* layout_str =
                (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) ?
                    (expert_major_alignment > 0 ? "expert-major (with alignment)" : "expert-major") :
                    "flat";
            printf("  Output layout:   %s\n", layout_str);
            if (expert_major_alignment > 0) printf("  Align (tokens):  %zu\n", expert_major_alignment);
            if (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
                int ranks_on_first_node = 0;
                for (int rank = 0; rank < nRanks; ++rank) {
                    ranks_on_first_node += hostHashs[rank] == hostHashs[0];
                }
                const char* ht_em_mode = em_nvlink_dup ? "nvlink_dup" :
                    ht_em_local_dup ? "local_dup" :
                    zcopy ? (ranks_on_first_node < nRanks ? "nvlink_dup" : "local_dup") : "local_permute";
                printf("  HT EM mode:      %s%s\n", ht_em_mode,
                       (!ht_em_mode_explicit && zcopy) ? " (selected by zero_copy=ON)" : "");
            }
        }
        const char* zcopy_str = "disabled";
        if (zcopy) {
            if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
                zcopy_str = "enabled (ncclMemAlloc + TensorCreateFromWindow)";
            } else if (algorithm == NCCL_EP_ALGO_LOW_LATENCY && layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                zcopy_str = dispatch_quantization == NCCL_EP_DISP_QUANT_FWD
                    ? "enabled (LL rank-major: token + scale windows, P2P payload writes)"
                    : "enabled (LL rank-major: recv_x window, P2P payload write)";
            }
        }
        printf("  Use zero-copy: %s\n", zcopy_str);
        printf("\n");
    }

    // Disable NVLink/P2P if requested (LL mode only)
    // This forces RDMA communication even for intra-node communication
    // LL kernels use NCCL GIN, so NCCL_P2P_DISABLE is the relevant flag
    // NCCL_SHM_DISABLE is also set to avoid shared memory issues at scale
    if (disable_nvlink && algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        setenv("NCCL_P2P_DISABLE", "1", 1);
        setenv("NCCL_SHM_DISABLE", "1", 1);
    }

    // HT+EM only: force nvlink_dup path (skip FLAT-dispatch + local-permute).
    if (em_nvlink_dup) {
        setenv("NCCL_EP_HT_EM_NVLINK_DUP", "1", 1);
    }

    // Setup CUDA
    CUDACHECK(cudaSetDevice(localRank));
    cudaStream_t stream;
    CUDACHECK(cudaStreamCreate(&stream));

    if (elasticity_mode) {
        ElasticBenchOptions eo;
        eo.layout = layout;
        eo.handle_layout = api_layout;
        eo.max_tokens_per_rank = max_tokens_per_rank;
        eo.num_tokens = include_uniform_less_than_max ? num_dispatch_tokens : max_tokens_per_rank;
        eo.hidden = hidden;
        eo.top_k = top_k;
        eo.num_experts = num_experts;
        eo.num_warmup = num_warmup;
        eo.num_iters = num_iters;
        eo.use_cuda_graph = use_cuda_graph;
        eo.validate_data = validate_data;
        eo.dispatch_only = dispatch_only;
        eo.topk_idx_int32 = topk_idx_int32;
        eo.recv_topk_idx_kind = recv_topk_idx_kind;
        eo.token_dtype = token_dtype;
        eo.weight_dtype = weight_dtype;
        eo.max_num_sms = max_num_sms;
        eo.dispatch_num_sms = dispatch_num_sms;
        eo.combine_num_sms = combine_num_sms;
        eo.comm_mode = elasticity_comm;
        eo.plan = elasticity_plan;
        const int status = runElasticityBenchmark(eo, elasticity_sizes, myRank, nRanks, stream);
        CUDACHECK(cudaStreamDestroy(stream));
        MPICHECK(MPI_Finalize());
        cudaDeviceReset();
        return status;
    }

    // Initialize NCCL
    ncclUniqueId id;
    ncclComm_t comm;
    if (myRank == 0) ncclGetUniqueId(&id);
    MPICHECK(MPI_Bcast(static_cast<void*>(&id), sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    NCCLCHECK(ncclCommInitRank(&comm, nRanks, id, myRank));

    // Create EP group
    if (myRank == 0) {
        printf("[DEBUG] Creating EP group...\n");
        fflush(stdout);
    }
    ncclEpGroup_t ep_group;
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = algorithm;
    config.num_experts = num_experts;
    config.num_topk = top_k;
    // max_dispatch_tokens_per_rank is the per-rank batch size (max tokens any single rank will send).
    config.max_dispatch_tokens_per_rank = dynamic_tokens ? NCCL_EP_AUTO : max_tokens_per_rank;

    size_t max_dispatch_payload_bytes = static_cast<size_t>(hidden) * tokenElemBytes(token_dtype);
    if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD) {
        const bool packed_fp4 = usesPackedFp4Shape(scales_forward_token_dtype);
        const size_t token_elements = packed_fp4 ? hidden / 2u : hidden;
        const size_t scale_elements = packed_fp4 ? hidden / PACKED_FP4_ELEMENTS_PER_SCALE
                                                 : benchmarkScalesPerToken(dispatch_quantization, hidden);
        const size_t recipe_payload_bytes =
            token_elements * tokenElemBytes(scales_forward_token_dtype) + scale_elements * scaleElemBytes();
        max_dispatch_payload_bytes = std::max(max_dispatch_payload_bytes, recipe_payload_bytes);
    }
    if (max_dispatch_payload_bytes > UINT_MAX) {
        if (myRank == 0) printf("Error: dispatch payload exceeds UINT_MAX bytes/token\n");
        MPI_Finalize();
        return 1;
    }
    config.max_token_bytes = static_cast<unsigned int>(max_dispatch_payload_bytes);
    // Use NCCL_EP_AUTO for buffer sizes (required for dynamic tokens with larger batches)
    // For LL mode with disable_nvlink: NCCL_P2P_DISABLE env var handles NCCL GIN P2P
    config.rdma_buffer_size = NCCL_EP_AUTO;
    config.num_qp_per_rank = num_qp_per_rank;
    config.num_channels = NCCL_EP_AUTO;
    if (overflow_drop) config.overflow_policy = NCCL_EP_OVERFLOW_DROP;
    // An explicit local-permute benchmark request must override the new AUTO flow.
    config.ht_flow = ht_em_local_permute_explicit && ht_flow == NCCL_EP_HT_FLOW_AUTO
                         ? NCCL_EP_HT_FLOW_PUSH_PULL : ht_flow;
    config.meta_exchange_policy = meta_exchange_policy;
    config.max_num_sms = max_num_sms;
    config.zero_copy = zcopy ? NCCL_EP_ZERO_COPY_ON : NCCL_EP_ZERO_COPY_AUTO;
    if (ht_em_local_dup) {
        setenv("NCCL_EP_HT_EM_LOCAL_DUP", "1", 1);
    }
    if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        g_ht_pull_push_enabled = resolveHtPullPushEnabled(comm, nRanks, config.ht_flow, top_k, num_experts);
    }
    // Apply benchmark headroom only when the user leaves the receive budget unset.
    const bool default_recv_budget = max_recv_tokens_per_rank == UINT_MAX;
    if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        const auto budget = benchmarkRecvBudget(
            config, layout, expert_major_alignment, nRanks, max_recv_tokens_per_rank);
        if (!budget) {
            if (myRank == 0) {
                printf("Error: HT default receive budget must be positive and fit INT_MAX, "
                       "including padding/staging.\n");
            }
            MPI_Finalize();
            return 1;
        }
        max_recv_tokens_per_rank = *budget;
    } else if (default_recv_budget) {
        // LL ignores the receive budget; never pass the unset sentinel through.
        max_recv_tokens_per_rank = NCCL_EP_AUTO;
    }
    config.max_recv_tokens_per_rank = max_recv_tokens_per_rank;
    if (myRank == 0 && algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        printf("HT receive-slot budget: %u (%s)\n", max_recv_tokens_per_rank,
               default_recv_budget ? "15% routing headroom plus padding/staging requirements" : "explicit");
    }
    config.dispatch_num_sms = dispatch_num_sms;
    config.combine_num_sms = combine_num_sms;
    config.dispatch_bwd_num_sms = dispatch_bwd_num_sms;
    config.combine_bwd_num_sms = combine_bwd_num_sms;
    if (shuffle_sms != NCCL_EP_AUTO) {
        char buf[16];
        snprintf(buf, sizeof(buf), "%u", shuffle_sms);
        setenv("NCCL_EP_SHUFFLE_SMS", buf, 1);
    }
    if (preprocess_num_sms != NCCL_EP_AUTO) {
        char buf[16];
        snprintf(buf, sizeof(buf), "%u", preprocess_num_sms);
        setenv("NCCL_EP_PREPROCESS_NUM_SMS", buf, 1);
    }
    config.alloc.alloc_fn = cudaAllocCallback;
    config.alloc.free_fn = cudaFreeCallback;
    config.alloc.context = nullptr;
    config.enable_mask = mask_test;

    printf("Rank %d: Testing ncclEpCreateGroup with algorithm: %s%s\n", myRank,
           (algorithm == NCCL_EP_ALGO_LOW_LATENCY) ? "LOW_LATENCY" : "HIGH_THROUGHPUT",
           mask_test ? " (mask-test mode)" : "");
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    // Baseline GPU memory before any EP allocations (group buffer, handle mem,
    // staging tensors). Compared against a post-combine snapshot below.
    size_t gpu_mem_free_pre = 0, gpu_mem_total = 0;
    CUDACHECK(cudaMemGetInfo(&gpu_mem_free_pre, &gpu_mem_total));
    const bool is_ll_mode = (algorithm == NCCL_EP_ALGO_LOW_LATENCY);
    const bool ll_cft = is_ll_mode && envFlagEnabled("NCCL_EP_LL_CFT");
    double group_create_start = MPI_Wtime();
    NCCLCHECK(ncclEpCreateGroup(&ep_group, comm, &config));
    double group_create_end = MPI_Wtime();
    double group_create_ms = (group_create_end - group_create_start) * 1000.0;
    printf("Rank %d: ncclEpCreateGroup took %.2f ms\n", myRank, group_create_ms);

    const unsigned int max_step_tokens = include_uniform_less_than_max ? num_dispatch_tokens : max_tokens_per_rank;
    std::vector<unsigned int> num_tokens_per_rank =
        include_non_uniform_tokens ? computeNonUniformTokensPerRank(max_step_tokens, nRanks) :
                                     std::vector<unsigned int>(nRanks, max_step_tokens);
    unsigned int num_tokens = num_tokens_per_rank[myRank];

    if (myRank == 0 && include_non_uniform_tokens) {
        printf("Per-rank token counts:");
        for (int r = 0; r < nRanks; r++) printf(" r%d=%u", r, num_tokens_per_rank[r]);
        printf("\n");
        fflush(stdout);
    }

    // Initialize topk_idx tensor. LL accepts either ncclInt32 or
    // ncclInt64; HT remains strict int64. --topk-idx-int32 is
    // ignored (with a warning) outside LL mode.
    const bool use_int32_topk = topk_idx_int32 && (algorithm == NCCL_EP_ALGO_LOW_LATENCY);
    if (topk_idx_int32 && !use_int32_topk && myRank == 0) {
        printf("Warning: --topk-idx-int32 only applies to LL mode; ignoring.\n");
    }
    ncclEpTensor_t* topk_idx = nullptr;
    NCCLCHECK(epMakeTensor(&topk_idx, 2, use_int32_topk ? ncclInt32 : ncclInt64, num_tokens, top_k));

    // Generate topk indices
    // HT: randperm (uniform), consistent with HT reference (test_ht.py)
    // LL: abs(randn)+1 scores + topk + -1 masking, consistent with DeepEP (test_low_latency.py)
    int64_t* topk_idx_host = new int64_t[num_tokens * top_k];

    if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        generateTopkIndicesHT(topk_idx_host, num_tokens, num_experts, top_k, myRank);
        if (myRank == 0) {
            printf("Using randperm topk_idx for HT mode (uniform distribution)\n\n");
        }
    } else {
        generateRandomTopkIndicesLL(topk_idx_host, num_tokens, num_experts, top_k, myRank);
        if (myRank == 0) {
            printf("Using random topk_idx for LL mode (%s)\n\n",
                   g_disable_token_dropping ? "token dropping disabled" : "with -1 masking");
        }
    }

    // Declared here so the byte accounting below reads the pass direction the kernels will run
    // with, rather than assuming one. apply_pass_wiring is the only writer.
    ncclEpDispatchConfig_t dispatch_config = NCCL_EP_DISPATCH_CONFIG_INIT;
    dispatch_config.round_scales = 0;
    dispatch_config.quant_recipe = dispatch_quantization;

    // Calculate logical payload metrics for the selected recipe.
    LowLatencyBytes ll_bytes = {};
    HighThroughputBytes ht_bytes = {};
    if (algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        ll_bytes = calculateLowLatencyBytes(
            topk_idx_host,
            num_tokens,
            top_k,
            hidden,
            num_experts,
            nRanks,
            layout,
            dispatch_quantization,
            combine_quantization,
            token_dtype,
            scales_forward_token_dtype);
    } else {
        ht_bytes = calculateHighThroughputBytes(
            topk_idx_host,
            num_tokens,
            num_tokens_per_rank.data(),
            top_k,
            num_experts,
            hidden,
            myRank,
            nRanks,
            dispatch_quantization,
            ncclTeamLsa(comm).nRanks,
            token_dtype,
            scales_forward_token_dtype,
            dispatch_config.pass_direction,
            ignore_local_traffic);
    }

    {
        void* topk_idx_data = topk_idx->data;
        if (use_int32_topk) {
            // Narrow host int64 values to int32 before H2D copy.
            std::vector<int32_t> topk_idx_i32_host(num_tokens * top_k);
            for (size_t i = 0; i < num_tokens * top_k; i++) {
                topk_idx_i32_host[i] = static_cast<int32_t>(topk_idx_host[i]);
            }
            CUDACHECK(cudaMemcpy(
                topk_idx_data,
                topk_idx_i32_host.data(),
                num_tokens * top_k * sizeof(int32_t),
                cudaMemcpyHostToDevice));
        } else {
            CUDACHECK(
                cudaMemcpy(topk_idx_data, topk_idx_host, num_tokens * top_k * sizeof(int64_t), cudaMemcpyHostToDevice));
        }
    }
    // Note: topk_idx_host is kept for validation, deleted at end

    // RECV_EXPERT_COUNTER_DEVICE: per-expert counts.
    //   HT flat: int32 unpadded counts (only needed when dynamic_tokens).
    //   HT expert-major: int64 padded counts (needed for dynamic_tokens AND validation).
    // RECV_EXPERT_OFFSETS_DEVICE: int64 padded offsets (HT expert-major only, for validation).
    int64_t* dispatch_meta_counts_host = nullptr;
    int64_t* dispatch_meta_offsets_host = nullptr;
    const bool ht_em = (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
    const bool need_layout_info = ht_em && (validate_data || dispatch_signal_tile > 0);

    // Scan and native-dup dispatch cannot publish caller layout outputs.
    const bool dispatch_metadata_capable = htDispatchMetadataCapable(comm, nRanks, config, layout, num_local_experts);
    const bool defer_metadata = fused_meta_dispatch && dispatch_metadata_capable;
    const bool need_layout_info_before_dispatch =
        algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && !defer_metadata;
    ncclEpTensor_t* recv_expert_counter_tensor = nullptr;
    ncclEpTensor_t* recv_total_counter_tensor = nullptr;
    if (ht_em && (dynamic_tokens || need_layout_info || need_layout_info_before_dispatch)) {
        NCCLCHECK(epMakeTensor(&recv_expert_counter_tensor, 1, ncclInt64, num_local_experts));
        if (need_layout_info_before_dispatch) NCCLCHECK(epMakeTensor(&recv_total_counter_tensor, 1, ncclInt64, 1));
    } else if (dynamic_tokens || need_layout_info_before_dispatch) {
        NCCLCHECK(epMakeTensor(&recv_expert_counter_tensor, 1, ncclInt32, num_local_experts));
        NCCLCHECK(epMakeTensor(&recv_total_counter_tensor, 1, ncclInt32, 1));
    }
    ncclEpTensor_t* meta_offsets_tensor = nullptr;
    if (ht_em && (need_layout_info || need_layout_info_before_dispatch)) {
        NCCLCHECK(epMakeTensor(&meta_offsets_tensor, 1, ncclInt64, num_local_experts + 1));
    }

    // Create handle — populate the layout_info struct with the optional counter / offset tensors.
    ncclEpLayoutInfo_t handle_layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    if (recv_expert_counter_tensor != nullptr) handle_layout_info.expert_counters = recv_expert_counter_tensor;
    if (recv_total_counter_tensor != nullptr) handle_layout_info.recv_total_counter = recv_total_counter_tensor;
    if (meta_offsets_tensor != nullptr) handle_layout_info.expert_offsets = meta_offsets_tensor;
    const bool has_handle_layout_info = handle_layout_info.expert_counters != nullptr ||
                                        handle_layout_info.recv_total_counter != nullptr ||
                                        handle_layout_info.expert_offsets != nullptr;
    // Provision update-time outputs when dispatch cannot publish them.
    const bool provide_update_layout = has_handle_layout_info && !defer_metadata;
    const ncclEpLayoutInfo_t* handle_layout = provide_update_layout ? &handle_layout_info : nullptr;

    const bool ht_expert_major = (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
    ncclEpHandleConfig_t handle_cfg = NCCL_EP_HANDLE_CONFIG_INIT;
    handle_cfg.dispatch_output_per_expert_alignment = expert_major_alignment;
    if (g_ll_rank_order) {
        handle_cfg.dispatch_output_compact = 1;
    }
    // Pass config only when a non-default field is set.
    const bool need_cfg = (ht_expert_major && expert_major_alignment > 0) || g_ll_rank_order;
    const ncclEpHandleConfig_t* cfg_ptr = need_cfg ? &handle_cfg : nullptr;

    // Optional caller-owned buffer (--user-handle-mem)
    ncclEpTensor_t* handle_mem_tensor = nullptr;
    if (user_handle_mem) {
        size_t handle_mem_size;
        NCCLCHECK(ncclEpHandleMemSize(ep_group, api_layout, cfg_ptr, &handle_mem_size, static_cast<int>(top_k)));
        NCCLCHECK(epMakeTensor(&handle_mem_tensor, 1, ncclUint8, static_cast<unsigned int>(handle_mem_size)));
        if (myRank == 0) printf("Rank 0: ncclEpHandleMemSize = %zu bytes\n", handle_mem_size);
    }

    ncclEpHandle_t ep_handle;
    ncclEpHandleUpdateConfig_t handle_update = NCCL_EP_HANDLE_UPDATE_CONFIG_INIT;
    if (explicit_num_tokens) {
        handle_update.max_num_tokens = static_cast<int>(
            *std::max_element(num_tokens_per_rank.begin(), num_tokens_per_rank.end()));
    }
    auto update_fn = [&]() {
        if (explicit_num_tokens) {
            NCCLCHECK(ncclEpUpdateHandleEx(ep_handle, topk_idx, handle_layout, &handle_update, stream));
        } else {
            NCCLCHECK(ncclEpUpdateHandle(ep_handle, topk_idx, handle_layout, stream));
        }
    };
    auto create_handle = [&]() {
        if (user_handle_mem || explicit_num_tokens) {
            NCCLCHECK(ncclEpInitHandle(
                &ep_handle, ep_group, api_layout, cfg_ptr, static_cast<int>(top_k), handle_mem_tensor));
            update_fn();
        } else {
            NCCLCHECK(ncclEpCreateHandle(
                &ep_handle, ep_group, api_layout, topk_idx, handle_layout, cfg_ptr, stream));
        }
    };
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    double handle_create_start = MPI_Wtime();
    create_handle();
    CUDACHECK(cudaStreamSynchronize(stream));
    double handle_create_end = MPI_Wtime();
    double handle_create_ms = (handle_create_end - handle_create_start) * 1000.0;
    printf("Rank %d: handle creation took %.2f ms\n", myRank, handle_create_ms);

    // max_dispatch_tokens_per_rank is the per-rank dispatch count.
    // num_recv_tokens is the HT recv-tensor row count: it sizes dispatch_outputs
    // .tokens/.topk_idx/.topk_weights/.scales and combine_inputs.tokens. LL leaves
    // it at 0 and never reads it — setupLowLatencyTensors* derive their own shapes
    // (rank-major [nRanks, recv_tpr, hidden], expert-major
    // [num_local_experts, nRanks*recv_tpr, hidden]) from the LL receive pitch.
    const unsigned int ll_recv_tokens_per_rank = explicit_num_tokens
        ? static_cast<unsigned int>(handle_update.max_num_tokens) : config.max_dispatch_tokens_per_rank;
    unsigned int num_recv_tokens = 0;
    if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        if (dynamic_tokens) {
            void* total_data = nullptr;
            total_data = recv_total_counter_tensor->data;
            int32_t total_host = 0;
            CUDACHECK(cudaMemcpy(&total_host, total_data, sizeof(int32_t), cudaMemcpyDeviceToHost));
            assert(total_host >= 0);
            num_recv_tokens = static_cast<unsigned int>(total_host);
            if (myRank == 0) {
                printf("[DEBUG] Dynamic tokens: num_recv_tokens=%u\n", num_recv_tokens);
                fflush(stdout);
            }
        } else {
            // Per-rank slot budget as configured above. ncclEpCreateGroup takes a
            // const config, so this is the bench-side value, not a lib-resolved one.
            num_recv_tokens = max_recv_tokens_per_rank;
        }
        assert(num_recv_tokens);
    }

    // HT recv bytes are pre-computed in calculateHighThroughputBytes via routing simulation
    if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && myRank == 0) {
        printf("[DEBUG] HT bytes: send=%u tokens, nvl_send=%u, scale_out_send=%u, total_recv=%u tokens, "
               "nvl_recv=%u, scale_out_recv=%u (buffer=%u)\n",
               ht_bytes.total_send_tokens, ht_bytes.nvl_send_tokens, ht_bytes.scale_out_send_tokens,
               ht_bytes.total_recv_tokens, ht_bytes.nvl_recv_tokens, ht_bytes.scale_out_recv_tokens,
               num_recv_tokens);
        fflush(stdout);
    }

    // Setup benchmark tensors based on algorithm mode. Tensor handles live
    // inside the named-struct fields (dispatch_inputs/outputs/layout_info /
    // combine_inputs/outputs); setup writes directly there and validation /
    // cleanup reads from there. `topk_weights` is a side handle aliased into
    // different struct fields per layout. The `alloc` state tracks zero-copy bookkeeping
    // (NCCL window registrations, ncclMemAlloc'd pointers).
    BenchmarkAllocState alloc;
    ncclEpDispatchInputs_t dispatch_inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t dispatch_outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    ncclEpLayoutInfo_t dispatch_layout_info = NCCL_EP_LAYOUT_INFO_INIT;
    bool has_dispatch_layout_info = false;
    ncclEpCombineInputs_t combine_inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t combine_outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    ncclEpTensor_t* topk_weights = nullptr;

    if (myRank == 0) {
        printf("[DEBUG] Setting up tensors...\n");
        fflush(stdout);
    }
    const ncclDataType_t dispatch_input_dtype =
        dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4
            ? ncclBfloat16
            : dispatchTokenDtype(dispatch_quantization, token_dtype, scales_forward_token_dtype);
    const ncclDataType_t dispatch_output_dtype =
        dispatchTokenDtype(dispatch_quantization, token_dtype, scales_forward_token_dtype);
    const unsigned int dispatch_hidden =
        (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD &&
         usesPackedFp4Shape(scales_forward_token_dtype)) ? hidden / 2 : hidden;
    EpTensorAllocOptions ll_zc_opts;
    const EpTensorAllocOptions* ll_dispatch_out_opts = nullptr;
    if (is_ll_mode) {
        // LL rank-major zero-copy: window-back dispatch_outputs.tokens so the
        // kernel can write payload directly into peer recv_x via P2P.
        ll_zc_opts.use_nccl_mem = true;
        ll_zc_opts.use_window = true;
        if (ll_cft && zcopy && (dispatch_quantization == NCCL_EP_DISP_QUANT_NONE ||
                                dispatch_quantization == NCCL_EP_DISP_QUANT_FWD)) {
#ifdef NCCL_WIN_CFT_COUNTED
            ll_zc_opts.window_flags |= NCCL_WIN_CFT_COUNTED;
#endif
        }
        ll_zc_opts.window_comm = comm;
        ll_zc_opts.registered_windows = &alloc.registered_windows;
        ll_zc_opts.nccl_mem_ptrs = &alloc.external_data_ptrs;
        ll_zc_opts.tensor_data_ptrs = &alloc.tensor_data_ptrs;
        ll_dispatch_out_opts =
            (zcopy && layout == NCCL_EP_LAYOUT_RANK_MAJOR &&
             (dispatch_quantization == NCCL_EP_DISP_QUANT_NONE ||
              dispatch_quantization == NCCL_EP_DISP_QUANT_FWD ||
              dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4)) ? &ll_zc_opts : nullptr;
        setupLowLatencyTensors(
            dispatch_inputs,
            dispatch_outputs,
            dispatch_layout_info,
            has_dispatch_layout_info,
            combine_inputs,
            combine_outputs,
            topk_weights,
            num_tokens,
            dispatch_hidden,
            top_k,
            num_local_experts,
            ll_recv_tokens_per_rank,
            nRanks,
            layout,
            dispatch_input_dtype == dispatch_output_dtype ? ll_dispatch_out_opts : nullptr,
            dispatch_input_dtype,
            weight_dtype);
        if (dispatch_input_dtype != dispatch_output_dtype) {
            // Flat tensors are 2D: the third size is the unused default.
            const unsigned int output_ndim = dispatch_outputs.tokens->ndim;
            const size_t output_sizes[3] = {
                dispatch_outputs.tokens->sizes[0],
                dispatch_outputs.tokens->sizes[1],
                output_ndim == 3 ? dispatch_outputs.tokens->sizes[2] : 1,
            };
            epFreeTensor(&dispatch_outputs.tokens, &alloc.external_data_ptrs, &alloc.tensor_data_ptrs);
            NCCLCHECK(epMakeTensor(&dispatch_outputs.tokens, output_ndim, dispatch_output_dtype,
                                   output_sizes[0], output_sizes[1], output_sizes[2], 1, 1,
                                   ll_dispatch_out_opts));
        }
    } else {
        setupHighThroughputTensors(
            comm,
            alloc,
            dispatch_inputs,
            dispatch_outputs,
            dispatch_layout_info,
            has_dispatch_layout_info,
            combine_inputs,
            combine_outputs,
            topk_weights,
            num_tokens,
            dispatch_hidden,
            top_k,
            num_local_experts,
            num_recv_tokens,
            layout,
            zcopy,
            dispatch_input_dtype,
            hidden,
            token_dtype);
    }

    // QUANT_FWD receives its input scales from the caller; DS_FP8E3M4
    // generates output scales during LL dispatch.
    // Pull EM dispatch reads each token's scale row over NVLink, so the FWD input
    // scales must be window-backed (like the token input) even when zero_copy is OFF.
    const bool sf_pull_inputs = !is_ll_mode && (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) &&
        dispatch_quantization == NCCL_EP_DISP_QUANT_FWD && htPullPushEnabled();
    EpTensorAllocOptions ht_sf_zc_opts;
    const EpTensorAllocOptions* ht_sf_window_opts = nullptr;      // output scales (zero_copy only)
    const EpTensorAllocOptions* ht_sf_in_window_opts = nullptr;   // input scales (zero_copy or pull)
    if (!is_ll_mode && (zcopy || sf_pull_inputs)) {
        ht_sf_zc_opts.use_nccl_mem = true;
        ht_sf_zc_opts.use_window = true;
        ht_sf_zc_opts.window_comm = comm;
        ht_sf_zc_opts.registered_windows = &alloc.registered_windows;
        ht_sf_zc_opts.nccl_mem_ptrs = &alloc.external_data_ptrs;
        ht_sf_zc_opts.tensor_data_ptrs = &alloc.tensor_data_ptrs;
        ht_sf_in_window_opts = &ht_sf_zc_opts;
        if (zcopy) ht_sf_window_opts = &ht_sf_zc_opts;
    }
    if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD ||
        dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        const bool packed_fp4 = dispatch_quantization == NCCL_EP_DISP_QUANT_FWD &&
            usesPackedFp4Shape(scales_forward_token_dtype);
        const unsigned int numScales = packed_fp4 ? hidden / PACKED_FP4_ELEMENTS_PER_SCALE
                                             : benchmarkScalesPerToken(dispatch_quantization, hidden);
        const ncclDataType_t scale_dtype = dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4
            ? ncclFloat32 : g_scaleDtype;
        if (dispatch_quantization == NCCL_EP_DISP_QUANT_FWD) {
            NCCLCHECK(epMakeTensor(
                &dispatch_inputs.scales,
                2,
                scale_dtype,
                num_tokens,
                numScales,
                1,
                1,
                1,
                ht_sf_in_window_opts));
        }
        if (is_ll_mode) {
            if (g_ll_flat) {
                NCCLCHECK(epMakeTensor(
                    &dispatch_outputs.scales,
                    2,
                    scale_dtype,
                    (unsigned)nRanks * ll_recv_tokens_per_rank,
                    numScales,
                    1,
                    1,
                    1,
                    ll_dispatch_out_opts));
            } else if (layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                NCCLCHECK(epMakeTensor(
                    &dispatch_outputs.scales,
                    3,
                    scale_dtype,
                    (unsigned)nRanks,
                    ll_recv_tokens_per_rank,
                    numScales,
                    1,
                    1,
                    ll_dispatch_out_opts));
            } else {
                NCCLCHECK(epMakeTensor(
                    &dispatch_outputs.scales,
                    3,
                    scale_dtype,
                    num_local_experts,
                    (unsigned)nRanks * ll_recv_tokens_per_rank,
                    numScales));
            }
        } else {
            NCCLCHECK(epMakeTensor(
                &dispatch_outputs.scales,
                2,
                scale_dtype,
                num_recv_tokens,
                numScales,
                1,
                1,
                1,
                ht_sf_window_opts));
        }
    }
    if (myRank == 0) {
        printf("[DEBUG] Tensors set up\n");
        fflush(stdout);
    }

    // Apply the CLI-selected recv_topk_idx numbering. The kind only matters for
    // layouts that populate recv_topk_idx (LL rank-major, HT FLAT); other layouts
    // ignore it. Setting the field on dispatch_layout_info is safe even when the
    // layout doesn't read it, but only pass layout_info to dispatch when the
    // layout actually needs it (has_dispatch_layout_info is set by the
    // per-mode setup helpers).
    dispatch_layout_info.recv_topk_idx_kind = recv_topk_idx_kind;
    // Make sure layout_info reaches dispatch even when no tensor counters are
    // required (e.g. HT FLAT in some configs), so the kind is honored.
    if (recv_topk_idx_kind != NCCL_EP_EXPERT_ID_AUTO &&
        (layout == NCCL_EP_LAYOUT_RANK_MAJOR || layout == NCCL_EP_LAYOUT_FLAT)) {
        has_dispatch_layout_info = true;
    }
    if (myRank == 0) {
        const char* kind_str = (recv_topk_idx_kind == NCCL_EP_EXPERT_ID_GLOBAL) ? "GLOBAL" :
                               (recv_topk_idx_kind == NCCL_EP_EXPERT_ID_LOCAL)  ? "LOCAL" :
                                                                                  "AUTO";
        printf("[DEBUG] recv_topk_idx_kind = %s\n", kind_str);
        fflush(stdout);
    }

    // Check the benchmark identity pattern independently of the recipe's
    // current shape restrictions, so future recipe changes cannot make the
    // validator read an incomplete identity.
    if (validate_data && dispatch_quantization == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        const unsigned int num_scale_blocks = hidden / DS_FP8E3M4_ELEMENTS_PER_SCALE;
        if (hidden % DS_FP8E3M4_ELEMENTS_PER_SCALE != 0 ||
            num_scale_blocks < DsFp8E3M4IdentityPattern::kIdentityScaleCount) {
            if (myRank == 0) {
                fprintf(stderr,
                        "DS_FP8E3M4 benchmark identity validation requires complete %u-element blocks "
                        "and at least %u blocks per token (got hidden=%u, blocks=%u)\n",
                        DS_FP8E3M4_ELEMENTS_PER_SCALE,
                        DsFp8E3M4IdentityPattern::kIdentityScaleCount,
                        hidden,
                        num_scale_blocks);
            }
            MPI_Finalize();
            return 1;
        }
        if (nRanks > 65536 ||
            *std::max_element(num_tokens_per_rank.begin(), num_tokens_per_rank.end()) > 65536) {
            if (myRank == 0) {
                fprintf(stderr,
                        "DS_FP8E3M4 benchmark identity pattern supports at most 65536 ranks "
                        "and tokens per rank\n");
            }
            MPI_Finalize();
            return 1;
        }
    }

    // Initialize validation data if enabled (fills tensors with rank-based patterns)
    if (validate_data) {
        if (myRank == 0) {
            printf("[DEBUG] Initializing validation data...\n");
            fflush(stdout);
        }
        initializeValidationData(
            alloc,
            dispatch_inputs,
            topk_weights,
            num_tokens,
            hidden,
            top_k,
            myRank,
            !is_ll_mode,
            dispatch_quantization,
            dispatch_input_dtype);
        if (myRank == 0) {
            printf("[DEBUG] Validation data initialized\n");
            fflush(stdout);
        }
    }

    // ==================== DispatchSignal (per-tile completion flags) ====================
    // Allocate the caller-owned flags; validate them after each pass.
    DispatchSignalBench sig_bench;
    const bool dispatch_signal_active = dispatch_signal_tile > 0;
    // A signaled combine would start while the signaled dispatch still writes the maps it reads.
    if (dispatch_signal_active && combine_signal) {
        if (myRank == 0) {
            printf("Error: --dispatch-signal and --combine-signal cannot be combined.\n");
        }
        MPI_Finalize();
        return 1;
    }
    if (combine_signal_chunk_size != 0 && !combine_signal) {
        if (myRank == 0) {
            printf("Error: --signal-chunk-size requires --combine-signal.\n");
        }
        MPI_Finalize();
        return 1;
    }
    if (dispatch_signal_active) {
        setupDispatchSignal(sig_bench, dispatch_signal_tile, num_recv_tokens, myRank);
        dispatch_outputs.dispatch_signal = &sig_bench.sig;
    }

    // ==================== CombineSignal (combine readiness) ====================
    // Publish up front (ready[s] = s), one flag per combine chunk.
    ncclEpSignal_t combine_sig = NCCL_EP_SIGNAL_INIT;
    if (combine_signal) {
        const int hidden_elems = static_cast<int>(combine_inputs.tokens->sizes[1]);
        const int elem_bytes = static_cast<int>(epDtypeBytes(combine_inputs.tokens->datatype));
        // One push tile: min(ceil(row bytes / 512), 4) * 512 bytes (api_reference, "Combine readiness signaling").
        const int row_bytes = hidden_elems * elem_bytes;
        const int tile_elems = std::min((row_bytes + 511) / 512, 4) * 512 / elem_bytes;
        combine_sig.tile_cols = combine_signal_chunk_size > 0 ? combine_signal_chunk_size : tile_elems;
        const int num_chunks = (hidden_elems + combine_sig.tile_cols - 1) / combine_sig.tile_cols;
        std::vector<int32_t> published(num_chunks);
        std::iota(published.begin(), published.end(), 0);
        NCCLCHECK(epMakeTensor(&combine_sig.signal, 1, ncclInt32, num_chunks));
        CUDACHECK(cudaMemcpy(combine_sig.signal->data, published.data(), num_chunks * sizeof(int32_t),
                             cudaMemcpyHostToDevice));
        combine_inputs.combine_signal = &combine_sig;
        if (myRank == 0) {
            printf("[CombineSignal] enabled: tile_cols=%d\n", combine_sig.tile_cols);
        }
    }

    // Synchronize before benchmarking
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    CUDACHECK(cudaStreamSynchronize(stream));

    // Calculate data sizes for bandwidth calculation based on algorithm mode
    // combine_data_bytes stays zero in dispatch-only mode: there is no combine leg to size.
    size_t dispatch_data_bytes = 0;
    size_t combine_data_bytes = 0;
    if (algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        // LL uses the recipe-specific dispatch payload and the configured combine dtype.
        dispatch_data_bytes = ll_bytes.dispatch_bytes;
        if (dispatch_only) {
            ll_bytes.combine_bytes = 0;
            ll_bytes.num_combine_messages = 0;
        } else {
            combine_data_bytes = ll_bytes.combine_bytes;
        }
    } else {
        // HT mode: scale_out_send + total_recv, after DeepEP's methodology. NOTE scale_out_send is
        // per destination node and carries the rail-self entry unless --ignore-local-traffic, so
        // this sum is smaller than DeepEP's per-rank RDMA figure and moves with that flag. It feeds
        // runPairedBenchmark's throughput_gbps, which HT does not print -- only printLowLatencyResults
        // reports those fields -- so nothing HT prints depends on it today.
        dispatch_data_bytes = ht_bytes.dispatch.scale_out_send + ht_bytes.dispatch.total_recv;
        // Combine's own totals, which carry the caller-dtype row rather than the dispatch recipe's.
        // These can differ even unquantized because only one leg carries the routing weights:
        // forward dispatch, backward combine. Their token terms match where dispatch is unquantized;
        // the weight term is what separates them.
        if (!dispatch_only) {
            combine_data_bytes =
                ht_bytes.combine.scale_out_send + ht_bytes.combine.total_recv;
        }
    }

    // ==================== Paired Dispatch + Combine Benchmark ====================
    // Always run dispatch and combine paired to ensure correct internal state
    // (matching DeepEP's benchmarking approach)

    if (myRank == 0) {
        printf("[DEBUG] Starting benchmark...\n");
        fflush(stdout);
    }

    ncclEpCombineConfig_t combine_config = NCCL_EP_COMBINE_CONFIG_INIT;
    combine_config.quant_recipe = combine_quantization;

    auto dispatch_fn = [&]() {
        NCCLCHECK(ncclEpDispatch(
            ep_handle,
            &dispatch_inputs,
            &dispatch_outputs,
            has_dispatch_layout_info ? &dispatch_layout_info : nullptr,
            &dispatch_config,
            stream));
        NCCLCHECK(ncclEpComplete(ep_handle, nullptr, stream));
    };

    auto combine_fn = [&]() {
        NCCLCHECK(ncclEpCombine(ep_handle, &combine_inputs, &combine_outputs, &combine_config, stream));
        NCCLCHECK(ncclEpComplete(ep_handle, nullptr, stream));
    };

    // Forward tensor wiring, captured so a pass can toggle FWD/BWD in one place.
    ncclEpTensor_t* const fwd_disp_in_tw = dispatch_inputs.topk_weights;
    ncclEpTensor_t* const fwd_disp_out_tw = dispatch_outputs.topk_weights;
    ncclEpTensor_t* const fwd_disp_out_idx = dispatch_outputs.topk_idx;

    // Wire the shared dispatch/combine tensors + configs for a forward or backward pass.
    // Backward drops the routing weight/idx from dispatch (token transport only) and feeds
    // per-recv-slot weights into combine; forward restores the original wiring.
    auto apply_pass_wiring = [&](ncclEpPassDir_t dir, ncclEpTensor_t* bwd_combine_in_tw) {
        const bool bwd = (dir == NCCL_EP_BWD_PASS);
        dispatch_inputs.topk_weights = bwd ? nullptr : fwd_disp_in_tw;
        dispatch_outputs.topk_weights = bwd ? nullptr : fwd_disp_out_tw;
        dispatch_outputs.topk_idx = bwd ? nullptr : fwd_disp_out_idx;
        dispatch_config.pass_direction = dir;
        combine_inputs.topk_weights = bwd ? bwd_combine_in_tw : nullptr;
        combine_inputs.combine_signal = combine_signal ? &combine_sig : nullptr;
        combine_config.pass_direction = dir;
    };

    // Copy the HT dispatch output token rows into the combine input, simulating the
    // expert FFN passthrough consumed by the fwd/bwd combine validation legs.
    // Stage the HT combine input from the dispatch output, so that every occupied slot ends
    // up holding the source token's row -- what the combine reference expects.
    //
    // Unquantized rows are copied verbatim. A quantized dispatch row cannot be, since it is
    // not in the caller dtype, but it still says which token it carries: the bench writes
    // (src_rank, token) into bytes 0..2 of every scales-forward row (scalesForwardTokenByte)
    // and the dispatch recipes move those bytes untouched. Read back just those three bytes
    // per slot -- a strided D2H, not a full copy -- and rebuild that token's row. Rows of one
    // source rank differ only in their TOKEN_ID_COLS tail, so one template per rank is built
    // once and the tail patched per slot.
    auto copy_ht_dispatch_tokens_to_combine = [&]() {
        void* eo_data;
        void* out0_data;
        NCCLCHECK(epGetTensorData(alloc, combine_inputs.tokens, &eo_data));
        NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &out0_data));
        const size_t* eo_sizes = combine_inputs.tokens->sizes;
        const size_t rows = eo_sizes[0];
        const size_t row_bytes = eo_sizes[1] * tokenElemBytes(token_dtype);

        if (dispatch_quantization == NCCL_EP_DISP_QUANT_NONE) {
            CUDACHECK(cudaMemcpy(eo_data, out0_data, rows * row_bytes, cudaMemcpyDeviceToDevice));
            return;
        }

        const size_t dispatch_row_bytes = dispatch_outputs.tokens->sizes[1] *
            tokenElemBytes(dispatch_outputs.tokens->datatype);
        constexpr size_t kIdentityBytes = 3;

        // The two tensors carry the same slot count, but read back only what the dispatch
        // output actually has so a shape change cannot over-read it.
        const size_t identity_rows = std::min(rows, dispatch_outputs.tokens->sizes[0]);
        std::vector<uint8_t> identity(rows * kIdentityBytes, 0);
        CUDACHECK(cudaMemcpy2D(identity.data(), kIdentityBytes, out0_data, dispatch_row_bytes,
                               kIdentityBytes, identity_rows, cudaMemcpyDeviceToHost));

        std::vector<char> rank_rows(static_cast<size_t>(nRanks) * row_bytes);
        for (int r = 0; r < nRanks; ++r) {
            char* row = rank_rows.data() + static_cast<size_t>(r) * row_bytes;
            for (unsigned int h = 0; h < hidden; ++h) {
                floatToTokenElem(row, h, static_cast<float>(r - RANK_OFFSET), token_dtype);
            }
        }

        std::vector<char> staged(rows * row_bytes, 0);
        bool identity_warned = false;
        // `occupied` says whether this slot is known to hold a delivered token, which decides
        // what an undecodable identity means: a bug worth reporting, or just a slot dispatch
        // never wrote.
        auto rebuild_slot = [&](size_t s, bool occupied) {
            const uint8_t* id = identity.data() + s * kIdentityBytes;
            const int src_rank = static_cast<int>(id[0]);
            const unsigned int token =
                static_cast<unsigned int>(id[1]) * 256u + static_cast<unsigned int>(id[2]);
            if (src_rank >= nRanks || token >= max_tokens_per_rank) {
                // Leave the slot zero and let the combine check report the resulting diff,
                // rather than aborting one rank out of a collective.
                if (occupied && !identity_warned) {
                    printf("Rank %d: combine staging: slot %zu carries (rank=%d, token=%u), "
                           "outside (0..%d, 0..%u); staging zeros for every such slot\n",
                           myRank, s, src_rank, token, nRanks - 1, max_tokens_per_rank - 1);
                    fflush(stdout);
                    identity_warned = true;
                }
                return;
            }
            char* dst = staged.data() + s * row_bytes;
            memcpy(dst, rank_rows.data() + static_cast<size_t>(src_rank) * row_bytes, row_bytes);
            // Tail: token id, matching initializeValidationData.
            for (unsigned int h = hidden - TOKEN_ID_COLS; h < hidden; ++h) {
                const float v = (h == hidden - TOKEN_ID_COLS)
                    ? static_cast<float>(token / 256u)
                    : static_cast<float>(token % 256u);
                floatToTokenElem(dst, h, v, token_dtype);
            }
        };

        // Expert-major knows exactly which slots hold a delivered token, so rebuild only the
        // per-expert zones and leave the alignment padding zeroed. Other layouts have no such
        // map and do not need one: the combine kernel reads only slots dispatch wrote, and
        // those always carry a decodable identity, so rebuilding every decodable row covers
        // them. A row dispatch never wrote is either undecodable (skipped) or filled with a
        // row nothing reads.
        const bool expert_zones_known = layout == NCCL_EP_LAYOUT_EXPERT_MAJOR &&
            dispatch_meta_offsets_host != nullptr && dispatch_meta_counts_host != nullptr;
        if (expert_zones_known) {
            for (unsigned int e = 0; e < num_local_experts; ++e) {
                const size_t off = static_cast<size_t>(dispatch_meta_offsets_host[e]);
                const size_t cnt = static_cast<size_t>(dispatch_meta_counts_host[e]);
                for (size_t s = off; s < off + cnt && s < rows; ++s) rebuild_slot(s, true);
            }
        } else {
            for (size_t s = 0; s < identity_rows; ++s) rebuild_slot(s, false);
        }
        CUDACHECK(cudaMemcpy(eo_data, staged.data(), staged.size(), cudaMemcpyHostToDevice));
    };

    // Use the requested number of iterations for both modes
    // HT mode uses "cached" mode for iterations after the first (handle state is reused)
    int actual_warmup = num_warmup;
    int actual_iters = num_iters;

    // CUPTI wraps the benchmark loop — records kernel GPU timestamps in hardware
    // alongside the cudaEvent timing, with zero interference.
    KernelTimer ktimer;

    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    // A dispatch-only recipe test has no combine contract. Keep the paired
    // timing harness, but make its combine phase a no-op rather than invoking
    // ncclEpCombine with dispatch-format tensors.
    std::function<void()> benchmark_combine_fn = combine_fn;
    if (dispatch_only) benchmark_combine_fn = [] {};

    // Times one paired dispatch+combine pass with the currently-wired direction.
    // pass_update_fn is a parameter (not always the captured update_fn) so the backward
    // pass below can skip it: backward reuses the routing state the forward pass already
    // established, and re-running UpdateHandle during backward's own warmup (with no
    // intervening forward dispatch) desyncs count mode's dispatch-rebuilt s2d.
    auto run_paired_pass = [&](KernelTimer& kt, std::function<void()> pass_update_fn) {
        return runPairedBenchmark(
            pass_update_fn,
            dispatch_fn,
            benchmark_combine_fn,
            actual_warmup,
            actual_iters,
            dispatch_data_bytes,
            combine_data_bytes,
            kt,
            stream,
            use_cuda_graph,
            !dispatch_only);
    };

    // ==================== DispatchSignal validation ====================
    // Check the per-tile flags against the padded layout after each pass. The timed dispatches leave the flags set;
    // one more paired pass, outside the timed loop, runs on reset flags.
    auto validate_dispatch_signal = [&](const char* label) {
        if (!dispatch_signal_active) {
            return;
        }
        CUDACHECK(cudaMemsetAsync(sig_bench.d_signal, 0xFF, sig_bench.total_tiles * sizeof(int32_t), stream));
        dispatch_fn();
        CUDACHECK(cudaStreamSynchronize(stream));
        benchmark_combine_fn();
        CUDACHECK(cudaStreamSynchronize(stream));
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        const void* counts_dev = defer_metadata ? dispatch_layout_info.expert_counters->data
                                                : recv_expert_counter_tensor->data;
        if (!validateDispatchSignal(sig_bench, label, num_local_experts, defer_metadata, counts_dev, myRank)) {
            validation_passed = false;
        }
    };
    PairedBenchResult paired_result = run_paired_pass(ktimer, update_fn);

    validate_dispatch_signal("forward");

    // Post-combine GPU memory snapshot. By this point the EP group has been
    // created, the handle has been initialized (and the rdma_buffer grown to
    // fit the active layout, if needed), and dispatch+combine have run. The
    // delta vs gpu_mem_free_pre reflects total EP-induced device allocations
    // (mostly rdma_buffer + handle mem + bench-time tensors).
    size_t gpu_mem_free_post = 0;
    {
        size_t total_ignored = 0;
        CUDACHECK(cudaMemGetInfo(&gpu_mem_free_post, &total_ignored));
    }

    // Extract individual results for printing
    BenchResult dispatch_result = paired_result.dispatch;
    BenchResult combine_result = paired_result.combine;
    BenchResult combined_result = paired_result.total;

    // ==================== NVTX Profiling Mode ====================
    if (profile_mode) {
        auto handle_create_fn = [&]() {
            NCCLCHECK(ncclEpHandleDestroy(ep_handle));
            create_handle();
        };
        runNvtxProfiling(myRank, actual_iters, dispatch_fn, benchmark_combine_fn, handle_create_fn, stream);
    }

    // ==================== CUPTI Kernel-Only Timing (reduce before print) ====================
    // Debug: show all captured kernels on rank 0 (uncomment to inspect names)
    // ktimer.dump(myRank);

    // Aggregate byte counts across ranks (HT only)
    HtByteTotals dispatch_totals = {};
    HtByteTotals combine_totals = {};
    if (algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        htReduceLegs(ht_bytes, &dispatch_totals, &combine_totals);
    }

    if (myRank == 0 && algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT) {
        printf(
            "\n=== Summary (High Throughput %s, across %d ranks) ===\n",
            dispatch_quantization == NCCL_EP_DISP_QUANT_NONE ?
                (token_dtype == ncclFloat32 ? "FP32" : (token_dtype == ncclFloat16 ? "FP16" : "BF16")) :
                dispatchRecipeName(dispatch_quantization),
            nRanks);
        printf("NOTE: total time = kernel time + memcpyD2D + misc\n");
    }

    // Print results and summary based on algorithm mode
    if (algorithm == NCCL_EP_ALGO_LOW_LATENCY) {
        printLowLatencyResults(
            myRank,
            nRanks,
            dispatch_result,
            combine_result,
            combined_result,
            ktimer,
            ll_bytes,
            dispatch_only);
    } else {
        printHighThroughputResults(
            myRank,
            nRanks,
            dispatch_result,
            combine_result,
            combined_result,
            ktimer,
            ht_bytes,
            dispatch_totals,
            combine_totals,
            dispatch_quantization,
            combine_quantization,
            dispatch_only);
    }

    // Aggregate group/handle creation times across ranks
    {
        double local_group_ms = group_create_ms;
        double local_handle_ms = handle_create_ms;
        double global_group_avg, global_group_min, global_group_max;
        double global_handle_avg, global_handle_min, global_handle_max;

        MPI_Reduce(&local_group_ms, &global_group_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_group_ms, &global_group_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_group_ms, &global_group_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_handle_ms, &global_handle_avg, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_handle_ms, &global_handle_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_handle_ms, &global_handle_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (myRank == 0) {
            global_group_avg /= nRanks;
            global_handle_avg /= nRanks;

            printf("\n=== Setup Timing (across %d ranks) ===\n", nRanks);
            printf("ncclEpCreateGroup:   avg=%.2f ms, min=%.2f ms, max=%.2f ms\n", global_group_avg, global_group_min,
                   global_group_max);
            printf("Handle creation:     avg=%.2f ms, min=%.2f ms, max=%.2f ms\n", global_handle_avg, global_handle_min,
                   global_handle_max);
        }
    }

    // GPU memory usage (rank 0 snapshot; same device, identical layout across ranks).
    // Captured before group creation and right after the paired dispatch+combine.
    if (myRank == 0) {
        const double MB = 1024.0 * 1024.0;
        const size_t used_pre = gpu_mem_total - gpu_mem_free_pre;
        const size_t used_post = gpu_mem_total - gpu_mem_free_post;
        const long long delta = static_cast<long long>(used_post) - static_cast<long long>(used_pre);
        printf("\n=== GPU Memory (rank 0) ===\n");
        printf("Total device memory: %.2f MB\n", gpu_mem_total / MB);
        printf("Used pre-create:     %.2f MB\n", used_pre / MB);
        printf("Used post-combine:   %.2f MB\n", used_post / MB);
        printf("EP-induced delta:    %+.2f MB\n", delta / MB);
    }

    // ==================== Data Validation ====================
    if (validate_data) {
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

        // Run one more dispatch+combine with validation
        if (myRank == 0) {
            printf("\n=== Data Validation ===\n");
            fflush(stdout);
        }

        // Re-initialize validation data (benchmark may have modified it)
        initializeValidationData(
            alloc,
            dispatch_inputs,
            topk_weights,
            num_tokens,
            hidden,
            top_k,
            myRank,
            !is_ll_mode,
            dispatch_quantization,
            dispatch_input_dtype);

        // HT-EM count mode wires the caller's per-expert offsets/counts at Dispatch
        // (receiver-local, written post-build), so point dispatch_layout_info at the
        // validation tensors for this run. Restored after so cleanup frees the
        // setup-owned dispatch_layout_info tensors.
        ncclEpTensor_t* saved_dispatch_counters = dispatch_layout_info.expert_counters;
        ncclEpTensor_t* saved_dispatch_offsets = dispatch_layout_info.expert_offsets;
        if (need_layout_info) {
            dispatch_layout_info.expert_counters = recv_expert_counter_tensor;
            dispatch_layout_info.expert_offsets = meta_offsets_tensor;
        }

        // Run dispatch
        dispatch_fn();
        CUDACHECK(cudaStreamSynchronize(stream));
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

        if (need_layout_info) {
            dispatch_layout_info.expert_counters = saved_dispatch_counters;
            dispatch_layout_info.expert_offsets = saved_dispatch_offsets;
        }

        // Copy per-expert metadata from device to host for validation
        if (need_layout_info) {
            dispatch_meta_counts_host = new int64_t[num_local_experts];
            dispatch_meta_offsets_host = new int64_t[num_local_experts + 1];
            void* counts_ptr;
            void* offsets_ptr;
            counts_ptr = recv_expert_counter_tensor->data;
            offsets_ptr = meta_offsets_tensor->data;
            CUDACHECK(cudaMemcpy(
                dispatch_meta_counts_host,
                counts_ptr,
                num_local_experts * sizeof(int64_t),
                cudaMemcpyDeviceToHost));
            CUDACHECK(cudaMemcpy(
                dispatch_meta_offsets_host,
                offsets_ptr,
                (num_local_experts + 1) * sizeof(int64_t),
                cudaMemcpyDeviceToHost));
        }

        ValidationResult dispatch_valid = validateDispatchOutput(
            alloc,
            dispatch_outputs,
            dispatch_layout_info,
            is_ll_mode ? ll_recv_tokens_per_rank : max_tokens_per_rank,
            num_tokens_per_rank.data(),
            dispatch_hidden,
            top_k,
            num_experts,
            num_local_experts,
            myRank,
            nRanks,
            !is_ll_mode,
            layout == NCCL_EP_LAYOUT_EXPERT_MAJOR,
            expert_major_alignment,
            dispatch_quantization,
            dispatch_meta_counts_host,
            dispatch_meta_offsets_host,
            token_dtype);
        // The last offset is the padded recv total (clamped on drop).
        if (need_layout_info) {
            const int64_t expected_total = dispatch_meta_offsets_host[num_local_experts - 1] +
                                dispatch_meta_counts_host[num_local_experts - 1];
            if (dispatch_meta_offsets_host[num_local_experts] != expected_total) {
                char msg[160];
                snprintf(msg, sizeof(msg), "[Rank %d] expert_offsets total %lld != last offset + count %lld", myRank,
                         static_cast<long long>(dispatch_meta_offsets_host[num_local_experts]),
                         static_cast<long long>(expected_total));
                dispatch_valid.passed = false;
                dispatch_valid.errors++;
                dispatch_valid.message = msg;
            }
        }

        if (!dispatch_only) {
            // Stage the combine input, then apply per-rank weight sums for rank-major
            // (the kernel uses weight=1).
            {
                void* eo_data;
                void* output0_data;
                NCCLCHECK(epGetTensorData(alloc, combine_inputs.tokens, &eo_data));
                NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &output0_data));

                size_t token_eb = tokenElemBytes(token_dtype);
                if (!is_ll_mode) {
                    // HT: 2D [num_recv_tokens, hidden]
                    copy_ht_dispatch_tokens_to_combine();
                } else if (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
                    // LL expert-major: 3D [num_local_experts, max_tokens_per_expert, hidden]
                    size_t data_size = tensorElements(dispatch_outputs.tokens) * token_eb;
                    CUDACHECK(cudaMemcpy(eo_data, output0_data, data_size, cudaMemcpyDeviceToDevice));
                } else {
                    // LL rank-major: 3D [nRanks, max_tpr, hidden] — copy then apply
                    // per-rank weight sums before combine (kernel uses weight=1).
                    size_t data_size = tensorElements(dispatch_outputs.tokens) * token_eb;
                    CUDACHECK(cudaMemcpy(eo_data, output0_data, data_size, cudaMemcpyDeviceToDevice));
                    preReduceRankMajor(
                        alloc,
                        dispatch_outputs,
                        dispatch_layout_info,
                        combine_inputs,
                        top_k,
                        nRanks,
                        token_dtype);
                }
            }

            // Run combine
            combine_fn();
            CUDACHECK(cudaStreamSynchronize(stream));
            MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        } // if (!dispatch_only) — copy + combine

        // Validate combine output (skipped in dispatch-only mode)
        ValidationResult combine_valid = {true, 0, 0.0, "skipped (dispatch-only)"};
        if (!dispatch_only) {
            combine_valid = validateCombineOutput(
                alloc,
                combine_outputs,
                topk_weights,
                num_tokens,
                hidden,
                top_k,
                num_experts,
                myRank,
                nRanks,
                !is_ll_mode,
                topk_idx_host,
                layout == NCCL_EP_LAYOUT_EXPERT_MAJOR,
                token_dtype,
                combine_quantization);
        }

        // Emit the local discrepancy for any rank validation failure.
        if (!dispatch_valid.passed || (!dispatch_only && !combine_valid.passed)) {
            const std::string& detail = !dispatch_valid.passed ? dispatch_valid.message : combine_valid.message;
            fprintf(stderr,
                    "Rank %d validation failure: Dispatch=%s, Combine=%s, %s\n",
                    myRank,
                    dispatch_valid.passed ? "PASSED" : "FAILED",
                    dispatch_only || combine_valid.passed ? "PASSED" : "FAILED",
                    detail.c_str());
            fflush(stderr);
        }
        if (!dispatch_only && combine_valid.warning) {
            fprintf(stderr, "Rank %d validation warning: %s\n", myRank, combine_valid.message.c_str());
            fflush(stderr);
        }

        // Collect validation results across all ranks
        int local_dispatch_pass = dispatch_valid.passed ? 1 : 0;
        int local_combine_pass = combine_valid.passed ? 1 : 0;
        int global_dispatch_pass, global_combine_pass;

        MPICHECK(MPI_Allreduce(&local_dispatch_pass, &global_dispatch_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
        MPICHECK(MPI_Allreduce(&local_combine_pass, &global_combine_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
        validation_passed = validation_passed && global_dispatch_pass && (dispatch_only || global_combine_pass);

        if (myRank == 0) {
            if (dispatch_only) {
                printf("\nGlobal validation: Dispatch=%s\n", global_dispatch_pass ? "PASSED" : "FAILED");
            } else {
                printf("\nGlobal validation: Dispatch=%s, Combine=%s\n",
                       global_dispatch_pass ? "PASSED" : "FAILED", global_combine_pass ? "PASSED" : "FAILED");
            }
            fflush(stdout);
        }
    }

    // ==================== Backward Pass Benchmark (HT only) ====================
    // Times the HT backward dispatch/combine. Backward dispatch reuses the routing
    // state cached by the forward pass and drops the routing-weight/index tensors;
    // backward combine consumes per-recv-token topk_weights and writes their
    // gradients into the pre-allocated combine_outputs.topk_weights.
    if (run_backward) {
        if (algorithm != NCCL_EP_ALGO_HIGH_THROUGHPUT) {
            if (myRank == 0) {
                printf("\n[backward] --backward is HT-only; skipping (algorithm is not high-throughput).\n");
                fflush(stdout);
            }
        } else {
            // Backward combine input: per-recv-slot routing weights. Consumed
            // locally by the combine kernel (not transported), zero-initialized.
            // Shape follows the dispatch recv-weights layout: EM = 1D
            // [num_recv_tokens]; FLAT = 2D [num_recv_tokens, top_k].
            const bool em_layout = (layout == NCCL_EP_LAYOUT_EXPERT_MAJOR);
            const size_t bwd_tw_elems =
                static_cast<size_t>(num_recv_tokens) * (em_layout ? 1u : top_k);
            ncclEpTensor_t* bwd_combine_in_topk_weights = nullptr;
            if (em_layout) {
                NCCLCHECK(epMakeTensor(
                    &bwd_combine_in_topk_weights, 1, ncclFloat32, num_recv_tokens, 1, 1, 1, 1, nullptr));
            } else {
                NCCLCHECK(epMakeTensor(
                    &bwd_combine_in_topk_weights, 2, ncclFloat32, num_recv_tokens, top_k, 1, 1, 1, nullptr));
            }
            {
                void* p = nullptr;
                NCCLCHECK(epGetTensorData(alloc, bwd_combine_in_topk_weights, &p));
                CUDACHECK(cudaMemset(p, 0, bwd_tw_elems * sizeof(float)));
            }

            // Rewire the forward tensors/config for the backward contract; restored to
            // forward wiring below so the cleanup path (and any later mask test) are unaffected.
            apply_pass_wiring(NCCL_EP_BWD_PASS, bwd_combine_in_topk_weights);

            if (myRank == 0) {
                printf("\n================= BACKWARD PASS (High Throughput) =================\n");
                fflush(stdout);
            }

            MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
            KernelTimer ktimer_bwd;
            // No update_fn here: backward reuses the forward pass's routing state as-is.
            PairedBenchResult bwd_result = run_paired_pass(ktimer_bwd, [] {});
            validate_dispatch_signal("backward");

            // Backward moves the same token rows as forward but swaps which leg carries the
            // routing weights, so its byte totals are recomputed for this direction rather than
            // reusing the forward ones.
            const HighThroughputBytes bwd_bytes = calculateHighThroughputBytes(
                topk_idx_host,
                num_tokens,
                num_tokens_per_rank.data(),
                top_k,
                num_experts,
                hidden,
                myRank,
                nRanks,
                dispatch_quantization,
                ncclTeamLsa(comm).nRanks,
                token_dtype,
                scales_forward_token_dtype,
                dispatch_config.pass_direction,
                ignore_local_traffic);
            HtByteTotals bwd_dispatch_totals = {};
            HtByteTotals bwd_combine_totals = {};
            htReduceLegs(bwd_bytes, &bwd_dispatch_totals, &bwd_combine_totals);
            printHighThroughputResults(
                myRank,
                nRanks,
                bwd_result.dispatch,
                bwd_result.combine,
                bwd_result.total,
                ktimer_bwd,
                bwd_bytes,
                bwd_dispatch_totals,
                bwd_combine_totals,
                dispatch_quantization,
                combine_quantization,
                dispatch_only);

            // ===== Backward correctness validation (round-trip) =====
            // grad_tokens must equal the unweighted per-token sum of its dispatched copies, and
            // grad_topk_weights must round-trip the original weights (forward dispatch delivers
            // recv weights at their source top-k slot; backward combine scatters them back).
            if (validate_data && !dispatch_only) {
                if (myRank == 0) {
                    printf("\n=== Backward Data Validation ===\n");
                    fflush(stdout);
                }
                // (a) Forward dispatch to (re)deliver recv_topk_weights into dispatch_outputs.topk_weights.
                apply_pass_wiring(NCCL_EP_FWD_PASS, nullptr);
                initializeValidationData(alloc, dispatch_inputs, topk_weights, num_tokens, hidden, top_k, myRank,
                                         !is_ll_mode, dispatch_quantization, dispatch_input_dtype);
                dispatch_fn();
                CUDACHECK(cudaStreamSynchronize(stream));
                // Feed forward-delivered recv weights as the backward-combine input weights.
                {
                    void* src_w;
                    void* dst_w;
                    NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.topk_weights, &src_w));
                    NCCLCHECK(epGetTensorData(alloc, bwd_combine_in_topk_weights, &dst_w));
                    CUDACHECK(cudaMemcpy(dst_w, src_w, bwd_tw_elems * sizeof(float), cudaMemcpyDeviceToDevice));
                }
                // (b) Backward dispatch: repopulate the expert token rows (weights off) and
                //     rewire combine to consume the recv weights for the grad scatter.
                apply_pass_wiring(NCCL_EP_BWD_PASS, bwd_combine_in_topk_weights);
                dispatch_fn();
                CUDACHECK(cudaStreamSynchronize(stream));
                copy_ht_dispatch_tokens_to_combine();
                // (c) Backward combine: reduces grad_tokens and scatters grad_topk_weights.
                {
                    void* gw;
                    NCCLCHECK(epGetTensorData(alloc, combine_outputs.topk_weights, &gw));
                    CUDACHECK(cudaMemset(gw, 0, static_cast<size_t>(num_tokens) * top_k * sizeof(float)));
                }
                combine_fn();
                CUDACHECK(cudaStreamSynchronize(stream));
                MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

                // Backward reduces gradients through the same per-source-rank grouping as
                // forward, so the recipe applies here too and the reference has to predict it.
                ValidationResult bwd_tok = validateCombineOutputHT(
                    alloc, combine_outputs, num_tokens, hidden, num_experts, top_k, myRank, nRanks, topk_idx_host,
                    em_layout, token_dtype,
                    /*is_mxfp8=*/combine_quantization == NCCL_EP_COMB_QUANT_MXFP8);
                ValidationResult bwd_w = validateBackwardCombineWeightsHT(
                    alloc, combine_outputs, topk_weights, num_tokens, top_k, topk_idx_host, num_experts);

                if (myRank == 0) {
                    printf("Backward dispatch validation: PASSED (token transport = forward)\n");
                    printf("Backward combine tokens:  %s (calc_diff=%.6e)\n",
                           bwd_tok.passed ? "PASSED" : "FAILED", bwd_tok.max_diff);
                    printf("Backward combine weights: %s (calc_diff=%.6e)%s\n", bwd_w.passed ? "PASSED" : "FAILED",
                           bwd_w.max_diff, bwd_w.passed ? "" : (" " + bwd_w.message).c_str());
                    fflush(stdout);
                }
                int local_bwd_pass = (bwd_tok.passed && bwd_w.passed) ? 1 : 0;
                int global_bwd_pass;
                MPICHECK(MPI_Allreduce(&local_bwd_pass, &global_bwd_pass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
                validation_passed = validation_passed && global_bwd_pass;
                if (myRank == 0) {
                    printf("\nGlobal backward validation: %s\n", global_bwd_pass ? "PASSED" : "FAILED");
                    fflush(stdout);
                }
            }

            // Restore forward wiring.
            apply_pass_wiring(NCCL_EP_FWD_PASS, nullptr);

            epFreeTensor(&bwd_combine_in_topk_weights);
        }
    }

    // UpdateHandle CUPTI micro-bench. Must run after the main bench (isolation desyncs
    // the cross-GPU notify protocol and hangs Dispatch) and after any backward pass
    // above -- these UpdateHandle-only calls don't rebuild count mode's dispatch-time
    // s2d, so a later backward run would desync.
    {
        const int update_warmup = actual_warmup;
        const int update_iters = actual_iters;
        for (int i = 0; i < update_warmup; ++i) {
            update_fn();
        }
        CUDACHECK(cudaStreamSynchronize(stream));
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        KernelTimer ktimer_update;
        ktimer_update.start();
        for (int i = 0; i < update_iters; ++i) {
            update_fn();
        }
        CUDACHECK(cudaStreamSynchronize(stream));
        ktimer_update.stop();
        if (myRank == 0 && algorithm == NCCL_EP_ALGO_HIGH_THROUGHPUT && ktimer_update.is_valid()) {
            printf("\n--- UpdateHandle timing ---\n");
            printf("Update:      kernel=%.2f us\n", ktimer_update.sum_per_launch_us());
            printf("Update:      scan_flat=%.2f us\n", ktimer_update.get_avg_us("scan_flat"));
            printf("\n");
        }
    }

    // Destroy HT per-expert metadata local tensors and free host copies
    if (need_layout_info || need_layout_info_before_dispatch) {
        epFreeTensor(&meta_offsets_tensor);
    }
    delete[] dispatch_meta_counts_host;
    delete[] dispatch_meta_offsets_host;

    // ==================== Active-Mask Test ====================
    // Simulates rank failures during dispatch/combine and verifies that the
    // kernel's timeout mechanism correctly masks failed ranks.
    if (mask_test) {
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        if (myRank == 0) {
            printf("\n=== Active-Mask Test ===\n");
            fflush(stdout);
        }

        // Ranks designated to fail at each phase
        const int dispatch_fail_rank = 1;
        const int combine_fail_rank = 3;

        // Re-initialize validation data
        initializeValidationData(alloc, dispatch_inputs, topk_weights, num_tokens, hidden, top_k, myRank,
                                 !is_ll_mode, dispatch_quantization, dispatch_input_dtype);

        // --- Phase 1: Dispatch with rank 1 failing ---
        if (myRank == dispatch_fail_rank) {
            printf("Rank %d: simulating failure (skipping dispatch)\n", myRank);
            fflush(stdout);
        } else {
            dispatch_fn();
            CUDACHECK(cudaStreamSynchronize(stream));
        }

        // Surviving ranks wait; failed rank also reaches barrier via MPI
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

        // Poll async error first (lightweight, no GPU sync), then query mask for details
        if (myRank != dispatch_fail_rank) {
            int async_err = 0;
            NCCLCHECK(ncclEpGetAsyncError(ep_group, &async_err));
            printf(
                "Rank %d: async error after dispatch: %d (%s)\n",
                myRank,
                async_err,
                async_err ? "PASSED" : "FAILED");
            fflush(stdout);

            // Error detected -- query mask to find which ranks failed
            int* mask_status_d;
            CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&mask_status_d), nRanks * sizeof(int)));
            NCCLCHECK(ncclEpMaskQuery(ep_group, mask_status_d, stream));
            CUDACHECK(cudaStreamSynchronize(stream));

            int* mask_status_h = new int[nRanks];
            CUDACHECK(cudaMemcpy(mask_status_h, mask_status_d, nRanks * sizeof(int), cudaMemcpyDeviceToHost));

            printf("Rank %d: mask after dispatch = [", myRank);
            for (int r = 0; r < nRanks; r++) printf("%d%s", mask_status_h[r], r < nRanks - 1 ? "," : "");
            printf("]\n");

            // 0 = masked/failed, 1 = active
            bool dispatch_mask_ok = (mask_status_h[dispatch_fail_rank] == 0);
            printf("Rank %d: dispatch mask check: %s (rank %d mask=%d)\n", myRank,
                   dispatch_mask_ok ? "PASSED" : "FAILED", dispatch_fail_rank, mask_status_h[dispatch_fail_rank]);
            fflush(stdout);

            delete[] mask_status_h;
            CUDACHECK(cudaFree(mask_status_d));
        }

        // Dispatch-only recipes have no combine contract (and their FP8 output
        // cannot be copied as a BF16 combine input).
        if (!dispatch_only) {
            // --- Phase 2: Combine with rank 3 failing ---
            // Copy dispatch output to combine input (passthrough)
            if (myRank != dispatch_fail_rank && myRank != combine_fail_rank) {
                void* eo_data;
                void* output0_data;
                NCCLCHECK(epGetTensorData(alloc, combine_inputs.tokens, &eo_data));
                NCCLCHECK(epGetTensorData(alloc, dispatch_outputs.tokens, &output0_data));
                size_t data_size = tensorElements(dispatch_outputs.tokens) * tokenElemBytes(token_dtype);
                CUDACHECK(cudaMemcpy(eo_data, output0_data, data_size, cudaMemcpyDeviceToDevice));
            }

            if (myRank == dispatch_fail_rank || myRank == combine_fail_rank) {
                printf("Rank %d: simulating failure (skipping combine)\n", myRank);
                fflush(stdout);
            } else {
                combine_fn();
                CUDACHECK(cudaStreamSynchronize(stream));
            }

            MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

            // Poll async error first, then query mask for details
            if (myRank != dispatch_fail_rank && myRank != combine_fail_rank) {
                int async_err = 0;
                NCCLCHECK(ncclEpGetAsyncError(ep_group, &async_err));
                printf("Rank %d: async error after combine: %d (%s)\n", myRank, async_err, async_err ? "PASSED" : "FAILED");
                fflush(stdout);

                // Error detected -- query mask to find which ranks failed
                int* mask_status_d;
                CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&mask_status_d), nRanks * sizeof(int)));
                NCCLCHECK(ncclEpMaskQuery(ep_group, mask_status_d, stream));
                CUDACHECK(cudaStreamSynchronize(stream));

                int* mask_status_h = new int[nRanks];
                CUDACHECK(cudaMemcpy(mask_status_h, mask_status_d, nRanks * sizeof(int), cudaMemcpyDeviceToHost));

                printf("Rank %d: mask after combine = [", myRank);
                for (int r = 0; r < nRanks; r++) {
                    printf("%d%s", mask_status_h[r], r < nRanks - 1 ? "," : "");
                }
                printf("]\n");

                // 0 = masked/failed, 1 = active
                bool combine_mask_ok = (mask_status_h[dispatch_fail_rank] == 0) && (mask_status_h[combine_fail_rank] == 0);
                printf("Rank %d: combine mask check: %s (rank %d=%d, rank %d=%d)\n", myRank,
                       combine_mask_ok ? "PASSED" : "FAILED", dispatch_fail_rank, mask_status_h[dispatch_fail_rank],
                       combine_fail_rank, mask_status_h[combine_fail_rank]);
                fflush(stdout);

                delete[] mask_status_h;
                CUDACHECK(cudaFree(mask_status_d));
            }

        } // !dispatch_only

        // --- Phase 3: Clean mask buffer and verify ---
        if (myRank != dispatch_fail_rank && (dispatch_only || myRank != combine_fail_rank)) {
            NCCLCHECK(ncclEpMaskClean(ep_group, stream));
            NCCLCHECK(ncclEpErrorClear(ep_group));
            CUDACHECK(cudaStreamSynchronize(stream));

            int* mask_status_d;
            CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&mask_status_d), nRanks * sizeof(int)));
            NCCLCHECK(ncclEpMaskQuery(ep_group, mask_status_d, stream));
            CUDACHECK(cudaStreamSynchronize(stream));

            int* mask_status_h = new int[nRanks];
            CUDACHECK(cudaMemcpy(mask_status_h, mask_status_d, nRanks * sizeof(int), cudaMemcpyDeviceToHost));

            // After clean, all ranks should be active (1)
            bool clean_ok = true;
            for (int r = 0; r < nRanks; r++) {
                if (mask_status_h[r] != 1) {
                    clean_ok = false;
                    break;
                }
            }
            printf("Rank %d: mask clean check: %s\n", myRank, clean_ok ? "PASSED" : "FAILED");

            // Verify async error flag is cleared after ncclEpErrorClear
            int async_err = 0;
            NCCLCHECK(ncclEpGetAsyncError(ep_group, &async_err));
            printf("Rank %d: async error after clean: %d (%s)\n", myRank, async_err,
                   async_err == 0 ? "PASSED" : "FAILED");
            fflush(stdout);

            delete[] mask_status_h;
            CUDACHECK(cudaFree(mask_status_d));
        }

        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        if (myRank == 0) {
            printf("=== Active-Mask Test Complete ===\n");
            fflush(stdout);
        }
    }

    if (dispatch_signal_active) {
        dispatch_outputs.dispatch_signal = nullptr;
        epFreeTensor(&sig_bench.sig.signal);
    }
    if (combine_signal) {
        combine_inputs.combine_signal = nullptr;
        epFreeTensor(&combine_sig.signal);
    }

    NCCLCHECK(ncclEpHandleDestroy(ep_handle));

    if (handle_mem_tensor != nullptr) epFreeTensor(&handle_mem_tensor);

    // Cleanup recv counters if allocated (must be before group destroy). Allocated on the
    // dynamic-token path and the count-mode-before-dispatch path, so free whenever non-null.
    if (recv_expert_counter_tensor != nullptr) {
        epFreeTensor(&recv_expert_counter_tensor);
    }
    if (recv_total_counter_tensor != nullptr) {
        epFreeTensor(&recv_total_counter_tensor);
    }

    NCCLCHECK(ncclEpGroupDestroy(ep_group));

    cleanupBenchmarkTensors(
        alloc,
        dispatch_inputs,
        dispatch_outputs,
        dispatch_layout_info,
        combine_inputs,
        combine_outputs,
        topk_weights,
        topk_idx,
        is_ll_mode);
    delete[] topk_idx_host;

    ncclCommDestroy(comm);

    CUDACHECK(cudaStreamDestroy(stream));

    MPICHECK(MPI_Finalize());
    cudaDeviceReset();

    return validation_passed ? 0 : 2;
}
