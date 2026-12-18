/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#ifndef NCCL_EP_CFT_H_
#define NCCL_EP_CFT_H_

// LL CFT sends dispatch payloads through NCCL's CFT endpoints and tracks
// arrival with hardware byte counters. Token counts still use recvCntBuf.
// NCCL owns the endpoints: it creates one counted endpoint per rank for the
// communicator and binds every window registered with NCCL_WIN_CFT_COUNTED
// into it. NCCL EP registers its receive buffer as such a window, and a
// zero-copy dispatch addresses the caller's output windows in the same
// endpoint, so any registered window can be the output of any dispatch.
// Setup is collective: any rank's failure fails group creation on every rank.
// The two parity buffers use 2 * nRanks hardware counters per GPU; per-expert
// progress is tracked separately in cumul_byte_expect_dev.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

// LL CFT needs both CUDA 13.3+ and an NCCL whose headers declare counted CFT
// windows (NCCL_WIN_CFT_COUNTED, NCCL 2.32 or newer). Without either, the build
// still succeeds, NCCL_EP_LL_CFT is rejected at group creation ("built without
// CFT support"), and the store path is unaffected.
#if CUDA_VERSION >= 13030 && defined(NCCL_WIN_CFT_COUNTED)
#define NCCL_EP_CFT_BUILD 1
#else
#define NCCL_EP_CFT_BUILD 0
#endif

// Per-group LL CFT state, embedded in ncclEpGroup as ll_cft_buffers.
struct ncclEpLlCftBuffers {
    // Set on every rank only after collective setup succeeds.
    bool initialized = false;
    void* recv_base = nullptr;              // receive buffer from ncclMemAlloc (this rank owns/consumes)
    size_t recv_buffer_size = 0;
    // The receive buffer is an NCCL window registered with NCCL_WIN_CFT_COUNTED,
    // which makes NCCL bind it into this rank's counted endpoint.
    ncclComm_t comm = nullptr;
    ncclWindow_t recv_win{};
    bool recv_win_registered = false;
    // A failed deregistration can consume the handle. Never retry it.
    ncclResult_t recv_dereg_result = ncclSuccess;
    // Host device communicator created with cftCaps = NCCL_CFT. Creating it
    // after the receive window exists makes NCCL create its counted endpoints.
    ncclDevComm_t* cft_dev_comm = nullptr;
    // Offset of recv_base in the counted endpoint; the same on every rank.
    uint64_t le_base_off = 0;
    // NCCL's counted endpoint ID of every rank [nRanks], on the device for the
    // kernels and on the host to check output windows.
    uint32_t* peer_le_dev = nullptr;
    std::vector<uint32_t> peer_le_host;
    // Offset of the 256B-aligned per-source byte counters after each parity's data.
    uint64_t byte_cntr_base_off = 0;
    // Counted combine storage shares NCCL's receive window and endpoints.
    uint64_t combine_data_base_off = 0;
    uint64_t combine_byte_cntr_base_off = 0;
    size_t combine_slot_capacity = 0;
    uint64_t* combine_cumul_byte_expect_dev = nullptr;
    size_t combine_cumul_slots_per_parity = 0;
    uint64_t combine_completion_marker_off = 0;
    uint64_t combine_completion_counter_off = 0;
    uint64_t* combine_completion_epoch_dev = nullptr;
    // Bytes between the two copies of the data region and hardware counters.
    // The host keeps no parity: a dispatch or combine kernel uses the copy of
    // its LL epoch bank (epoch & 1), which it reads on the device. Every rank
    // reads the same epoch for the same operation, and a captured operation
    // reads it again in each replay. The host passes copy 0 and this stride.
    uint64_t parity_stride = 0;
    // Per-source capacity: max_dispatch_tokens_per_rank * slot_stride_bound.
    size_t src_rank_region_bytes = 0;
    // Maximum header + payload stride, checked by ncclEpDispatch.
    size_t slot_stride_bound = 0;
    // Targets [2][nRanks * numLocalExperts], one per receiver warp group to avoid
    // concurrent updates. Each parity's hardware counters accumulate across dispatches.
    // The kernels find copy 1 behind copy 0, here and in the combine targets [2][nRanks].
    uint64_t* cumul_byte_expect_dev = nullptr;
    size_t cumul_slots_per_parity = 0;      // nRanks * numLocalExperts
    // Device state [nRanks][2] (live row count, tail-fill request bits) of the compact counted
    // dispatch kernel, independent of handles. It requests the -1 fill of the unused rows of a
    // source's region in the top-k expert ID output, from the source's token count up to the
    // capacity. The same words also request recording of the live rows of a wide source
    // (device/ll/ll_cft_common.cuh).
    uint64_t* unused_topk_rows_fill_dev = nullptr;

    // Zero-copy output: the caller's token and scale windows are NCCL windows
    // registered with NCCL_WIN_CFT_COUNTED, so NCCL has already bound them into
    // the same endpoints. Each dispatch looks up where its outputs start.
    bool zc_active = false;          // the group dispatches with zero copy
    uint64_t zc_data_off = 0;        // endpoint offset of token output row zero (current dispatch)
    uint64_t zc_scale_data_off = 0;  // endpoint offset of scale output row zero (current dispatch)
};

// Defined in nccl_ep.cc.
void ncclAllGatherHost(
    void* host_buffer, size_t element_size, int rank, int nRanks, ncclComm_t comm, cudaStream_t stream);

// Defined in nccl_ep.cc. Allocate the host buffer locally before collective
// creation of the device communicator that requests NCCL's CFT endpoints.
ncclResult_t ncclEpCftDevCommAlloc(ncclComm_t comm, ncclDevComm_t** dev_comm, size_t* bytes);
ncclResult_t ncclEpCftDevCommCreate(ncclComm_t comm, ncclDevComm_t* dev_comm, size_t bytes);
ncclResult_t ncclEpCftDevCommDestroy(ncclComm_t comm, ncclDevComm_t* dev_comm);

// Platform validation runs before endpoint setup when NCCL_EP_LL_CFT is enabled.
// Query records each rank's capabilities; judge evaluates them without GPU calls.
// Group creation allgathers the facts and floors so every rank reaches the same
// verdict and reports the same failures.
//
// CFT requires unicast endpoints, counted operations and fabric handles, plus
// compatible build, runtime, driver, GPU and JIT compiler versions. Multicast
// support is reported for comparison with NCCL's ncclGpuCftSupport probe but
// is not required by this extension.

// What one rank's device reports. Fixed-width, trivially copyable: it is
// allgathered as part of the NCCL_EP_LL_CFT vote. -1 in an attribute field
// means "not reported by this driver" (cuDeviceGetAttribute failed).
struct ncclEpCftPlatformFacts {
    int32_t cuda_device_id = -1;
    int32_t toolkit_version = 0;           // CUDA_VERSION the library was compiled with
    uint8_t built_with_cft = 0;            // NCCL_EP_CFT_BUILD at compile time
    uint8_t query_ok = 0;                  // cuDeviceGet succeeded
    uint8_t limits_ok = 0;                 // cuLogicalEndpointGetLimits(UNICAST|FABRIC|COUNTED_OPS) succeeded
    uint8_t driver_api_available = 0;      // all required logical endpoint entry points resolved
    int32_t query_cu_result = 0;           // CUresult of cuDeviceGet
    int32_t runtime_version = 0;           // cudaRuntimeGetVersion
    int32_t driver_version = 0;            // cuDriverGetVersion (driver API level, e.g. 13030)
    int32_t cc_major = 0;
    int32_t cc_minor = 0;
    int32_t le_unicast_supported = -1;     // attribute 153 (required)
    int32_t le_multicast_supported = -1;   // attribute 154 (reported only; NCCL requires it)
    int32_t le_counted_ops_supported = -1; // attribute 155 (required when reported)
    int32_t fabric_handle_supported = -1;  // CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED (required)
    int32_t limits_cu_result = 0;          // CUresult of cuLogicalEndpointGetLimits
    uint64_t bind_alignment = 0;           // from GetLimits; nccl_ep_cft_init cannot size the buffer when 0
    uint64_t max_size = 0;                 // from GetLimits; 0 is read as "no advertised cap" (as in init)
    // JIT nvcc version in CUDA_VERSION format (13040 = 13.4); 0 = unavailable.
    int32_t jit_nvcc_version = 0;
    int32_t reserved2_ = 0;
};

// Minimum versions and capabilities, allgathered with each rank's facts.
// Defaults require Blackwell, CUDA 13.3 and driver API level 13030.
struct ncclEpCftPlatformFloors {
    int32_t min_toolkit = 13030;
    int32_t min_runtime = 13030;
    int32_t min_driver = 13030;    // May be raised by NCCL_EP_LL_CFT_DEBUG_MIN_DRIVER.
    int32_t min_cc_major = 10;
    int32_t min_jit_nvcc = 13030;
};

// One bit per requirement, in the order the message lists them.
enum ncclEpCftPlatformFail : uint32_t {
    NCCL_EP_CFT_FAIL_TOOLKIT = 1u << 0,        // built without CFT support / toolkit too old
    NCCL_EP_CFT_FAIL_RUNTIME = 1u << 1,        // CUDA runtime too old
    NCCL_EP_CFT_FAIL_DRIVER = 1u << 2,         // driver too old
    NCCL_EP_CFT_FAIL_CC = 1u << 3,             // compute capability below Blackwell
    NCCL_EP_CFT_FAIL_LE_UNICAST = 1u << 4,     // unicast logical endpoints not supported
    NCCL_EP_CFT_FAIL_COUNTED_OPS = 1u << 5,    // counted ops: GetLimits failed, zero bind alignment, or attribute 155 = 0
    NCCL_EP_CFT_FAIL_FABRIC_HANDLE = 1u << 6,  // fabric memory handles not supported
    NCCL_EP_CFT_FAIL_QUERY = 1u << 7,          // the device could not be queried at all
    NCCL_EP_CFT_FAIL_JIT_NVCC = 1u << 8,       // the JIT's nvcc is older than the floor or unavailable
    NCCL_EP_CFT_FAIL_DRIVER_API = 1u << 9,     // a required logical endpoint entry point is unavailable
};

struct ncclEpCftPlatformVerdict {
    uint32_t failed = 0;               // OR of ncclEpCftPlatformFail; 0 = supported
    int32_t support_level = 0;         // extension analogue of NCCL's gpuCftSupport: min(toolkit, driver) or 0
    int32_t nccl_gpu_cft_support = 0;  // what NCCL's ncclGpuCftSupport would compute for this device
};

// Requires cudaSetDevice to have initialized the driver, as in ncclEpCreateGroup.
void nccl_ep_cft_platform_query(int cuda_device_id, ncclEpCftPlatformFacts* facts);

// Pure: identical inputs produce the same verdict on every rank.
ncclEpCftPlatformVerdict nccl_ep_cft_platform_judge(
    const ncclEpCftPlatformFacts& facts, const ncclEpCftPlatformFloors& floors);

// Semicolon-separated failure reasons; empty when supported.
std::string nccl_ep_cft_platform_reasons(
    const ncclEpCftPlatformFacts& facts,
    const ncclEpCftPlatformVerdict& verdict,
    const ncclEpCftPlatformFloors& floors);

// One-line platform summary for NCCL_EP_DEBUG diagnostics.
std::string nccl_ep_cft_platform_summary(
    const ncclEpCftPlatformFacts& facts, const ncclEpCftPlatformVerdict& verdict);

// Register the receive buffer with NCCL, make NCCL create its counted
// endpoints, then agree collectively on setup success.
// On failure, all ranks release their resources and return ncclInvalidUsage.
// max_combine_topk == 0 preserves dispatch-only allocation; otherwise reserve
// return slots for that many top-k entries, arrival counters and reader completion.
ncclResult_t nccl_ep_cft_init(
    ncclEpLlCftBuffers* lb,
    ncclComm_t comm,
    int rank,
    int nRanks,
    int cuda_device_id,
    int num_local_experts,
    int num_topk,
    size_t max_dispatch_tokens_per_rank,
    size_t max_token_bytes,
    bool zero_copy,
    int max_combine_topk,
    const char* env_var_name,
    bool verbose,
    cudaStream_t stream);

// Endpoint offset of byte `win_offset` of a caller's window, valid for every
// destination rank. Local and cheap; safe during CUDA graph capture. Fails with
// ncclInvalidUsage and a reason unless the window belongs to the group's
// communicator, was registered with NCCL_WIN_CFT_COUNTED, and covers all rows.
ncclResult_t nccl_ep_cft_window_offset(
    const ncclEpLlCftBuffers* lb,
    int rank,
    int nRanks,
    ncclWindow_t window,
    size_t win_offset,
    size_t rows,
    size_t row_bytes,
    uint64_t* le_offset,
    const char** reason);

// Release all acquired resources, including those from partial setup.
ncclResult_t nccl_ep_cft_destroy(ncclEpLlCftBuffers* lb, int cuda_device_id);

#endif  // NCCL_EP_CFT_H_
