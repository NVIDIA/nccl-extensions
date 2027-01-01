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
#include <type_traits>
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
    // Inputs to nccl_ep_cft_init: the Lamport header area (ll_lsa_cft_lamport_hdr_area_fits) of a zero-copy
    // group holds lamport_hdr_rows rows of lamport_hdr_row_bytes per source rank and parity; 0 rows: no area.
    // Both come from values every rank shares (the threshold, capacity, top-k, rank count and SM budget).
    size_t lamport_hdr_rows = 0;
    size_t lamport_hdr_row_bytes = 0;
    // The area: its offset in each parity of the receive buffer and the bytes per source rank (0: none).
    uint64_t lamport_hdr_off = 0;
    size_t lamport_hdr_stride = 0;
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

// peer_le_dev and peer_le_host hold NCCL's endpoint IDs as uint32_t, the type the kernels read.
// Checked only in a CFT build, the only one that uses the IDs.
#if NCCL_EP_CFT_BUILD
static_assert(std::is_same<ncclCftLeId, uint32_t>::value, "NCCL's endpoint ID type is not uint32_t");
#endif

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
// The verdict has two parts, and both are required on every rank:
//  - NCCL's own verdict for the communicator (ncclCommProperties cftSupport and
//    cftCountedSupport). NCCL creates and binds the endpoints, so CFT cannot
//    work where NCCL declines it. NCCL reports one value for the whole
//    communicator, the same on every rank, and does not say which rank or
//    which requirement failed.
//  - This rank's own facts. They cover what NCCL does not check (the build
//    toolkit of this library, the CUDA runtime, the compute capability, the JIT
//    compiler, fabric handles, the driver entry points and the limits of a
//    counted endpoint) and repeat the device queries behind NCCL's verdict (the
//    driver version and the unicast and counted-operation attributes), so that
//    the message names the failing rank and requirement.
// Multicast support is reported and not required.

// What one rank reports. Fixed-width, trivially copyable: it is allgathered as
// part of the NCCL_EP_LL_CFT vote. -1 in an attribute field means "not reported
// by this driver" (cuDeviceGetAttribute failed).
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
    int32_t le_multicast_supported = -1;   // attribute 154 (reported only)
    int32_t le_counted_ops_supported = -1; // attribute 155 (required when reported)
    int32_t fabric_handle_supported = -1;  // CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED (required)
    int32_t limits_cu_result = 0;          // CUresult of cuLogicalEndpointGetLimits
    uint64_t bind_alignment = 0;           // from GetLimits for a counted unicast endpoint (required to be nonzero)
    uint64_t max_size = 0;                 // from GetLimits for a counted unicast endpoint (reported only)
    // JIT nvcc version in CUDA_VERSION format (13040 = 13.4); 0 = unavailable.
    int32_t jit_nvcc_version = 0;
    // NCCL's verdict for the communicator, from ncclCommQueryProperties: 1 or 0,
    // or -1 when it was not queried (no communicator, the query failed, or NCCL
    // headers without these properties at compile time).
    int32_t nccl_cft_supported = -1;            // cftSupport (required)
    int32_t nccl_cft_counted_supported = -1;    // cftCountedSupport (required)
    int32_t nccl_cft_multicast_supported = -1;  // cftMulticastSupport (reported only)
    int32_t nccl_query_result = 0;              // ncclResult_t of ncclCommQueryProperties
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
    NCCL_EP_CFT_FAIL_NCCL = 1u << 10,          // NCCL reports no CFT support for the communicator, or was not queried
    NCCL_EP_CFT_FAIL_NCCL_COUNTED = 1u << 11,  // NCCL reports no counted CFT support for the communicator
};

struct ncclEpCftPlatformVerdict {
    uint32_t failed = 0;        // OR of ncclEpCftPlatformFail; 0 = supported
    int32_t support_level = 0;  // extension analogue of NCCL's gpuCftSupport: min(toolkit, driver) or 0
};

// Requires cudaSetDevice to have initialized the driver, as in ncclEpCreateGroup.
// comm is the communicator the group is created on. Its properties are read
// locally; this is not a collective. NCCL is not queried with a null comm, or
// when the library was compiled against NCCL headers that do not declare
// counted CFT windows (NCCL 2.31.x); judge then rejects the facts.
void nccl_ep_cft_platform_query(ncclComm_t comm, int cuda_device_id, ncclEpCftPlatformFacts* facts);

// The same query for a caller that has read the communicator properties already:
// props_result is what ncclCommQueryProperties returned for props. Group creation
// uses this form so that it reads the properties once. A null props means no communicator.
void nccl_ep_cft_platform_query(
    const ncclCommProperties_t* props, ncclResult_t props_result, int cuda_device_id, ncclEpCftPlatformFacts* facts);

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
// return slots for that many top-k entries, arrival counters and completion
// slots. Entry credits use the second cache line of each 256-byte completion
// slot; no kernel reads the first line, the completion markers or the epoch.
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
