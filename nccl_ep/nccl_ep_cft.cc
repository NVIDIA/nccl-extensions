/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include "nccl_ep_cft.h"

#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include "common.hpp"
#include "device/jit/nvcc_compiler.hpp"
#include "device/lamport.cuh"
#include "device/ll/ll_cft_common.cuh"

#if NCCL_EP_CFT_BUILD
namespace {

template <typename Fn>
bool load_cft_function(const char* symbol, Fn& function) {
    void* address = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    const cudaError_t result = cudaGetDriverEntryPointByVersion(
        symbol, &address, 13030, cudaEnableDefault, &status);
    if (result != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (status != cudaDriverEntryPointSuccess || address == nullptr) return false;
    function = reinterpret_cast<Fn>(address);
    return true;
}

// The logical endpoint entry points of the driver, looked up at run time: a
// newer build toolkit must not make them mandatory at library load.
// This library calls only cuLogicalEndpointGetLimits, for the platform check.
// NCCL calls the others to create, exchange and bind the endpoints. It looks
// them up the same way, does not check that the lookups succeeded and has no
// query for it, so the platform check requires all of them to resolve.
struct CftDriverApi {
    PFN_cuLogicalEndpointGetLimits_v13030 cuLogicalEndpointGetLimits = nullptr;
    bool available = false;

    CftDriverApi() {
        static const char* const kCalledByNccl[] = {
            "cuLogicalEndpointIdReserve", "cuLogicalEndpointIdRelease", "cuLogicalEndpointCreate",
            "cuLogicalEndpointDestroy",   "cuLogicalEndpointQuery",     "cuLogicalEndpointExport",
            "cuLogicalEndpointImport",    "cuLogicalEndpointBindAddr",  "cuLogicalEndpointUnbind",
        };
        available = load_cft_function("cuLogicalEndpointGetLimits", cuLogicalEndpointGetLimits);
        for (const char* symbol : kCalledByNccl) {
            void* entry_point = nullptr;
            available = available && load_cft_function(symbol, entry_point);
        }
    }
};

const CftDriverApi& cft_driver_api() {
    static const CftDriverApi api;
    return api;
}

}  // namespace
#endif

// Release acquired resources in reverse setup order, including partial setup.
// NCCL keeps its endpoints for the lifetime of the communicator; deregistering
// the receive window unbinds it from them.
ncclResult_t nccl_ep_cft_destroy(ncclEpLlCftBuffers* lb, int cuda_device_id) {
    (void)cuda_device_id;
    if (lb->unused_topk_rows_fill_dev != nullptr) {
        cudaFree(lb->unused_topk_rows_fill_dev);
        lb->unused_topk_rows_fill_dev = nullptr;
    }
    if (lb->combine_cumul_byte_expect_dev != nullptr) {
        cudaFree(lb->combine_cumul_byte_expect_dev);
        lb->combine_cumul_byte_expect_dev = nullptr;
    }
    if (lb->combine_completion_epoch_dev != nullptr) {
        cudaFree(lb->combine_completion_epoch_dev);
        lb->combine_completion_epoch_dev = nullptr;
    }
    lb->combine_data_base_off = 0;
    lb->combine_byte_cntr_base_off = 0;
    lb->combine_slot_capacity = 0;
    lb->combine_cumul_slots_per_parity = 0;
    lb->combine_completion_marker_off = 0;
    lb->combine_completion_counter_off = 0;
    if (lb->cumul_byte_expect_dev != nullptr) {
        cudaFree(lb->cumul_byte_expect_dev);
        lb->cumul_byte_expect_dev = nullptr;
    }
    if (lb->peer_le_dev != nullptr) {
        cudaFree(lb->peer_le_dev);
        lb->peer_le_dev = nullptr;
    }
    lb->peer_le_host.clear();
    if (lb->cft_dev_comm != nullptr) {
        ncclEpCftDevCommDestroy(lb->comm, lb->cft_dev_comm);
        lb->cft_dev_comm = nullptr;
    }
    if (lb->recv_win_registered) {
        if (lb->recv_dereg_result == ncclSuccess) {
            lb->recv_dereg_result = ncclCommWindowDeregister(lb->comm, lb->recv_win);
        }
        if (lb->recv_dereg_result != ncclSuccess) return lb->recv_dereg_result;
        lb->recv_win_registered = false;
    }
    lb->recv_win = ncclWindow_t{};
    if (lb->recv_base != nullptr) {
        ncclMemFree(lb->recv_base);
        lb->recv_base = nullptr;
    }
    lb->comm = nullptr;
    lb->recv_buffer_size = 0;
    lb->le_base_off = 0;
    lb->initialized = false;
    lb->src_rank_region_bytes = 0;
    lb->lamport_hdr_off = 0;
    lb->lamport_hdr_stride = 0;
    lb->slot_stride_bound = 0;
    lb->parity_stride = 0;
    lb->cumul_slots_per_parity = 0;
    lb->zc_active = false;
    lb->zc_data_off = 0;
    lb->zc_scale_data_off = 0;
    return ncclSuccess;
}

// Allocate the receive buffer, register it with NCCL as a counted CFT window,
// make NCCL create its endpoints and agree collectively on success.
// Local failures are recorded and exchanged before every collective NCCL call,
// so no rank enters one that a peer skips.
// All ranks must use the same transport; setup failure cannot fall back locally.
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
    cudaStream_t stream) {
    lb->initialized = false;
#if NCCL_EP_CFT_BUILD
    (void)cuda_device_id;
    lb->comm = comm;
    auto cuda_ok = [&](cudaError_t e, const char* what) -> bool {
        if (e == cudaSuccess) return true;
        fprintf(stderr, "[nccl_ep][ll_cft] rank %d: %s failed: %s\n", rank, what, cudaGetErrorString(e));
        return false;
    };
    auto nccl_ok = [&](ncclResult_t r, const char* what) -> bool {
        if (r == ncclSuccess) return true;
        fprintf(stderr, "[nccl_ep][ll_cft] rank %d: %s failed: %s\n", rank, what, ncclGetErrorString(r));
        return false;
    };

    bool size_ok = true;
    auto checked_mul = [&](size_t a, size_t b) {
        if (b != 0 && a > SIZE_MAX / b) {
            size_ok = false;
            return size_t{0};
        }
        return a * b;
    };
    auto checked_add = [&](size_t a, size_t b) {
        if (a > SIZE_MAX - b) {
            size_ok = false;
            return size_t{0};
        }
        return a + b;
    };
    auto checked_align = [&](size_t bytes, size_t alignment) {
        return checked_add(bytes, alignment - 1) / alignment * alignment;
    };

    // Size each source region from its dispatch bound, not the total receive bound.
    // A configured group top-k is the documented upper bound for every handle,
    // so use it instead of charging every group for the largest LL header. Keep
    // the old maximum when the optional bound is unset. LL reserves one control
    // warp, hence at most MAX_NUM_TOPK - 1 forwarding entries can be launched.
    const int cftTopkBound = nccl_ep::ll::cft_group_topk_bound(num_topk);
    const size_t maxDispatchHdrBytes =
        nccl_ep::ll::get_dispatch_hdr_sz(cftTopkBound, NCCL_EP_LAYOUT_RANK_MAJOR);
    const size_t slotStrideBound = checked_align(checked_add(maxDispatchHdrBytes, max_token_bytes), 256);
    const size_t headerRegionBytes = checked_align(checked_mul(max_dispatch_tokens_per_rank, maxDispatchHdrBytes), 256);
    // Zero-copy payload and scale rows go straight to the caller's output
    // windows, so the receive buffer holds routing headers only and needs no
    // payload slots. Staged CFT keeps payload slots and headers.
    const size_t srcRankRegionBytes = zero_copy ? headerRegionBytes :
        checked_add(checked_mul(max_dispatch_tokens_per_rank, slotStrideBound), headerRegionBytes);
    const size_t data_region = checked_mul(static_cast<size_t>(nRanks), srcRankRegionBytes);
    static constexpr size_t kCntrStride = 256;
    const size_t counter_bytes = checked_mul(static_cast<size_t>(nRanks), kCntrStride);
    const size_t numCumulSlots = checked_mul(static_cast<size_t>(nRanks), static_cast<size_t>(num_local_experts));
    const size_t cumul_bytes = checked_mul(checked_mul(2, numCumulSlots), sizeof(uint64_t));
    const size_t combine_cumul_bytes = checked_mul(checked_mul(2, static_cast<size_t>(nRanks)), sizeof(uint64_t));
    const uint64_t byte_cntr_base_off = checked_align(data_region, 256);
    const bool combine_enabled = max_combine_topk > 0;
    // Lamport header area: behind the dispatch byte counters of each parity, one part per source rank.
    const bool lamport_area = zero_copy && lb->lamport_hdr_rows > 0 && lb->lamport_hdr_row_bytes > 0;
    const size_t lamport_hdr_stride =
        lamport_area ? checked_align(checked_mul(lb->lamport_hdr_rows, lb->lamport_hdr_row_bytes), 256) : 0;
    const size_t lamport_hdr_bytes = checked_mul(static_cast<size_t>(nRanks), lamport_hdr_stride);
    const uint64_t lamport_hdr_off = checked_align(checked_add(byte_cntr_base_off, counter_bytes), 256);
    const uint64_t dispatch_end = checked_align(checked_add(lamport_hdr_off, lamport_hdr_bytes), 256);
    uint64_t combine_data_base_off = 0;
    uint64_t combine_byte_cntr_base_off = 0;
    size_t combineSlotCapacity = 0;
    uint64_t parity_stride = dispatch_end;
    if (combine_enabled) {
        combine_data_base_off = dispatch_end;
        combineSlotCapacity = checked_mul(max_dispatch_tokens_per_rank, static_cast<size_t>(max_combine_topk));
        const size_t combineDataRegion = checked_mul(combineSlotCapacity, max_token_bytes);
        combine_byte_cntr_base_off = checked_align(checked_add(combine_data_base_off, combineDataRegion), 256);
        parity_stride = checked_align(checked_add(combine_byte_cntr_base_off, counter_bytes), 256);
    }
    size_t need = checked_mul(static_cast<size_t>(parity_stride), 2);
    uint64_t completion_marker_off = 0;
    uint64_t completion_counter_off = 0;
    if (combine_enabled) {
        const size_t marker_span = checked_align(checked_mul(static_cast<size_t>(nRanks), 16), kCntrStride);
        completion_marker_off = need;
        completion_counter_off = checked_add(need, marker_span);
        need = checked_add(completion_counter_off, counter_bytes);
    }
    const size_t SZ = checked_align(need, NCCL_WIN_REQUIRED_ALIGNMENT);

    // Step 1 (local): the receive buffer.
    bool local_ok = size_ok && nccl_ok(ncclMemAlloc(&lb->recv_base, SZ), "ncclMemAlloc(CFT receive buffer)");
    if (local_ok) {
        lb->recv_buffer_size = SZ;
        local_ok = cuda_ok(cudaMemset(lb->recv_base, 0, SZ), "cudaMemset(CFT receive buffer)");
        // Every word of the Lamport header area starts as the sentinel (nccl_ep::lamport::kSentinel), in both parities.
        for (int parity = 0; parity < 2 && local_ok && lamport_hdr_bytes > 0; ++parity) {
            const size_t off = static_cast<size_t>(parity) * parity_stride + lamport_hdr_off;
            local_ok = cuda_ok(cudaMemset(static_cast<char*>(lb->recv_base) + off, nccl_ep::lamport::kSentinelByte,
                                          lamport_hdr_bytes),
                               "cudaMemset(Lamport header area)");
        }
    }
    // Every rank learns whether all buffers exist before NCCL's collective calls.
    {
        std::vector<uint8_t> have_buffer(nRanks, 0);
        have_buffer[rank] = local_ok ? 1 : 0;
        ncclAllGatherHost(have_buffer.data(), sizeof(uint8_t), rank, nRanks, comm, stream);
        std::string failed;
        for (int r = 0; r < nRanks; r++) {
            if (have_buffer[r]) continue;
            if (!failed.empty()) failed += ", ";
            failed += std::to_string(r);
        }
        if (!failed.empty()) {
            fprintf(stderr,
                    "NCCL EP: %s was requested but rank(s) %s could not allocate the CFT receive buffer "
                    "(%zu B). Unset %s to use the store path everywhere.\n",
                    env_var_name, failed.c_str(), SZ, env_var_name);
            nccl_ep_cft_destroy(lb, cuda_device_id);
            return ncclInvalidUsage;
        }
    }

    // Step 2 (collective, NCCL): register the buffer as a counted CFT window.
    bool registered = nccl_ok(
        ncclCommWindowRegister(comm, lb->recv_base, SZ, &lb->recv_win, NCCL_WIN_CFT_COUNTED),
        "ncclCommWindowRegister(NCCL_WIN_CFT_COUNTED)");
    if (registered && lb->recv_win == ncclWindow_t{}) {
        fprintf(stderr, "[nccl_ep][ll_cft] rank %d: NCCL returned no window (symmetric memory unsupported)\n", rank);
        registered = false;
    }
    lb->recv_win_registered = registered;

    // Agree on both prerequisites before any rank enters device-communicator
    // creation. NCCL creates its counted endpoints once a counted window exists.
    ncclDevComm_t* dev_comm = nullptr;
    size_t dev_comm_bytes = 0;
    std::vector<uint8_t> ready(nRanks, 0);
    ready[rank] = registered &&
        nccl_ok(ncclEpCftDevCommAlloc(comm, &dev_comm, &dev_comm_bytes), "allocate CFT host devComm");
    ncclAllGatherHost(ready.data(), sizeof(uint8_t), rank, nRanks, comm, stream);
    for (int r = 0; r < nRanks; r++) {
        if (ready[r]) continue;
        fprintf(stderr, "[nccl_ep][ll_cft] rank %d: CFT setup prerequisites failed on rank %d\n", rank, r);
        free(dev_comm);
        nccl_ep_cft_destroy(lb, cuda_device_id);
        return ncclInvalidUsage;
    }

    const bool nccl_setup_ok = nccl_ok(
        ncclEpCftDevCommCreate(comm, dev_comm, dev_comm_bytes), "ncclDevCommCreate(cftCaps = NCCL_CFT)");
    if (nccl_setup_ok) {
        lb->cft_dev_comm = dev_comm;
    } else {
        free(dev_comm);
    }

    // Step 3 (local): the endpoint of every rank and where the buffer sits in it.
    std::vector<uint32_t> peer_le(nRanks, 0);
    uint64_t le_base_off = 0;
    int failed_peer = -1;  // first peer NCCL has no endpoint for; -1 = none
    for (int w = 0; nccl_setup_ok && w < nRanks; w++) {
        ncclCftLeId le = 0;
        size_t off = 0;
        if (ncclGetPeerDeviceLeInfo(lb->recv_win, 0, w, &le, &off) != ncclSuccess) {
            failed_peer = w;
            break;
        }
        peer_le[w] = static_cast<uint32_t>(le);
        if (w == rank) le_base_off = static_cast<uint64_t>(off);
    }

    // Allocate device state before the verdict and record each allocation for cleanup.
    bool alloc_ok = true;
    if (nccl_setup_ok && failed_peer < 0) {
        // A non-null device array enables CFT in the kernel; its [rank] entry is unused.
        const size_t le_bytes = static_cast<size_t>(nRanks) * sizeof(uint32_t);
        uint32_t* dev_le = nullptr;
        alloc_ok = cuda_ok(cudaMalloc(reinterpret_cast<void**>(&dev_le), le_bytes),
                           "cudaMalloc(peer LE ids)");
        if (alloc_ok) {
            lb->peer_le_dev = dev_le;
            alloc_ok = cuda_ok(cudaMemcpy(dev_le, peer_le.data(), le_bytes, cudaMemcpyHostToDevice),
                               "cudaMemcpy(peer LE ids)");
        }
        // Private targets per receiver warp group and parity avoid concurrent updates.
        uint64_t* cumul_byte = nullptr;
        if (alloc_ok) {
            alloc_ok = cuda_ok(cudaMalloc(reinterpret_cast<void**>(&cumul_byte), cumul_bytes),
                               "cudaMalloc(cumulative byte targets)");
            if (alloc_ok) lb->cumul_byte_expect_dev = cumul_byte;
        }
        if (alloc_ok)
            alloc_ok = cuda_ok(cudaMemset(cumul_byte, 0, cumul_bytes),
                               "cudaMemset(cumulative byte targets)");
        // Two uint64_t words per source: live row count and tail-fill request bits.
        const size_t fill_state_bytes =
            static_cast<size_t>(nccl_ep::ll::kCftUnusedTopkRowsFillWords) * static_cast<size_t>(nRanks) * sizeof(uint64_t);
        if (alloc_ok)
            alloc_ok = cuda_ok(cudaMalloc(reinterpret_cast<void**>(&lb->unused_topk_rows_fill_dev), fill_state_bytes),
                               "cudaMalloc(unused top-k rows fill state)");
        if (alloc_ok)
            alloc_ok = cuda_ok(cudaMemset(lb->unused_topk_rows_fill_dev, 0, fill_state_bytes),
                               "cudaMemset(unused top-k rows fill state)");
        if (alloc_ok && combine_enabled) {
            uint64_t* combine_cumul = nullptr;
            alloc_ok = cuda_ok(cudaMalloc(reinterpret_cast<void**>(&combine_cumul), combine_cumul_bytes),
                               "cudaMalloc(combine cumulative byte targets)");
            if (alloc_ok) lb->combine_cumul_byte_expect_dev = combine_cumul;
            if (alloc_ok)
                alloc_ok = cuda_ok(cudaMemset(combine_cumul, 0, combine_cumul_bytes),
                                   "cudaMemset(combine cumulative byte targets)");
            if (alloc_ok)
                alloc_ok = cuda_ok(cudaMalloc(reinterpret_cast<void**>(&lb->combine_completion_epoch_dev), sizeof(uint64_t)),
                                   "cudaMalloc(combine completion epoch)");
            if (alloc_ok)
                alloc_ok = cuda_ok(cudaMemset(lb->combine_completion_epoch_dev, 0, sizeof(uint64_t)),
                                   "cudaMemset(combine completion epoch)");
        }
    }

    // Every rank participates, even after a local failure. Success also needs
    // the receive window at the same endpoint offset on every rank: a sender
    // addresses a peer's buffer with its own offset.
    struct CftInitStatus {
        uint8_t ok;      // 1 = fully initialised
        uint8_t reason;  // kCftInit*
        int16_t peer;    // offending peer for kCftInitPeer, else -1
        uint32_t reserved;
        uint64_t le_base_off;
    };
    enum : uint8_t { kCftInitOk = 0, kCftInitNccl = 1, kCftInitPeer = 2, kCftInitAlloc = 3 };
    std::vector<CftInitStatus> status(nRanks, CftInitStatus{0, kCftInitNccl, -1, 0, 0});
    if (!nccl_setup_ok) {
        status[rank] = {0, kCftInitNccl, -1, 0, 0};
    } else if (failed_peer >= 0) {
        status[rank] = {0, kCftInitPeer, static_cast<int16_t>(failed_peer), 0, 0};
    } else if (!alloc_ok) {
        status[rank] = {0, kCftInitAlloc, -1, 0, 0};
    } else {
        status[rank] = {1, kCftInitOk, -1, 0, le_base_off};
    }
    ncclAllGatherHost(status.data(), sizeof(CftInitStatus), rank, nRanks, comm, stream);

    std::string failures;
    for (int r = 0; r < nRanks; r++) {
        if (status[r].ok && status[r].le_base_off == status[0].le_base_off) continue;
        if (!failures.empty()) failures += "; ";
        failures += "rank " + std::to_string(r) + " ";
        if (status[r].ok) {
            failures += "has its receive window at endpoint offset " + std::to_string(status[r].le_base_off) +
                        ", rank 0 at " + std::to_string(status[0].le_base_off) +
                        " (windows must be registered in the same order on every rank)";
        } else if (status[r].reason == kCftInitNccl) {
            failures += "could not create its NCCL CFT device communicator";
        } else if (status[r].reason == kCftInitAlloc) {
            failures += "could not allocate its CFT device state";
        } else {
            failures += "has no NCCL CFT endpoint for peer " + std::to_string(status[r].peer) +
                        " (CFT needs every rank in one NCCL CFT team, i.e. one LSA team)";
        }
    }
    if (!failures.empty()) {
        fprintf(stderr,
                "NCCL EP: %s was requested but counted-fabric-transport setup failed: %s. "
                "%s is strict — it selects the LL dispatch WIRE PROTOCOL, so the group cannot "
                "run with some ranks on the fabric path and some on the store path. Unset %s "
                "to use the store path everywhere. (CFT requires Blackwell-class hardware, a "
                "recent driver, a running Fabric Manager and an NCCL built with CUDA 13.3 or "
                "newer with NCCL_CFT_ENABLE not set to 0; the [ll_cft] lines above carry the reason.)\n",
                env_var_name, failures.c_str(), env_var_name, env_var_name);
        nccl_ep_cft_destroy(lb, cuda_device_id);
        return ncclInvalidUsage;
    }

    // Publish the initialized state only after every rank succeeds.
    lb->peer_le_host = peer_le;
    lb->le_base_off = le_base_off;
    lb->byte_cntr_base_off  = byte_cntr_base_off;
    lb->combine_data_base_off = combine_data_base_off;
    lb->combine_byte_cntr_base_off = combine_byte_cntr_base_off;
    lb->combine_slot_capacity = combineSlotCapacity;
    lb->combine_cumul_slots_per_parity = combine_enabled ? static_cast<size_t>(nRanks) : 0;
    lb->combine_completion_marker_off = completion_marker_off;
    lb->combine_completion_counter_off = completion_counter_off;
    lb->parity_stride       = parity_stride;
    lb->src_rank_region_bytes = srcRankRegionBytes;
    lb->lamport_hdr_off = lamport_hdr_off;
    lb->lamport_hdr_stride = lamport_hdr_stride;
    lb->slot_stride_bound = slotStrideBound;
    lb->cumul_slots_per_parity = numCumulSlots;
    lb->zc_active = zero_copy;
    lb->zc_data_off = 0;
    lb->zc_scale_data_off = 0;
    lb->initialized = true;
    if (verbose)
        fprintf(stderr,
                "[nccl_ep][ll_cft] rank %d: initialized (SZ=%zu B, data=%zu MB/parity, "
                "slot=%zu B, header=%zu B, topk_bound=%d, tokens/src=%zu, "
                "parity_stride=%llu, nccl_le=%u, le_base_off=%llu, zero_copy=%d)\n",
                rank, SZ, data_region >> 20, slotStrideBound, maxDispatchHdrBytes,
                cftTopkBound, max_dispatch_tokens_per_rank,
                static_cast<unsigned long long>(parity_stride), peer_le[rank],
                static_cast<unsigned long long>(le_base_off), zero_copy ? 1 : 0);
#else
    (void)comm;
    (void)rank;
    (void)nRanks;
    (void)cuda_device_id;
    (void)num_local_experts;
    (void)num_topk;
    (void)max_dispatch_tokens_per_rank;
    (void)max_token_bytes;
    (void)zero_copy;
    (void)max_combine_topk;
    (void)env_var_name;
    (void)verbose;
    (void)stream;
#endif
    return ncclSuccess;
}

// NCCL bound the caller's window into the endpoints when it was registered, so
// this is a lookup. The endpoint ID NCCL reports for a peer tells which of its
// two endpoint sets the window is in: a window registered without
// NCCL_WIN_CFT_COUNTED is in the plain set, which has no byte counters.
ncclResult_t nccl_ep_cft_window_offset(
    const ncclEpLlCftBuffers* lb,
    int rank,
    int nRanks,
    ncclWindow_t window,
    size_t win_offset,
    size_t rows,
    size_t row_bytes,
    uint64_t* le_offset,
    const char** reason) {
    *le_offset = 0;
    *reason = nullptr;
#if NCCL_EP_CFT_BUILD
    if (!lb->initialized || lb->peer_le_host.size() != static_cast<size_t>(nRanks)) {
        *reason = "CFT is not initialized for this group";
        return ncclInvalidUsage;
    }
    if (window == ncclWindow_t{}) {
        *reason = "the output is not backed by an NCCL window";
        return ncclInvalidUsage;
    }
    const int peer = nRanks > 1 ? (rank + 1) % nRanks : rank;
    ncclCftLeId le = 0;
    size_t off = 0;
    if (ncclGetPeerDeviceLeInfo(window, win_offset, peer, &le, &off) != ncclSuccess) {
        *reason = "NCCL has no CFT endpoint for the output window (is it registered on the group's communicator?)";
        return ncclInvalidUsage;
    }
    if (static_cast<uint32_t>(le) != lb->peer_le_host[peer]) {
        *reason = "the output window is not in NCCL's counted endpoint; register it with "
                  "NCCL_WIN_CFT_COUNTED on the group's communicator";
        return ncclInvalidUsage;
    }
    if (off % 16 != 0) {
        *reason = "the output starts at an endpoint offset that is not a multiple of 16 bytes";
        return ncclInvalidUsage;
    }
    if (row_bytes == 0 || rows == 0 ||
        rows > (std::numeric_limits<size_t>::max() - win_offset) / row_bytes) {
        *reason = "the output byte range is invalid";
        return ncclInvalidUsage;
    }
    // The LE lookup only computes an offset. The LSA pointer lookup checks
    // the supplied byte against the size of the registered window.
    const size_t last_byte = win_offset + rows * row_bytes - 1;
    void* last_ptr = nullptr;
    if (ncclGetPeerDevicePointer(window, last_byte, rank, &last_ptr) != ncclSuccess ||
        last_ptr == nullptr) {
        *reason = "the full output does not fit in the registered window";
        return ncclInvalidUsage;
    }
    *le_offset = static_cast<uint64_t>(off);
    return ncclSuccess;
#else
    (void)lb;
    (void)rank;
    (void)nRanks;
    (void)window;
    (void)win_offset;
    (void)rows;
    (void)row_bytes;
    *reason = "built without CFT support";
    return ncclInvalidUsage;
#endif
}

namespace {

// 13040 -> "13.4"
std::string cuda_version_string(int32_t v) {
    if (v <= 0) return "unknown";
    return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

std::string attr_value_string(int32_t v) {
    return v < 0 ? std::string("not reported") : std::to_string(v);
}

void append_clause(std::string* out, const std::string& clause) {
    if (!out->empty()) *out += "; ";
    *out += clause;
}

// Parse the release from the JIT compiler's cached --version output; 0 if unavailable.
int32_t jit_nvcc_release() {
    const std::string id = nccl_ep::jit::NvccCompiler{}.compiler_id();
    const size_t p = id.find("release ");
    if (p == std::string::npos) return 0;
    int major = 0, minor = 0;
    if (std::sscanf(id.c_str() + p, "release %d.%d", &major, &minor) != 2) return 0;
    return major * 1000 + minor * 10;
}

#if NCCL_EP_CFT_BUILD
// CUDA 13.3 headers may lack the name for attribute 155; verify it with newer headers.
constexpr CUdevice_attribute kAttrLeCountedOpsSupported = static_cast<CUdevice_attribute>(155);
#if CUDA_VERSION >= 13040
static_assert(kAttrLeCountedOpsSupported == CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED,
              "attribute 155 is no longer LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED");
#endif
#endif

}  // namespace

void nccl_ep_cft_platform_query(ncclComm_t comm, int cuda_device_id, ncclEpCftPlatformFacts* facts) {
    if (comm == nullptr) {
        nccl_ep_cft_platform_query(nullptr, ncclSuccess, cuda_device_id, facts);
        return;
    }
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    const ncclResult_t props_result = ncclCommQueryProperties(comm, &props);
    nccl_ep_cft_platform_query(&props, props_result, cuda_device_id, facts);
}

void nccl_ep_cft_platform_query(
    const ncclCommProperties_t* props, ncclResult_t props_result, int cuda_device_id, ncclEpCftPlatformFacts* facts) {
    *facts = ncclEpCftPlatformFacts{};
    facts->cuda_device_id = cuda_device_id;
    facts->toolkit_version = CUDA_VERSION;
    // NCCL's verdict for the communicator. NCCL derives it during communicator
    // creation and every rank reads the same values. It does not replace this
    // rank's own facts below, which stay required. NCCL headers that do not
    // declare counted CFT windows (NCCL 2.31.x) have no CFT properties to read:
    // the verdict then stays "not queried", which judge rejects.
#ifdef NCCL_WIN_CFT_COUNTED
    if (props != nullptr) {
        facts->nccl_query_result = static_cast<int32_t>(props_result);
        if (props_result == ncclSuccess) {
            facts->nccl_cft_supported = props->cftSupport ? 1 : 0;
            facts->nccl_cft_counted_supported = props->cftCountedSupport ? 1 : 0;
            facts->nccl_cft_multicast_supported = props->cftMulticastSupport ? 1 : 0;
        }
    }
#else
    (void)props;
    (void)props_result;
#endif
    // Versions and compute capability come from calls every toolkit has, so
    // the message is complete even when the library was built without CFT.
    int version = 0;
    if (cudaRuntimeGetVersion(&version) == cudaSuccess) facts->runtime_version = version;
    version = 0;
    if (cuDriverGetVersion(&version) == CUDA_SUCCESS) facts->driver_version = version;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, cuda_device_id) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, cuda_device_id) == cudaSuccess) {
        facts->cc_major = major;
        facts->cc_minor = minor;
    }
    facts->jit_nvcc_version = jit_nvcc_release();
#if NCCL_EP_CFT_BUILD
    facts->built_with_cft = 1;
    const auto& api = cft_driver_api();
    facts->driver_api_available = api.available;
    CUdevice dev = 0;
    const CUresult dev_res = cuDeviceGet(&dev, cuda_device_id);
    facts->query_cu_result = static_cast<int32_t>(dev_res);
    if (dev_res != CUDA_SUCCESS) return;
    facts->query_ok = 1;
    auto read_attr = [dev](CUdevice_attribute attr, int32_t* out) {
        int value = 0;
        *out = (cuDeviceGetAttribute(&value, attr, dev) == CUDA_SUCCESS) ? value : -1;
    };
    read_attr(CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED, &facts->le_unicast_supported);
    read_attr(CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_MULTICAST_SUPPORTED, &facts->le_multicast_supported);
    read_attr(kAttrLeCountedOpsSupported, &facts->le_counted_ops_supported);
    read_attr(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, &facts->fabric_handle_supported);
    if (!api.available) return;
    // Probe the kind of endpoint NCCL creates for windows registered with
    // NCCL_WIN_CFT_COUNTED: unicast, counted, exchanged as a fabric handle.
    CUlogicalEndpointProp prop{};
    prop.type = CU_LOGICAL_ENDPOINT_TYPE_UNICAST;
    prop.unicast.device = dev;
    prop.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC;
    prop.flags = CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS;
    cuuint64_t bind_alignment = 0, max_size = 0;
    const CUresult lim_res = api.cuLogicalEndpointGetLimits(&bind_alignment, &max_size, &prop);
    facts->limits_cu_result = static_cast<int32_t>(lim_res);
    if (lim_res == CUDA_SUCCESS) {
        facts->limits_ok = 1;
        facts->bind_alignment = static_cast<uint64_t>(bind_alignment);
        facts->max_size = static_cast<uint64_t>(max_size);
    }
#endif
}

ncclEpCftPlatformVerdict nccl_ep_cft_platform_judge(
    const ncclEpCftPlatformFacts& f, const ncclEpCftPlatformFloors& floors) {
    ncclEpCftPlatformVerdict v{};
    if (!f.built_with_cft || f.toolkit_version < floors.min_toolkit) v.failed |= NCCL_EP_CFT_FAIL_TOOLKIT;
    if (f.runtime_version < floors.min_runtime) v.failed |= NCCL_EP_CFT_FAIL_RUNTIME;
    if (f.driver_version < floors.min_driver) v.failed |= NCCL_EP_CFT_FAIL_DRIVER;
    if (f.cc_major < floors.min_cc_major) v.failed |= NCCL_EP_CFT_FAIL_CC;
    // Validate the JIT compiler now rather than failing at the first dispatch.
    if (f.jit_nvcc_version < floors.min_jit_nvcc) v.failed |= NCCL_EP_CFT_FAIL_JIT_NVCC;
    if (f.built_with_cft) {
        if (!f.driver_api_available) v.failed |= NCCL_EP_CFT_FAIL_DRIVER_API;
        if (!f.query_ok) {
            v.failed |= NCCL_EP_CFT_FAIL_QUERY;
        } else {
            if (f.le_unicast_supported != 1) v.failed |= NCCL_EP_CFT_FAIL_LE_UNICAST;
            // GetLimits probes counted operations when the attribute is unavailable.
            // An explicit unsupported attribute or unusable bind alignment still fails.
            if (f.driver_api_available &&
                (!f.limits_ok || f.bind_alignment == 0 || f.le_counted_ops_supported == 0))
                v.failed |= NCCL_EP_CFT_FAIL_COUNTED_OPS;
            if (f.fabric_handle_supported != 1) v.failed |= NCCL_EP_CFT_FAIL_FABRIC_HANDLE;
        }
    }
    // NCCL owns the endpoints. Without cftSupport it rejects a device communicator
    // with cftCaps = NCCL_CFT, and without cftCountedSupport a window with
    // NCCL_WIN_CFT_COUNTED, so its verdict is required whatever the facts above say.
    if (f.nccl_cft_supported != 1) v.failed |= NCCL_EP_CFT_FAIL_NCCL;
    if (f.nccl_cft_counted_supported != 1) v.failed |= NCCL_EP_CFT_FAIL_NCCL_COUNTED;
    const int32_t level = f.toolkit_version < f.driver_version ? f.toolkit_version : f.driver_version;
    if (v.failed == 0) v.support_level = level;
    return v;
}

std::string nccl_ep_cft_platform_reasons(
    const ncclEpCftPlatformFacts& f,
    const ncclEpCftPlatformVerdict& v,
    const ncclEpCftPlatformFloors& floors) {
    std::string out;
    if (v.failed & NCCL_EP_CFT_FAIL_TOOLKIT) {
        if (!f.built_with_cft)
            append_clause(&out,
                          "built without CFT support (libnccl_ep was compiled against CUDA " +
                              cuda_version_string(f.toolkit_version) + ", CFT needs " +
                              cuda_version_string(floors.min_toolkit) +
                              " or later, and NCCL 2.32 or newer headers that declare NCCL_WIN_CFT_COUNTED)");
        else
            append_clause(&out,
                          "build toolkit CUDA " + cuda_version_string(f.toolkit_version) + " below the floor " +
                              cuda_version_string(floors.min_toolkit));
    }
    if (v.failed & NCCL_EP_CFT_FAIL_RUNTIME)
        append_clause(&out,
                      "CUDA runtime " + cuda_version_string(f.runtime_version) + " (" +
                          std::to_string(f.runtime_version) + ") below the floor " +
                          cuda_version_string(floors.min_runtime) + " (" + std::to_string(floors.min_runtime) + ")");
    if (v.failed & NCCL_EP_CFT_FAIL_DRIVER)
        append_clause(&out,
                      "driver API level " + std::to_string(f.driver_version) + " (CUDA " +
                          cuda_version_string(f.driver_version) + ") below the required " +
                          std::to_string(floors.min_driver) +
                          " -- the CFT floor is driver 610.43.02 = driver API 13030 (nvidia-smi shows the driver)");
    if (v.failed & NCCL_EP_CFT_FAIL_DRIVER_API)
        append_clause(&out, "CUDA driver does not provide the logical endpoint APIs required for CFT");
    if (v.failed & NCCL_EP_CFT_FAIL_CC)
        append_clause(&out,
                      "compute capability " + std::to_string(f.cc_major) + "." + std::to_string(f.cc_minor) +
                          " below " + std::to_string(floors.min_cc_major) + ".0 (CFT needs Blackwell or later)");
    if (v.failed & NCCL_EP_CFT_FAIL_QUERY)
        append_clause(&out,
                      "CUDA device " + std::to_string(f.cuda_device_id) + " could not be queried (cuDeviceGet returned CUresult " +
                          std::to_string(f.query_cu_result) + ")");
    if (v.failed & NCCL_EP_CFT_FAIL_LE_UNICAST)
        append_clause(&out,
                      "CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED = " +
                          attr_value_string(f.le_unicast_supported) + " (needs 1)");
    if (v.failed & NCCL_EP_CFT_FAIL_COUNTED_OPS) {
        if (!f.limits_ok)
            append_clause(&out,
                          "cuLogicalEndpointGetLimits(UNICAST, FABRIC, COUNTED_OPS) failed with CUresult " +
                              std::to_string(f.limits_cu_result) + " (counted fabric writes unavailable)");
        else if (f.bind_alignment == 0)
            append_clause(&out,
                          "cuLogicalEndpointGetLimits(UNICAST, FABRIC, COUNTED_OPS) returned bind alignment 0 (the "
                          "driver reports no usable limits for a counted endpoint)");
        if (f.le_counted_ops_supported == 0)
            append_clause(&out, "CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED = 0 (needs 1)");
    }
    if (v.failed & NCCL_EP_CFT_FAIL_FABRIC_HANDLE)
        append_clause(&out,
                      "CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = " +
                          attr_value_string(f.fabric_handle_supported) +
                          " (needs 1: NCCL exchanges the CFT endpoints between ranks as fabric handles)");
    if (v.failed & NCCL_EP_CFT_FAIL_JIT_NVCC) {
        if (f.jit_nvcc_version == 0)
            append_clause(&out,
                          "no usable nvcc for the JIT (NCCL_EP_JIT_NVCC, NVCC, $CUDA_HOME/bin/nvcc or PATH); the LL "
                          "kernels carrying the fabric PTX are compiled at runtime and need nvcc " +
                              cuda_version_string(floors.min_jit_nvcc) + " or later");
        else
            append_clause(&out,
                          "JIT nvcc " + cuda_version_string(f.jit_nvcc_version) + " below the floor " +
                              cuda_version_string(floors.min_jit_nvcc) +
                              " (the LL kernels carrying the fabric PTX are compiled at runtime by the nvcc the JIT "
                              "resolves: NCCL_EP_JIT_NVCC, NVCC, $CUDA_HOME/bin/nvcc, PATH)");
    }
    // NCCL's verdict covers the whole communicator, so every rank reports the
    // same clause. A rank whose own device caused it lists that reason first.
    if (v.failed & (NCCL_EP_CFT_FAIL_NCCL | NCCL_EP_CFT_FAIL_NCCL_COUNTED)) {
        if (f.nccl_cft_supported < 0 || f.nccl_cft_counted_supported < 0) {
            if (f.nccl_query_result != 0)
                append_clause(&out,
                              "NCCL's CFT support for the communicator could not be queried "
                              "(ncclCommQueryProperties returned ncclResult " +
                                  std::to_string(f.nccl_query_result) + ")");
            else
                append_clause(&out,
                              "NCCL's CFT support was not queried (no communicator, or libnccl_ep was compiled "
                              "against NCCL 2.31.x headers, which have no CFT properties)");
        } else if (f.nccl_cft_supported == 0) {
            append_clause(&out,
                          "NCCL reports no CFT support for the communicator (ncclCommProperties cftSupport = 0, "
                          "cftCountedSupport = " +
                              std::to_string(f.nccl_cft_counted_supported) +
                              "): NCCL needs driver API 13030 or later and unicast logical endpoints on every rank, "
                              "a libnccl built with CUDA 13.3 or later, and NCCL_CFT_ENABLE not set to 0");
        } else {
            append_clause(&out,
                          "NCCL reports no counted CFT support for the communicator (ncclCommProperties "
                          "cftCountedSupport = 0): NCCL needs "
                          "CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED = 1 on every rank to register "
                          "a window with NCCL_WIN_CFT_COUNTED");
        }
    }
    return out;
}

std::string nccl_ep_cft_platform_summary(
    const ncclEpCftPlatformFacts& f, const ncclEpCftPlatformVerdict& v) {
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "device=%d toolkit=%d built_with_cft=%d driver_api=%d runtime=%d driver=%d cc=%d.%d le_unicast=%d "
                  "le_multicast=%d le_counted_ops=%d fabric_handle=%d limits=%s(CUresult %d) bind_align=%llu "
                  "max_size=%llu jit_nvcc=%d nccl_cft=%d nccl_cft_counted=%d nccl_cft_multicast=%d "
                  "nccl_query=%d failed=0x%x support_level=%d",
                  f.cuda_device_id, f.toolkit_version, f.built_with_cft, f.driver_api_available,
                  f.runtime_version, f.driver_version,
                  f.cc_major, f.cc_minor, f.le_unicast_supported, f.le_multicast_supported,
                  f.le_counted_ops_supported, f.fabric_handle_supported, f.limits_ok ? "ok" : "failed",
                  f.limits_cu_result, static_cast<unsigned long long>(f.bind_alignment),
                  static_cast<unsigned long long>(f.max_size), f.jit_nvcc_version, f.nccl_cft_supported,
                  f.nccl_cft_counted_supported, f.nccl_cft_multicast_supported, f.nccl_query_result, v.failed,
                  v.support_level);
    return std::string(buf);
}
