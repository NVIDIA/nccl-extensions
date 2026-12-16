/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../ll_ep_adapter.cuh"
#include "../device_primitives.cuh"
#include "../cft.cuh"
#include "ll_common.cuh"
#include <cooperative_groups.h>

namespace nccl_ep::ll {

// Arrival does not release peer readers. All CFT receive calls on a group
// finish this all-peer handoff before a subsequent ordered operation can reuse
// either payload or aliased control storage. SEND-only calls defer it to RECV.
// Completion state is group-global and independent of the two arrival banks.
template <typename WeightT>
__device__ __forceinline__ void cftCombineReadCompletion(const combine_kernel_args_t<WeightT>& p) {
    if ((p.phases & LOW_LATENCY_RECV_PHASE) == 0) return;
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    EP_DEVICE_ASSERT(p.cft.completionEpoch != nullptr && p.cft.completionCounters != nullptr);
    // Every issuing thread must drain its output stores before acknowledging.
    tma_store_wait_complete<0>();
    auto grid = cooperative_groups::this_grid();
    if (blockIdx.x == 0) {
        // Earlier local dispatches have finished reading both control banks. Retire
        // STORE/LSA counts too: another handle may have left them behind. Clear before
        // publishing completion, so no peer can start a future publication yet.
        auto* base = static_cast<char*>(p.rdmaBuf) + p.recvFlagOff;
        for (int bank = 0; bank < 2; ++bank) {
            auto* control = reinterpret_cast<int*>(base + bank * p.signalSlotStride);
            cleanNextRecvCntBufStrided(control, p.lsaSignalingCleanCount, threadIdx.x, blockDim.x);
        }
    }
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Receive-stage barriers at bytes0..15 remain live. Reuse only drained
        // payload scratch, which is available even on zero-token ranks.
        constexpr int scratchOff = combine_smem::kRecvTmaPayloadOffsetBytes;
        static_assert(scratchOff >= combine_smem::kRecvTmaBarrierBytes && scratchOff % 16 == 0,
                      "completion scratch must follow the receive barriers");
        static_assert(scratchOff + 32 <= combine_smem::recv_tma_buffer_bytes(1024, 2, false),
                      "completion scratch must fit the smallest receive stage");
        static_assert(sizeof(nccl_ep::cft::Smem) <= 16, "completion scratch layout");
        extern __shared__ __align__(16) unsigned char completionScratch[];
        auto* tracking = reinterpret_cast<nccl_ep::cft::Smem*>(completionScratch + scratchOff);
        auto* marker = reinterpret_cast<uint64_t*>(completionScratch + scratchOff + 16);
        const uint64_t expected = *p.cft.completionEpoch + 16;
        marker[0] = expected;
        marker[1] = static_cast<uint64_t>(p.currRank);
        nccl_ep::cft::Cft<ncclCoopThread> fabric{};
        fabric.coop = ncclCoopThread{};
        fabric.smem = tracking;
        fabric.init(ncclCoopThread{});
        nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release,
            nccl_ep::cft::ProxyType::Generic, nccl_ep::cft::ProxyType::Fabric,
            nccl_ep::cft::FenceScope::Sys);
        for (int peer = 0; peer < p.numRanks; ++peer) {
            if (peer == p.currRank) continue;
            fabric.putCounted(ncclCoopThread{}, p.cft.peerLeIds[peer],
                p.cft.completionMarkerOff + static_cast<uint64_t>(p.currRank) * 16,
                p.cft.completionCounterOff + static_cast<uint64_t>(p.currRank) * 256,
                marker, 16);
        }
        if (fabric.txCount != 0) {
            fabric.submit(ncclCoopThread{});
            fabric.flushSmem(ncclCoopThread{});
            if (!fabric.flush(ncclCoopThread{}, p.timeoutCycles)) {
                printf("NCCL EP CFT combine read-completion send timeout, rank %d\n", p.currRank);
                trap();
            }
        }
        for (int peer = 0; peer < p.numRanks; ++peer) {
            if (peer == p.currRank) continue;
            const auto* counter = p.cft.completionCounters + static_cast<size_t>(peer) * (256 / sizeof(uint64_t));
            if (nccl_ep::cft::waitCounted(ncclCoopThread{}, cuda::memory_order_acquire,
                    nccl_ep::cft::ProxyType::Generic, counter, expected, p.timeoutCycles) != ncclSuccess) {
                printf("NCCL EP CFT combine read-completion receive timeout, rank %d peer %d\n", p.currRank, peer);
                trap();
            }
        }
        *p.cft.completionEpoch = expected;
    }
    grid.sync();
#else
    (void)p;
#endif
}

} // namespace nccl_ep::ll
