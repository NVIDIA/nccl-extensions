// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pack_host.h"
#include "pack_copy.h"
#include "pack_host_pool.h"
#include <algorithm>
#include <new>

namespace {
bool enqueueOk(ncclResult_t result) {
  return result == ncclSuccess || result == ncclInProgress;
}

struct ProtocolGuard {
  bool active = false;
  ~ProtocolGuard() {
    if (active) reshardRequireResourceQuarantine();
  }
};
} // namespace

ncclResult_t reshardCopyHostPack(ncclComm_t parent, const ncclDistTensor_t* src, const ncclDistTensor_t* dst,
                                 cudaStream_t stream) {
  try {
    NCCL_M2N_CHECK_ARG(!reshardResourcesNeedQuarantine(), -1, "HOST PACK epoch is quarantined after an error");
    int rank = 0, size = 0, device = -1;
    NCCL_M2N_CHECK(ncclCommUserRank(parent, &rank));
    NCCL_M2N_CHECK(ncclCommCount(parent, &size));
    NCCL_M2N_CUDACHECK(cudaGetDevice(&device));
    // Geometry is call-local; cache only the expensive communication resources.
    HostPackPlan plan;
    NCCL_M2N_CHECK(prepareHostPackPlan(rank, src, dst, &plan));
    RESHARD_INFO(rank,
                 "pack-host: rank=%d mode=%s replicas=%d sends=%zu receives=%zu sendScratch=%zu "
                 "receiveScratch=%zu sourceBalance=uniform fallback=%d split=0 devcomm=0 window=0",
                 rank, plan.allGather ? "sr-ag" : "direct-sr", plan.replicas, plan.sends.size(),
                 plan.receives.size(), plan.sendScratch, plan.receiveScratch,
                 !plan.allGather && plan.replicas > 1);
    if (size == 1) {
      if (src->dataPtr != dst->dataPtr) {
        NCCL_M2N_CUDACHECK(cudaMemcpyAsync(dst->dataPtr, src->dataPtr, plan.destinationBytes, cudaMemcpyDeviceToDevice,
                                           stream));
      }
      return ncclSuccess;
    }
    const size_t required =
      std::max(std::max(plan.sendScratch, plan.receiveScratch), sizeof(ncclUniqueId) + 2 * sizeof(int));
    NCCL_M2N_CHECK(ensureHostPackStagingBuffer(parent, required, stream));
    PackStagingEventGuard use;
    use.arm(parent, stream);
    auto* scratch = static_cast<char*>(getPackStagingBuffer(parent));
    HostPackAgOwner* pooledGroup = nullptr;
    ProtocolGuard protocol;
    protocol.active = true;
    HostPackColdCall cold;
    // Connects only on a cold call (layout not yet recorded); a no-op for warm, already-connected calls.
    NCCL_M2N_CHECK(hostPackPreConnect(parent, device, rank, size, src, dst, plan, stream, &cold));
    if (plan.allGather) {
      NCCL_M2N_CHECK(hostPackGetPooledGroup(parent, device, rank, size, dst, plan, stream, &pooledGroup));
    }
    NCCL_M2N_CHECK(hostPackFinishConnect(&cold, pooledGroup, dst, plan, stream));
    for (const auto& op : plan.packs) {
      auto copy = packBuildCopy(static_cast<char*>(src->dataPtr) + op.copy.srcBaseOffset, scratch + op.scratchOffset,
                                op.copy, op.copy.outerSrcStrides, nullptr);
      NCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&copy, stream));
    }
    if (!plan.sends.empty() || !plan.receives.empty()) {
      M2nApiUnlock unlock;
      ncclResult_t status = ncclGroupStart();
      if (status != ncclSuccess) return status;
      for (const auto& op : plan.sends) {
        if (!enqueueOk(status)) break;
        const void* pointer =
          op.direct ? static_cast<char*>(src->dataPtr) + op.copy.srcBaseOffset : scratch + op.scratchOffset;
        status = ncclSend(pointer, op.bytes, ncclUint8, op.peer, parent, stream);
      }
      for (const auto& op : plan.receives) {
        if (!enqueueOk(status)) break;
        void* pointer =
          op.direct ? static_cast<char*>(dst->dataPtr) + op.copy.dstBaseOffset : scratch + op.scratchOffset;
        status = ncclRecv(pointer, op.bytes, ncclUint8, op.peer, parent, stream);
      }
      const ncclResult_t ended = ncclGroupEnd();
      NCCL_M2N_CHECK(status);
      NCCL_M2N_CHECK(ended);
      NCCL_M2N_CHECK(m2nWaitCommReady(parent));
    }
    for (const auto& op : plan.receives) {
      if (op.direct) continue;
      auto copy = packBuildCopy(scratch + op.scratchOffset, static_cast<char*>(dst->dataPtr) + op.copy.dstBaseOffset,
                                op.copy, nullptr, op.copy.outerDstStrides);
      NCCL_M2N_CUDACHECK(cudaMemcpy3DAsync(&copy, stream));
    }
    if (plan.allGather && plan.replica >= 0) {
      NCCL_M2N_CHECK(hostPackPooledAllGather(pooledGroup,
          static_cast<char*>(dst->dataPtr) + plan.stripeOffset, dst->dataPtr, plan.stripeBytes, stream));
    }
    NCCL_M2N_CHECK(use.record());
    protocol.active = false;
    return ncclSuccess;
  } catch (const std::bad_alloc&) {
    NCCL_M2N_FAIL(ncclSystemError, -1, "HOST PACK resource allocation failed");
  }
}

void packHostFinalize() {
  hostPackPoolFinalize();
}
