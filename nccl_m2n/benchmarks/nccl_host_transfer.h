// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// C-API transport. Requires the benchmark's CUDACHECK/NCCLCHECK macros.
#pragma once

#include "nccl_host_plan.h"
#include <cuda_runtime.h>
#include <nccl.h>

namespace ncclHost {

inline void copyRectangle(void* local, void* staging, const View& v, size_t elementSize, bool pack,
                          cudaStream_t stream) {
  auto box = copyBox(v, elementSize);
  cudaMemcpy3DParms copy{};
  auto localPtr = make_cudaPitchedPtr(local, box.parentWidth, box.parentWidth, box.parentHeight);
  auto packedPtr = make_cudaPitchedPtr(staging, box.width, box.width, box.height);
  auto localPos = make_cudaPos(box.x, box.y, box.z);
  copy.srcPtr = pack ? localPtr : packedPtr;
  copy.dstPtr = pack ? packedPtr : localPtr;
  copy.srcPos = pack ? localPos : make_cudaPos(0, 0, 0);
  copy.dstPos = pack ? make_cudaPos(0, 0, 0) : localPos;
  copy.extent = make_cudaExtent(box.width, box.height, box.depth);
  copy.kind = cudaMemcpyDeviceToDevice;
  CUDACHECK(cudaMemcpy3DAsync(&copy, stream));
}

inline void run(const RankPlan& plan, Scheme scheme, size_t elementSize, int replicas, void* buffer, void* sendScratch,
                void* receiveScratch, ncclComm_t parent, ncclComm_t replicaComm, cudaStream_t stream) {
  auto* bytes = static_cast<char*>(buffer);
  auto* sendStage = static_cast<char*>(sendScratch);
  auto* recvStage = static_cast<char*>(receiveScratch);
  // All packing precedes the grouped P2P operations on the SAME caller stream.
  for (const auto& op : plan.sends) {
    if (!op.view.contiguous()) {
      copyRectangle(buffer, sendStage + op.scratchOffset, op.view, elementSize, true, stream);
    }
  }
  if (!plan.sends.empty() || !plan.receives.empty()) {
    NCCLCHECK(ncclGroupStart());
    for (const auto& op : plan.sends) {
      const void* source =
        op.view.contiguous() ? bytes + op.view.linearOffset() * elementSize : sendStage + op.scratchOffset;
      NCCLCHECK(ncclSend(source, op.bytes, ncclUint8, op.peer, parent, stream));
    }
    for (const auto& op : plan.receives) {
      void* destination =
        op.view.contiguous() ? bytes + op.view.linearOffset() * elementSize : recvStage + op.scratchOffset;
      NCCLCHECK(ncclRecv(destination, op.bytes, ncclUint8, op.peer, parent, stream));
    }
    NCCLCHECK(ncclGroupEnd());
  }
  for (const auto& op : plan.receives) {
    if (!op.view.contiguous()) {
      copyRectangle(buffer, recvStage + op.scratchOffset, op.view, elementSize, false, stream);
    }
  }
  // Parent P2P completion -> unpack -> replica collective is stream ordered.
  // Root is replica index zero within EACH same-shard replica communicator.
  if (plan.replicaIndex >= 0 && replicas > 1) {
    if (scheme == Scheme::StripedAllGather) {
      NCCLCHECK(ncclAllGather(bytes + plan.stripeOffset, buffer, plan.stripeBytes, ncclUint8, replicaComm, stream));
    } else {
      NCCLCHECK(ncclBroadcast(buffer, buffer, plan.destinationBytes, ncclUint8, 0, replicaComm, stream));
    }
  }
}

} // namespace ncclHost
