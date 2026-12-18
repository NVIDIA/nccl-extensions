// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include "reshard_types.h"
#include "reshard_internal.h"

struct PackStagingEventGuard {
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;

  ~PackStagingEventGuard() {
    if (comm != nullptr) {
      NCCL_M2N_CHECK_WARN(packStagingRecordEvent(comm, stream));
    }
  }

  void arm(ncclComm_t guardedComm, cudaStream_t guardedStream) {
    comm = guardedComm;
    stream = guardedStream;
  }

  ncclResult_t record() {
    ncclResult_t result = packStagingRecordEvent(comm, stream);
    if (result == ncclSuccess) {
      comm = nullptr;
    }
    return result;
  }
};

// Common row-major CE copy geometry for HOST and DEVICE PACK. The plan is in
// bytes; nullptr strides designate the packed, contiguous side.
static inline cudaMemcpy3DParms packBuildCopy(void* srcPtr, void* dstPtr, const ncclReshardTransferPlan& plan,
                                              const size_t* srcStrides /* nullable: contig */,
                                              const size_t* dstStrides /* nullable: contig */) {
  const size_t width = plan.innerSize;
  size_t height = 1;
  size_t depth = 1;
  if (plan.numOuterLoops == 1) {
    height = plan.outerCounts[0];
  } else if (plan.numOuterLoops >= 2) {
    height = plan.outerCounts[1];
    depth = plan.outerCounts[0];
  }

  size_t srcPitch = width;
  size_t srcSliceHeight = height;
  if (srcStrides != nullptr) {
    srcPitch = (plan.numOuterLoops >= 1) ? srcStrides[plan.numOuterLoops - 1] : width;
    srcSliceHeight = (depth > 1 && srcStrides[1] > 0) ? srcStrides[0] / srcStrides[1] : height;
  }
  size_t dstPitch = width;
  size_t dstSliceHeight = height;
  if (dstStrides != nullptr) {
    dstPitch = (plan.numOuterLoops >= 1) ? dstStrides[plan.numOuterLoops - 1] : width;
    dstSliceHeight = (depth > 1 && dstStrides[1] > 0) ? dstStrides[0] / dstStrides[1] : height;
  }

  cudaMemcpy3DParms copy = {};
  copy.kind = cudaMemcpyDeviceToDevice;
  copy.srcPtr = make_cudaPitchedPtr(srcPtr, srcPitch, width, srcSliceHeight);
  copy.dstPtr = make_cudaPitchedPtr(dstPtr, dstPitch, width, dstSliceHeight);
  copy.extent = make_cudaExtent(width, height, depth);
  return copy;
}
