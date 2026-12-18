// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <vector>
#include "reshard_types.h"

struct HostPackOp {
  int peer = -1;
  ncclReshardTransferPlan copy{}; // Byte offsets/strides, reused CE geometry.
  size_t bytes = 0;
  size_t scratchOffset = 0;
  bool direct = false;
};

struct HostPackPlan {
  std::vector<HostPackOp> sends, receives, packs;
  size_t sendScratch = 0, receiveScratch = 0, destinationBytes = 0;
  size_t stripeBytes = 0, stripeOffset = 0;
  int replicas = 1, destinationShard = -1, replica = -1;
  bool allGather = false;
};

inline std::vector<size_t> hostPackTopologyKey(const ncclDistTensor_t* tensor) {
  std::vector<size_t> key{static_cast<size_t>(tensor->mesh->startRank)};
  for (int axis = 0; axis < NCCL_RESHARD_MESH_NDIMS; ++axis) {
    key.push_back(tensor->mesh->dims[axis]);
    key.push_back(tensor->placements[axis] >= 0 ? 1 : 0);
  }
  return key;
}

// Normalized descriptors, arbitrary two-axis placements, 1D..3D tensor.
// Uneven leading-dimension stripes take a logged HOST-only direct-S/R
// correctness fallback, never the DEVICE transport.
ncclResult_t prepareHostPackPlan(int rank, const ncclDistTensor_t* src, const ncclDistTensor_t* dst,
                                 HostPackPlan* plan);
