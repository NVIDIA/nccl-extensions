/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#ifndef NCCL_M2N_BENCH_PERSISTENT_RESHARD_H_
#define NCCL_M2N_BENCH_PERSISTENT_RESHARD_H_

#include "nccl_m2n.h"

// The benchmark mesh is [replica, shard], with shard varying fastest.
// Only this rank's endpoint is registered; no remote mesh or placement.
static inline ncclResult_t benchPersistentReshardInit(ncclM2nConnector_t connector, const char* name,
    void* buffer, const size_t* localShape, int ndims, int shardDim,
    int sideRank, int shardCount, bool source, ncclM2nReshardRequest_t* request) {
  ncclM2nTensorShard_t shards[3] = {{0, 1}, {0, 1}, {0, 1}};
  shards[shardDim] = {static_cast<uint32_t>(sideRank % shardCount), static_cast<uint32_t>(shardCount)};
  ncclM2nTensor_t local = NCCL_M2N_TENSOR_INITIALIZER;
  local.dataPtr = buffer;
  local.localShape = localShape;
  local.ndims = ndims;
  local.dtype = ncclInt8;
  ncclM2nReshardTensorInputs_t inputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
  inputs.tensorName = name; inputs.tensor = &local; inputs.shard = shards;
  return ncclM2nReshardInit(connector, &inputs,
      source ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION, request);
}
#endif
