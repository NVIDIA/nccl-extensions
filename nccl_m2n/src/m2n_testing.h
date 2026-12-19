/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#ifndef NCCL_M2N_TESTING_H_
#define NCCL_M2N_TESTING_H_
#ifdef NCCL_M2N_TESTING
#include "nccl_m2n.h"
#include <memory>
#include <vector>
// Private inspection hooks, exported only in NCCL_M2N_TESTING builds; not installed.
struct M2nRequestSnapshot {
  bool ready = false, failed = false;
  uint64_t generation = 0;
  ncclMesh_t sourceMesh = NCCL_M2N_MESH_INITIALIZER;
  ncclMesh_t destinationMesh = NCCL_M2N_MESH_INITIALIZER;
  ncclDistTensor_t source = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  ncclDistTensor_t destination = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  std::vector<int> orderedRanks;
  ncclComm_t communicator = nullptr;
  // Copies and moves share owned metadata, never pointers into a live request
  // or the snapshot object's own address. Tensor buffers remain borrowed.
  struct Storage {
    struct Side {
      std::vector<int> dims, placements;
      std::vector<size_t> shape;
      ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
    };
    Side source, destination;
  };
  std::shared_ptr<Storage> storage;
};
NCCL_M2N_API ncclResult_t m2nTestRequestSnapshot(ncclM2nReshardRequest_t, M2nRequestSnapshot*);
NCCL_M2N_API ncclResult_t m2nTestConnectorSnapshot(ncclM2nConnector_t, uint64_t*, size_t*, size_t*);
// Participant communicators retained until the shared runtime is finalized.
NCCL_M2N_API size_t m2nTestRetiredCommunicatorCount();
#endif // NCCL_M2N_TESTING
#endif // NCCL_M2N_TESTING_H_
