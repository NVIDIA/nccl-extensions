/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#ifndef NCCL_M2N_REQUEST_H_
#define NCCL_M2N_REQUEST_H_
#include "m2n_connector.h"
#include "m2n_tensor_directory.h"
#include <array>
struct M2nPreparedRequest {
  M2nPreparedRequest() = default;
  M2nPreparedRequest(const M2nPreparedRequest&) = delete;
  M2nPreparedRequest& operator=(const M2nPreparedRequest&) = delete;
  m2n::TensorPlan plan;
  M2nTensorCommunicator* communicator = nullptr;  // Connector owns cache until destruction.
  // The adapter lowers each side to two mesh axes: replica and shard.
  // Shape pointers refer to the vectors owned by plan; the unique_ptr keeps
  // this object and its descriptor backing at stable addresses.
  std::array<int, 2> sourceMeshDims{}, destinationMeshDims{};
  std::array<int, 2> sourcePlacements{}, destinationPlacements{};
  ncclMesh_t sourceMesh = NCCL_M2N_MESH_INITIALIZER;
  ncclMesh_t destinationMesh = NCCL_M2N_MESH_INITIALIZER;
  ncclDistTensor_t source = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  ncclDistTensor_t destination = NCCL_M2N_DIST_TENSOR_INITIALIZER;
};

enum class M2nRequestPhase { Pending, Ready, InFlight, Failed };
struct M2nRequestState {
  struct M2nConnectorState* connector = nullptr;
  m2n::TensorRegistration registration;
  void* data = nullptr;
  ncclDataType_t dtype = ncclInt8;
  M2nRequestPhase phase = M2nRequestPhase::Pending;
  std::unique_ptr<M2nPreparedRequest> prepared;
  cudaEvent_t completion = nullptr;
};


ncclResult_t m2nPrepareRequests(M2nConnectorState&, bool* transportFailed);
void m2nFinishRegistrationGeneration(M2nConnectorState&, bool success);
#endif
