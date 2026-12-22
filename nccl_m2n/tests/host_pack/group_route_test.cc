// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Production group recording/replay with CPU-only execution/fusion spies.
#include "reshard_internal.h"
#include "m2n_timeout_stubs.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static std::string detail;
void m2nSetLastError(const char* s) {
  detail = s;
}
const char* ncclM2nGetLastError() {
  return detail.c_str();
}
void m2nClearLastError() {
  detail.clear();
}
const char* ncclGetErrorString(ncclResult_t) {
  return "CPU group spy";
}
struct Call {
  ReshardEntryPoint api;
  ReshardPackBackend backend;
  size_t shape;
};
static std::vector<Call> calls;
static std::vector<ReshardEntryPoint> fusion;

ncclResult_t reshardExecute(ncclM2nHandle_t, ncclComm_t, const ncclDistTensor_t* src, const ncclDistTensor_t*,
                            cudaStream_t, ReshardEntryPoint api) {
  if (!src) {
    m2nSetLastError("missing source");
    return ncclInvalidArgument;
  }
  calls.push_back({api, reshardPackBackendForCall(api), src->localShape[0]});
  return ncclSuccess;
}
ncclResult_t reshardTryExecuteStagingGroup(ncclM2nHandle_t, ncclComm_t, const ncclDistTensor_t*,
                                           const ncclDistTensor_t*, const size_t*, size_t, cudaStream_t,
                                           ReshardEntryPoint api, bool* handled, size_t*) {
  fusion.push_back(api);
  *handled = false; // Exercise production per-entry replay as well as eligibility.
  return ncclSuccess;
}

int main() {
  constexpr auto normal = ReshardEntryPoint::Default;
  constexpr auto window = ReshardEntryPoint::Window;
  size_t shape[1] = {8};
  int dims[2] = {1, 1}, places[2] = {-1, -1};
  ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
  mesh.ndims = 2;
  mesh.dims = dims;
  ncclDistTensor_t tensor = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  tensor.ndims = 1;
  tensor.localShape = shape;
  tensor.mesh = &mesh;
  tensor.placements = places;
  auto comm = reinterpret_cast<ncclComm_t>(16);
  auto enqueue = [&](ReshardEntryPoint api) {
    assert(m2nGroupEnqueueReshard(nullptr, comm, &tensor, &tensor, nullptr, api) == ncclSuccess);
  };
  for (auto backend : {RESHARD_PACK_BACKEND_HOST, RESHARD_PACK_BACKEND_DEVICE}) {
    gReshardPackBackend = backend;
    for (auto sequence :
         {std::vector<ReshardEntryPoint>{normal, window, normal, window, normal},
          std::vector<ReshardEntryPoint>{window, window}, std::vector<ReshardEntryPoint>{normal, normal}}) {
      calls.clear();
      fusion.clear();
      shape[0] = 8;
      assert(ncclM2nGroupStart() == ncclSuccess);
      assert(ncclM2nGroupStart() == ncclSuccess);
      for (auto api : sequence) enqueue(api);
      shape[0] = 99; // Descriptors and intent must survive caller mutation/deferred end.
      assert(ncclM2nGroupEnd() == ncclSuccess && calls.empty());
      assert(ncclM2nGroupEnd() == ncclSuccess);
      assert(calls.size() == sequence.size());
      for (size_t i = 0; i < calls.size(); ++i) {
        assert(calls[i].api == sequence[i] && calls[i].shape == 8);
        assert(calls[i].backend == (sequence[i] == window ? RESHARD_PACK_BACKEND_DEVICE : backend));
      }
      assert(gReshardPackBackend == backend); // No transient or persistent config mutation.
      const bool mixed = sequence.front() != sequence[1];
      assert(fusion.size() == (backend == RESHARD_PACK_BACKEND_HOST && mixed ? 0u : 1u));
      if (!fusion.empty()) assert(fusion.front() == sequence.front());
    }
  }
  assert(ncclM2nGroupStart() == ncclSuccess);
  enqueue(window);
  assert(ncclM2nGroupAbort() == ncclSuccess && !m2nGroupIsActive());
  std::cout << "CPU_WINDOW_GROUP_ROUTE=PASS\n";
}
