// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "reshard_internal.h"
#include "m2n_timeout_stubs.h"
#include <cassert>
#include <cstdlib>
#include <iostream>
void m2nSetLastError(const char*) {}
const char* ncclM2nGetLastError() {
  return "CPU config test";
}

int main() {
  unsetenv("NCCL_RESHARD_COPY_ALGORITHM");
  unsetenv("NCCL_RESHARD_PIPE_NET_MODE");
  resetReshardRuntimeConfig();
  applyReshardEnv();
  assert(gReshardCopyAlgorithm == RESHARD_COPY_ALGO_PACK);
  assert(gReshardPackBackend == RESHARD_PACK_BACKEND_HOST);
  assert(reshardPackBackendForCall(ReshardEntryPoint::Default) == RESHARD_PACK_BACKEND_HOST);
  assert(reshardPackBackendForCall(ReshardEntryPoint::Window) == RESHARD_PACK_BACKEND_DEVICE);
  assert(gReshardPackBackend == RESHARD_PACK_BACKEND_HOST);
  assert(gReshardPipeNetMode == RESHARD_PIPE_NET_DEVICE);
  for (const char* value : {"PACK", "pack"}) {
    gReshardPackBackend = RESHARD_PACK_BACKEND_HOST;
    setenv("NCCL_RESHARD_COPY_ALGORITHM", value, 1);
    applyReshardEnv();
    assert(gReshardCopyAlgorithm == RESHARD_COPY_ALGO_PACK);
    assert(gReshardPackBackend == RESHARD_PACK_BACKEND_DEVICE);
  }
  for (const char* value : {"PACK_HOST", "pack_host"}) {
    gReshardCopyAlgorithm = RESHARD_COPY_ALGO_DIRECT;
    gReshardPackBackend = RESHARD_PACK_BACKEND_DEVICE;
    setenv("NCCL_RESHARD_COPY_ALGORITHM", value, 1);
    applyReshardEnv();
    assert(gReshardCopyAlgorithm == RESHARD_COPY_ALGO_PACK);
    assert(gReshardPackBackend == RESHARD_PACK_BACKEND_HOST);
  }
  for (const char* value : {"DEVICE", "dev", "kernel"}) {
    gReshardPipeNetMode = RESHARD_PIPE_NET_HOST_RMA;
    setenv("NCCL_RESHARD_PIPE_NET_MODE", value, 1);
    applyReshardEnv();
    assert(gReshardPipeNetMode == RESHARD_PIPE_NET_DEVICE);
  }
  for (const char* value : {"HOST_RMA", "host-rma", "hostrma"}) {
    gReshardPipeNetMode = RESHARD_PIPE_NET_DEVICE;
    setenv("NCCL_RESHARD_PIPE_NET_MODE", value, 1);
    applyReshardEnv();
    assert(gReshardPipeNetMode == RESHARD_PIPE_NET_HOST_RMA);
  }
  setenv("NCCL_RESHARD_COPY_ALGORITHM", "invalid", 1);
  for (auto backend : {RESHARD_PACK_BACKEND_HOST, RESHARD_PACK_BACKEND_DEVICE}) {
    gReshardCopyAlgorithm = RESHARD_COPY_ALGO_PACK;
    gReshardPackBackend = backend;
    applyReshardEnv();
    assert(gReshardCopyAlgorithm == RESHARD_COPY_ALGO_PACK && gReshardPackBackend == backend);
  }
  for (const char* value : {"PIPE", "DIRECT"}) {
    setenv("NCCL_RESHARD_COPY_ALGORITHM", value, 1);
    applyReshardEnv();
    assert(gReshardCopyAlgorithm == (value[0] == 'P' ? RESHARD_COPY_ALGO_PIPE : RESHARD_COPY_ALGO_DIRECT));
    assert(gReshardPackBackend == RESHARD_PACK_BACKEND_DEVICE);
  }
  std::cout << "CPU_PACK_PIPE_CONFIG=PASS\n";
}
