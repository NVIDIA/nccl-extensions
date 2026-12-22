/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

/* Manual multi-node test: the destination rank of a reshard dies for real
 * (SIGKILL, no cleanup) before the first call, and every surviving rank's call
 * must return instead of hanging or exiting: ncclTimeout from the call timeout,
 * or NCCL's error for the dead peer (remote, or internal from its proxy). The first call's setup runs NCCL host calls that
 * wait for the dead rank.
 *
 * One process per GPU, at least two nodes. Rank 0 is the source mesh, the last
 * rank is the destination mesh, and every rank calls reshard as in the matrix.
 * The communicator is non-blocking, as the call timeout requires. The ranks
 * bootstrap from the srun environment and a shared directory, not from MPI,
 * because an MPI runtime may tear the job down when a rank dies.
 *
 *   PEER_DEATH_DIR=<new empty shared dir> NCCL_RESHARD_COPY_ALGORITHM=PACK \
 *     srun --kill-on-bad-exit=0 -N 2 --ntasks-per-node=4 build/bin/peer_death_test
 *
 * With PACK_HOST, only rank 0 has work, so only rank 0 must fail; the others
 * may return ncclSuccess.
 *
 * Every surviving rank prints "PEER-DEATH PASS" or "PEER-DEATH FAIL". The test
 * passes when the log has no FAIL line and one PASS line per surviving rank.
 * The job exits non-zero because one task is killed. */

#include <signal.h>
#include <strings.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include <cuda_runtime.h>
#include <nccl.h>

#include "nccl_m2n.h"

namespace {

int gRank = -1;
int gSize = 0;
std::string gDir;

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "PEER-DEATH FAIL rank %d: %s (m2n: %s)\n", gRank, what, ncclM2nGetLastError());
  _exit(2);
}

#define CUDA_OK(call) do { if ((call) != cudaSuccess) fail(#call); } while (0)
#define NCCL_OK(call) do { if ((call) != ncclSuccess) fail(#call); } while (0)

std::string path(const std::string& name) { return gDir + "/" + name; }

void touch(const std::string& name) {
  FILE* f = fopen(path(name).c_str(), "w");
  if (f == nullptr) fail("cannot write to PEER_DEATH_DIR");
  fclose(f);
}

bool exists(const std::string& name) { return access(path(name).c_str(), F_OK) == 0; }

void waitFor(const std::string& name, int seconds) {
  for (int i = 0; i < seconds * 20; i++) {
    if (exists(name)) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  fail(("timed out waiting for " + name).c_str());
}

void barrier(const std::string& tag) {
  touch(tag + "." + std::to_string(gRank));
  for (int r = 0; r < gSize; r++) waitFor(tag + "." + std::to_string(r), 120);
}

} // namespace

int main() {
  const char* rankEnv = getenv("SLURM_PROCID");
  const char* sizeEnv = getenv("SLURM_NTASKS");
  const char* localEnv = getenv("SLURM_LOCALID");
  const char* dirEnv = getenv("PEER_DEATH_DIR");
  if (rankEnv == nullptr || sizeEnv == nullptr || localEnv == nullptr || dirEnv == nullptr || dirEnv[0] == '\0') {
    fprintf(stderr, "Run under srun and set PEER_DEATH_DIR to an empty shared directory.\n");
    return 2;
  }
  gRank = atoi(rankEnv);
  gSize = atoi(sizeEnv);
  gDir = dirEnv;
  if (gSize < 2) fail("needs at least 2 ranks");
  alarm(300);
  const int victim = gSize - 1;
  constexpr int kTimeoutMs = 5000;

  const int device = atoi(localEnv);
  CUDA_OK(cudaSetDevice(device));
  ncclUniqueId id;
  if (gRank == 0) {
    NCCL_OK(ncclGetUniqueId(&id));
    FILE* f = fopen(path("uid.tmp").c_str(), "wb");
    if (f == nullptr || fwrite(&id, sizeof(id), 1, f) != 1) fail("cannot write the unique id");
    fclose(f);
    if (rename(path("uid.tmp").c_str(), path("uid").c_str()) != 0) fail("cannot publish the unique id");
  } else {
    waitFor("uid", 120);
    FILE* f = fopen(path("uid").c_str(), "rb");
    if (f == nullptr || fread(&id, sizeof(id), 1, f) != 1) fail("cannot read the unique id");
    fclose(f);
  }
  ncclComm_t comm = nullptr;
  ncclConfig_t commConfig = NCCL_CONFIG_INITIALIZER;
  commConfig.blocking = 0;
  const ncclResult_t initResult = ncclCommInitRankConfig(&comm, gSize, id, gRank, &commConfig);
  if (initResult != ncclSuccess && initResult != ncclInProgress) fail("ncclCommInitRankConfig failed");
  ncclResult_t commState = ncclInProgress;
  do {
    NCCL_OK(ncclCommGetAsyncError(comm, &commState));
  } while (commState == ncclInProgress);
  NCCL_OK(commState);

  ncclM2nConfig_t config = NCCL_M2N_CONFIG_INITIALIZER;
  config.timeoutMs = kTimeoutMs;
  ncclM2nHandle_t handle = nullptr;
  NCCL_OK(ncclM2nInit(&handle, &config));

  constexpr size_t kElems = 4096;
  int meshDims[2] = {1, 1};
  int placements[2] = {NCCL_RESHARD_REPLICATE, NCCL_RESHARD_REPLICATE};
  size_t localShape[1] = {kElems};
  ncclMesh_t mesh[2] = {NCCL_M2N_MESH_INITIALIZER, NCCL_M2N_MESH_INITIALIZER};
  for (int i = 0; i < 2; i++) {
    mesh[i].ndims = 2;
    mesh[i].dims = meshDims;
    mesh[i].startRank = i == 0 ? 0 : victim;
  }
  void* buffer = nullptr;
  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreate(&stream));
  if (gRank == 0 || gRank == victim) CUDA_OK(cudaMalloc(&buffer, kElems));

  auto reshard = [&]() {
    ncclDistTensor_t t[2] = {NCCL_M2N_DIST_TENSOR_INITIALIZER, NCCL_M2N_DIST_TENSOR_INITIALIZER};
    for (int i = 0; i < 2; i++) {
      t[i].dataPtr = (i == 0 && gRank == 0) || (i == 1 && gRank == victim) ? buffer : nullptr;
      t[i].localShape = localShape;
      t[i].ndims = 1;
      t[i].dtype = ncclInt8;
      t[i].mesh = &mesh[i];
      t[i].placements = placements;
    }
    return ncclReshard(handle, comm, &t[0], &t[1], stream);
  };

  barrier("ready");
  if (gRank == victim) {
    touch("dying");
    raise(SIGKILL);
    _exit(137);
  }
  waitFor("dying", 60);
  std::this_thread::sleep_for(std::chrono::seconds(1));

  /* The call runs on a worker thread, so a call that never returns is reported
   * as a failure instead of stalling the test. */
  std::atomic<int> callResult{-1};
  std::string message;  // the call's last error, written before callResult
  const auto start = std::chrono::steady_clock::now();
  std::thread([&] {
    // The current CUDA device is per thread.
    const cudaError_t deviceResult = cudaSetDevice(device);
    const ncclResult_t r = deviceResult == cudaSuccess ? reshard() : ncclUnhandledCudaError;
    message = deviceResult == cudaSuccess ? ncclM2nGetLastError() : cudaGetErrorString(deviceResult);
    callResult.store(static_cast<int>(r));
  }).detach();
  while (callResult.load() < 0 && std::chrono::steady_clock::now() - start < std::chrono::seconds(60)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  const int result = callResult.load();
  const long long elapsedMs =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
  if (result < 0) fail("the first call did not return within 60 s");

  /* PACK_HOST (also the default) runs only the source rank's Send to the dead
   * rank: the other ranks have no work and may succeed. The source must not. */
  /* Any other value, unset or unknown, selects PACK_HOST. */
  const char* algorithm = getenv("NCCL_RESHARD_COPY_ALGORITHM");
  const bool hostPack = algorithm == nullptr ||
                        (strcasecmp(algorithm, "PACK") != 0 && strcasecmp(algorithm, "PIPE") != 0 &&
                         strcasecmp(algorithm, "DIRECT") != 0);
  bool pass = false;
  if (result == static_cast<int>(ncclSuccess)) {
    pass = hostPack && gRank != 0;
  } else if (result == static_cast<int>(ncclRemoteError) || result == static_cast<int>(ncclInternalError)) {
    /* NCCL's error for the dead peer. Its proxy reports a socket the peer
     * closed as ncclInternalError (PACK_HOST's Send). */
    pass = true;
  } else if (result == static_cast<int>(ncclTimeout)) {
    /* Reported after the deadline with its detail, and a later call fails fast:
     * well before a deadline of its own would pass. */
    const auto later = std::chrono::steady_clock::now();
    const bool laterFails = reshard() == ncclTimeout;
    const long long laterMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - later).count();
    pass = elapsedMs >= kTimeoutMs && message.find("did not complete within") != std::string::npos && laterFails &&
           laterMs < kTimeoutMs / 2;
  }
  printf("PEER-DEATH %s rank %d: the first call returned %s after %lld ms (%s)\n", pass ? "PASS" : "FAIL", gRank,
         ncclGetErrorString(static_cast<ncclResult_t>(result)), elapsedMs, message.c_str());
  fflush(stdout);
  _exit(pass ? 0 : 1);
}
