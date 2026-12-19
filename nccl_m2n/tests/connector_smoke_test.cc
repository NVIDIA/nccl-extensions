/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include "m2n_connector.h"
#include "reshard_internal.h"
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#ifdef M2N_CONNECTOR_SMOKE_MPI
#include <mpi.h>
#endif

namespace {
thread_local int testRank = -1;
[[noreturn]] void fail(const char* call) {
  std::fprintf(stderr, "CONNECTOR_SMOKE_FAIL rank=%d call=%s detail=%s\n", testRank, call, ncclM2nGetLastError());
#ifdef M2N_CONNECTOR_SMOKE_MPI
  MPI_Abort(MPI_COMM_WORLD, 1);
#endif
  std::abort();
}
#define REQUIRE(condition) do { if (!(condition)) fail(#condition); } while (0)
#define CUDA_OK(call) REQUIRE((call) == cudaSuccess)

void ready(ncclComm_t comm) {
  ncclResult_t status;
  do {
    REQUIRE(ncclCommGetAsyncError(comm, &status) == ncclSuccess);
    REQUIRE(status == ncclSuccess || status == ncclInProgress);
    std::this_thread::yield();
  } while (status == ncclInProgress);
}
void ncclOk(ncclResult_t result) { REQUIRE(result == ncclSuccess || result == ncclInProgress); }

class Barrier {
 public:
  explicit Barrier(int count) : count_(count) {}
  void wait() {
#ifdef M2N_CONNECTOR_SMOKE_MPI
    REQUIRE(MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS);
#else
    std::unique_lock<std::mutex> lock(mutex_);
    const int previous = generation_;
    if (++waiting_ == count_) { waiting_ = 0; ++generation_; condition_.notify_all(); }
    else condition_.wait(lock, [&] { return generation_ != previous; });
#endif
  }
 private:
  int count_;
  int waiting_ = 0;
  int generation_ = 0;
  std::mutex mutex_;
  std::condition_variable condition_;
};

// MPI processes each have private environments. Local threads coordinate a
// single env writer so there is no setenv/getenv race during library calls.
void setTestEnv(Barrier& barrier, const char* name, const char* value) {
  barrier.wait();
#ifdef M2N_CONNECTOR_SMOKE_MPI
  const bool writer = true;
#else
  const bool writer = testRank == 0;
#endif
  if (writer) REQUIRE(value ? setenv(name, value, 1) == 0 : unsetenv(name) == 0);
  barrier.wait();
}

void parentStillWorks(ncclComm_t comm, int ranks, int device) {
  // Deliberately no barrier before parent work: connector retirement must
  // coordinate local CUDA reclamation before any hosted rank returns.
  CUDA_OK(cudaSetDevice(device));
  int* buffer = nullptr;
  CUDA_OK(cudaMalloc(&buffer, sizeof(int)));
  int value = testRank + 1;
  CUDA_OK(cudaMemcpy(buffer, &value, sizeof(value), cudaMemcpyHostToDevice));
  cudaStream_t stream;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  ncclOk(ncclGroupStart());
  ncclOk(ncclAllReduce(buffer, buffer, 1, ncclInt32, ncclSum, comm, stream));
  ncclOk(ncclGroupEnd());
  ready(comm);
  CUDA_OK(cudaStreamSynchronize(stream));
  CUDA_OK(cudaMemcpy(&value, buffer, sizeof(value), cudaMemcpyDeviceToHost));
  REQUIRE(value == ranks * (ranks + 1) / 2);
  CUDA_OK(cudaFree(buffer));
  CUDA_OK(cudaStreamDestroy(stream));
}

void testTransport(ncclM2nConnector_t connector, int rank, int ranks, int device) {
  CUDA_OK(cudaSetDevice(device));
  M2nConnectorState* c;
  { M2nApiLock lock; c = m2nFindConnector(connector); }
  REQUIRE(c);
  for (int pass = 0; pass < 2; ++pass) {
    const size_t bytes = pass == 0 && rank != 0 ? static_cast<size_t>(rank + 1) * 70001 : 0;
    std::vector<unsigned char> payload(bytes, static_cast<unsigned char>(rank + 7));
    M2nRegistrationSeal seal{42, static_cast<uint64_t>(rank), bytes};
    std::vector<M2nRegistrationSeal> seals(ranks);
    REQUIRE(m2nConnectorAllGather(*c, &seal, seals.data(), sizeof(seal)) == ncclSuccess);
    std::vector<uint64_t> sizes(ranks);
    std::vector<std::vector<unsigned char>> received;
    if (rank == 0) received.resize(ranks);
    for (int peer = 0; peer < ranks; ++peer) {
      REQUIRE(seals[peer].generation == 42 && seals[peer].records == static_cast<uint64_t>(peer));
      sizes[peer] = seals[peer].bytes;
      REQUIRE(sizes[peer] == (pass == 0 && peer != 0 ? static_cast<size_t>(peer + 1) * 70001 : 0));
      if (rank == 0) received[peer].resize(sizes[peer]);
    }
    bool failed = true;
    REQUIRE(m2nConnectorGather(*c, payload, sizes, &received, &failed) == ncclSuccess && !failed);
    if (rank == 0) for (int peer = 0; peer < ranks; ++peer)
      for (auto byte : received[peer]) REQUIRE(byte == static_cast<unsigned char>(peer + 7));
    std::vector<unsigned char> broadcast(140003, rank == 0 ? 91 : 0);
    REQUIRE(m2nConnectorBroadcast(*c, 0, broadcast.data(), broadcast.size()) == ncclSuccess);
    for (auto byte : broadcast) REQUIRE(byte == 91);
    REQUIRE(rank == 0 || c->inboxBytes == 0);  // No receive arena on nonleaders.
  }
}

void run(ncclM2nHandle_t handle, ncclComm_t comm, int rank, int ranks, int device,
         int devices, bool inject, Barrier& barrier) {
  testRank = rank;
  ncclM2nConnector_t previous = nullptr;
  // Entry on a different current device verifies selection and restoration.
  const int callerDevice = (device + 1) % devices;
  for (int cycle = 0; cycle < 3; ++cycle) {
    CUDA_OK(cudaSetDevice(callerDevice));
    ncclM2nConnector_t connector = nullptr;
    // Also exercise the library's supported default handle convention.
    REQUIRE(ncclM2nGetConnectorFromComm(cycle == 1 ? nullptr : handle, comm, &connector) == ncclSuccess);
    REQUIRE(connector && connector != previous);
    if (cycle == 0) testTransport(connector, rank, ranks, device);
    CUDA_OK(cudaSetDevice(callerDevice));
    int current;
    CUDA_OK(cudaGetDevice(&current));
    REQUIRE(current == callerDevice);
    REQUIRE(ncclM2nConnectorDestroy(connector) == ncclSuccess);
    CUDA_OK(cudaGetDevice(&current));
    REQUIRE(current == callerDevice);
    REQUIRE(ncclM2nConnectorDestroy(connector) == ncclInvalidArgument);
    previous = connector;
    parentStillWorks(comm, ranks, device);
    barrier.wait();
  }
  REQUIRE(ncclM2nConnectorDestroy(nullptr) == ncclInvalidArgument);

  // Argument rejection on one rank must reach every peer and clear outputs.
  ncclM2nConnector_t output = reinterpret_cast<ncclM2nConnector_t>(uintptr_t{123});
  REQUIRE(ncclM2nGetConnectorFromComm(handle, comm, rank == 0 ? nullptr : &output) == ncclInvalidArgument);
  if (rank != 0) REQUIRE(output == nullptr);
  parentStillWorks(comm, ranks, device);
  output = reinterpret_cast<ncclM2nConnector_t>(uintptr_t{123});
  auto badHandle = reinterpret_cast<ncclM2nHandle_t>(~uintptr_t{0});
  REQUIRE(ncclM2nGetConnectorFromComm(rank == 0 ? badHandle : handle, comm, &output) == ncclInvalidArgument);
  REQUIRE(output == nullptr);
  parentStillWorks(comm, ranks, device);

  if (inject) {
    for (const char* stage : {"state", "local-peers", "arenas", "handshake"}) {
      setTestEnv(barrier, "NCCL_M2N_TEST_CONNECTOR_FAIL", stage);
      output = reinterpret_cast<ncclM2nConnector_t>(uintptr_t{123});
      const auto expected = !std::strcmp(stage, "handshake") ? ncclInvalidUsage : ncclSystemError;
      REQUIRE(ncclM2nGetConnectorFromComm(handle, comm, &output) == expected);
      REQUIRE(output == nullptr);
      setTestEnv(barrier, "NCCL_M2N_TEST_CONNECTOR_FAIL", nullptr);
      // Recoverable failures must not damage the caller's communicator.
      parentStillWorks(comm, ranks, device);
      REQUIRE(ncclM2nGetConnectorFromComm(handle, comm, &output) == ncclSuccess);
      REQUIRE(ncclM2nConnectorDestroy(output) == ncclSuccess);
    }
  }
  barrier.wait();
  if (rank == 0) std::printf("CONNECTOR_SMOKE_PASS ranks=%d failure_injection=%d\n", ranks, inject ? 1 : 0);
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef M2N_CONNECTOR_SMOKE_MPI
  REQUIRE(MPI_Init(&argc, &argv) == MPI_SUCCESS);
#endif
  bool blocking = true, inject = false;
  int requestedRanks = 4;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--nonblocking")) blocking = false;
    else if (!std::strcmp(argv[i], "--inject-failures")) inject = true;
    else if (!std::strcmp(argv[i], "--ranks") && i + 1 < argc) requestedRanks = std::atoi(argv[++i]);
    else fail("arguments");
  }
  int devices;
  CUDA_OK(cudaGetDeviceCount(&devices));
  ncclUniqueId id;
  ncclM2nHandle_t handle;
  REQUIRE(ncclM2nInit(&handle, nullptr) == ncclSuccess);
#ifdef M2N_CONNECTOR_SMOKE_MPI
  int rank, ranks;
  REQUIRE(MPI_Comm_rank(MPI_COMM_WORLD, &rank) == MPI_SUCCESS);
  REQUIRE(MPI_Comm_size(MPI_COMM_WORLD, &ranks) == MPI_SUCCESS);
  testRank = rank;
  MPI_Comm local;
  REQUIRE(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local) == MPI_SUCCESS);
  int device;
  REQUIRE(MPI_Comm_rank(local, &device) == MPI_SUCCESS);
  REQUIRE(devices > device);
  CUDA_OK(cudaSetDevice(device));
  if (rank == 0) ncclOk(ncclGetUniqueId(&id));
  REQUIRE(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS);
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = blocking ? 1 : 0;
  ncclComm_t comm;
  ncclOk(ncclCommInitRankConfig(&comm, ranks, id, rank, &config));
  ready(comm);
  Barrier barrier(ranks);
  run(handle, comm, rank, ranks, device, devices, inject, barrier);
  ncclOk(ncclCommFinalize(comm)); ready(comm);
  ncclOk(ncclCommDestroy(comm));
  REQUIRE(MPI_Comm_free(&local) == MPI_SUCCESS);
  REQUIRE(ncclM2nFinalize(handle) == ncclSuccess);
  REQUIRE(ncclM2nFinalize(nullptr) == ncclSuccess);
  REQUIRE(MPI_Finalize() == MPI_SUCCESS);
  (void)requestedRanks;
#else
  REQUIRE(requestedRanks > 0 && requestedRanks <= devices);
  ncclOk(ncclGetUniqueId(&id));
  Barrier barrier(requestedRanks);
  std::vector<std::thread> workers;
  for (int rank = 0; rank < requestedRanks; ++rank) workers.emplace_back([&, rank] {
    testRank = rank;
    CUDA_OK(cudaSetDevice(rank));
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.blocking = blocking ? 1 : 0;
    ncclComm_t comm;
    ncclOk(ncclCommInitRankConfig(&comm, requestedRanks, id, rank, &config));
    ready(comm);
    run(handle, comm, rank, requestedRanks, rank, devices, inject, barrier);
    ncclOk(ncclCommFinalize(comm)); ready(comm);
    ncclOk(ncclCommDestroy(comm));
  });
  for (auto& worker : workers) worker.join();
  REQUIRE(ncclM2nFinalize(handle) == ncclSuccess);
  REQUIRE(ncclM2nFinalize(nullptr) == ncclSuccess);
#endif
}
