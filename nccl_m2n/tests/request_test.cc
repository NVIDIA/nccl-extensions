/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#include "nccl_m2n.h"
#include "m2n_testing.h"
#include "reshard_internal.h"
#include <cuda.h>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <utility>
#include <vector>
#ifdef M2N_REQUEST_MPI
#include <mpi.h>
#endif

namespace {
thread_local int rank = -1;
int gWaitTimeoutMs = 0;  // --wait-timeout: the handle's call timeout, MPI only
[[noreturn]] void fail(const char* call, int line) {
  std::fprintf(stderr, "REQUEST_FAIL rank=%d line=%d call=%s detail=%s\n", rank, line, call, ncclM2nGetLastError());
#ifdef M2N_REQUEST_MPI
  MPI_Abort(MPI_COMM_WORLD, 1);
#endif
  std::abort();
}
#define REQUIRE(x) do { if (!(x)) fail(#x, __LINE__); } while (0)
void ready(ncclComm_t comm) {
  ncclResult_t result;
  do {
    REQUIRE(ncclCommGetAsyncError(comm, &result) == ncclSuccess);
    REQUIRE(result == ncclSuccess || result == ncclInProgress);
    std::this_thread::yield();
  } while (result == ncclInProgress);
}
struct LocalTensor {
  int dimension, coordinate, count;
  bool source;
  std::array<size_t, 2> shape;
  std::vector<int> host;
  int* data = nullptr;
  ncclM2nReshardRequest_t request = nullptr;
  explicit LocalTensor(int ranks, bool alternate = false) {
    source = rank < ranks / 2;
    count = source ? ranks / 2 : ranks - ranks / 2;
    coordinate = source ? rank : rank - ranks / 2;
    dimension = source == alternate ? 1 : 0;
    shape = {16, 16}; shape[dimension] /= count;
    host.resize(shape[0] * shape[1]);
  }
  int value(size_t i, int iteration) const {
    const size_t row = i / shape[1] + (dimension == 0 ? coordinate * shape[0] : 0);
    const size_t col = i % shape[1] + (dimension == 1 ? coordinate * shape[1] : 0);
    return static_cast<int>(row * 16 + col) + iteration * 1000;
  }
  ncclM2nTensor_t descriptor(ncclM2nTensorShard_t* shards) {
    shards[0] = shards[1] = {0, 1};
    shards[dimension] = {static_cast<uint32_t>(coordinate), static_cast<uint32_t>(count)};
    ncclM2nTensor_t local = NCCL_M2N_TENSOR_INITIALIZER;
    local.dataPtr = data; local.localShape = shape.data();
    local.ndims = 2; local.dtype = ncclInt32;
    return local;
  }
  void init(ncclM2nConnector_t connector, const char* name) {
    ncclM2nTensorShard_t shards[2]; auto local = descriptor(shards);
    ncclM2nReshardTensorInputs_t inputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
    inputs.tensorName = name; inputs.tensor = &local; inputs.shard = shards;
    REQUIRE(ncclM2nReshardInit(connector, &inputs, source ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION,
                              &request) == ncclSuccess);
    // Descriptor and shard storage die here; Init must have copied them.
  }
  void fill(int iteration, cudaStream_t stream) {
    if (source) {
      for (size_t i = 0; i < host.size(); ++i) host[i] = value(i, iteration);
      REQUIRE(cudaMemcpyAsync(data, host.data(), host.size() * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    } else REQUIRE(cudaMemsetAsync(data, 0xa5, host.size() * sizeof(int), stream) == cudaSuccess);
  }
  void verify(int iteration) {
    if (source) return;
    REQUIRE(cudaMemcpy(host.data(), data, host.size() * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < host.size(); ++i) REQUIRE(host[i] == value(i, iteration));
  }
  void execute(int iteration, cudaStream_t stream) {
    fill(iteration, stream);
    REQUIRE(ncclM2nReshardStart(request, stream) == ncclSuccess);
    REQUIRE(ncclM2nReshardWait(request) == ncclSuccess);
    verify(iteration);
  }
};

// This mode runs in independent MPI processes: environment overrides and runtime
// configuration are never changed concurrently by local GPU threads.
#ifdef M2N_REQUEST_MPI
void prerequisites(ncclM2nHandle_t handle, ncclComm_t parent, int ranks) {
  const auto algorithm = gReshardCopyAlgorithm;
  const auto netMode = gReshardPipeNetMode;
  REQUIRE(setenv("NCCL_M2N_TEST_PIPE_HOST_RMA_OVERRIDE", "version-query-error", 1) == 0);
  for (auto copy : {RESHARD_COPY_ALGO_DIRECT, RESHARD_COPY_ALGO_PACK, RESHARD_COPY_ALGO_PIPE}) {
    gReshardCopyAlgorithm = copy;
    for (auto mode : {RESHARD_PIPE_NET_DEVICE, RESHARD_PIPE_NET_HOST_RMA}) {
      if (copy == RESHARD_COPY_ALGO_PIPE && mode == RESHARD_PIPE_NET_HOST_RMA) continue;
      gReshardPipeNetMode = mode;
      bool unsupported = true;
      // No query may be made for these modes, even with a null communicator.
      REQUIRE(reshardCheckPipeHostRmaPrerequisites(nullptr, &unsupported) == ncclSuccess && !unsupported);
    }
  }
  gReshardCopyAlgorithm = RESHARD_COPY_ALGO_PIPE;
  gReshardPipeNetMode = RESHARD_PIPE_NET_HOST_RMA;

  LocalTensor tensor(ranks);
  REQUIRE(cudaMalloc(&tensor.data, tensor.host.size() * sizeof(int)) == cudaSuccess);
  int meshDims[] = {1, ranks / 2};
  ncclMesh_t sourceMesh = NCCL_M2N_MESH_INITIALIZER, destinationMesh = NCCL_M2N_MESH_INITIALIZER;
  sourceMesh.dims = destinationMesh.dims = meshDims;
  destinationMesh.startRank = ranks / 2;
  size_t sourceShape[] = {16 / static_cast<size_t>(ranks / 2), 16};
  size_t destinationShape[] = {16, 16 / static_cast<size_t>(ranks / 2)};
  int sourcePlacements[] = {NCCL_RESHARD_REPLICATE, NCCL_RESHARD_SHARD(0)};
  int destinationPlacements[] = {NCCL_RESHARD_REPLICATE, NCCL_RESHARD_SHARD(1)};
  ncclDistTensor_t source = NCCL_M2N_DIST_TENSOR_INITIALIZER, destination = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  source.ndims = destination.ndims = 2; sourceMesh.ndims = destinationMesh.ndims = 2;
  source.dtype = destination.dtype = ncclInt32;
  source.mesh = &sourceMesh; source.localShape = sourceShape; source.placements = sourcePlacements;
  destination.mesh = &destinationMesh; destination.localShape = destinationShape;
  destination.placements = destinationPlacements;
  source.dataPtr = tensor.source ? tensor.data : nullptr;
  destination.dataPtr = tensor.source ? nullptr : tensor.data;
  struct Case { const char* injected; ncclResult_t expected; bool unsupported; };
  const Case cases[] = {{"old-version", ncclInvalidUsage, true}, {"unsupported", ncclInvalidUsage, true},
                        {"version-query-error", ncclSystemError, false},
                        {"version-query-in-progress", ncclSystemError, false},
                        {"properties-query-error", ncclSystemError, false},
                        {"properties-query-in-progress", ncclSystemError, false}, {"supported", ncclSuccess, false}};
  for (const auto& test : cases) {
    REQUIRE(setenv("NCCL_M2N_TEST_PIPE_HOST_RMA_OVERRIDE", test.injected, 1) == 0);
    bool unsupported = true;
    REQUIRE(reshardCheckPipeHostRmaPrerequisites(parent, &unsupported) == test.expected);
    REQUIRE(unsupported == test.unsupported);
    // Exercise the legacy entry too. Simulated support must never execute real
    // host RMA on an NCCL installation which may not actually support it.
    if (test.expected != ncclSuccess)
      REQUIRE(ncclReshard(handle, parent, &source, &destination, nullptr) == test.expected);
  }
  REQUIRE(!reshardResourcesNeedQuarantine());
  REQUIRE(unsetenv("NCCL_M2N_TEST_PIPE_HOST_RMA_OVERRIDE") == 0);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess && cudaFree(tensor.data) == cudaSuccess);
  gReshardCopyAlgorithm = algorithm; gReshardPipeNetMode = netMode;
  if (rank == 0) std::puts("REQUEST_PREREQUISITES_PASS bypass,version,capability,query-errors,legacy-entry");
}
#endif

void run(ncclM2nHandle_t handle, ncclComm_t parent, int id, int ranks, int device,
         bool safeRejection, bool executionFailure, bool queryFailure = false) {
  rank = id;
  REQUIRE(cudaSetDevice(device) == cudaSuccess);
  ncclM2nConnector_t connector;
  REQUIRE(ncclM2nGetConnectorFromComm(handle, parent, &connector) == ncclSuccess);
  LocalTensor old(ranks);
  REQUIRE(cudaMalloc(&old.data, old.host.size() * sizeof(int)) == cudaSuccess);
  ncclM2nTensorShard_t shards[2]; auto local = old.descriptor(shards);
  const auto role = old.source ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION;
  ncclM2nReshardRequest_t rejected;
  ncclM2nReshardTensorInputs_t inputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
  inputs.tensorName = "tensor.contiguous"; inputs.tensor = &local; inputs.shard = shards;
  const auto reject = [&](const ncclM2nReshardTensorInputs_t* bad, const char* detail) {
    rejected = reinterpret_cast<ncclM2nReshardRequest_t>(uintptr_t{123});
    REQUIRE(ncclM2nReshardInit(connector, bad, role, &rejected) == ncclInvalidArgument && !rejected);
    REQUIRE(std::strstr(ncclM2nGetLastError(), detail) != nullptr);
  };
  for (unsigned int size = 0; size < sizeof(inputs); ++size) {
    auto bad = inputs; bad.size = size; reject(&bad, "size");
  }
  reject(nullptr, "inputs");
  auto badInputs = inputs;
  badInputs.magic ^= 1; reject(&badInputs, "magic");
  badInputs = inputs; badInputs.tensorName = nullptr; reject(&badInputs, "name");
  badInputs = inputs; badInputs.tensorName = ""; reject(&badInputs, "name");
  badInputs = inputs; badInputs.tensor = nullptr; reject(&badInputs, "descriptor");
  for (size_t size = 0; size < sizeof(local); ++size) {
    auto bad = local; bad.size = size; badInputs = inputs; badInputs.tensor = &bad;
    reject(&badInputs, "size");
  }
  for (unsigned int magic : {0u, NCCL_M2N_TENSOR_MAGIC ^ 1u}) {
    auto bad = local; bad.magic = magic; badInputs = inputs; badInputs.tensor = &bad;
    reject(&badInputs, "magic");
  }
  badInputs = inputs; badInputs.shard = nullptr; reject(&badInputs, "shards");
  for (auto invalid : {ncclM2nTensorShard_t{0, 0}, ncclM2nTensorShard_t{2, 2}}) {
    auto saved = shards[0]; shards[0] = invalid;
    reject(&inputs, "index < count"); shards[0] = saved;
  }
  static_assert(sizeof(ncclM2nTensorShard_t) == 8, "shards contain only index/count");
  static_assert(NCCL_M2N_API_VERSION == 3u, "current API generation");
  // Current allocations and future tails must both work. Init owns temporary
  // names, shapes and the independently supplied shard metadata.
  for (int variant = 0; !safeRejection && !queryFailure && variant < 2; ++variant) {
    char name[] = "inputs.compat.0"; name[14] += variant;
    auto shapeCopy = old.shape;
    ncclM2nTensorShard_t shardCopy[2] = {shards[0], shards[1]};
    struct FutureLocal { ncclM2nTensor_t local; uint64_t tail; } futureLocal{local, UINT64_MAX};
    struct FutureInputs { ncclM2nReshardTensorInputs_t inputs; uint64_t tail; } futureInputs{inputs, UINT64_MAX};
    futureLocal.local.size = variant ? sizeof(futureLocal) : sizeof(local);
    futureLocal.local.localShape = shapeCopy.data();
    futureInputs.inputs.size = variant ? sizeof(futureInputs) : sizeof(inputs);
    futureInputs.inputs.tensorName = name; futureInputs.inputs.tensor = &futureLocal.local;
    futureInputs.inputs.shard = shardCopy;
    ncclM2nReshardRequest_t compatibility;
    REQUIRE(ncclM2nReshardInit(connector, &futureInputs.inputs, role, &compatibility) == ncclSuccess);
    name[0] = 'X'; shapeCopy[0] = 0; shardCopy[0] = {99, 0};
    REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
    REQUIRE(ncclM2nReshardDestroy(compatibility) == ncclSuccess);
  }
  old.init(connector, "tensor.contiguous");
  REQUIRE(ncclM2nReshardInit(connector, &inputs, role, &rejected) == ncclInvalidUsage && !rejected);
  REQUIRE(ncclM2nReshardDestroy(old.request) == ncclInvalidUsage);
  REQUIRE(ncclM2nReshardStart(old.request, nullptr) == ncclInvalidUsage);
  if (safeRejection || queryFailure) {
    // Only one rank rejects. Other ranks simulate support but never execute
    // host RMA: connector agreement must reject the generation everywhere.
    const char* failure = queryFailure ? "properties-query-error" : "unsupported";
    REQUIRE(setenv("NCCL_M2N_TEST_PIPE_HOST_RMA_OVERRIDE", rank == 0 ? failure : "supported", 1) == 0);
  }
  const auto sync = ncclM2nConnectorSync(connector);
  if (queryFailure) {
    REQUIRE(sync == ncclSystemError);
    REQUIRE(ncclM2nReshardStart(old.request, nullptr) == ncclInvalidUsage);
    REQUIRE(ncclM2nReshardDestroy(old.request) == ncclInvalidUsage);
    REQUIRE(ncclM2nConnectorDestroy(connector) == ncclInvalidUsage);
    if (rank == 0) std::puts("REQUEST_PREREQUISITE_QUERY_FAILURE_PASS collective-failure,teardown-refused");
    return;  // Uncertain connector backing is deliberately retained until exit.
  }
  if (safeRejection) {
    REQUIRE(sync == ncclInvalidUsage);
    M2nRequestSnapshot snapshot;
    REQUIRE(m2nTestRequestSnapshot(old.request, &snapshot) == ncclSuccess && snapshot.failed && !snapshot.ready);
    REQUIRE(ncclM2nReshardStart(old.request, nullptr) == ncclInvalidUsage);
    REQUIRE(!reshardResourcesNeedQuarantine());
    REQUIRE(ncclM2nReshardDestroy(old.request) == ncclSuccess);
    REQUIRE(cudaFree(old.data) == cudaSuccess);
    REQUIRE(ncclM2nConnectorDestroy(connector) == ncclSuccess);
    REQUIRE(unsetenv("NCCL_M2N_TEST_PIPE_HOST_RMA_OVERRIDE") == 0);
    if (rank == 0) std::puts("REQUEST_SAFE_REJECTION_PASS descriptor,failed-request-destruction,buffer-release,connector-destruction,no-quarantine");
    return;
  }
  REQUIRE(sync == ncclSuccess);
  cudaStream_t stream, release;
  REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  REQUIRE(cudaStreamCreateWithFlags(&release, cudaStreamNonBlocking) == cudaSuccess);
  old.fill(0, stream);
  const auto start = ncclM2nReshardStart(old.request, stream);
  if (executionFailure) {
    REQUIRE(start == ncclSystemError && reshardResourcesNeedQuarantine());
    REQUIRE(ncclM2nReshardWait(old.request) == ncclInvalidUsage);
    REQUIRE(ncclM2nReshardDestroy(old.request) == ncclInvalidUsage);
    REQUIRE(ncclM2nConnectorDestroy(connector) == ncclInvalidUsage);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    if (rank == 0) std::puts("REQUEST_FAIL_STOP_PASS after-submission,quarantine,teardown-refused");
    return;  // Uncertain resources deliberately survive until process shutdown.
  }
  REQUIRE(start == ncclSuccess);
  REQUIRE(ncclM2nReshardStart(old.request, stream) == ncclInvalidUsage);
  REQUIRE(ncclM2nReshardDestroy(old.request) == ncclInvalidUsage);
  REQUIRE(ncclM2nReshardWait(old.request) == ncclSuccess); old.verify(0);
  REQUIRE(ncclM2nReshardWait(old.request) == ncclInvalidUsage);
  if (gWaitTimeoutMs > 0) {
    // The stream is blocked before Start, so the completion never fires: Wait must end at its deadline.
    int* gate;
    REQUIRE(cudaMalloc(&gate, sizeof(int)) == cudaSuccess);
    REQUIRE(cudaMemset(gate, 0, sizeof(int)) == cudaSuccess);
    REQUIRE(cuStreamWaitValue32(reinterpret_cast<CUstream>(stream), reinterpret_cast<CUdeviceptr>(gate), 1, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS);
    old.fill(1, stream);
    REQUIRE(ncclM2nReshardStart(old.request, stream) == ncclSuccess);
    const auto waited = std::chrono::steady_clock::now();
    REQUIRE(ncclM2nReshardWait(old.request) == ncclTimeout);
    REQUIRE(std::chrono::steady_clock::now() - waited >= std::chrono::milliseconds(gWaitTimeoutMs));
    REQUIRE(std::strstr(ncclM2nGetLastError(), "persistent request to complete") != nullptr);
    REQUIRE(reshardResourcesNeedQuarantine());
    REQUIRE(ncclM2nReshardStart(old.request, stream) == ncclTimeout);  // M2N is terminal: every later call fails fast
    REQUIRE(cuStreamWriteValue32(reinterpret_cast<CUstream>(release), reinterpret_cast<CUdeviceptr>(gate), 1, 0) == CUDA_SUCCESS);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);  // every rank released its gate, so the transfer can finish
    if (rank == 0) std::puts("REQUEST_WAIT_TIMEOUT_PASS deadline,quarantine,failed-request");
    return;  // M2N is terminal: resources deliberately survive until process shutdown.
  }
  old.execute(1, stream);
  int* flag;
  REQUIRE(cudaMalloc(&flag, sizeof(int)) == cudaSuccess);
  REQUIRE(cudaMemsetAsync(flag, 0, sizeof(int), stream) == cudaSuccess);
  old.fill(2, stream);
  REQUIRE(ncclM2nReshardStart(old.request, stream) == ncclSuccess);
  REQUIRE(cuStreamWaitValue32(reinterpret_cast<CUstream>(stream), reinterpret_cast<CUdeviceptr>(flag), 1, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS);
  REQUIRE(ncclM2nReshardWait(old.request) == ncclSuccess);
  REQUIRE(cudaStreamQuery(stream) == cudaErrorNotReady);
  REQUIRE(cuStreamWriteValue32(reinterpret_cast<CUstream>(release), reinterpret_cast<CUdeviceptr>(flag), 1, 0) == CUDA_SUCCESS);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  old.verify(2); REQUIRE(cudaFree(flag) == cudaSuccess);
  LocalTensor changed(ranks, true); changed.data = old.data;
  changed.init(connector, "tensor.contiguous");
  old.fill(3, stream);
  REQUIRE(ncclM2nReshardStart(old.request, stream) == ncclSuccess);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclInvalidUsage);
  REQUIRE(ncclM2nReshardWait(old.request) == ncclSuccess); old.verify(3);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  changed.execute(4, stream);
  REQUIRE(ncclM2nReshardDestroy(old.request) == ncclSuccess);
  REQUIRE(ncclM2nReshardDestroy(changed.request) == ncclSuccess);
  REQUIRE(ncclM2nReshardDestroy(old.request) == ncclInvalidArgument);
  // Prove caller allocations can go away while the connector and backend caches
  // remain alive, then execute another tensor through the cached communicator.
  REQUIRE(cudaFree(old.data) == cudaSuccess);
  LocalTensor replacement(ranks);
  int* guard;
  REQUIRE(cudaMalloc(&guard, replacement.host.size() * sizeof(int)) == cudaSuccess);
  REQUIRE(cudaMalloc(&replacement.data, replacement.host.size() * sizeof(int)) == cudaSuccess);
  if (replacement.data == old.data) std::swap(replacement.data, guard);
  REQUIRE(replacement.data != old.data);  // Cached execution must refresh caller addresses.
  replacement.init(connector, "tensor.replacement");
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  replacement.execute(5, stream);
  REQUIRE(ncclM2nReshardDestroy(replacement.request) == ncclSuccess);
  REQUIRE(cudaFree(replacement.data) == cudaSuccess && cudaFree(guard) == cudaSuccess);
  REQUIRE(ncclM2nConnectorDestroy(connector) == ncclSuccess);
  REQUIRE(m2nTestRetiredCommunicatorCount() >= 1);
  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess && cudaStreamDestroy(release) == cudaSuccess);
  if (rank == 0) std::puts("REQUEST_PASS abi,generations,event-completion,buffer-release,cached-comm-reuse,retirement");
}
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef M2N_REQUEST_MPI
  REQUIRE(MPI_Init(&argc, &argv) == MPI_SUCCESS);
#endif
  bool safe = false, failure = false, checkPrerequisites = false, queryFailure = false;
  int requestedRanks = 4;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--safe-rejection")) safe = true;
    else if (!std::strcmp(argv[i], "--execution-failure")) failure = true;
    else if (!std::strcmp(argv[i], "--prerequisites")) checkPrerequisites = true;
    else if (!std::strcmp(argv[i], "--query-failure")) queryFailure = true;
    else if (!std::strcmp(argv[i], "--wait-timeout")) gWaitTimeoutMs = 2000;
    else if (!std::strcmp(argv[i], "--ranks") && i + 1 < argc) requestedRanks = std::atoi(argv[++i]);
    else REQUIRE(false);
  }
  ncclM2nHandle_t handle;
  ncclM2nConfig_t config = NCCL_M2N_CONFIG_INITIALIZER;
  if (gWaitTimeoutMs > 0) config.timeoutMs = gWaitTimeoutMs;  // else inherit NCCL_M2N_TIMEOUT_MS, as before
  REQUIRE(ncclM2nInit(&handle, &config) == ncclSuccess);
  ncclUniqueId unique;
#ifdef M2N_REQUEST_MPI
  int id, ranks;
  REQUIRE(MPI_Comm_rank(MPI_COMM_WORLD, &id) == MPI_SUCCESS && MPI_Comm_size(MPI_COMM_WORLD, &ranks) == MPI_SUCCESS);
  REQUIRE(ranks >= 2 && ranks % 2 == 0 && 16 % (ranks / 2) == 0);
  MPI_Comm local;
  REQUIRE(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, id, MPI_INFO_NULL, &local) == MPI_SUCCESS);
  int device; REQUIRE(MPI_Comm_rank(local, &device) == MPI_SUCCESS);
  REQUIRE(cudaSetDevice(device) == cudaSuccess);
  if (id == 0) REQUIRE(ncclGetUniqueId(&unique) == ncclSuccess);
  REQUIRE(MPI_Bcast(&unique, sizeof(unique), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS);
  ncclComm_t parent;
  REQUIRE(ncclCommInitRank(&parent, ranks, unique, id) == ncclSuccess);
  rank = id;
  if (checkPrerequisites) prerequisites(handle, parent, ranks);
  else run(handle, parent, id, ranks, device, safe, failure, queryFailure);
  if (!failure && !queryFailure && gWaitTimeoutMs == 0) {
    REQUIRE(ncclM2nFinalize(handle) == ncclSuccess);
    REQUIRE(m2nTestRetiredCommunicatorCount() == 0 && !reshardResourcesNeedQuarantine());
    REQUIRE(ncclCommFinalize(parent) == ncclSuccess); ready(parent);
    REQUIRE(ncclCommDestroy(parent) == ncclSuccess);
    if (id == 0) std::puts("REQUEST_FINALIZE_PASS");
  }
  REQUIRE(MPI_Comm_free(&local) == MPI_SUCCESS && MPI_Finalize() == MPI_SUCCESS);
#else
  REQUIRE(!safe && !failure && !checkPrerequisites && !queryFailure && gWaitTimeoutMs == 0 &&
          requestedRanks >= 2 && requestedRanks % 2 == 0 && 16 % (requestedRanks / 2) == 0);
  REQUIRE(ncclGetUniqueId(&unique) == ncclSuccess);
  std::vector<std::thread> workers;
  std::vector<ncclComm_t> parents(requestedRanks);
  for (int id = 0; id < requestedRanks; ++id) workers.emplace_back([&, id] {
    REQUIRE(cudaSetDevice(id) == cudaSuccess);
    REQUIRE(ncclCommInitRank(&parents[id], requestedRanks, unique, id) == ncclSuccess);
    run(handle, parents[id], id, requestedRanks, id, false, false);
  });
  for (auto& worker : workers) worker.join();
  REQUIRE(ncclM2nFinalize(handle) == ncclSuccess);
  REQUIRE(m2nTestRetiredCommunicatorCount() == 0 && !reshardResourcesNeedQuarantine());
  REQUIRE(ncclGroupStart() == ncclSuccess);
  for (auto parent : parents) REQUIRE(ncclCommFinalize(parent) == ncclSuccess);
  REQUIRE(ncclGroupEnd() == ncclSuccess);
  for (auto parent : parents) { ready(parent); REQUIRE(ncclCommDestroy(parent) == ncclSuccess); }
  std::puts("REQUEST_FINALIZE_PASS local-multi-gpu");
#endif
}
