/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
// Use the benchmark's actual JSON parsing, TP placement, and mesh construction
// functions as the oracle. No transfer driver or tensor kernels are included.
#define M2N_MODEL_BENCH_METADATA_ONLY
#include "../benchmarks/reshard_model_bench.cu"
#include "m2n_testing.h"
#include <cuda.h>
#include <cstring>

namespace {
int rank = -1;
const char* testMode = "UNSELECTED";
[[noreturn]] void failure(const char* expression, int line) {
  std::fprintf(stderr, "REQUEST_QWEN_FAIL mode=%s rank=%d line=%d check=%s detail=%s\n", testMode, rank, line, expression, ncclM2nGetLastError());
  MPI_Abort(MPI_COMM_WORLD, 1); std::abort();
}
#define REQUIRE(expr) do { if (!(expr)) failure(#expr, __LINE__); } while (0)
void ready(ncclComm_t comm) {
  ncclResult_t state;
  do { REQUIRE(ncclCommGetAsyncError(comm, &state) == ncclSuccess); } while (state == ncclInProgress);
  REQUIRE(state == ncclSuccess);
}
M2nRequestSnapshot snapshot(ncclM2nReshardRequest_t request) {
  M2nRequestSnapshot s; REQUIRE(m2nTestRequestSnapshot(request, &s) == ncclSuccess); return s;
}
void checkGeometry(ncclM2nReshardRequest_t request, const MeshSpec& source, const MeshSpec& destination,
                   const std::vector<size_t>& srcShape, const std::vector<size_t>& dstShape,
                   const std::vector<int>& ordered, uint64_t generation, bool isSource, void* buffer) {
  const auto s = snapshot(request);
  REQUIRE(s.ready && !s.failed && s.generation == generation);
  REQUIRE(s.sourceMesh.size == sizeof(ncclMesh_t) && s.destinationMesh.size == sizeof(ncclMesh_t));
  REQUIRE(s.sourceMesh.version == NCCL_M2N_API_VERSION && s.destinationMesh.version == NCCL_M2N_API_VERSION);
  REQUIRE(s.source.size == sizeof(ncclDistTensor_t) && s.destination.size == sizeof(ncclDistTensor_t));
  REQUIRE(s.source.version == NCCL_M2N_API_VERSION && s.destination.version == NCCL_M2N_API_VERSION);
  REQUIRE(s.sourceMesh.ndims == 2 && s.destinationMesh.ndims == 2);
  REQUIRE(s.sourceMesh.dims[0] == source.repCount && s.sourceMesh.dims[1] == source.shardCount);
  REQUIRE(s.destinationMesh.dims[0] == destination.repCount && s.destinationMesh.dims[1] == destination.shardCount);
  REQUIRE(s.sourceMesh.startRank == 0);
  REQUIRE(s.destinationMesh.startRank == source.repCount * source.shardCount);
  REQUIRE(s.source.placements[0] == NCCL_RESHARD_REPLICATE && s.destination.placements[0] == NCCL_RESHARD_REPLICATE);
  // Backend canonicalization: fully replicated sides have a unit SHARD(0) axis.
  REQUIRE(s.source.placements[1] == (source.shardTensorDim < 0 ? 0 : source.shardTensorDim));
  REQUIRE(s.destination.placements[1] == (destination.shardTensorDim < 0 ? 0 : destination.shardTensorDim));
  REQUIRE(s.source.ndims == static_cast<int>(srcShape.size()) && s.destination.ndims == static_cast<int>(dstShape.size()));
  for (size_t d = 0; d < srcShape.size(); ++d) {
    REQUIRE(s.source.localShape[d] == srcShape[d]); REQUIRE(s.destination.localShape[d] == dstShape[d]);
  }
  REQUIRE(s.source.dtype == ncclBfloat16 && s.destination.dtype == ncclBfloat16);
  REQUIRE(s.source.dataPtr == (isSource ? buffer : nullptr) && s.destination.dataPtr == (isSource ? nullptr : buffer));
  REQUIRE(s.orderedRanks == ordered && s.communicator);
  int childRank, childCount;
  REQUIRE(ncclCommUserRank(s.communicator, &childRank) == ncclSuccess);
  REQUIRE(ncclCommCount(s.communicator, &childCount) == ncclSuccess);
  auto position = std::find(ordered.begin(), ordered.end(), rank);
  REQUIRE(position != ordered.end() && childRank == position - ordered.begin());
  REQUIRE(childCount == static_cast<int>(ordered.size()));
}
ncclM2nReshardRequest_t init(ncclM2nConnector_t connector, std::string name, std::vector<size_t> shape,
                         int dimension, int count, int coordinate, bool source, void* buffer) {
  std::vector<ncclM2nTensorShard_t> shards(shape.size(), {0, 1});
  if (dimension >= 0) shards[dimension] = {static_cast<uint32_t>(coordinate), static_cast<uint32_t>(count)};
  ncclM2nTensor_t descriptor = NCCL_M2N_TENSOR_INITIALIZER;
  descriptor.dataPtr = buffer;
  descriptor.localShape = shape.data();
  descriptor.ndims = static_cast<int>(shape.size());
  descriptor.dtype = ncclBfloat16;
  ncclM2nReshardRequest_t request;
  ncclM2nReshardTensorInputs_t descriptorInputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
  descriptorInputs.tensorName = name.c_str(); descriptorInputs.tensor = &descriptor; descriptorInputs.shard = shards.data();
  REQUIRE(ncclM2nReshardInit(connector, &descriptorInputs, source ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION, &request) == ncclSuccess);
  // All descriptor storage is destroyed on return, exercising Init's ownership.
  return request;
}
void mark(const char* stage) { if (rank == 0) std::printf("REQUEST_%s_STAGE_PASS %s\n", testMode, stage); }
struct Tensor {
  std::string name;
  std::vector<size_t> global, local;
  std::vector<uint16_t> host;
  int dimension = -1, shards = 1, coordinate = 0, ordinal = 0;
  bool source = false;
  void* data = nullptr;
  ncclM2nReshardRequest_t request = nullptr;
  size_t elements() const { size_t n = 1; for (auto d : local) n *= d; return n; }
};
uint16_t value(const Tensor& t, size_t localIndex, int iteration) {
  size_t globalIndex = 0, stride = 1;
  for (int d = static_cast<int>(t.local.size()) - 1; d >= 0; --d) {
    size_t coordinate = localIndex % t.local[d]; localIndex /= t.local[d];
    if (d == t.dimension) coordinate += t.coordinate * t.local[d];
    globalIndex += coordinate * stride; stride *= t.global[d];
  }
  // Integers 1..127 are exactly representable as BF16. Every source replica
  // uses the same global-coordinate value, independent of its rank.
  float f = static_cast<float>(1 + (globalIndex * 17 + t.ordinal * 13 + iteration * 29) % 127);
  uint32_t bits; std::memcpy(&bits, &f, sizeof(bits)); return static_cast<uint16_t>(bits >> 16);
}
void allocate(Tensor& t) {
  t.host.resize(t.elements()); REQUIRE(cudaMalloc(&t.data, t.elements() * sizeof(uint16_t)) == cudaSuccess);
}
void initialize(ncclM2nConnector_t connector, Tensor& t) {
  std::vector<ncclM2nTensorShard_t> shards(t.local.size(), {0, 1});
  if (t.dimension >= 0) shards[t.dimension] = {static_cast<uint32_t>(t.coordinate), static_cast<uint32_t>(t.shards)};
  ncclM2nTensor_t input = NCCL_M2N_TENSOR_INITIALIZER;
  input.dataPtr = t.data;
  input.localShape = t.local.data();
  input.ndims = static_cast<int>(t.local.size());
  input.dtype = ncclBfloat16;
  ncclM2nReshardTensorInputs_t inputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
  inputs.tensorName = t.name.c_str(); inputs.tensor = &input; inputs.shard = shards.data();
  REQUIRE(ncclM2nReshardInit(connector, &inputs, t.source ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION, &t.request) == ncclSuccess);
}
void fill(Tensor& t, int iteration, cudaStream_t stream) {
  if (t.source) {
    for (size_t i = 0; i < t.host.size(); ++i) t.host[i] = value(t, i, iteration);
    REQUIRE(cudaMemcpyAsync(t.data, t.host.data(), t.host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess);
  } else REQUIRE(cudaMemsetAsync(t.data, 0xa5, t.host.size() * sizeof(uint16_t), stream) == cudaSuccess);
}
void verify(Tensor& t, int iteration) {
  if (t.source) return;
  REQUIRE(cudaMemcpy(t.host.data(), t.data, t.host.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
  for (size_t i = 0; i < t.host.size(); ++i) {
    if (t.host[i] != value(t, i, iteration)) {
      std::fprintf(stderr, "QWEN_DATA_MISMATCH rank=%d tensor=%s iteration=%d index=%zu got=%04x expected=%04x\n",
                   rank, t.name.c_str(), iteration, i, t.host[i], value(t, i, iteration));
      failure("destination element equals global-coordinate BF16 value", __LINE__);
    }
  }
}
void execute(Tensor& t, int iteration, cudaStream_t stream) {
  fill(t, iteration, stream);
  REQUIRE(ncclM2nReshardStart(t.request, stream) == ncclSuccess);
  REQUIRE(ncclM2nReshardWait(t.request) == ncclSuccess);
  verify(t, iteration);
}
void runPrepare(int argc, char** argv) {
  int ranks; REQUIRE(MPI_Comm_size(MPI_COMM_WORLD, &ranks) == MPI_SUCCESS); REQUIRE(ranks == 4);
  REQUIRE(argc == 3 || argc == 4);
  const bool blocking = argc != 4 || std::strcmp(argv[3], "--nonblocking") != 0;
  MPI_Comm local; REQUIRE(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local) == MPI_SUCCESS);
  int device; REQUIRE(MPI_Comm_rank(local, &device) == MPI_SUCCESS); REQUIRE(cudaSetDevice(device) == cudaSuccess);
  ncclUniqueId id;
  if (rank == 0) REQUIRE(ncclGetUniqueId(&id) == ncclSuccess);
  REQUIRE(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS);
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER; config.blocking = blocking ? 1 : 0;
  ncclComm_t parent;
  const auto result = ncclCommInitRankConfig(&parent, ranks, id, rank, &config);
  REQUIRE(result == ncclSuccess || result == ncclInProgress); ready(parent);
  ncclM2nHandle_t handle; REQUIRE(ncclM2nInit(&handle, nullptr) == ncclSuccess);
  ncclM2nConnector_t connector; REQUIRE(ncclM2nGetConnectorFromComm(handle, parent, &connector) == ncclSuccess);
  void* buffer; REQUIRE(cudaMalloc(&buffer, 1024 * 1024) == cudaSuccess);
  std::ifstream systemFile(argv[2]); auto system = json::parse(systemFile);
  const auto train = parseParallelConfig(system.at("train"));
  const auto gen = parseParallelConfig(system.at("generation"));
  REQUIRE(train.numGpus == 2 && gen.numGpus == 2 && train.pp == 1 && gen.pp == 1);
  const auto srcDM = buildDimMapsETP1(train).nonExpert; const auto dstDM = buildDimMap(gen);
  const auto model = loadModelConfig(argv[1]); REQUIRE(!model.empty());
  std::vector<std::string> names; for (const auto& pair : model) names.push_back(pair.first);
  if (rank % 2) std::reverse(names.begin(), names.end());
  std::map<std::string, ncclM2nReshardRequest_t> qwen;
  for (const auto& name : names) {
    const auto& p = model.at(name);
    const auto srcPlacement = getPlacements(name, srcDM, p.shape.size());
    const auto dstPlacement = getPlacements(name, dstDM, p.shape.size());
    const auto srcMesh = buildMeshSpec(srcPlacement, srcDM), dstMesh = buildMeshSpec(dstPlacement, dstDM);
    std::vector<size_t> srcShape, dstShape;
    REQUIRE(computeLocalShape(p.shape, srcDM, srcPlacement, srcShape));
    REQUIRE(computeLocalShape(p.shape, dstDM, dstPlacement, dstShape));
    const bool source = rank < 2; const auto& mesh = source ? srcMesh : dstMesh; const auto& shape = source ? srcShape : dstShape;
    size_t bytes = p.elementSize; for (auto n : shape) bytes *= n; REQUIRE(bytes <= 1024 * 1024);
    qwen[name] = init(connector, name, shape, mesh.shardTensorDim, mesh.shardCount, (rank % 2) % mesh.shardCount, source, buffer);
  }
  // Local duplicate rejection must not insert a sequence gap or remove accepted metadata.
  auto first = qwen.begin(); const auto& firstParam = model.at(first->first);
  auto firstPlacement = getPlacements(first->first, rank < 2 ? srcDM : dstDM, firstParam.shape.size());
  auto firstMesh = buildMeshSpec(firstPlacement, rank < 2 ? srcDM : dstDM);
  std::vector<size_t> firstShape; REQUIRE(computeLocalShape(firstParam.shape, rank < 2 ? srcDM : dstDM, firstPlacement, firstShape));
  std::vector<ncclM2nTensorShard_t> firstShards(firstShape.size(), {0, 1});
  if (firstMesh.shardTensorDim >= 0) firstShards[firstMesh.shardTensorDim] = {static_cast<uint32_t>((rank % 2) % firstMesh.shardCount), static_cast<uint32_t>(firstMesh.shardCount)};
  ncclM2nTensor_t duplicate = NCCL_M2N_TENSOR_INITIALIZER;
  duplicate.dataPtr = buffer;
  duplicate.localShape = firstShape.data();
  duplicate.ndims = static_cast<int>(firstShape.size());
  duplicate.dtype = ncclBfloat16;
  ncclM2nReshardRequest_t rejected = reinterpret_cast<ncclM2nReshardRequest_t>(uintptr_t{999});
  ncclM2nReshardTensorInputs_t duplicateInputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
  duplicateInputs.tensorName = first->first.c_str(); duplicateInputs.tensor = &duplicate; duplicateInputs.shard = firstShards.data();
  REQUIRE(ncclM2nReshardInit(connector, &duplicateInputs, rank < 2 ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION, &rejected) == ncclInvalidUsage && !rejected);
  REQUIRE(ncclM2nReshardDestroy(first->second) == ncclInvalidUsage);
  REQUIRE(!snapshot(first->second).ready);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  int columns = 0, rows = 0, replicated = 0;
  for (const auto& pair : qwen) {
    const auto& p = model.at(pair.first);
    auto sp = getPlacements(pair.first, srcDM, p.shape.size()), dp = getPlacements(pair.first, dstDM, p.shape.size());
    auto sm = buildMeshSpec(sp, srcDM), dm = buildMeshSpec(dp, dstDM);
    std::vector<size_t> ss, ds;
    REQUIRE(computeLocalShape(p.shape, srcDM, sp, ss) && computeLocalShape(p.shape, dstDM, dp, ds));
    checkGeometry(pair.second, sm, dm, ss, ds, {0, 1, 2, 3}, 0, rank < 2, buffer);
    if (sm.shardTensorDim == 0) ++columns; else if (sm.shardTensorDim == 1) ++rows; else ++replicated;
    if (rank == 0) std::printf("QWEN_PARITY_PASS name=%s mesh=[%d,%d] shard_dim=%d normalization=%s\n", pair.first.c_str(), sm.repCount, sm.shardCount, sm.shardTensorDim, sm.shardTensorDim < 0 ? "unit-shard" : "exact");
  }
  REQUIRE(columns && rows && replicated); mark("qwen-benchmark-parity");
  REQUIRE(ncclM2nConnectorDestroy(connector) == ncclInvalidUsage);
  uint64_t generation; size_t cached, rounds;
  REQUIRE(m2nTestConnectorSnapshot(connector, &generation, &cached, &rounds) == ncclSuccess && generation == 1 && cached == 1);

  const std::string changedName = "model.layers.0.self_attn.q_proj.weight";
  REQUIRE(qwen.count(changedName)); const auto retained = snapshot(qwen.at(changedName));
  auto changed = init(connector, changedName, rank < 2 ? std::vector<size_t>{32, 32} : std::vector<size_t>{64, 32}, rank < 2 ? 0 : -1, rank < 2 ? 2 : 1, rank % 2, rank < 2, buffer);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  checkGeometry(changed, {1, 2, 0}, {2, 1, -1}, {32, 32}, {64, 32}, {0, 1, 2, 3}, 1, rank < 2, buffer);
  REQUIRE(snapshot(changed).communicator == retained.communicator);
  REQUIRE(snapshot(qwen.at(changedName)).generation == 0 && snapshot(qwen.at(changedName)).destinationMesh.dims[1] == retained.destinationMesh.dims[1]);
  mark("new-layout-old-request-and-communicator-reuse");
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess); mark("empty-generation");

  ncclM2nReshardRequest_t subset = nullptr;
  if (rank == 0 || rank == 3) subset = init(connector, "subset", {32}, -1, 1, 0, rank == 0, buffer);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  if (subset) checkGeometry(subset, {1, 1, -1}, {1, 1, -1}, {32}, {32}, {0, 3}, 3, rank == 0, buffer);
  mark("subset-and-empty-ranks");

  const bool interleavedSource = rank == 1 || rank == 3;
  auto interleaved = init(connector, "cross-dimension", interleavedSource ? std::vector<size_t>{16, 32} : std::vector<size_t>{32, 16}, interleavedSource ? 0 : 1, 2, rank == 3 || rank == 2 ? 0 : 1, interleavedSource, buffer);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  checkGeometry(interleaved, {1, 2, 0}, {1, 2, 1}, {16, 32}, {32, 16}, {3, 1, 2, 0}, 4, interleavedSource, buffer);
  mark("cross-dimension-and-reordered-ranks");

  ncclM2nReshardRequest_t bad = nullptr;
  if (rank < 2) bad = init(connector, "missing-destination", {16, 32}, 0, 2, rank, true, buffer);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclInvalidArgument);
  if (bad) { REQUIRE(snapshot(bad).failed && !snapshot(bad).ready); REQUIRE(ncclM2nReshardDestroy(bad) == ncclSuccess); }
  REQUIRE(snapshot(changed).ready && snapshot(qwen.at(changedName)).ready);
  auto corrected = init(connector, "missing-destination", {16, 32}, 0, 2, rank % 2, rank < 2, buffer);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  checkGeometry(corrected, {1, 2, 0}, {1, 2, 0}, {16, 32}, {16, 32}, {0, 1, 2, 3}, 6, rank < 2, buffer);
  mark("failed-generation-and-correction");

  auto allocationFailure = init(connector, "allocation-retry", {16, 32}, 0, 2, rank % 2, rank < 2, buffer);
  REQUIRE(setenv("NCCL_M2N_TEST_CONNECTOR_FAIL", "sync-gather-reserve", 1) == 0);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSystemError);
  REQUIRE(unsetenv("NCCL_M2N_TEST_CONNECTOR_FAIL") == 0);
  REQUIRE(snapshot(allocationFailure).failed && snapshot(changed).ready);
  REQUIRE(ncclM2nReshardDestroy(allocationFailure) == ncclSuccess);
  auto allocationRetry = init(connector, "allocation-retry", {16, 32}, 0, 2, rank % 2, rank < 2, buffer);
  ncclM2nReshardRequest_t secondSubset = nullptr;
  if (rank == 1 || rank == 2) secondSubset = init(connector, "second-subset", {32}, -1, 1, 0, rank == 1, buffer);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  if (secondSubset) checkGeometry(secondSubset, {1, 1, -1}, {1, 1, -1}, {32}, {32}, {1, 2}, 8, rank == 1, buffer);
  checkGeometry(allocationRetry, {1, 2, 0}, {1, 2, 0}, {16, 32}, {16, 32}, {0, 1, 2, 3}, 8, rank < 2, buffer);
  mark("allocation-failure-and-retry");

  // An invalid local Init may be corrected before Sync. It creates no request.
  ncclM2nTensorShard_t invalidShard{2, 2}; size_t invalidShape = 16;
  ncclM2nTensor_t invalid = NCCL_M2N_TENSOR_INITIALIZER;
  invalid.dataPtr = buffer;
  invalid.localShape = &invalidShape;
  invalid.ndims = 1;
  invalid.dtype = ncclBfloat16;
  rejected = reinterpret_cast<ncclM2nReshardRequest_t>(uintptr_t{999});
  ncclM2nReshardTensorInputs_t invalidInputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
  invalidInputs.tensorName = "invalid-local"; invalidInputs.tensor = &invalid; invalidInputs.shard = &invalidShard;
  REQUIRE(ncclM2nReshardInit(connector, &invalidInputs, rank < 2 ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION, &rejected) == ncclInvalidArgument && !rejected);
  std::vector<ncclM2nReshardRequest_t> batch;
  for (int i = 0; i < 500; ++i) batch.push_back(init(connector, "batch-" + std::to_string(i) + std::string(200, 'x'), {16, 32}, 0, 2, rank % 2, rank < 2, buffer));
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  REQUIRE(m2nTestConnectorSnapshot(connector, &generation, &cached, &rounds) == ncclSuccess && rounds == 1 && generation == 10 && cached == 4);
  for (auto request : batch) checkGeometry(request, {1, 2, 0}, {1, 2, 0}, {16, 32}, {16, 32}, {0, 1, 2, 3}, 9, rank < 2, buffer);
  if (rank == 0) std::printf("REQUEST_PREPARE_STAGE_PASS collective-gather records=500 rounds=%zu\n", rounds);

  for (auto request : batch) REQUIRE(ncclM2nReshardDestroy(request) == ncclSuccess);
  for (const auto& pair : qwen) REQUIRE(ncclM2nReshardDestroy(pair.second) == ncclSuccess);
  for (auto request : {changed, interleaved, corrected, allocationRetry}) REQUIRE(ncclM2nReshardDestroy(request) == ncclSuccess);
  if (subset) REQUIRE(ncclM2nReshardDestroy(subset) == ncclSuccess);
  if (secondSubset) REQUIRE(ncclM2nReshardDestroy(secondSubset) == ncclSuccess);
  REQUIRE(ncclM2nReshardDestroy(changed) == ncclInvalidArgument);
  REQUIRE(ncclM2nConnectorDestroy(connector) == ncclSuccess);
  // Snapshot copies/moves must remain valid after the original request and
  // connector have released their descriptor storage.
  auto copied = retained;
  auto moved = std::move(copied);
  REQUIRE(moved.source.mesh->dims[0] == 1 && moved.source.mesh->dims[1] == 2);
  REQUIRE(moved.destination.mesh->dims[0] == 1 && moved.destination.mesh->dims[1] == 2);
  REQUIRE(moved.source.localShape[0] == model.at(changedName).shape[0] / 2);
  REQUIRE(moved.source.localShape[1] == model.at(changedName).shape[1]);
  REQUIRE(moved.destination.localShape[0] == model.at(changedName).shape[0] / 2);
  REQUIRE(moved.destination.placements[0] == NCCL_RESHARD_REPLICATE && moved.destination.placements[1] == 0);
  mark("owned-snapshot-after-request-destruction");
  // Parent remains usable after connector control teardown; participant
  // communicators remain owned by the runtime until finalization.
  int* sum; REQUIRE(cudaMalloc(&sum, sizeof(int)) == cudaSuccess); int value = rank + 1;
  REQUIRE(cudaMemcpy(sum, &value, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
  auto reduce = ncclAllReduce(sum, sum, 1, ncclInt32, ncclSum, parent, nullptr);
  REQUIRE(reduce == ncclSuccess || reduce == ncclInProgress); ready(parent);
  REQUIRE(cudaStreamSynchronize(nullptr) == cudaSuccess);
  REQUIRE(cudaMemcpy(&value, sum, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && value == 10);
  REQUIRE(cudaFree(sum) == cudaSuccess && cudaFree(buffer) == cudaSuccess);
  const auto finalize = ncclCommFinalize(parent);
  REQUIRE(finalize == ncclSuccess || finalize == ncclInProgress); ready(parent); REQUIRE(ncclCommDestroy(parent) == ncclSuccess);
  REQUIRE(ncclM2nFinalize(handle) == ncclSuccess);
  REQUIRE(MPI_Comm_free(&local) == MPI_SUCCESS);
  if (rank == 0) std::printf("REQUEST_PREPARE_PASS ranks=4 qwen=%zu column=%d row=%d replicated=%d parent_blocking=%d\n", qwen.size(), columns, rows, replicated, blocking);
}

void runTransfer(int argc, char** argv) {
  int ranks; REQUIRE(MPI_Comm_size(MPI_COMM_WORLD, &ranks) == MPI_SUCCESS);
  REQUIRE(argc == 3 || argc == 4);
  const bool defaults = argc == 4 && std::strcmp(argv[3], "--default-stream") == 0;
  MPI_Comm localComm; REQUIRE(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &localComm) == MPI_SUCCESS);
  int device; REQUIRE(MPI_Comm_rank(localComm, &device) == MPI_SUCCESS && cudaSetDevice(device) == cudaSuccess);
  std::ifstream systemFile(argv[2]); auto system = json::parse(systemFile);
  const auto train = parseParallelConfig(system.at("train")), gen = parseParallelConfig(system.at("generation"));
  REQUIRE(train.numGpus + gen.numGpus == ranks);
  const auto srcDM = buildDimMapsETP1(train).nonExpert, dstDM = buildDimMap(gen);
  const auto model = loadModelConfig(argv[1]); REQUIRE(model.size() == 25);
  const int layers = countLayers(model), srcStageSize = train.numGpus / train.pp, dstStageSize = gen.numGpus / gen.pp;
  const bool source = rank < train.numGpus;
  const int sideRank = source ? rank : rank - train.numGpus;
  const int stage = sideRank / (source ? srcStageSize : dstStageSize);
  ncclUniqueId id; if (rank == 0) REQUIRE(ncclGetUniqueId(&id) == ncclSuccess);
  REQUIRE(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS);
  ncclComm_t parent; REQUIRE(ncclCommInitRank(&parent, ranks, id, rank) == ncclSuccess);
  ncclM2nHandle_t handle; REQUIRE(ncclM2nInit(&handle, nullptr) == ncclSuccess);
  ncclM2nHandle_t survivor; REQUIRE(ncclM2nInit(&survivor, nullptr) == ncclSuccess);
  REQUIRE(m2nTestRetiredCommunicatorCount() == 0);
  ncclM2nConnector_t connector; REQUIRE(ncclM2nGetConnectorFromComm(handle, parent, &connector) == ncclSuccess);
  cudaStream_t streams[2], releaseStream;
  for (auto& s : streams) REQUIRE(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
  REQUIRE(cudaStreamCreateWithFlags(&releaseStream, cudaStreamNonBlocking) == cudaSuccess);
  const auto streamFor = [&](int i) { return defaults ? nullptr : streams[i % 2]; };
  std::map<std::string, Tensor> tensors;
  int ordinal = 0;
  for (const auto& named : model) {
    const auto& p = named.second;
    const auto pair = getParamPPStages(named.first, layers, train, gen);
    ++ordinal;
    if (stage != (source ? pair.first : pair.second)) continue;
    Tensor t; t.name = named.first; t.global = p.shape; t.ordinal = ordinal; t.source = source;
    const auto& dm = source ? srcDM : dstDM;
    auto placement = getPlacements(t.name, dm, t.global.size()); auto mesh = buildMeshSpec(placement, dm);
    REQUIRE(computeLocalShape(t.global, dm, placement, t.local));
    t.dimension = mesh.shardTensorDim; t.shards = mesh.shardCount;
    t.coordinate = (sideRank % (source ? srcStageSize : dstStageSize)) % t.shards;
    allocate(t); tensors.emplace(t.name, std::move(t));
  }
  std::vector<std::string> names; for (const auto& named : tensors) names.push_back(named.first);
  if (rank % 2) std::reverse(names.begin(), names.end());
  for (const auto& name : names) initialize(connector, tensors.at(name));
  REQUIRE(ncclM2nReshardStart(nullptr, nullptr) == ncclInvalidArgument);
  REQUIRE(ncclM2nReshardWait(nullptr) == ncclInvalidArgument);
  for (auto& named : tensors) {
    REQUIRE(ncclM2nReshardStart(named.second.request, nullptr) == ncclInvalidUsage);
    REQUIRE(ncclM2nReshardWait(named.second.request) == ncclInvalidUsage);
  }
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  std::set<ncclComm_t> children;
  for (const auto& named : tensors) {
    M2nRequestSnapshot s; REQUIRE(m2nTestRequestSnapshot(named.second.request, &s) == ncclSuccess);
    children.insert(s.communicator);
  }
  REQUIRE(m2nTestRetiredCommunicatorCount() == 0);
  for (auto& named : tensors) REQUIRE(ncclM2nReshardWait(named.second.request) == ncclInvalidUsage);
  mark("pending-and-unstarted-rejection");
  ncclM2nReshardRequest_t deferred = nullptr;
  for (int iteration = 0; iteration != 2; ++iteration) {
    for (auto& named : tensors) {
      auto& t = named.second; auto stream = streamFor(t.ordinal);
      fill(t, iteration, stream);
      REQUIRE(ncclM2nReshardStart(t.request, stream) == ncclSuccess);
      REQUIRE(ncclM2nReshardStart(t.request, stream) == ncclInvalidUsage);
      REQUIRE(ncclM2nReshardDestroy(t.request) == ncclInvalidUsage);
    }
    if (iteration == 1) REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    for (auto& named : tensors) {
      auto& t = named.second;
      if (iteration == 1 && rank == 0 && !deferred) deferred = t.request;
      else {
        REQUIRE(ncclM2nReshardWait(t.request) == ncclSuccess);
        REQUIRE(ncclM2nReshardWait(t.request) == ncclInvalidUsage);
      }
      verify(t, iteration);
    }
    mark(iteration == 0 ? "all-qwen-patterns-first-transfer" : "all-qwen-patterns-restart");
  }
  // Register a new destination replication layout while old requests remain
  // alive. One source rank has completed its GPU work but deliberately has not
  // consumed Wait; Sync must reject collectively without consuming this batch.
  const std::string changedName = "model.layers.1.self_attn.q_proj.weight";
  Tensor changed;
  ncclComm_t originalChild = nullptr;
  if (tensors.count(changedName)) {
    auto& old = tensors.at(changedName);
    changed.name = old.name; changed.global = old.global; changed.local = source ? old.local : old.global;
    changed.source = source; changed.ordinal = old.ordinal;
    changed.dimension = source ? old.dimension : -1;
    changed.shards = source ? old.shards : 1; changed.coordinate = source ? old.coordinate : 0;
    allocate(changed); initialize(connector, changed);
    M2nRequestSnapshot s; REQUIRE(m2nTestRequestSnapshot(old.request, &s) == ncclSuccess);
    originalChild = s.communicator;
  }
  REQUIRE(ncclM2nConnectorSync(connector) == ncclInvalidUsage);
  uint64_t generation; size_t cached, rounds;
  REQUIRE(m2nTestConnectorSnapshot(connector, &generation, &cached, &rounds) == ncclSuccess && generation == 1);
  if (rank == 0) REQUIRE(deferred && ncclM2nReshardWait(deferred) == ncclSuccess);
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  if (changed.request) {
    M2nRequestSnapshot s; REQUIRE(m2nTestRequestSnapshot(changed.request, &s) == ncclSuccess);
    REQUIRE(s.ready && s.generation == 1 && s.communicator == originalChild);
    REQUIRE(s.destinationMesh.dims[0] == dstStageSize && s.destinationMesh.dims[1] == 1);
    execute(changed, 2, streamFor(0));
    auto& old = tensors.at(changedName);
    REQUIRE(m2nTestRequestSnapshot(old.request, &s) == ncclSuccess && s.ready && s.generation == 0);
    execute(old, 3, streamFor(1));
  }
  mark("sync-refusal-new-layout-and-old-request-reuse");
  // Queue unrelated work *after* Start's event. Wait must return while this
  // later GPU wait is still blocked. Release it only after Wait returns.
  if (changed.request) {
    auto& t = tensors.at(changedName); auto stream = streams[0];
    int* flag; REQUIRE(cudaMalloc(&flag, sizeof(int)) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(flag, 0, sizeof(int), stream) == cudaSuccess);
    fill(t, 4, stream); REQUIRE(ncclM2nReshardStart(t.request, stream) == ncclSuccess);
    REQUIRE(cuStreamWaitValue32(reinterpret_cast<CUstream>(stream), reinterpret_cast<CUdeviceptr>(flag), 1, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS);
    REQUIRE(ncclM2nReshardWait(t.request) == ncclSuccess);
    REQUIRE(cudaStreamQuery(stream) == cudaErrorNotReady);
    REQUIRE(cuStreamWriteValue32(reinterpret_cast<CUstream>(releaseStream), reinterpret_cast<CUdeviceptr>(flag), 1, 0) == CUDA_SUCCESS);
    REQUIRE(cudaStreamSynchronize(releaseStream) == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess);
    verify(t, 4); REQUIRE(cudaFree(flag) == cudaSuccess);
  }
  mark("wait-does-not-wait-for-later-stream-work");
  if (changed.request) REQUIRE(ncclM2nReshardDestroy(changed.request) == ncclSuccess);
  for (auto& named : tensors) REQUIRE(ncclM2nReshardDestroy(named.second.request) == ncclSuccess);
  REQUIRE(ncclM2nConnectorDestroy(connector) == ncclSuccess);
  REQUIRE(m2nTestRetiredCommunicatorCount() == children.size());
  for (auto comm : children) {
    int count = 0;
    REQUIRE(ncclCommCount(comm, &count) == ncclSuccess && count > 0);
    ready(comm);
  }
  // Finalizing one handle must not flush a runtime retained by another handle.
  REQUIRE(ncclM2nFinalize(handle) == ncclSuccess);
  REQUIRE(m2nTestRetiredCommunicatorCount() == children.size());
  mark("connector-retirement-and-shared-runtime-retention");
  // Same parent/runtime, new connector: old backend resources and participant
  // communicators remain valid while a different child performs a transfer.
  REQUIRE(ncclM2nGetConnectorFromComm(survivor, parent, &connector) == ncclSuccess);
  if (changed.request) initialize(connector, tensors.at(changedName));
  REQUIRE(ncclM2nConnectorSync(connector) == ncclSuccess);
  if (changed.request) {
    auto& t = tensors.at(changedName); execute(t, 5, streamFor(0));
    REQUIRE(ncclM2nReshardDestroy(t.request) == ncclSuccess);
  }
  REQUIRE(ncclM2nConnectorDestroy(connector) == ncclSuccess);
  REQUIRE(m2nTestRetiredCommunicatorCount() == children.size() + (changed.request ? 1 : 0));
  mark("connector-recreation-and-transfer");
  // Completed/destroyed requests release caller allocations independently
  // of library-owned staging windows and participant communicator retirement.
  if (changed.data) REQUIRE(cudaFree(changed.data) == cudaSuccess);
  for (auto& named : tensors) REQUIRE(cudaFree(named.second.data) == cudaSuccess);
  mark("caller-buffer-release-before-runtime-finalization");
  REQUIRE(ncclM2nFinalize(survivor) == ncclSuccess);
  REQUIRE(m2nTestRetiredCommunicatorCount() == 0);
  mark("last-handle-backend-and-communicator-finalization");
  for (auto s : streams) REQUIRE(cudaStreamDestroy(s) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(releaseStream) == cudaSuccess);
  int* sum; REQUIRE(cudaMalloc(&sum, sizeof(int)) == cudaSuccess); int v = rank + 1;
  REQUIRE(cudaMemcpy(sum, &v, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
  REQUIRE(ncclAllReduce(sum, sum, 1, ncclInt32, ncclSum, parent, nullptr) == ncclSuccess);
  REQUIRE(cudaStreamSynchronize(nullptr) == cudaSuccess);
  REQUIRE(cudaMemcpy(&v, sum, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && v == ranks * (ranks + 1) / 2);
  REQUIRE(cudaFree(sum) == cudaSuccess);
  REQUIRE(ncclCommFinalize(parent) == ncclSuccess && ncclCommDestroy(parent) == ncclSuccess);
  REQUIRE(MPI_Comm_free(&localComm) == MPI_SUCCESS);
  if (rank == 0) std::printf("REQUEST_TRANSFER_PASS ranks=%d src_pp=%d src_tp=%d dst_pp=%d dst_tp=%d tensors=25 default_stream=%d\n", ranks, train.pp, train.tp, gen.pp, gen.tp, defaults);
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  REQUIRE(MPI_Init(&argc, &argv) == MPI_SUCCESS);
  REQUIRE(MPI_Comm_rank(MPI_COMM_WORLD, &rank) == MPI_SUCCESS);
  // Each mode is a separate MPI invocation and retains its own rank/config rules.
  REQUIRE(argc >= 5 && std::strcmp(argv[1], "--mode") == 0);
  if (std::strcmp(argv[2], "prepare") == 0) {
    testMode = "PREPARE";
    runPrepare(argc - 2, argv + 2);
  } else if (std::strcmp(argv[2], "transfer") == 0) {
    testMode = "TRANSFER";
    runTransfer(argc - 2, argv + 2);
  } else REQUIRE(false);
  REQUIRE(MPI_Finalize() == MPI_SUCCESS);
  return 0;
}
