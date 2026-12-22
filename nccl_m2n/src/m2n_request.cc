/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#include "m2n_request.h"
#include "m2n_metadata_wire.h"
#ifdef NCCL_M2N_TESTING
#include "m2n_testing.h"
#endif
#include "m2n_timeout.h"
#include "reshard_internal.h"
#include <algorithm>
#include <limits>
#include <cstring>
#include <cstdlib>
#include <unordered_map>

namespace {
std::unordered_map<ncclM2nReshardRequest_t, std::unique_ptr<M2nRequestState>> requests;
uintptr_t nextRequestId = 1;

struct RequestDeviceGuard {
  int previous = -1;
  ncclResult_t select(int device) {
    NCCL_M2N_CUDACHECK(cudaGetDevice(&previous));
    NCCL_M2N_CUDACHECK(cudaSetDevice(device));
    return ncclSuccess;
  }
  ~RequestDeviceGuard() { if (previous >= 0) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(previous)); }
};

ncclResult_t executionFailed(M2nRequestState& request, ncclResult_t result) {
  // Submission may already have enqueued GPU work. Retain backing and forbid
  // restart/teardown rather than claiming the request can safely be reused.
  request.phase = M2nRequestPhase::Failed;
  request.connector->phase = M2nConnectorPhase::Failed;
  reshardRequireResourceQuarantine();
  if (!ncclM2nGetLastError()[0]) NCCL_M2N_SET_ERROR("Request execution failed: %s", ncclGetErrorString(result));
  return result;
}

bool tensorType(ncclDataType_t dtype, m2n::TensorType* out) {
  switch (dtype) {
#define M2N_TYPE(a, b) case a: *out = m2n::TensorType::b; return true
    M2N_TYPE(ncclInt8, Int8); M2N_TYPE(ncclUint8, Uint8);
    M2N_TYPE(ncclFloat8e4m3, Float8e4m3); M2N_TYPE(ncclFloat8e5m2, Float8e5m2);
    M2N_TYPE(ncclFloat16, Float16); M2N_TYPE(ncclBfloat16, Bfloat16);
    M2N_TYPE(ncclInt32, Int32); M2N_TYPE(ncclUint32, Uint32); M2N_TYPE(ncclFloat32, Float32);
    M2N_TYPE(ncclInt64, Int64); M2N_TYPE(ncclUint64, Uint64); M2N_TYPE(ncclFloat64, Float64);
#undef M2N_TYPE
    default: return false;
  }
}

void bindSide(ncclDistTensor_t* tensor, ncclMesh_t* mesh, int* meshDims, int* placements,
              m2n::LegacySide& side, ncclDataType_t type, void* data) {
  mesh->ndims = 2; mesh->dims = meshDims;
  mesh->dims[0] = side.replicaCount; mesh->dims[1] = side.shardCount; mesh->startRank = side.startRank;
  tensor->dataPtr = data; tensor->ndims = static_cast<int>(side.localShape.size()); tensor->dtype = type;
  tensor->localShape = side.localShape.data();
  tensor->mesh = mesh;
  tensor->placements = placements;
  tensor->placements[0] = NCCL_RESHARD_REPLICATE;
  tensor->placements[1] = NCCL_RESHARD_SHARD(side.shardDimension);
}
}  // namespace

extern "C" ncclResult_t ncclM2nReshardInit(ncclM2nConnector_t connector, const ncclM2nReshardTensorInputs_t* inputs,
                                           ncclM2nRole_t role, ncclM2nReshardRequest_t* output) {
  /* Host-only, before the API lock: a call behind a stuck one fails here
   * instead of waiting for the lock that the stuck call may still hold. */
  m2nClearLastError();
  if (output) *output = nullptr;
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());
  M2nApiLock apiLock;
  m2nClearLastError();
  /* After a timeout M2N is terminal: fail before touching quarantined state. */
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());
  auto* c = m2nFindConnector(connector);
  NCCL_M2N_CHECK_ARG(c && inputs && output, -1, "Init: invalid connector, inputs, or output");
  if (c->phase != M2nConnectorPhase::Ready || m2nGroupIsActive())
    NCCL_M2N_FAIL(ncclInvalidUsage, c->rank, "Init: connector is busy/failed or inside an M2N group");
  // Validate sizes before reading further fields. All current fields are
  // required; unknown future tail bytes are ignored.
  NCCL_M2N_CHECK_ARG(inputs->size >= sizeof(*inputs),
                     c->rank, "Init: unsupported inputs size");
  NCCL_M2N_CHECK_ARG(inputs->magic == NCCL_M2N_RESHARD_TENSOR_INPUTS_MAGIC,
                     c->rank, "Init: invalid inputs magic");
  NCCL_M2N_CHECK_ARG(inputs->tensorName && inputs->tensorName[0] && inputs->tensor,
                     c->rank, "Init: tensor name and descriptor must be non-null");
  const auto* local = inputs->tensor;
  NCCL_M2N_CHECK_ARG(local->size >= sizeof(*local), c->rank, "Init: unsupported descriptor size");
  NCCL_M2N_CHECK_ARG(local->magic == NCCL_M2N_TENSOR_MAGIC, c->rank, "Init: invalid tensor magic");
  NCCL_M2N_CHECK_ARG(local->dataPtr && local->localShape && inputs->shard,
                     c->rank, "Init: buffer, shape, and shards must be non-null");
  NCCL_M2N_CHECK_ARG(local->ndims >= 1 && local->ndims <= 3, c->rank, "Init: legacy backend supports 1-3 dimensions");
  NCCL_M2N_CHECK_ARG(role == NCCL_M2N_ROLE_SOURCE || role == NCCL_M2N_ROLE_DESTINATION, c->rank, "Init: invalid role");
  NCCL_M2N_CHECK_ARG(c->generation != std::numeric_limits<uint64_t>::max() &&
                     c->localSequence != std::numeric_limits<uint64_t>::max(), c->rank, "Init: generation/sequence exhausted");
  cudaPointerAttributes attributes{};
  const auto pointerResult = cudaPointerGetAttributes(&attributes, local->dataPtr);
  if (pointerResult != cudaSuccess) {
    (void)cudaGetLastError();
    NCCL_M2N_FAIL(ncclInvalidArgument, c->rank, "Init: cannot query device buffer");
  }
  NCCL_M2N_CHECK_ARG(attributes.type == cudaMemoryTypeDevice && attributes.device == c->device,
                     c->rank, "Init: buffer must be device memory on the connector device");
  try {
    auto r = std::make_unique<M2nRequestState>();
    r->connector = c; r->data = local->dataPtr; r->dtype = local->dtype;
    auto& metadata = r->registration;
    metadata.name = inputs->tensorName; metadata.generation = c->generation; metadata.rank = c->rank;
    metadata.role = role == NCCL_M2N_ROLE_SOURCE ? m2n::TensorRole::Source : m2n::TensorRole::Destination;
    NCCL_M2N_CHECK_ARG(tensorType(local->dtype, &metadata.type), c->rank, "Init: unsupported dtype");
    metadata.shape.assign(local->localShape, local->localShape + local->ndims);
    for (int d = 0; d < local->ndims; ++d) metadata.shards.push_back({inputs->shard[d].shardIndex, inputs->shard[d].shardCount});
    std::string error;
    if (!m2n::validateTensorRegistration(metadata, c->ranks, &error))
      NCCL_M2N_FAIL(ncclInvalidArgument, c->rank, "Init: %s", error.c_str());
    for (auto* pending : c->pending)
      if (pending->registration.name == metadata.name)
        NCCL_M2N_FAIL(ncclInvalidUsage, c->rank, "Init: duplicate tensor name in pending generation");
    if (nextRequestId == std::numeric_limits<uintptr_t>::max()) throw std::bad_alloc();
    c->pending.reserve(c->pending.size() + 1);
    auto token = reinterpret_cast<ncclM2nReshardRequest_t>(nextRequestId++);
    auto* state = r.get();
    requests.emplace(token, std::move(r));
    // No throwing operations after publication; rejected Init leaves no sequence gap.
    c->pending.push_back(state); ++c->localSequence; ++c->liveRequests;
    *output = token;
    return ncclSuccess;
  } catch (const std::exception& e) {
    NCCL_M2N_FAIL(ncclSystemError, c->rank, "Init: failed to reserve registration: %s", e.what());
  }
}

ncclResult_t m2nPrepareRequests(M2nConnectorState& c, bool* transportFailed) {
  *transportFailed = true;
  // Every potentially throwing local preparation phase is followed by agreement
  // before peers enter the next communication phase.
  const auto agreement = [&](ncclResult_t local) -> ncclResult_t {
    ncclResult_t all;
    const auto rc = m2nConnectorAgree(c, local, &all);
    if (rc != ncclSuccess) return rc;
    if (all != ncclSuccess) *transportFailed = false;
    return all;
  };
  m2n::wire::Bytes outgoing, normalized;
  std::vector<uint64_t> sizes, counts;
  std::vector<M2nRegistrationSeal> seals;
  std::vector<std::vector<unsigned char>> received;
  m2n::DirectoryPlans directory;
  ncclResult_t local = ncclSuccess;
  try {
    m2n::wire::Writer w; w.number(1); w.number(1); w.number(c.localSequence);
    for (const auto* request : c.pending) m2n::wire::registration(w, request->registration);
    outgoing = std::move(w.bytes);
    sizes.resize(c.ranks); counts.resize(c.ranks); seals.resize(c.ranks);
  } catch (const std::exception& e) {
    NCCL_M2N_SET_ERROR("Sync serialization failed: %s", e.what()); local = ncclSystemError;
  }
  NCCL_M2N_CHECK(agreement(local));
  const M2nRegistrationSeal seal{c.generation, c.localSequence, static_cast<uint64_t>(outgoing.size())};
  NCCL_M2N_CHECK(m2nConnectorAllGather(c, &seal, seals.data(), sizeof(seal)));
  for (int peer = 0; peer < c.ranks; ++peer) {
    sizes[peer] = seals[peer].bytes; counts[peer] = seals[peer].records;
    if (seals[peer].generation != c.generation || sizes[peer] > std::numeric_limits<size_t>::max())
      local = ncclInvalidUsage;
  }
  try {
    if (local == ncclSuccess && c.rank == c.leader) {
      received.resize(c.ranks);
      for (int peer = 0; peer < c.ranks; ++peer) received[peer].resize(static_cast<size_t>(sizes[peer]));
    }
  } catch (const std::exception& e) {
    NCCL_M2N_SET_ERROR("Sync receive reservation failed: %s", e.what()); local = ncclSystemError;
  }
  NCCL_M2N_CHECK(agreement(local));
  NCCL_M2N_CHECK(m2nConnectorGather(c, outgoing, sizes, &received, transportFailed));
  *transportFailed = true;  // Later broadcasts/splits still need fail-stop classification.
  if (c.rank == c.leader) {
    try {
      m2n::RegistrationLedger ledger(c.generation, c.ranks);
      std::string error;
      for (int peer = 0; peer < c.ranks; ++peer) {
        if (!ledger.seal(peer, counts[peer], &error)) throw std::runtime_error(error);
        m2n::wire::Reader d{received[peer]}; d.header(1);
        const uint64_t records = d.number();
        if (records != counts[peer] || records > received[peer].size() / 8) throw std::runtime_error("sealed registration count mismatch");
        for (uint64_t sequence = 1; sequence <= records; ++sequence) {
          auto registration = m2n::wire::registration(d);
          if (registration.rank != peer) throw std::runtime_error("registration sender rank mismatch");
          if (!ledger.append(sequence, std::move(registration), &error)) throw std::runtime_error(error);
        }
        d.finish();
      }
      if (!ledger.prepare(&directory, &error)) throw std::runtime_error(error);
      normalized = m2n::wire::plans(directory);
    } catch (const std::bad_alloc&) {
      NCCL_M2N_SET_ERROR("Sync leader directory allocation failed"); local = ncclSystemError;
    } catch (const std::exception& e) {
      NCCL_M2N_SET_ERROR("Sync metadata validation failed: %s", e.what()); local = ncclInvalidArgument;
    }
  }
  NCCL_M2N_CHECK(agreement(local));
  uint64_t planBytes = normalized.size();
  NCCL_M2N_CHECK(m2nConnectorBroadcast(c, c.leader, &planBytes, sizeof(planBytes)));
  try {
    if (planBytes > std::numeric_limits<size_t>::max()) throw std::length_error("plan size overflow");
    normalized.resize(static_cast<size_t>(planBytes));
  } catch (const std::exception& e) {
    NCCL_M2N_SET_ERROR("Sync plan reservation failed: %s", e.what()); local = ncclSystemError;
  }
  NCCL_M2N_CHECK(agreement(local));
  NCCL_M2N_CHECK(m2nConnectorBroadcast(c, c.leader, normalized.data(), normalized.size()));

  std::vector<std::unique_ptr<M2nTensorCommunicator>> additions;
  std::vector<M2nTensorCommunicator*> schedule;
  std::vector<std::unique_ptr<M2nPreparedRequest>> bindings;
  try {
    directory = m2n::wire::plans(normalized);
    additions.reserve(directory.communicatorKeys.size()); schedule.reserve(directory.communicatorKeys.size());
    c.tensorCommunicators.reserve(c.tensorCommunicators.size() + directory.communicatorKeys.size());
    for (const auto& key : directory.communicatorKeys) {
      auto found = std::find_if(c.tensorCommunicators.begin(), c.tensorCommunicators.end(),
                               [&](const auto& cached) { return cached->orderedRanks == key; });
      if (found != c.tensorCommunicators.end()) schedule.push_back(found->get());
      else {
        auto entry = std::make_unique<M2nTensorCommunicator>(); entry->orderedRanks = key;
        schedule.push_back(entry.get()); additions.push_back(std::move(entry));
      }
    }
    bindings.reserve(c.pending.size());
    for (const auto* request : c.pending) {
      auto plan = std::lower_bound(directory.tensors.begin(), directory.tensors.end(), request->registration.name,
                                   [](const auto& t, const auto& name) { return t.name < name; });
      if (plan == directory.tensors.end() || plan->name != request->registration.name || plan->generation != c.generation)
        throw std::runtime_error("local request missing from normalized directory");
      auto binding = std::make_unique<M2nPreparedRequest>(); binding->plan = *plan;
      binding->communicator = schedule.at(plan->communicatorIndex);
      const bool source = request->registration.role == m2n::TensorRole::Source;
      bindSide(&binding->source, &binding->sourceMesh, binding->sourceMeshDims.data(),
               binding->sourcePlacements.data(), binding->plan.source, request->dtype, source ? request->data : nullptr);
      bindSide(&binding->destination, &binding->destinationMesh, binding->destinationMeshDims.data(),
               binding->destinationPlacements.data(), binding->plan.destination, request->dtype, source ? nullptr : request->data);
      bindings.push_back(std::move(binding));
    }
  } catch (const std::exception& e) {
    NCCL_M2N_SET_ERROR("Sync request binding reservation failed: %s", e.what()); local = ncclSystemError;
  }
  NCCL_M2N_CHECK(agreement(local));
  // Commit cache storage only after all ranks reserved it. Addresses remain stable.
  const size_t previousCacheSize = c.tensorCommunicators.size();
  for (auto& entry : additions) c.tensorCommunicators.push_back(std::move(entry));
  for (size_t index = previousCacheSize; index < c.tensorCommunicators.size(); ++index) {
    auto& entry = *c.tensorCommunicators[index];
    auto position = std::find(entry.orderedRanks.begin(), entry.orderedRanks.end(), c.rank);
    const int childRank = position == entry.orderedRanks.end() ? -1 : static_cast<int>(position - entry.orderedRanks.begin());
    NCCL_M2N_CHECK(m2nConnectorSplit(c, childRank, &entry.comm));
    NCCL_M2N_CHECK(agreement(ncclSuccess));
  }
  // Validate every participating child before publishing Ready requests.
  // All connector ranks agree on both safe rejection and uncertain query errors.
  bool uncertain = false;
  local = ncclSuccess;
  for (auto* entry : schedule) {
    if (!entry->comm) continue;
    bool safeRejection = false;
    const auto rc = reshardCheckPipeHostRmaPrerequisites(entry->comm, &safeRejection);
    if (rc != ncclSuccess) {
      if (local == ncclSuccess) local = rc;
      uncertain = uncertain || !safeRejection;
    }
  }
  ncclResult_t all;
  NCCL_M2N_CHECK(m2nConnectorAgree(c, uncertain ? ncclSystemError : ncclSuccess, &all));
  if (all != ncclSuccess) return all;  // transportFailed remains true.
  NCCL_M2N_CHECK(agreement(local));     // Proven configuration rejection is safe.
  // No allocations or communication after publication begins.
  for (size_t i = 0; i < c.pending.size(); ++i) c.pending[i]->prepared = std::move(bindings[i]);
  *transportFailed = false;
  return ncclSuccess;
}

void m2nFinishRegistrationGeneration(M2nConnectorState& c, bool success) {
  for (auto* request : c.pending) request->phase = success ? M2nRequestPhase::Ready : M2nRequestPhase::Failed;
  c.pending.clear(); c.localSequence = 0; ++c.generation;
}

extern "C" ncclResult_t ncclM2nConnectorSync(ncclM2nConnector_t connector) {
  m2nClearLastError();
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());  // before the API lock, as in ncclM2nReshardInit
  M2nApiLock apiLock;
  m2nClearLastError();
  /* After a timeout M2N is terminal: fail before touching quarantined state. */
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());
  auto* c = m2nFindConnector(connector);
  NCCL_M2N_CHECK_ARG(c, -1, "Sync: unknown connector");
  if (c->phase != M2nConnectorPhase::Ready || m2nGroupIsActive())
    NCCL_M2N_FAIL(ncclInvalidUsage, c->rank, "Sync: connector is busy/failed or inside an M2N group");
  if (c->generation == std::numeric_limits<uint64_t>::max())
    NCCL_M2N_FAIL(ncclInvalidUsage, c->rank, "Sync: registration generation exhausted");
  M2nCallDeadline deadline;
  deadline.start(m2nResolveTimeoutMs(c->handle->config), "connector sync");
  deadline.setRank(c->rank);
  c->phase = M2nConnectorPhase::Syncing;
  bool transportFailed = true;
  bool outstandingRefusal = false;
  ncclResult_t result;
  {
    M2nApiUnlock unlock;
    RequestDeviceGuard guard;
    result = guard.select(c->device);
    if (result == ncclSuccess) {
      ncclResult_t all;
      result = m2nConnectorAgree(*c, c->outstandingExecutions ? ncclInvalidUsage : ncclSuccess, &all);
      if (result == ncclSuccess) {
        outstandingRefusal = all != ncclSuccess;
        result = outstandingRefusal ? all : m2nPrepareRequests(*c, &transportFailed);
      }
    }
  }
  if (outstandingRefusal) {
    c->phase = M2nConnectorPhase::Ready;
    NCCL_M2N_FAIL(ncclInvalidUsage, c->rank, "Sync: Wait is required for every outstanding execution");
  }
  if (result == ncclSuccess || !transportFailed) {
    m2nFinishRegistrationGeneration(*c, result == ncclSuccess);
    c->phase = M2nConnectorPhase::Ready;
  } else c->phase = M2nConnectorPhase::Failed;
  return result;
}


extern "C" ncclResult_t ncclM2nReshardStart(ncclM2nReshardRequest_t request, cudaStream_t stream) {
  m2nClearLastError();
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());  // before the API lock, as in ncclM2nReshardInit
  M2nApiLock apiLock;
  m2nClearLastError();
  /* After a timeout M2N is terminal: fail before touching quarantined state. */
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());
  auto found = requests.find(request);
  NCCL_M2N_CHECK_ARG(found != requests.end(), -1, "Start: unknown or destroyed request");
  auto& r = *found->second;
  auto& c = *r.connector;
  if (r.phase != M2nRequestPhase::Ready || c.phase != M2nConnectorPhase::Ready || m2nGroupIsActive())
    NCCL_M2N_FAIL(ncclInvalidUsage, c.rank, "Start: request must be ready and connector idle, outside M2N groups");
  RequestDeviceGuard device;
  NCCL_M2N_CHECK(device.select(c.device));
  cudaStreamCaptureStatus capture;
  NCCL_M2N_CUDACHECK(cudaStreamIsCapturing(stream, &capture));
  NCCL_M2N_CHECK_ARG(capture == cudaStreamCaptureStatusNone, c.rank, "Start: graph capture is unsupported");
  if (!r.completion) NCCL_M2N_CUDACHECK(cudaEventCreateWithFlags(&r.completion, cudaEventDisableTiming));
  // Bounds the host waits of the submission, as in reshardExecute; Wait has its own deadline.
  M2nCallDeadline deadline;
  deadline.start(m2nResolveTimeoutMs(c.handle->config), "persistent reshard start");
  deadline.setRank(c.rank);
  r.phase = M2nRequestPhase::InFlight;
  ++c.outstandingExecutions;
  // c.handle retains the validated runtime. Use the same implementation without
  // recursively locking the
  // public ncclReshard entry point or entering its deferred group machinery.
  auto& p = *r.prepared;
  const auto result = m2nReshardPrepared(p.communicator->comm, &p.source, &p.destination, stream, ReshardEntryPoint::Default);
  if (result != ncclSuccess) return executionFailed(r, result);
#ifdef NCCL_M2N_TESTING
  const char* fail = std::getenv("NCCL_M2N_TEST_EXECUTION_FAIL");
  if (fail && std::strcmp(fail, "after-submit") == 0) return executionFailed(r, ncclSystemError);
#endif
  // The backend bridges any internal work stream back to this caller stream.
  const auto recorded = reshardRecordCompletionEvent(r.completion, stream, "persistent request");
  if (recorded != ncclSuccess) return executionFailed(r, recorded);
  return ncclSuccess;
}

extern "C" ncclResult_t ncclM2nReshardWait(ncclM2nReshardRequest_t request) {
  m2nClearLastError();
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());  // before the API lock, as in ncclM2nReshardInit
  M2nApiLock apiLock;
  m2nClearLastError();
  /* After a timeout M2N is terminal: fail before touching quarantined state. */
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());
  auto found = requests.find(request);
  NCCL_M2N_CHECK_ARG(found != requests.end(), -1, "Wait: unknown or destroyed request");
  auto& r = *found->second;
  auto& c = *r.connector;
  if (r.phase != M2nRequestPhase::InFlight || c.phase != M2nConnectorPhase::Ready || m2nGroupIsActive())
    NCCL_M2N_FAIL(ncclInvalidUsage, c.rank, "Wait: requires an outstanding Start and healthy idle connector");
  RequestDeviceGuard device;
  NCCL_M2N_CHECK(device.select(c.device));
  // A Wait is bounded on its own: the timeout counts from Wait, not from Start.
  M2nCallDeadline deadline;
  deadline.start(m2nResolveTimeoutMs(c.handle->config), "persistent reshard wait");
  deadline.setRank(c.rank);
  ncclResult_t result = ncclSuccess;
  {
    M2nApiUnlock unlock;
    for (;;) {
      // Sampled before the queries: work that finishes meanwhile never counts as a timeout.
      const bool expired = m2nGetRuntimeStatus() != ncclSuccess || m2nDeadlinePassed();
      ncclResult_t asynchronous = ncclSuccess;
      result = ncclCommGetAsyncError(r.prepared->communicator->comm, &asynchronous);
      if (result != ncclSuccess) break;
      if (asynchronous != ncclSuccess && asynchronous != ncclInProgress) { result = asynchronous; break; }
      const auto event = cudaEventQuery(r.completion);
      if (event != cudaSuccess && event != cudaErrorNotReady) {
        NCCL_M2N_SET_ERROR("Wait: CUDA completion failed: %s", cudaGetErrorString(event));
        result = ncclSystemError; break;
      }
      if (event == cudaSuccess && asynchronous == ncclSuccess) break;
      if (expired) {
        result = m2nCheckDeadline("the persistent request to complete");
        if (result != ncclSuccess) break;
      }
      sched_yield();
    }
  }
  if (result != ncclSuccess) return executionFailed(r, result);
  --c.outstandingExecutions;
  r.phase = M2nRequestPhase::Ready;
  return ncclSuccess;
}

extern "C" ncclResult_t ncclM2nReshardDestroy(ncclM2nReshardRequest_t request) {
  M2nApiLock apiLock;
  m2nClearLastError();
  auto found = requests.find(request);
  NCCL_M2N_CHECK_ARG(found != requests.end(), -1, "RequestDestroy: unknown or already destroyed request");
  auto* state = found->second.get();
  if (state->phase == M2nRequestPhase::Pending || state->phase == M2nRequestPhase::InFlight ||
      state->connector->phase != M2nConnectorPhase::Ready || m2nGroupIsActive())
    NCCL_M2N_FAIL(ncclInvalidUsage, state->connector->rank, "RequestDestroy: pending request or busy/failed connector");
  RequestDeviceGuard device;
  NCCL_M2N_CHECK(device.select(state->connector->device));
  if (state->completion) NCCL_M2N_CUDACHECK(cudaEventDestroy(state->completion));
  --state->connector->liveRequests;
  requests.erase(found);
  return ncclSuccess;
}

#ifdef NCCL_M2N_TESTING
ncclResult_t m2nTestRequestSnapshot(ncclM2nReshardRequest_t request, M2nRequestSnapshot* out) {
  M2nApiLock apiLock;
  auto found = requests.find(request);
  if (!out || found == requests.end()) return ncclInvalidArgument;
  const auto& state = *found->second;
  try {
    M2nRequestSnapshot snapshot;
    snapshot.ready = state.phase == M2nRequestPhase::Ready; snapshot.failed = state.phase == M2nRequestPhase::Failed;
    snapshot.generation = state.registration.generation;
    if (state.prepared) {
      const auto& p = *state.prepared;
      snapshot.storage = std::make_shared<M2nRequestSnapshot::Storage>();
      const auto copySide = [](const ncclDistTensor_t& input, M2nRequestSnapshot::Storage::Side& owned,
                               ncclMesh_t* mesh, ncclDistTensor_t* tensor) {
        owned.dims.assign(input.mesh->dims, input.mesh->dims + input.mesh->ndims);
        owned.shape.assign(input.localShape, input.localShape + input.ndims);
        owned.placements.assign(input.placements, input.placements + input.mesh->ndims);
        owned.mesh = *input.mesh; owned.mesh.dims = owned.dims.data();
        *mesh = owned.mesh;
        *tensor = input; tensor->mesh = &owned.mesh;
        tensor->localShape = owned.shape.data(); tensor->placements = owned.placements.data();
      };
      copySide(p.source, snapshot.storage->source, &snapshot.sourceMesh, &snapshot.source);
      copySide(p.destination, snapshot.storage->destination, &snapshot.destinationMesh, &snapshot.destination);
      snapshot.orderedRanks = p.plan.orderedParentRanks; snapshot.communicator = p.communicator->comm;
    }
    *out = std::move(snapshot);
  } catch (const std::exception& error) {
    NCCL_M2N_FAIL(ncclSystemError, state.connector->rank, "Request snapshot allocation failed: %s", error.what());
  }
  return ncclSuccess;
}
#endif
