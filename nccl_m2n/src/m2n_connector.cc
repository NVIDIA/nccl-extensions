/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include "m2n_connector.h"
#ifdef NCCL_M2N_TESTING
#include "m2n_testing.h"
#endif
#include "m2n_timeout.h"
#include "reshard_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <stdexcept>
#include <sys/random.h>
#include <unordered_map>

namespace {
std::unordered_map<ncclM2nConnector_t, std::unique_ptr<M2nConnectorState>> connectors;
uintptr_t nextConnectorId = 1;
unsigned char processIdentity[16]{};
bool processIdentityReady = false;  // Protected by the process API gate.
std::mutex localPeerMutex;
std::unordered_map<std::string, std::weak_ptr<M2nConnectorLocalPeers>> localPeerGroups;

ncclResult_t randomIdentity(unsigned char* identity, size_t bytes) {
  size_t obtained = 0;
  while (obtained < bytes) {
    const auto n = getrandom(identity + obtained, bytes - obtained, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      NCCL_M2N_FAIL(ncclSystemError, -1, "Connector identity generation failed: %s", std::strerror(errno));
    }
    obtained += static_cast<size_t>(n);
  }
  return ncclSuccess;
}

bool failPoint(const char* stage, int rank) {
#ifdef NCCL_M2N_TESTING
  const char* value = std::getenv("NCCL_M2N_TEST_CONNECTOR_FAIL");
  return rank == 0 && value && std::strcmp(value, stage) == 0;
#else
  (void)stage;
  (void)rank;
  return false;
#endif
}

ncclResult_t checked(ncclResult_t result, const char* operation) {
  if (result == ncclSuccess || result == ncclInProgress) return ncclSuccess;
  // The expired deadline already named the call and the wait.
  if (result == ncclTimeout && ncclM2nGetLastError()[0] != '\0') return result;
  NCCL_M2N_SET_ERROR("Connector %s failed: %s", operation, ncclGetErrorString(result));
  return result;
}
ncclResult_t cudaChecked(cudaError_t result, const char* operation) {
  if (result == cudaSuccess) return ncclSuccess;
  NCCL_M2N_SET_ERROR("Connector %s failed: %s", operation, cudaGetErrorString(result));
  return ncclSystemError;
}

class DeviceGuard {
 public:
  ncclResult_t select(int device) {
    NCCL_M2N_CHECK(cudaChecked(cudaGetDevice(&previous_), "get current CUDA device"));
    NCCL_M2N_CHECK(cudaChecked(cudaSetDevice(device), "select communicator CUDA device"));
    selected_ = true;
    return ncclSuccess;
  }
  ~DeviceGuard() { if (selected_) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(previous_)); }
 private:
  int previous_ = -1;
  bool selected_ = false;
};

// All these helpers run with the process API gate dropped. In particular, a
// second rank hosted by this process must be able to enter the same collective.
template<class F> ncclResult_t submit(ncclComm_t comm, F operation) {
  NCCL_M2N_CHECK(checked(ncclGroupStart(), "group start"));
  const auto operationResult = operation();
  const auto groupResult = ncclGroupEnd();  // Balance the group even on error.
  NCCL_M2N_CHECK(checked(operationResult, "submission"));
  NCCL_M2N_CHECK(checked(groupResult, "group end"));
  return checked(m2nWaitCommReady(comm), "communicator readiness");
}

ncclResult_t complete(cudaStream_t stream, ncclComm_t comm) {
  for (;;) {
    // Sampled before the query: work that finishes meanwhile never counts as a timeout.
    const bool expired = m2nGetRuntimeStatus() != ncclSuccess || m2nDeadlinePassed();
    const auto result = cudaStreamQuery(stream);
    if (result == cudaSuccess) return ncclSuccess;
    if (result != cudaErrorNotReady) return cudaChecked(result, "stream completion");
    NCCL_M2N_CHECK(checked(m2nWaitCommReady(comm), "asynchronous progress"));
    // m2nWaitCommReady checks the deadline only while the communicator is in progress.
    if (expired) NCCL_M2N_CHECK(m2nCheckDeadline("the connector control stream"));
    sched_yield();
  }
}

ncclResult_t agree(ncclComm_t comm, cudaStream_t stream, void* scratch,
                   ncclResult_t local, ncclResult_t* agreed) {
  int value = static_cast<int>(local);
  NCCL_M2N_CHECK(cudaChecked(cudaMemcpyAsync(scratch, &value, sizeof(value), cudaMemcpyHostToDevice, stream),
                             "stage status"));
  NCCL_M2N_CHECK(submit(comm, [&] { return ncclAllReduce(scratch, scratch, 1, ncclInt32, ncclMax, comm, stream); }));
  NCCL_M2N_CHECK(complete(stream, comm));
  NCCL_M2N_CHECK(cudaChecked(cudaMemcpy(&value, scratch, sizeof(value), cudaMemcpyDeviceToHost), "read status"));
  *agreed = static_cast<ncclResult_t>(value);
  if (*agreed != ncclSuccess && local == ncclSuccess)
    NCCL_M2N_SET_ERROR("Connector control phase rejected by a peer: %s", ncclGetErrorString(*agreed));
  return ncclSuccess;
}

ncclResult_t growBuffer(void** buffer, size_t* capacity, size_t bytes) {
  if (bytes <= *capacity) return ncclSuccess;
  void* replacement = nullptr;
  NCCL_M2N_CHECK(cudaChecked(cudaMalloc(&replacement, bytes), "allocate metadata staging"));
  if (*buffer) {
    const auto result = cudaChecked(cudaFree(*buffer), "release previous metadata staging");
    if (result != ncclSuccess) { NCCL_M2N_CUDACHECK_WARN(cudaFree(replacement)); return result; }
  }
  *buffer = replacement;
  *capacity = bytes;
  return ncclSuccess;
}

ncclResult_t bindLocalPeers(M2nConnectorState& c) {
  // Identify a process by one process-wide nonce, not PID alone (PIDs can repeat
  // across hosts). Perform discovery before allocating the owned NCCL child so
  // any later recoverable rollback can also coordinate local CUDA reclamation.
  ncclResult_t local = c.rank == c.leader ? randomIdentity(c.identity, sizeof(c.identity)) : ncclSuccess;
  ncclResult_t all;
  NCCL_M2N_CHECK(agree(c.parent, c.stream, c.scratch, local, &all));
  if (all != ncclSuccess) return all;
  NCCL_M2N_CHECK(cudaChecked(cudaMemcpyAsync(c.scratch, c.identity, sizeof(c.identity), cudaMemcpyHostToDevice,
                                           c.stream), "stage connector identity"));
  NCCL_M2N_CHECK(submit(c.parent, [&] {
    return ncclBroadcast(c.scratch, c.scratch, sizeof(c.identity), ncclUint8, c.leader, c.parent, c.stream);
  }));
  NCCL_M2N_CHECK(complete(c.stream, c.parent));
  NCCL_M2N_CHECK(cudaChecked(cudaMemcpy(c.identity, c.scratch, sizeof(c.identity), cudaMemcpyDeviceToHost), "read identity"));
  void* localSlot = static_cast<char*>(c.scratch) + c.rank * sizeof(c.processIdentity);
  NCCL_M2N_CHECK(cudaChecked(cudaMemcpyAsync(localSlot, c.processIdentity, sizeof(c.processIdentity),
                                           cudaMemcpyHostToDevice, c.stream), "stage process identity"));
  NCCL_M2N_CHECK(submit(c.parent, [&] {
    return ncclAllGather(localSlot, c.scratch, sizeof(c.processIdentity), ncclUint8, c.parent, c.stream);
  }));
  NCCL_M2N_CHECK(complete(c.stream, c.parent));
  NCCL_M2N_CHECK(cudaChecked(cudaMemcpy(c.peerProcessIdentities.data(), c.scratch,
                                       c.peerProcessIdentities.size(), cudaMemcpyDeviceToHost), "read process identities"));
  int count = 0;
  for (int peer = 0; peer < c.ranks; ++peer)
    if (!std::memcmp(c.peerProcessIdentities.data() + peer * sizeof(c.processIdentity),
                     c.processIdentity, sizeof(c.processIdentity))) ++count;
  if (count == 0) {
    NCCL_M2N_SET_ERROR("Connector process identity exchange did not include this rank");
    local = ncclInvalidUsage;
  }
  if (local == ncclSuccess) {
    try {
      if (failPoint("local-peers", c.rank)) throw std::bad_alloc();
      std::lock_guard<std::mutex> lock(localPeerMutex);
      for (auto it = localPeerGroups.begin(); it != localPeerGroups.end();) {
        if (it->second.expired()) it = localPeerGroups.erase(it);
        else ++it;
      }
      const std::string key(reinterpret_cast<const char*>(c.identity), sizeof(c.identity));
      auto it = localPeerGroups.find(key);
      if (it != localPeerGroups.end()) c.localPeers = it->second.lock();
      if (!c.localPeers) {
        c.localPeers = std::make_shared<M2nConnectorLocalPeers>(count);
        localPeerGroups[key] = c.localPeers;
      }
      if (c.localPeers->count() != count) {
        NCCL_M2N_SET_ERROR("Connector local peer count is inconsistent");
        local = ncclInvalidUsage;
      }
    } catch (const std::exception& error) {
      if (local == ncclSuccess) {
        NCCL_M2N_SET_ERROR("Connector local peer coordination failed: %s", error.what());
        local = ncclSystemError;
      }
    }
  }
  // No child has been allocated, so a rejected group bind needs no retirement
  // barrier (some failed peers may not have acquired the local group).
  NCCL_M2N_CHECK(agree(c.parent, c.stream, c.scratch, local, &all));
  return all;
}

ncclResult_t bootstrap(M2nConnectorState& c, bool* transportFailed) {
  *transportFailed = true;
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 0;
  config.splitShare = 0;
  NCCL_M2N_CHECK(checked(ncclCommSplit(c.parent, 0, c.rank, &c.control, &config), "control communicator split"));
  NCCL_M2N_CHECK(checked(m2nWaitCommReady(c.parent), "parent split readiness"));
  NCCL_M2N_CHECK(checked(m2nWaitCommReady(c.control), "control split readiness"));
  ncclResult_t local = failPoint("arenas", c.rank) ? ncclSystemError :
    growBuffer(&c.transmit, &c.transmitBytes, kM2nConnectorChunkBytes);
  ncclResult_t all;
  NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
  if (all != ncclSuccess) { *transportFailed = false; return all; }
  // Establish collective progress on the owned communicator. Identity and
  // process membership have already been exchanged on the parent.
  local = failPoint("handshake", c.rank) ? ncclInvalidUsage : ncclSuccess;
  NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
  *transportFailed = false;
  return all;
}

// A failed teardown retains the state rather than freeing possibly referenced
// GPU backing. Failed bootstrap states stay quarantined in the private table.
ncclResult_t release(M2nConnectorState& c, bool abortControl) {
  if (c.control) {
    if (abortControl) {
      NCCL_M2N_CHECK(checked(ncclCommAbort(c.control), "abort owned control communicator"));
      c.control = nullptr;
      NCCL_M2N_CHECK(cudaChecked(cudaStreamSynchronize(c.stream), "complete aborted control work"));
    } else {
      NCCL_M2N_CHECK(complete(c.stream, c.control));
      NCCL_M2N_CHECK(checked(ncclCommFinalize(c.control), "finalize control communicator"));
      NCCL_M2N_CHECK(checked(m2nWaitCommReady(c.control), "control finalize readiness"));
      NCCL_M2N_CHECK(checked(ncclCommDestroy(c.control), "destroy control communicator"));
      c.control = nullptr;
    }
  }
  if (c.transmit) { NCCL_M2N_CHECK(cudaChecked(cudaFree(c.transmit), "free transmit staging")); c.transmit = nullptr; }
  if (c.inbox) { NCCL_M2N_CHECK(cudaChecked(cudaFree(c.inbox), "free receive staging")); c.inbox = nullptr; }
  if (c.scratch) { NCCL_M2N_CHECK(cudaChecked(cudaFree(c.scratch), "free control scratch")); c.scratch = nullptr; }
  if (c.stream) { NCCL_M2N_CHECK(cudaChecked(cudaStreamDestroy(c.stream), "destroy control stream")); c.stream = nullptr; }
  if (!abortControl && failPoint("retire", c.rank)) return ncclSystemError;
  if (!abortControl && c.localPeers) return c.localPeers->retired();
  return ncclSuccess;
}

}  // namespace


M2nConnectorState* m2nFindConnector(ncclM2nConnector_t connector) {
  const auto it = connectors.find(connector);
  return it == connectors.end() ? nullptr : it->second.get();
}

ncclResult_t m2nConnectorAgree(M2nConnectorState& c, ncclResult_t local, ncclResult_t* all) {
  return agree(c.control, c.stream, c.scratch, local, all);
}

ncclResult_t m2nConnectorAllGather(M2nConnectorState& c, const void* input, void* output, size_t bytes) {
  NCCL_M2N_CHECK_ARG(bytes && bytes <= c.scratchBytes / static_cast<size_t>(c.ranks), c.rank,
                     "Control AllGather exceeds scratch capacity");
  auto local = cudaChecked(cudaMemcpyAsync(c.transmit, input, bytes, cudaMemcpyHostToDevice, c.stream), "stage seal");
  ncclResult_t all;
  NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
  if (all != ncclSuccess) return all;
  NCCL_M2N_CHECK(submit(c.control, [&] { return ncclAllGather(c.transmit, c.scratch, bytes, ncclUint8, c.control, c.stream); }));
  NCCL_M2N_CHECK(complete(c.stream, c.control));
  local = cudaChecked(cudaMemcpy(output, c.scratch, bytes * c.ranks, cudaMemcpyDeviceToHost), "read seals");
  NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
  return all;
}

ncclResult_t m2nConnectorBroadcast(M2nConnectorState& c, int root, void* data, size_t bytes) {
  auto* cpu = static_cast<unsigned char*>(data);
  for (size_t offset = 0; offset < bytes;) {
    const size_t chunk = std::min(kM2nConnectorChunkBytes, bytes - offset);
    ncclResult_t local = ncclSuccess, all;
    if (c.rank == root) local = cudaChecked(cudaMemcpyAsync(c.transmit, cpu + offset, chunk,
                                                           cudaMemcpyHostToDevice, c.stream), "stage broadcast");
    NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
    if (all != ncclSuccess) return all;
    NCCL_M2N_CHECK(submit(c.control, [&] { return ncclBroadcast(c.transmit, c.transmit, chunk, ncclUint8,
                                                             root, c.control, c.stream); }));
    NCCL_M2N_CHECK(complete(c.stream, c.control));
    local = cudaChecked(cudaMemcpy(cpu + offset, c.transmit, chunk, cudaMemcpyDeviceToHost), "read broadcast");
    NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
    if (all != ncclSuccess) return all;
    offset += chunk;
  }
  return ncclSuccess;
}

ncclResult_t m2nConnectorGather(M2nConnectorState& c, const std::vector<unsigned char>& localBytes,
                              const std::vector<uint64_t>& sizes,
                              std::vector<std::vector<unsigned char>>* received, bool* transportFailed) {
  *transportFailed = true;
  ncclResult_t local = ncclSuccess, all;
  std::vector<size_t> offsets;
  size_t total = 0;
  try {
    if (failPoint("sync-gather-reserve", c.rank)) throw std::bad_alloc();
    if (sizes.size() != static_cast<size_t>(c.ranks) || sizes[c.rank] != localBytes.size())
      throw std::length_error("invalid gather sizes");
    if (c.rank == c.leader) {
      if (!received || received->size() != sizes.size()) throw std::length_error("invalid gather receive vectors");
      offsets.reserve(c.ranks);
      for (int peer = 0; peer < c.ranks; ++peer) {
        if (sizes[peer] > std::numeric_limits<size_t>::max() - total || (*received)[peer].size() != sizes[peer])
          throw std::length_error("metadata gather size overflow or receive size mismatch");
        offsets.push_back(total);
        total += static_cast<size_t>(sizes[peer]);
      }
    }
  } catch (const std::exception& error) {
    NCCL_M2N_SET_ERROR("Control gather reservation failed: %s", error.what()); local = ncclSystemError;
  }
  if (local == ncclSuccess) local = growBuffer(&c.transmit, &c.transmitBytes, localBytes.size());
  if (local == ncclSuccess && c.rank == c.leader) local = growBuffer(&c.inbox, &c.inboxBytes, total);
  NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
  if (all != ncclSuccess) { *transportFailed = false; return all; }
  if (!localBytes.empty()) local = cudaChecked(cudaMemcpyAsync(c.transmit, localBytes.data(), localBytes.size(),
                                                               cudaMemcpyHostToDevice, c.stream), "stage registrations");
  NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
  if (all != ncclSuccess) { *transportFailed = false; return all; }
  NCCL_M2N_CHECK(submit(c.control, [&] {
    ncclResult_t result = ncclSuccess;
    if (c.rank == c.leader) {
      for (int peer = 0; peer < c.ranks; ++peer) {
        if (peer == c.leader || sizes[peer] == 0) continue;
        const auto rc = ncclRecv(static_cast<unsigned char*>(c.inbox) + offsets[peer],
                                 static_cast<size_t>(sizes[peer]), ncclUint8, peer, c.control, c.stream);
        if (rc != ncclSuccess && rc != ncclInProgress && result == ncclSuccess) result = rc;
      }
    } else if (!localBytes.empty()) {
      result = ncclSend(c.transmit, localBytes.size(), ncclUint8, c.leader, c.control, c.stream);
    }
    return result;
  }));
  NCCL_M2N_CHECK(complete(c.stream, c.control));
  if (c.rank == c.leader) {
    for (int peer = 0; peer < c.ranks; ++peer) {
      if (sizes[peer] == 0) continue;
      if (peer == c.leader) std::memcpy((*received)[peer].data(), localBytes.data(), localBytes.size());
      else {
        const auto rc = cudaChecked(cudaMemcpy((*received)[peer].data(),
          static_cast<unsigned char*>(c.inbox) + offsets[peer], static_cast<size_t>(sizes[peer]),
          cudaMemcpyDeviceToHost), "read registrations");
        if (rc != ncclSuccess) local = rc;
      }
    }
  }
  NCCL_M2N_CHECK(agree(c.control, c.stream, c.scratch, local, &all));
  if (all == ncclSuccess) { c.lastSyncRounds = 1; *transportFailed = false; }
  return all;
}

ncclResult_t m2nConnectorSplit(M2nConnectorState& c, int key, ncclComm_t* child) {
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 0; config.splitShare = 0;
  NCCL_M2N_CHECK(checked(ncclCommSplit(c.control, key < 0 ? NCCL_SPLIT_NOCOLOR : 0,
                                     key < 0 ? 0 : key, child, &config), "tensor communicator split"));
  NCCL_M2N_CHECK(checked(m2nWaitCommReady(c.control), "tensor split parent readiness"));
  if (*child) NCCL_M2N_CHECK(checked(m2nWaitCommReady(*child), "tensor split readiness"));
  return ncclSuccess;
}



extern "C" ncclResult_t ncclM2nGetConnectorFromComm(ncclM2nHandle_t handle, ncclComm_t comm,
                                                 ncclM2nConnector_t* connector) {
  /* Host-only, before the API lock: a call behind a stuck one fails here
   * instead of waiting for the lock that the stuck call may still hold. */
  m2nClearLastError();
  if (connector) *connector = nullptr;
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());
  M2nApiLock apiLock;
  m2nClearLastError();
  /* After a timeout M2N is terminal: fail before touching quarantined state. */
  NCCL_M2N_CHECK(m2nGetRuntimeStatus());
  NCCL_M2N_CHECK_ARG(comm != nullptr, -1, "GetConnectorFromComm: communicator must be non-null");
  NCCL_M2N_CHECK_ARG(!m2nGroupIsActive(), -1, "GetConnectorFromComm: cannot run inside an M2N group");
  /* Declared before the handle reference, as in reshardExecute. A handle
   * failure is agreed with the peers below, so it does not return here. */
  M2nCallDeadline deadline;
  std::shared_ptr<ncclM2nHandleState> handleState;
  const auto handleResult = acquireM2nHandle(handle, &handleState);
  if (handleResult == ncclSuccess) deadline.start(m2nResolveTimeoutMs(handleState->config), "connector creation");
  int rank, ranks, device, version;
  {
    M2nApiUnlock unlock;
    NCCL_M2N_CHECK(checked(m2nWaitCommReady(comm), "parent readiness"));
    NCCL_M2N_CHECK(checked(ncclCommUserRank(comm, &rank), "parent rank"));
    NCCL_M2N_CHECK(checked(ncclCommCount(comm, &ranks), "parent rank count"));
    NCCL_M2N_CHECK(checked(ncclCommCuDevice(comm, &device), "parent device"));
    NCCL_M2N_CHECK(checked(ncclGetVersion(&version), "NCCL version"));
  }
  NCCL_M2N_CHECK_ARG(version >= NCCL_VERSION(2, 30, 7), rank, "Connectors require NCCL 2.30.7 or newer");
  NCCL_M2N_CHECK_ARG(ranks > 0 && static_cast<size_t>(ranks) <= std::numeric_limits<size_t>::max() / sizeof(M2nRegistrationSeal),
                     rank, "Connector process identity exchange size overflow");
  const size_t scratchBytes = std::max(size_t{256}, static_cast<size_t>(ranks) * sizeof(M2nRegistrationSeal));
  ncclResult_t local = connector ? ncclSuccess : ncclInvalidArgument;
  if (!processIdentityReady) {
    const auto identityResult = randomIdentity(processIdentity, sizeof(processIdentity));
    if (identityResult != ncclSuccess) local = identityResult;
    else processIdentityReady = true;
  }
  if (handleResult != ncclSuccess) local = handleResult;
  deadline.setRank(rank);

  ncclM2nConnector_t token = nullptr;
  M2nConnectorState* state = nullptr;
  try {
    if (failPoint("state", rank)) throw std::bad_alloc();
    if (nextConnectorId == std::numeric_limits<uintptr_t>::max()) throw std::bad_alloc();
    auto owned = std::make_unique<M2nConnectorState>();
    owned->handle = std::move(handleState);
    owned->parent = comm;
    owned->rank = rank;
    owned->ranks = ranks;
    owned->device = device;
    std::memcpy(owned->processIdentity, processIdentity, sizeof(processIdentity));
    owned->peerProcessIdentities.resize(static_cast<size_t>(ranks) * sizeof(processIdentity));
    owned->scratchBytes = scratchBytes;
    token = reinterpret_cast<ncclM2nConnector_t>(nextConnectorId++);
    state = owned.get();
    connectors.emplace(token, std::move(owned));
  } catch (const std::bad_alloc&) {
    state = nullptr;
    NCCL_M2N_SET_ERROR("GetConnectorFromComm: failed to reserve connector state");
    local = ncclSystemError;
  }

  ncclResult_t result = ncclSuccess;
  ncclResult_t cleanup = ncclSuccess;
  {
    M2nApiUnlock unlock;
    DeviceGuard deviceGuard;
    result = deviceGuard.select(device);
    cudaStream_t stream = nullptr;
    void* scratch = nullptr;
    if (result == ncclSuccess) result = cudaChecked(cudaMalloc(&scratch, scratchBytes), "allocate status scratch");
    // A scratch-allocation/device failure cannot be agreed with NCCL: no usable
    // GPU status buffer exists. This bootstrap failure remains fail-stop.
    if (result == ncclSuccess) {
      const auto streamResult = cudaChecked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create control stream");
      if (streamResult != ncclSuccess) local = streamResult;  // Agree using the default stream.
      ncclResult_t all;
      result = agree(comm, stream, scratch, local, &all);
      if (result == ncclSuccess) result = all;
    }
    if (result == ncclSuccess) {
      state->stream = stream;
      state->scratch = scratch;
      stream = nullptr;
      scratch = nullptr;
      bool transportFailed = false;
      result = bindLocalPeers(*state);
      if (result == ncclSuccess) {
        result = bootstrap(*state, &transportFailed);
        // After a timeout, control work may still be stuck: keep the state (it stays quarantined) instead of a sync.
        if (result != ncclSuccess)
          cleanup = m2nGetRuntimeStatus() != ncclSuccess ? m2nGetRuntimeStatus() : release(*state, transportFailed);
      } else {
        // Binding failed before any owned child/NCCL pinned-host allocations.
        state->localPeers.reset();
        cleanup = release(*state, true);
      }
    }
    // After a timeout the status allreduce may still use them: leak instead of a cudaFree that waits.
    if (m2nGetRuntimeStatus() == ncclSuccess) {
      if (scratch) NCCL_M2N_CUDACHECK_WARN(cudaFree(scratch));
      if (stream) NCCL_M2N_CUDACHECK_WARN(cudaStreamDestroy(stream));
    }
  }
  if (result != ncclSuccess) {
    if (cleanup == ncclSuccess) connectors.erase(token);
    else if (state) state->phase = M2nConnectorPhase::Failed;
    if (ncclM2nGetLastError()[0] == '\0') NCCL_M2N_SET_ERROR("GetConnectorFromComm failed: %s", ncclGetErrorString(result));
    return cleanup == ncclTimeout ? ncclTimeout : result;  // a timeout is terminal for the process
  }
  state->phase = M2nConnectorPhase::Ready;
  *connector = token;
  RESHARD_INFO(rank, "Connector ready: ranks=%d local_ranks=%d control=owned transport=collectives",
               ranks, state->localPeers->count());
  return ncclSuccess;
}

extern "C" ncclResult_t ncclM2nConnectorDestroy(ncclM2nConnector_t connector) {
  M2nApiLock apiLock;
  m2nClearLastError();
  const auto it = connectors.find(connector);
  NCCL_M2N_CHECK_ARG(it != connectors.end(), -1, "ConnectorDestroy: unknown or already destroyed connector");
  auto* state = it->second.get();
  if (state->phase != M2nConnectorPhase::Ready) {
    NCCL_M2N_FAIL(ncclInvalidUsage, state->rank, "ConnectorDestroy: connector is busy or failed");
  }
  NCCL_M2N_CHECK_ARG(!m2nGroupIsActive(), state->rank, "ConnectorDestroy: cannot run inside an M2N group");
  M2nCallDeadline deadline;
  deadline.start(m2nResolveTimeoutMs(state->handle->config), "connector destroy");
  deadline.setRank(state->rank);
  state->phase = M2nConnectorPhase::Closing;
  ncclResult_t result;
  bool teardownStarted = false;
  bool healthyRefusal = false;
  DeviceGuard deviceGuard;
  result = deviceGuard.select(state->device);
  if (result != ncclSuccess) { state->phase = M2nConnectorPhase::Failed; return result; }
  {
    M2nApiUnlock unlock;
    ncclResult_t all;
    result = agree(state->control, state->stream, state->scratch,
                   state->liveRequests ? ncclInvalidUsage : ncclSuccess, &all);
    if (result == ncclSuccess) { healthyRefusal = all != ncclSuccess; result = all; }
  }
  if (result == ncclSuccess) {
    teardownStarted = true;
    if (!state->tensorCommunicators.empty()) {
      state->retirement->device = state->device;
      state->retirement->communicators = std::move(state->tensorCommunicators);
      state->handle->runtime->retire(std::move(state->retirement));
    }
    M2nApiUnlock unlock;
    result = release(*state, false);
  }
  if (result == ncclSuccess) connectors.erase(connector);
  else state->phase = !teardownStarted && healthyRefusal ? M2nConnectorPhase::Ready : M2nConnectorPhase::Failed;
  return result;
}

#ifdef NCCL_M2N_TESTING
ncclResult_t m2nTestConnectorSnapshot(ncclM2nConnector_t connector, uint64_t* generation, size_t* cached, size_t* rounds) {
  M2nApiLock apiLock;
  auto* c = m2nFindConnector(connector);
  if (!c || !generation || !cached || !rounds) return ncclInvalidArgument;
  *generation = c->generation; *cached = c->tensorCommunicators.size(); *rounds = c->lastSyncRounds;
  return ncclSuccess;
}
#endif
