// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pack_host_pool.h"
#include "reshard_group_pool.h"
#include "reshard_internal.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <list>
#include <new>
#include <set>
#include <thread>
#include <unistd.h>

struct HostPackAgOwner {
  int device = -1, lane = -1;
  std::vector<uint64_t> key;
  ncclUniqueId instance{};
  ncclComm_t comm = nullptr;
  cudaEvent_t completion = nullptr;
  std::shared_ptr<ReshardEventUseState> use;
  bool ready = false;
};

namespace {
constexpr size_t kPoolLimit = 256;
struct Alias {
  ncclComm_t parent;
  int device;
  std::vector<size_t> key;
  HostPackAgOwner* owner;
};
std::list<HostPackAgOwner> owners;
std::list<Alias> aliases;

struct Participant {
  uint64_t uuid[2], process;
  ReshardGroupFingerprint profile;
  int slot, slots, capacity;
};
struct Claim {
  int hit = 0; // -1 = another cold construction is in flight; never reuse it.
  ncclUniqueId instance{};
};

// A blocking wait (stream sync, pageable copy, cudaFree) or a launch into a
// full queue holds a CUDA driver lock until queued work drains. NCCL's proxy
// thread needs the same lock (cudaHostRegister, legacy host-memory path) to
// finish a connection a peer is building. If queued work waits on that peer,
// the ranks deadlock. So HOST PACK makes every connection in a cold call,
// which all parent ranks enter together and leave through a barrier before
// any of them queues data (hostPackPreConnect, hostPackFinishConnect). Its own waits poll events
// outside the driver; host copies are pinned and nothing is freed mid-epoch.
// The growing sleep (capped at 100 us) lets a waiting lock writer, the proxy,
// run between queries. An async error on a watched communicator ends the wait,
// and so does the call deadline (ncclTimeout) or a terminal M2N.
ncclResult_t pollEvent(cudaEvent_t event, const std::vector<ncclComm_t>& comms) {
  int sleepUs = 0;
  for (;;) {
    // Sample expiry before the query, so work that finished meanwhile never counts as a timeout.
    const bool expired = m2nGetRuntimeStatus() != ncclSuccess || m2nDeadlinePassed();
    const cudaError_t result = cudaEventQuery(event);
    if (result != cudaErrorNotReady) {
      NCCL_M2N_CUDACHECK(result);
      return ncclSuccess;
    }
    for (ncclComm_t c : comms) {
      ncclResult_t async = ncclSuccess;
      NCCL_M2N_CHECK(ncclCommGetAsyncError(c, &async));
      if (async != ncclSuccess && async != ncclInProgress) {
        return async;
      }
    }
    if (expired) {
      NCCL_M2N_CHECK(m2nCheckDeadline("a HOST PACK control event"));
    }
    if (sleepUs == 0) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(sleepUs));
    }
    sleepUs = std::min(2 * sleepUs + 1, 100);
  }
}

// Small, cold-only control scratch; independent of the tensor staging budget.
// Kept per device for the pool epoch and freed only in hostPackPoolFinalize.
struct ControlScratch {
  int device = -1;
  size_t bytes = 0;
  void* deviceBuffer = nullptr;
  void* hostBuffer = nullptr;
  cudaEvent_t done = nullptr;
  bool busy = false; // a construction may run while the API lock is released
};
std::list<ControlScratch> scratches; // stable addresses; all freed at finalize

// Records stream progress (all earlier work on the stream) and waits for it by polling.
ncclResult_t pollStreamDone(const ControlScratch& scratch, const std::vector<ncclComm_t>& watch, cudaStream_t stream) {
  NCCL_M2N_CUDACHECK(cudaEventRecord(scratch.done, stream));
  return pollEvent(scratch.done, watch);
}

// Connections a parent already has, and the layouts whose cold call made them.
// Keyed by parent handle like the pool aliases (a parent lives until finalize); cleared at finalize.
struct ParentConnections {
  ncclComm_t parent;
  std::set<std::vector<size_t>> layouts;
  std::set<int> sendPeers, receivePeers;
  bool connecting = false; // a cold connect runs with the API lock released
};
std::list<ParentConnections> connections;
constexpr size_t kLayoutLimit = 4096;

// Earlier queued work may wait on any pooled AG lane (owned until finalize). Other
// parents are not watched: only this call's parent is known to be valid now. Call with
// the API lock held: other threads may add owners while a wait runs unlocked.
std::vector<ncclComm_t> watchedComms(ncclComm_t parent) {
  std::vector<ncclComm_t> comms{parent};
  for (const auto& owner : owners) {
    if (owner.ready) {
      comms.push_back(owner.comm);
    }
  }
  return comms;
}

// Global geometry of a call; identical on every parent rank (README contract).
std::vector<size_t> layoutKey(const ncclDistTensor_t* src, const ncclDistTensor_t* dst) {
  std::vector<size_t> key;
  for (const ncclDistTensor_t* t : {src, dst}) {
    key.push_back(static_cast<size_t>(t->ndims));
    key.push_back(static_cast<size_t>(t->dtype));
    for (int d = 0; d < t->ndims; ++d) {
      key.push_back(t->localShape[d]);
    }
    key.push_back(static_cast<size_t>(t->mesh->startRank));
    key.push_back(static_cast<size_t>(t->mesh->ndims));
    for (int a = 0; a < t->mesh->ndims; ++a) {
      key.push_back(static_cast<size_t>(t->mesh->dims[a]));
      key.push_back(static_cast<size_t>(static_cast<int64_t>(t->placements[a])));
    }
  }
  return key;
}

// Called with the API lock held. Marks the returned scratch busy.
ncclResult_t getControlScratch(int device, size_t bytes, ControlScratch** out) {
  for (auto& scratch : scratches) {
    if (!scratch.busy && scratch.device == device && scratch.bytes >= bytes) {
      scratch.busy = true;
      *out = &scratch;
      return ncclSuccess;
    }
  }
  scratches.emplace_back();
  auto& scratch = scratches.back();
  scratch.device = device;
  scratch.busy = true; // a failed allocation is never reused
  NCCL_M2N_CUDACHECK(cudaMalloc(&scratch.deviceBuffer, bytes));
  NCCL_M2N_CUDACHECK(cudaMallocHost(&scratch.hostBuffer, bytes));
  NCCL_M2N_CUDACHECK(cudaEventCreateWithFlags(&scratch.done, cudaEventDisableTiming));
  scratch.bytes = bytes;
  *out = &scratch;
  return ncclSuccess;
}

// Releases the scratch on success. An error may leave NCCL touching it: keep
// it busy and quarantine the epoch so finalize retains it instead of freeing
// memory whose completion is unproven.
struct ScratchLease {
  ControlScratch* scratch = nullptr; // null: nothing leased yet
  bool complete = false;
  ~ScratchLease() {
    if (scratch == nullptr) {
      return;
    }
    if (complete) {
      scratch->busy = false;
    } else {
      reshardRequireResourceQuarantine();
    }
  }
};

bool good(ncclResult_t result) {
  return result == ncclSuccess || result == ncclInProgress;
}

// Metadata-only gather+broadcast using parent P2P, NOT a parent NCCL
// AllGather/AllReduce. Avoid initializing another parent collective data path
// solely to discover that an AG communicator can be reused.
template <class T>
ncclResult_t exchange(ncclComm_t parent,
                      int rank,
                      int size,
                      const T& local,
                      const ControlScratch& scratch,
                      const std::vector<ncclComm_t>& watch,
                      cudaStream_t stream,
                      std::vector<T>* records) {
  records->assign(size, {});
  auto* send = static_cast<char*>(scratch.deviceBuffer);
  auto* receive = send + sizeof(T);
  auto* hostSend = static_cast<char*>(scratch.hostBuffer);
  auto* hostReceive = hostSend + sizeof(T);
  const size_t total = sizeof(T) * static_cast<size_t>(size);
  // The previous exchange ended drained, so the pinned buffer is idle.
  std::memcpy(hostSend, &local, sizeof(T));
  NCCL_M2N_CUDACHECK(cudaMemcpyAsync(send, hostSend, sizeof(T), cudaMemcpyHostToDevice, stream));
  if (rank == 0) NCCL_M2N_CUDACHECK(cudaMemcpyAsync(receive, send, sizeof(T), cudaMemcpyDeviceToDevice, stream));
  {
    M2nApiUnlock unlock;
    ncclResult_t status = ncclGroupStart();
    if (!good(status)) return status;
    if (rank == 0) {
      for (int peer = 1; peer < size && good(status); ++peer)
        status = ncclRecv(receive + peer * sizeof(T), sizeof(T), ncclUint8, peer, parent, stream);
    } else {
      status = ncclSend(send, sizeof(T), ncclUint8, 0, parent, stream);
    }
    const auto ended = ncclGroupEnd();
    NCCL_M2N_CHECK(status);
    NCCL_M2N_CHECK(ended);
    NCCL_M2N_CHECK(m2nWaitCommReady(parent));
    status = ncclGroupStart();
    if (!good(status)) return status;
    if (rank == 0) {
      for (int peer = 1; peer < size && good(status); ++peer)
        status = ncclSend(receive, total, ncclUint8, peer, parent, stream);
    } else {
      status = ncclRecv(receive, total, ncclUint8, 0, parent, stream);
    }
    const auto broadcastEnded = ncclGroupEnd();
    NCCL_M2N_CHECK(status);
    NCCL_M2N_CHECK(broadcastEnded);
    NCCL_M2N_CHECK(m2nWaitCommReady(parent));
    NCCL_M2N_CUDACHECK(cudaMemcpyAsync(hostReceive, receive, total, cudaMemcpyDeviceToHost, stream));
    NCCL_M2N_CHECK(pollStreamDone(scratch, watch, stream));
  }
  std::memcpy(records->data(), hostReceive, total);
  return ncclSuccess;
}

HostPackAgOwner* findOwner(int device, const std::vector<uint64_t>& key) {
  for (auto& owner : owners)
    if (owner.device == device && owner.key == key) return &owner;
  return nullptr;
}

struct Description {
  std::vector<uint64_t> key;
  ReshardGroupFingerprint fingerprint;
  int lane, root;
};

ncclResult_t describe(const ncclDistTensor_t* dst, const ncclReshardMeshGroupInfo& info, int shard,
                      const std::vector<Participant>& members, Description* description) {
  const int root = getMeshRank(dst, &info, shard, 0);
  const auto& first = members[root];
  NCCL_M2N_CHECK_ARG(first.slots > 0 && first.slot >= 0 && first.slot < first.slots, root,
                     "HOST PACK AG pool has an invalid agreed resource lane");
  description->root = root;
  description->lane = first.slot;
  auto& key = description->key;
  key = {static_cast<uint64_t>(info.repCount), static_cast<uint64_t>(first.slot), static_cast<uint64_t>(first.slots),
         first.profile.lo, first.profile.hi};
  for (int replica = 0; replica < info.repCount; ++replica) {
    const int parentRank = getMeshRank(dst, &info, shard, replica);
    const auto& member = members[parentRank];
    NCCL_M2N_CHECK_ARG(member.slots == first.slots && member.profile == first.profile, parentRank,
                       "HOST PACK generator staging profiles disagree");
    // Local slots may differ. The group's replica0 proposes the common AG
    // lane; each local staging slot retains its own independent event fence.
    key.push_back(member.uuid[0]);
    key.push_back(member.uuid[1]);
    key.push_back(member.process);
    key.push_back(replica);
  }
  description->fingerprint = {1469598103934665603ULL, 1609587929392839161ULL};
  reshardGroupHashBytes(&description->fingerprint, key.data(), key.size() * sizeof(key[0]));
  return ncclSuccess;
}
} // namespace

ncclResult_t hostPackGetPooledGroup(ncclComm_t parent, int device, int rank, int size, const ncclDistTensor_t* dst,
                                    const HostPackPlan& plan, cudaStream_t stream, HostPackAgOwner** out) {
  try {
    NCCL_M2N_CHECK_ARG(!reshardResourcesNeedQuarantine(), rank, "HOST PACK AG pool epoch is quarantined");
    const auto topology = hostPackTopologyKey(dst);
    for (auto& alias : aliases) {
      if (alias.parent == parent && alias.device == device && alias.key == topology) {
        *out = alias.owner;
        return ncclSuccess;
      }
    }
    Participant local{};
    cudaDeviceProp properties{};
    NCCL_M2N_CUDACHECK(cudaGetDeviceProperties(&properties, device));
    std::memcpy(local.uuid, properties.uuid.bytes, sizeof(local.uuid));
    local.process = static_cast<uint64_t>(getpid());
    local.slot = getStagingPhysicalSlotIndex(parent);
    local.slots = reshardStagingTotalSlots();
    local.capacity = aliases.size() < kPoolLimit && owners.size() < kPoolLimit;
    local.profile = {1469598103934665603ULL, 1609587929392839161ULL};
    for (int i = 0; i < gReshardStagingBucketCount; ++i) {
      reshardGroupHashBytes(&local.profile, &gReshardStagingBuckets[i].size, sizeof(size_t));
      reshardGroupHashBytes(&local.profile, &gReshardStagingBuckets[i].numSlots, sizeof(int));
    }
    const size_t itemBytes = std::max(sizeof(Participant), sizeof(Claim));
    size_t bytes = 0;
    NCCL_M2N_CHECK_ARG(size > 0 && m2nCheckedMulSize(itemBytes, static_cast<size_t>(size) + 1, &bytes), rank,
                       "HOST PACK pool control scratch size overflow");
    ControlScratch* scratch = nullptr;
    NCCL_M2N_CHECK(getControlScratch(device, bytes, &scratch));
    ScratchLease lease{scratch};
    std::vector<Participant> members;
    NCCL_M2N_CHECK(exchange(parent, rank, size, local, *scratch, watchedComms(parent), stream, &members));
    for (const auto& member : members)
      NCCL_M2N_CHECK_ARG(member.capacity, rank, "HOST PACK AG pool capacity exhausted; finalize the epoch");
    ncclReshardMeshGroupInfo info{};
    computeMeshGroupInfo(dst, dst->mesh->startRank, &info);
    std::vector<Description> descriptions(info.shardCount);
    for (int shard = 0; shard < info.shardCount; ++shard)
      NCCL_M2N_CHECK(describe(dst, info, shard, members, &descriptions[shard]));
    HostPackAgOwner* owner = nullptr;
    Claim claim;
    if (plan.replica >= 0) {
      owner = findOwner(device, descriptions[plan.destinationShard].key);
      claim.hit = owner == nullptr ? 0 : owner->ready ? 1 : -1;
      if (owner != nullptr) claim.instance = owner->instance;
      else if (plan.replica == 0) NCCL_M2N_CHECK(ncclGetUniqueId(&claim.instance));
    }
    std::vector<Claim> claims;
    NCCL_M2N_CHECK(exchange(parent, rank, size, claim, *scratch, watchedComms(parent), stream, &claims));
    std::vector<bool> reuse(info.shardCount, false);
    for (int shard = 0; shard < info.shardCount; ++shard) {
      int present = 0, missing = 0;
      const auto& reference = claims[descriptions[shard].root];
      for (int replica = 0; replica < info.repCount; ++replica) {
        const auto& peer = claims[getMeshRank(dst, &info, shard, replica)];
        NCCL_M2N_CHECK_ARG(peer.hit >= 0, rank, "Concurrent HOST PACK AG pool construction is unsupported");
        present |= peer.hit;
        missing |= !peer.hit;
        if (peer.hit && reference.hit) {
          NCCL_M2N_CHECK_ARG(std::memcmp(&peer.instance, &reference.instance, sizeof(ncclUniqueId)) == 0, rank,
                             "HOST PACK AG pool communicator instances disagree");
        }
      }
      const auto hit = reshardClassifyPoolHits(present, missing);
      NCCL_M2N_CHECK_ARG(hit != ReshardPoolHit::Partial, rank, "Partial HOST PACK AG pool hit; refusing unsafe reuse");
      reuse[shard] = hit == ReshardPoolHit::All;
    }
    if (plan.replica >= 0) {
      const auto& description = descriptions[plan.destinationShard];
      if (!reuse[plan.destinationShard]) {
        owners.emplace_back();
        owner = &owners.back();
        owner->device = device;
        owner->key = description.key;
        owner->lane = description.lane;
        owner->instance = claims[description.root].instance;
        owner->use = std::make_shared<ReshardEventUseState>();
        NCCL_M2N_CUDACHECK(cudaEventCreateWithFlags(&owner->completion, cudaEventDisableTiming));
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        config.commName = "m2n-host-pack-pooled-replicas";
        /* With a call timeout, non-blocking: the init and every later AllGather
         * then return to the wait that ends at the deadline instead of blocking
         * inside NCCL. Without one, blocking: a non-blocking launch costs about
         * 5-9% of steady-state PACK_HOST latency. The pooled comm keeps the mode
         * of the call that created it. */
        if (m2nIsDeadlineActive()) config.blocking = 0;
        {
          M2nApiUnlock unlock;
          NCCL_M2N_CHECK(ncclCommInitRankConfig(&owner->comm, info.repCount, owner->instance, plan.replica, &config));
          NCCL_M2N_CHECK(m2nWaitCommReady(owner->comm));
        }
        owner->ready = true;
      }
      RESHARD_INFO(rank, "pack-host-pool: action=%s rank=%d lane=%d/%d group=%016llx:%016llx",
                   reuse[plan.destinationShard] ? "reuse" : "create", rank, description.lane, local.slots,
                   (unsigned long long)description.fingerprint.hi, (unsigned long long)description.fingerprint.lo);
    }
    // Final cold rendezvous prevents new data submissions overtaking another
    // participant's communicator construction. Only P2P and tiny control data.
    auto* token = static_cast<int*>(scratch->deviceBuffer);
    NCCL_M2N_CUDACHECK(cudaMemsetAsync(token, 0, sizeof(int), stream));
    const auto watch = watchedComms(parent);
    {
      M2nApiUnlock unlock;
      NCCL_M2N_CHECK(ncclGroupStart());
      auto sent = ncclSend(token, 1, ncclInt, (rank + 1) % size, parent, stream);
      auto received = good(sent) ? ncclRecv(token + 1, 1, ncclInt, (rank + size - 1) % size, parent, stream) : sent;
      auto ended = ncclGroupEnd();
      NCCL_M2N_CHECK(sent);
      NCCL_M2N_CHECK(received);
      NCCL_M2N_CHECK(ended);
      NCCL_M2N_CHECK(m2nWaitCommReady(parent));
      NCCL_M2N_CHECK(pollStreamDone(*scratch, watch, stream));
    }
    lease.complete = true;
    aliases.push_back({parent, device, topology, owner});
    *out = owner;
    return ncclSuccess;
  } catch (const std::bad_alloc&) {
    reshardRequireResourceQuarantine();
    NCCL_M2N_FAIL(ncclSystemError, rank, "HOST PACK AG pool host allocation failed");
  }
}

ncclResult_t hostPackPooledAllGather(HostPackAgOwner* owner, const void* stripe, void* destination, size_t bytes,
                                     cudaStream_t stream) {
  NCCL_M2N_CHECK_ARG(owner != nullptr && owner->ready && !reshardResourcesNeedQuarantine(), -1,
                     "HOST PACK AG owner is unavailable");
  ReshardEventUse use;
  NCCL_M2N_CHECK(reshardPrepareEventUse(owner->completion, owner->use, stream, &use, "HOST PACK AG lane"));
  ncclResult_t result;
  {
    M2nApiUnlock unlock;
    result = ncclAllGather(stripe, destination, bytes, ncclUint8, owner->comm, stream);
    if (good(result)) result = m2nWaitCommReady(owner->comm);
  }
  if (!good(result)) {
    owner->use->bPoisoned = true;
    reshardRequireResourceQuarantine();
    return result;
  }
  const auto recorded = reshardRecordEventUse(&use, stream, "HOST PACK AG lane");
  if (recorded != ncclSuccess) reshardRequireResourceQuarantine();
  return recorded;
}

// State a cold call carries from hostPackPreConnect to hostPackFinishConnect.
struct HostPackColdState {
  struct Agreement {
    ReshardGroupFingerprint layout;
    uint64_t failed; // checked by all ranks, so one rank's error cannot strand the others
  };
  ncclComm_t parent = nullptr;
  int rank = 0;
  int size = 0;
  ParentConnections* known = nullptr; // stable: connections is a std::list
  std::vector<size_t> key;
  std::set<int> sends, receives;
  Agreement local{{1469598103934665603ULL, 1609587929392839161ULL}, 0};
  ScratchLease lease;
  ~HostPackColdState() {
    known->connecting = false;
  }
};

HostPackColdCall::HostPackColdCall() = default;
HostPackColdCall::~HostPackColdCall() = default;

ncclResult_t hostPackPreConnect(ncclComm_t parent,
                                int device,
                                int rank,
                                int size,
                                const ncclDistTensor_t* src,
                                const ncclDistTensor_t* dst,
                                const HostPackPlan& plan,
                                cudaStream_t stream,
                                HostPackColdCall* cold) {
  try {
    auto known = std::find_if(connections.begin(), connections.end(), [&](const ParentConnections& c) {
      return c.parent == parent;
    });
    if (known == connections.end()) {
      known = connections.insert(connections.end(), {parent, {}, {}, {}, false});
    }
    NCCL_M2N_CHECK_ARG(!known->connecting, rank, "Concurrent HOST PACK calls on one parent are unsupported");
    auto key = layoutKey(src, dst);
    if (known->layouts.count(key) != 0) { // hot: no new connection, no wait
      return ncclSuccess;
    }
    cold->state.reset(new HostPackColdState);
    HostPackColdState& s = *cold->state;
    s.known = &*known; // the state's destructor clears the flag
    known->connecting = true;
    s.parent = parent;
    s.rank = rank;
    s.size = size;
    s.key = std::move(key);
    for (const auto& op : plan.sends) {
      if (known->sendPeers.count(op.peer) == 0) {
        s.sends.insert(op.peer);
      }
    }
    for (const auto& op : plan.receives) {
      if (known->receivePeers.count(op.peer) == 0) {
        s.receives.insert(op.peer);
      }
    }
    reshardGroupHashBytes(&s.local.layout, s.key.data(), s.key.size() * sizeof(s.key[0]));
    const size_t exchangeBytes = sizeof(s.local) * (static_cast<size_t>(size) + 1);
    // Like pool setup, a local allocation failure here precedes any exchange and quarantines.
    NCCL_M2N_CHECK(getControlScratch(device, exchangeBytes + 1 + s.receives.size(), &s.lease.scratch));
    // Agree first: a rank at another layout would leave warm-up P2P unmatched and hang.
    std::vector<HostPackColdState::Agreement> records;
    NCCL_M2N_CHECK(exchange(parent, rank, size, s.local, *s.lease.scratch, watchedComms(parent), stream, &records));
    for (int peer = 0; peer < size; ++peer) {
      NCCL_M2N_CHECK_ARG(records[peer].layout == s.local.layout,
                         rank,
                         "HOST PACK first use of a layout disagrees across parent ranks; call in the same order");
    }
    // 1-byte P2P per new peer makes NCCL connect it now: a peer's first P2P marks all its
    // p2pnChannelsPerPeer channels for connection, whatever the size (NCCL p2pTaskAppend).
    // Each receive gets its own byte.
    auto* warm = static_cast<char*>(s.lease.scratch->deviceBuffer) + exchangeBytes;
    NCCL_M2N_CUDACHECK(cudaMemsetAsync(warm, 0, 1 + s.receives.size(), stream));
    if (!s.sends.empty() || !s.receives.empty()) {
      M2nApiUnlock unlock;
      ncclResult_t status = ncclGroupStart();
      if (!good(status)) {
        return status;
      }
      for (auto peer = s.sends.begin(); peer != s.sends.end() && good(status); ++peer) {
        status = ncclSend(warm, 1, ncclUint8, *peer, parent, stream);
      }
      char* byte = warm + 1;
      for (auto peer = s.receives.begin(); peer != s.receives.end() && good(status); ++peer) {
        status = ncclRecv(byte++, 1, ncclUint8, *peer, parent, stream);
      }
      const auto ended = ncclGroupEnd();
      NCCL_M2N_CHECK(status);
      NCCL_M2N_CHECK(ended);
      NCCL_M2N_CHECK(m2nWaitCommReady(parent));
    }
    return ncclSuccess;
  } catch (const std::bad_alloc&) {
    reshardRequireResourceQuarantine();
    NCCL_M2N_FAIL(ncclSystemError, rank, "HOST PACK cold connect host allocation failed");
  }
}

ncclResult_t hostPackFinishConnect(HostPackColdCall* cold,
                                   HostPackAgOwner* group,
                                   const ncclDistTensor_t* dst,
                                   const HostPackPlan& plan,
                                   cudaStream_t stream) {
  if (!cold->state) { // hot call
    return ncclSuccess;
  }
  HostPackColdState& s = *cold->state;
  try {
    if (group != nullptr) {
      // Connect the AG lane at this layout's payload size: NCCL picks the algorithm, and so
      // the connections, by size. It gathers zeros; this call's real AG overwrites all of dst.
      // Only destination ranks have a lane, and they never read src (the meshes are disjoint).
      auto* stripe = static_cast<char*>(dst->dataPtr) + plan.stripeOffset;
      NCCL_M2N_CUDACHECK(cudaMemsetAsync(stripe, 0, plan.stripeBytes, stream));
      NCCL_M2N_CHECK(hostPackPooledAllGather(group, stripe, dst->dataPtr, plan.stripeBytes, stream));
    }
    // The barrier's inputs exist before the record: past here a local failure only sets
    // `failed`, which the barrier reports to all ranks.
    const auto watch = watchedComms(s.parent);
    std::vector<HostPackColdState::Agreement> records;
    records.reserve(s.size);
    // Record before the barrier, which reports a failure to all ranks. Every rank sees
    // the same layout sequence, so all clear together; cleared layouts only repeat this
    // handshake, and connected peers stay known.
    try {
      if (s.known->layouts.size() >= kLayoutLimit) {
        s.known->layouts.clear();
      }
      s.known->layouts.insert(std::move(s.key));
      s.known->sendPeers.insert(s.sends.begin(), s.sends.end());
      s.known->receivePeers.insert(s.receives.begin(), s.receives.end());
    } catch (const std::bad_alloc&) {
      s.local.failed = 1;
    }
    // Barrier: rank 0 answers only after every rank's warm-up ran, so no rank
    // queues this call's data before all its connections exist.
    NCCL_M2N_CHECK(exchange(s.parent, s.rank, s.size, s.local, *s.lease.scratch, watch, stream, &records));
    for (int peer = 0; peer < s.size; ++peer) {
      NCCL_M2N_CHECK_ARG(!records[peer].failed, peer, "HOST PACK cold connect failed on a parent rank");
    }
    s.lease.complete = true;
    cold->state.reset();
    return ncclSuccess;
  } catch (const std::bad_alloc&) {
    reshardRequireResourceQuarantine();
    NCCL_M2N_FAIL(ncclSystemError, s.rank, "HOST PACK cold connect host allocation failed");
  }
}

void hostPackPoolFinalize() {
  connections.clear();
  if (owners.empty() && aliases.empty() && scratches.empty()) {
    return;
  }
  int saved = -1;
  const bool restore = cudaGetDevice(&saved) == cudaSuccess;
  if (!reshardResourcesNeedQuarantine()) {
    for (auto& owner : owners) {
      const auto selected = cudaSetDevice(owner.device);
      const auto drained =
        selected == cudaSuccess && owner.completion != nullptr ? cudaEventSynchronize(owner.completion) : selected;
      if (selected != cudaSuccess || drained != cudaSuccess) {
        RESHARD_WARN(-1, "HOST PACK AG completion is unproven; retaining pooled resources");
        reshardRequireResourceQuarantine();
        break;
      }
      if (owner.comm != nullptr && ncclCommDestroy(owner.comm) != ncclSuccess) {
        RESHARD_WARN(-1, "HOST PACK AG communicator destruction failed; retaining remaining resources");
        reshardRequireResourceQuarantine();
        break;
      }
      if (owner.completion != nullptr) NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(owner.completion));
    }
  }
  // Every exchange ended drained; free only if no error left NCCL possibly
  // touching a scratch. Otherwise retain it with the epoch.
  if (!reshardResourcesNeedQuarantine()) {
    for (auto& scratch : scratches) {
      if (cudaSetDevice(scratch.device) != cudaSuccess) {
        reshardRequireResourceQuarantine(); // cannot prove its buffers are freed
        continue;
      }
      if (scratch.deviceBuffer != nullptr) {
        NCCL_M2N_CUDACHECK_WARN(cudaFree(scratch.deviceBuffer));
      }
      if (scratch.hostBuffer != nullptr) {
        NCCL_M2N_CUDACHECK_WARN(cudaFreeHost(scratch.hostBuffer));
      }
      if (scratch.done != nullptr) {
        NCCL_M2N_CUDACHECK_WARN(cudaEventDestroy(scratch.done));
      }
    }
  }
  scratches.clear();
  aliases.clear();
  owners.clear();
  if (restore) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(saved));
}
