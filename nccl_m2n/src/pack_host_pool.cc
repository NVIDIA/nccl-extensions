// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pack_host_pool.h"
#include "reshard_group_pool.h"
#include "reshard_internal.h"
#include <algorithm>
#include <cstring>
#include <list>
#include <new>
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

// Small, cold-only control scratch; independent of the tensor staging budget.
// An error may leave NCCL touching it: retain it and quarantine instead of
// freeing memory whose completion is unproven. Successful exchanges are synced.
struct ControlScratch {
  void* pointer = nullptr;
  bool complete = false;
  ~ControlScratch() {
    if (pointer == nullptr) return;
    if (complete) {
      NCCL_M2N_CUDACHECK_WARN(cudaFree(pointer));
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
ncclResult_t exchange(ncclComm_t parent, int rank, int size, const T& local, void* scratch, cudaStream_t stream,
                      std::vector<T>* records) {
  records->assign(size, {});
  auto* send = static_cast<char*>(scratch);
  auto* receive = send + sizeof(T);
  const size_t total = sizeof(T) * static_cast<size_t>(size);
  NCCL_M2N_CUDACHECK(cudaMemcpyAsync(send, &local, sizeof(T), cudaMemcpyHostToDevice, stream));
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
    NCCL_M2N_CUDACHECK(cudaMemcpyAsync(records->data(), receive, total, cudaMemcpyDeviceToHost, stream));
    NCCL_M2N_CUDACHECK(cudaStreamSynchronize(stream));
  }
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
    ControlScratch scratch;
    const size_t itemBytes = std::max(sizeof(Participant), sizeof(Claim));
    size_t bytes = 0;
    NCCL_M2N_CHECK_ARG(size > 0 && m2nCheckedMulSize(itemBytes, static_cast<size_t>(size) + 1, &bytes), rank,
                       "HOST PACK pool control scratch size overflow");
    NCCL_M2N_CUDACHECK(cudaMalloc(&scratch.pointer, bytes));
    std::vector<Participant> members;
    NCCL_M2N_CHECK(exchange(parent, rank, size, local, scratch.pointer, stream, &members));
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
    NCCL_M2N_CHECK(exchange(parent, rank, size, claim, scratch.pointer, stream, &claims));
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
    auto* token = static_cast<int*>(scratch.pointer);
    NCCL_M2N_CUDACHECK(cudaMemsetAsync(token, 0, sizeof(int), stream));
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
      NCCL_M2N_CUDACHECK(cudaStreamSynchronize(stream));
    }
    scratch.complete = true;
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

void hostPackPoolFinalize() {
  if (owners.empty() && aliases.empty()) return;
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
  aliases.clear();
  owners.clear();
  if (restore) NCCL_M2N_CUDACHECK_WARN(cudaSetDevice(saved));
}
