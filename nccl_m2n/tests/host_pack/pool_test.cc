// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// CPU transport/event simulator. No CUDA/NCCL libraries are loaded.
#include "pack_host_pool.h"
#include "reshard_group_pool.h"
#include "reshard_internal.h"
#include "m2n_timeout_stubs.h"
#include "reshard_split.h" // Existing DevComm-use forward declaration must stay compatible.
#include <algorithm>
#include <atomic>
#include <set>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>

struct ncclComm {
  int id, rank, size;
  bool ag;
  int sequence = 0;
};
namespace {
std::mutex api, network;
std::condition_variable progress;
thread_local int gpu = 0, parentIndex = 0, unlocked = 0;
std::atomic<int> nextId{100}, inits{0}, destroyed{0}, allocations{0}, events{0}, waits{0}, records{0}, gathers{0};
bool quarantine = false, failRecord = false;
std::string fault;
struct Message {
  std::vector<char> bytes;
};
struct Receive {
  void* pointer;
  size_t bytes;
  bool done = false;
};
using Wire = std::tuple<int, int, int>;
std::map<Wire, std::deque<Message>> sends;
std::map<Wire, std::deque<Receive*>> receives;
struct Operation {
  Wire wire;
  void* pointer;
  size_t bytes;
  bool send;
};
thread_local std::vector<Operation> operations;
thread_local bool grouping = false;
struct Gather {
  std::map<int, std::vector<char>> stripes;
  std::map<int, void*> destinations;
  int departed = 0;
};
std::map<std::pair<int, int>, Gather> collectives;
void match(const Wire& wire) {
  auto& s = sends[wire];
  auto& r = receives[wire];
  while (!s.empty() && !r.empty()) {
    assert(s.front().bytes.size() == r.front()->bytes);
    std::memcpy(r.front()->pointer, s.front().bytes.data(), r.front()->bytes);
    r.front()->done = true;
    s.pop_front();
    r.pop_front();
  }
}
} // namespace
void m2nSetLastError(const char*) {}
const char* ncclM2nGetLastError() {
  return "CPU pool test";
}
const char* ncclGetErrorString(ncclResult_t) {
  return "CPU NCCL";
}
const char* cudaGetErrorString(int) {
  return "CPU CUDA";
}
int cudaGetLastError() {
  return 0;
}
int cudaGetDevice(int* d) {
  *d = gpu;
  return 0;
}
int cudaSetDevice(int d) {
  gpu = d;
  return 0;
}
int cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
  std::memset(p, 0, sizeof(*p));
  std::memcpy(p->uuid.bytes, &d, sizeof(d));
  return 0;
}
int cudaMalloc(void** p, size_t n) {
  *p = std::malloc(n);
  ++allocations;
  return *p ? 0 : 1;
}
int cudaFree(void* p) {
  std::free(p);
  --allocations;
  return 0;
}
std::mutex pinnedLock;
std::map<const char*, size_t> pinned;
int cudaMallocHost(void** p, size_t n) {
  *p = std::malloc(n);
  ++allocations;
  std::lock_guard<std::mutex> lock(pinnedLock);
  pinned[static_cast<const char*>(*p)] = n;
  return *p ? 0 : 1;
}
int cudaFreeHost(void* p) {
  {
    std::lock_guard<std::mutex> lock(pinnedLock);
    assert(pinned.erase(static_cast<const char*>(p)) == 1);
  }
  std::free(p);
  --allocations;
  return 0;
}
// A pageable host copy waits on in-flight NCCL work while holding a CUDA
// driver lock that NCCL's proxy needs: host sides must be pinned.
bool isPinned(const void* p, size_t n) {
  std::lock_guard<std::mutex> lock(pinnedLock);
  const auto* c = static_cast<const char*>(p);
  auto it = pinned.upper_bound(c);
  if (it == pinned.begin()) {
    return false;
  }
  --it;
  return c + n <= it->first + it->second;
}
int cudaMemcpyAsync(void* d, const void* s, size_t n, int kind, cudaStream_t) {
  if (kind == cudaMemcpyHostToDevice) {
    assert(isPinned(s, n));
  }
  if (kind == cudaMemcpyDeviceToHost) {
    assert(isPinned(d, n));
  }
  std::memmove(d, s, n);
  return 0;
}
int cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) {
  std::memset(d, v, n);
  return 0;
}
// HOST PACK must wait by polling events, never inside a blocking CUDA call.
std::atomic<int> streamSyncs{0}, polls{0}, queryError{0};
std::atomic<bool> neverReady{false}, failAg{false};
ncclComm_t failedComm = nullptr;
thread_local int threadPolls = 0;
HostPackAgOwner* liveOwner = nullptr;
int cudaStreamSynchronize(cudaStream_t) {
  ++streamSyncs;
  return 0;
}
constexpr int kRecorded = 1 << 16;
int cudaEventRecord(cudaEvent_t e, cudaStream_t) {
  *static_cast<int*>(e) |= kRecorded;
  return 0;
}
int cudaEventQuery(cudaEvent_t e) {
  assert(unlocked > 0); // every wait polls with the API lock released
  assert(*static_cast<int*>(e) & kRecorded); // an unrecorded event would query complete at once
  if (queryError) {
    return queryError;
  }
  ++threadPolls;
  if (neverReady) {
    assert(threadPolls < 100000); // a missing error check fails here instead of hanging
    return cudaErrorNotReady;
  }
  return ++polls % 2 ? cudaErrorNotReady : 0;
}
int cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
  *e = new int(0);
  ++events;
  return 0;
}
int cudaEventDestroy(cudaEvent_t e) {
  delete static_cast<int*>(e);
  --events;
  return 0;
}
int cudaEventSynchronize(cudaEvent_t) {
  return 0;
}
int cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) {
  ++waits;
  return 0;
}
ncclResult_t reshardRecordCompletionEvent(cudaEvent_t e, cudaStream_t, const char*, bool* poisoned) {
  if (failRecord) {
    if (poisoned) *poisoned = true;
    return ncclUnhandledCudaError;
  }
  ++*static_cast<int*>(e);
  ++records;
  return ncclSuccess;
}
M2nApiUnlock::M2nApiUnlock() {
  assert(unlocked++ == 0);
  api.unlock();
  unlocked_ = true;
}
M2nApiUnlock::~M2nApiUnlock() {
  if (unlocked_) {
    api.lock();
    assert(--unlocked == 0);
  }
}
void reshardRequireResourceQuarantine() {
  quarantine = true;
}
bool reshardResourcesNeedQuarantine() {
  return quarantine;
}
int getStagingPhysicalSlotIndex(ncclComm_t) {
  // Replica1 deliberately assigns different local staging slots from replica0.
  return (parentIndex + (gpu >= 6 ? 1 : 0)) % reshardStagingTotalSlots();
}
ncclResult_t ncclCommGetAsyncError(ncclComm_t c, ncclResult_t* s) {
  *s = c == failedComm || (failAg && c->ag) ? ncclRemoteError : ncclSuccess;
  return ncclSuccess;
}
ncclResult_t ncclCommUserRank(ncclComm_t comm, int* rank) {
  *rank = comm->rank;
  return ncclSuccess;
}
ncclResult_t ncclCommCount(ncclComm_t comm, int* size) {
  *size = comm->size;
  return ncclSuccess;
}
ncclResult_t ncclGetUniqueId(ncclUniqueId* id) {
  *id = {};
  int n = nextId++;
  std::memcpy(id, &n, sizeof(n));
  return ncclSuccess;
}
ncclResult_t ncclCommInitRankConfig(ncclComm_t* out, int n, ncclUniqueId id, int r, ncclConfig_t* cfg) {
  assert(unlocked && n == 2 && !std::strcmp(cfg->commName, "m2n-host-pack-pooled-replicas"));
  int key;
  std::memcpy(&key, &id, sizeof(key));
  assert(key >= 100);
  *out = new ncclComm{key, r, n, true};
  ++inits;
  return ncclSuccess;
}
ncclResult_t ncclCommDestroy(ncclComm_t c) {
  assert(c->ag);
  delete c;
  ++destroyed;
  return ncclSuccess;
}
ncclResult_t ncclGroupStart() {
  assert(unlocked && !grouping);
  grouping = true;
  operations.clear();
  return ncclSuccess;
}
// 1-byte P2P is only the cold-connect warm-up (control messages are larger).
std::mutex warmLock;
std::set<std::tuple<int, int, int, bool>> warmed; // comm, rank, peer, send
void noteWarm(ncclComm_t c, int peer, size_t bytes, bool send) {
  if (bytes != 1) {
    return;
  }
  std::lock_guard<std::mutex> lock(warmLock);
  assert(warmed.insert({c->id, c->rank, peer, send}).second); // each edge is warmed once
}
ncclResult_t ncclSend(const void* p, size_t n, ncclDataType_t t, int peer, ncclComm_t c, cudaStream_t) {
  assert(grouping);
  noteWarm(c, peer, n * (t == ncclInt ? 4 : 1), true);
  operations.push_back({{c->id, c->rank, peer}, const_cast<void*>(p), n * (t == ncclInt ? 4 : 1), true});
  return ncclSuccess;
}
ncclResult_t ncclRecv(void* p, size_t n, ncclDataType_t t, int peer, ncclComm_t c, cudaStream_t) {
  assert(grouping);
  noteWarm(c, peer, n * (t == ncclInt ? 4 : 1), false);
  operations.push_back({{c->id, peer, c->rank}, p, n * (t == ncclInt ? 4 : 1), false});
  return ncclSuccess;
}
ncclResult_t ncclGroupEnd() {
  assert(grouping);
  grouping = false;
  std::unique_lock<std::mutex> lock(network);
  std::deque<Receive> pending;
  for (const auto& op : operations) {
    if (op.send) {
      Message message{std::vector<char>(static_cast<char*>(op.pointer), static_cast<char*>(op.pointer) + op.bytes)};
      // Corrupt one generator's cold claim, before the root broadcasts it.
      // This simulates a partial cache hit or a different distributed instance.
      if (!fault.empty() && std::get<0>(op.wire) == 2 && std::get<1>(op.wire) == 3 && std::get<2>(op.wire) == 0 &&
          op.bytes == sizeof(int) + sizeof(ncclUniqueId)) {
        if (fault == "partial") {
          int missing = 0;
          std::memcpy(message.bytes.data(), &missing, sizeof(missing));
        }
        if (fault == "instance") message.bytes[sizeof(int)] ^= 1;
      }
      sends[op.wire].push_back(std::move(message));
    } else {
      pending.push_back({op.pointer, op.bytes});
      receives[op.wire].push_back(&pending.back());
    }
    match(op.wire);
  }
  progress.notify_all();
  assert(progress.wait_for(lock, std::chrono::seconds(15), [&] {
    for (auto& r : pending)
      if (!r.done) return false;
    return true;
  }));
  return ncclSuccess;
}
ncclResult_t ncclAllGather(const void* from, void* to, size_t n, ncclDataType_t t, ncclComm_t c, cudaStream_t) {
  assert(unlocked && c->ag && t == ncclUint8);
  std::unique_lock<std::mutex> lock(network);
  const auto key = std::make_pair(c->id, c->sequence++);
  auto& state = collectives[key];
  assert(!state.stripes.count(c->rank));
  state.stripes[c->rank] = std::vector<char>(static_cast<const char*>(from), static_cast<const char*>(from) + n);
  state.destinations[c->rank] = to;
  if (int(state.stripes.size()) == c->size) {
    for (const auto& destination : state.destinations)
      for (int r = 0; r < c->size; ++r)
        std::memcpy(static_cast<char*>(destination.second) + r * n, state.stripes.at(r).data(), n);
    progress.notify_all();
  }
  assert(progress.wait_for(lock, std::chrono::seconds(15), [&] { return int(state.stripes.size()) == c->size; }));
  if (++state.departed == c->size) collectives.erase(key);
  ++gathers;
  return ncclSuccess;
}

// Exercise production HOST planning/pack/SR/pooled-AG as one chain.
thread_local std::vector<char> staging;
ncclResult_t ensureHostPackStagingBuffer(ncclComm_t, size_t required, cudaStream_t) {
  staging.resize(std::max(required, size_t(65536)));
  return ncclSuccess;
}
void* getPackStagingBuffer(ncclComm_t) { return staging.data(); }
ncclResult_t packStagingRecordEvent(ncclComm_t, cudaStream_t) { return ncclSuccess; }

void runRuntime(ncclComm_t parent, int rows, int salt) {
  int srcDims[2] = {1, 1}, dstDims[2] = {2, 2};
  int srcPlaces[2] = {-1, -1}, dstPlaces[2] = {-1, 1};
  size_t srcShape[2] = {size_t(rows), 8}, dstShape[2] = {size_t(rows), 4};
  ncclMesh_t srcMesh = NCCL_M2N_MESH_INITIALIZER, dstMesh = NCCL_M2N_MESH_INITIALIZER;
  srcMesh.ndims = dstMesh.ndims = 2;
  srcMesh.dims = srcDims; dstMesh.dims = dstDims; dstMesh.startRank = 1;
  ncclDistTensor_t src = NCCL_M2N_DIST_TENSOR_INITIALIZER, dst = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  src.mesh = &srcMesh; dst.mesh = &dstMesh;
  src.placements = srcPlaces; dst.placements = dstPlaces;
  src.ndims = dst.ndims = 2;
  src.localShape = srcShape; dst.localShape = dstShape;
  src.dtype = dst.dtype = ncclUint8;
  std::vector<unsigned char> bytes(size_t(rows) * (parent->rank == 0 ? 8 : 4), 0xff);
  if (parent->rank == 0) {
    src.dataPtr = bytes.data();
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (i + salt) % 251;
  } else dst.dataPtr = bytes.data();
  assert(reshardCopyHostPack(parent, &src, &dst, reinterpret_cast<cudaStream_t>(1)) == ncclSuccess);
  if (parent->rank != 0) {
    const int shard = (parent->rank - 1) % 2;
    for (int row = 0; row < rows; ++row)
      for (int col = 0; col < 4; ++col)
        assert(bytes[row * 4 + col] == (row * 8 + shard * 4 + col + salt) % 251);
  }
}

// The cold-call sequence of reshardCopyHostPack, for plans without an AG lane.
ncclResult_t connect(ncclComm_t parent,
                     int rank,
                     int size,
                     const ncclDistTensor_t* t,
                     const HostPackPlan& plan,
                     cudaStream_t stream) {
  HostPackColdCall cold;
  const auto pre = hostPackPreConnect(parent, rank, rank, size, t, t, plan, stream, &cold);
  if (pre != ncclSuccess) {
    return pre;
  }
  return hostPackFinishConnect(&cold, nullptr, t, plan, stream);
}

int main(int argc, char** argv) {
  assert(argc == 2 || argc == 3);
  if (argc == 3) {
    fault = argv[2];
    assert(fault == "partial" || fault == "instance");
  }
  const int lanes = std::atoi(argv[1]);
  assert(lanes == 1 || lanes == 2);
  gReshardStagingBucketCount = 1;
  gReshardStagingBuckets[0].size = 1024;
  gReshardStagingBuckets[0].numSlots = lanes;
  assert(reshardClassifyPoolHits(1, 0) == ReshardPoolHit::All);
  assert(reshardClassifyPoolHits(0, 1) == ReshardPoolHit::Empty);
  assert(reshardClassifyPoolHits(1, 1) == ReshardPoolHit::Partial);
  std::vector<std::thread> threads;
  for (int device = 0; device < 8; ++device)
    threads.emplace_back([device] {
      gpu = device;
      int dims[2] = {2, 2}, placement[2] = {NCCL_RESHARD_REPLICATE, NCCL_RESHARD_SHARD(0)};
      ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
      mesh.ndims = 2;
      mesh.dims = dims;
      mesh.startRank = 1;
      ncclDistTensor_t dst = NCCL_M2N_DIST_TENSOR_INITIALIZER;
      dst.mesh = &mesh;
      dst.placements = placement;
      std::vector<HostPackAgOwner*> handles;
      std::vector<ncclComm> parents;
      parents.reserve(4);
      for (int p = 0; p < 4; ++p) parents.push_back({p, device < 4 ? 0 : device - 3, 5, false});
      std::lock_guard<std::mutex> call(api); // Real API lock is released by production M2nApiUnlock.
      // A rejected cold setup quarantines the whole epoch, so in fault mode a later hot
      // call on another parent may legitimately fail: check only the first setups.
      for (int iteration = 0; iteration < (fault.empty() ? 2 : 1); ++iteration) {
        for (int p = 0; p < (fault.empty() ? 4 : 3); ++p) {
          if (device < 4 && device != p) continue;
          parentIndex = p;
          if (fault.empty()) runRuntime(&parents[p], 8 + 4 * (iteration * 4 + p), 11 + p + iteration);
          HostPackPlan plan;
          plan.allGather = true;
          plan.replica = device < 4 ? -1 : (device - 4) / 2;
          plan.destinationShard = device < 4 ? -1 : (device - 4) % 2;
          HostPackAgOwner* owner = nullptr;
          auto stream = reinterpret_cast<cudaStream_t>(uintptr_t(p + 1));
          const auto status =
            hostPackGetPooledGroup(&parents[p], device, parents[p].rank, 5, &dst, plan, stream, &owner);
          if (!fault.empty() && p == 2) {
            assert(status == ncclInvalidArgument);
            return;
          }
          assert(status == ncclSuccess);
          if (device < 4) {
            assert(!owner);
            continue;
          }
          if (!iteration) handles.push_back(owner);
          else assert(owner == handles[p]); // Hot alias, no new metadata or communicator.
          char data[16]{};
          const int salt = 10 + iteration * 40 + p * 8 + plan.destinationShard * 2;
          std::memset(data + 8 * plan.replica, salt + plan.replica, 8);
          assert(hostPackPooledAllGather(owner, data + 8 * plan.replica, data, 8, stream) == ncclSuccess);
          for (int r = 0; r < 2; ++r)
            for (int i = 0; i < 8; ++i) assert(data[r * 8 + i] == salt + r);
        }
      }
      // Rebuild more than 256 distinct plans without changing AG ownership.
      if (fault.empty() && (device == 0 || device >= 4)) {
        parentIndex = 0;
        const int before = threadPolls;
        for (int layout = 0; layout < 300; ++layout) runRuntime(&parents[0], 8 + 4 * layout, layout);
        if (device == 0) {
          assert(threadPolls > before); // no pool exchange here: each new layout's barrier polls
        }
      }
      if (device == 4) {
        liveOwner = handles[0];
      }
      if (device >= 4) {
        for (int p = 0; p < 4; ++p) assert(handles[p] == handles[p % reshardStagingTotalSlots()]);
        if (reshardStagingTotalSlots() == 2) assert(handles[0] != handles[1]);
      }
    });
  for (auto& thread : threads) thread.join();
  if (!fault.empty()) {
    assert(quarantine && gathers == 8 && destroyed == 0);
    hostPackPoolFinalize();
    assert(destroyed == 0); // Unsafe resources retained.
    std::cout << "CPU_HOST_PACK_POOL_REJECT=PASS " << fault << "\n";
    return 0;
  }
  // Control scratch stays allocated (no cudaFree mid-transfer) until finalize.
  // A layout's first call runs one warm-up gather per AG rank: 308 runtime calls per AG
  // rank, minus 2 on parent 0 (rows 8 and 24) whose layout repeats and stays hot.
  const int expected = 1264 + 4 * 306;
  assert(!quarantine && allocations > 0 && inits == 4 * lanes && gathers == expected && waits == expected &&
         records == expected);
  assert(streamSyncs == 0 && polls > 0);
  assert(collectives.empty());
  for (const auto& q : sends) assert(q.second.empty());
  for (const auto& q : receives) assert(q.second.empty());
  // Cold connect: a repeated layout returns without a wait; a stuck barrier ends on an
  // error of the parent or of any pooled AG lane (earlier queued work may use one).
  {
    std::lock_guard<std::mutex> call(api);
    int dims[1] = {1}, placement[1] = {NCCL_RESHARD_REPLICATE};
    size_t shape[1] = {8};
    ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
    mesh.ndims = 1;
    mesh.dims = dims;
    ncclDistTensor_t t = NCCL_M2N_DIST_TENSOR_INITIALIZER;
    t.mesh = &mesh;
    t.placements = placement;
    t.ndims = 1;
    t.localShape = shape;
    t.dtype = ncclUint8;
    HostPackPlan plan;
    ncclComm bad{90, 0, 1, false}, good{91, 0, 1, false};
    const auto w = reinterpret_cast<cudaStream_t>(11);
    assert(connect(&good, 0, 1, &t, plan, w) == ncclSuccess);
    const int polled = polls;
    assert(connect(&good, 0, 1, &t, plan, w) == ncclSuccess && polls == polled);
    neverReady = true;
    failedComm = &bad;
    assert(connect(&bad, 0, 1, &t, plan, w) == ncclRemoteError && quarantine);
    quarantine = false;
    failedComm = nullptr;
    assert(liveOwner != nullptr);
    failAg = true; // no group passed: the wait still watches every ready pooled AG lane (liveOwner)
    shape[0] = 16; // a new layout on the healthy parent
    assert(connect(&good, 0, 1, &t, plan, w) == ncclRemoteError && quarantine);
    failAg = false;
    neverReady = false;
    quarantine = false; // reset to check the normal teardown
  }
  // Ranks that reach a new layout in different orders fail instead of hanging.
  {
    std::vector<std::thread> pair;
    std::atomic<int> rejected{0};
    for (int r = 0; r < 2; ++r) {
      pair.emplace_back([r, &rejected] {
        std::lock_guard<std::mutex> call(api);
        int dims[1] = {2}, placement[1] = {NCCL_RESHARD_REPLICATE};
        size_t shape[1] = {size_t(8 + r)};
        ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
        mesh.ndims = 1;
        mesh.dims = dims;
        ncclDistTensor_t t = NCCL_M2N_DIST_TENSOR_INITIALIZER;
        t.mesh = &mesh;
        t.placements = placement;
        t.ndims = 1;
        t.localShape = shape;
        t.dtype = ncclUint8;
        HostPackPlan plan;
        ncclComm parent{93, r, 2, false};
        const auto stream = reinterpret_cast<cudaStream_t>(12);
        const auto status = connect(&parent, r, 2, &t, plan, stream);
        if (status == ncclInvalidArgument) {
          ++rejected;
        }
      });
    }
    for (auto& thread : pair) {
      thread.join();
    }
    assert(rejected == 2 && quarantine);
    quarantine = false;
  }
  // A layout's first call warms exactly its new directed edges, including non-root peers the
  // control exchanges never touch; known edges and repeated layouts warm nothing.
  {
    // One handle per rank for the whole test: connection state is keyed by parent handle.
    ncclComm comms[3] = {{94, 0, 3, false}, {94, 1, 3, false}, {94, 2, 3, false}};
    auto ring = [&comms](size_t rows, int step) {
      std::vector<std::thread> ranks;
      for (int r = 0; r < 3; ++r) {
        ranks.emplace_back([&comms, r, rows, step] {
          std::lock_guard<std::mutex> call(api);
          int dims[1] = {3}, placement[1] = {NCCL_RESHARD_REPLICATE};
          size_t shape[1] = {rows};
          ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
          mesh.ndims = 1;
          mesh.dims = dims;
          ncclDistTensor_t t = NCCL_M2N_DIST_TENSOR_INITIALIZER;
          t.mesh = &mesh;
          t.placements = placement;
          t.ndims = 1;
          t.localShape = shape;
          t.dtype = ncclUint8;
          HostPackPlan plan;
          plan.sends.resize(1);
          plan.receives.resize(1);
          plan.sends[0].peer = (r + step) % 3;
          plan.receives[0].peer = (r + 3 - step) % 3;
          const auto stream = reinterpret_cast<cudaStream_t>(13);
          assert(connect(&comms[r], r, 3, &t, plan, stream) == ncclSuccess);
        });
      }
      for (auto& thread : ranks) {
        thread.join();
      }
    };
    using Edges = std::set<std::tuple<int, int, int, bool>>;
    auto edges = [] {
      std::lock_guard<std::mutex> lock(warmLock);
      Edges ring;
      for (const auto& e : warmed) {
        if (std::get<0>(e) == 94) {
          ring.insert(e);
        }
      }
      return ring;
    };
    Edges expected; // rank r sends to r+step and receives from r-step
    auto add = [&expected](int step) {
      for (int r = 0; r < 3; ++r) {
        expected.insert({94, r, (r + step) % 3, true});
        expected.insert({94, r, (r + 3 - step) % 3, false});
      }
    };
    ring(8, 1);
    add(1);
    assert(edges() == expected);
    ring(16, 1); // new layout, known peers
    assert(edges() == expected);
    ring(24, 2); // reversed edges are new
    add(2);
    assert(edges() == expected && expected.size() == 12);
    ring(8, 1); // repeated layout: hot
    assert(edges() == expected && !quarantine);
  }
  hostPackPoolFinalize();
  assert(destroyed == inits && events == 0 && allocations == 0);
  hostPackPoolFinalize();
  assert(destroyed == inits);
  // The extracted completion-event machinery must retain its fail-closed
  // behavior for both existing DevComm users and the new AG owner.
  {
    std::lock_guard<std::mutex> call(api);
    cudaEvent_t event;
    assert(cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == 0);
    auto state = std::make_shared<ReshardEventUseState>();
    ReshardEventUse use;
    assert(reshardPrepareEventUse(event, state, nullptr, &use, "test") == ncclSuccess);
    failRecord = true;
    assert(reshardRecordEventUse(&use, nullptr, "test") == ncclUnhandledCudaError);
    assert(state->bPoisoned);
    assert(reshardPrepareDevCommUse(event, state, nullptr, &use) == ncclSystemError);
    assert(!use.reservation.owns_lock());
    assert(cudaEventDestroy(event) == 0);
  }
  std::cout << "CPU_HOST_PACK_POOL=PASS lanes=" << lanes << " parents=4\n";
}
