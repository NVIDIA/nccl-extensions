// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Executes the PRODUCTION host transport against CPU-only NCCL/CUDA stubs.
#include <cassert>
#include <deque>
#include <iostream>
#include <map>
#include <numeric>
#include <tuple>
#include <vector>
#define CUDACHECK(call) \
  do { \
    if ((call) != 0) throw std::runtime_error("cuda stub failed"); \
  } while (0)
#define NCCLCHECK(call) \
  do { \
    if ((call) != 0) throw std::runtime_error("nccl stub failed"); \
  } while (0)
#include "nccl_host_transfer.h"

using Bytes = std::vector<unsigned char>;
std::map<std::pair<int, int>, std::deque<Bytes>> messages;
struct Collective {
  std::map<int, Bytes> inputs;
  std::map<int, void*> outputs;
};
std::map<int, Collective> collectives;
int groups = 0, sends = 0, receives = 0, gathers = 0, broadcasts = 0;
int ncclGroupStart() {
  ++groups;
  return 0;
}
int ncclGroupEnd() {
  --groups;
  return 0;
}
int ncclSend(const void* b, size_t n, int type, int peer, ncclComm_t c, cudaStream_t stream) {
  assert(groups == 1 && type == ncclUint8 && stream == reinterpret_cast<cudaStream_t>(1));
  const auto* p = static_cast<const unsigned char*>(b);
  messages[{c->rank, peer}].emplace_back(p, p + n);
  ++sends;
  return 0;
}
int ncclRecv(void* b, size_t n, int type, int peer, ncclComm_t c, cudaStream_t stream) {
  assert(groups == 1 && type == ncclUint8 && stream == reinterpret_cast<cudaStream_t>(1));
  auto& q = messages.at({peer, c->rank});
  assert(!q.empty() && q.front().size() == n);
  std::memcpy(b, q.front().data(), n);
  q.pop_front();
  ++receives;
  return 0;
}
int ncclAllGather(const void* s, void* d, size_t n, int type, ncclComm_t c, cudaStream_t stream) {
  assert(groups == 0 && type == ncclUint8 && stream == reinterpret_cast<cudaStream_t>(1));
  auto& q = collectives[c->group];
  const auto* p = static_cast<const unsigned char*>(s);
  q.inputs[c->rank] = Bytes(p, p + n);
  q.outputs[c->rank] = d;
  if (static_cast<int>(q.inputs.size()) == c->size) {
    for (const auto& output : q.outputs) {
      for (int r = 0; r < c->size; ++r) {
        std::memcpy(static_cast<unsigned char*>(output.second) + r * n, q.inputs.at(r).data(), n);
      }
    }
    q = {};
  }
  ++gathers;
  return 0;
}
int ncclBroadcast(const void* s, void* d, size_t n, int type, int root, ncclComm_t c, cudaStream_t stream) {
  assert(groups == 0 && type == ncclUint8 && stream == reinterpret_cast<cudaStream_t>(1) && root == 0);
  auto& q = collectives[c->group];
  if (c->rank == 0) {
    const auto* p = static_cast<const unsigned char*>(s);
    q.inputs[0] = Bytes(p, p + n);
  }
  q.outputs[c->rank] = d;
  if (static_cast<int>(q.outputs.size()) == c->size) {
    for (const auto& output : q.outputs) {
      std::memcpy(output.second, q.inputs.at(0).data(), n);
    }
    q = {};
  }
  ++broadcasts;
  return 0;
}

unsigned char value(size_t globalByte, int salt) {
  return static_cast<unsigned char>((globalByte * 37 + salt * 73) % 251);
}
std::vector<size_t> coordinates(size_t index, const std::vector<size_t>& shape) {
  std::vector<size_t> c(shape.size());
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
    c[d] = index % shape[d];
    index /= shape[d];
  }
  return c;
}
size_t globalElement(size_t local, const ncclHost::Region& r, const std::vector<size_t>& shape) {
  auto c = coordinates(local, r.shape());
  size_t result = 0;
  for (size_t d = 0; d < c.size(); ++d) {
    result = result * shape[d] + c[d] + r.begin[d];
  }
  return result;
}

void exercise(const std::vector<size_t>& shape, ncclHost::Mesh src, ncclHost::Mesh dst, size_t element,
              ncclHost::Scheme scheme) {
  int sourceRanks = src.replicas * src.shards, ranks = sourceRanks + dst.replicas * dst.shards;
  std::vector<Bytes> buffers(ranks), ss(ranks), rs(ranks);
  std::vector<ncclHost::RankPlan> plans;
  for (int r = 0; r < ranks; ++r) {
    plans.push_back(ncclHost::plan(shape, src, dst, element, scheme, r));
    auto reg = ncclHost::region(shape, r < sourceRanks ? src : dst,
                                r < sourceRanks ? r % src.shards : (r - sourceRanks) % dst.shards);
    buffers[r].resize(reg.elements() * element);
    ss[r].resize(plans.back().sendScratch);
    rs[r].resize(plans.back().receiveScratch);
  }
  // Repeat with changed input and dirty destination/scratch storage, as in warm refits.
  for (int iteration = 0; iteration < 3; ++iteration) {
    sends = receives = gathers = broadcasts = 0;
    messages.clear();
    collectives.clear();
    for (int r = 0; r < ranks; ++r) {
      std::fill(buffers[r].begin(), buffers[r].end(), 0xDD);
      if (r < sourceRanks) {
        auto reg = ncclHost::region(shape, src, r % src.shards);
        for (size_t i = 0; i < buffers[r].size(); ++i) {
          buffers[r][i] = value(globalElement(i / element, reg, shape) * element + i % element, iteration);
        }
      }
    }
    for (int r = 0; r < ranks; ++r) {
      MockComm parent{r, 0, ranks};
      int gen = r - sourceRanks;
      MockComm replica{gen < 0 ? 0 : gen / dst.shards, gen < 0 ? -1 : gen % dst.shards, dst.replicas};
      ncclHost::run(plans[r], scheme, element, dst.replicas, buffers[r].data(), ss[r].data(), rs[r].data(), &parent,
                    &replica, reinterpret_cast<cudaStream_t>(1));
    }
    assert(groups == 0 && sends == receives);
    for (const auto& q : messages) {
      assert(q.second.empty());
    }
    for (const auto& q : collectives) {
      assert(q.second.inputs.empty() && q.second.outputs.empty());
    }
    if (dst.replicas > 1) {
      if (scheme == ncclHost::Scheme::StripedAllGather) {
        assert(gathers == ranks - sourceRanks && broadcasts == 0);
      } else {
        assert(broadcasts == ranks - sourceRanks && gathers == 0);
      }
    } else {
      assert(gathers == 0 && broadcasts == 0);
    }
    for (int r = sourceRanks; r < ranks; ++r) {
      auto reg = ncclHost::region(shape, dst, (r - sourceRanks) % dst.shards);
      for (size_t i = 0; i < buffers[r].size(); ++i) {
        assert(buffers[r][i] == value(globalElement(i / element, reg, shape) * element + i % element, iteration));
      }
    }
  }
}

int main() {
  for (auto scheme : {ncclHost::Scheme::StripedAllGather, ncclHost::Scheme::Rep0Broadcast}) {
    for (size_t element : {1, 2, 4, 8}) {
      exercise({16, 12}, {2, 4, 0}, {4, 3, 1}, element, scheme);
      exercise({16, 12}, {2, 3, 1}, {4, 2, 0}, element, scheme);
      exercise({16, 12, 8}, {1, 4, 0}, {4, 2, 1}, element, scheme);
      exercise({16, 8, 12}, {1, 4, 0}, {4, 3, 2}, element, scheme);
      exercise({16, 12}, {3, 1, -1}, {4, 3, 1}, element, scheme);
      exercise({16}, {2, 4, 0}, {2, 2, 0}, element, scheme);
      exercise({16, 12}, {2, 4, 0}, {1, 3, 1}, element, scheme);
    }
  }
  std::cout << "CPU_STUB_TRANSPORT=PASS (not a live CUDA/NCCL test)\n";
}
