// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pack_host.h"
#include "pack_copy.h"
#include "m2n_timeout_stubs.h"
#include <nlohmann/json.hpp>
#include <cassert>
#include <cstring>
#include <iostream>
#include <map>
#include <vector>
using json = nlohmann::json;
void m2nSetLastError(const char*) {}
const char* ncclM2nGetLastError() {
  return "CPU plan test error";
}
const char* ncclGetErrorString(ncclResult_t) {
  return "CPU NCCL stub";
}

struct Tensor {
  ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
  ncclDistTensor_t tensor = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  int dims[2], places[2];
  std::vector<size_t> local;
  Tensor(const json& input, const std::vector<size_t>& global, int start, int element) {
    for (int i = 0; i < 2; ++i) {
      dims[i] = input["mesh"][i];
      places[i] = input["placements"][i];
    }
    mesh.ndims = 2;
    mesh.dims = dims;
    mesh.startRank = start;
    local = global;
    for (int i = 0; i < 2; ++i)
      if (places[i] >= 0) {
        assert(local[places[i]] % dims[i] == 0);
        local[places[i]] /= dims[i];
      }
    tensor.ndims = global.size();
    tensor.localShape = local.data();
    tensor.mesh = &mesh;
    tensor.placements = places;
    tensor.dtype = element == 1 ? ncclUint8 : element == 2 ? ncclBfloat16 : element == 4 ? ncclFloat32 : ncclFloat64;
  }
  int ranks() const {
    return dims[0] * dims[1];
  }
  size_t elements() const {
    size_t p = 1;
    for (auto x : local) p *= x;
    return p;
  }
  size_t globalElement(size_t index, int rank, const std::vector<size_t>& global) const {
    const int coords[2] = {(rank - mesh.startRank) / dims[1], (rank - mesh.startRank) % dims[1]};
    std::vector<size_t> starts(global.size(), 0), c(global.size());
    for (int axis = 0; axis < 2; ++axis)
      if (places[axis] >= 0) starts[places[axis]] = starts[places[axis]] * dims[axis] + coords[axis];
    for (int d = static_cast<int>(global.size()) - 1; d >= 0; --d) {
      c[d] = index % local[d] + starts[d] * local[d];
      index /= local[d];
    }
    size_t linear = 0;
    for (size_t d = 0; d < global.size(); ++d) linear = linear * global[d] + c[d];
    return linear;
  }
};

int main() {
  json input;
  std::cin >> input;
  std::vector<size_t> shape = input["shape"];
  int element = input.value("element", 2);
  const int first = input.value("start", 1);
  Tensor src(input["src"], shape, first, element);
  Tensor dst(input["dst"], shape, first + src.ranks() + 1, element);
  const int count = dst.mesh.startRank + dst.ranks() + 1;
  std::vector<HostPackPlan> plans(count);
  size_t sent = 0, received = 0, sendScratch = 0, recvScratch = 0;
  for (int rank = 0; rank < count; ++rank) {
    assert(prepareHostPackPlan(rank, &src.tensor, &dst.tensor, &plans[rank]) == ncclSuccess);
    for (auto& op : plans[rank].sends) sent += op.bytes;
    for (auto& op : plans[rank].receives) received += op.bytes;
    sendScratch = std::max(sendScratch, plans[rank].sendScratch);
    recvScratch = std::max(recvScratch, plans[rank].receiveScratch);
  }
  bool simulate = input.value("simulate", true);
  if (simulate) {
    std::vector<std::vector<char>> source(count), destination(count), scratch(count);
    const auto stream = reinterpret_cast<cudaStream_t>(1);
    for (int rank = 0; rank < count; ++rank) {
      auto& p = plans[rank];
      scratch[rank].resize(std::max(size_t(1), std::max(p.sendScratch, p.receiveScratch)));
      if (rank >= src.mesh.startRank && rank < src.mesh.startRank + src.ranks()) {
        source[rank].resize(src.elements() * element);
        for (size_t i = 0; i < source[rank].size(); ++i)
          source[rank][i] = char((src.globalElement(i / element, rank, shape) * element + i % element) % 251);
        for (auto& op : p.packs) {
          auto cp = packBuildCopy(source[rank].data() + op.copy.srcBaseOffset, scratch[rank].data() + op.scratchOffset,
                                  op.copy, op.copy.outerSrcStrides, nullptr);
          assert(cudaMemcpy3DAsync(&cp, stream) == 0);
        }
      }
      if (p.replica >= 0) destination[rank].resize(p.destinationBytes, char(255));
    }
    std::map<std::pair<int, int>, size_t> next;
    for (int rank = 0; rank < count; ++rank)
      for (auto& op : plans[rank].sends) {
        auto& recv = plans[op.peer].receives;
        size_t& ordinal = next[{rank, op.peer}];
        std::vector<const HostPackOp*> matching;
        for (auto& r : recv)
          if (r.peer == rank) matching.push_back(&r);
        assert(ordinal < matching.size());
        auto& r = *matching[ordinal++];
        assert(r.bytes == op.bytes);
        const void* from =
          op.direct ? source[rank].data() + op.copy.srcBaseOffset : scratch[rank].data() + op.scratchOffset;
        void* to =
          r.direct ? destination[op.peer].data() + r.copy.dstBaseOffset : scratch[op.peer].data() + r.scratchOffset;
        std::memcpy(to, from, op.bytes);
      }
    for (int rank = 0; rank < count; ++rank)
      for (auto& op : plans[rank].receives)
        if (!op.direct) {
          auto cp =
            packBuildCopy(scratch[rank].data() + op.scratchOffset, destination[rank].data() + op.copy.dstBaseOffset,
                          op.copy, nullptr, op.copy.outerDstStrides);
          assert(cudaMemcpy3DAsync(&cp, stream) == 0);
        }
    ncclReshardMeshGroupInfo info{};
    computeMeshGroupInfo(&dst.tensor, dst.mesh.startRank, &info);
    if (plans[dst.mesh.startRank].allGather)
      for (int shard = 0; shard < info.shardCount; ++shard) {
        std::vector<char> combined(dst.elements() * element);
        for (int rep = 0; rep < info.repCount; ++rep) {
          int r = getMeshRank(&dst.tensor, &info, shard, rep);
          auto& p = plans[r];
          std::memcpy(combined.data() + p.stripeOffset, destination[r].data() + p.stripeOffset, p.stripeBytes);
        }
        for (int rep = 0; rep < info.repCount; ++rep)
          destination[getMeshRank(&dst.tensor, &info, shard, rep)] = combined;
      }
    for (int rank = dst.mesh.startRank; rank < dst.mesh.startRank + dst.ranks(); ++rank)
      for (size_t i = 0; i < destination[rank].size(); ++i)
        assert(static_cast<unsigned char>(destination[rank][i]) ==
               (dst.globalElement(i / element, rank, shape) * element + i % element) % 251);
  }
  std::cout << json({{"sent", sent},
                     {"received", received},
                     {"send_scratch", sendScratch},
                     {"receive_scratch", recvScratch},
                     {"allgather", plans[dst.mesh.startRank].allGather},
                     {"validated_cpu", simulate}})
                 .dump()
            << '\n';
}
