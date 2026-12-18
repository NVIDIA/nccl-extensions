// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Modelbench comparison: exact rectangular P2P + replica collectives.
// Standard C++ only: this geometry is exercised without CUDA/NCCL/MPI.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ncclHost {

enum class Scheme {
  StripedAllGather,
  Rep0Broadcast
};

inline size_t checkedMul(size_t a, size_t b) {
  if (b && a > std::numeric_limits<size_t>::max() / b) {
    throw std::overflow_error("geometry product overflow");
  }
  return a * b;
}

inline size_t checkedAdd(size_t a, size_t b) {
  if (a > std::numeric_limits<size_t>::max() - b) {
    throw std::overflow_error("geometry sum overflow");
  }
  return a + b;
}

struct Mesh {
  int replicas;
  int shards;
  int dim;  // -1 means fully replicated; otherwise exactly one sharded axis.
};

struct Region {
  std::vector<size_t> begin;
  std::vector<size_t> end;

  std::vector<size_t> shape() const {
    std::vector<size_t> result;
    for (size_t d = 0; d < begin.size(); ++d) {
      result.push_back(end[d] - begin[d]);
    }
    return result;
  }
  size_t elements() const {
    size_t result = 1;
    for (auto size : shape()) {
      result = checkedMul(result, size);
    }
    return result;
  }
};

inline void validateMesh(const std::vector<size_t>& shape, Mesh mesh) {
  if (shape.empty() || shape.size() > 3 || mesh.replicas <= 0 || mesh.shards <= 0 || mesh.dim < -1 ||
      mesh.dim >= static_cast<int>(shape.size())) {
    throw std::invalid_argument("invalid 1D/2D/3D rectangular mesh");
  }
  if (mesh.replicas > std::numeric_limits<int>::max() / mesh.shards) {
    throw std::overflow_error("mesh rank count overflow");
  }
  for (size_t size : shape) {
    if (!size) {
      throw std::invalid_argument("empty tensors are unsupported by this benchmark");
    }
  }
  if ((mesh.dim < 0 && mesh.shards != 1) || (mesh.dim >= 0 && shape[mesh.dim] % static_cast<size_t>(mesh.shards))) {
    throw std::invalid_argument("modelbench requires evenly divisible shards");
  }
}

inline Region region(const std::vector<size_t>& shape, Mesh mesh, int shard) {
  validateMesh(shape, mesh);
  if (shard < 0 || shard >= mesh.shards) {
    throw std::invalid_argument("shard index out of range");
  }
  Region result{std::vector<size_t>(shape.size(), 0), shape};
  if (mesh.dim >= 0) {
    size_t count = shape[mesh.dim] / mesh.shards;
    result.begin[mesh.dim] = count * shard;
    result.end[mesh.dim] = count * (shard + 1);
  }
  return result;
}

inline bool overlap(const Region& a, const Region& b, Region& out) {
  out = a;
  for (size_t d = 0; d < a.begin.size(); ++d) {
    out.begin[d] = std::max(a.begin[d], b.begin[d]);
    out.end[d] = std::min(a.end[d], b.end[d]);
    if (out.begin[d] >= out.end[d]) {
      return false;
    }
  }
  return true;
}

// Row-major view into a contiguous rank-local tensor. Units here are elements.
struct View {
  std::vector<size_t> parentShape;
  std::vector<size_t> offset;
  std::vector<size_t> extent;

  bool contiguous() const {
    size_t parentStride = 1, viewStride = 1;
    for (int d = static_cast<int>(extent.size()) - 1; d >= 0; --d) {
      if (extent[d] > 1) {
        if (parentStride != viewStride) {
          return false;
        }
        viewStride = checkedMul(viewStride, extent[d]);
      }
      parentStride = checkedMul(parentStride, parentShape[d]);
    }
    return true;
  }
  size_t elements() const {
    size_t count = 1;
    for (size_t size : extent) {
      count = checkedMul(count, size);
    }
    return count;
  }
  size_t linearOffset() const {
    size_t result = 0;
    for (size_t d = 0; d < extent.size(); ++d) {
      result = checkedAdd(checkedMul(result, parentShape[d]), offset[d]);
    }
    return result;
  }
};

inline View view(const Region& child, const Region& parent) {
  View result{parent.shape(), {}, child.shape()};
  for (size_t d = 0; d < parent.begin.size(); ++d) {
    if (child.begin[d] < parent.begin[d] || child.end[d] > parent.end[d]) {
      throw std::logic_error("view is not inside parent");
    }
    result.offset.push_back(child.begin[d] - parent.begin[d]);
  }
  return result;
}

struct Transfer {
  int source;    // parent-communicator rank
  int receiver;  // parent-communicator rank
  Region data;
  View sourceView;
  View destinationView;
};

inline std::vector<Transfer> transfers(const std::vector<size_t>& shape, Mesh src, Mesh dst, Scheme scheme) {
  validateMesh(shape, src);
  validateMesh(shape, dst);
  const int sourceRanks = src.replicas * src.shards;
  if (dst.replicas * dst.shards > std::numeric_limits<int>::max() - sourceRanks) {
    throw std::overflow_error("parent rank count overflow");
  }
  std::vector<Transfer> result;
  std::vector<size_t> uses(src.shards, 0);
  for (int shard = 0; shard < dst.shards; ++shard) {
    Region destination = region(shape, dst, shard);
    const int stripes = scheme == Scheme::StripedAllGather ? dst.replicas : 1;
    if (destination.shape()[0] % stripes) {
      throw std::invalid_argument("striped AllGather requires dim0 divisible by replica count; no silent fallback");
    }
    for (int stripe = 0; stripe < stripes; ++stripe) {
      Region target = destination;
      size_t stripeSize = destination.shape()[0] / stripes;
      target.begin[0] += stripe * stripeSize;
      target.end[0] = target.begin[0] + stripeSize;
      int receiver = sourceRanks + stripe * dst.shards + shard;
      for (int sourceShard = 0; sourceShard < src.shards; ++sourceShard) {
        Region source = region(shape, src, sourceShard), common;
        if (!overlap(source, target, common)) {
          continue;
        }
        // Same source selection as archived Python: striped targets round-robin
        // among identical source replicas; rep0 path uses first source holder.
        int replica = scheme == Scheme::StripedAllGather && dst.replicas > 1 ? uses[sourceShard]++ % src.replicas : 0;
        View sv = view(common, source), dv = view(common, destination);
        if (scheme == Scheme::StripedAllGather && !sv.contiguous() && !dv.contiguous()) {
          throw std::invalid_argument(
            "striped plan would stage both sender and receiver; Python rejects this geometry");
        }
        result.push_back({replica * src.shards + sourceShard, receiver, common, sv, dv});
      }
    }
  }
  // Match Python's common (source,receiver,overlap) order on every peer.
  auto regionKey = [](const Region& r) {
    std::vector<std::pair<size_t, size_t>> key;
    for (size_t d = 0; d < r.begin.size(); ++d) {
      key.emplace_back(r.begin[d], r.end[d]);
    }
    return key;
  };
  std::sort(result.begin(), result.end(), [&](const Transfer& a, const Transfer& b) {
    return std::make_tuple(a.source, a.receiver, regionKey(a.data)) <
           std::make_tuple(b.source, b.receiver, regionKey(b.data));
  });
  return result;
}

struct Operation {
  int peer;
  View view;
  size_t bytes;
  size_t scratchOffset; // Used only for noncontiguous views.
};

struct RankPlan {
  std::vector<Operation> sends;
  std::vector<Operation> receives;
  size_t sendScratch = 0;
  size_t receiveScratch = 0;
  size_t destinationBytes = 0;
  size_t stripeBytes = 0;
  size_t stripeOffset = 0;
  int replicaIndex = -1;
};

inline RankPlan plan(const std::vector<size_t>& shape, Mesh src, Mesh dst, size_t elementSize, Scheme scheme,
                     int rank) {
  auto all = transfers(shape, src, dst, scheme);
  const int sourceRanks = src.replicas * src.shards;
  if (!elementSize || rank < 0 || rank >= sourceRanks + dst.replicas * dst.shards) {
    throw std::invalid_argument("bad rank or element size");
  }
  RankPlan result;
  for (const auto& transfer : all) {
    size_t bytes = checkedMul(transfer.data.elements(), elementSize);
    if (transfer.source == rank) {
      result.sends.push_back({transfer.receiver, transfer.sourceView, bytes, result.sendScratch});
      if (!transfer.sourceView.contiguous()) {
        result.sendScratch = checkedAdd(result.sendScratch, bytes);
      }
    }
    if (transfer.receiver == rank) {
      result.receives.push_back({transfer.source, transfer.destinationView, bytes, result.receiveScratch});
      if (!transfer.destinationView.contiguous()) {
        result.receiveScratch = checkedAdd(result.receiveScratch, bytes);
      }
    }
  }
  if (rank >= sourceRanks) {
    int local = rank - sourceRanks;
    Region destination = region(shape, dst, local % dst.shards);
    result.replicaIndex = local / dst.shards;
    result.destinationBytes = checkedMul(destination.elements(), elementSize);
    result.stripeBytes = scheme == Scheme::StripedAllGather ? result.destinationBytes / dst.replicas : 0;
    result.stripeOffset = checkedMul(result.stripeBytes, static_cast<size_t>(result.replicaIndex));
  }
  return result;
}

// Fully specified cudaMemcpy3D geometry, in BYTES for x and elements for y/z.
// Leading singleton dimensions are padded so 1D/2D/3D share one copy path.
struct CopyBox {
  size_t parentWidth, parentHeight;
  size_t x, y, z;
  size_t width, height, depth;
};

inline CopyBox copyBox(const View& v, size_t elementSize) {
  std::array<size_t, 3> parent{1, 1, 1}, offset{0, 0, 0}, extent{1, 1, 1};
  size_t pad = 3 - v.extent.size();
  for (size_t d = 0; d < v.extent.size(); ++d) {
    parent[pad + d] = v.parentShape[d];
    offset[pad + d] = v.offset[d];
    extent[pad + d] = v.extent[d];
  }
  return {checkedMul(parent[2], elementSize),
          parent[1],
          checkedMul(offset[2], elementSize),
          offset[1],
          offset[0],
          checkedMul(extent[2], elementSize),
          extent[1],
          extent[0]};
}

} // namespace ncclHost
