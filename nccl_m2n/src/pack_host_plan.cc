// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pack_host.h"
#include "reshard_internal.h"
#include <algorithm>
#include <map>
#include <new>
#include <set>

namespace {
bool contiguous(const ncclReshardTransferPlan& p, const size_t* strides) {
  size_t expected = p.innerSize;
  for (int d = p.numOuterLoops - 1; d >= 0; --d) {
    if (p.outerCounts[d] > 1 && strides[d] != expected) return false;
    if (!m2nCheckedMulSize(expected, p.outerCounts[d], &expected)) return false;
  }
  return true;
}

ncclResult_t appendOp(std::vector<HostPackOp>* ops, size_t* scratch, int peer, const ncclReshardTransferPlan& p,
                      bool send, std::map<std::vector<size_t>, size_t>* packedViews) {
  HostPackOp op;
  op.peer = peer;
  op.copy = p;
  NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(p.innerSize, p.totalInnerTransfers, &op.bytes), -1,
                     "HOST PACK pair size overflow");
  op.direct = contiguous(p, send ? p.outerSrcStrides : p.outerDstStrides);
  if (!op.direct) {
    // Replicated fallback destinations may consume the same source rectangle.
    // Pack it ONCE, not once per replica, keeping scratch <= one source tile.
    std::vector<size_t> key{p.srcBaseOffset, p.innerSize, static_cast<size_t>(p.numOuterLoops)};
    for (int d = 0; d < p.numOuterLoops; ++d) {
      key.push_back(p.outerCounts[d]);
      key.push_back(p.outerSrcStrides[d]);
    }
    auto found = packedViews->find(key);
    if (send && found != packedViews->end()) {
      op.scratchOffset = found->second;
    } else {
      op.scratchOffset = *scratch;
      NCCL_M2N_CHECK_ARG(m2nCheckedAddSize(*scratch, op.bytes, scratch), -1, "HOST PACK scratch overflow");
      if (send) packedViews->emplace(std::move(key), op.scratchOffset);
    }
  }
  ops->push_back(op);
  return ncclSuccess;
}
} // namespace

ncclResult_t prepareHostPackPlan(int rank, const ncclDistTensor_t* src, const ncclDistTensor_t* dst,
                                 HostPackPlan* result) {
  try {
    *result = {};
    ncclReshardMeshGroupInfo si{}, di{}, me{};
    computeMeshGroupInfo(src, src->mesh->startRank, &si);
    computeMeshGroupInfo(dst, dst->mesh->startRank, &di);
    const int n = src->ndims;
    const size_t element = getNcclDtSize(src->dtype);
    size_t ss[NCCL_RESHARD_MAX_TENSOR_DIMS]{}, ds[NCCL_RESHARD_MAX_TENSOR_DIMS]{};
    size_t rs[NCCL_RESHARD_MAX_TENSOR_DIMS]{}, rd[NCCL_RESHARD_MAX_TENSOR_DIMS]{};
    NCCL_M2N_CHECK(resolveReshardDims(rank, src->localShape, si.shardLayout, dst->localShape, di.shardLayout, n, rs,
                                      rd));
    NCCL_M2N_CHECK(computeStridesChecked(rs, n, ss));
    NCCL_M2N_CHECK(computeStridesChecked(rd, n, ds));
    NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(ds[0], rd[0], &result->destinationBytes) &&
                         m2nCheckedMulSize(result->destinationBytes, element, &result->destinationBytes),
                       rank, "HOST PACK local size overflow");
    result->replicas = di.repCount;
    result->allGather = di.repCount > 1 && rd[0] % static_cast<size_t>(di.repCount) == 0;
    const int stripes = result->allGather ? di.repCount : 1;
    if (reshardRankInMesh(dst->mesh, rank)) {
      computeMeshGroupInfo(dst, rank, &me);
      result->destinationShard = me.shardIdx;
      result->replica = me.repIdx;
      if (result->allGather) {
        result->stripeBytes = result->destinationBytes / di.repCount;
        result->stripeOffset = result->stripeBytes * me.repIdx;
      }
    }
    std::map<std::vector<size_t>, size_t> packedViews;
    std::vector<size_t> uses(si.shardCount, 0);
    // Same deterministic global edge order on every rank; peer message order
    // is independent of data pointers and physical placement.
    for (int d = 0; d < di.shardCount; ++d) {
      for (int stripe = 0; stripe < stripes; ++stripe) {
        for (int s = 0; s < si.shardCount; ++s) {
          ncclReshardTransferPlan p{};
          NCCL_M2N_CHECK(computeTransferPlanChecked(rs, ss, si.shardLayout, s, rd, ds, di.shardLayout, d, n, 1, &p));
          if (p.totalInnerTransfers == 0) continue;
          if (result->allGather) {
            const size_t oldCount = p.overlapEnd[0] - p.overlapStart[0];
            const size_t globalStart = p.overlapStart[0] - p.dstBaseOffset / ds[0];
            const size_t lo = std::max(p.overlapStart[0], globalStart + stripe * (rd[0] / stripes));
            const size_t hi = std::min(p.overlapEnd[0], globalStart + (stripe + 1) * (rd[0] / stripes));
            if (lo >= hi) continue;
            const size_t shift = lo - p.overlapStart[0];
            p.srcBaseOffset += shift * ss[0];
            p.dstBaseOffset += shift * ds[0];
            p.overlapStart[0] = lo;
            p.overlapEnd[0] = hi;
            if (p.numOuterLoops > 0) {
              p.totalInnerTransfers = p.totalInnerTransfers / oldCount * (hi - lo);
              p.outerCounts[0] = hi - lo;
            } else {
              p.innerSize = p.innerSize / oldCount * (hi - lo);
            }
          }
          NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(p.innerSize, element, &p.innerSize) &&
                               m2nCheckedMulSize(p.srcBaseOffset, element, &p.srcBaseOffset) &&
                               m2nCheckedMulSize(p.dstBaseOffset, element, &p.dstBaseOffset),
                             rank, "HOST PACK byte conversion overflow");
          for (int axis = 0; axis < p.numOuterLoops; ++axis) {
            NCCL_M2N_CHECK_ARG(m2nCheckedMulSize(p.outerSrcStrides[axis], element, &p.outerSrcStrides[axis]) &&
                                 m2nCheckedMulSize(p.outerDstStrides[axis], element, &p.outerDstStrides[axis]),
                               rank, "HOST PACK byte-stride overflow");
          }
          const int first = result->allGather ? stripe : 0;
          const int last = result->allGather ? stripe + 1 : di.repCount;
          for (int rep = first; rep < last; ++rep) {
            const int source = getMeshRank(src, &si, s, uses[s]++ % si.repCount);
            const int receiver = getMeshRank(dst, &di, d, rep);
            if (rank == source)
              NCCL_M2N_CHECK(appendOp(&result->sends, &result->sendScratch, receiver, p, true, &packedViews));
            if (rank == receiver)
              NCCL_M2N_CHECK(appendOp(&result->receives, &result->receiveScratch, source, p, false, &packedViews));
          }
        }
      }
    }
    std::set<size_t> copied;
    for (const auto& op : result->sends) {
      if (!op.direct && copied.insert(op.scratchOffset).second) result->packs.push_back(op);
    }
    return ncclSuccess;
  } catch (const std::bad_alloc&) {
    NCCL_M2N_FAIL(ncclSystemError, rank, "HOST PACK plan allocation failed");
  }
}
