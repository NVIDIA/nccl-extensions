/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include "m2n_tensor_directory.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace m2n {
namespace {

bool fail(std::string* error, const std::string& detail) {
  if (error) *error = detail;
  return false;
}

size_t elementBytes(TensorType type) {
  switch (type) {
    case TensorType::Int8: case TensorType::Uint8:
    case TensorType::Float8e4m3: case TensorType::Float8e5m2: return 1;
    case TensorType::Float16: case TensorType::Bfloat16: return 2;
    case TensorType::Int32: case TensorType::Uint32: case TensorType::Float32: return 4;
    case TensorType::Int64: case TensorType::Uint64: case TensorType::Float64: return 8;
  }
  return 0;
}

bool multiply(size_t a, size_t b, size_t* out) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b) return false;
  *out = a * b;
  return true;
}

std::string context(const TensorRegistration& r) {
  return "tensor '" + r.name + "', rank " + std::to_string(r.rank) + ": ";
}

bool sameShards(const std::vector<DimShard>& a, const std::vector<DimShard>& b) {
  if (a.size() != b.size()) return false;
  for (size_t d = 0; d < a.size(); ++d) if (a[d].count != b[d].count) return false;
  return true;
}

bool lowerSide(const std::vector<const TensorRegistration*>& records, LegacySide* side,
               std::vector<int>* ordered, std::string* error) {
  if (records.empty()) return fail(error, "tensor is missing a source or destination role");
  const TensorRegistration& first = *records.front();
  side->localShape = first.shape;
  side->shardCount = 1;
  side->shardDimension = 0;
  for (size_t d = 0; d < first.shards.size(); ++d) {
    if (first.shards[d].count > 1) {
      side->shardDimension = static_cast<int>(d);
      side->shardCount = static_cast<int>(first.shards[d].count);
    }
  }
  std::map<uint32_t, std::vector<int>> coordinates;
  for (const TensorRegistration* r : records) {
    if (r->shape != first.shape || !sameShards(r->shards, first.shards)) {
      return fail(error, context(*r) + "shape or shard counts disagree within the role");
    }
    coordinates[r->shards[side->shardDimension].index].push_back(r->rank);
  }
  // Never allocate a Cartesian grid from untrusted shard counts.
  if (coordinates.size() != static_cast<size_t>(side->shardCount)) {
    return fail(error, context(first) + "incomplete shard coverage");
  }
  side->replicaCount = static_cast<int>(coordinates.begin()->second.size());
  for (auto& coordinate : coordinates) {
    if (coordinate.second.size() != static_cast<size_t>(side->replicaCount)) {
      return fail(error, context(first) + "unequal replica multiplicities");
    }
    std::sort(coordinate.second.begin(), coordinate.second.end());
  }
  for (int replica = 0; replica < side->replicaCount; ++replica) {
    for (const auto& coordinate : coordinates) ordered->push_back(coordinate.second[replica]);
  }
  return true;
}

}  // namespace

bool validateTensorRegistration(const TensorRegistration& r, int rankCount, std::string* error) {
  if (error) error->clear();
  const std::string prefix = context(r);
  if (rankCount <= 0 || r.rank < 0 || r.rank >= rankCount)
    return fail(error, prefix + "endpoint rank is outside connector membership");
  if (r.name.empty() || r.name.find('\0') != std::string::npos)
    return fail(error, prefix + "name must be nonempty with no embedded NUL");
  if (r.role != TensorRole::Source && r.role != TensorRole::Destination)
    return fail(error, prefix + "invalid tensor role");
  if (r.shape.empty() || r.shape.size() > 3 || r.shards.size() != r.shape.size())
    return fail(error, prefix + "v1 requires 1-3 dimensions and one shard coordinate per dimension");
  size_t localBytes = elementBytes(r.type);
  size_t globalBytes = localBytes;
  if (localBytes == 0) return fail(error, prefix + "unsupported dtype");
  int shardedDimensions = 0;
  for (size_t d = 0; d < r.shape.size(); ++d) {
    const std::string axis = prefix + "dimension " + std::to_string(d) + ": ";
    if (r.shape[d] == 0) return fail(error, axis + "local extent must be positive");
    const DimShard shard = r.shards[d];
    if (shard.count == 0 || shard.index >= shard.count)
      return fail(error, axis + "requires count >= 1 and index < count");
    if (shard.count > static_cast<uint32_t>(INT_MAX))
      return fail(error, axis + "shard count exceeds legacy rank limits");
    if (shard.count > 1) ++shardedDimensions;
    size_t extent;
    if (!multiply(r.shape[d], shard.count, &extent) ||
        !multiply(localBytes, r.shape[d], &localBytes) ||
        !multiply(globalBytes, extent, &globalBytes))
      return fail(error, axis + "shape/byte arithmetic overflow");
  }
  if (shardedDimensions > 1) return fail(error, prefix + "v1 cannot lower multiple sharded dimensions");
  return true;
}

bool buildTensorDirectory(uint64_t generation, int rankCount,
                          const std::vector<TensorRegistration>& registrations,
                          DirectoryPlans* output, std::string* error) {
  if (error) error->clear();
  if (!output || rankCount <= 0) return fail(error, "invalid directory output or rank count");
  DirectoryPlans prepared;
  std::map<std::string, std::vector<const TensorRegistration*>> byName;
  for (const TensorRegistration& r : registrations) {
    if (!validateTensorRegistration(r, rankCount, error)) return false;
    if (r.generation != generation) return fail(error, context(r) + "registration generation mismatch");
    byName[r.name].push_back(&r);
  }
  for (const auto& named : byName) {
    const TensorRegistration& first = *named.second.front();
    TensorPlan plan;
    plan.name = named.first;
    plan.generation = generation;
    plan.type = first.type;
    plan.globalShape.resize(first.shape.size());
    for (size_t d = 0; d < first.shape.size(); ++d)
      multiply(first.shape[d], first.shards[d].count, &plan.globalShape[d]);
    std::set<int> endpoints;
    std::vector<const TensorRegistration*> sources, destinations;
    for (const TensorRegistration* r : named.second) {
      if (!endpoints.insert(r->rank).second)
        return fail(error, context(*r) + "duplicate endpoint or source/destination role overlap");
      if (r->type != plan.type || r->shape.size() != plan.globalShape.size())
        return fail(error, context(*r) + "dtype or dimensionality mismatch");
      for (size_t d = 0; d < r->shape.size(); ++d) {
        size_t global;
        multiply(r->shape[d], r->shards[d].count, &global);
        if (global != plan.globalShape[d]) return fail(error, context(*r) + "global shape mismatch");
      }
      (r->role == TensorRole::Source ? sources : destinations).push_back(r);
    }
    if (sources.empty() || destinations.empty())
      return fail(error, "tensor '" + plan.name + "': missing source or destination registrations");
    if (!lowerSide(sources, &plan.source, &plan.orderedParentRanks, error) ||
        !lowerSide(destinations, &plan.destination, &plan.orderedParentRanks, error)) return false;
    plan.destination.startRank = static_cast<int>(sources.size());
    prepared.tensors.push_back(std::move(plan));
  }
  std::set<std::vector<int>> keys;
  for (const TensorPlan& plan : prepared.tensors) keys.insert(plan.orderedParentRanks);
  prepared.communicatorKeys.assign(keys.begin(), keys.end());
  for (TensorPlan& plan : prepared.tensors) {
    plan.communicatorIndex = static_cast<size_t>(
      std::lower_bound(prepared.communicatorKeys.begin(), prepared.communicatorKeys.end(),
                       plan.orderedParentRanks) - prepared.communicatorKeys.begin());
  }
  *output = std::move(prepared);
  return true;
}

RegistrationLedger::RegistrationLedger(uint64_t generation, int rankCount)
    : generation_(generation), rankCount_(rankCount) {
  if (rankCount <= 0) throw std::invalid_argument("invalid connector rank count");
  endpoints_.resize(static_cast<size_t>(rankCount));
}

bool RegistrationLedger::append(uint64_t sequence, TensorRegistration r, std::string* error) {
  if (!validateTensorRegistration(r, rankCount_, error)) return false;
  if (r.generation != generation_) return fail(error, context(r) + "registration generation mismatch");
  Endpoint& endpoint = endpoints_[r.rank];
  if (endpoint.received == std::numeric_limits<uint64_t>::max() || sequence != endpoint.received + 1)
    return fail(error, context(r) + "registration sequence gap or duplicate");
  if (endpoint.sealed && sequence > endpoint.finalSequence)
    return fail(error, context(r) + "registration exceeds sealed manifest");
  registrations_.push_back(std::move(r));
  endpoint.received = sequence;
  return true;
}

bool RegistrationLedger::seal(int rank, uint64_t finalSequence, std::string* error) {
  if (error) error->clear();
  if (rank < 0 || rank >= rankCount_) return fail(error, "seal rank is outside connector membership");
  Endpoint& endpoint = endpoints_[rank];
  if (endpoint.sealed) return fail(error, "endpoint manifest is already sealed");
  if (finalSequence < endpoint.received) return fail(error, "seal omits accepted registrations");
  endpoint.finalSequence = finalSequence;
  endpoint.sealed = true;
  return true;
}

bool RegistrationLedger::complete() const {
  for (const Endpoint& endpoint : endpoints_)
    if (!endpoint.sealed || endpoint.received != endpoint.finalSequence) return false;
  return true;
}

bool RegistrationLedger::prepare(DirectoryPlans* output, std::string* error) const {
  if (!complete()) return fail(error, "registration generation is not sealed and drained");
  return buildTensorDirectory(generation_, rankCount_, registrations_, output, error);
}

}  // namespace m2n
