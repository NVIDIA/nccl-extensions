/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include "m2n_tensor_directory.h"
#include "m2n_metadata_wire.h"
#include <cassert>
#include <cstdio>

#include <algorithm>
#include <climits>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace m2n;

namespace {
void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

TensorRegistration registration(const std::string& name, int rank, TensorRole role,
                                std::vector<size_t> shape, std::vector<DimShard> shards,
                                uint64_t generation = 0) {
  return {name, generation, rank, role, TensorType::Float32, std::move(shape), std::move(shards)};
}

std::vector<TensorRegistration> example() {
  std::vector<TensorRegistration> r;
  const int sourceRanks[] = {5, 1, 7, 3};
  for (uint32_t shard = 0; shard < 4; ++shard)
    r.push_back(registration("weight", sourceRanks[shard], TensorRole::Source,
                             {4, 8}, {{shard, 4}, {0, 1}}));
  r.push_back(registration("weight", 9, TensorRole::Destination, {8, 8}, {{0, 2}, {0, 1}}));
  r.push_back(registration("weight", 0, TensorRole::Destination, {8, 8}, {{1, 2}, {0, 1}}));
  r.push_back(registration("weight", 2, TensorRole::Destination, {8, 8}, {{0, 2}, {0, 1}}));
  r.push_back(registration("weight", 8, TensorRole::Destination, {8, 8}, {{1, 2}, {0, 1}}));
  return r;
}

DirectoryPlans build(const std::vector<TensorRegistration>& r, uint64_t generation = 0) {
  DirectoryPlans out;
  std::string error;
  require(buildTensorDirectory(generation, 10, r, &out, &error), error);
  return out;
}

void rejected(const std::vector<TensorRegistration>& r, const std::string& detail,
              uint64_t generation = 0) {
  DirectoryPlans out = build(example());
  std::string error;
  require(!buildTensorDirectory(generation, 10, r, &out, &error), "invalid input accepted");
  require(error.find(detail) != std::string::npos, "wrong diagnostic: " + error);
  require(out.tensors.size() == 1 && out.tensors[0].name == "weight" &&
          out.tensors[0].generation == 0, "failed preparation modified old output");
}

// Independent element-coordinate oracle: the legacy rank order and placements
// must describe exactly the same global element positions as local shard vectors.
void checkPositions(const std::vector<TensorRegistration>& records, const TensorPlan& plan) {
  for (size_t child = 0; child < plan.orderedParentRanks.size(); ++child) {
    auto it = std::find_if(records.begin(), records.end(), [&](const TensorRegistration& r) {
      return r.name == plan.name && r.rank == plan.orderedParentRanks[child];
    });
    require(it != records.end(), "plan contains a nonparticipant");
    const LegacySide& side = child < static_cast<size_t>(plan.destination.startRank)
                           ? plan.source : plan.destination;
    const size_t meshShard = (child - side.startRank) % side.shardCount;
    size_t elements = 1;
    for (size_t n : it->shape) elements *= n;
    for (size_t flat = 0; flat < elements; ++flat) {
      size_t remaining = flat;
      size_t expected = 0, actual = 0, globalStride = 1;
      for (size_t d = it->shape.size(); d-- > 0;) {
        const size_t localCoordinate = remaining % it->shape[d];
        remaining /= it->shape[d];
        expected += (localCoordinate + it->shards[d].index * it->shape[d]) * globalStride;
        actual += (localCoordinate + (static_cast<int>(d) == side.shardDimension
                   ? meshShard * side.localShape[d] : 0)) * globalStride;
        globalStride *= plan.globalShape[d];
      }
      require(expected == actual, "legacy placement changes global element coordinates");
    }
  }
}
}  // namespace

namespace {
void checkWireFormat() {
  m2n::TensorRegistration r{"model.layers.0.self_attn.q_proj.weight", 17, 3,
    m2n::TensorRole::Destination, m2n::TensorType::Bfloat16, {16, 32}, {{1, 2}, {0, 1}}};
  m2n::wire::Writer w; m2n::wire::registration(w, r);
  m2n::wire::Reader reader{w.bytes}; auto decoded = m2n::wire::registration(reader); reader.finish();
  assert(decoded.name == r.name && decoded.generation == 17 && decoded.rank == 3);
  assert(decoded.shape == r.shape && decoded.shards[0].index == 1 && decoded.shards[0].count == 2);
  auto source = r; source.rank = 0; source.role = m2n::TensorRole::Source; source.shards[0].index = 0;
  auto source1 = source; source1.rank = 1; source1.shards[0].index = 1;
  auto dest0 = r; dest0.rank = 2; dest0.shards[0].index = 0;
  m2n::DirectoryPlans p; std::string error;
  assert(m2n::buildTensorDirectory(17, 4, {source, source1, dest0, r}, &p, &error));
  auto bytes = m2n::wire::plans(p); auto copy = m2n::wire::plans(bytes);
  assert(copy.communicatorKeys == p.communicatorKeys && copy.tensors[0].name == r.name);
  assert(copy.tensors[0].destination.startRank == 2 && copy.tensors[0].source.shardCount == 2);
  // Every truncated prefix is rejected, as are trailing bytes and wrong versions.
  for (size_t n = 0; n < bytes.size(); ++n) {
    bool rejected = false;
    try { (void)m2n::wire::plans(m2n::wire::Bytes(bytes.begin(), bytes.begin() + n)); }
    catch (const std::exception&) { rejected = true; }
    assert(rejected);
  }
  bytes.push_back(0); bool rejected = false;
  try { (void)m2n::wire::plans(bytes); } catch (const std::exception&) { rejected = true; }
  assert(rejected); bytes.pop_back(); bytes[0] = 2; rejected = false;
  try { (void)m2n::wire::plans(bytes); } catch (const std::exception&) { rejected = true; }
  assert(rejected);
  std::puts("METADATA_WIRE_PASS roundtrip,truncation,trailing,version");
}
}

int main() {
  int passed = 0;
  auto test = [&](const char* name, const std::function<void()>& f) {
    try { f(); ++passed; std::cout << "PASS " << name << '\n'; }
    catch (const std::exception& e) { std::cerr << "FAIL " << name << ": " << e.what() << '\n'; throw; }
  };
  try {
    test("interleaved membership and inferred replicas", [] {
      auto records = example(); const auto out = build(records); const auto& p = out.tensors[0];
      require(p.orderedParentRanks == std::vector<int>({5, 1, 7, 3, 2, 0, 9, 8}), "wrong rank ordering");
      require(p.source.replicaCount == 1 && p.source.shardCount == 4 &&
              p.destination.replicaCount == 2 && p.destination.shardCount == 2 &&
              p.destination.startRank == 4, "wrong mesh geometry");
      checkPositions(records, p);
    });
    test("registration order independence", [] {
      auto records = example(); const auto expected = build(records);
      std::mt19937 generator(42);
      for (int i = 0; i < 50; ++i) {
        std::shuffle(records.begin(), records.end(), generator);
        const auto out = build(records);
        require(out.communicatorKeys == expected.communicatorKeys, "order-dependent schedule");
        checkPositions(records, out.tensors[0]);
      }
    });
    test("cross-dimension sharding", [] {
      std::vector<TensorRegistration> r;
      for (uint32_t i = 0; i < 2; ++i) {
        r.push_back(registration("cross", i, TensorRole::Source, {4, 12}, {{i, 2}, {0, 1}}));
        r.push_back(registration("cross", 4 + i, TensorRole::Destination, {8, 6}, {{0, 1}, {i, 2}}));
      }
      const auto out = build(r);
      require(out.tensors[0].source.shardDimension == 0 &&
              out.tensors[0].destination.shardDimension == 1, "lost cross-dimension placement");
      checkPositions(r, out.tensors[0]);
    });
    test("fully replicated three-dimensional tensors", [] {
      const auto r = std::vector<TensorRegistration>{
        registration("full", 4, TensorRole::Source, {2, 3, 4}, {{0, 1}, {0, 1}, {0, 1}}),
        registration("full", 2, TensorRole::Source, {2, 3, 4}, {{0, 1}, {0, 1}, {0, 1}}),
        registration("full", 8, TensorRole::Destination, {2, 3, 4}, {{0, 1}, {0, 1}, {0, 1}})};
      const auto out = build(r);
      require(out.tensors[0].source.shardCount == 1 && out.tensors[0].source.replicaCount == 2,
              "wrong fully replicated representation"); checkPositions(r, out.tensors[0]);
    });
    test("one-dimensional tensors", [] {
      const std::vector<TensorRegistration> r = {
        registration("one", 0, TensorRole::Source, {4}, {{0, 2}}),
        registration("one", 1, TensorRole::Source, {4}, {{1, 2}}),
        registration("one", 7, TensorRole::Destination, {8}, {{0, 1}})};
      const auto out = build(r); checkPositions(r, out.tensors[0]);
    });
    test("shared communicator keys and sorted tensor names", [] {
      auto r = example(); auto copies = r;
      for (auto& x : copies) x.name = "another";
      r.insert(r.end(), copies.begin(), copies.end());
      const auto out = build(r);
      require(out.tensors.size() == 2 && out.tensors[0].name == "another" &&
              out.communicatorKeys.size() == 1 && out.tensors[0].communicatorIndex == 0 &&
              out.tensors[1].communicatorIndex == 0, "failed communicator reuse");
    });
    test("PP-specific tensor subsets", [] {
      const std::vector<TensorRegistration> r = {
        registration("A", 0, TensorRole::Source, {8}, {{0, 1}}),
        registration("B", 1, TensorRole::Source, {8}, {{0, 1}}),
        registration("A", 4, TensorRole::Destination, {8}, {{0, 1}}),
        registration("B", 4, TensorRole::Destination, {8}, {{0, 1}})};
      const auto out = build(r);
      require(out.communicatorKeys == std::vector<std::vector<int>>({{0, 4}, {1, 4}}), "incorrect PP membership");
    });
    test("new generation preserves old plans", [] {
      const auto old = build(example());
      std::vector<TensorRegistration> r = {
        registration("weight", 5, TensorRole::Source, {16, 8}, {{0, 1}, {0, 1}}, 1),
        registration("weight", 9, TensorRole::Destination, {16, 8}, {{0, 1}, {0, 1}}, 1)};
      const auto next = build(r, 1);
      require(next.tensors[0].generation == 1 && next.tensors[0].source.shardCount == 1 &&
              old.tensors[0].generation == 0 && old.tensors[0].source.shardCount == 4,
              "old generation was overwritten");
    });
    test("empty generation", [] { require(build({}).tensors.empty(), "empty manifest rejected"); });
    test("missing source or destination", [] { auto r = example(); r.resize(4); rejected(r, "missing source"); });
    test("missing shard", [] { auto r = example(); r.erase(r.begin()); rejected(r, "incomplete shard coverage"); });
    test("unequal replica multiplicities", [] { auto r = example(); r.pop_back(); rejected(r, "unequal replica"); });
    test("duplicate endpoint", [] { auto r = example(); r.push_back(r[0]); rejected(r, "duplicate endpoint"); });
    test("source/destination overlap", [] { auto r = example(); r[4].rank = r[0].rank; rejected(r, "role overlap"); });
    test("invalid shard index", [] { auto r = example(); r[0].shards[0].index = 4; rejected(r, "index < count"); });
    test("zero shard count", [] { auto r = example(); r[0].shards[0].count = 0; rejected(r, "count >= 1"); });
    test("dtype mismatch", [] { auto r = example(); r[0].type = TensorType::Bfloat16; rejected(r, "dtype"); });
    test("global shape mismatch", [] { auto r = example(); r[0].shape[0] = 5; rejected(r, "global shape"); });
    test("different count vectors on one role", [] {
      auto r = example(); r[0].shape[0] = 8; r[0].shards[0].count = 2; rejected(r, "within the role");
    });
    test("multiple sharded dimensions", [] {
      auto r = example(); r[0].shards[1].count = 2; rejected(r, "multiple sharded");
    });
    test("dimension and shard-array mismatch", [] { auto r = example(); r[0].shards.pop_back(); rejected(r, "one shard"); });
    test("generation isolation", [] { auto r = example(); r[0].generation = 1; rejected(r, "generation mismatch"); });
    test("rank validation", [] { auto r = example(); r[0].rank = 10; rejected(r, "outside connector"); });
    test("arithmetic overflow", [] {
      auto r = example(); r[0].shape[0] = std::numeric_limits<size_t>::max(); rejected(r, "overflow");
    });
    test("huge shard count does not allocate a grid", [] {
      auto r = example(); r[0].shards[0].count = UINT32_MAX; rejected(r, "rank limits");
    });
    test("invalid role and dtype", [] {
      auto r = example(); r[0].role = static_cast<TensorRole>(42); rejected(r, "invalid tensor role");
      r = example(); r[0].type = static_cast<TensorType>(42); rejected(r, "unsupported dtype");
    });
    test("empty names and extents", [] {
      auto r = example(); r[0].name.clear(); rejected(r, "nonempty");
      r = example(); r[0].shape[0] = 0; rejected(r, "positive");
    });
    test("seal waits for queued registrations and empty endpoints", [] {
      RegistrationLedger ledger(0, 3);
      std::string error;
      DirectoryPlans out;
      require(ledger.seal(0, 1, &error) && ledger.seal(1, 1, &error), error);
      require(!ledger.complete() && !ledger.prepare(&out, &error), "premature matching");
      require(ledger.append(1, registration("queued", 0, TensorRole::Source, {8}, {{0, 1}}), &error), error);
      require(ledger.append(1, registration("queued", 1, TensorRole::Destination, {8}, {{0, 1}}), &error), error);
      require(!ledger.complete(), "ignored empty endpoint's missing seal");
      require(ledger.seal(2, 0, &error) && ledger.complete() && ledger.prepare(&out, &error), error);
      require(out.tensors.size() == 1, "queued records not matched");
    });
    test("sequence gaps, duplicates, and post-seal additions", [] {
      RegistrationLedger ledger(0, 2); std::string error;
      auto r = registration("queued", 0, TensorRole::Source, {8}, {{0, 1}});
      require(!ledger.append(2, r, &error), "sequence gap accepted");
      require(ledger.append(1, r, &error), error);
      require(!ledger.append(1, r, &error), "duplicate accepted");
      require(!ledger.seal(0, 0, &error), "seal lost a registration");
      require(ledger.seal(0, 1, &error), error);
      r.name = "later";
      require(!ledger.append(2, r, &error), "registration after seal accepted");
      require(!ledger.seal(0, 1, &error), "duplicate seal accepted");
    });
    test("ledger generation isolation", [] {
      RegistrationLedger ledger(1, 2); std::string error;
      auto r = registration("queued", 0, TensorRole::Source, {8}, {{0, 1}});
      require(!ledger.append(1, r, &error), "old generation accepted");
      r.generation = 1;
      require(ledger.append(1, r, &error), error);
    });
    test("wire encoding", checkWireFormat);
  } catch (...) { return 1; }
  std::cout << passed << " metadata tests passed\n";
  return 0;
}
