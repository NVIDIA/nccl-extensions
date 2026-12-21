/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#ifndef NCCL_M2N_METADATA_WIRE_H_
#define NCCL_M2N_METADATA_WIRE_H_
#include "m2n_tensor_directory.h"
#include <limits>
#include <stdexcept>

// Versioned, little-endian host metadata. No device addresses or native struct
// padding cross the wire. All decoders check lengths before allocating.
namespace m2n { namespace wire {
using Bytes = std::vector<unsigned char>;
struct Writer {
  Bytes bytes;
  void number(uint64_t n) { for (int i = 0; i < 8; ++i) { bytes.push_back(n & 255); n >>= 8; } }
  void string(const std::string& s) { number(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
  void shape(const std::vector<size_t>& s) { number(s.size()); for (auto n : s) number(n); }
  void ranks(const std::vector<int>& s) { number(s.size()); for (auto n : s) number(n); }
};
struct Reader {
  const Bytes& bytes;
  size_t offset = 0;
  uint64_t number() {
    if (bytes.size() - offset < 8) throw std::runtime_error("truncated metadata number");
    uint64_t n = 0; for (int i = 0; i < 8; ++i) n |= uint64_t(bytes[offset++]) << (i * 8);
    return n;
  }
  size_t count(size_t minimumBytes = 1) {
    const auto n = number();
    if (n > (bytes.size() - offset) / minimumBytes) throw std::runtime_error("invalid metadata length");
    return static_cast<size_t>(n);
  }
  size_t extent() {
    auto n = number();
    if (n > std::numeric_limits<size_t>::max()) throw std::runtime_error("metadata extent overflow");
    return static_cast<size_t>(n);
  }
  int integer() {
    auto n = number();
    if (n > static_cast<uint64_t>(std::numeric_limits<int>::max())) throw std::runtime_error("metadata rank overflow");
    return static_cast<int>(n);
  }
  uint32_t coordinate() {
    auto n = number();
    if (n > std::numeric_limits<uint32_t>::max()) throw std::runtime_error("metadata coordinate overflow");
    return static_cast<uint32_t>(n);
  }
  std::string string() { auto n = count(); std::string s(bytes.begin() + offset, bytes.begin() + offset + n); offset += n; return s; }
  std::vector<size_t> shape() {
    auto n = count(8); if (n < 1 || n > 3) throw std::runtime_error("invalid metadata dimensionality");
    std::vector<size_t> s(n); for (auto& x : s) x = extent(); return s;
  }
  std::vector<int> ranks() { std::vector<int> s(count(8)); for (auto& x : s) x = integer(); return s; }
  void header(uint64_t kind) { if (number() != 1 || number() != kind) throw std::runtime_error("metadata protocol version/kind mismatch"); }
  void finish() { if (offset != bytes.size()) throw std::runtime_error("trailing metadata bytes"); }
};
inline void registration(Writer& w, const TensorRegistration& r) {
  w.string(r.name); w.number(r.generation); w.number(r.rank);
  w.number(static_cast<uint64_t>(r.role)); w.number(static_cast<uint64_t>(r.type)); w.shape(r.shape);
  for (auto s : r.shards) { w.number(s.index); w.number(s.count); }
}
inline TensorRegistration registration(Reader& d) {
  TensorRegistration r;
  r.name = d.string(); r.generation = d.number(); r.rank = d.integer();
  auto role = d.number(), type = d.number();
  if (role > 1 || type > static_cast<uint64_t>(TensorType::Float64)) throw std::runtime_error("invalid metadata role/type");
  r.role = static_cast<TensorRole>(role); r.type = static_cast<TensorType>(type); r.shape = d.shape();
  r.shards.resize(r.shape.size()); for (auto& s : r.shards) { s.index = d.coordinate(); s.count = d.coordinate(); }
  return r;
}
inline void side(Writer& w, const LegacySide& s) {
  w.number(s.replicaCount); w.number(s.shardCount); w.number(s.shardDimension); w.number(s.startRank); w.shape(s.localShape);
}
inline LegacySide side(Reader& d) {
  LegacySide s;
  s.replicaCount = d.integer(); s.shardCount = d.integer(); s.shardDimension = d.integer();
  s.startRank = d.integer(); s.localShape = d.shape(); return s;
}
inline Bytes plans(const DirectoryPlans& p) {
  Writer w; w.number(1); w.number(2); w.number(p.communicatorKeys.size());
  for (const auto& key : p.communicatorKeys) w.ranks(key);
  w.number(p.tensors.size());
  for (const auto& t : p.tensors) {
    w.string(t.name); w.number(t.generation); w.number(static_cast<uint64_t>(t.type)); w.shape(t.globalShape);
    side(w, t.source); side(w, t.destination); w.ranks(t.orderedParentRanks); w.number(t.communicatorIndex);
  }
  return std::move(w.bytes);
}
inline DirectoryPlans plans(const Bytes& bytes) {
  Reader d{bytes}; d.header(2); DirectoryPlans p;
  p.communicatorKeys.resize(d.count(8)); for (auto& key : p.communicatorKeys) key = d.ranks();
  p.tensors.resize(d.count(8));
  for (auto& t : p.tensors) {
    t.name = d.string(); t.generation = d.number(); auto type = d.number();
    if (type > static_cast<uint64_t>(TensorType::Float64)) throw std::runtime_error("invalid plan dtype");
    t.type = static_cast<TensorType>(type); t.globalShape = d.shape();
    t.source = side(d); t.destination = side(d); t.orderedParentRanks = d.ranks(); t.communicatorIndex = d.extent();
    if (t.communicatorIndex >= p.communicatorKeys.size() || p.communicatorKeys[t.communicatorIndex] != t.orderedParentRanks)
      throw std::runtime_error("invalid plan communicator reference");
  }
  d.finish(); return p;
}
}}  // namespace m2n::wire
#endif
