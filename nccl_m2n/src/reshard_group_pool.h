// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

// Shared with the split commB registry. Hashes are lookup/logging aids; HOST
// additionally compares the complete ordered participant key before reuse.
struct ReshardGroupFingerprint {
  uint64_t lo, hi;
  bool operator==(const ReshardGroupFingerprint& other) const {
    return lo == other.lo && hi == other.hi;
  }
};
// Starting state for reshardGroupHashBytes; every party hashing the same key must use it.
constexpr ReshardGroupFingerprint kReshardGroupFingerprintSeed{1469598103934665603ULL, 1609587929392839161ULL};
inline void reshardGroupHashBytes(ReshardGroupFingerprint* hash, const void* data, size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < bytes; ++i) {
    hash->lo ^= static_cast<uint64_t>(p[i]);
    hash->lo *= 1099511628211ULL;
    hash->hi ^= static_cast<uint64_t>(p[i] + 0x9dU);
    hash->hi *= 14029467366897019727ULL;
  }
}
enum class ReshardPoolHit {
  Empty,
  All,
  Partial
};
inline ReshardPoolHit reshardClassifyPoolHits(int anyPresent, int anyMissing) {
  return anyPresent ? (anyMissing ? ReshardPoolHit::Partial : ReshardPoolHit::All) : ReshardPoolHit::Empty;
}
