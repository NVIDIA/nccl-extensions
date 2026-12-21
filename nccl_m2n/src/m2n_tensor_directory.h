/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/

#ifndef NCCL_M2N_TENSOR_DIRECTORY_H_
#define NCCL_M2N_TENSOR_DIRECTORY_H_

// Pure host metadata layer. Deliberately independent of CUDA/NCCL headers;
// the eventual API adapter converts public descriptors into these owned records.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace m2n {

enum class TensorRole { Source, Destination };
enum class TensorType {
  Int8, Uint8, Float8e4m3, Float8e5m2, Float16, Bfloat16,
  Int32, Uint32, Float32, Int64, Uint64, Float64
};

struct DimShard {
  uint32_t index;
  uint32_t count;
};

struct TensorRegistration {
  std::string name;
  uint64_t generation;
  int rank;
  TensorRole role;
  TensorType type;
  std::vector<size_t> shape;
  std::vector<DimShard> shards;
};

struct LegacySide {
  int replicaCount = 0;
  int shardCount = 0;
  int shardDimension = 0;
  int startRank = 0;
  std::vector<size_t> localShape;
  // Mesh dims are {replicaCount, shardCount}; placements are {-1, shardDimension}.
};

struct TensorPlan {
  std::string name;
  uint64_t generation;
  TensorType type;
  std::vector<size_t> globalShape;
  LegacySide source;
  LegacySide destination;
  // Sources first, then destinations; each side is replica-major/shard-minor.
  std::vector<int> orderedParentRanks;
  size_t communicatorIndex = 0;
};

struct DirectoryPlans {
  // Tensor names and communicator keys are both sorted deterministically.
  std::vector<TensorPlan> tensors;
  std::vector<std::vector<int>> communicatorKeys;
};

// Local descriptor/legacy capability validation. Does not validate device pointers.
bool validateTensorRegistration(const TensorRegistration& registration, int rankCount,
                                std::string* error);

// Input is a sealed registration generation. Completeness of per-rank manifests
// is established by Sync, not inferred here. Output is replaced only on success;
// no state from prior layout generations is modified. Throws on allocation failure.
bool buildTensorDirectory(uint64_t generation, int rankCount,
                          const std::vector<TensorRegistration>& registrations,
                          DirectoryPlans* output, std::string* error);

// Leader-side sequence ledger. Seals can arrive before their queued metadata;
// matching remains forbidden until all promised records have been ingested.
// The transport must preserve each endpoint's registration order. Not thread-safe.
class RegistrationLedger {
 public:
  RegistrationLedger(uint64_t generation, int rankCount);
  bool append(uint64_t sequence, TensorRegistration registration, std::string* error);
  bool seal(int rank, uint64_t finalSequence, std::string* error);
  bool complete() const;
  bool prepare(DirectoryPlans* output, std::string* error) const;

 private:
  struct Endpoint {
    uint64_t received = 0;
    uint64_t finalSequence = 0;
    bool sealed = false;
  };
  uint64_t generation_;
  int rankCount_;
  std::vector<Endpoint> endpoints_;
  std::vector<TensorRegistration> registrations_;
};

}  // namespace m2n
#endif
