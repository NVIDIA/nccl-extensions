/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#ifndef NCCL_M2N_CONNECTOR_H_
#define NCCL_M2N_CONNECTOR_H_
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>
#include "nccl_m2n.h"
#include "m2n_checks.h"
#include "m2n_handle.h"
#include "m2n_timeout.h"

struct M2nRequestState;

constexpr size_t kM2nConnectorChunkBytes = 65536;
struct M2nRegistrationSeal {
  uint64_t generation, records, bytes;
};
static_assert(sizeof(M2nRegistrationSeal) == 24, "fixed-size generation seal");
enum class M2nConnectorPhase { Bootstrap, Ready, Syncing, Closing, Failed };

// NCCL pinned-host reclamation may synchronize other devices in this process.
// All hosted ranks retire control communicators before any resumes GPU work.
class M2nConnectorLocalPeers {
 public:
  explicit M2nConnectorLocalPeers(int count) : count_(count) {}
  // A hosted rank whose teardown failed never arrives, so the wait polls the call deadline.
  ncclResult_t retired() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (++retired_ == count_) condition_.notify_all();
    while (!condition_.wait_for(lock, std::chrono::milliseconds(1), [&] { return retired_ == count_; }))
      NCCL_M2N_CHECK(m2nCheckDeadline("the other connector ranks of this process"));
    return ncclSuccess;
  }
  int count() const { return count_; }
 private:
  const int count_;
  int retired_ = 0;
  std::mutex mutex_;
  std::condition_variable condition_;
};

struct M2nConnectorState {
  std::shared_ptr<ncclM2nHandleState> handle;
  ncclComm_t parent = nullptr;  // Borrowed; never aborted or destroyed here.
  ncclComm_t control = nullptr;
  int rank = -1, ranks = 0, device = -1, leader = 0;
  unsigned char identity[16]{}, processIdentity[16]{};
  std::vector<unsigned char> peerProcessIdentities;
  std::shared_ptr<M2nConnectorLocalPeers> localPeers;
  uint64_t generation = 0, localSequence = 0;
  size_t liveRequests = 0, outstandingExecutions = 0;
  std::vector<M2nRequestState*> pending;
  std::vector<std::unique_ptr<M2nTensorCommunicator>> tensorCommunicators;
  std::unique_ptr<M2nRetiredCommunicators> retirement = std::make_unique<M2nRetiredCommunicators>();
  M2nConnectorPhase phase = M2nConnectorPhase::Bootstrap;
  cudaStream_t stream = nullptr;
  void* scratch = nullptr;
  size_t scratchBytes = 0;
  // CUDA staging only. Send storage grows with this rank's actual manifest;
  // only the leader allocates receive storage, sized to actual gathered bytes.
  // No symmetric registrations or fixed per-peer payload lanes are allocated.
  void* transmit = nullptr;
  size_t transmitBytes = 0;
  void* inbox = nullptr;
  size_t inboxBytes = 0;
  size_t lastSyncRounds = 0;
};

M2nConnectorState* m2nFindConnector(ncclM2nConnector_t);
ncclResult_t m2nConnectorAgree(M2nConnectorState&, ncclResult_t, ncclResult_t*);
ncclResult_t m2nConnectorAllGather(M2nConnectorState&, const void*, void*, size_t);
ncclResult_t m2nConnectorBroadcast(M2nConnectorState&, int, void*, size_t);
ncclResult_t m2nConnectorGather(M2nConnectorState&, const std::vector<unsigned char>&,
                              const std::vector<uint64_t>&,
                              std::vector<std::vector<unsigned char>>*, bool*);
ncclResult_t m2nConnectorSplit(M2nConnectorState&, int, ncclComm_t*);
#endif
