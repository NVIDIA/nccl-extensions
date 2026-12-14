/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Compact by-value kernel arguments for the PACK RING kernels.
 *
 * ncclReshardParams is about 23 KB, and a by-value kernel argument is
 * copied into the stream's command buffer on every launch. The structs
 * here carry only the fields the PACK kernels read, so each launch stays
 * small. The converters build them from ncclReshardParams (or
 * ncclReshardParamsSplit) and fail if an entry cannot be represented.
 ************************************************************************/

#ifndef NCCL_RESHARD_PACK_ARGS_H_
#define NCCL_RESHARD_PACK_ARGS_H_

#include <cstddef>
#include <cstdint>

#include "nccl.h"

#include "m2n_log.h"
#include "reshard_limits.h"
#include "reshard_split.h"
#include "reshard_types.h"

/* Plan fields a PACK target transfer uses. */
struct ncclReshardPackTargetPlan {
  size_t srcBaseOffset;
  size_t dstBaseOffset;
  size_t totalInnerTransfers;
};

/* Plan fields a PACK source (receive) entry uses. */
struct ncclReshardPackSourcePlan {
  size_t dstBaseOffset;
};

struct ncclReshardPackTarget {
  static constexpr bool isContiguous = true;
  static constexpr size_t windowOffset = 0;
  int dstWorldRank;
  size_t totalBytes;
  ncclReshardPackTargetPlan plan;
};

struct ncclReshardPackSource {
  static constexpr bool isContiguous = true;
  unsigned int signalBase;
  size_t totalBytes;
  ncclReshardPackSourcePlan plan;
};

/* Kernel arguments for reshardKernelUserWindow. */
struct ncclReshardPackArgs {
  static constexpr size_t myWindowOffset = 0;
  static constexpr size_t ringNextWindowOffset = 0;
  static constexpr const size_t* localFollowerWindowOffsets = nullptr;

  ncclWindow_t window;
  bool isSource;
  bool isDest;
  bool isRingLast;
  int numSources;
  int numTargets;
  int numLocalFollowers;
  int totalCtas;
  int ringNextWorldRank;
  unsigned int mySignalBase;
  ncclReshardPackSource sources[MAX_SOURCES];
  ncclReshardPackTarget targets[MAX_TARGETS];
  int localFollowerWorldRanks[MAX_LOCAL_FOLLOWERS];
};

/* Kernel arguments for reshardKernelUserWindowSplit. */
struct ncclReshardPackSplitArgs {
  static constexpr size_t myWindowOffset = 0;
  static constexpr size_t ringNextWindowOffset = 0;
  static constexpr const size_t* localFollowerWindowOffsets = nullptr;

  ncclWindow_t windowA;
  ncclWindow_t windowB;
  size_t windowCapacityBytes;
  bool isSource;
  bool isDest;
  bool destRecvViaCommA;
  bool isRingLast;
  int numSources;
  int numTargets;
  int numLocalFollowers;
  int totalCtas;
  int myRankInA;
  int myRankInB;
  int ringNextRankB;
  int slotIdx;
  int ctxPerSlotB;
  int signalsPerSlotB;
  int kernelTrace;
  ncclReshardPackSource sources[MAX_SOURCES];
  unsigned int sourceSignalBaseB[MAX_SOURCES];
  ncclReshardPackTarget targets[MAX_TARGETS];
  int localFollowerRanksB[MAX_LOCAL_FOLLOWERS];
};

/* Tripwire, not a derived budget: it sits just above the current struct sizes
 * (about 4.6 KB) and far below the 23 KB ncclReshardParams. If a capacity grows
 * past it, revisit the command-buffer budget before raising it. */
static constexpr size_t kPackArgsMaxBytes = 5 * 1024;
static_assert(sizeof(ncclReshardPackArgs) <= kPackArgsMaxBytes,
              "compact PACK kernel arguments must stay small");
static_assert(sizeof(ncclReshardPackSplitArgs) <= kPackArgsMaxBytes,
              "compact split PACK kernel arguments must stay small");

/* Shared checks: an entry is representable when the kernel would read the
 * same values from the compact struct (contiguous, zero window offsets). */
inline bool reshardPackSourcesRepresentable(const ncclReshardSourceInfo* sources, int numSources) {
  for (int i = 0; i < numSources; i++) {
    if (!sources[i].isContiguous) return false;
  }
  return true;
}

inline bool reshardPackTargetsRepresentable(const ncclReshardTargetInfo* targets, int numTargets) {
  for (int i = 0; i < numTargets; i++) {
    if (!targets[i].isContiguous || targets[i].windowOffset != 0) return false;
  }
  return true;
}

inline bool reshardPackFollowerOffsetsZero(const size_t* offsets, int numFollowers) {
  for (int i = 0; i < numFollowers; i++) {
    if (offsets[i] != 0) return false;
  }
  return true;
}

inline void reshardPackCopySources(const ncclReshardSourceInfo* in, int n, ncclReshardPackSource* out) {
  for (int i = 0; i < n; i++) {
    out[i].signalBase = in[i].signalBase;
    out[i].totalBytes = in[i].totalBytes;
    out[i].plan.dstBaseOffset = in[i].plan.dstBaseOffset;
  }
}

inline void reshardPackCopyTargets(const ncclReshardTargetInfo* in, int n, ncclReshardPackTarget* out) {
  for (int i = 0; i < n; i++) {
    out[i].dstWorldRank = in[i].dstWorldRank;
    out[i].totalBytes = in[i].totalBytes;
    out[i].plan.srcBaseOffset = in[i].plan.srcBaseOffset;
    out[i].plan.dstBaseOffset = in[i].plan.dstBaseOffset;
    out[i].plan.totalInnerTransfers = in[i].plan.totalInnerTransfers;
  }
}

/* Builds the compact arguments from the full parameters. Returns false, and
 * the caller fails the launch, when anything the kernel would read is not
 * representable. Only the entries a rank's role reads are
 * copied (targets for a source rank, sources for a destination rank). */
inline bool reshardMakePackArgs(const ncclReshardParams& p, ncclReshardPackArgs* out) {
  if (p.numSources < 0 || p.numSources > MAX_SOURCES || p.numTargets < 0 || p.numTargets > MAX_TARGETS ||
      p.numLocalFollowers < 0 || p.numLocalFollowers > MAX_LOCAL_FOLLOWERS) {
    return false;
  }
  if (p.myWindowOffset != 0 || p.ringNextWindowOffset != 0 ||
      !reshardPackFollowerOffsetsZero(p.localFollowerWindowOffsets, p.numLocalFollowers)) {
    return false;
  }
  if ((p.isSource && !reshardPackTargetsRepresentable(p.targets, p.numTargets)) ||
      (p.isDest && !reshardPackSourcesRepresentable(p.sources, p.numSources))) {
    return false;
  }
  *out = ncclReshardPackArgs{};
  out->window = p.window;
  out->isSource = p.isSource;
  out->isDest = p.isDest;
  out->isRingLast = p.isRingLast;
  out->numSources = p.numSources;
  out->numTargets = p.numTargets;
  out->numLocalFollowers = p.numLocalFollowers;
  out->totalCtas = p.totalCtas;
  out->ringNextWorldRank = p.ringNextWorldRank;
  out->mySignalBase = p.mySignalBase;
  if (p.isSource) reshardPackCopyTargets(p.targets, p.numTargets, out->targets);
  if (p.isDest) reshardPackCopySources(p.sources, p.numSources, out->sources);
  for (int i = 0; i < p.numLocalFollowers; i++) out->localFollowerWorldRanks[i] = p.localFollowerWorldRanks[i];
  return true;
}

inline bool reshardMakePackSplitArgs(const ncclReshardParamsSplit& p, ncclReshardPackSplitArgs* out) {
  if (p.numSources < 0 || p.numSources > MAX_SOURCES || p.numTargets < 0 || p.numTargets > MAX_TARGETS ||
      p.numLocalFollowers < 0 || p.numLocalFollowers > MAX_LOCAL_FOLLOWERS) {
    return false;
  }
  if (p.myWindowOffset != 0 || p.ringNextWindowOffset != 0 ||
      !reshardPackFollowerOffsetsZero(p.localFollowerWindowOffsets, p.numLocalFollowers)) {
    return false;
  }
  if ((p.isSource && !reshardPackTargetsRepresentable(p.targets, p.numTargets)) ||
      (p.isDest && !reshardPackSourcesRepresentable(p.sources, p.numSources))) {
    return false;
  }
  *out = ncclReshardPackSplitArgs{};
  out->windowA = p.windowA;
  out->windowB = p.windowB;
  out->windowCapacityBytes = p.windowCapacityBytes;
  out->isSource = p.isSource;
  out->isDest = p.isDest;
  out->destRecvViaCommA = p.destRecvViaCommA;
  out->isRingLast = p.isRingLast;
  out->numSources = p.numSources;
  out->numTargets = p.numTargets;
  out->numLocalFollowers = p.numLocalFollowers;
  out->totalCtas = p.totalCtas;
  out->myRankInA = p.myRankInA;
  out->myRankInB = p.myRankInB;
  out->ringNextRankB = p.ringNextRankB;
  out->slotIdx = p.slotIdx;
  out->ctxPerSlotB = p.ctxPerSlotB;
  out->signalsPerSlotB = p.signalsPerSlotB;
  out->kernelTrace = p.kernelTrace;
  if (p.isSource) reshardPackCopyTargets(p.targets, p.numTargets, out->targets);
  if (p.isDest) {
    reshardPackCopySources(p.sources, p.numSources, out->sources);
    for (int i = 0; i < p.numSources; i++) out->sourceSignalBaseB[i] = p.sourceSignalBaseB[i];
  }
  for (int i = 0; i < p.numLocalFollowers; i++) out->localFollowerRanksB[i] = p.localFollowerRanksB[i];
  return true;
}

#endif /* NCCL_RESHARD_PACK_ARGS_H_ */
