/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/* Host-side coverage for the compact PACK kernel arguments in
 * src/reshard_pack_args.h: field mapping, role handling, and the cases that
 * must be rejected, so the launch fails. */

#include <gtest/gtest.h>

#include <cstring>
#include <memory>

#include "reshard_internal.h"
#include "reshard_pack_args.h"

namespace {

template <typename Params>
void fillEntries(Params* p, int numSources, int numTargets, int numFollowers) {
  std::memset(p, 0, sizeof(*p));
  p->isSource = true;
  p->isDest = true;
  p->numSources = numSources;
  p->numTargets = numTargets;
  p->numLocalFollowers = numFollowers;
  p->totalCtas = 7;
  for (int i = 0; i < numSources; i++) {
    p->sources[i].isContiguous = true;
    p->sources[i].signalBase = 100u + i;
    p->sources[i].totalBytes = 1000u + i;
    p->sources[i].plan.dstBaseOffset = 5000u + i;
  }
  for (int i = 0; i < numTargets; i++) {
    p->targets[i].isContiguous = true;
    p->targets[i].windowOffset = 0;
    p->targets[i].dstWorldRank = 40 + i;
    p->targets[i].totalBytes = 2000u + i;
    p->targets[i].plan.srcBaseOffset = 300u + i;
    p->targets[i].plan.dstBaseOffset = 400u + i;
    p->targets[i].plan.totalInnerTransfers = 1;
  }
}

TEST(PackCompactArgsTest, ArgumentsStayWithinBudget) {
  // The full argument is what exhausts the command buffer; the compact one must stay a small fraction.
  EXPECT_LE(sizeof(ncclReshardPackArgs), 5u * 1024);
  EXPECT_LE(sizeof(ncclReshardPackSplitArgs), 5u * 1024);
  EXPECT_GT(sizeof(ncclReshardParams), 4 * sizeof(ncclReshardPackArgs));
  EXPECT_GT(sizeof(ncclReshardParamsSplit), 4 * sizeof(ncclReshardPackSplitArgs));
}

TEST(PackCompactArgsTest, MapsEveryFieldTheKernelReads) {
  auto full = std::make_unique<ncclReshardParams>();
  fillEntries(full.get(), MAX_SOURCES, MAX_TARGETS, MAX_LOCAL_FOLLOWERS);
  full->window = reinterpret_cast<ncclWindow_t>(static_cast<uintptr_t>(0xC0));
  full->ringNextWorldRank = 9;
  full->mySignalBase = 11;
  full->isRingLast = true;
  for (int i = 0; i < MAX_LOCAL_FOLLOWERS; i++) full->localFollowerWorldRanks[i] = 600 + i;

  ncclReshardPackArgs c;
  ASSERT_TRUE(reshardMakePackArgs(*full, &c));
  EXPECT_EQ(c.numSources, MAX_SOURCES);
  EXPECT_EQ(c.numTargets, MAX_TARGETS);
  EXPECT_EQ(c.numLocalFollowers, MAX_LOCAL_FOLLOWERS);
  EXPECT_EQ(c.totalCtas, 7);
  EXPECT_EQ(c.ringNextWorldRank, 9);
  EXPECT_EQ(c.window, full->window);
  EXPECT_EQ(c.mySignalBase, 11u);
  EXPECT_TRUE(c.isSource && c.isDest && c.isRingLast);
  for (int i = 0; i < MAX_SOURCES; i++) {
    EXPECT_EQ(c.sources[i].signalBase, 100u + i);
    EXPECT_EQ(c.sources[i].totalBytes, 1000u + i);
    EXPECT_EQ(c.sources[i].plan.dstBaseOffset, 5000u + i);
  }
  for (int i = 0; i < MAX_TARGETS; i++) {
    EXPECT_EQ(c.targets[i].dstWorldRank, 40 + i);
    EXPECT_EQ(c.targets[i].totalBytes, 2000u + i);
    EXPECT_EQ(c.targets[i].plan.srcBaseOffset, 300u + i);
    EXPECT_EQ(c.targets[i].plan.dstBaseOffset, 400u + i);
    EXPECT_EQ(c.targets[i].plan.totalInnerTransfers, 1u);
  }
  for (int i = 0; i < MAX_LOCAL_FOLLOWERS; i++) EXPECT_EQ(c.localFollowerWorldRanks[i], 600 + i);
}

TEST(PackCompactArgsTest, CopiesOnlyTheEntriesTheRoleReads) {
  auto full = std::make_unique<ncclReshardParams>();
  fillEntries(full.get(), 3, 5, 0);
  full->isSource = false;  // destination only: targets are never read
  ncclReshardPackArgs c;
  ASSERT_TRUE(reshardMakePackArgs(*full, &c));
  EXPECT_EQ(c.sources[2].signalBase, 102u);
  EXPECT_EQ(c.targets[0].totalBytes, 0u);

  fillEntries(full.get(), 3, 5, 0);
  full->isDest = false;  // source only: sources are never read
  ASSERT_TRUE(reshardMakePackArgs(*full, &c));
  EXPECT_EQ(c.targets[4].dstWorldRank, 44);
  EXPECT_EQ(c.sources[0].signalBase, 0u);
}

TEST(PackCompactArgsTest, RejectsWhenAnEntryIsNotRepresentable) {
  auto full = std::make_unique<ncclReshardParams>();
  ncclReshardPackArgs c;

  fillEntries(full.get(), 2, 2, 2);
  ASSERT_TRUE(reshardMakePackArgs(*full, &c));

  fillEntries(full.get(), 2, 2, 2);
  full->targets[1].isContiguous = false;
  EXPECT_FALSE(reshardMakePackArgs(*full, &c));

  fillEntries(full.get(), 2, 2, 2);
  full->targets[0].windowOffset = 8;
  EXPECT_FALSE(reshardMakePackArgs(*full, &c));

  fillEntries(full.get(), 2, 2, 2);
  full->sources[1].isContiguous = false;
  EXPECT_FALSE(reshardMakePackArgs(*full, &c));

  fillEntries(full.get(), 2, 2, 2);
  full->myWindowOffset = 16;
  EXPECT_FALSE(reshardMakePackArgs(*full, &c));

  fillEntries(full.get(), 2, 2, 2);
  full->ringNextWindowOffset = 16;
  EXPECT_FALSE(reshardMakePackArgs(*full, &c));

  fillEntries(full.get(), 2, 2, 2);
  full->localFollowerWindowOffsets[1] = 32;
  EXPECT_FALSE(reshardMakePackArgs(*full, &c));

  fillEntries(full.get(), 2, 2, 2);
  full->numTargets = MAX_TARGETS + 1;
  EXPECT_FALSE(reshardMakePackArgs(*full, &c));
}

TEST(PackCompactArgsTest, IgnoresUnreadEntriesWhenChecking) {
  auto full = std::make_unique<ncclReshardParams>();
  ncclReshardPackArgs c;
  fillEntries(full.get(), 2, 2, 0);
  full->isSource = false;
  full->targets[0].isContiguous = false;  // never read on a destination-only rank
  EXPECT_TRUE(reshardMakePackArgs(*full, &c));
}

TEST(PackCompactArgsTest, SplitMapsFieldsAndRejects) {
  auto full = std::make_unique<ncclReshardParamsSplit>();
  fillEntries(full.get(), 4, 6, 3);
  full->myRankInA = 2;
  full->myRankInB = 5;
  full->destRecvViaCommA = true;
  full->ringNextRankB = 8;
  full->slotIdx = 1;
  full->ctxPerSlotB = 4;
  full->signalsPerSlotB = 64;
  full->kernelTrace = 1;
  full->windowCapacityBytes = 1 << 20;
  full->windowA = reinterpret_cast<ncclWindow_t>(static_cast<uintptr_t>(0xA0));
  full->windowB = reinterpret_cast<ncclWindow_t>(static_cast<uintptr_t>(0xB0));
  for (int i = 0; i < 4; i++) full->sourceSignalBaseB[i] = 900u + i;
  for (int i = 0; i < 3; i++) full->localFollowerRanksB[i] = 70 + i;

  ncclReshardPackSplitArgs c;
  ASSERT_TRUE(reshardMakePackSplitArgs(*full, &c));
  EXPECT_EQ(c.myRankInA, 2);
  EXPECT_EQ(c.myRankInB, 5);
  EXPECT_TRUE(c.destRecvViaCommA);
  EXPECT_EQ(c.ringNextRankB, 8);
  EXPECT_EQ(c.slotIdx, 1);
  EXPECT_EQ(c.ctxPerSlotB, 4);
  EXPECT_EQ(c.signalsPerSlotB, 64);
  EXPECT_EQ(c.kernelTrace, 1);
  EXPECT_EQ(c.windowCapacityBytes, static_cast<size_t>(1) << 20);
  EXPECT_EQ(c.windowA, full->windowA);
  EXPECT_EQ(c.windowB, full->windowB);
  for (int i = 0; i < 4; i++) {
    EXPECT_EQ(c.sources[i].signalBase, 100u + i);
    EXPECT_EQ(c.sourceSignalBaseB[i], 900u + i);
  }
  for (int i = 0; i < 6; i++) EXPECT_EQ(c.targets[i].dstWorldRank, 40 + i);
  for (int i = 0; i < 3; i++) EXPECT_EQ(c.localFollowerRanksB[i], 70 + i);

  full->localFollowerWindowOffsets[0] = 8;
  EXPECT_FALSE(reshardMakePackSplitArgs(*full, &c));
}

}  // namespace
