// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// CPU TEST STUB ONLY. Never used by the compute build.
#pragma once
#include <cstddef>
#include <vector>
#include "cuda_runtime.h"
struct MockComm {
  int rank;
  int group;
  int size;
};
using ncclComm_t = MockComm*;
enum {
  ncclUint8 = 1
};
int ncclGroupStart();
int ncclGroupEnd();
int ncclSend(const void*, size_t, int, int, ncclComm_t, cudaStream_t);
int ncclRecv(void*, size_t, int, int, ncclComm_t, cudaStream_t);
int ncclAllGather(const void*, void*, size_t, int, ncclComm_t, cudaStream_t);
int ncclBroadcast(const void*, void*, size_t, int, int, ncclComm_t, cudaStream_t);
