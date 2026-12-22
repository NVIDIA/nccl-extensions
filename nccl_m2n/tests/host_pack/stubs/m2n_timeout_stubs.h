// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// CPU TEST STUB ONLY. Never used by the compute build. The call timeout of a
// process that never sets one: no deadline, never terminal. Include it in one
// translation unit of each test binary.
#pragma once
#include "m2n_checks.h"

ncclResult_t m2nGetRuntimeStatus() {
  return ncclSuccess;
}
bool m2nIsDeadlineActive() {
  return false;
}
bool m2nDeadlinePassed() {
  return false;
}
ncclResult_t m2nCheckDeadline(const char*) {
  return ncclSuccess;
}
