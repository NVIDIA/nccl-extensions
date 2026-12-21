/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <nccl.h>
#include <nccl_device.h>

namespace nccl_ep::device_api::ll {

struct RecoveryBarrier {
    ncclDevComm* comm;
    ncclWindow_t window;
    int rank;
    int ranks;
    int contexts;
    uint64_t timeout_cycles;
};

ncclResult_t preloadRecoveryKernels();
ncclResult_t drainStoreSources(
    ncclDevComm* comm, int ranks, cudaStream_t stream, ncclComm_t host_comm, uint64_t timeout_ns);
ncclResult_t publishRecovery(const RecoveryBarrier& barrier, size_t offset, uint64_t generation, cudaStream_t stream);
ncclResult_t waitRecovery(const RecoveryBarrier& barrier, size_t offset, uint64_t generation, int* result,
                          cudaStream_t stream);

} // namespace nccl_ep::device_api::ll
