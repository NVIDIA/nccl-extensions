// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pack_host.h"
struct HostPackAgOwner;
ncclResult_t hostPackGetPooledGroup(ncclComm_t parent, int device, int rank, int size, const ncclDistTensor_t* dst,
                                    const HostPackPlan& plan, cudaStream_t stream, HostPackAgOwner** out);
ncclResult_t hostPackPooledAllGather(HostPackAgOwner* owner, const void* stripe, void* destination, size_t bytes,
                                     cudaStream_t stream);
void hostPackPoolFinalize();
