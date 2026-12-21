// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pack_host.h"
#include <memory>
struct HostPackAgOwner;
ncclResult_t hostPackGetPooledGroup(ncclComm_t parent, int device, int rank, int size, const ncclDistTensor_t* dst,
                                    const HostPackPlan& plan, cudaStream_t stream, HostPackAgOwner** out);
ncclResult_t hostPackPooledAllGather(HostPackAgOwner* owner, const void* stripe, void* destination, size_t bytes,
                                     cudaStream_t stream);
// The first call of a layout on `parent` (a cold call) connects everything it uses before
// any parent rank queues data:
//   hostPackPreConnect -> hostPackGetPooledGroup (if the plan uses an AG lane) -> hostPackFinishConnect
// PreConnect agrees on the layout across parent ranks and connects new P2P peers. FinishConnect
// connects the AG lane, then waits (polling) until every parent rank has done the same. On a
// later call of the layout (a hot call) both return at once. All parent ranks must make first
// calls of new layouts in the same order.
struct HostPackColdState;
struct HostPackColdCall {
  HostPackColdCall();
  ~HostPackColdCall(); // after a failed or unfinished cold call, quarantines its scratch
  std::unique_ptr<HostPackColdState> state; // null on a hot call
};
ncclResult_t hostPackPreConnect(ncclComm_t parent,
                                int device,
                                int rank,
                                int size,
                                const ncclDistTensor_t* src,
                                const ncclDistTensor_t* dst,
                                const HostPackPlan& plan,
                                cudaStream_t stream,
                                HostPackColdCall* cold);
ncclResult_t hostPackFinishConnect(HostPackColdCall* cold,
                                   HostPackAgOwner* group,
                                   const ncclDistTensor_t* dst,
                                   const HostPackPlan& plan,
                                   cudaStream_t stream);
void hostPackPoolFinalize();
