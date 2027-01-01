/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../device_primitives.cuh"
#include "nccl_device.h"

namespace nccl_ep {

namespace ll {

// A launch's `hashKey` packs both the GIN comm and the ctx within that comm
// (1-comm N-context design: MAX_LL_GIN_CTX_PER_COMM contexts per devComm).
__device__ __forceinline__ int getCommId(int hashKey) {
    return hashKey / MAX_LL_GIN_CTX_PER_COMM;
}

// An explicit num_qp_per_rank can give the devComm fewer than MAX_LL_GIN_CTX_PER_COMM
// contexts, so ids wrap at the allocated count. Both ends of a signal derive the id from
// the same key, so they agree on the context.
__device__ __forceinline__ int getCtxId(const ncclDevComm* devComm, int hashKey) {
    const int numCtx = min(MAX_LL_GIN_CTX_PER_COMM, max(1, static_cast<int>(devComm->ginContextCount)));
    return hashKey % numCtx;
}

// Sends `bytes` from (window, srcOffset) to (window, dstOffset) on `dstRank`
// via GIN, carrying `signal` (ncclGin_None{} for a plain, unsignalled put).
// Every LL put site uses the same window for both ends and never sets a
// completion counter, so those are fixed here rather than threaded through.
// `ctxId` selects the GIN context within comm 0 (1-comm N-context design).
template <typename SignalT>
__forceinline__ __device__ void ginPut(
    ncclDevComm* devComm,
    int ctxId,
    int dstRank,
    ncclWindow_t window,
    size_t dstOffset,
    size_t srcOffset,
    size_t bytes,
    SignalT signal) {
    ncclGin net(*devComm, ctxId);
    ncclTeam world = ncclTeamWorld(*devComm);
    net.put(
        world,
        dstRank,
        window,
        dstOffset,
        window,
        srcOffset,
        bytes,
        signal,
        ncclGin_None{}, // no counter
        ncclCoopThread());
}

// Applies `signal` on `dstRank` via GIN without moving data.
// `ctxId` selects the GIN context within comm 0 (1-comm N-context design).
// `givenRelease` is the release scope the caller has already established.
template <typename SignalT>
__forceinline__ __device__ void ginSignal(ncclDevComm* devComm, int ctxId, int dstRank, SignalT signal,
                                          cuda::thread_scope givenRelease) {
    ncclGin net(*devComm, ctxId);
    ncclTeam world = ncclTeamWorld(*devComm);
    net.signal(world, dstRank, signal, ncclCoopThread(), ncclGin_None{}, givenRelease);
}

// Waits until all `count` peers reach this rank's step, or until the timeout.
// A faster peer may already be one step ahead: at step N, a peer at N or N+1 is
// in sync. Its extra signal is kept for the next wait.
// Returns the last-read value; `*elapsedCycles` > `timeoutCycles` means timeout.
__forceinline__ __device__ uint64_t waitGinSignal(
    ncclDevComm* devComm,
    int ctxId,
    ncclGinSignal_t signalId,
    uint64_t count,
    uint64_t startTime,
    uint64_t timeoutCycles,
    uint64_t* elapsedCycles) {
    ncclGin net(*devComm, ctxId);
    uint64_t* shadow = net.getSignalShadowPtr(signalId);
    const uint64_t target = *shadow + count;
    uint64_t curValue;
    do {
        curValue = net.readSignal(signalId);
    } while (curValue < target && (*elapsedCycles = clock64() - startTime) <= timeoutCycles);
    // On a timeout, assume the missing signals never come and keep only what arrived.
    *shadow = curValue < target ? curValue : target;
    return curValue;
}

// Monotonic variant of waitGinSignal: the signal is never reset, and its
// shadow holds the value seen by the previous wait. Polls until the signal
// moves past the shadow or `timeoutCycles` has elapsed since `startTime`,
// advances the shadow, and returns the increase (0 on timeout). Every wait
// on a (ctxId, signalId) pair must go through this helper so the shadow
// tracks all consumed increments.
__forceinline__ __device__ uint64_t waitGinSignalAdvance(
    ncclDevComm* devComm,
    int ctxId,
    ncclGinSignal_t signalId,
    uint64_t startTime,
    uint64_t timeoutCycles,
    uint64_t* elapsedCycles) {
    ncclGin net(*devComm, ctxId);
    uint64_t* shadow = net.getSignalShadowPtr(signalId);
    const uint64_t prevValue = *shadow;
    uint64_t curValue;
    do {
        curValue = net.readSignal(signalId);
    } while (curValue <= prevValue && (*elapsedCycles = clock64() - startTime) <= timeoutCycles);
    *shadow = curValue;
    return curValue - prevValue;
}

// RDMA (cross-LSA) peer notify: a 0-byte put carrying a SignalAdd, used by
// the hybrid barrier to signal a peer that isn't reachable over NVLink.
__forceinline__ __device__ void sendGinBarrierSignal(
    int peer,
    ncclWindow_t syncWin,
    size_t peerSlotOffset,
    unsigned barrierSignalBase,
    ncclDevComm* devComm) {
    auto ctxId = getCtxId(devComm, peer);
    ginPut(devComm, ctxId, peer, syncWin, peerSlotOffset, /*srcOffset=*/0, /*bytes=*/0,
           ncclGin_SignalAdd{barrierSignalBase, 1});
}

} // namespace ll

} // namespace nccl_ep
