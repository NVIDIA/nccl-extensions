/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include <chrono>
#include <thread>
#include <cuda/atomic>
#include <cuda_runtime.h>

#include "recovery.hpp"

namespace nccl_ep::device_api::ll {
namespace {

constexpr unsigned kRecoveryThreads = 128;

// A local drain protects private source storage when no next exchange
// will acquire the peers' completion. Each (context, peer) owns a queue,
// as in the NCCL all-context GIN fence. Incoming data was already acquired
// by Recv and Combine, so no remote barrier or new peer signal is needed.
__global__ void drainStoreSourcesKernel(ncclDevComm* comm) {
    const auto world = ncclTeamWorld(*comm);
    for (unsigned ctx = threadIdx.x; ctx < comm->ginContextCount; ctx += blockDim.x) {
        ncclGin net(*comm, ctx);
        ncclGinRequest_t request;
        net.flushAsync(world, blockIdx.x, &request);
        net.wait(request);
    }
}

__global__ void publishRecoveryKernel(RecoveryBarrier b, size_t offset, uint64_t generation) {
    const int peer = blockIdx.x;
    if (b.contexts == 0) {
        if (peer != b.rank && threadIdx.x == 0) {
            auto* target = static_cast<uint64_t*>(ncclGetPeerPointer(b.window, offset, peer));
            cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ack(target[b.rank]);
            ack.store(generation, cuda::memory_order_release);
        }
        return;
    }
    // A fence on one GIN context cannot order puts posted on another.
    const auto world = ncclTeamWorld(*b.comm);
    for (int ctx = threadIdx.x; ctx < b.contexts; ctx += blockDim.x) {
        ncclGin net(*b.comm, ctx);
        const size_t index = static_cast<size_t>(ctx) * b.ranks + b.rank;
        net.signal(world, peer, ncclGin_StrongVASignalInc{b.window, offset + index * sizeof(uint64_t)});
    }
}

__global__ void waitRecoveryKernel(RecoveryBarrier b, size_t offset, uint64_t generation, int* result) {
    const int peer = blockIdx.x;
    const uint64_t start = clock64();
    if (b.contexts == 0) {
        if (peer != b.rank && threadIdx.x == 0) {
            auto* local = static_cast<uint64_t*>(ncclGetLocalPointer(b.window, offset));
            cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ack(local[peer]);
            while (ack.load(cuda::memory_order_acquire) < generation) {
                if (clock64() - start >= b.timeout_cycles) {
                    atomicExch(result, static_cast<int>(ncclInProgress));
                    break;
                }
            }
        }
        return;
    }
    for (int ctx = threadIdx.x; ctx < b.contexts; ctx += blockDim.x) {
        ncclGin net(*b.comm, ctx);
        const size_t index = static_cast<size_t>(ctx) * b.ranks + peer;
        while (net.readSignal(b.window, offset + index * sizeof(uint64_t)) < generation) {
            if (clock64() - start >= b.timeout_cycles) {
                atomicExch(result, static_cast<int>(ncclInProgress));
                return;
            }
        }
    }
}

} // namespace

ncclResult_t preloadRecoveryKernels() {
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, publishRecoveryKernel) != cudaSuccess ||
        cudaFuncGetAttributes(&attributes, waitRecoveryKernel) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    return ncclSuccess;
}

ncclResult_t drainStoreSources(
    ncclDevComm* comm, int ranks, cudaStream_t stream, ncclComm_t host_comm, uint64_t timeout_ns) {
    drainStoreSourcesKernel<<<ranks, kRecoveryThreads, 0, stream>>>(comm);
    if (cudaGetLastError() != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    // GIN wait observes communicator abort but has no timeout of its own.
    // Keep the window registered if an outgoing queue stops progressing.
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    while (true) {
        const auto status = cudaStreamQuery(stream);
        if (status != cudaSuccess && status != cudaErrorNotReady) {
            return ncclUnhandledCudaError;
        }
        ncclResult_t async_error = ncclSuccess;
        const auto query = ncclCommGetAsyncError(host_comm, &async_error);
        if (query != ncclSuccess) {
            return query;
        }
        if (async_error != ncclSuccess && async_error != ncclInProgress) {
            return async_error;
        }
        if (status == cudaSuccess && async_error == ncclSuccess) {
            return ncclSuccess;
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
        if (static_cast<uint64_t>(elapsed.count()) >= timeout_ns) {
            return ncclTimeout;
        }
        std::this_thread::yield();
    }
}

ncclResult_t publishRecovery(const RecoveryBarrier& barrier, size_t offset, uint64_t generation, cudaStream_t stream) {
    publishRecoveryKernel<<<barrier.ranks, kRecoveryThreads, 0, stream>>>(barrier, offset, generation);
    return cudaGetLastError() == cudaSuccess ? ncclSuccess : ncclUnhandledCudaError;
}

ncclResult_t waitRecovery(const RecoveryBarrier& barrier, size_t offset, uint64_t generation, int* result,
                          cudaStream_t stream) {
    if (cudaMemsetAsync(result, 0, sizeof(*result), stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    waitRecoveryKernel<<<barrier.ranks, kRecoveryThreads, 0, stream>>>(barrier, offset, generation, result);
    if (cudaGetLastError() != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    int status = ncclSuccess;
    if (cudaMemcpyAsync(&status, result, sizeof(status), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return ncclUnhandledCudaError;
    }
    return static_cast<ncclResult_t>(status);
}

} // namespace nccl_ep::device_api::ll
