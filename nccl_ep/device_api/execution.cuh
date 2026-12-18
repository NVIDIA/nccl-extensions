/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <nccl_device/coop.h>

#include "device/device_primitives.cuh"
#include "geometry.hpp"

namespace nccl_ep {
namespace device_api {

static_assert(kThreadsPerWarp == nccl_ep::kWarpSize, "geometry and execution must use the same warp width");

// Execution binds a body to its calling threads in a one-dimensional CTA.
// All participating threads reach sync(); each subgroup uses its own named
// barrier and supplies the exact number of threads that will arrive. Validate
// membership and subgroup arguments before any participant enters the body.
// Barrier offset zero is reserved for sync().
struct CtaExecution {
    static constexpr bool kPlaced = false;

    __host__ __device__ static constexpr bool barriers_fit(unsigned int count) {
        return count != 0 && count <= kNamedBarrierCount;
    }

    __device__ __forceinline__ bool fits_cta() const {
        return blockDim.y == 1 && blockDim.z == 1 && ctaThreadsValid(blockDim.x);
    }

    __device__ __forceinline__ bool contains_thread() const {
        return fits_cta();
    }

    __device__ __forceinline__ bool subgroup_fits(unsigned int barrier_offset, unsigned int participants) const {
        return fits_cta() && subgroupBarrierFits(barrier_offset, kNamedBarrierCount, participants, threads());
    }

    __device__ __forceinline__ unsigned int threads() const {
        return ncclCoopCta{}.size();
    }

    __device__ __forceinline__ int thread() const {
        return ncclCoopCta{}.thread_rank();
    }

    __device__ __forceinline__ void sync() const {
        ncclCoopCta{}.sync();
    }

    __device__ __forceinline__ bool sync_all(bool success) const {
        return __syncthreads_and(success);
    }

    __device__ __forceinline__ bool subgroup_all(unsigned barrier_offset, unsigned participants, bool success) const {
        return named_barrier_all(barrier_offset, participants, success);
    }

    __device__ __forceinline__ void subgroup_sync(unsigned int barrier_offset, unsigned int participants) const {
        // The caller has already checked subgroup_fits for all participants.
        named_barrier_sync(barrier_offset, participants);
    }
};

template <unsigned int kFirstWarp, unsigned int kWarps, unsigned int kBarrierBase>
struct WarpGroupExecution {
    static_assert(warpRangeFits(kFirstWarp, kWarps, kMaxWarpsPerCta), "invalid warp group range");
    static_assert(namedBarrierRangeFits(kBarrierBase, 1), "invalid warp group barrier base");

    static constexpr bool kPlaced = true;
    static constexpr unsigned int kGroupWarps = kWarps;

    // NCCL Coop reserves barrier 0 for the full CTA and adds one to the span ID.
    __device__ __forceinline__ static ncclCoopWarpSpan coop() {
        return ncclCoopWarpSpan{kFirstWarp, kWarps, kBarrierBase - 1};
    }

    unsigned int barrier_count = 0; // reserved by the placement, including sync()

    __host__ __device__ constexpr bool barriers_fit(unsigned int count) const {
        return count != 0 && count <= barrier_count && namedBarrierRangeFits(kBarrierBase, barrier_count);
    }

    __device__ __forceinline__ bool fits_cta() const {
        return CtaExecution{}.fits_cta() && warpRangeFits(kFirstWarp, kWarps, blockDim.x / kThreadsPerWarp) &&
               barriers_fit(1);
    }

    __device__ __forceinline__ bool contains_thread() const {
        const unsigned int warp = threadIdx.x / kThreadsPerWarp;
        return fits_cta() && warp >= kFirstWarp && warp < kFirstWarp + kWarps;
    }

    __device__ __forceinline__ bool subgroup_fits(unsigned int barrier_offset, unsigned int participants) const {
        return fits_cta() && subgroupBarrierFits(barrier_offset, barrier_count, participants, threads());
    }

    __device__ __forceinline__ unsigned int threads() const {
        return coop().size();
    }

    __device__ __forceinline__ int thread() const {
        return coop().thread_rank();
    }

    __device__ __forceinline__ void sync() const {
        coop().sync();
    }

    __device__ __forceinline__ bool sync_all(bool success) const {
        return named_barrier_all(kBarrierBase, threads(), success);
    }

    __device__ __forceinline__ bool subgroup_all(unsigned barrier_offset, unsigned participants, bool success) const {
        return named_barrier_all(kBarrierBase + barrier_offset, participants, success);
    }

    __device__ __forceinline__ void subgroup_sync(unsigned int barrier_offset, unsigned int participants) const {
        // The caller has already checked subgroup_fits for all participants.
        named_barrier_sync(kBarrierBase + barrier_offset, participants);
    }
};

} // namespace device_api
} // namespace nccl_ep
