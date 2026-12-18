/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "nccl_ep_device.h"

#if defined(__CUDACC__) || defined(__CUDA__)
#define NCCL_EP_GEOMETRY_HD __host__ __device__
#else
#define NCCL_EP_GEOMETRY_HD
#endif

namespace nccl_ep {
namespace device_api {

constexpr unsigned int kThreadsPerWarp = 32;
constexpr unsigned int kMaxThreadsPerCta = 1024;
constexpr unsigned int kMaxWarpsPerCta = kMaxThreadsPerCta / kThreadsPerWarp;
constexpr unsigned int kNamedBarrierCount = 16;
NCCL_EP_GEOMETRY_HD constexpr bool ctaThreadsValid(unsigned int threads) {
    return threads != 0 && threads <= kMaxThreadsPerCta && threads % kThreadsPerWarp == 0;
}

// Whole-CTA execution preserves its planned group size. Placed calls can
// use a smaller divisor, including a single warp.
NCCL_EP_GEOMETRY_HD constexpr unsigned int resolveReductionGroupWarps(
    unsigned int planned, unsigned int participating, bool placed) {
    if (planned == 0 || planned > kMaxWarpsPerCta || participating == 0 || participating > kMaxWarpsPerCta) {
        return 0;
    }
    if (!placed) {
        return participating % planned == 0 ? planned : 0;
    }
    unsigned int group = planned < participating ? planned : participating;
    while (participating % group != 0) {
        --group;
    }
    return group;
}

NCCL_EP_GEOMETRY_HD constexpr bool warpRangeFits(
    unsigned int first_warp, unsigned int num_warps, unsigned int cta_warps) {
    return cta_warps <= kMaxWarpsPerCta && first_warp < cta_warps && num_warps != 0 &&
           num_warps <= cta_warps - first_warp;
}

// Barrier zero is reserved for whole-CTA synchronization.
NCCL_EP_GEOMETRY_HD constexpr bool namedBarrierRangeFits(unsigned int first, unsigned int count) {
    return first != 0 && first < kNamedBarrierCount && count != 0 && count <= kNamedBarrierCount - first;
}

NCCL_EP_GEOMETRY_HD constexpr bool subgroupBarrierFits(
    unsigned int offset, unsigned int barrier_count, unsigned int participants, unsigned int group_threads) {
    return offset != 0 && offset < barrier_count && barrier_count <= kNamedBarrierCount &&
           ctaThreadsValid(group_threads) && ctaThreadsValid(participants) && participants <= group_threads;
}

NCCL_EP_GEOMETRY_HD constexpr bool expertGroupsFit(
    unsigned int warps, unsigned int groups, unsigned int min_warps_per_group, unsigned int min_total_warps) {
    return groups != 0 && warps != 0 && warps <= kMaxWarpsPerCta && warps >= min_total_warps &&
           warps % groups == 0 && warps / groups >= min_warps_per_group;
}

struct SharedMemoryWindow {
    std::size_t offset_bytes; // offset from the CTA's dynamic shared-memory base
    std::size_t size_bytes;
};

enum class SharedMemoryWindowStatus {
    kSuccess,
    kInvalidWarpRange,
    kInvalidAlignment,
    kInvalidStride,
    kInsufficientCapacity,
    kOverlapsNextGroup,
};

// The CTA base must meet the required alignment. Groups sharing a CTA use the
// same stride. Only the last group may extend past its strides.
// Leave window unchanged on error.
[[nodiscard]] NCCL_EP_GEOMETRY_HD constexpr SharedMemoryWindowStatus resolveSharedMemoryWindow(
    unsigned int first_warp, unsigned int num_warps, unsigned int cta_warps,
    std::size_t stride_bytes, std::size_t alignment_bytes, std::size_t staging_bytes, std::size_t capacity_bytes,
    SharedMemoryWindow& window) {
    if (!warpRangeFits(first_warp, num_warps, cta_warps)) {
        return SharedMemoryWindowStatus::kInvalidWarpRange;
    }
    if (staging_bytes == 0) {
        window = {0, 0};
        return SharedMemoryWindowStatus::kSuccess;
    }
    if (alignment_bytes == 0 || (alignment_bytes & (alignment_bytes - 1)) != 0) {
        return SharedMemoryWindowStatus::kInvalidAlignment;
    }
    if (stride_bytes == 0 || stride_bytes % alignment_bytes != 0) {
        return SharedMemoryWindowStatus::kInvalidStride;
    }
    if (first_warp > capacity_bytes / stride_bytes) {
        return SharedMemoryWindowStatus::kInsufficientCapacity;
    }
    const std::size_t offset = first_warp * stride_bytes;
    if (staging_bytes > capacity_bytes - offset) {
        return SharedMemoryWindowStatus::kInsufficientCapacity;
    }
    // Compare via division so num_warps * stride_bytes cannot overflow.
    if (first_warp + num_warps != cta_warps && (staging_bytes - 1) / stride_bytes >= num_warps) {
        return SharedMemoryWindowStatus::kOverlapsNextGroup;
    }
    window = {offset, staging_bytes};
    return SharedMemoryWindowStatus::kSuccess;
}

struct MemoryExtent {
    std::uintptr_t base;
    std::size_t bytes;
};

struct SharedMemoryGroups {
    unsigned int warps;
    unsigned int limit;
    std::size_t bytes;
};

struct OperationGeometry {
    unsigned int placed_barriers;
    unsigned int cta_warp_multiple;
    std::size_t shared_bytes_per_warp;
    std::size_t fixed_shared_bytes;
    SharedMemoryGroups groups{};
    bool variable_cta_width = false;
};

struct DeviceGeometry {
    unsigned int threads_per_cta;
    std::size_t max_shared_memory_bytes;
    std::size_t shared_stride_per_warp;
    std::size_t shared_alignment;
    OperationGeometry operations[NCCL_EP_DEV_RELEASE + 1];
};

// The selected family specifies the requirements. Capacity includes the
// placed group's offset from the start of the CTA's dynamic shared memory.
[[nodiscard]] constexpr bool resolveDeviceGeometry(
    const DeviceGeometry& plan, ncclEpDevOperation_t operation, ncclEpDevWarpGroupConfig_t& config) {
    if (static_cast<unsigned int>(operation) > NCCL_EP_DEV_RELEASE || !ctaThreadsValid(plan.threads_per_cta)) {
        return false;
    }
    const auto& requirements = plan.operations[operation];
    auto resolved = config;
    if (resolved.first_warp == 0 && resolved.num_warps == 0 && resolved.barrier_base == 0 &&
        resolved.threads_per_cta == 0 && resolved.barrier_count == 0) {
        resolved.threads_per_cta = plan.threads_per_cta;
        resolved.num_warps = plan.threads_per_cta / kThreadsPerWarp;
    }
    if (!ctaThreadsValid(resolved.threads_per_cta)) {
        return false;
    }
    const auto cta_warps = resolved.threads_per_cta / kThreadsPerWarp;
    if (!warpRangeFits(resolved.first_warp, resolved.num_warps, cta_warps)) {
        return false;
    }
    if (resolved.barrier_base == 0) {
        if (resolved.first_warp != 0 || resolved.num_warps != cta_warps ||
            (!requirements.variable_cta_width && resolved.threads_per_cta != plan.threads_per_cta) ||
            resolved.barrier_count != 0 ||
            requirements.cta_warp_multiple == 0 || cta_warps % requirements.cta_warp_multiple != 0) {
            return false;
        }
    } else {
        if (resolved.barrier_count == 0) {
            resolved.barrier_count = requirements.placed_barriers;
        }
        if (requirements.placed_barriers == 0 || resolved.barrier_count < requirements.placed_barriers ||
            !namedBarrierRangeFits(resolved.barrier_base, resolved.barrier_count)) {
            return false;
        }
    }

    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    if (requirements.shared_bytes_per_warp > (max_size - requirements.fixed_shared_bytes) / resolved.num_warps) {
        return false;
    }
    auto staging = resolved.num_warps * requirements.shared_bytes_per_warp + requirements.fixed_shared_bytes;
    if (requirements.groups.warps != 0) {
        const unsigned fitting = resolved.num_warps / requirements.groups.warps;
        const unsigned groups = fitting < requirements.groups.limit ? fitting : requirements.groups.limit;
        // A smaller placement uses the ordinary per-warp reduction scratch.
        if (groups != 0 && requirements.groups.bytes > max_size / groups) {
            return false;
        }
        const auto group_bytes = groups * requirements.groups.bytes;
        if (group_bytes > staging) {
            staging = group_bytes;
        }
    }
    SharedMemoryWindow window{};
    if (resolveSharedMemoryWindow(resolved.first_warp, resolved.num_warps, cta_warps, plan.shared_stride_per_warp,
                                  plan.shared_alignment, staging, plan.max_shared_memory_bytes, window) !=
        SharedMemoryWindowStatus::kSuccess) {
        return false;
    }
    const auto required = window.offset_bytes + window.size_bytes;
    if (resolved.shared_memory_bytes == 0) {
        resolved.shared_memory_bytes = required;
    }
    if (resolved.shared_memory_bytes < required || resolved.shared_memory_bytes > plan.max_shared_memory_bytes) {
        return false;
    }
    config = resolved;
    return true;
}

[[nodiscard]] constexpr bool memoryExtentsDisjoint(MemoryExtent a, MemoryExtent b) {
    if (a.bytes > UINTPTR_MAX - a.base || b.bytes > UINTPTR_MAX - b.base) {
        return false;
    }
    return a.bytes == 0 || b.bytes == 0 || a.base + a.bytes <= b.base || b.base + b.bytes <= a.base;
}

} // namespace device_api
} // namespace nccl_ep

#undef NCCL_EP_GEOMETRY_HD
