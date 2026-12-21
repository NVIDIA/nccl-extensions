/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <climits>
#include <limits>

#include "device/ll_ep_adapter.cuh"
#include "nccl_ep_device.h"
#include "../geometry.hpp"

namespace nccl_ep {
namespace device_api {
namespace ll {

constexpr unsigned int kStoreMaxWaves = 2;
constexpr size_t kStoreCftCounterStride = 256;
constexpr std::uint16_t kStoreNoExpert = UINT16_MAX;
constexpr int kStoreTmaAlignment = 16;
constexpr int kStoreTmaTileBytes = kThreadsPerWarp * kStoreTmaAlignment;
constexpr std::size_t kStoreTmaBytesPerWarp = 2 * kStoreTmaTileBytes + 2 * sizeof(std::uint64_t);

// General CFT forwards one UINT8 per 32 E4M3 values or one FP32 per 128.
// Both forms stage the same number of scale bytes beside the token.
__host__ __device__ constexpr int generalCftScaleBytes(int hidden) {
    constexpr int kValuesPerByte = 32;
    return hidden > 0 && hidden % (kValuesPerByte * kStoreTmaAlignment) == 0 ? hidden / kValuesPerByte : 0;
}

constexpr int universalStoreRecvUnrolls(int hidden, int element_bytes) {
    namespace smem = nccl_ep::ll::combine_smem;
    const int unrolls = smem::recv_unrolls(hidden, element_bytes);
    if (unrolls > 0 && smem::hidden_int4(hidden, element_bytes) % smem::recv_tile_int4(smem::kMaxRecvUnrolls) == 0) {
        return smem::kMaxRecvUnrolls;
    }
    return unrolls;
}

enum StoreGroupError : int {
    kStoreGroupError = 1,
    kStoreDeviceError = 2, // Terminal copy-engine failure.
};

[[nodiscard]] constexpr bool storeDispatchShapeFits(
    ncclEpLayout_t layout, std::int64_t ranks, std::int64_t attention_ranks, std::int64_t local_experts,
    std::int64_t capacity) {
    constexpr auto max_rows = std::numeric_limits<int>::max();
    if (ranks <= 0 || attention_ranks < 0 || attention_ranks >= ranks || local_experts <= 0 ||
        capacity <= 0 || capacity >= max_rows || ranks > max_rows / capacity ||
        local_experts > kStoreNoExpert / (ranks - attention_ranks)) {
        return false;
    }
    if (layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        return true;
    }
    return layout == NCCL_EP_LAYOUT_EXPERT_MAJOR && attention_ranks == 0 &&
           local_experts <= max_rows / (ranks * capacity);
}

// HierForwardScratch is CUDA-only. Each route has a payload, header and
// ready pointer followed by one count for the entire cooperating group.
__host__ __device__ constexpr std::size_t storeHierForwardBytes(std::size_t topk) {
    return nccl_ep::align(3 * topk * sizeof(void*) + sizeof(int), alignof(void*));
}

struct StoreBufferRequirement {
    std::size_t slots;
    std::size_t bytes_per_slot;
};

struct StoreBufferRegion {
    std::size_t offset_bytes;
    std::size_t size_bytes;
};

struct StoreWorkspaceLayout {
    StoreBufferRegion dispatch_staging;
    StoreBufferRegion dispatch_receive;
    StoreBufferRegion dispatch_flags;
    StoreBufferRegion cft_byte_counters;
    StoreBufferRegion cft_return_counters;
    StoreBufferRegion cft_completion_counters;
    StoreBufferRegion cft_completion_markers;
    StoreBufferRegion return_staging;
    StoreBufferRegion return_receive;
    StoreBufferRegion return_flags;
    StoreBufferRegion read_done;
    StoreBufferRegion total_tokens;
    StoreBufferRegion retirement_flags;
    StoreBufferRegion dispatch_signals;
    StoreBufferRegion return_signals;
    std::size_t bytes_per_wave;
    std::size_t total_bytes;
};

struct StoreWorkspaceShape {
    ncclEpLayout_t layout;
    unsigned int ranks;
    unsigned int attention_ranks;
    unsigned int local_experts;
    unsigned int capacity;
    unsigned int topk;
    bool streaming_return;
    unsigned int recv_tile_tokens = 0;
    bool channel_flags = false;
    bool counted_dispatch = false;
    bool hierarchical_dispatch = false;
    bool counted_combine = false;
    bool record_destinations = false;
};

struct StorePartialRow {
    int source_slot;
    int token;
    int topk;
};

struct StoreRoleState {
    uint64_t generation;
    unsigned int arrived;
};

constexpr size_t kCountedMarkerBytes = sizeof(uint64_t) * 2;

struct StoreLocalLayout {
    StoreBufferRegion expected;
    StoreBufferRegion sent;
    StoreBufferRegion completed;
    StoreBufferRegion destinations;
    StoreBufferRegion source_info;
    StoreBufferRegion ready;
    StoreBufferRegion recv_copied;
    StoreBufferRegion return_rows;
    StoreBufferRegion return_arrived;
    StoreBufferRegion return_ready;
    StoreBufferRegion expert_mask;
    StoreBufferRegion partial_rows;
    StoreBufferRegion recv_tiles;
    StoreBufferRegion used_tiles;
    StoreBufferRegion cft_byte_targets;
    StoreBufferRegion cft_return_targets;
    std::size_t bytes_per_wave;
    std::size_t total_bytes;
};

constexpr std::size_t kStoreWindowAlignment = 128;

namespace detail {

[[nodiscard]] constexpr bool appendStoreRegion(
    StoreBufferRequirement requirement, std::size_t& end, StoreBufferRegion& region) {
    constexpr auto kMaxSize = std::numeric_limits<std::size_t>::max();
    const auto padding = (kStoreWindowAlignment - end % kStoreWindowAlignment) % kStoreWindowAlignment;
    if (padding > kMaxSize - end) {
        return false;
    }
    const auto begin = end + padding;
    if (requirement.slots != 0 && requirement.bytes_per_slot > (kMaxSize - begin) / requirement.slots) {
        return false;
    }
    const auto bytes = requirement.slots * requirement.bytes_per_slot;
    region = {begin, bytes};
    end = begin + bytes;
    return true;
}

// Use the same source prefix as the transport. Counts have a full rank table.
// The caller has already validated the shape with resolveStoreWorkspace.
[[nodiscard]] constexpr bool layoutStoreLocalWorkspace(
    const StoreWorkspaceShape& shape, unsigned int waves, StoreLocalLayout& layout) {
    constexpr auto kMaxSize = std::numeric_limits<std::size_t>::max();
    const auto sources = shape.attention_ranks == 0 ? shape.ranks : shape.attention_ranks;
    const std::size_t source_rows = static_cast<std::size_t>(sources) * shape.capacity;
    const std::size_t row_words = shape.topk + 1;
    if (source_rows > (kMaxSize - shape.ranks) / row_words) {
        return false;
    }
    const bool count_routes = shape.streaming_return && shape.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR;
    const bool rank_major = shape.layout == NCCL_EP_LAYOUT_RANK_MAJOR;
    const bool track_sources = rank_major && (shape.streaming_return || shape.recv_tile_tokens != 0);
    const size_t rank_rows = static_cast<size_t>(shape.ranks) * shape.capacity;
    const size_t block_rows = rank_major ? shape.capacity : rank_rows;
    const size_t blocks = rank_major ? shape.ranks : shape.local_experts;
    const size_t tiles = shape.recv_tile_tokens == 0 ? 0 : 1 + (block_rows - 1) / shape.recv_tile_tokens;
    const size_t experts = static_cast<size_t>(shape.ranks - shape.attention_ranks) * shape.local_experts;
    const size_t mask_words = (experts + 63) / 64;
    StoreLocalLayout resolved{};
    // A receive channel owns its cumulative target for the lifetime of the bank.
    const size_t targets = shape.counted_dispatch ? experts : 0;
    std::size_t end = 0;
    StoreBufferRegion tail{};
    const StoreBufferRequirement ranks{shape.ranks, sizeof(int)};
    if (!appendStoreRegion(ranks, end, resolved.expected) ||
        !appendStoreRegion(ranks, end, resolved.sent) ||
        !appendStoreRegion(ranks, end, resolved.completed) ||
        !appendStoreRegion({shape.hierarchical_dispatch ? 0 : shape.capacity,
                            shape.topk * sizeof(int) * (shape.record_destinations ? 2u : 1u)},
                           end, resolved.destinations) ||
        !appendStoreRegion({shape.ranks + source_rows * row_words, sizeof(int)}, end, resolved.source_info) ||
        !appendStoreRegion(ranks, end, resolved.ready) ||
        !appendStoreRegion({track_sources ? shape.ranks : 0, sizeof(int)}, end, resolved.recv_copied) ||
        !appendStoreRegion({count_routes ? shape.ranks : 0, sizeof(int)}, end, resolved.return_rows) ||
        !appendStoreRegion(ranks, end, resolved.return_arrived) ||
        !appendStoreRegion(ranks, end, resolved.return_ready) ||
        !appendStoreRegion({mask_words, sizeof(uint64_t)}, end, resolved.expert_mask) ||
        !appendStoreRegion({shape.streaming_return ? blocks * block_rows : 0, sizeof(StorePartialRow)},
                           end, resolved.partial_rows) ||
        !appendStoreRegion({blocks * tiles, sizeof(unsigned)}, end, resolved.recv_tiles) ||
        !appendStoreRegion({tiles == 0 ? 0 : blocks, sizeof(unsigned)}, end, resolved.used_tiles) ||
        !appendStoreRegion({targets, sizeof(uint64_t)}, end, resolved.cft_byte_targets) ||
        !appendStoreRegion({shape.counted_combine ? shape.ranks : 0, sizeof(uint64_t)},
                           end, resolved.cft_return_targets) ||
        !appendStoreRegion({0, 0}, end, tail) || end > kMaxSize / waves) {
        return false;
    }
    resolved.bytes_per_wave = end;
    resolved.total_bytes = end * waves;
    layout = resolved;
    return true;
}

} // namespace detail

// Packet strides come from the selected wire formats. Derive slot counts
// from the collective shape rather than accepting estimates from callers.
// GIN uses VA signals in this same symmetric window, separate from the
// host protocol's communicator-indexed signals. Every rank binds the same
// offsets and channel count to a window that is zeroed before first use.
[[nodiscard]] constexpr bool resolveStoreWorkspace(
    const StoreWorkspaceShape& shape, std::size_t dispatch_header_bytes, std::size_t dispatch_packet_bytes,
    std::size_t return_packet_bytes,
    unsigned int waves, unsigned int fabric_channels, StoreWorkspaceLayout& layout, StoreLocalLayout& local) {
    constexpr auto kMaxRows = static_cast<unsigned int>(std::numeric_limits<int>::max());
    const bool rank_major = shape.layout == NCCL_EP_LAYOUT_RANK_MAJOR;
    if (!storeDispatchShapeFits(shape.layout, shape.ranks, shape.attention_ranks, shape.local_experts, shape.capacity) ||
        shape.topk == 0 || shape.topk >= kThreadsPerWarp ||
        (shape.counted_combine && (!shape.counted_dispatch || !rank_major || shape.streaming_return)) ||
        fabric_channels > shape.local_experts || (waves == 0 || waves > kStoreMaxWaves) ||
        dispatch_header_bytes == 0 || dispatch_header_bytes >= dispatch_packet_bytes ||
        dispatch_header_bytes % kStoreTmaAlignment != 0 || dispatch_packet_bytes % kStoreTmaAlignment != 0 ||
        return_packet_bytes == 0 || return_packet_bytes % kStoreTmaAlignment != 0) {
        return false;
    }
    // Expert-major streaming counts route occurrences in signed 32-bit words.
    if (!rank_major && shape.streaming_return && shape.capacity > kMaxRows / shape.topk) {
        return false;
    }
    const std::size_t rank_rows = static_cast<std::size_t>(shape.ranks) * shape.capacity;
    const unsigned int sources = shape.attention_ranks == 0 ? shape.ranks : shape.attention_ranks;
    const std::size_t source_rows = static_cast<std::size_t>(sources) * shape.capacity;
    // Expert-major can stage by route column when that is denser than the output rows.
    const auto columns = shape.topk < shape.local_experts ? shape.topk : shape.local_experts;
    const std::size_t return_rows = rank_major ? source_rows : rank_rows * columns;
    constexpr auto kMaxSize = std::numeric_limits<std::size_t>::max();
    if (shape.capacity > kMaxSize / shape.topk ||
        (fabric_channels != 0 && shape.ranks > kMaxSize / fabric_channels)) {
        return false;
    }
    const std::size_t return_packets = static_cast<std::size_t>(shape.capacity) * shape.topk;
    const std::size_t signal_words = static_cast<std::size_t>(shape.ranks) * fabric_channels;
    // Channel STORE publishes one count and one Return flag per logical expert.
    const std::size_t flag_words = shape.channel_flags ? static_cast<std::size_t>(shape.ranks) * shape.local_experts
                                                       : shape.ranks;
    const auto dispatch_stage_bytes = fabric_channels == 0 ? dispatch_header_bytes : dispatch_packet_bytes;
    StoreWorkspaceLayout resolved{};
    std::size_t end = 0;
    StoreBufferRegion tail{};
    using detail::appendStoreRegion;
    // Hierarchical delivery has its own paired payload, tag and signal banks.
    const auto dispatch_rows = shape.hierarchical_dispatch ? 0 : source_rows;
    if (!appendStoreRegion({shape.hierarchical_dispatch ? 0 : shape.capacity, dispatch_stage_bytes},
                           end, resolved.dispatch_staging) ||
        !appendStoreRegion({dispatch_rows, dispatch_packet_bytes}, end, resolved.dispatch_receive) ||
        !appendStoreRegion({shape.hierarchical_dispatch ? 0 : flag_words, sizeof(int)}, end, resolved.dispatch_flags) ||
        !appendStoreRegion({fabric_channels == 0 ? 0 : return_rows, return_packet_bytes}, end, resolved.return_staging) ||
        !appendStoreRegion({return_packets, return_packet_bytes}, end, resolved.return_receive) ||
        !appendStoreRegion({shape.counted_combine ? 0 : flag_words, sizeof(int)}, end, resolved.return_flags) ||
        !appendStoreRegion({shape.record_destinations ? shape.ranks : 0, sizeof(int)}, end, resolved.read_done) ||
        !appendStoreRegion({shape.record_destinations ? shape.ranks : 0, sizeof(int)}, end, resolved.total_tokens) ||
        !appendStoreRegion({shape.ranks, sizeof(std::uint64_t)}, end, resolved.retirement_flags) ||
        !appendStoreRegion({shape.hierarchical_dispatch ? 0 : signal_words, sizeof(std::uint64_t)},
                           end, resolved.dispatch_signals) ||
        !appendStoreRegion({signal_words, sizeof(std::uint64_t)}, end, resolved.return_signals) ||
        !appendStoreRegion({0, 0}, end, tail)) {
        return false;
    }
    if (shape.counted_dispatch) {
        const auto pad = (kStoreCftCounterStride - end % kStoreCftCounterStride) % kStoreCftCounterStride;
        if (pad > kMaxSize - end) {
            return false;
        }
        end += pad;
        // Keep arrivals and reader acknowledgments disjoint. Pad the last
        // region so every bank's hardware counters have the same alignment.
        const size_t peers = shape.counted_combine ? shape.ranks : 0;
        constexpr size_t per_line = kStoreCftCounterStride / kCountedMarkerBytes;
        if (!appendStoreRegion({shape.ranks, kStoreCftCounterStride}, end, resolved.cft_byte_counters) ||
            !appendStoreRegion({peers, kStoreCftCounterStride}, end, resolved.cft_return_counters) ||
            !appendStoreRegion({peers, kStoreCftCounterStride}, end, resolved.cft_completion_counters) ||
            !appendStoreRegion({(peers + per_line - 1) / per_line, kStoreCftCounterStride},
                               end, resolved.cft_completion_markers)) {
            return false;
        }
    }
    if (end > kMaxSize / waves) {
        return false;
    }
    resolved.bytes_per_wave = end;
    resolved.total_bytes = end * waves;
    StoreLocalLayout metadata{};
    if (!detail::layoutStoreLocalWorkspace(shape, waves, metadata)) {
        return false;
    }
    layout = resolved;
    local = metadata;
    return true;
}

enum StoreReturnSubmission : unsigned {
    kStoreReturnUnselected = 0,
    kStoreReturnWholeWave,
    kStoreReturnSelectedRows,
};

struct StoreControl {
    uint64_t oldest;
    uint64_t next_role[4];
    int error;
    struct Wave {
        uint64_t active;
        uint64_t partial_return;
        unsigned int partial_received;
        unsigned int return_submission;
        unsigned int milestones;
        bool has_expert_mask;
        StoreRoleState stage[4];
        StoreRoleState role[4];
    } waves[kStoreMaxWaves];
};

struct StoreBinding {
    StoreWorkspaceLayout workspace_layout;
    StoreLocalLayout local_layout;
    ncclWindow_t window;
    uint8_t* workspace;
    uint8_t* local;
    StoreControl* control;
    int gin_contexts;
    unsigned int banks;
    unsigned int combine_warps_per_token;
    bool skip_stale_fill;
};

// Bind the per-handle hierarchy directly in the kernel argument, as for
// Host Dispatch. Offsets are relative to the registered workspace window.
struct StoreHierarchyBinding {
    nccl_ep::ll::HierDispatchResources resources;
    size_t send_offset;
    size_t payload_stride;
    size_t relay_signal_offset;
    size_t return_signal_offset;
    bool round_robin;
    bool ordered_channels;
    // Capped one beyond the largest CTA so a strided worker stays distinguishable.
    uint8_t return_channels;
    uint8_t combine_channels;
    uint32_t rank_reciprocal;
};

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
