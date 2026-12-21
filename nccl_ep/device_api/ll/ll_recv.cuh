/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "nccl_ep_device.h"
#include "ll_compact.cuh"
#include "ll_wave.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

struct StoreReceiveOutput {
    uint8_t* data;
    uint8_t* scales;
    ncclEpDevRecvRef_t* references;
    ncclEpDevRecvSource_t* sources;
    int* expert_counts;
    int* rank_counts;
    int32_t* experts;
    void* weights;
    ncclEpExpertIdKind_t expert_id_kind;
    bool skip_stale_fill;
    uint64_t* expert_mask = nullptr;
    bool fill_rank_tail = false;
    unsigned* self_milestones = nullptr;
};

// Complete this once per wave before Recv allocates or publishes rows.
template <ncclEpLayout_t kLayout>
__device__ __forceinline__ void clearStoreReceiveOutput(
    const StoreDispatchTransport& transport, const StoreReceiveOutput& output, int topk, size_t worker,
    size_t workers) {
    if (transport.rank < transport.attention_ranks) {
        return;
    }
    if (output.expert_mask != nullptr) {
        for (size_t i = worker; i < static_cast<size_t>(bit_words(transport.local_experts)); i += workers) {
            output.expert_mask[i] = 0;
        }
    }
    if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
        for (size_t i = worker; i < static_cast<size_t>(transport.local_experts); i += workers) {
            output.expert_counts[i] = 0;
        }
    } else {
        if (output.skip_stale_fill) {
            return;
        }
        const size_t entries_per_source = static_cast<size_t>(transport.capacity) * topk;
        const size_t first = output.fill_rank_tail ? transport.sources() * entries_per_source : 0;
        const size_t entries = transport.ranks * entries_per_source;
        for (size_t i = first + worker; i < entries; i += workers) {
            output.experts[i] = -1;
        }
    }
}

// TMA and LSA CFT clear unwritten IDs in the helper warps. Mirror
// preprocessRoutingCftLsa's no-allocate stores only on the CFT path.
template <bool kCft>
__device__ __forceinline__ void clearLsaReceiveIds(
    const StoreReceiveOutput& output, int ranks, int capacity, int topk, StoreDispatchShare share,
    int thread, int threads) {
    const size_t first = static_cast<size_t>(share.index) * threads + thread;
    const size_t stride = static_cast<size_t>(share.count) * threads;
    const size_t entries = static_cast<size_t>(ranks) * capacity * topk;
    size_t tail = 0;
    if (reinterpret_cast<uintptr_t>(output.experts) % alignof(int4) == 0) {
        auto* rows = reinterpret_cast<int4*>(output.experts);
        for (size_t i = first; i < entries / 4; i += stride) {
            const int4 empty = make_int4(-1, -1, -1, -1);
            if constexpr (kCft) {
                st_na_global(rows + i, empty);
            } else {
                rows[i] = empty;
            }
        }
        tail = entries / 4 * 4;
    }
    for (size_t i = tail + first; i < entries; i += stride) {
        if constexpr (kCft) {
            st_na_global(output.experts + i, -1);
        } else {
            output.experts[i] = -1;
        }
    }
}

__device__ __forceinline__ void markStoreReceivedExpert(uint64_t* mask, int expert) {
    if (mask != nullptr) {
        atomicOr(reinterpret_cast<unsigned long long*>(mask + bit_word(expert)), 1ull << (expert & 63));
    }
}

// Only reset signals after every active context has completed. A retry
// must still see channel zero's count and any already-completed channels.
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus tryReadStoreFabricCount(
    const StoreDispatchTransport& transport, int source, int& count) {
    if (transport.gin_contexts <= 0) {
        return storeDispatchFail(transport, StoreDispatchStatus::UnsupportedTransport);
    }
    ncclGin count_context(*transport.comm, transport.fabric_context(transport.rank, 0));
    const uint64_t encoded = count_context.readSignal(
        transport.windows[0], transport.fabric_signal_offset(transport.signals_offset, source, 0));
    if (encoded == 0) {
        return StoreDispatchStatus::Pending;
    }
    if (encoded > static_cast<uint64_t>(transport.capacity) + 1) {
        return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
    }
    const int rows = static_cast<int>(encoded - 1);
    const int signals = transport.fabric_signals(rows);
    for (int channel = 1; channel < signals; ++channel) {
        ncclGin net(*transport.comm, transport.fabric_context(transport.rank, channel));
        const uint64_t ready = net.readSignal(
            transport.windows[0], transport.fabric_signal_offset(transport.signals_offset, source, channel));
        if (ready == 0) {
            return StoreDispatchStatus::Pending;
        }
        if (ready != 1) {
            return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
        }
    }
    compiler_fence();
    for (int channel = 0; channel < signals; ++channel) {
        ncclGin net(*transport.comm, transport.fabric_context(transport.rank, channel));
        net.resetSignal(transport.windows[0], transport.fabric_signal_offset(transport.signals_offset, source, channel));
    }
    count = rows;
    return StoreDispatchStatus::Success;
}

// One control thread owns each source. A pending poll leaves it untouched.
template <bool kIndexed>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus tryAcceptStoreSource(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, int source) {
    if (storeDispatchGroupFailed(transport)) {
        return StoreDispatchStatus::GroupFailed;
    }
    const bool active = source < transport.sources() &&
                        !nccl_ep::ll::isRankMasked(transport.rank_mask, source) &&
                        !nccl_ep::ll::isRankMasked(transport.rank_mask, transport.rank);
    const bool local = active && transport.uses_nvlink(source);
    const bool split = local && (transport.cft == nullptr || source == transport.rank ||
                                 transport.direct_output.data_window != ncclWindow_t{});
    int count = 0;
    if (active) {
        if (transport.cft_lsa_workers != 0) {
            // A compact count can precede the local stores. Wait for the
            // local issuers only when accepting this rank's own rows.
            if (source == transport.rank && output.self_milestones != nullptr) {
                cuda::atomic_ref<unsigned, cuda::thread_scope_device> bits(*output.self_milestones);
                if ((bits.load(cuda::memory_order_acquire) & kStoreDispatchSubmitted) == 0) {
                    return StoreDispatchStatus::Pending;
                }
            }
            const auto status = tryLsaCftSource(transport, source, count);
            if (status != StoreDispatchStatus::Success) {
                return status;
            }
        } else if (local) {
            const int encoded = ld_acquire_sys_global(transport.count + source);
            if (encoded == 0) {
                return StoreDispatchStatus::Pending;
            }
            if (encoded < 0 || encoded > transport.capacity + 1) {
                return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
            }
            compiler_fence();
            st_relaxed_sys_global(transport.count + source, 0);
            count = encoded - 1;
            if (transport.cft != nullptr) {
                const auto status = acquireCountedDispatch(transport, source, 0, count, wire.packet_bytes);
                if (status != StoreDispatchStatus::Success) {
                    return status;
                }
            }
        } else {
            const auto status = tryReadStoreFabricCount(transport, source, count);
            if (status != StoreDispatchStatus::Success) {
                return status;
            }
        }
    }

    wave.source_info[source] = count;
    if (output.rank_counts != nullptr) {
        output.rank_counts[source] = count;
    }
    if constexpr (kIndexed) {
        ncclEpDevRecvSource_t view{};
        if (active) {
            const size_t slot = transport.cft == nullptr ? storeSourceSlot(transport, source, transport.rank) : source;
            view.base = transport.receive + slot * wire.source_region_bytes;
            view.stride = split ? wire.packet_bytes - wire.header_bytes : wire.packet_bytes;
            view.offset = split ? wire.split_headers_bytes : wire.header_bytes;
        }
        output.sources[source] = view;
    }
    st_release_sys_global(wave.ready + source, count + 1);
    return StoreDispatchStatus::Success;
}

template <bool kIndexed, ncclEpDispQuant_t kRecipe>
__device__ __forceinline__ void writeStoreReceiveRow(
    const StoreDispatchWire& wire, const StoreReceiveOutput& output, const uint8_t* payload, int source,
    int slot, int row, int lane, bool data_direct, bool scales_direct) {
    if constexpr (kIndexed) {
        if (lane == 0) {
            output.references[row] = {static_cast<uint32_t>(source), static_cast<uint32_t>(slot)};
        }
    } else {
        uint8_t* data = nullptr;
        if (!data_direct) {
            data = output.data + static_cast<size_t>(row) * wire.data_bytes;
        }
        uint8_t* scales = nullptr;
        if constexpr (kRecipe != NCCL_EP_DISP_QUANT_NONE) {
            if (!scales_direct) {
                scales = output.scales + static_cast<size_t>(row) * wire.scale_bytes;
            }
        }
        if (data != nullptr || scales != nullptr) {
            copyStoreReceivePayload<kRecipe>(wire, payload, data, scales, lane);
        }
    }
}

template <int kTopK, typename Weight>
__device__ __forceinline__ int writeStoreRankMetadata(
    const nccl_ep::ll::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>* header, const StoreReceiveOutput& output,
    int first_expert, int local_experts, int row, int* source_info, int lane) {
    int expert = -1;
    float weight = 0;
    if (lane < kTopK) {
        expert = ld_na_relaxed(&header->rtr[lane].expert_id);
        weight = ld_volatile_global(&header->rtr[lane].topk_weight);
    }
    const int local = expert - first_expert;
    const bool valid = lane < kTopK && local >= 0 && local < local_experts;
    const unsigned matches = __ballot_sync(kStoreWarpMask, valid);
    if (matches == 0) {
        return -1;
    }
    const int first_route = __ffs(matches) - 1;
    if (lane < kTopK) {
        const size_t offset = static_cast<size_t>(row) * kTopK + lane;
        const int id = output.expert_id_kind == NCCL_EP_EXPERT_ID_GLOBAL ? expert : local;
        output.experts[offset] = valid ? id : -1;
        static_cast<Weight*>(output.weights)[offset] = static_cast<Weight>(weight);
        if (valid) {
            markStoreReceivedExpert(output.expert_mask, local);
        }
    }
    if (lane == 0) {
        source_info[1] = row;
        if constexpr (kTopK > 1) {
            source_info[2] = first_route;
        }
        for (int k = 3; k <= kTopK; ++k) {
            source_info[k] = -1;
        }
    }
    return first_route;
}

// Progress implementations publish a completed row or channel after their
// participating lanes' stores. Channel numbering is stable within the wave.
template <ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, bool kIndexed, int kTopK, typename Weight,
          typename Progress>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus copyStoreSourceStripe(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, int source, int stripe, int stripes, int lane, int count, Progress& progress) {
    if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR && !kIndexed &&
                  nccl_ep::ll::ll_lsa_cft_inline_counted_shape(kTopK)) {
        if (transport.cft_lsa_workers != 0 &&
            (transport.cft->mixedSources ?
                (ld_relaxed_sys_global(reinterpret_cast<const uint32_t*>(transport.count + source)) &
                 nccl_ep::ll::kLsaCftCountedFlag) != 0 : transport.cft->countedPayload != 0)) {
            return receiveCompactCftRows<Weight, kTopK>(
                transport, wave, wire, output, source, count, stripe, stripes, lane, progress);
        }
    }
    const bool self_placed = transport.cft_lsa_workers != 0 && source == transport.rank;
    const bool split = count != 0 && (transport.cft == nullptr ? transport.uses_nvlink(source) :
        source == transport.rank || transport.direct_output.data_window != ncclWindow_t{});
    const uint8_t* base = nullptr;
    if (count != 0) {
        const size_t slot = transport.cft == nullptr ? storeSourceSlot(transport, source, transport.rank) : source;
        base = transport.receive + slot * wire.source_region_bytes;
    }
    const int first_expert = (transport.rank - transport.attention_ranks) * transport.local_experts;
    const int rank_rows = transport.ranks * transport.capacity;
    constexpr bool kRankMajor = kLayout == NCCL_EP_LAYOUT_RANK_MAJOR;
    constexpr int kEntriesPerToken = kRankMajor ? 1 : kTopK;
    const bool data_direct = kRankMajor && !kIndexed && split &&
                             (self_placed || transport.direct_output.data_window != ncclWindow_t{});
    const bool scales_direct = kRankMajor && !kIndexed && split &&
                               (self_placed || transport.direct_output.scales_window != ncclWindow_t{});
    const size_t entries = static_cast<size_t>(count) * kEntriesPerToken;
    for (size_t entry = stripe; entry < entries; entry += stripes) {
        const size_t slot = entry / kEntriesPerToken;
        const int topk = static_cast<int>(entry % kEntriesPerToken);
        const auto* header = reinterpret_cast<const nccl_ep::ll::DispatchHdr<kLayout>*>(wire.header(base, slot, split));
        const auto* payload = wire.payload(base, slot, split);
        const int token = ld_volatile_global(&header->token_id);
        if (token < 0 || token >= transport.capacity) {
            return StoreDispatchStatus::InvalidRoute;
        }
        const int rank_row = source * transport.capacity + static_cast<int>(slot);
        auto* source_info = wave.source_info + transport.ranks + static_cast<size_t>(rank_row) * (kTopK + 1);
        // Exactly one warp owns the token ID. Per-row progress receives the
        // token directly, since other expert entries may finish first.
        if (lane == 0 && topk == 0) {
            source_info[0] = token;
        }
        if constexpr (kRankMajor) {
            const int first_route = writeStoreRankMetadata<kTopK, Weight>(
                header, output, first_expert, transport.local_experts, rank_row, source_info, lane);
            if (first_route < 0) {
                return StoreDispatchStatus::InvalidRoute;
            }
            writeStoreReceiveRow<kIndexed, kRecipe>(wire, output, payload, source, slot, rank_row, lane, data_direct,
                                                    scales_direct);
            progress.rowCopied(source, rank_row, lane, source, static_cast<int>(slot), token, first_route);
        } else {
            using RankHeader = nccl_ep::ll::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>;
            const auto* rank_header = reinterpret_cast<const RankHeader*>(header);
            const auto* id = wire.rank_header ? &rank_header->rtr[topk].expert_id : &header->rtr[topk].expert_id;
            const int expert = ld_na_relaxed(id) - first_expert;
            if (expert < 0 || expert >= transport.local_experts) {
                if (lane == 0) {
                    source_info[topk + 1] = -1;
                }
                continue;
            }
            int expert_row = 0;
            if (lane == 0) {
                expert_row = atomicAdd(output.expert_counts + expert, 1);
                markStoreReceivedExpert(output.expert_mask, expert);
            }
            expert_row = __shfl_sync(kStoreWarpMask, expert_row, 0);
            if (expert_row < 0 || expert_row >= rank_rows) {
                return StoreDispatchStatus::RowCapacity;
            }
            const int row = expert * rank_rows + expert_row;
            if (lane == 0) {
                source_info[topk + 1] = row;
            }
            writeStoreReceiveRow<kIndexed, kRecipe>(wire, output, payload, source, slot, row, lane, false, false);
            progress.rowCopied(expert, row, lane, source, static_cast<int>(slot), token, topk);
        }
    }
    if constexpr (kRankMajor) {
        if (output.fill_rank_tail && lane < kTopK) {
            const size_t base_row = static_cast<size_t>(source) * transport.capacity;
            // Continue this warp's stripe beyond the live packets.
            const size_t first_unused = count <= stripe ? stripe :
                stripe + ceil_div(static_cast<size_t>(count - stripe), static_cast<size_t>(stripes)) * stripes;
            for (size_t slot = first_unused; slot < static_cast<size_t>(transport.capacity); slot += stripes) {
                output.experts[(base_row + slot) * kTopK + lane] = -1;
            }
        }
    }
    progress.channelDone(source, stripe, stripes, lane);
    return StoreDispatchStatus::Success;
}

template <ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, bool kIndexed, int kTopK, typename Weight,
          typename Progress>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus copyReadyStoreSourceStripe(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, int source, int stripe, int stripes, int lane, Progress& progress) {
    // Every copying lane acquires the transport observation before reading rows.
    const int count = ld_acquire_sys_global(wave.ready + source) - 1;
    compiler_fence();
    const auto status = copyStoreSourceStripe<kLayout, kRecipe, kIndexed, kTopK, Weight>(
        transport, wave, wire, output, source, stripe, stripes, lane, count, progress);
    if (lane == 0 && status != StoreDispatchStatus::Success) {
        storeDispatchFail(transport, status);
    }
    return status;
}

template <ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, bool kIndexed, int kTopK, typename Weight,
          typename Progress>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus receiveStoreWarp(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, int source, int stripe, int stripes, int lane, Progress& progress) {
    const auto start = clock64();
    int encoded = 0;
    int failed = 0;
    if (lane == 0) {
        do {
            failed = storeDispatchGroupFailed(transport);
            encoded = ld_acquire_sys_global(wave.ready + source);
        } while (failed == 0 && encoded == 0 && clock64() - start < transport.timeout_cycles);
    }
    failed = __shfl_sync(kStoreWarpMask, failed, 0);
    encoded = __shfl_sync(kStoreWarpMask, encoded, 0);
    if (failed != 0) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (encoded == 0) {
        if (lane == 0) {
            storeDispatchFail(transport, StoreDispatchStatus::Timeout);
        }
        return StoreDispatchStatus::Timeout;
    }
    return copyReadyStoreSourceStripe<kLayout, kRecipe, kIndexed, kTopK, Weight>(
        transport, wave, wire, output, source, stripe, stripes, lane, progress);
}

template <ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, bool kIndexed, int kTopK, typename Weight,
          typename Progress, typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus receiveStoreShare(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, StoreDispatchShare share, Progress& progress, Execution execution) {
    if (transport.rank < transport.attention_ranks) {
        return StoreDispatchStatus::Success;
    }
    // Schedule source acceptance before this phase, or on control workers
    // that can run while these warps wait.
    const int warps = execution.threads() / kWarpSize;
    const size_t workers = static_cast<size_t>(share.count) * warps;
    const size_t worker = static_cast<size_t>(share.index) * warps + execution.thread() / kWarpSize;
    const int lane = execution.thread() % kWarpSize;
    const size_t sources = transport.sources();
    const int stripe = static_cast<int>(worker / sources);
    for (size_t source = worker % sources; source < static_cast<size_t>(sources); source += workers) {
        const int stripes = workers <= sources ? 1 : static_cast<int>(1 + (workers - 1 - source) / sources);
        const auto status = receiveStoreWarp<kLayout, kRecipe, kIndexed, kTopK, Weight>(
            transport, wave, wire, output, static_cast<int>(source), stripe, stripes, lane, progress);
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
    }
    return StoreDispatchStatus::Success;
}

// Stripe zero owns the transport signal. When a warp owns multiple sources it
// keeps visiting the pending ones so any ready source can publish its rows.
template <ncclEpDispQuant_t kRecipe, bool kIndexed, int kTopK, typename Weight, typename Progress, typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus receiveReadyStoreSources(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, StoreDispatchShare share, Progress& progress, Execution execution) {
    if (transport.rank < transport.attention_ranks) {
        return StoreDispatchStatus::Success;
    }
    const int warps = execution.threads() / kWarpSize;
    const size_t workers = static_cast<size_t>(share.count) * warps;
    const size_t worker = static_cast<size_t>(share.index) * warps + execution.thread() / kWarpSize;
    const int lane = execution.thread() % kWarpSize;
    const size_t sources = transport.sources();
    const size_t first = worker % sources;
    const int stripe = static_cast<int>(worker / sources);
    const int stripes = workers <= sources ? 1 : static_cast<int>(1 + (workers - 1 - first) / sources);
    size_t remaining = 1 + (sources - 1 - first) / workers;
    const bool multiple_sources = remaining > 1;
    bool revisit = false;
    uint64_t last_progress = lane == 0 ? clock64() : 0;
    while (remaining != 0) {
        const size_t before = remaining;
        for (size_t source = first; source < sources; source += workers) {
            // Only the owning warp can have published ready, and its copy
            // finished before it could revisit the source.
            int accepted = 0;
            if (revisit && lane == 0) {
                accepted = ld_relaxed_gpu_global(reinterpret_cast<const unsigned*>(wave.ready + source));
            }
            if (revisit && __shfl_sync(kStoreWarpMask, accepted, 0) != 0) {
                continue;
            }
            auto status = StoreDispatchStatus::Pending;
            if (lane == 0) {
                if (stripe == 0) {
                    status = tryAcceptStoreSource<kIndexed>(transport, wave, wire, output, source);
                } else if (storeDispatchGroupFailed(transport)) {
                    status = StoreDispatchStatus::GroupFailed;
                } else if (ld_acquire_sys_global(wave.ready + source) != 0) {
                    status = StoreDispatchStatus::Success;
                }
            }
            status = static_cast<StoreDispatchStatus>(__shfl_sync(kStoreWarpMask, static_cast<int>(status), 0));
            if (status == StoreDispatchStatus::Pending) {
                continue;
            }
            if (status != StoreDispatchStatus::Success) {
                return status;
            }
            status = copyReadyStoreSourceStripe<NCCL_EP_LAYOUT_RANK_MAJOR, kRecipe, kIndexed, kTopK, Weight>(
                transport, wave, wire, output, source, stripe, stripes, lane, progress);
            if (status != StoreDispatchStatus::Success) {
                return status;
            }
            --remaining;
        }
        revisit = multiple_sources;
        int timed_out = 0;
        if (lane == 0 && remaining != 0) {
            const uint64_t now = clock64();
            if (remaining != before) {
                last_progress = now;
            } else if (now - last_progress >= transport.timeout_cycles) {
                storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                timed_out = 1;
            }
        }
        if (__shfl_sync(kStoreWarpMask, timed_out, 0) != 0) {
            return StoreDispatchStatus::Timeout;
        }
    }
    return StoreDispatchStatus::Success;
}

template <int kTopK, typename Weight, int kRows = 1>
__device__ __forceinline__ int writeStoreRankMetadata(
    const StoreReceiveOutput& output, int first_expert, int local_experts, int row, int* source_info, int lane,
    int expert, float weight) {
    constexpr int kLanes = kWarpSize / kRows;
    static_assert(kTopK <= kLanes && kWarpSize % kRows == 0);
    const int local = expert - first_expert;
    const bool valid = lane < kTopK && local >= 0 && local < local_experts;
    unsigned matches = __ballot_sync(kStoreWarpMask, valid);
    if constexpr (kRows > 1) {
        matches = (matches >> (get_lane_id() / kLanes * kLanes)) & ((1u << kLanes) - 1u);
    }
    if (matches == 0) {
        return -1;
    }
    const int first_route = __ffs(matches) - 1;
    if (lane < kTopK) {
        const size_t offset = static_cast<size_t>(row) * kTopK + lane;
        const int id = output.expert_id_kind == NCCL_EP_EXPERT_ID_GLOBAL ? expert : local;
        output.experts[offset] = valid ? id : -1;
        static_cast<Weight*>(output.weights)[offset] = static_cast<Weight>(weight);
        if (valid) {
            markStoreReceivedExpert(output.expert_mask, local);
        }
    }
    if (lane == 0) {
        source_info[1] = row;
        if constexpr (kTopK > 1) {
            source_info[2] = first_route;
        }
    }
    return first_route;
}

template <bool kCft>
__device__ __forceinline__ StoreDispatchStatus waitStoreDispatchChannel(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreReceiveOutput& output,
    int source, int channel, int* count, size_t row_bytes) {
    auto* flag = transport.count + static_cast<size_t>(channel) * transport.ranks + source;
    const uint64_t start = clock64();
    unsigned misses = 0;
    int encoded;
    while ((encoded = ld_acquire_sys_global(flag)) == 0) {
        if (storeChannelWaitFailed(transport, start, misses)) {
            return storeDispatchGroupFailed(transport) ? StoreDispatchStatus::GroupFailed :
                storeDispatchFail(transport, StoreDispatchStatus::Timeout);
        }
    }
    if (encoded > 0 || encoded < -transport.capacity - 1) {
        return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
    }
    st_relaxed_sys_global(flag, 0);
    const int rows = -encoded - 1;
    if constexpr (kCft) {
        const auto status = acquireCountedDispatch(transport, source, channel, rows, row_bytes);
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
    }
    if (count != nullptr) {
        *count = rows;
    } else if (channel == 0) {
        // A worker serving several channels per group needs a per-source count.
        wave.source_info[source] = rows;
        if (output.rank_counts != nullptr) {
            output.rank_counts[source] = rows;
        }
    }
    compiler_fence();
    // Each arrival extends the release sequence acquired by the row readers.
    atomic_add_release_global(wave.ready + source, 1);
    return StoreDispatchStatus::Success;
}

__device__ __forceinline__ StoreDispatchStatus joinStoreDispatchRank(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, int source) {
    const uint64_t start = clock64();
    unsigned misses = 0;
    while (!__all_sync(kStoreWarpMask, ld_acquire_sys_global(wave.ready + source) == transport.local_experts)) {
        if (__any_sync(kStoreWarpMask, storeChannelWaitFailed(transport, start, misses))) {
            return storeDispatchGroupFailed(transport) ? StoreDispatchStatus::GroupFailed : StoreDispatchStatus::Timeout;
        }
    }
    compiler_fence();
    return StoreDispatchStatus::Success;
}

template <bool kLsa, bool kCft, int kWidth, ncclDataType_t kType, int kTopK, typename Weight>
__device__ __forceinline__ StoreDispatchStatus copyStoreDispatchChannelRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, int source, int stripe, int stripes, int lane, const int* local_count) {
    int count;
    if constexpr (kLsa && kCft) {
        count = local_count == nullptr ? nccl_ep::ll::lsaCftDecodeCount(transport.count, source) : *local_count;
    } else if constexpr (kLsa) {
        count = -transport.count[source] - 1;
    } else {
        count = local_count == nullptr ? wave.source_info[source] : *local_count;
    }
    if ((kLsa || local_count != nullptr) && stripe == 0 && lane == 0) {
        wave.source_info[source] = count;
        if (output.rank_counts != nullptr) {
            output.rank_counts[source] = count;
        }
    }
    const auto region = kCft ? static_cast<size_t>(source) : storeSourceSlot(transport, source, transport.rank);
    const auto* base = transport.receive + region * wire.source_region_bytes;
    const bool split = !kCft || source == transport.rank ||
                       (kLsa && transport.direct_output.data_window != ncclWindow_t{});
    const int first_expert = transport.rank * transport.local_experts;
    constexpr int kVectors = static_cast<size_t>(kWidth) * size_u8<kType>() / sizeof(int4);
    constexpr int kUnroll = 7;
    constexpr int kBatchVectors = kUnroll * kWarpSize;
    constexpr int kFullVectors = (kVectors / kBatchVectors) * kBatchVectors;
    for (int64_t slot = stripe; slot < count; slot += stripes) {
        using Header = nccl_ep::ll::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>;
        const auto* header = reinterpret_cast<const Header*>(wire.header(base, slot, split));
        const int row = source * transport.capacity + static_cast<int>(slot);
        auto* record = wave.source_info + transport.ranks + static_cast<size_t>(row) * (kTopK + 1);
        const int expert = lane < kTopK ? header->rtr[lane].expert_id : -1;
        const float weight = lane < kTopK ? header->rtr[lane].topk_weight : 0.f;
        if (lane == 0) {
            record[0] = header->token_id;
        }
        if (writeStoreRankMetadata<kTopK, Weight>(
                output, first_expert, transport.local_experts, row, record, lane, expert, weight) < 0) {
            return StoreDispatchStatus::InvalidRoute;
        }
        if constexpr (kLsa) {
            if (kCft ? split : transport.direct_output.data_window != ncclWindow_t{}) {
                continue; // Direct payloads and self CFT already occupy their output rows.
            }
        }
        const auto* payload = reinterpret_cast<const int4*>(wire.payload(base, slot, split));
        auto* out = reinterpret_cast<int4*>(output.data) + static_cast<size_t>(row) * kVectors;
        // Dispatch may have produced these rows in this kernel. Use
        // coherent loads, including for staged recvRankMajorTokensCftLsa.
        // Bound the live vectors at larger CTA widths.
        constexpr bool kCacheInL2 = (!kLsa && !kCft) || (kLsa && kCft);
        constexpr int kBatches = kLsa && kCft ? 4 : 2;
        const auto load = [](const int4* src) {
            if constexpr (kCacheInL2) {
                return __ldcg(src);
            }
            return ld_na_global(src);
        };
        const auto store = [](int4* dst, int4 value) {
            if constexpr (kCacheInL2) {
                __stcg(dst, value);
            } else {
                st_na_global(dst, value);
            }
        };
#pragma unroll kBatches
        for (int first = 0; first < kFullVectors; first += kBatchVectors) {
            UNROLLED_WARP_COPY(kUnroll, lane, kBatchVectors, out + first, payload + first, load, store);
        }
        if constexpr (kFullVectors < kVectors) {
            UNROLLED_WARP_COPY(kUnroll, lane, kVectors - kFullVectors, out + kFullVectors, payload + kFullVectors,
                               load, store);
        }
    }
    return StoreDispatchStatus::Success;
}

// A compact receiver has fewer warps per source. Match the Host
// recordOrdinaryRowsCftLsa lane groups for a peer using ordinary headers.
template <int kTopK, typename Weight>
__device__ __forceinline__ StoreDispatchStatus receiveOrdinaryCftRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, int source, int count, int stripe, int stripes, int lane) {
    using Header = nccl_ep::ll::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>;
    constexpr int kRows = nccl_ep::ll::ll_lsa_cft_ordinary_rows_per_warp(kTopK);
    constexpr int kLanes = kWarpSize / kRows;
    const int entry = lane % kLanes;
    const auto* headers = transport.receive + source * wire.source_region_bytes;
    const int first_expert = transport.rank * transport.local_experts;
#pragma unroll 1
    for (int first = stripe * kRows; first < count; first += stripes * kRows) {
        const int local = first + lane / kLanes;
        const bool active = local < count;
        const int slot = active ? local : first;
        const auto* header = reinterpret_cast<const Header*>(headers + slot * wire.header_bytes);
        const int row = source * transport.capacity + slot;
        auto* record = wave.source_info + transport.ranks + static_cast<size_t>(row) * (kTopK + 1);
        const int expert = active && entry < kTopK ? header->rtr[entry].expert_id : -1;
        const float weight = active && entry < kTopK ? header->rtr[entry].topk_weight : 0.f;
        if (active && entry == 0) {
            record[0] = header->token_id;
        }
        // Inactive lane groups have no matching expert and write no metadata.
        const int route = writeStoreRankMetadata<kTopK, Weight, kRows>(
            output, first_expert, transport.local_experts, row, record, entry, expert, weight);
        if (__any_sync(kStoreWarpMask, active && route < 0)) {
            return StoreDispatchStatus::InvalidRoute;
        }
    }
    return StoreDispatchStatus::Success;
}

// Mirror syncAndRecvCountsCftLsa. The first lane acquires the source,
// then hands its headers to the same worker group as the Host kernel.
template <int kWidth, ncclDataType_t kType, int kTopK, typename Weight, bool kCompactSources, bool kPrepared,
          bool kSingleSource, typename Progress, typename Execution>
__device__ __forceinline__ StoreDispatchStatus receiveLsaCftChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, StoreDispatchChannels channels, StoreDispatchShare share, Progress progress,
    Execution execution, const DevCftRecvGeometry& geometry) {
    constexpr int kBase = nccl_ep::ll::kLsaCftGroupBarrierBase;
    const int warps = static_cast<int>(execution.threads()) / kWarpSize;
    static_assert(!kSingleSource || (kCompactSources && kPrepared));
    const int group_warps = kSingleSource ? warps : channels.warps_per_channel;
    const int groups = kSingleSource ? 1 : (kPrepared ? geometry.groups : warps / group_warps);
    const int warp = execution.thread() / kWarpSize;
    const int lane = static_cast<unsigned>(execution.thread()) % kWarpSize;
    const int group = kSingleSource ? 0 :
        (kPrepared ? (warp * geometry.group_reciprocal) / DevCftRecvGeometry::kWarpScale : warp / group_warps);
    const int subwarp = warp - group * group_warps;
    const bool named = !kSingleSource && !Execution::kPlaced && groups + kBase <= kNamedBarrierCount;
    const int lanes = kSingleSource ? 1 :
        (kCompactSources ? transport.cft->recvLanesPerRank : transport.local_experts);
    const int total = transport.ranks * lanes;
    const int stride = share.count * groups;
    const int first = stride > total ? group * share.count + share.index : share.index * groups + group;
    auto status = StoreDispatchStatus::Success;
    const int limit = kSingleSource ? 1 : total;
    const int step = kSingleSource ? 1 : stride;
    for (int offset = 0; offset < limit; offset += step) {
        const int channel = first + offset;
        const bool active = kSingleSource || (group < groups && channel < total);
        const int source = lanes == 1 ? channel :
            storeQuotient(channel, lanes, transport.cft->expertRankReciprocal);
        const int local = channel - source * lanes;
        if (active && subwarp == 0 && lane == 0) {
            status = waitLsaCftSource<kCompactSources>(transport, wire, source, local);
            if constexpr (kCompactSources) {
                // Compact senders write live self rows directly. Only the
                // group recording the self count must join those writes.
                // Other self groups touch only the disjoint unused tail.
                // The caller joins every Recv worker before reading rows.
                if (local == 0 && source == transport.rank && transport.cft->countedPayload &&
                    status == StoreDispatchStatus::Success) {
                    const int count = nccl_ep::ll::lsaCftDecodeCount(transport.count, source);
                    const uint64_t start = clock64();
                    unsigned misses = 0;
                    while (ld_acquire_global(wave.ready + source) != count) {
                        if (storeChannelWaitFailed(transport, start, misses)) {
                            status = storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                            break;
                        }
                    }
                }
            }
        }
        if (!named) {
            if (!execution.sync_all(status == StoreDispatchStatus::Success)) {
                return StoreDispatchStatus::GroupFailed;
            }
        } else if (active) {
            if (!execution.subgroup_all(kBase + group, group_warps * kWarpSize,
                                        status == StoreDispatchStatus::Success)) {
                return StoreDispatchStatus::GroupFailed;
            }
        }
        if (active) {
            compiler_fence();
            const int stripe = local * group_warps + subwarp;
            const int stripes = lanes * group_warps;
            // The leader already acquired this source. Read the immutable
            // packed word once, as in lsaCftDecodeCount, for both wire forms.
            const unsigned word = static_cast<unsigned>(transport.count[source]);
            const int count = static_cast<int>(word & nccl_ep::ll::kLsaCftTokenMask);
            if constexpr (kCompactSources) {
                // Each rank may independently choose the compact sender. A
                // compact local send writes self metadata; Recv only records
                // its size and fills unused rows, never rereading live rows.
                const bool compact = (word & nccl_ep::ll::kLsaCftCountedFlag) != 0;
                if (kSingleSource || compact || transport.cft->countedPayload) {
                    if (stripe == 0 && lane == 0) {
                        wave.source_info[source] = count;
                        if (output.rank_counts != nullptr) {
                            output.rank_counts[source] = count;
                        }
                    }
                    if (compact) {
                        status = receiveCompactCftRows<Weight, kTopK>(
                            transport, wave, wire, output, source, count, stripe, stripes, lane, progress);
                    } else {
                        if (output.fill_rank_tail) {
                            const size_t start = static_cast<size_t>(source * transport.capacity + count) * kTopK;
                            for (int i = stripe * kWarpSize + lane; i < (transport.capacity - count) * kTopK;
                                 i += stripes * kWarpSize) {
                                output.experts[start + i] = -1;
                            }
                        }
                        status = receiveOrdinaryCftRows<kTopK, Weight>(
                            transport, wave, wire, output, source, count, stripe, stripes, lane);
                    }
                    if (status != StoreDispatchStatus::Success) {
                        storeDispatchFail(transport, status);
                    }
                    continue;
                }
            }
            status = copyStoreDispatchChannelRows<true, true, kWidth, kType, kTopK, Weight>(
                transport, wave, wire, output, source, stripe, stripes, lane, &count);
            if (status != StoreDispatchStatus::Success) {
                storeDispatchFail(transport, status);
            }
        }
    }
    return status;
}

// As in syncAndRecvCounts, warp zero of each worker polls one flag per source.
// Use the worker barrier to carry the acquire to the copying warps.
template <typename Execution>
__device__ __forceinline__ bool waitLsaCounts(const StoreDispatchTransport& transport, Execution execution) {
    bool ready = true;
    if (execution.thread() < kWarpSize) {
        const uint64_t start = clock64();
        for (int peer = execution.thread(); peer < transport.ranks; peer += kWarpSize) {
            unsigned misses = 0;
            int encoded;
            const auto* flag = reinterpret_cast<const uint32_t*>(transport.count + peer);
            while ((encoded = static_cast<int>(ld_relaxed_sys_global(flag))) == 0) {
                if (storeChannelWaitFailed(transport, start, misses)) {
                    storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                    ready = false;
                    break;
                }
            }
            if (encoded > 0 || encoded < -transport.capacity - 1) {
                storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
                ready = false;
            }
        }
        memory_fence_acquire_sys();
    }
    return execution.sync_all(ready);
}

template <bool kLsa, bool kCft, int kWidth, ncclDataType_t kType, int kTopK, typename Weight,
          typename Execution, typename OnCountsReady>
__device__ __forceinline__ StoreDispatchStatus receiveStoreDispatchChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, StoreDispatchChannels channels, Execution execution, OnCountsReady on_counts_ready) {
    const int warps = execution.threads() / kWarpSize;
    const int warp = execution.thread() / kWarpSize;
    const int lane = execution.thread() % kWarpSize;
    const unsigned channel_warps = channels.warps_per_channel;
    const unsigned local_experts = transport.local_experts;
    const int groups = warps / channel_warps;
    const int group = warp / channel_warps;
    const int sub_warp = warp % channel_warps;
    if constexpr (kLsa) {
        if (!waitLsaCounts(transport, execution)) {
            return StoreDispatchStatus::GroupFailed;
        }
        on_counts_ready();
    }
    if (group >= groups) {
        return StoreDispatchStatus::Success;
    }
    __shared__ int counts[kMaxWarpsPerCta];
    const int first_warp = (threadIdx.x - execution.thread()) / kWarpSize;
    // All placements of a role use the same worker width. Keep the count
    // in the same place even when a placed worker must join before copying.
    int* local_count = channels.per_worker <= groups ? counts + first_warp + group * channel_warps : nullptr;
    const unsigned channel_threads = channel_warps * kWarpSize;
    // Offset zero belongs to the worker. Each multi-warp channel needs
    // one additional barrier to share its count ahead of the rank join.
    const bool early_copy = local_count != nullptr &&
        (channel_warps == 1 || (!Execution::kPlaced && groups < kNamedBarrierCount));
    const int count_warp = channel_warps > 1 ? 1 : 0;
    auto wait_status = StoreDispatchStatus::Success;
    if (!kLsa && sub_warp == count_warp) {
        // Only lane zero runs when a group has one count. With several
        // counts per group, each channel publishes to the per-source state.
        for (int index = channels.first + group + lane * groups; index < channels.end; index += kWarpSize * groups) {
            const auto status = waitStoreDispatchChannel<kCft>(
                transport, wave, output, index / local_experts, index % local_experts, local_count, wire.packet_bytes);
            if (status != StoreDispatchStatus::Success) {
                wait_status = status;
                break;
            }
        }
    }
    if constexpr (!kLsa) {
        if (early_copy && channel_warps > 1) {
            // The count warp must participate even on timeout.
            if (!execution.subgroup_all(group + 1, channel_threads, wait_status == StoreDispatchStatus::Success)) {
                return wait_status;
            }
        } else {
            if (__any_sync(kStoreWarpMask, wait_status != StoreDispatchStatus::Success)) {
                return wait_status;
            }
            if (early_copy) {
                __syncwarp();
            }
        }
    }
    for (int index = channels.first + group; index < channels.end; index += groups) {
        const int source = index / local_experts;
        const int channel = index % local_experts;
        if (!kLsa && !early_copy) {
            const auto joined = joinStoreDispatchRank(transport, wave, source);
            if (joined != StoreDispatchStatus::Success) {
                if (lane == 0) {
                    storeDispatchFail(transport, joined);
                }
                return joined;
            }
        }
        const int stripe = kLsa ? channel * channel_warps + sub_warp : channel + sub_warp * local_experts;
        auto status = copyStoreDispatchChannelRows<kLsa, kCft, kWidth, kType, kTopK, Weight>(
            transport, wave, wire, output,
            source, stripe, local_experts * channel_warps, lane, local_count);
        if (!kLsa && early_copy && status == StoreDispatchStatus::Success) {
            status = joinStoreDispatchRank(transport, wave, source);
        }
        if (status != StoreDispatchStatus::Success) {
            if (lane == 0) {
                storeDispatchFail(transport, status);
            }
            return status;
        }
    }
    return StoreDispatchStatus::Success;
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
