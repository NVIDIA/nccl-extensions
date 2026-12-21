/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "../execution.cuh"
#include "../handle.cuh"
#include "ll_combine.cuh"
#include "ll_lamport.cuh"
#include "ll_dispatch_hier.cuh"
#include "ll_fabric_lsa.cuh"
#include "ll_recv.cuh"
#include "ll_wave.cuh"
#include "workspace.hpp"

namespace nccl_ep {
namespace device_api {
namespace ll {

#ifndef NCCL_EP_CUTE_STORE_LAYOUTS
#define NCCL_EP_CUTE_STORE_LAYOUTS UINT64_MAX
#endif
#ifndef NCCL_EP_CUTE_LL_DISPATCH_ALGOS
#define NCCL_EP_CUTE_LL_DISPATCH_ALGOS UINT64_MAX
#endif
#ifndef NCCL_EP_CUTE_STORE_DISPATCH_TYPES
#define NCCL_EP_CUTE_STORE_DISPATCH_TYPES UINT64_MAX
#endif
#ifndef NCCL_EP_CUTE_STORE_RETURN_TYPES
#define NCCL_EP_CUTE_STORE_RETURN_TYPES UINT64_MAX
#endif
#ifndef NCCL_EP_CUTE_STORE_DISPATCH_RECIPES
#define NCCL_EP_CUTE_STORE_DISPATCH_RECIPES UINT64_MAX
#endif
#ifndef NCCL_EP_CUTE_STORE_COMBINE_RECIPES
#define NCCL_EP_CUTE_STORE_COMBINE_RECIPES UINT64_MAX
#endif
#ifndef NCCL_EP_CUTE_STORE_WEIGHT_TYPES
#define NCCL_EP_CUTE_STORE_WEIGHT_TYPES UINT64_MAX
#endif

template <typename Choice>
constexpr bool storeChoiceFixed(uint64_t mask, Choice choice) {
    return mask == (uint64_t{1} << static_cast<unsigned>(choice));
}

template <typename Choice>
constexpr bool storeChoiceCompiled(uint64_t mask, Choice choice) {
    return (mask & (uint64_t{1} << static_cast<unsigned>(choice))) != 0;
}

static constexpr bool kStoreHierarchyOnly =
    storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL);

static constexpr bool kUniversalCombineOnly =
#ifdef NCCL_EP_DEV_COMBINE_ALGOS
    storeChoiceFixed(NCCL_EP_DEV_COMBINE_ALGOS, NCCL_EP_DEV_COMBINE_ALGO_GENERAL);
#else
    false;
#endif

// Preparation admits one or two slots independently for the logical
// wave and its physical banks. Both are powers of two.
__device__ __forceinline__ unsigned storeSlot(uint64_t sequence, unsigned slots) {
    static_assert(kStoreMaxWaves == 2);
    return static_cast<unsigned>(sequence) & (slots - 1);
}

struct StoreCallWave {
    StoreDispatchTransport transport;
    StoreDispatchWave dispatch;
    StoreReturnBuffers buffers;
    StoreReturnWave returned;
    StoreWaveLifetime lifetime;
    StoreWaveRetirement retirement;
    uint64_t* expert_mask;
    bool* has_expert_mask;
};

template <typename T>
__device__ __forceinline__ T* storeRegion(uint8_t* bank, const StoreBufferRegion& region) {
    return reinterpret_cast<T*>(bank + region.offset_bytes);
}

__device__ __forceinline__ StoreCallWave bindStoreChannelWave(const ncclEpDevHandle& d, unsigned bank) {
    const auto& args = d.dispatch;
    auto& control = *d.dev_slot.control;
    auto& state = control.waves[bank];
    const size_t offset = bank * args.payloadSlotStride;
    auto* workspace = static_cast<uint8_t*>(args.rdmaBuf) + offset;
    const size_t local = bank * (d.dev_slot.local_stride_bytes / sizeof(int));
    auto* flags = reinterpret_cast<int*>(workspace + d.combine.recvFlagOff);
    // Universal STORE uses the transport binding for peer address lookups.
    // Keep the inline window for backends that access it directly.
    const auto* window = kUniversalCombineOnly && !kStoreHierarchyOnly ? &d.store->window : &d.dev_slot.workspace_window;
    // Ordered calls have one live wave. The local source records and mask
    // are immutable from Recv through the last reader, even across an early
    // release. Only the wire storage and its synchronization use two banks.
    return {
        {d.dev_comm, window, workspace + args.sendOff, workspace + args.recvOff,
         reinterpret_cast<int*>(workspace + args.recvCntOff), offset + args.sendOff, offset + args.recvOff,
         offset + args.recvCntOff, 0, 0, d.rank, d.num_ranks, 0, d.num_local_experts, d.max_tokens_per_rank,
         d.timeout_cycles, nullptr, &control.error, {}, d.async_error_flag},
        {d.dev_slot.expected + local, args.rankSentCnt + local, args.rankDone + local, nullptr,
         args.outSrcInfo, args.rankArrivedCnt + local},
        {nullptr, workspace + d.combine.recvOff, flags, 0, offset + d.combine.recvOff,
         offset + d.combine.recvFlagOff, 0, true}, // A peer can still use TMA for Combine.
        {nullptr, nullptr, nullptr, flags, d.combine.combineSync == nullptr ? nullptr : d.combine.combineSync + local},
        {&control.oldest, &state.active, &state.milestones},
        {},
        d.dev_slot.expert_mask,
        &control.waves[0].has_expert_mask,
    };
}

__device__ __forceinline__ StoreCallWave bindStoreWave(const ncclEpDevHandle& d, uint64_t sequence) {
    const auto& b = *d.store;
    const unsigned bank = storeSlot(sequence, kStoreHierarchyOnly ? d.waves_in_flight : b.banks);
    const unsigned slot = storeSlot(sequence, d.waves_in_flight);
    const auto& w = b.workspace_layout;
    const auto& l = b.local_layout;
    auto& control = d.dev_slot.control->waves[bank];
    const size_t offset = bank * (kStoreHierarchyOnly ? d.dispatch.payloadSlotStride : w.bytes_per_wave);
    auto* workspace = (kStoreHierarchyOnly ? d.hierarchy.resources.buffer : b.workspace) + offset;
    const auto return_send = kStoreHierarchyOnly ? d.combine.sendOff : w.return_staging.offset_bytes;
    const auto return_recv = kStoreHierarchyOnly ? d.combine.recvOff : w.return_receive.offset_bytes;
    const auto return_flags = kStoreHierarchyOnly ? d.combine.recvFlagOff : w.return_flags.offset_bytes;
    const auto return_signals = kStoreHierarchyOnly ? d.hierarchy.return_signal_offset : w.return_signals.offset_bytes;
    const size_t local_offset = bank * d.dev_slot.local_stride_bytes;
    auto* local = b.local + bank * l.bytes_per_wave;
    // Hierarchical Dispatch requires a group without attention-only ranks.
    const int attention = kStoreHierarchyOnly ? 0 : d.num_ranks - d.num_experts / d.num_local_experts;
    return {
        {d.dev_comm, kStoreHierarchyOnly ? &d.dev_slot.workspace_window : &b.window,
         storeRegion<uint8_t>(workspace, w.dispatch_staging), storeRegion<uint8_t>(workspace, w.dispatch_receive),
         storeRegion<int>(workspace, w.dispatch_flags),
         offset + w.dispatch_staging.offset_bytes, offset + w.dispatch_receive.offset_bytes,
         offset + w.dispatch_flags.offset_bytes, offset + w.dispatch_signals.offset_bytes,
         b.gin_contexts, d.rank, d.num_ranks, attention, d.num_local_experts, d.max_tokens_per_rank,
         d.timeout_cycles, d.rank_mask, &d.dev_slot.control->error,
         {d.zero_copy != 0 ? d.recv_out.window : ncclWindow_t{}, d.recv_out_scales_window,
          slot * d.wave_window_strides.recv_out_slot_bytes,
          d.recv_out_scales_offset + slot * d.wave_window_strides.recv_out_scales_slot_bytes},
         d.async_error_flag, d.dispatch_cft ? d.cft + bank : nullptr,
         d.dispatch_algo == LlDispatchAlgo::kCftRmLsa ? static_cast<int>(d.dispatch_ctas) : 0},
        {kStoreHierarchyOnly ? d.dev_slot.expected + local_offset / sizeof(int) : storeRegion<int>(local, l.expected),
         storeRegion<int>(local, l.sent), storeRegion<int>(local, l.completed),
         storeRegion<int>(local, l.destinations),
         kStoreHierarchyOnly ? d.dispatch.outSrcInfo + local_offset / sizeof(int) : storeRegion<int>(local, l.source_info),
         storeRegion<int>(local, l.ready),
         l.return_rows.size_bytes == 0 ? nullptr : storeRegion<int>(local, l.return_rows),
         l.recv_copied.size_bytes == 0 ? nullptr : storeRegion<int>(local, l.recv_copied)},
        {workspace + return_send, workspace + return_recv, reinterpret_cast<int*>(workspace + return_flags),
         offset + return_send, offset + return_recv, offset + return_flags, offset + return_signals,
         d.combine_shared_memory_bytes != 0 && (!d.nvlink_only || d.combine_quant == NCCL_EP_COMB_QUANT_NVFP4)},
        {storeRegion<int>(local, l.return_arrived), storeRegion<int>(local, l.return_ready),
         d.combine_kernel != LlCombineKernel::k2SidedLamportRmLsa &&
                 d.combine_kernel != LlCombineKernel::kCftRm && d.nvlink_only &&
                 d.streaming_return == NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY && d.rank_mask == nullptr
             ? storeRegion<int>(workspace, w.return_flags) : nullptr},
        {&d.dev_slot.control->oldest, &control.active, &control.milestones},
        {storeRegion<uint64_t>(workspace, w.retirement_flags), offset + w.retirement_flags.offset_bytes,
         b.banks, !d.nvlink_only && d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_INDEXED},
        kStoreHierarchyOnly ? d.dev_slot.expert_mask + local_offset / sizeof(uint64_t) :
                              storeRegion<uint64_t>(local, l.expert_mask),
        &control.has_expert_mask,
    };
}

__device__ __forceinline__ StorePartialWave bindStorePartialWave(const ncclEpDevHandle& d, uint64_t sequence) {
    const auto& binding = *d.store;
    const unsigned bank = storeSlot(sequence, binding.banks);
    auto& control = d.dev_slot.control->waves[bank];
    const auto& layout = binding.local_layout;
    auto* local = binding.local + bank * layout.bytes_per_wave;
    const unsigned blocks = d.layout == NCCL_EP_LAYOUT_RANK_MAJOR ? d.num_ranks : d.num_local_experts;
    return {
        layout.partial_rows.size_bytes == 0 ? nullptr : storeRegion<StorePartialRow>(local, layout.partial_rows),
        d.recv_tile_tokens == 0 ? nullptr : storeRegion<unsigned>(local, layout.recv_tiles),
        d.recv_tile_tokens == 0 ? nullptr : storeRegion<unsigned>(local, layout.used_tiles),
        blocks, d.recv_tiles_per_block, d.recv_block_rows, d.recv_tile_tokens,
        &control.partial_received, &control.partial_return, &control.return_submission,
        &d.dev_slot.control->next_role[NCCL_EP_DEV_RETURN],
    };
}

__device__ __forceinline__ size_t storeLogicalRows(const ncclEpDevHandle& d) {
    const size_t rank_rows = static_cast<size_t>(d.num_ranks) * d.max_tokens_per_rank;
    return d.layout == NCCL_EP_LAYOUT_RANK_MAJOR ? rank_rows : rank_rows * d.num_local_experts;
}

template <typename T>
__device__ __forceinline__ T* storeWaveOutput(T* ptr, unsigned slot, size_t stride) {
    return ptr == nullptr ? nullptr : ptr + slot * stride;
}

__device__ __forceinline__ StoreReceiveOutput bindStoreReceive(const ncclEpDevHandle& d, unsigned slot) {
    const size_t rows = storeLogicalRows(d);
    auto* recv = storeWaveOutput(static_cast<uint8_t*>(d.recv_out.base), slot,
                                 d.wave_window_strides.recv_out_slot_bytes);
    const bool indexed = d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_INDEXED;
    auto* sources = indexed ? reinterpret_cast<ncclEpDevRecvSource_t*>(recv + rows * sizeof(ncclEpDevRecvRef_t))
                            : nullptr;
    return {
        indexed ? nullptr : recv,
        storeWaveOutput(static_cast<uint8_t*>(d.recv_out_scales), slot,
                        rows * d.scales_per_token * ncclTypeSize(d.scale_datatype)),
        indexed ? reinterpret_cast<ncclEpDevRecvRef_t*>(recv) : nullptr,
        sources,
        storeWaveOutput(d.recv_expert_token_counts, slot, d.num_local_experts),
        storeWaveOutput(d.recv_rank_token_counts, slot, d.num_ranks),
        storeWaveOutput(d.recv_topk_idx, slot, rows * d.num_topk),
        storeWaveOutput(static_cast<uint8_t*>(d.recv_topk_weights), slot,
                        rows * d.num_topk * ncclTypeSize(d.topk_weights_datatype)),
        d.recv_topk_idx_type,
        kStoreHierarchyOnly ? d.dev_slot.skip_stale_fill : d.store->skip_stale_fill,
    };
}

__device__ __forceinline__ ncclResult_t storeCallResult(StoreDispatchStatus status) {
    if (status == StoreDispatchStatus::Success) {
        return ncclSuccess;
    }
    if (status == StoreDispatchStatus::Pending) {
        return ncclInProgress;
    }
    if (status == StoreDispatchStatus::InvalidRoute || status == StoreDispatchStatus::InvalidCount) {
        return ncclInvalidArgument;
    }
    if (status == StoreDispatchStatus::DeviceFailure) {
        return ncclUnhandledCudaError;
    }
    return ncclRemoteError;
}

template <bool kCheckGroup = true, typename Predicate>
__device__ __forceinline__ bool waitStoreCallLeader(const StoreDispatchTransport& transport, Predicate ready) {
    if (!ready()) {
        const uint64_t start = clock64();
        unsigned misses = 0;
        while (!ready()) {
            if (storeChannelWaitFailed(transport, start, misses)) {
                if (!storeDispatchGroupFailed(transport)) {
                    storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                }
                return false;
            }
        }
    }
    return !kCheckGroup || !storeDispatchGroupFailed(transport);
}

template <typename Predicate, typename Execution>
__device__ __forceinline__ bool waitStoreCall(
    const StoreDispatchTransport& transport, Predicate ready, Execution execution) {
    const bool success = execution.thread() != 0 || waitStoreCallLeader(transport, ready);
    // The barrier carries the leader's acquire to the workers.
    return execution.sync_all(success);
}

template <typename Execution>
__device__ __forceinline__ bool synchronizeStoreChannels(
    const StoreDispatchTransport& transport, StoreRoleState& stage, StoreDispatchShare share, Execution execution);

template <typename Execution>
__device__ __forceinline__ bool storeCallBarrier(
    const StoreDispatchTransport& transport, StoreRoleState& state, uint64_t generation, int workers,
    Execution execution) {
    execution.sync();
    if (workers == 1) {
        return waitStoreCall(transport, [] { return true; }, execution);
    }
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> ready(state.generation);
    if (execution.thread() == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(state.arrived);
        if (arrived.fetch_add(1, cuda::memory_order_acq_rel) == static_cast<unsigned>(workers - 1)) {
            arrived.store(0, cuda::memory_order_relaxed);
            ready.store(generation, cuda::memory_order_release);
        }
    }
    return waitStoreCall(transport, [&] { return ready.load(cuda::memory_order_acquire) >= generation; }, execution);
}

__device__ __forceinline__ int* lsaBankWords(const ncclEpDevHandle& d, unsigned bank, size_t offset) {
    return reinterpret_cast<int*>(static_cast<uint8_t*>(d.dispatch.rdmaBuf) +
                                  bank * d.dispatch.payloadSlotStride + offset);
}

__device__ __forceinline__ int* lsaLocalWords(const ncclEpDevHandle& d, unsigned bank, int* base) {
    return base + bank * (d.dev_slot.local_stride_bytes / sizeof(int));
}

// Ordered by the existing Dispatch count release. Every peer receives a
// total, including when its own routing count is zero.
__device__ __forceinline__ void sendLsaTotals(
    const ncclEpDevHandle& d, const StoreDispatchTransport& transport, unsigned bank, int thread, int threads) {
    auto* totals = lsaBankWords(d, bank, d.dispatch.totalTokenOff);
    const size_t offset = bank * d.dispatch.payloadSlotStride + d.dispatch.totalTokenOff;
    for (int peer = thread; peer < transport.ranks; peer += threads) {
        nccl_ep::ll::sendPeerTotalTokenCountLsa(d.routing.num_tokens, peer, transport.rank, totals, offset,
                                              transport.rank_mask, transport.windows, transport.comm);
    }
}

// One leader arrives per worker after its local barrier. Hierarchical
// receive needs the other workers' reads ordered only on the last arrival.
template <bool kHierarchy>
__device__ __forceinline__ bool arriveStoreRole(StoreRoleState& state, int workers) {
    if (workers == 1) {
        return true;
    }
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(state.arrived);
    constexpr auto order = kHierarchy ? cuda::memory_order_release : cuda::memory_order_acq_rel;
    if (arrived.fetch_add(1, order) != static_cast<unsigned>(workers - 1)) {
        return false;
    }
    if constexpr (kHierarchy) {
        memory_fence_acquire_gpu();
    }
    arrived.store(0, cuda::memory_order_relaxed);
    return true;
}

template <ncclEpDevOperation_t kOperation, bool kPublishNvlink, bool kTrackRecv, typename Execution>
__device__ __forceinline__ StoreDispatchStatus finishStoreCall(
    const ncclEpDevHandle& d, const StoreCallWave& wave, StoreControl::Wave& control,
    uint64_t& next, uint64_t sequence, int workers,
    StoreWaveMilestone milestone, StoreDispatchStatus status, Execution execution) {
    auto& state = control.role[kOperation];
    __shared__ int status_words[kMaxWarpsPerCta];
    __shared__ bool group_failed[kMaxWarpsPerCta];
    const int first = (threadIdx.x - execution.thread()) / kWarpSize;
    int* const status_word = status_words + first;
    if (execution.thread() == 0) {
        *status_word = static_cast<int>(StoreDispatchStatus::Success);
    }
    if (status != StoreDispatchStatus::Success && execution.thread() % kWarpSize == 0) {
        storeDispatchFail(wave.transport, status);
    }
    execution.sync();
    if (status != StoreDispatchStatus::Success) {
        atomicMax(status_word, static_cast<int>(status));
    }
    const bool last = execution.thread() == 0 && arriveStoreRole<kStoreHierarchyOnly>(state, workers);
    __shared__ bool publish[kPublishNvlink ? kMaxWarpsPerCta : 1];
    constexpr bool kDispatch = kOperation == NCCL_EP_DEV_DISPATCH;
    const bool publish_nvlink = kPublishNvlink &&
        (kDispatch ? wave.transport.cft_lsa_workers == 0 : wave.returned.peer_flags != nullptr);
    if (publish_nvlink) {
        const auto& transport = wave.transport;
        if (execution.thread() == 0) {
            publish[first] = last && !storeDispatchGroupFailed(transport) &&
                (!kDispatch || transport.rank < transport.sources()) &&
                !nccl_ep::ll::isRankMasked(transport.rank_mask, transport.rank);
        }
        // The final worker's acquire and the group barrier carry the senders'
        // writes to the threads that publish NVLink completion.
        execution.sync();
        if (publish[first]) {
            const int begin = kDispatch ? transport.attention_ranks : 0;
            const int end = kDispatch ? transport.ranks : transport.sources();
            for (int peer = begin + execution.thread(); peer < end; peer += execution.threads()) {
                if constexpr (kDispatch) {
                    if (!nccl_ep::ll::isRankMasked(transport.rank_mask, peer)) {
                        status = publishStoreCount<true>(transport, peer, wave.dispatch.expected[peer]);
                    }
                } else {
                    const int count = wave.dispatch.source_info[peer];
                    if (count != 0) {
                        status = publishStoreReturnPeer<true>(transport, wave.buffers, peer, count);
                    }
                }
                if (status != StoreDispatchStatus::Success) {
                    atomicMax(status_word, static_cast<int>(status));
                    break;
                }
            }
        }
        execution.sync();
    }
    if constexpr (kOperation == NCCL_EP_DEV_RECV && !Execution::kPlaced && !kTrackRecv &&
                  storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL)) {
        if (d.dispatch_algo == LlDispatchAlgo::kHierarchical && execution.thread() < kWarpSize &&
            __shfl_sync(kStoreWarpMask, static_cast<int>(last), 0)) {
            __syncwarp();
            clearStoreHierDone(d.hierarchy, sequence, d.num_ranks, execution.thread());
        }
    }
    if (execution.thread() == 0) {
        group_failed[first] = last && storeDispatchGroupFailed(wave.transport);
        if (last && !group_failed[first]) {
            if constexpr (kOperation == NCCL_EP_DEV_RECV) {
                if (d.variant.records_dst) {
                    // Checked Recv divides the peers across workers. Only the
                    // last arrival has acquired every source's count.
                    const unsigned bank = sequence & 1U;
                    const auto* totals = lsaBankWords(d, bank, d.dispatch.totalTokenOff);
                    bool pull = false;
                    for (int peer = 0; peer < d.num_ranks; ++peer) {
                        pull |= totals[peer] > d.dispatch.combineLsaThreshold;
                    }
                    *lsaLocalWords(d, bank, d.want_1sided) = pull;
                }
                if (wave.transport.cft_lsa_workers != 0) {
                    // Independent workers may overlap waves. The last reader
                    // clears its own bank before releasing it for reuse.
                    for (int peer = 0; peer < wave.transport.ranks; ++peer) {
                        st_relaxed_sys_global(wave.transport.count + peer, 0);
                    }
                }
            }
            markStoreWave(wave.lifetime, milestone);
            if constexpr (kTrackRecv) {
                if (d.streaming_return == NCCL_EP_DEV_RETURN_ALLOW_PARTIAL) {
                    cuda::atomic_ref<unsigned, cuda::thread_scope_device> rows(control.partial_received);
                    const uint64_t encoded = uint64_t{rows.load(cuda::memory_order_relaxed)} + 1;
                    updateStorePartialReturn(wave.lifetime, &control.partial_return,
                        &d.dev_slot.control->next_role[NCCL_EP_DEV_RETURN], sequence, encoded << 32);
                }
            }
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device> cursor(next);
            cursor.store(sequence + 1, cuda::memory_order_release);
        }
    }
    execution.sync();
    status = static_cast<StoreDispatchStatus>(*status_word);
    if (status == StoreDispatchStatus::Success && group_failed[first]) {
        status = StoreDispatchStatus::GroupFailed;
    }
    execution.sync();
    if constexpr (kDispatch && kPublishNvlink) {
        if (status == StoreDispatchStatus::InvalidRoute) {
            // The general Dispatch census reports invalid routes as a poisoned wave.
            return StoreDispatchStatus::GroupFailed;
        }
    }
    return status;
}

template <typename Execution>
__device__ __forceinline__ uint64_t storeCallSequence(uint64_t& next, Execution execution) {
    __shared__ uint64_t value[kMaxWarpsPerCta];
    const int first = (threadIdx.x - execution.thread()) / kWarpSize;
    if (execution.thread() == 0) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> cursor(next);
        value[first] = cursor.load(cuda::memory_order_acquire);
    }
    execution.sync();
    const uint64_t sequence = value[first];
    execution.sync();
    return sequence;
}

template <typename Execution>
__device__ __forceinline__ bool claimStoreReturn(
    unsigned& submission, StoreReturnSubmission form, Execution execution) {
    bool matches = true;
    if (execution.thread() == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> state(submission);
        unsigned current = state.load(cuda::memory_order_relaxed);
        if (current == kStoreReturnUnselected &&
            state.compare_exchange_strong(current, form, cuda::memory_order_relaxed)) {
            current = form;
        }
        matches = current == form;
    }
    if constexpr (!Execution::kPlaced) {
        return __syncthreads_and(matches);
    } else {
        __shared__ bool group_matches[kMaxWarpsPerCta];
        const int first = (threadIdx.x - execution.thread()) / kWarpSize;
        if (execution.thread() == 0) {
            group_matches[first] = matches;
        }
        execution.sync();
        matches = group_matches[first];
        execution.sync();
        return matches;
    }
}

static __device__ __forceinline__ bool orderedStoreHierarchy(const ncclEpDevHandle& d);

template <typename Execution>
__device__ __forceinline__ ncclResult_t orderedStoreWorkerResult(StoreDispatchStatus status, Execution execution);

template <ncclEpDevOperation_t kOperation, bool kPublishNvlink, bool kTrackRecv,
          StoreReturnSubmission kReturnForm, bool kOrderedReturn = false, typename Execution, typename Work>
__device__ __forceinline__ ncclResult_t runStoreCall(
    const ncclEpDevHandle& d, StoreDispatchShare share, Execution execution, Work work,
    const void* return_input = nullptr) {
    const bool afd = !kStoreHierarchyOnly && d.num_ranks != d.num_experts / d.num_local_experts;
    constexpr bool token_role = kOperation == NCCL_EP_DEV_DISPATCH || kOperation == NCCL_EP_DEV_COMBINE;
    if (afd && token_role == (d.rank_owns_experts != 0)) {
        return ncclSuccess;
    }
    static_assert(!kOrderedReturn || (kStoreHierarchyOnly && kOperation == NCCL_EP_DEV_RETURN));
    const bool ordered = kOrderedReturn || orderedStoreHierarchy(d);
    auto& next = ordered ? d.dev_slot.control->oldest : d.dev_slot.control->next_role[kOperation];
    // Whole-wave roles cannot reenter until all their workers return.
    // Hierarchy has no partial Return advancing the cursor concurrently.
    // Checked roles acquire their prerequisites below. Ordered roles
    // inherit the caller's ordering and the Dispatch prefix join.
    uint64_t sequence;
    if constexpr (!kStoreHierarchyOnly) {
        sequence = storeCallSequence(next, execution);
    } else if (ordered) {
        // Only Dispatch and Recv need the fabric generation. Ordered
        // Return and Combine always address the same local slot.
        constexpr bool kUsesEpoch = kOperation == NCCL_EP_DEV_DISPATCH || kOperation == NCCL_EP_DEV_RECV;
        sequence = kUsesEpoch ? next : 0;
    } else {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> cursor(next);
        sequence = cursor.load(cuda::memory_order_relaxed);
    }
    if (sequence == UINT64_MAX) {
        return ncclInvalidUsage;
    }
    const unsigned slot = storeSlot(sequence, d.waves_in_flight);
    auto wave = bindStoreWave(d, sequence);
    auto& control = d.dev_slot.control->waves[kStoreHierarchyOnly ? slot : storeSlot(sequence, d.store->banks)];
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(control.active);
    if (kOperation == NCCL_EP_DEV_DISPATCH || (kOperation == NCCL_EP_DEV_RECV && afd)) {
        if (!ordered && !waitStoreCall(wave.transport, [&] {
                cuda::atomic_ref<uint64_t, cuda::thread_scope_device> oldest(*wave.lifetime.oldest);
                return sequence - oldest.load(cuda::memory_order_acquire) < d.waves_in_flight;
            }, execution)) {
            return ncclRemoteError;
        }
        if (share.index == 0 && execution.thread() == 0) {
            if (afd) {
                const auto inactive_roles = token_role ? kStoreRecvFinished | kStoreReturnSubmitted
                                                       : kStoreDispatchSubmitted | kStoreCombineFinished;
                markStoreWave(wave.lifetime, static_cast<StoreWaveMilestone>(inactive_roles));
            }
            // Ordered hierarchy has no GPU consumer of active. Destroy
            // checks it after device synchronization. Checked roles still
            // acquire the publication before accessing the wave.
            if (ordered) {
                active.store(sequence, cuda::memory_order_relaxed);
            } else {
                active.store(sequence, cuda::memory_order_release);
            }
        }
    }
    unsigned prerequisite = 0;
    StoreWaveMilestone completed = kStoreDispatchSubmitted;
    if constexpr (kOperation == NCCL_EP_DEV_RECV) {
        if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL)) {
            if (d.dispatch_algo == LlDispatchAlgo::kHierarchical) {
                // Dispatch initialized source counters and cleared stale routing rows.
                prerequisite = kStoreDispatchSubmitted;
            }
        }
        completed = kStoreRecvFinished;
    } else if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
        prerequisite = kStoreRecvFinished;
        completed = kStoreReturnSubmitted;
    } else if constexpr (kOperation == NCCL_EP_DEV_COMBINE) {
        prerequisite = kStoreDispatchSubmitted;
        if (!kStoreHierarchyOnly && d.combine_kernel == LlCombineKernel::kCftRm) {
            // Self Return is a local TMA store and has no fabric arrival counter.
            prerequisite |= kStoreReturnSubmitted;
        }
        if (!kStoreHierarchyOnly && d.combine_kernel == LlCombineKernel::kAutoRmLsa) {
            prerequisite |= kStoreRecvFinished;
        }
        completed = kStoreCombineFinished;
    }
    // On the checked path, Dispatch acquired the retired slot and worker
    // zero publishes active. Hierarchical Recv waits for all producers.
    if constexpr (!kStoreHierarchyOnly || kOperation != NCCL_EP_DEV_DISPATCH) {
        if (!ordered && !waitStoreCall(wave.transport, [&] {
                return active.load(cuda::memory_order_acquire) == sequence &&
                       (loadStoreWave(wave.lifetime) & prerequisite) == prerequisite;
            }, execution)) {
            return ncclRemoteError;
        }
    }
    if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
        // Recv has now published AUTO's choice. A push accepts an alternate
        // local buffer, but a pull must read the registered window on every rank.
        if (return_input != nullptr && return_input != d.return_in.base &&
            (d.combine_kernel == LlCombineKernel::k1SidedRmLsa ||
             (d.combine_kernel == LlCombineKernel::kAutoRmLsa && *lsaLocalWords(d, sequence & 1U, d.want_1sided)))) {
            return ncclInvalidUsage;
        }
    }
    if constexpr (kReturnForm == kStoreReturnWholeWave) {
        if (!claimStoreReturn(control.return_submission, kReturnForm, execution)) {
            return ncclInvalidUsage;
        }
    }
    if constexpr (kOperation == NCCL_EP_DEV_DISPATCH) {
        if (!kStoreHierarchyOnly && d.store->banks > d.waves_in_flight && share.index == 0 && execution.thread() < kWarpSize) {
            // The previous retirement made the idle bank safe. Dispatch's
            // completion also orders this reset before the next wave can start.
            const auto idle = bindStoreWave(d, sequence + 1);
            resetStoreBankMetadata(idle.transport, idle.dispatch, idle.returned, execution.thread(), kWarpSize);
        }
    }
    const auto status = work(wave, slot, control.stage[kOperation], sequence + 1);
    if (ordered) {
        if constexpr (kStoreHierarchyOnly && kOperation == NCCL_EP_DEV_DISPATCH) {
            // The prefix join has already reported any failure and voted
            // across the CTA. Any subsequent local forwarding ends with
            // hierPublishDone's CTA barrier and cannot change the status.
            return storeCallResult(status);
        }
        if constexpr (kStoreHierarchyOnly && kOperation == NCCL_EP_DEV_COMBINE) {
            // Ordered hierarchy always uses channel Combine. Its handoff
            // already agreed on status. Only reducers reuse the scratch.
            if (status == StoreDispatchStatus::Success && share.index < d.routing.num_tokens) {
                execution.sync();
            }
            return storeCallResult(status);
        }
        if (status != StoreDispatchStatus::Success && execution.thread() % kWarpSize == 0) {
            storeDispatchFail(wave.transport, status);
        }
        const auto result = orderedStoreWorkerResult(status, execution);
        if constexpr (kStoreHierarchyOnly && kOperation == NCCL_EP_DEV_RECV && !Execution::kPlaced) {
            // Match Host completion. The status vote joined every warp
            // after its final read, including warps waiting on a slow peer.
            if (result == ncclSuccess && execution.thread() < kWarpSize) {
                const bool last = execution.thread() == 0 && arriveStoreRole<true>(control.role[kOperation], share.count);
                if (__shfl_sync(kStoreWarpMask, static_cast<int>(last), 0)) {
                    __syncwarp();
                    clearStoreHierDone(d.hierarchy, sequence, d.num_ranks, execution.thread());
                }
            }
        }
        return result;
    }
    return storeCallResult(finishStoreCall<kOperation, kPublishNvlink, kTrackRecv>(
        d, wave, control, next, sequence, share.count, completed, status, execution));
}

struct StoreCallProgress {
    int* copied;

    __device__ void rowCopied(int, int, int, int, int, int, int) {}
    __device__ void channelDone(int source, int, int stripes, int lane) {
        if (copied == nullptr) {
            return;
        }
        __syncwarp();
        if (lane == 0) {
            cuda::atomic_ref<int, cuda::thread_scope_device> completed(copied[source]);
            if (completed.fetch_add(1, cuda::memory_order_acq_rel) == stripes - 1) {
                completed.store(-1, cuda::memory_order_release);
            }
        }
    }
};

struct StoreFineProgress {
    StoreCallProgress block;
    const StorePartialWave& partial;
    int capacity;
    unsigned received = 0;

    __device__ void rowCopied(int block, int row, int lane, int source, int slot, int token, int topk) {
        if (partial.tiles != nullptr) {
            __syncwarp();
        }
        if (lane == 0) {
            if (partial.rows != nullptr) {
                partial.rows[row] = {source * capacity + slot, token, topk};
                ++received;
            }
            if (partial.tiles != nullptr) {
                const unsigned in_block = (row - block * partial.block_rows) / partial.tile_tokens;
                const size_t tile = static_cast<size_t>(block) * partial.tiles_per_block + in_block;
                cuda::atomic_ref<unsigned, cuda::thread_scope_device> ready(partial.tiles[tile]);
                if (ready.fetch_add(1, cuda::memory_order_acq_rel) == 0) {
                    atomicMax(partial.used_tiles + block, in_block + 1);
                }
            }
        }
    }
    __device__ void channelDone(int source, int, int stripes, int lane) {
        if (lane == 0 && received != 0) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> total(*partial.received);
            total.fetch_add(received, cuda::memory_order_relaxed);
            received = 0;
        }
        block.channelDone(source, 0, stripes, lane);
    }
};

template <bool kIndexed, typename Execution>
__device__ __forceinline__ StoreDispatchStatus acceptStoreSources(
    const StoreCallWave& w, const StoreDispatchWire& wire, const StoreReceiveOutput& output, StoreDispatchShare share,
    int first_rank, Execution execution) {
    if (w.transport.rank < w.transport.attention_ranks) {
        return StoreDispatchStatus::Success;
    }
    const size_t first = static_cast<size_t>(share.index) * execution.threads() + execution.thread();
    const size_t stride = static_cast<size_t>(share.count) * execution.threads();
    auto status = StoreDispatchStatus::Success;
    for (size_t rank = first_rank + first; rank < static_cast<size_t>(w.transport.ranks); rank += stride) {
        const uint64_t start = clock64();
        do {
            status = tryAcceptStoreSource<kIndexed>(w.transport, w.dispatch, wire, output, rank);
        } while (status == StoreDispatchStatus::Pending && clock64() - start < w.transport.timeout_cycles);
        if (status == StoreDispatchStatus::Pending) {
            status = storeDispatchFail(w.transport, StoreDispatchStatus::Timeout);
        }
        if (status != StoreDispatchStatus::Success) {
            break;
        }
    }
    const unsigned failed = __ballot_sync(kStoreWarpMask, status != StoreDispatchStatus::Success);
    if (failed != 0) {
        return static_cast<StoreDispatchStatus>(__shfl_sync(kStoreWarpMask, static_cast<int>(status), __ffs(failed) - 1));
    }
    return StoreDispatchStatus::Success;
}

template <ncclEpLayout_t kLayout, bool kStreaming, typename Execution>
__device__ __forceinline__ StoreDispatchStatus acceptStoreReturns(
    const StoreCallWave& w, StoreDispatchShare share, Execution execution) {
    if (w.transport.rank >= w.transport.sources() || nccl_ep::ll::isRankMasked(w.transport.rank_mask, w.transport.rank)) {
        return StoreDispatchStatus::Success;
    }
    const size_t first = static_cast<size_t>(share.index) * execution.threads() + execution.thread();
    const size_t stride = static_cast<size_t>(share.count) * execution.threads();
    auto status = StoreDispatchStatus::Success;
    for (size_t rank = w.transport.attention_ranks + first; rank < static_cast<size_t>(w.transport.ranks);
         rank += stride) {
        const uint64_t start = clock64();
        do {
            status = tryAcceptStoreReturn<kLayout, kStreaming>(w.transport, w.dispatch, w.buffers, w.returned, rank);
        } while (status == StoreDispatchStatus::Pending && clock64() - start < w.transport.timeout_cycles);
        if (status == StoreDispatchStatus::Pending) {
            status = storeDispatchFail(w.transport, StoreDispatchStatus::Timeout);
        }
        if (status != StoreDispatchStatus::Success) {
            break;
        }
    }
    const unsigned failed = __ballot_sync(kStoreWarpMask, status != StoreDispatchStatus::Success);
    if (failed != 0) {
        return static_cast<StoreDispatchStatus>(__shfl_sync(kStoreWarpMask, static_cast<int>(status), __ffs(failed) - 1));
    }
    return StoreDispatchStatus::Success;
}

template <ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, bool kIndexed, bool kTrackRecv, int kTopK, typename Weight,
          typename Execution>
__device__ __forceinline__ StoreDispatchStatus receiveStoreForPlan(
    const ncclEpDevHandle& d, const StoreCallWave& wave, const StoreDispatchWire& wire,
    const StoreReceiveOutput& output, StoreDispatchShare share, uint64_t sequence, Execution execution) {
    if constexpr (kTrackRecv && kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        // AFD still exposes empty receive metadata for ranks outside its source prefix.
        if (wave.transport.attention_ranks != 0) {
            const auto status = acceptStoreSources<kIndexed>(
                wave, wire, output, share, wave.transport.sources(), execution);
            if (status != StoreDispatchStatus::Success) {
                return status;
            }
        }
        const auto partial = bindStorePartialWave(d, sequence);
        StoreFineProgress progress{{wave.dispatch.recv_copied}, partial, wave.transport.capacity};
        return receiveReadyStoreSources<kRecipe, kIndexed, kTopK, Weight>(
            wave.transport, wave.dispatch, wire, output, share, progress, execution);
    } else {
        const auto status = acceptStoreSources<kIndexed>(wave, wire, output, share, 0, execution);
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
        if constexpr (kTrackRecv) {
            const auto partial = bindStorePartialWave(d, sequence);
            StoreFineProgress progress{{wave.dispatch.recv_copied}, partial, wave.transport.capacity};
            return receiveStoreShare<kLayout, kRecipe, kIndexed, kTopK, Weight>(
                wave.transport, wave.dispatch, wire, output, share, progress, execution);
        } else {
            StoreCallProgress progress{wave.dispatch.recv_copied};
            return receiveStoreShare<kLayout, kRecipe, kIndexed, kTopK, Weight>(
                wave.transport, wave.dispatch, wire, output, share, progress, execution);
        }
    }
}

template <typename Execution>
__device__ __forceinline__ size_t storeCallScratchOffset(const ncclEpDevHandle& d, Execution execution) {
    const unsigned first = (threadIdx.x - execution.thread()) / kWarpSize;
    const size_t stride = d.lsa_shared_stride_per_warp == 0 ? kStoreTmaBytesPerWarp : d.lsa_shared_stride_per_warp;
    return first * stride;
}

template <typename Execution>
__device__ __forceinline__ uint8_t* storeCallScratch(const ncclEpDevHandle& d, Execution execution) {
    extern __shared__ __align__(16) uint8_t ncclEpStoreScratch[];
    return ncclEpStoreScratch + storeCallScratchOffset(d, execution);
}

// A placed SIMT group shares a quantized row only if the whole row fits
// its scratch window. Smaller groups quantize directly into each peer slot.
template <typename Execution>
__device__ __forceinline__ bool stageLsaSimtRow(const ncclEpDevHandle& d, Execution execution) {
    const size_t stride = d.lsa_shared_stride_per_warp == 0 ? kStoreTmaBytesPerWarp : d.lsa_shared_stride_per_warp;
    return d.dispatch_shared_memory_bytes != 0 &&
        (!Execution::kPlaced || execution.threads() >= d.threads_per_cta ||
         (execution.threads() / kWarpSize) * stride >= d.dispatch_shared_memory_bytes);
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, ncclDataType_t kType, ncclEpDispQuant_t kRecipe, bool kNvlinkOnly,
          bool kTrackRecv, typename Execution>
__device__ __forceinline__ ncclResult_t callStoreDispatchReceive(
    const ncclEpDevHandle& d, const uint64_t* mask, void* input, StoreDispatchShare share, Execution execution) {
    StoreDispatchWire wire{};
    const int scale_bytes = d.scales_per_token * ncclTypeSize(d.scale_datatype);
    const bool rank_header = kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR && d.dispatch_algo != LlDispatchAlgo::kGeneral;
    const bool valid = rank_header ?
        makeStoreDispatchWire<NCCL_EP_LAYOUT_RANK_MAJOR, kRecipe, kType, kWidth, kTopK>(
            d.max_tokens_per_rank, scale_bytes, wire) :
        makeStoreDispatchWire<kLayout, kRecipe, kType, kWidth, kTopK>(d.max_tokens_per_rank, scale_bytes, wire);
    wire.rank_header = rank_header;
    // Hierarchy stages its own fixed BF16 row, with sizes validated by
    // the hierarchy planner. It never consumes the generic wire layout.
    if (!kStoreHierarchyOnly && !valid) {
        return ncclInvalidArgument;
    }
    constexpr bool kDirectDispatch = kOperation == NCCL_EP_DEV_DISPATCH && kNvlinkOnly;
    constexpr bool kHierarchy = !kNvlinkOnly && !kTrackRecv && !Execution::kPlaced &&
        kLayout == NCCL_EP_LAYOUT_RANK_MAJOR && kRecipe == NCCL_EP_DISP_QUANT_NONE && kType == ncclBfloat16 &&
        storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL);
    if constexpr (kStoreHierarchyOnly && !kHierarchy) {
        return ncclInvalidUsage;
    }
    extern __shared__ __align__(16) uint8_t ncclEpStoreScratch[];
    return runStoreCall<kOperation, kDirectDispatch, kTrackRecv, kStoreReturnUnselected>(
        d, share, execution, [&](const StoreCallWave& w, unsigned slot, StoreRoleState& gate, uint64_t generation) {
        if constexpr (kOperation == NCCL_EP_DEV_DISPATCH) {
            const size_t worker = static_cast<size_t>(share.index) * execution.threads() + execution.thread();
            const size_t workers = static_cast<size_t>(share.count) * execution.threads();
            if (worker == 0) {
                *w.has_expert_mask = mask != nullptr;
            }
            if (mask != nullptr) {
                const size_t words = (static_cast<size_t>(d.num_experts) + 63) / 64;
                for (size_t i = worker; i < words; i += workers) {
                    w.expert_mask[i] = mask[i];
                }
            }
            const StoreDispatchInput token_input{d.routing.topk_idx, d.topk_weights,
                static_cast<const uint8_t*>(input == nullptr ? d.dispatch_in.base : input),
                static_cast<const uint8_t*>(d.dispatch_in_scales), mask, d.routing.num_tokens,
                d.dispatch_round_scale != 0};
            if constexpr (kHierarchy) {
                if (kStoreHierarchyOnly || d.dispatch_algo == LlDispatchAlgo::kHierarchical) {
                    return sendStoreHierarchy<kWidth, kTopK, Index, Weight>(
                        d.hierarchy, w.transport, w.dispatch, token_input, bindStoreReceive(d, slot), share,
                        generation - 1, ncclEpStoreScratch, d.lsa_shared_stride_per_warp != 0, orderedStoreHierarchy(d),
                        d.waves_in_flight > 1, [&](bool parallel_local) {
                            return (parallel_local && !orderedStoreHierarchy(d)) ||
                                synchronizeStoreChannels(w.transport, gate, share, execution);
                        });
                }
            }
            if constexpr (kDirectDispatch) {
                if (d.variant.records_dst && share.index == 0) {
                    sendLsaTotals(d, w.transport, (generation - 1) & 1u, execution.thread(), execution.threads());
                }
                if constexpr (!Execution::kPlaced && kLayout == NCCL_EP_LAYOUT_RANK_MAJOR &&
                              nccl_ep::ll::ll_lsa_cft_inline_counted_shape(kTopK) &&
                              (kRecipe == NCCL_EP_DISP_QUANT_FWD || (kRecipe == NCCL_EP_DISP_QUANT_NONE &&
                               (kType == ncclBfloat16 || kType == ncclFloat16))) &&
                              storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS,
                                                  NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT)) {
                    if (d.variant.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT) {
                        return sendCompactCftLsa<Index, Weight, kWidth, kTopK, kType, kRecipe>(
                            d, w.transport, w.dispatch, wire, token_input, share, slot, execution);
                    }
                }
                if constexpr (!Execution::kPlaced && kLayout == NCCL_EP_LAYOUT_RANK_MAJOR &&
                              (kRecipe == NCCL_EP_DISP_QUANT_FWD || (kRecipe == NCCL_EP_DISP_QUANT_NONE &&
                               (kType == ncclBfloat16 || kType == ncclFloat16))) &&
                              storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA)) {
                    if (d.dispatch_algo == LlDispatchAlgo::kCftRmLsa) {
                        return sendLsaCft<Index, Weight, kWidth, kTopK, kType, kRecipe>(
                            d, w.transport, w.dispatch, wire, token_input, share, slot,
                            [](StoreDispatchShare, int, int) {});
                    }
                }
                constexpr bool kForwardCft = kRecipe == NCCL_EP_DISP_QUANT_FWD && kType == ncclUint8 &&
                    generalCftScaleBytes(kWidth) != 0;
                constexpr bool kPlainCft = kRecipe == NCCL_EP_DISP_QUANT_NONE &&
                    (kType == ncclBfloat16 || kType == ncclFloat16);
                if constexpr (!Execution::kPlaced && (kPlainCft || kForwardCft) &&
                              storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS,
                                                  NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT)) {
                    if (d.variant.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT) {
                        return sendCountedDispatch<false, kForwardCft, Index, Weight, kWidth, kTopK, kLayout>(
                            w.transport, w.dispatch, wire, token_input, share, {}, execution, [](int) {});
                    }
                }
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT)) {
                    if (d.dispatch_algo == LlDispatchAlgo::k2SidedRmLsa) {
                        if (nccl_ep::ll::isRankMasked<true>(w.transport.rank_mask, w.transport.rank)) {
                            return StoreDispatchStatus::Success;
                        }
                        auto dispatch = w.dispatch;
                        dispatch.sent = dispatch.expected;
                        uint8_t* quantized = nullptr;
                        if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
                            if (stageLsaSimtRow(d, execution)) {
                                quantized = storeCallScratch(d, execution);
                            }
                        }
                        return sendLsaSimt<Index, Weight, kWidth, kType, kTopK, kRecipe>(
                            w.transport, dispatch, wire, token_input, share, execution, [](int) {}, quantized,
                            d.variant.records_dst ? dispatch.destinations : nullptr);
                    }
                }
                if constexpr (!Execution::kPlaced &&
                              storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA)) {
                    if (d.dispatch_algo == LlDispatchAlgo::k2SidedRmLsaTma) {
                        if (nccl_ep::ll::isRankMasked<true>(w.transport.rank_mask, w.transport.rank)) {
                            return StoreDispatchStatus::Success;
                        }
                        auto dispatch = w.dispatch;
                        dispatch.sent = dispatch.expected;
                        return sendLsaTma<Index, Weight, kTopK, kWidth, kRecipe>(
                            w.transport, dispatch, wire, token_input, share, d.dev_slot.dispatch_stages,
                            execution, [](int, int) {}, d.tma_quant_warps,
                            d.variant.records_dst ? dispatch.destinations : nullptr);
                    }
                }
                return sendStoreNvlinkShare<Index, Weight, kLayout, kRecipe, kTopK>(
                    w.transport, w.dispatch, wire, token_input, share, execution);
            } else {
                auto status = stageStoreDispatchShare<Index, Weight, kLayout, kRecipe, kTopK, kNvlinkOnly>(
                    w.transport, w.dispatch, wire, token_input, share, execution);
                if (status != StoreDispatchStatus::Success && execution.thread() % kWarpSize == 0) {
                    storeDispatchFail(w.transport, status);
                }
                if (!storeCallBarrier(w.transport, gate, generation, share.count, execution)) {
                    return StoreDispatchStatus::GroupFailed;
                }
                return sendStoreDispatchShare<kRecipe, kTopK, kNvlinkOnly>(
                    w.transport, w.dispatch, wire, token_input, share, execution);
            }
        } else {
            auto output = bindStoreReceive(d, slot);
            output.expert_mask = static_cast<uint64_t*>(input);
            if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR &&
                          storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS,
                                              NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT)) {
                if (d.variant.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT) {
                    output.self_milestones = w.lifetime.milestones;
                }
            }
            const size_t worker = static_cast<size_t>(share.index) * execution.threads() + execution.thread();
            const size_t workers = static_cast<size_t>(share.count) * execution.threads();
            if constexpr (kHierarchy) {
                if (kStoreHierarchyOnly || d.dispatch_algo == LlDispatchAlgo::kHierarchical) {
                    const auto status = receiveStoreHierarchy<kWidth, kTopK, Weight>(
                        d.hierarchy, w.transport, w.dispatch, output, share, generation - 1, ncclEpStoreScratch);
                    if (output.expert_mask == nullptr) {
                        return status;
                    }
                    if (status != StoreDispatchStatus::Success && execution.thread() % kWarpSize == 0) {
                        storeDispatchFail(w.transport, status);
                    }
                    // Only mask callers need this join. Dispatch has already
                    // released any aliased input mask and cleared stale IDs.
                    output.skip_stale_fill = true;
                    clearStoreReceiveOutput<kLayout>(w.transport, output, kTopK, worker, workers);
                    if (!storeCallBarrier(w.transport, gate, generation, share.count, execution)) {
                        return StoreDispatchStatus::GroupFailed;
                    }
                    const int offset = output.expert_id_kind == NCCL_EP_EXPERT_ID_GLOBAL ?
                        d.rank * d.num_local_experts : 0;
                    for (int source = share.index; source < d.num_ranks; source += share.count) {
                        const size_t first = size_t(source) * d.max_tokens_per_rank * kTopK;
                        const int entries = w.dispatch.source_info[source] * kTopK;
                        for (int i = execution.thread(); i < entries; i += execution.threads()) {
                            const int local = output.experts[first + i] - offset;
                            if (local >= 0) {
                                markStoreReceivedExpert(output.expert_mask, local);
                            }
                        }
                    }
                    return status;
                }
            }
            // The caller may reuse Dispatch's mask buffer for Recv's output mask.
            if (output.expert_mask != nullptr && !waitStoreCall(w.transport, [&] {
                    return (loadStoreWave(w.lifetime) & kStoreDispatchSubmitted) != 0;
                }, execution)) {
                return StoreDispatchStatus::GroupFailed;
            }
            output.fill_rank_tail = kLayout == NCCL_EP_LAYOUT_RANK_MAJOR && !output.skip_stale_fill;
            clearStoreReceiveOutput<kLayout>(w.transport, output, kTopK, worker, workers);
            if ((kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR || output.expert_mask != nullptr) &&
                !storeCallBarrier(w.transport, gate, generation, share.count, execution)) {
                return StoreDispatchStatus::GroupFailed;
            }
            if (d.recv_out_policy == NCCL_EP_DEV_RECV_OUT_INDEXED) {
                return receiveStoreForPlan<kLayout, kRecipe, true, kTrackRecv, kTopK, Weight>(
                    d, w, wire, output, share, generation - 1, execution);
            }
            return receiveStoreForPlan<kLayout, kRecipe, false, kTrackRecv, kTopK, Weight>(
                d, w, wire, output, share, generation - 1, execution);
        }
    });
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, ncclDataType_t kType, bool kNvlinkOnly, bool kTrackRecv, typename Execution>
__device__ __forceinline__ ncclResult_t selectStoreDispatchRecipe(
    const ncclEpDevHandle& d, const uint64_t* mask, void* input, StoreDispatchShare share, Execution execution) {
    if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_RECIPES, NCCL_EP_DISP_QUANT_NONE)) {
        if (d.dispatch_quant == NCCL_EP_DISP_QUANT_NONE) {
            return callStoreDispatchReceive<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType,
                NCCL_EP_DISP_QUANT_NONE, kNvlinkOnly, kTrackRecv>(d, mask, input, share, execution);
        }
    }
    if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_RECIPES, NCCL_EP_DISP_QUANT_FWD)) {
        if (d.dispatch_quant == NCCL_EP_DISP_QUANT_FWD) {
            return callStoreDispatchReceive<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType,
                NCCL_EP_DISP_QUANT_FWD, kNvlinkOnly, kTrackRecv>(d, mask, input, share, execution);
        }
    }
    if constexpr (kType == ncclBfloat16 && kWidth % nccl_ep::ll::ds_fp8::kElementsPerWarp == 0 &&
                  storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_RECIPES, NCCL_EP_DISP_QUANT_DS_FP8E3M4)) {
        if (d.dispatch_quant == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
            return callStoreDispatchReceive<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType,
                NCCL_EP_DISP_QUANT_DS_FP8E3M4, kNvlinkOnly, kTrackRecv>(d, mask, input, share, execution);
        }
    }
    return ncclInvalidArgument;
}

__device__ __forceinline__ StoreReturnInput bindStoreReturn(
    const ncclEpDevHandle& d, unsigned slot, const void* input) {
    const size_t offset = slot * d.wave_window_strides.return_in_slot_bytes;
    const auto* bound = static_cast<const uint8_t*>(d.return_in.base) + offset;
    const auto* rows = input == nullptr ? bound : static_cast<const uint8_t*>(input);
    return {rows, storeWaveOutput(d.return_in_scales, slot, storeLogicalRows(d)),
            rows == bound ? d.return_in.window : ncclWindow_t{}, offset};
}

// Each Combine CTA independently acquires the Return publications. Unlike
// Universal STORE, LSA never clears a flag while another CTA may still poll it.
template <typename Execution>
__device__ __forceinline__ bool waitLsaReturns(const StoreCallWave& wave, Execution execution) {
    const auto& transport = wave.transport;
    const uint64_t start = clock64();
    bool ready = true;
    for (int peer = execution.thread(); peer < transport.ranks; peer += execution.threads()) {
        const auto* flag = reinterpret_cast<const uint32_t*>(wave.buffers.flags + peer);
        while (ld_relaxed_sys_global(flag) == 0) {
            if (clock64() - start >= transport.timeout_cycles) {
                storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                ready = false;
                break;
            }
        }
    }
    if (execution.thread() < transport.ranks) {
        memory_fence_acquire_sys();
    }
    return execution.sync_all(ready);
}

// As in syncAndSendFinishLsa, the last warp elects one CTA to signal every
// peer. Fold the worker status into the election's first barrier. A failed
// worker never contributes to the arrival count.
template <typename Execution>
__device__ __forceinline__ StoreDispatchStatus finishLsaReturn(
    const StoreCallWave& wave, int* arrived, int workers, StoreDispatchStatus sent, Execution execution) {
    if (!execution.sync_all(sent == StoreDispatchStatus::Success)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (execution.thread() >= execution.threads() - kWarpSize) {
        const int lane = execution.thread() % kWarpSize;
        const int previous = lane == 0 ? atomic_add_release_global(arrived, 1) : 0;
        if (__shfl_sync(kStoreWarpMask, previous, 0) == workers - 1) {
            memory_fence_acquire_gpu();
            __syncwarp();
            memory_fence_release_sys();
            const auto& transport = wave.transport;
#pragma unroll 1
            for (int peer = lane; peer < transport.ranks; peer += kWarpSize) {
                nccl_ep::ll::sendRankFinishFlagLsa(
                    peer, transport.rank, wave.buffers.flags, wave.buffers.flags_offset,
                    transport.rank_mask, transport.windows, transport.comm);
            }
            if (lane == 0) {
                *arrived = 0;
            }
        }
    }
    execution.sync();
    return StoreDispatchStatus::Success;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, ncclDataType_t kType,
          bool kPrepared = false, ncclEpLayout_t kLayout = NCCL_EP_LAYOUT_RANK_MAJOR, typename Weight = float,
          typename Execution>
__device__ __forceinline__ StoreDispatchStatus runLsaTwoSided(
    const ncclEpDevHandle& d, const StoreCallWave& wave, unsigned bank, void* input,
    StoreDispatchShare share, Execution execution) {
    namespace smem = nccl_ep::ll::combine_smem;
    constexpr int kBytes = ncclTypeSize(kType);
    constexpr int kUnrolls = smem::recv_unrolls(kWidth, kBytes);
    auto* scratch = storeCallScratch(d, execution);
    const auto& transport = wave.transport;
    if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
        if (share.index == 0) {
            const auto idle = bindStoreChannelWave(d, bank ^ 1U);
            nccl_ep::ll::cleanNextRecvCntBufStrided(
                idle.buffers.flags, transport.ranks, execution.thread(), execution.threads());
        }
        StoreChannelPartition partition;
        if constexpr (kPrepared) {
            partition = {d.dev_slot.return_channels_per_worker, d.dev_slot.return_warps_per_channel, d.num_experts};
        } else {
            partition = partitionStoreReturnChannels(transport, share, execution.threads() / kWarpSize);
        }
        const auto sent = returnStoreChannels<kWidth, kTopK, kType, true, true, kLayout>(
            transport, wave.dispatch, wave.buffers, wave.returned, bindStoreReturn(d, 0, input),
            share, partition, scratch, execution);
        const auto local = bank * (d.dev_slot.local_stride_bytes / sizeof(int));
        return finishLsaReturn(wave, d.combine.combineSync + local, share.count, sent, execution);
    } else {
        if (!waitLsaReturns(wave, execution)) {
            return StoreDispatchStatus::GroupFailed;
        }
        const StoreCombineInput combine{d.routing.topk_idx, d.topk_weights,
            *wave.has_expert_mask ? wave.expert_mask : nullptr, d.routing.num_tokens, 0};
        const auto select_peer = [&](int token, int lane) {
            const int peer = storeCombinePeer<Index, kTopK>(transport, combine, token, lane);
            if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                return nccl_ep::ll::warpFirstTopKOccurence(peer, 1, lane);
            }
            return peer;
        };
        const auto find_row = [&](int token, int route, int) {
            const size_t index = static_cast<size_t>(token) * kTopK + route;
            return wave.buffers.receive + index * smem::none_slot_bytes(kWidth, kBytes);
        };
        void* output = input == nullptr ? d.combine_out.base : input;
        fence_proxy_async_global();
        combineStoreRowsTma<kWidth, kTopK, kType, kUnrolls, kLayout, Weight>(
            scratch, output, combine.tokens, share, execution, select_peer, find_row, combine.weights);
        execution.sync();
    }
    return StoreDispatchStatus::Success;
}

static constexpr bool kOrderedGeneralCftDispatch =
    storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT);

static constexpr bool kOrderedCountedCombine =
#if defined(NCCL_EP_DEV_COMBINE_ALGOS) && !defined(NCCL_EP_DEVICE_API_DEBUG)
    storeChoiceFixed(NCCL_EP_DEV_COMBINE_ALGOS, NCCL_EP_DEV_COMBINE_ALGO_CFT_RM);
#else
    false;
#endif

static constexpr bool kCompileCountedCombine =
#if defined(NCCL_EP_DEV_COMBINE_ALGOS)
    storeChoiceCompiled(NCCL_EP_DEV_COMBINE_ALGOS, NCCL_EP_DEV_COMBINE_ALGO_CFT_RM);
#else
    true;
#endif

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, ncclDataType_t kType,
          bool kOrdered, bool kPreparedPartition, typename Execution>
__device__ __forceinline__ StoreDispatchStatus runCountedReturnCombine(
    const ncclEpDevHandle& d, const StoreCallWave& wave, uint64_t sequence, unsigned slot, void* input,
    StoreDispatchShare share, Execution execution) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    const unsigned banks = kOrdered ? kStoreMaxWaves : d.store->banks;
    const unsigned bank = storeSlot(sequence, banks);
    const auto args = countedCombineArgs(d.cft[bank], d.counted_combine);
    extern __shared__ __align__(1024) uint8_t ncclEpCountedScratch[];
    if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
        StoreChannelPartition partition;
        if constexpr (kPreparedPartition) {
            partition = {d.dev_slot.return_channels_per_worker, d.dev_slot.return_warps_per_channel, d.num_experts};
        } else {
            partition = partitionStoreReturnChannels(wave.transport, share, execution.threads() / kWarpSize);
        }
        const int warp = __shfl_sync(kStoreWarpMask, execution.thread() / kWarpSize, 0);
        const int lane = get_lane_id();
        returnCountedChannels<kWidth, kTopK, kType, kOrdered>(
            wave.transport, wave.dispatch, bindStoreReturn(d, slot, input), args, share, partition, ncclEpCountedScratch,
            warp, lane);
        return StoreDispatchStatus::Success;
    } else {
        // All workers join arrival and reduction. For ordered direct
        // output the caller also has readers through ReleaseMetadata.
        auto& stage = d.dev_slot.control->waves[bank].stage[kOperation];
        const uint64_t generation = sequence / banks + 1;
        return combineCountedChannels<kWidth, kTopK, Index, kType>(
            wave.transport, wave.dispatch, args, share, static_cast<const Index*>(d.routing.topk_idx),
            !(kOrdered && kOrderedGeneralCftDispatch) && *wave.has_expert_mask ? wave.expert_mask : nullptr,
            d.routing.num_tokens, input == nullptr ? d.combine_out.base : input, ncclEpCountedScratch,
            generation, kOrdered && d.zero_copy,
            [&] { return synchronizeStoreChannels(wave.transport, stage, share, execution); });
    }
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

// The dispatcher's (rank, slot) pair names a row of the peer's registered
// Return input. No payload is staged for a pull. Return publishes readiness,
// Combine retires the reads before that input can be reused.
template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Execution>
__device__ __forceinline__ StoreDispatchStatus runLsaPull(
    const ncclEpDevHandle& d, const StoreCallWave& wave, unsigned bank, void* input,
    StoreDispatchShare share, Execution execution) {
    const auto& transport = wave.transport;
    const int thread = execution.thread();
    const int threads = execution.threads();
    if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
        if (share.index == 0) {
            auto* idle = lsaBankWords(d, bank ^ 1U, d.combine.recvFlagOff);
            nccl_ep::ll::cleanNextRecvCntBufStrided(idle, transport.ranks, thread, threads);
            execution.sync();
            if (thread < kWarpSize) {
                memory_fence_release_sys();
                for (int peer = thread; peer < transport.ranks; peer += kWarpSize) {
                    nccl_ep::ll::sendRankFinishFlagLsa(peer, transport.rank, wave.buffers.flags,
                        wave.buffers.flags_offset, transport.rank_mask, transport.windows, transport.comm);
                }
            }
        }
    } else {
        if (!waitLsaReturns(wave, execution)) {
            return StoreDispatchStatus::GroupFailed;
        }
        constexpr int kBytes = ncclTypeSize(ncclBfloat16);
        constexpr int kUnrolls = nccl_ep::ll::combine_smem::recv_unrolls(kWidth, kBytes);
        const auto* destinations = lsaLocalWords(d, bank, d.dst_info);
        const auto select_peer = [&](int token, int route) {
            return route < kTopK ? destinations[(static_cast<size_t>(token) * kTopK + route) * 2] : -1;
        };
        const auto find_row = [&](int token, int route, int peer) {
            const size_t index = static_cast<size_t>(token) * kTopK + route;
            const size_t row = static_cast<size_t>(transport.rank) * transport.capacity + destinations[index * 2 + 1];
            // Pull preparation requires the whole communicator to be one LSA team.
            return static_cast<const uint8_t*>(ncclGetLsaPointer(d.return_in.window, row * kWidth * kBytes, peer));
        };
        fence_proxy_async_global();
        combineStoreRowsTma<kWidth, kTopK, ncclBfloat16, kUnrolls>(
            storeCallScratch(d, execution), input == nullptr ? d.combine_out.base : input, d.routing.num_tokens,
            share, execution, select_peer, find_row);

        // Like combine_kernel_impl_1sided_lsa, only count retired reads.
        // Every CTA has consumed its TMA loads before signaling arrival.
        execution.sync();
        __shared__ bool last_reader;
        if (thread == 0) {
            auto* arrived = lsaLocalWords(d, bank, d.combine.combineSync);
            last_reader = atomicAdd(arrived, 1) + 1 == share.count;
            if (last_reader) {
                *arrived = 0;
            }
        }
        execution.sync();
        auto* done = lsaBankWords(d, bank, d.combine.readDoneOffBase);
        if (last_reader && thread < kWarpSize) {
            const size_t offset = bank * d.dispatch.payloadSlotStride + d.combine.readDoneOffBase;
            for (int peer = thread; peer < transport.ranks; peer += kWarpSize) {
                nccl_ep::ll::sendRankFinishFlagLsa(peer, transport.rank, done, offset,
                    transport.rank_mask, transport.windows, transport.comm);
            }
        }
        // The caller joins the Combine workers. Poll each peer only once.
        const uint64_t start = clock64();
        for (int peer = share.index * threads + thread; peer < transport.ranks; peer += share.count * threads) {
            while (ld_relaxed_sys_global(reinterpret_cast<const uint32_t*>(done + peer)) == 0) {
                if (clock64() - start >= transport.timeout_cycles) {
                    return storeDispatchFail(transport, StoreDispatchStatus::Timeout);
                }
            }
        }
    }
    return StoreDispatchStatus::Success;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, bool kAuto, bool kPrepared,
          typename Execution>
__device__ __forceinline__ StoreDispatchStatus runLsaPullOrAuto(
    const ncclEpDevHandle& d, const StoreCallWave& wave, unsigned bank, void* input,
    StoreDispatchShare share, Execution execution) {
    if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
        // The next round can pull even when the current one pushes.
        if (share.index == 0) {
            auto* idle = lsaBankWords(d, bank ^ 1U, d.combine.readDoneOffBase);
            nccl_ep::ll::cleanNextRecvCntBufStrided(idle, d.num_ranks, execution.thread(), execution.threads());
        }
    }
    if constexpr (kAuto) {
        if (*lsaLocalWords(d, bank, d.want_1sided) == 0) {
            return runLsaTwoSided<kOperation, kWidth, kTopK, Index, ncclBfloat16, kPrepared>(
                d, wave, bank, input, share, execution);
        }
    }
    return runLsaPull<kOperation, kWidth, kTopK>(d, wave, bank, input, share, execution);
}

template <bool kGin = false, typename Execution>
__device__ __forceinline__ StoreDispatchStatus waitUniversalStoreChannels(
    const StoreCallWave& wave, StoreDispatchShare share, StoreChannelPartition partition, StoreRoleState& stage,
    Execution execution);

template <int kWidth, int kTopK, typename Index, ncclDataType_t kType, typename Execution>
__device__ __forceinline__ void combineStoreChannels(
    const StoreCallWave& wave, const StoreCombineInput& input, void* output,
    StoreDispatchShare share, uint8_t* scratch, Execution execution);

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, ncclDataType_t kType, ncclEpCombQuant_t kRecipe, bool kStreaming, typename Execution>
__device__ __forceinline__ ncclResult_t callStorePeerReturnCombine(
    const ncclEpDevHandle& d, void* input, StoreDispatchShare share, Execution execution) {
    using Wire = StoreCombineWire<kType, kRecipe, kWidth>;
    constexpr bool kFinishReturn = kOperation == NCCL_EP_DEV_RETURN && !kStreaming && !Wire::kNvfp4 &&
                                   kLayout == NCCL_EP_LAYOUT_RANK_MAJOR;
    constexpr auto kReturnForm = kOperation == NCCL_EP_DEV_RETURN && kStreaming ? kStoreReturnWholeWave
                                                                               : kStoreReturnUnselected;
    return runStoreCall<kOperation, kFinishReturn, false, kReturnForm>(
        d, share, execution, [&](const StoreCallWave& w, unsigned slot, StoreRoleState&, uint64_t) {
        auto* scratch = w.buffers.combine_tma ? reinterpret_cast<StoreTmaScratch*>(storeCallScratch(d, execution))
                                              : nullptr;
        if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
            return returnStoreShare<Wire, kLayout, kTopK, kStreaming>(
                w.transport, w.dispatch, w.buffers, w.returned, bindStoreReturn(d, slot, input),
                share, scratch, execution);
        } else {
            if (w.returned.peer_flags == nullptr) {
                const auto status = acceptStoreReturns<kLayout, kStreaming>(w, share, execution);
                if (status != StoreDispatchStatus::Success) {
                    return status;
                }
            }
            const StoreCombineInput combine{d.routing.topk_idx, d.topk_weights,
                *w.has_expert_mask ? w.expert_mask : nullptr, d.routing.num_tokens,
                static_cast<int>(d.store->combine_warps_per_token)};
            return combineStoreShare<Wire, kType, kLayout, Index, Weight, kTopK>(
                w.transport, w.buffers, w.returned, combine,
                static_cast<uint8_t*>(input == nullptr ? d.combine_out.base : input), share, scratch, execution);
        }
    });
}

// A whole-role call covers all channels even when preparation planned
// multiple workers. Otherwise the caller chooses only the CTA width.
__device__ __forceinline__ int hierarchyChannels(const ncclEpDevHandle& d, StoreDispatchShare share, bool send) {
    return share.count == 1 ? d.num_experts : (send ? d.hierarchy.return_channels : d.hierarchy.combine_channels);
}

__device__ __forceinline__ StoreChannelPartition hierarchyPartition(
    const ncclEpDevHandle& d, StoreDispatchShare share, int warps, bool send) {
    const int groups = min(warps, hierarchyChannels(d, share, send));
    return {groups, warps / groups, d.num_experts};
}

// Match Host's one channel per group when all channels fit. Smaller
// placements retain the strided loop, including its per-channel fences
// and publisher. Do not carry that loop's state across every GIN put.
template <bool kSinglePass, int kWidth, int kTopK, ncclDataType_t kType, typename Execution>
__device__ __forceinline__ ncclResult_t callStoreHierarchyReturn(
    const ncclEpDevHandle& d, void* input, StoreDispatchShare share, Execution execution) {
    return runStoreCall<NCCL_EP_DEV_RETURN, false, false, kStoreReturnUnselected, kSinglePass>(
        d, share, execution, [&](const StoreCallWave& w, unsigned slot, StoreRoleState&, uint64_t) {
            const auto partition = hierarchyPartition(d, share, execution.threads() / kWarpSize, true);
            return returnStoreChannels<kWidth, kTopK, kType, true, false, NCCL_EP_LAYOUT_RANK_MAJOR, true, kSinglePass>(
                w.transport, w.dispatch, w.buffers, w.returned, bindStoreReturn(d, slot, input),
                share, partition, storeCallScratch(d, execution), execution);
        });
}

template <int kWidth, int kTopK, ncclDataType_t kType, typename Execution>
static __device__ __noinline__ ncclResult_t callStoreStridedHierarchyReturn(
    const ncclEpDevHandle& d, void* input, StoreDispatchShare share, Execution execution) {
    return callStoreHierarchyReturn<false, kWidth, kTopK, kType>(d, input, share, execution);
}

// A full-tile hierarchy normally uses the channel pipeline. When the
// prepared scratch cannot fit, keep the peer protocol callable without
// extending its register lifetimes into that pipeline.
template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, ncclDataType_t kType, ncclEpCombQuant_t kRecipe, bool kStreaming, typename Execution>
static __device__ __noinline__ ncclResult_t callStorePeerFallback(
    const ncclEpDevHandle& d, void* input, StoreDispatchShare share, Execution execution) {
    return callStorePeerReturnCombine<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType, kRecipe, kStreaming>(
        d, input, share, execution);
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, ncclDataType_t kType, ncclEpCombQuant_t kRecipe, bool kStreaming, typename Execution>
__device__ __forceinline__ ncclResult_t callStoreReturnCombine(
    const ncclEpDevHandle& d, void* input, StoreDispatchShare share, Execution execution) {
    using Wire = StoreCombineWire<kType, kRecipe, kWidth>;
    namespace smem = nccl_ep::ll::combine_smem;
    constexpr int kBytes = ncclTypeSize(kType);
    constexpr bool kCompleteTiles = smem::recv_unrolls(kWidth, kBytes) > 0 &&
        smem::recv_padded_hidden_int4(kWidth, kBytes) * sizeof(int4) == kWidth * kBytes &&
        smem::padded_hidden_int4(kWidth, kBytes) * sizeof(int4) == kWidth * kBytes;
    if constexpr (!kStreaming && kRecipe == NCCL_EP_COMB_QUANT_NONE && kLayout == NCCL_EP_LAYOUT_RANK_MAJOR &&
                  kCompleteTiles) {
        if (d.dispatch_algo == LlDispatchAlgo::kHierarchical && d.lsa_shared_stride_per_warp != 0) {
            const int warps = execution.threads() / kWarpSize;
            constexpr int kGroupWarps = smem::recv_decode_warps_at(
                kWidth, kBytes, universalStoreRecvUnrolls(kWidth, kBytes)) + smem::kNumRecvTmaWarps;
            const size_t bytes = kOperation == NCCL_EP_DEV_RETURN ?
                warps * smem::send_warp_smem_bytes_lsa(kWidth, kBytes) :
                min(smem::max_recv_groups(kBytes), warps / kGroupWarps) * smem::recv_group_smem_bytes_lsa(kWidth, kBytes);
            if (get_dynamic_smem_size() < storeCallScratchOffset(d, execution) + bytes) {
                return ncclInvalidUsage;
            }
            if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
                if constexpr (kStoreHierarchyOnly && !Execution::kPlaced) {
                    if (orderedStoreHierarchy(d) && hierarchyChannels(d, share, true) <= warps) {
                        return callStoreHierarchyReturn<true, kWidth, kTopK, kType>(d, input, share, execution);
                    }
                    return callStoreStridedHierarchyReturn<kWidth, kTopK, kType>(d, input, share, execution);
                }
                return callStoreHierarchyReturn<false, kWidth, kTopK, kType>(d, input, share, execution);
            } else {
                return runStoreCall<kOperation, false, false, kStoreReturnUnselected>(
                    d, share, execution, [&](const StoreCallWave& w, unsigned, StoreRoleState& stage, uint64_t) {
                        const auto partition = hierarchyPartition(d, share, warps, false);
                        auto* scratch = storeCallScratch(d, execution);
                        const auto status = waitUniversalStoreChannels<true>(w, share, partition, stage, execution);
                        if (status == StoreDispatchStatus::Success && share.index < d.routing.num_tokens) {
                            const StoreCombineInput combine{d.routing.topk_idx, d.topk_weights,
                                *w.has_expert_mask ? w.expert_mask : nullptr, d.routing.num_tokens};
                            combineStoreChannels<kWidth, kTopK, Index, kType>(
                                w, combine, input == nullptr ? d.combine_out.base : input, share, scratch, execution);
                        }
                        return status;
                    });
            }
        }
    }
    if constexpr (!kStoreHierarchyOnly && !kStreaming && kRecipe == NCCL_EP_COMB_QUANT_NONE && !Execution::kPlaced) {
        if constexpr (kCompileCountedCombine && kLayout == NCCL_EP_LAYOUT_RANK_MAJOR &&
                      (kType == ncclBfloat16 || kType == ncclFloat16) && kWidth % 1024 == 0 &&
                      smem::recv_unrolls(kWidth, kBytes) > 0) {
            if (d.combine_kernel == LlCombineKernel::kCftRm) {
                return runStoreCall<kOperation, false, false, kStoreReturnUnselected>(
                    d, share, execution, [&](const StoreCallWave& w, unsigned slot, StoreRoleState&, uint64_t generation) {
                        return runCountedReturnCombine<kOperation, kWidth, kTopK, Index, kType, false, false>(
                            d, w, generation - 1, slot, input, share, execution);
                    });
            }
        }
        if constexpr (kCompleteTiles) {
            if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR && kType == ncclBfloat16) {
                if (d.variant.records_dst) {
                    return runStoreCall<kOperation, false, false, kStoreReturnUnselected>(
                        d, share, execution, [&](const StoreCallWave& w, unsigned, StoreRoleState&, uint64_t generation) {
                            const unsigned bank = (generation - 1) & 1U;
                            if (d.combine_kernel == LlCombineKernel::kAutoRmLsa) {
                                return runLsaPullOrAuto<kOperation, kWidth, kTopK, Index, true, false>(
                                    d, w, bank, input, share, execution);
                            }
                            return runLsaPullOrAuto<kOperation, kWidth, kTopK, Index, false, false>(
                                d, w, bank, input, share, execution);
                        }, input);
                }
            }
            if (d.combine_kernel == LlCombineKernel::k2SidedRmLsa) {
                return runStoreCall<kOperation, false, false, kStoreReturnUnselected>(
                    d, share, execution, [&](const StoreCallWave& w, unsigned, StoreRoleState&, uint64_t generation) {
                        return runLsaTwoSided<kOperation, kWidth, kTopK, Index, kType, false, kLayout, Weight>(
                            d, w, (generation - 1) & 1u, input, share, execution);
                    });
            }
        }
    }
    constexpr auto kReturnForm = kOperation == NCCL_EP_DEV_RETURN && kStreaming ? kStoreReturnWholeWave
                                                                               : kStoreReturnUnselected;
    if constexpr (!kStoreHierarchyOnly && kRecipe == NCCL_EP_COMB_QUANT_NONE &&
                  Wire::kInputBytes % (kStoreTmaTileBytes * nccl_ep::ll::combine_smem::kMinSendUnrolls) == 0) {
        if (d.combine_kernel == LlCombineKernel::k2SidedLamportRmLsa) {
            return runStoreCall<kOperation, false, false, kReturnForm>(
                d, share, execution, [&](const StoreCallWave& w, unsigned slot, StoreRoleState&, uint64_t) {
                if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
                    return returnLamportShare<kWidth, kTopK, kLayout, kType, false>(
                        w.transport, w.dispatch, w.buffers, bindStoreReturn(d, slot, input), share, {},
                        storeCallScratch(d, execution), execution, 0, {});
                } else {
                    const StoreCombineInput combine{d.routing.topk_idx, d.topk_weights,
                        *w.has_expert_mask ? w.expert_mask : nullptr, d.routing.num_tokens};
                    return combineLamportShare<kWidth, kTopK, Index, Weight, kLayout, kType>(
                        w.transport, w.buffers, combine, input == nullptr ? d.combine_out.base : input, share, execution, {});
                }
            });
        }
    }
    if constexpr (kStoreHierarchyOnly && kCompleteTiles && !kStreaming && kRecipe == NCCL_EP_COMB_QUANT_NONE &&
                  kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        return callStorePeerFallback<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType, kRecipe, kStreaming>(
            d, input, share, execution);
    }
    return callStorePeerReturnCombine<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType, kRecipe, kStreaming>(
        d, input, share, execution);
}

constexpr uint64_t kStoreNonStreaming = uint64_t{1} << NCCL_EP_DEV_STREAMING_OFF;
constexpr uint64_t kStoreNvlinkStreaming = uint64_t{1} << NCCL_EP_DEV_STREAMING_NVLINK;
constexpr uint64_t kStoreNetworkStreaming = uint64_t{1} << NCCL_EP_DEV_STREAMING_NET;
constexpr uint64_t kStoreStreamingModes = kStoreNvlinkStreaming | kStoreNetworkStreaming;
constexpr uint64_t kStoreAllStreamingModes = kStoreNonStreaming | kStoreStreamingModes;

__device__ __forceinline__ uint64_t storeStreamingBit(const ncclEpDevHandle& d) {
    if (d.streaming_return == NCCL_EP_DEV_RETURN_ALLOW_PARTIAL) {
        return d.nvlink_only ? kStoreNvlinkStreaming : kStoreNetworkStreaming;
    }
    return kStoreNonStreaming;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, ncclDataType_t kType, ncclEpCombQuant_t kRecipe, uint64_t kStreamingModes,
          typename Execution>
__device__ __forceinline__ ncclResult_t selectStoreStreaming(
    const ncclEpDevHandle& d, void* input, StoreDispatchShare share, Execution execution) {
    if constexpr ((kStreamingModes & kStoreStreamingModes) != 0) {
        if (d.streaming_return == NCCL_EP_DEV_RETURN_ALLOW_PARTIAL) {
            return callStoreReturnCombine<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType, kRecipe, true>(
                d, input, share, execution);
        }
    }
    if constexpr ((kStreamingModes & kStoreNonStreaming) != 0) {
        return callStoreReturnCombine<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType, kRecipe, false>(
            d, input, share, execution);
    }
    return ncclInvalidUsage;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, ncclDataType_t kType, uint64_t kStreamingModes, typename Execution>
__device__ __forceinline__ ncclResult_t selectStoreCombineRecipe(
    const ncclEpDevHandle& d, void* input, StoreDispatchShare share, Execution execution) {
    if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_COMBINE_RECIPES, NCCL_EP_COMB_QUANT_NONE)) {
        if (d.combine_quant == NCCL_EP_COMB_QUANT_NONE) {
            return selectStoreStreaming<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType,
                NCCL_EP_COMB_QUANT_NONE, kStreamingModes>(d, input, share, execution);
        }
    }
#if NCCL_EP_HAS_CUDA_FP4_TYPES
    if constexpr (kType == ncclBfloat16 && kWidth % 64 == 0 &&
                  storeChoiceCompiled(NCCL_EP_CUTE_STORE_COMBINE_RECIPES, NCCL_EP_COMB_QUANT_NVFP4)) {
        if (d.combine_quant == NCCL_EP_COMB_QUANT_NVFP4) {
            return selectStoreStreaming<kOperation, kWidth, kTopK, Index, Weight, kLayout, kType,
                NCCL_EP_COMB_QUANT_NVFP4, kStreamingModes>(d, input, share, execution);
        }
    }
#endif
    return ncclInvalidArgument;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, typename Weight,
          ncclEpLayout_t kLayout, bool kNvlinkOnly, bool kTrackRecv, uint64_t kStreamingModes, typename Execution>
__device__ __forceinline__ ncclResult_t selectStoreType(
    const ncclEpDevHandle& d, const uint64_t* mask, void* input, StoreDispatchShare share, Execution execution) {
    if constexpr (kOperation == NCCL_EP_DEV_DISPATCH || kOperation == NCCL_EP_DEV_RECV) {
        switch (d.dispatch_in_datatype) {
            case ncclBfloat16:
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_BF16)) {
                    return selectStoreDispatchRecipe<kOperation, kWidth, kTopK, Index, Weight, kLayout, ncclBfloat16,
                        kNvlinkOnly, kTrackRecv>(d, mask, input, share, execution);
                }
                break;
            case ncclFloat16:
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_FP16)) {
                    return selectStoreDispatchRecipe<kOperation, kWidth, kTopK, Index, Weight, kLayout, ncclFloat16,
                        kNvlinkOnly, kTrackRecv>(d, mask, input, share, execution);
                }
                break;
            case ncclFloat32:
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_FP32)) {
                    return selectStoreDispatchRecipe<kOperation, kWidth, kTopK, Index, Weight, kLayout, ncclFloat32,
                        kNvlinkOnly, kTrackRecv>(d, mask, input, share, execution);
                }
                break;
            case ncclFloat8e4m3:
            case ncclFloat8e5m2:
            case ncclFloat4x2:
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_FP8) ||
                              storeChoiceCompiled(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_FP4)) {
                    return selectStoreDispatchRecipe<kOperation, kWidth, kTopK, Index, Weight, kLayout, ncclUint8,
                        kNvlinkOnly, kTrackRecv>(d, mask, input, share, execution);
                }
                break;
            default:
                break;
        }
    } else {
        switch (d.return_in_datatype) {
            case ncclBfloat16:
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_BF16)) {
                    return selectStoreCombineRecipe<kOperation, kWidth, kTopK, Index, Weight, kLayout, ncclBfloat16,
                        kStreamingModes>(d, input, share, execution);
                }
                break;
            case ncclFloat16:
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_FP16)) {
                    return selectStoreCombineRecipe<kOperation, kWidth, kTopK, Index, Weight, kLayout, ncclFloat16,
                        kStreamingModes>(d, input, share, execution);
                }
                break;
            case ncclFloat32:
                if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_FP32)) {
                    return selectStoreCombineRecipe<kOperation, kWidth, kTopK, Index, Weight, kLayout, ncclFloat32,
                        kStreamingModes>(d, input, share, execution);
                }
                break;
            default:
                break;
        }
    }
    return ncclInvalidArgument;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, ncclEpLayout_t kLayout,
          bool kNvlinkOnly, bool kTrackRecv, uint64_t kStreamingModes, typename Execution>
__device__ __forceinline__ ncclResult_t selectStoreWeight(
    const ncclEpDevHandle& d, const uint64_t* mask, void* input, StoreDispatchShare share, Execution execution) {
    if (d.topk_weights_datatype == ncclBfloat16) {
        if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_WEIGHT_TYPES, NCCL_EP_DEV_ROW_BF16)) {
            return selectStoreType<kOperation, kWidth, kTopK, Index, nv_bfloat16, kLayout, kNvlinkOnly, kTrackRecv,
                kStreamingModes>(d, mask, input, share, execution);
        }
    } else {
        if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_WEIGHT_TYPES, NCCL_EP_DEV_ROW_FP32)) {
            return selectStoreType<kOperation, kWidth, kTopK, Index, float, kLayout, kNvlinkOnly, kTrackRecv,
                kStreamingModes>(d, mask, input, share, execution);
        }
    }
    return ncclInvalidArgument;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, bool kNvlinkOnly,
          bool kTrackRecv, uint64_t kStreamingModes, typename Execution>
__device__ __forceinline__ ncclResult_t selectStoreLayout(
    const ncclEpDevHandle& d, const uint64_t* mask, void* input, StoreDispatchShare share, Execution execution) {
    if (d.layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_LAYOUTS, NCCL_EP_LAYOUT_RANK_MAJOR)) {
            return selectStoreWeight<kOperation, kWidth, kTopK, Index, NCCL_EP_LAYOUT_RANK_MAJOR, kNvlinkOnly,
                kTrackRecv, kStreamingModes>(d, mask, input, share, execution);
        }
    } else {
        if constexpr (storeChoiceCompiled(NCCL_EP_CUTE_STORE_LAYOUTS, NCCL_EP_LAYOUT_EXPERT_MAJOR)) {
            return selectStoreWeight<kOperation, kWidth, kTopK, Index, NCCL_EP_LAYOUT_EXPERT_MAJOR, kNvlinkOnly,
                kTrackRecv, kStreamingModes>(d, mask, input, share, execution);
        }
    }
    return ncclInvalidArgument;
}

template <bool kReturnCombine = false, typename Execution>
__device__ __forceinline__ bool storeExecutionFits(const ncclEpDevHandle& d, Execution execution) {
    const bool variable_width = kReturnCombine && d.dispatch_algo == LlDispatchAlgo::kHierarchical &&
        d.lsa_shared_stride_per_warp != 0;
    return execution.contains_thread() &&
        (Execution::kPlaced || execution.threads() == d.threads_per_cta || variable_width);
}

__device__ __forceinline__ StoreDispatchStatus waitStoreReturnFlag(
    const StoreDispatchTransport& transport, const int* flag) {
    int observed = ld_acquire_sys_global(flag);
    if (observed == 0) {
        const uint64_t start = clock64();
        unsigned misses = 0;
        do {
            if (storeChannelWaitFailed(transport, start, misses)) {
                return storeDispatchGroupFailed(transport) ? StoreDispatchStatus::GroupFailed :
                    storeDispatchFail(transport, StoreDispatchStatus::Timeout);
            }
            observed = ld_acquire_sys_global(flag);
        } while (observed == 0);
    }
    if (observed != 1) {
        return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
    }
    return StoreDispatchStatus::Success;
}

// Use the CUDA grid barrier's phase flip over the participating workers.
// A placed group need not own its entire CTA or the enclosing grid.
template <typename Execution>
__device__ __forceinline__ bool synchronizeStoreChannels(
    const StoreDispatchTransport& transport, StoreRoleState& stage, StoreDispatchShare share, Execution execution) {
    execution.sync();
    if (share.count == 1) {
        return waitStoreCall(transport, [] { return true; }, execution);
    }
    constexpr unsigned kPhase = 1u << 31;
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrivals(stage.arrived);
    unsigned previous = 0;
    if (execution.thread() == 0) {
        const unsigned increment = share.index == 0 ? kPhase - (share.count - 1) : 1u;
        previous = arrivals.fetch_add(increment, cuda::memory_order_release);
    }
    return waitStoreCall(transport, [&] {
        return ((arrivals.load(cuda::memory_order_acquire) ^ previous) & kPhase) != 0;
    }, execution);
}

template <bool kGin, typename Execution>
__device__ __forceinline__ StoreDispatchStatus waitUniversalStoreChannels(
    const StoreCallWave& wave, StoreDispatchShare share, StoreChannelPartition partition, StoreRoleState& stage,
    Execution execution) {
    const auto& transport = wave.transport;
    const int channel_threads = partition.warps_per_channel * kWarpSize;
    const int group = execution.thread() / channel_threads;
    if (group < partition.channels_per_worker && execution.thread() % channel_threads == 0) {
        for (int channel = share.index * partition.channels_per_worker + group; channel < partition.channels;
             channel += share.count * partition.channels_per_worker) {
            if constexpr (kGin) {
                const int peer = channel / transport.local_experts;
                if (!transport.uses_nvlink(peer)) {
                    const int local = channel % transport.local_experts;
                    ncclGin net(*transport.comm, nccl_ep::ll::getCtxId(transport.comm, local));
                    const auto offset = transport.fabric_signal_offset(wave.buffers.signals_offset, peer, local);
                    const auto window = transport.windows[0];
                    uint64_t value = 0;
                    // The mandatory channel handoff below acquires group
                    // failures before any reducer starts. Keep timeout and
                    // failure polling while waiting for each signal.
                    if (!waitStoreCallLeader<false>(transport, [&] {
                            return (value = net.readSignal(window, offset)) != 0;
                        })) {
                        break;
                    }
                    if (value != 1) {
                        storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
                        break;
                    }
                    compiler_fence();
                    net.resetSignal(window, offset);
                    continue;
                }
            }
            auto* flag = wave.buffers.flags + channel;
            if (waitStoreReturnFlag(transport, flag) != StoreDispatchStatus::Success) {
                break;
            }
            st_relaxed_sys_global(flag, 0);
        }
    }
    return synchronizeStoreChannels(transport, stage, share, execution)
        ? StoreDispatchStatus::Success : StoreDispatchStatus::GroupFailed;
}

// Return has published all channels and the participating Combine workers
// have acquired them. No per-peer polling is needed during reduction.
template <int kWidth, int kTopK, typename Index, ncclDataType_t kType, typename Execution>
__device__ __forceinline__ void combineStoreChannels(
    const StoreCallWave& wave, const StoreCombineInput& input, void* output,
    StoreDispatchShare share, uint8_t* scratch, Execution execution) {
    namespace smem = nccl_ep::ll::combine_smem;
    constexpr int kBytes = size_u8<kType>();
    constexpr int kUnrolls = smem::recv_unrolls(kWidth, kBytes);
    const auto select_peer = [&](int token, int lane) {
        const int peer = storeCombinePeer<Index, kTopK>(wave.transport, input, token, lane);
        const unsigned equal = __match_any_sync(kStoreWarpMask, peer);
        return lane == __ffs(equal) - 1 ? peer : -1;
    };
    const auto find_row = [&](int token, int route, int) {
        const size_t index = static_cast<size_t>(token) * kTopK + route;
        return wave.buffers.receive + index * smem::none_slot_bytes(kWidth, kBytes);
    };
    constexpr int kWide = universalStoreRecvUnrolls(kWidth, kBytes);
    constexpr int kMinimum = smem::recv_decode_warps_at(kWidth, kBytes, kWide) + smem::kNumRecvTmaWarps;
    const int warps = execution.threads() / kWarpSize;
    if (warps < kMinimum || scratch == nullptr) {
        using Wire = StoreCombineWire<kType, NCCL_EP_COMB_QUANT_NONE, kWidth>;
        const int warp = execution.thread() / kWarpSize;
        const int lane = execution.thread() % kWarpSize;
        for (int64_t token = share.index; token < input.tokens; token += share.count) {
            const int peer = select_peer(token, lane);
            const unsigned live = __ballot_sync(kStoreWarpMask, peer >= 0);
            auto* row = static_cast<uint8_t*>(output) + static_cast<size_t>(token) * Wire::kInputBytes;
            reduceStoreRawVectors<Wire, kType>(find_row(token, 0, 0), row, live, 1.f, warp, warps, lane);
        }
        return;
    }
    fence_proxy_async_global();
    if constexpr (kWide != kUnrolls) {
        constexpr int kHostWarps = smem::recv_decode_warps(kWidth, kBytes) + smem::kNumRecvTmaWarps;
        if (execution.threads() / kWarpSize < kHostWarps) {
            combineStoreRowsTma<kWidth, kTopK, kType, kWide>(
                scratch, output, input.tokens, share, execution, select_peer, find_row);
            return;
        }
    }
    combineStoreRowsTma<kWidth, kTopK, kType, kUnrolls>(
        scratch, output, input.tokens, share, execution, select_peer, find_row);
}

#ifdef NCCL_EP_DEV_COMBINE_ALGOS
static constexpr bool kOrderedAuto =
    storeChoiceFixed(NCCL_EP_DEV_COMBINE_ALGOS, NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO);
static constexpr bool kOrderedPull = kOrderedAuto ||
    storeChoiceFixed(NCCL_EP_DEV_COMBINE_ALGOS, NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED);
static constexpr bool kOrderedLsaCombine = kOrderedPull ||
    storeChoiceFixed(NCCL_EP_DEV_COMBINE_ALGOS, NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED);
#else
static constexpr bool kOrderedAuto = false;
static constexpr bool kOrderedPull = false;
static constexpr bool kOrderedLsaCombine = false;
#endif

static constexpr bool kOrderedLamportBuild =
#if defined(NCCL_EP_DEV_COMBINE_ALGOS) && !defined(NCCL_EP_DEVICE_API_DEBUG)
    storeChoiceFixed(NCCL_EP_DEV_COMBINE_ALGOS, NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT);
#else
    false;
#endif

static constexpr bool kOrderedStoreChannelBuild =
#if defined(NCCL_EP_DEV_COMBINE_ALGOS) && !defined(NCCL_EP_DEVICE_API_DEBUG)
    (kOrderedCountedCombine || kOrderedLamportBuild || kOrderedLsaCombine || kUniversalCombineOnly) &&
    storeChoiceFixed(NCCL_EP_CUTE_STORE_LAYOUTS, NCCL_EP_LAYOUT_RANK_MAJOR) &&
    storeChoiceFixed(NCCL_EP_CUTE_STORE_COMBINE_RECIPES, NCCL_EP_COMB_QUANT_NONE) &&
    (storeChoiceFixed(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_BF16) ||
     storeChoiceFixed(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_FP16) ||
     storeChoiceFixed(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_FP32)) &&
    (storeChoiceFixed(NCCL_EP_CUTE_STORE_WEIGHT_TYPES, NCCL_EP_DEV_ROW_BF16) ||
     storeChoiceFixed(NCCL_EP_CUTE_STORE_WEIGHT_TYPES, NCCL_EP_DEV_ROW_FP32));
#else
    false;
#endif

static constexpr bool kOrderedStoreDispatchBuild = kOrderedStoreChannelBuild &&
    storeChoiceFixed(NCCL_EP_CUTE_STORE_DISPATCH_RECIPES, NCCL_EP_DISP_QUANT_NONE) &&
    (storeChoiceFixed(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_BF16) ||
     storeChoiceFixed(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_FP16) ||
     storeChoiceFixed(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_FP32));

// A direct CFT group can have ordinary and compact senders at once.
// Mask output uses the checked receiver's independent mask publication.
static constexpr bool kOrderedDirectCft =
#if defined(NCCL_EP_DEV_RECV_OUTPUTS)
    (kOrderedLamportBuild || kOrderedCountedCombine) && NCCL_EP_DEV_RECV_OUTPUTS == 0 &&
    (storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA) ||
     storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT) ||
     NCCL_EP_CUTE_LL_DISPATCH_ALGOS == ((uint64_t{1} << NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA) |
                                       (uint64_t{1} << NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT)));
#else
    false;
#endif

static constexpr bool kOrderedLsaCftDispatch = kOrderedDirectCft ||
    storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA);
static constexpr bool kOrderedCftDispatch = kOrderedLsaCftDispatch || kOrderedGeneralCftDispatch;

// A fully pinned STORE build only accepts single-wave channel workspaces.
// Tiling or a different Dispatch format needs the checked path.
static constexpr bool kStoreChannelOnly =
#if defined(NCCL_EP_DEV_RECV_OUTPUTS) && defined(NCCL_EP_DEV_RECV_OUTPUTS_TILES) && defined(NCCL_EP_DEV_STREAMING)
    kOrderedStoreDispatchBuild && NCCL_EP_DEV_STREAMING == kStoreNonStreaming &&
    (NCCL_EP_DEV_RECV_OUTPUTS & NCCL_EP_DEV_RECV_OUTPUTS_TILES) == 0 &&
    (storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_GENERAL) ||
     storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT) ||
     storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA) ||
     kOrderedCftDispatch);
#else
    false;
#endif

// Hierarchical Dispatch joins all producers after staging and before
// local forwarding. The caller orders Recv before channel Return.
// Peer Return and overlapping waves retain the checked protocol.
static __device__ __forceinline__ bool orderedStoreHierarchy(const ncclEpDevHandle& d) {
#if defined(NCCL_EP_DEV_STREAMING) && defined(NCCL_EP_DEV_RECV_OUTPUTS) && defined(NCCL_EP_DEV_COMBINE_ALGOS)
    return kStoreHierarchyOnly && kOrderedStoreDispatchBuild && kUniversalCombineOnly &&
        storeChoiceFixed(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_BF16) &&
        NCCL_EP_DEV_STREAMING == kStoreNonStreaming && NCCL_EP_DEV_RECV_OUTPUTS == 0 &&
        d.hierarchy.ordered_channels;
#else
    return false;
#endif
}

static constexpr ncclDataType_t orderedStoreChannelType() {
    if (storeChoiceFixed(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_BF16)) {
        return ncclBfloat16;
    }
    if (storeChoiceFixed(NCCL_EP_CUTE_STORE_RETURN_TYPES, NCCL_EP_DEV_ROW_FP16)) {
        return ncclFloat16;
    }
    return ncclFloat32;
}

static constexpr ncclDataType_t orderedStoreDispatchType() {
    if (storeChoiceFixed(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_BF16)) {
        return ncclBfloat16;
    }
    if (storeChoiceFixed(NCCL_EP_CUTE_STORE_DISPATCH_TYPES, NCCL_EP_DEV_ROW_FP16)) {
        return ncclFloat16;
    }
    return ncclFloat32;
}

template <typename Execution>
__device__ __forceinline__ ncclResult_t orderedStoreWorkerResult(StoreDispatchStatus status, Execution execution) {
    // A single placed warp can agree on the exact status with one warp reduction.
    // Larger groups need the shared status array only on failure.
    if ((!Execution::kPlaced || execution.threads() > kWarpSize) &&
        execution.sync_all(status == StoreDispatchStatus::Success)) {
        return ncclSuccess;
    }
    const int warp_status = __reduce_max_sync(kStoreWarpMask, static_cast<int>(status));
    if (execution.threads() == kWarpSize) {
        return storeCallResult(static_cast<StoreDispatchStatus>(warp_status));
    }
    __shared__ int warp_results[kMaxWarpsPerCta];
    const int lane = execution.thread() % kWarpSize;
    const int first_warp = (threadIdx.x - execution.thread()) / kWarpSize;
    if (lane == 0) {
        warp_results[threadIdx.x / kWarpSize] = warp_status;
    }
    execution.sync();
    const int result = lane < execution.threads() / kWarpSize ? warp_results[first_warp + lane] : 0;
    execution.sync();
    return storeCallResult(static_cast<StoreDispatchStatus>(__reduce_max_sync(kStoreWarpMask, result)));
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, bool kWhole, typename Execution>
static __device__ __forceinline__ ncclResult_t callOrderedStoreChannel(
    const ncclEpDevHandle& d, void* input, int worker, Execution execution) {
    static_assert(kOperation == NCCL_EP_DEV_RETURN || kOperation == NCCL_EP_DEV_COMBINE);
    constexpr ncclDataType_t kType = orderedStoreChannelType();
    constexpr int kElemBytes = ncclTypeSize(kType);
    namespace smem = nccl_ep::ll::combine_smem;
    static_assert(kWidth > 0 && kTopK > 0 && kTopK <= kWarpSize - nccl_ep::ll::kLlDispatchControlWarps);
    static_assert(std::is_same<Index, int32_t>::value || std::is_same<Index, int64_t>::value);
    static_assert(smem::recv_unrolls(kWidth, kElemBytes) > 0 &&
                  smem::recv_padded_hidden_int4(kWidth, kElemBytes) * sizeof(int4) == kWidth * kElemBytes &&
                  smem::padded_hidden_int4(kWidth, kElemBytes) * sizeof(int4) == kWidth * kElemBytes);
    constexpr bool kReturn = kOperation == NCCL_EP_DEV_RETURN;
    const unsigned workers = kReturn ? d.return_ctas : d.combine_ctas;
    const StoreDispatchShare share{worker, kWhole ? 1 : static_cast<int>(workers)};
    auto& state = *d.dev_slot.control;
    // Universal's channel handoff binds every reducer before retirement.
    // LSA waits per CTA, so use the logical wave's immutable Dispatch epoch.
    // Lamport advances oldest only after the last reducer completes.
    // The caller completes every worker before launching the next Dispatch.
    auto& selected = kOrderedLsaCombine ? state.waves[0].active : state.oldest;
    // Lamport Return selects its segment from the warp entry load.
    const uint64_t sequence = kOrderedLamportBuild ? (kReturn ? 0 : selected) : ld_relaxed_gpu_global(&selected);
    const unsigned bank = sequence & 1U;
    const auto wave = bindStoreChannelWave(d, bank);
    if constexpr (kOrderedCountedCombine) {
        if constexpr (Execution::kPlaced || !NCCL_EP_CFT_DEVICE_SUPPORTED || kType == ncclFloat32 || kWidth % 1024) {
            return ncclInvalidUsage;
        } else {
            const auto status = runCountedReturnCombine<kOperation, kWidth, kTopK, Index, kType, true, !kWhole>(
                d, wave, sequence, 0, input, share, execution);
            if constexpr (kReturn) {
                // The caller can immediately repurpose Return's TMA scratch.
                execution.sync();
            }
            // The last Combine handoff has already agreed on a CTA-wide result.
            return storeCallResult(status);
        }
    }
    if constexpr (kOrderedLamportBuild) {
        // Ordered Lamport can only fail on the peer round or vector
        // timeout. One group vote returns the exact status and drains
        // every warp before the caller can reclaim its scratch.
        StoreDispatchStatus status;
        if constexpr (kReturn) {
            const auto offset = d.combine.recvFlagOff;
            auto* words = reinterpret_cast<int*>(static_cast<uint8_t*>(d.dispatch.rdmaBuf) + offset);
            const LamportRound round{words, offset, 0, &selected, d.dispatch.payloadSlotStride};
            status = returnLamportShare<kWidth, kTopK, NCCL_EP_LAYOUT_RANK_MAJOR, kType, true>(
                wave.transport, wave.dispatch, wave.buffers, bindStoreReturn(d, 0, input), share, round,
                storeCallScratch(d, execution), execution, kWhole ? 1 : d.lamport.ctas_per_rank,
                kWhole ? DevDivisor{1, 0} : d.lamport.cta_divisor);
        } else {
            const StoreCombineInput combine{d.routing.topk_idx, d.topk_weights,
                !kOrderedGeneralCftDispatch && *wave.has_expert_mask ? wave.expert_mask : nullptr,
                d.routing.num_tokens};
            status = combineLamportShare<kWidth, kTopK, Index, float, NCCL_EP_LAYOUT_RANK_MAJOR, kType, true,
                kOrderedLsaCftDispatch>(
                wave.transport, wave.buffers, combine, input == nullptr ? d.combine_out.base : input, share, execution,
                d.lamport.expert_divisor);
        }
        return execution.sync_all(status == StoreDispatchStatus::Success) ? ncclSuccess : ncclRemoteError;
    }
    if constexpr (kOrderedLsaCombine) {
        if constexpr (Execution::kPlaced) {
            return ncclInvalidUsage;
        }
        if constexpr (kOrderedPull && kType == ncclBfloat16) {
            if constexpr (kReturn) {
                if (input != nullptr && input != d.return_in.base &&
                    (!kOrderedAuto || *lsaLocalWords(d, bank, d.want_1sided))) {
                    return ncclInvalidUsage;
                }
            }
            const auto status = runLsaPullOrAuto<kOperation, kWidth, kTopK, Index, kOrderedAuto, !kWhole>(
                d, wave, bank, input, share, execution);
            if constexpr (!kReturn) {
                // The distributed read-done wait can time out on just one lane.
                return orderedStoreWorkerResult(status, execution);
            }
            return storeCallResult(status);
        }
        return storeCallResult(runLsaTwoSided<kOperation, kWidth, kTopK, Index, kType, !kWhole>(
            d, wave, bank, input, share, execution));
    }
    StoreChannelPartition partition;
    if constexpr (kWhole || Execution::kPlaced) {
        partition = partitionStoreReturnChannels(wave.transport, share, execution.threads() / kWarpSize);
    } else if constexpr (kReturn) {
        partition = {d.dev_slot.return_channels_per_worker, d.dev_slot.return_warps_per_channel, d.num_experts};
    } else {
        partition = {d.combine.numWarpGroups, d.combine.numWarpsPerGroup, d.num_experts};
    }
    if constexpr (kReturn) {
        if (worker == 0 && execution.thread() < kWarpSize && wave.returned.cleanup != nullptr) {
            const auto idle = bindStoreChannelWave(d, bank ^ 1U);
            nccl_ep::ll::cleanNextRecvCntBufAndNotify(idle.returned.channel_flags, d.num_experts,
                wave.returned.cleanup, d.num_experts, execution.thread());
        }
        const auto returned = bindStoreReturn(d, 0, input);
        const auto send = [&](auto tma) {
            constexpr bool kTma = decltype(tma)::value;
            return returnStoreChannels<kWidth, kTopK, kType, kTma, false>(
                wave.transport, wave.dispatch, wave.buffers, wave.returned, returned, share, partition,
                kTma ? storeCallScratch(d, execution) : nullptr, execution);
        };
        const auto status = d.lsa_shared_stride_per_warp != 0 ? send(std::true_type{}) : send(std::false_type{});
        return orderedStoreWorkerResult(status, execution);
    } else {
        auto& stage = state.waves[bank].stage[kOperation];
        auto status = waitUniversalStoreChannels(wave, share, partition, stage, execution);
        if (status == StoreDispatchStatus::Success && share.index < d.routing.num_tokens) {
            const StoreCombineInput combine{d.routing.topk_idx, d.topk_weights,
                !kOrderedGeneralCftDispatch && *wave.has_expert_mask ? wave.expert_mask : nullptr,
                d.routing.num_tokens,
                static_cast<int>(d.store->combine_warps_per_token)};
            void* output = input == nullptr ? d.combine_out.base : input;
            auto* scratch = d.lsa_shared_stride_per_warp != 0 ? storeCallScratch(d, execution) : nullptr;
            combineStoreChannels<kWidth, kTopK, Index, kType>(wave, combine, output, share, scratch, execution);
            execution.sync(); // Finish using the group's scratch before the caller can reuse it.
        }
        return storeCallResult(status);
    }
}

template <bool kDispatch, bool kWhole, typename Execution>
__device__ __forceinline__ StoreDispatchChannels storeDispatchChannels(
    const ncclEpDevHandle& d, int worker, Execution execution) {
    int groups = kDispatch ? d.dispatch.numWarpGroups : d.dev_slot.recv_channels_per_worker;
    int warps = kDispatch ? d.dispatch.numWarpsPerGroup : d.dev_slot.recv_warps_per_channel;
    if constexpr (kWhole) {
        groups = d.num_experts;
    }
    if constexpr (kWhole || Execution::kPlaced) {
        warps = max(1, static_cast<int>(execution.threads() / kWarpSize) / groups);
    }
    const int first = min(worker * groups, d.num_experts);
    return {groups, warps, first, min(first + groups, d.num_experts)};
}

template <int kWidth, int kTopK>
constexpr StoreDispatchWire orderedStoreRow() {
    StoreDispatchWire row{};
    constexpr auto kType = orderedStoreDispatchType();
    if (!makeStoreDispatchWire<NCCL_EP_LAYOUT_RANK_MAJOR, NCCL_EP_DISP_QUANT_NONE, kType, kWidth, kTopK>(1, 0, row)) {
        return {};
    }
    return row;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, bool kWhole, typename Execution>
static __device__ __forceinline__ ncclResult_t callOrderedStoreDispatch(
    const ncclEpDevHandle& d, const uint64_t* mask, void* input, int worker, Execution execution) {
    static_assert(kOperation == NCCL_EP_DEV_DISPATCH || kOperation == NCCL_EP_DEV_RECV);
    static_assert(std::is_same<Index, int32_t>::value || std::is_same<Index, int64_t>::value);
    constexpr auto kLayout = NCCL_EP_LAYOUT_RANK_MAJOR;
    constexpr auto kType = orderedStoreDispatchType();
    constexpr bool kDispatch = kOperation == NCCL_EP_DEV_DISPATCH;
    constexpr bool kLsaCft = kOrderedLsaCftDispatch;
    constexpr bool kCft = kOrderedCftDispatch;
    if constexpr (kCft && (!NCCL_EP_CFT_DEVICE_SUPPORTED || (kDispatch && Execution::kPlaced))) {
        return ncclInvalidUsage;
    }
    if constexpr (kOrderedGeneralCftDispatch && kDispatch) {
        if (mask != nullptr) {
            return ncclInvalidUsage;
        }
    }
    constexpr bool kBf16Weight = storeChoiceFixed(NCCL_EP_CUTE_STORE_WEIGHT_TYPES, NCCL_EP_DEV_ROW_BF16);
    using Weight = std::conditional_t<kBf16Weight, __nv_bfloat16, float>;
    // resolveStoreWorkspace validated the capacity and the full source region.
    constexpr auto row = orderedStoreRow<kWidth, kTopK>();
    static_assert(row.packet_bytes != 0);
    auto wire = row;
    wire.source_region_bytes = row.packet_bytes * d.max_tokens_per_rank;
    wire.split_headers_bytes = row.header_bytes * d.max_tokens_per_rank;
    const unsigned workers = kDispatch ? d.dispatch_ctas : d.recv_ctas;
    const StoreDispatchShare share{worker, kWhole ? 1 : static_cast<int>(workers)};
    const StoreDispatchInput token_input{d.routing.topk_idx, d.topk_weights,
        static_cast<const uint8_t*>(input == nullptr ? d.dispatch_in.base : input),
        nullptr, mask, d.routing.num_tokens, false};
    // All ordered ranks use the same specialization. Only builds with
    // compact senders need compact counts and header decoding in Recv.
    constexpr bool kCompact = kOrderedDirectCft &&
        nccl_ep::ll::ll_lsa_cft_inline_counted_shape(kTopK) &&
        storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT);
    CompactCftLoads<Index> first_token{};
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    if constexpr (kDispatch && kCompact) {
        if (d.cft[0].countedPayload) {
            first_token = preloadCompactCft<Index, Weight, kWidth, kTopK, kType>(d, wire, token_input, share);
        }
    }
#endif
    if constexpr (!kDispatch && kCompact && !kWhole) {
        // A counted sender uses one receive group per source. In a
        // padded grid the first column covers them all. The remaining
        // CTAs have no count, header or tail to consume.
        if (d.cft[0].countedPayload && worker >= d.num_ranks && input == nullptr) {
            return ncclSuccess;
        }
    }
    auto& control = *d.dev_slot.control;
    // The caller orders the previous release before Dispatch and finishes
    // every Recv worker before Return. Neither role races the next release.
    const uint64_t sequence = control.oldest;
    const unsigned bank = sequence & 1U;
    auto& state = control.waves[bank];
    auto wave = bindStoreChannelWave(d, bank);
    if constexpr (kCft) {
        wave.transport.cft = d.cft + bank;
    }
    if constexpr (kLsaCft) {
        // Only counted Combine consumes expectedReturnRows. Lamport
        // receives individual vectors using the token's routing slots.
        if constexpr (kDispatch && kOrderedLamportBuild) {
            wave.dispatch.expected = nullptr;
        }
        wave.transport.cft_lsa_workers = d.dispatch_ctas;
        if constexpr (kOrderedDirectCft) {
            if (d.zero_copy) {
                wave.transport.direct_output.data_window = d.recv_out.window;
            }
        }
    }
    constexpr bool kTma = storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA);
    constexpr bool kLsa = kTma || storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT);
    if constexpr (kLsa && kOrderedLsaCombine) {
        if constexpr (kOrderedPull) {
            wave.dispatch.destinations = lsaLocalWords(d, bank, d.dst_info);
            wave.transport.direct_output.data_window = d.recv_out.window;
        } else if (d.zero_copy) {
            wave.transport.direct_output.data_window = d.recv_out.window;
        }
    }
    const auto channels = storeDispatchChannels<kDispatch, kWhole>(d, worker, execution);
    auto output = bindStoreReceive(d, 0);
    output.skip_stale_fill = d.dev_slot.skip_stale_fill;
    if constexpr (kDispatch) {
        if (share.index == 0 && execution.thread() == 0) {
            // The LSA two-sided reducer is shared with checked calls and
            // reads this flag even when the dispatch input mask is absent.
            if constexpr (!kOrderedGeneralCftDispatch || kOrderedLsaCombine) {
                *wave.has_expert_mask = mask != nullptr;
            }
            // Destroy checks active after device synchronization. LSA reducers
            // use a stable copy of the bank until the next Dispatch. The
            // caller orders all Dispatch and Recv workers before Return.
            auto& active = kOrderedLsaCombine ? control.waves[0].active : state.active;
            st_relaxed_gpu_global(&active, sequence);
        }
        if (mask != nullptr) {
            const size_t first = static_cast<size_t>(share.index) * execution.threads() + execution.thread();
            const size_t stride = static_cast<size_t>(share.count) * execution.threads();
            for (size_t i = first; i < bit_words(d.num_experts); i += stride) {
                wave.expert_mask[i] = mask[i];
            }
        }
        if constexpr (kLsaCft) {
            if constexpr (kCompact) {
                if (d.cft[0].countedPayload) {
                    // The final worker clears the alternate bank even when
                    // token workers publish the counts themselves.
                    if (share.index == share.count - 1 &&
                        execution.thread() >= static_cast<int>(execution.threads()) - kWarpSize) {
                        const auto idle = bindStoreChannelWave(d, bank ^ 1U);
                        const int thread = execution.thread() % kWarpSize;
                        constexpr int threads = kWarpSize;
                        nccl_ep::ll::cleanNextRecvCntBufStrided(idle.transport.count, d.num_ranks, thread, threads);
                        for (int peer = thread; peer < d.num_ranks; peer += threads) {
                            idle.dispatch.sent[peer] = 0;
                        }
                        if (thread == 0) {
                            *idle.dispatch.completed = 0;
                            idle.dispatch.ready[d.rank] = 0;
                        }
                    }
                    const auto status = sendCompactCftLsa<Index, Weight, kWidth, kTopK, kType,
                                                          NCCL_EP_DISP_QUANT_NONE, true>(
                        d, wave.transport, wave.dispatch, wire, token_input, share, 0, execution, first_token);
                    // Fabric errors trap. Join both issuers before the
                    // caller reuses the tile, with no separate status vote.
                    execution.sync();
                    return storeCallResult(status);
                }
            }
            const auto status = sendLsaCft<Index, Weight, kWidth, kTopK, kType, NCCL_EP_DISP_QUANT_NONE, !kWhole>(
                d, wave.transport, wave.dispatch, wire, token_input, share, 0,
                [&](StoreDispatchShare part, int thread, int threads) {
                    clearLsaReceiveIds<kLsaCft>(output, d.num_ranks, d.max_tokens_per_rank, kTopK, part, thread, threads);
                    if (part.index == 0) {
                        const auto idle = bindStoreChannelWave(d, bank ^ 1U);
                        nccl_ep::ll::cleanNextRecvCntBufStrided(idle.transport.count, d.num_ranks, thread, threads);
                    }
                });
            return storeCallResult(status);
        } else if constexpr (kCft) {
            const auto status = sendCountedDispatch<true, false, Index, Weight, kWidth, kTopK, kLayout>(
                wave.transport, wave.dispatch, wire, token_input, share, channels, execution, [&](int lane) {
                    clearStoreReceiveOutput<kLayout>(wave.transport, output, kTopK,
                        static_cast<size_t>(share.index) * kWarpSize + lane, static_cast<size_t>(share.count) * kWarpSize);
                });
            // As in compact Dispatch, the sender returns a uniform status.
            execution.sync();
            // Like Host, reset local arrival counters after the send barrier
            // and before the caller hands off to Recv. Consumers clear the
            // peer count words individually to preserve early publication.
            const int end = min(channels.end, d.num_ranks);
            for (int peer = channels.first + execution.thread(); peer < end; peer += execution.threads()) {
                wave.dispatch.ready[peer] = 0;
            }
            return storeCallResult(status);
        }
        if constexpr (kTma) {
            if constexpr (Execution::kPlaced) {
                return ncclInvalidUsage;
            }
            const auto sent = sendLsaTma<Index, Weight, kTopK, kWidth>(
                wave.transport, wave.dispatch, wire, token_input, share, d.dev_slot.dispatch_stages, execution,
                [&](int thread, int threads) {
                    clearLsaReceiveIds<kLsaCft>(output, d.num_ranks, d.max_tokens_per_rank, kTopK, share, thread, threads);
                    if (share.index == 0) {
                        const auto idle = bindStoreChannelWave(d, bank ^ 1U);
                        nccl_ep::ll::cleanNextRecvCntBufStrided(idle.transport.count, d.num_ranks, thread, threads);
                        if constexpr (kOrderedPull) {
                            sendLsaTotals(d, wave.transport, bank, thread, threads);
                        }
                    }
                }, 0, wave.dispatch.destinations);
            return orderedStoreWorkerResult(
                finishLsaDispatch(wave.transport, wave.dispatch, share, sent, execution), execution);
        }
        if constexpr (kLsa) {
            const auto sent = sendLsaSimt<Index, Weight, kWidth, kType, kTopK>(
                wave.transport, wave.dispatch, wire, token_input, share, execution, [&](int lane) {
                    clearStoreReceiveOutput<kLayout>(wave.transport, output, kTopK,
                        static_cast<size_t>(share.index) * kWarpSize + lane, static_cast<size_t>(share.count) * kWarpSize);
                    if (share.index == 0) {
                        const auto idle = bindStoreChannelWave(d, bank ^ 1U);
                        nccl_ep::ll::cleanNextRecvCntBufStrided(idle.transport.count, d.num_ranks, lane, kWarpSize);
                        if constexpr (kOrderedPull) {
                            sendLsaTotals(d, wave.transport, bank, lane, kWarpSize);
                        }
                    }
                }, nullptr, wave.dispatch.destinations);
            return orderedStoreWorkerResult(
                finishLsaDispatch(wave.transport, wave.dispatch, share, sent, execution), execution);
        }
        const auto status = sendStoreDispatchChannels<Index, Weight, kWidth, kType, kTopK>(
            wave.transport, wave.dispatch, wire, token_input, share, channels, execution, [&](int lane) {
                clearStoreReceiveOutput<kLayout>(wave.transport, output, kTopK,
                    static_cast<size_t>(share.index) * kWarpSize + lane, static_cast<size_t>(share.count) * kWarpSize);
                if (share.index == 0) {
                    const auto idle = bindStoreChannelWave(d, bank ^ 1U);
                    nccl_ep::ll::cleanNextRecvCntBufStrided(idle.transport.count, d.num_experts, lane, kWarpSize);
                    __syncwarp();
                    const int tag = storeDispatchCompletionTag(wave.transport);
                    for (int peer = lane; peer < d.num_ranks; peer += kWarpSize) {
                        wave.dispatch.ready[peer] = 0;
                        atomic_add_release_global(wave.dispatch.completed + peer, tag);
                    }
                }
            });
        // A bad route poisons the wave, as in checked Dispatch.
        return orderedStoreWorkerResult(
            status == StoreDispatchStatus::InvalidRoute ? StoreDispatchStatus::GroupFailed : status, execution);
    } else {
        const size_t first = static_cast<size_t>(share.index) * execution.threads() + execution.thread();
        const size_t stride = static_cast<size_t>(share.count) * execution.threads();
        if constexpr (!kLsa && !kLsaCft) {
            for (size_t peer = first; peer < static_cast<size_t>(d.num_ranks); peer += stride) {
                wave.dispatch.sent[peer] = 0;
                if constexpr (!kCft) {
                    wave.dispatch.completed[peer] = 0;
                }
            }
        }
        output.expert_mask = static_cast<uint64_t*>(input);
        if (output.expert_mask != nullptr) {
            output.skip_stale_fill = true;
            clearStoreReceiveOutput<kLayout>(wave.transport, output, kTopK, first, stride);
            if (!storeCallBarrier(wave.transport, state.stage[kOperation], sequence + 1, share.count, execution)) {
                return ncclRemoteError;
            }
        }
        if constexpr (kLsaCft) {
            if constexpr (kCompact) {
                output.fill_rank_tail = wave.transport.cft->countedPayload && !d.dev_slot.skip_stale_fill;
            }
            constexpr bool kPrepared = !kWhole && !Execution::kPlaced;
            const auto receive = [&](auto single) {
                return receiveLsaCftChannels<kWidth, kType, kTopK, Weight, kCompact, kPrepared, decltype(single)::value>(
                    wave.transport, wave.dispatch, wire, output, channels, share, StoreCallProgress{nullptr},
                    execution, d.cft_recv);
            };
            auto status = StoreDispatchStatus::Success;
            if constexpr (kCompact && kPrepared) {
                // One full CTA per source, including mixed remote senders.
                const bool single = d.cft[0].countedPayload && share.count >= d.num_ranks && worker < d.num_ranks;
                status = single ? receive(std::true_type{}) : receive(std::false_type{});
            } else {
                status = receive(std::false_type{});
            }
            return orderedStoreWorkerResult(status, execution);
        }
        const auto status = receiveStoreDispatchChannels<kLsa, kCft, kWidth, kType, kTopK, Weight>(
            wave.transport, wave.dispatch, wire, output, channels, execution, [&] {
                // As for Host kRecordDstInfo, Dispatch publishes the same
                // decision for both pull-capable families. Only AUTO reads it.
                if constexpr (kOrderedPull) {
                    nccl_ep::ll::computeAndPublishWant1SidedLsa(
                        share.index, execution.thread() / kWarpSize, execution.thread() % kWarpSize,
                        share.count, execution.threads() / kWarpSize, d.num_ranks, wave.transport.rank_mask,
                        lsaBankWords(d, bank, d.dispatch.totalTokenOff), d.dispatch.combineLsaThreshold,
                        lsaLocalWords(d, bank, d.want_1sided));
                }
            });
        // The caller orders these untiled, whole-wave workers before Return.
        return orderedStoreWorkerResult(status, execution);
    }
}

// Checked plans can select the same algorithms without allocating the
// ordered channel banks.
static __device__ __forceinline__ bool orderedStoreChannelsBound(const ncclEpDevHandle& d) {
    if constexpr (!kOrderedDirectCft &&
                  storeChoiceFixed(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA)) {
        return d.dev_slot.channel_dispatch && !d.zero_copy;
    }
    // Preparation already requires channel geometry for LSA Combine.
    return kOrderedLsaCombine || d.dev_slot.channel_dispatch;
}

// Ordered waves have a single releaser. Once all epoch readers have
// joined, no worker needs the previous value or a milestone publication.
__device__ __forceinline__ void advanceOrderedStoreEpoch(StoreControl& control) {
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;"
                 :: "l"(&control.oldest), "l"(uint64_t{1}) : "memory");
}

template <typename Execution>
static __device__ __forceinline__ ncclResult_t releaseOrderedStoreChannelWave(
    const ncclEpDevHandle& d, Execution execution) {
    if (!orderedStoreChannelsBound(d)) {
        return ncclInvalidUsage;
    }
    if (execution.thread() == 0) {
        auto& control = *d.dev_slot.control;
        if constexpr (kOrderedLamportBuild) {
            advanceOrderedStoreEpoch(control);
            return ncclSuccess;
        }
        const uint64_t sequence = control.oldest;
#if NCCL_EP_CFT_DEVICE_SUPPORTED
        if constexpr (kOrderedDirectCft && kOrderedCountedCombine) {
            if (d.zero_copy) {
                // The last local read can belong to the application. Issue
                // the Host completion marker exactly once, here. Release may
                // be a different CTA and cannot borrow reduction scratch.
                __shared__ __align__(16) uint8_t marker[2 * kCountedMarkerBytes];
                const unsigned bank = sequence & 1U;
                const auto args = countedCombineArgs(d.cft[bank], d.counted_combine);
                const auto wave = bindStoreChannelWave(d, bank);
                completeCountedReaders(wave.transport, args, sequence / kStoreMaxWaves + 1, marker);
            }
        }
#endif
        st_relaxed_gpu_global(&control.oldest, sequence + 1);
    }
    return ncclSuccess;
}

__device__ __forceinline__ bool storeHandleValid(const ncclEpDevHandle* d) {
    return d != nullptr && d->magic == NCCL_EP_MAGIC && d->size == sizeof(*d) && d->store != nullptr;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, bool kNvlinkOnly,
          uint64_t kStreamingModes, typename Execution>
static __device__ __forceinline__ ncclResult_t validateStoreRole(
    const ncclEpDevHandle* d, const uint64_t* mask, void* input, int worker, int count, Execution execution) {
    constexpr bool kReturnCombine = kOperation == NCCL_EP_DEV_RETURN || kOperation == NCCL_EP_DEV_COMBINE;
    if (d->hidden != kWidth || d->num_topk != kTopK || d->routing.topk_idx_is_int64 != (sizeof(Index) == 8) ||
        (kNvlinkOnly && !d->nvlink_only) || !storeExecutionFits<kReturnCombine>(*d, execution) ||
        (input != nullptr && reinterpret_cast<uintptr_t>(input) %
            (kOperation == NCCL_EP_DEV_RECV ? alignof(uint64_t) : kStoreTmaAlignment) != 0) ||
        (mask != nullptr && reinterpret_cast<uintptr_t>(mask) % alignof(uint64_t) != 0)) {
        return ncclInvalidArgument;
    }
    if constexpr (kStoreHierarchyOnly) {
        if (d->dispatch_algo != LlDispatchAlgo::kHierarchical) {
            return ncclInvalidUsage;
        }
    }
    if (worker < 0 || worker >= count) {
        return ncclInvalidArgument;
    }
    if constexpr (kOperation == NCCL_EP_DEV_DISPATCH || kOperation == NCCL_EP_DEV_RECV) {
        if constexpr (kOperation == NCCL_EP_DEV_RECV &&
                      storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL)) {
            if (d->dispatch_algo == LlDispatchAlgo::kHierarchical &&
                (Execution::kPlaced || get_dynamic_smem_size() < d->dispatch_shared_memory_bytes)) {
                return ncclInvalidUsage;
            }
        }
        if (!storeChoiceCompiled(NCCL_EP_CUTE_LL_DISPATCH_ALGOS, d->variant.dispatch_algo) ||
            (d->dispatch_cft && (!NCCL_EP_CFT_DEVICE_SUPPORTED ||
                                 (mask != nullptr && d->dispatch_algo == LlDispatchAlgo::kGeneral)))) {
            return ncclInvalidUsage;
        }
    }
    if constexpr (kOperation == NCCL_EP_DEV_DISPATCH) {
        if (d->dispatch_algo == LlDispatchAlgo::k2SidedRmLsa) {
            if (stageLsaSimtRow(*d, execution) &&
                get_dynamic_smem_size() < storeCallScratchOffset(*d, execution) + d->dispatch_shared_memory_bytes) {
                return ncclInvalidUsage;
            }
        } else if (d->dispatch_shared_memory_bytes != 0 &&
                   (Execution::kPlaced || get_dynamic_smem_size() < d->dispatch_shared_memory_bytes)) {
            return ncclInvalidUsage;
        }
    }
    if constexpr (kOperation == NCCL_EP_DEV_RETURN || kOperation == NCCL_EP_DEV_COMBINE) {
        if (d->combine_kernel == LlCombineKernel::kCftRm) {
            namespace smem = nccl_ep::ll::combine_smem;
            constexpr int kBytes = sizeof(uint16_t);
            constexpr int kWarps = smem::recv_decode_warps(kWidth, kBytes) + smem::kNumRecvTmaWarps;
            const int warps = execution.threads() / kWarpSize;
            const size_t required = kOperation == NCCL_EP_DEV_RETURN ?
                warps * smem::send_warp_smem_bytes_lsa(kWidth, kBytes) :
                min(smem::max_recv_groups(kBytes), warps / kWarps) * smem::recv_group_smem_bytes_lsa(kWidth, kBytes);
            if (!kCompileCountedCombine || Execution::kPlaced || !NCCL_EP_CFT_DEVICE_SUPPORTED ||
                get_dynamic_smem_size() < required) {
                return ncclInvalidUsage;
            }
        } else if (d->combine_kernel == LlCombineKernel::k2SidedRmLsa || d->variant.records_dst) {
            size_t required = d->combine_shared_memory_bytes;
            if constexpr (kOperation == NCCL_EP_DEV_RETURN) {
                required = d->combine_kernel == LlCombineKernel::k1SidedRmLsa ? 0 :
                    (execution.threads() / kWarpSize) * nccl_ep::ll::combine_smem::send_warp_smem_bytes_lsa(
                        kWidth, ncclTypeSize(d->return_in_datatype));
            }
            if (Execution::kPlaced || get_dynamic_smem_size() < required) {
                return ncclInvalidUsage;
            }
        } else if (d->combine_kernel == LlCombineKernel::k2SidedLamportRmLsa) {
            if (kOperation == NCCL_EP_DEV_RETURN &&
                get_dynamic_smem_size() < storeCallScratchOffset(*d, execution) +
                    (execution.threads() / kThreadsPerWarp) * d->lsa_shared_stride_per_warp) {
                return ncclInvalidUsage;
            }
        } else if (d->combine_shared_memory_bytes != 0 &&
            get_dynamic_smem_size() < storeCallScratchOffset(*d, execution) +
                (execution.threads() / kThreadsPerWarp) * kStoreTmaBytesPerWarp) {
            return ncclInvalidUsage;
        }
    }
    if constexpr (kStreamingModes != kStoreAllStreamingModes) {
        if ((kStreamingModes & storeStreamingBit(*d)) == 0) {
            return ncclInvalidUsage;
        }
    }
    return ncclSuccess;
}

template <ncclEpDevOperation_t kOperation, int kWidth, int kTopK, typename Index, bool kNvlinkOnly,
          bool kWhole, bool kTrackRecv, uint64_t kStreamingModes, typename Execution>
static __device__ __forceinline__ ncclResult_t callStoreRole(
    const ncclEpDevHandle* d, const uint64_t* mask, void* input, int worker, Execution execution) {
    if constexpr (kStoreChannelOnly) {
        if (!orderedStoreChannelsBound(*d)) {
            return ncclInvalidUsage;
        }
        if constexpr (kOperation == NCCL_EP_DEV_DISPATCH || kOperation == NCCL_EP_DEV_RECV) {
            return callOrderedStoreDispatch<kOperation, kWidth, kTopK, Index, kWhole>(
                *d, mask, input, worker, execution);
        } else {
            return callOrderedStoreChannel<kOperation, kWidth, kTopK, Index, kWhole>(*d, input, worker, execution);
        }
    }
    static_assert(kWidth > 0 && kWidth % 16 == 0 && kWidth <= INT32_MAX / 8);
    static_assert(kTopK > 0 && kTopK <= kWarpSize - nccl_ep::ll::kLlDispatchControlWarps);
    static_assert(std::is_same<Index, int32_t>::value || std::is_same<Index, int64_t>::value);
    static_assert(!kTrackRecv || kOperation == NCCL_EP_DEV_RECV);
    if (!storeHandleValid(d)) {
        return ncclInvalidArgument;
    }
    const unsigned workers[] = {d->dispatch_ctas, d->recv_ctas, d->return_ctas, d->combine_ctas};
    const int count = kWhole ? 1 : static_cast<int>(workers[kOperation]);
    // Ordered callers validate specialization and placement on the host.
    // Keep the checked contract for placed groups, peer Return, overlapping
    // waves and debug builds. Both paths execute the same hierarchy body.
    if (Execution::kPlaced || kNvlinkOnly || kTrackRecv || !orderedStoreHierarchy(*d)) {
        const auto result = validateStoreRole<kOperation, kWidth, kTopK, Index, kNvlinkOnly, kStreamingModes>(
            d, mask, input, worker, count, execution);
        if (result != ncclSuccess) {
            return result;
        }
    }
    const StoreDispatchShare share{worker, count};
    if constexpr (kOperation == NCCL_EP_DEV_DISPATCH && !kNvlinkOnly && !kStoreHierarchyOnly) {
        if (d->nvlink_only) {
            return selectStoreLayout<kOperation, kWidth, kTopK, Index, true, false, kStreamingModes>(
                *d, mask, input, share, execution);
        }
    }
    return selectStoreLayout<kOperation, kWidth, kTopK, Index, kNvlinkOnly, kTrackRecv, kStreamingModes>(
        *d, mask, input, share, execution);
}

__device__ __forceinline__ bool storeTracksReceiveProgress(const ncclEpDevHandle& d) {
    return d.streaming_return == NCCL_EP_DEV_RETURN_ALLOW_PARTIAL || d.recv_tile_tokens != 0;
}

template <int kWidth, int kTopK, typename Index, bool kNvlinkOnly, bool kWhole, bool kMaskOut, bool kTiles,
          uint64_t kStreamingModes, typename Execution>
static __device__ __forceinline__ ncclResult_t callStoreRecv(
    const ncclEpDevHandle* d, uint64_t* mask_out, int worker, Execution execution) {
    if constexpr (!kStoreChannelOnly || kStreamingModes != kStoreNonStreaming) {
        if (!storeHandleValid(d)) {
            return ncclInvalidArgument;
        }
        if (!kTiles && d->recv_tile_tokens != 0) {
            return ncclInvalidUsage;
        }
    }
    if (!kMaskOut && mask_out != nullptr) {
        return ncclInvalidUsage;
    }
    if constexpr (kTiles || (kStreamingModes & kStoreStreamingModes) != 0) {
        if (storeTracksReceiveProgress(*d)) {
            return callStoreRole<NCCL_EP_DEV_RECV, kWidth, kTopK, Index, kNvlinkOnly, kWhole, true, kStreamingModes>(
                d, nullptr, mask_out, worker, execution);
        }
    }
    return callStoreRole<NCCL_EP_DEV_RECV, kWidth, kTopK, Index, kNvlinkOnly, kWhole, false, kStreamingModes>(
        d, nullptr, mask_out, worker, execution);
}

__device__ __forceinline__ StoreDispatchStatus storeReleaseStatus(const StoreCallWave& w) {
    constexpr unsigned all_roles =
        kStoreDispatchSubmitted | kStoreRecvFinished | kStoreReturnSubmitted | kStoreCombineFinished;
    if (storeDispatchGroupFailed(w.transport)) {
        return StoreDispatchStatus::GroupFailed;
    }
    return (loadStoreWave(w.lifetime) & all_roles) == all_roles ? StoreDispatchStatus::Success :
                                                                StoreDispatchStatus::Pending;
}

// Every peer sent a Return after consuming our Dispatch, even on empty
// channels. Private Return staging is not reused until every peer sends
// the next Dispatch, which follows their Combine of this wave.
template <bool kRetire>
__device__ __forceinline__ ncclResult_t releaseStoreHierarchyLeader(const ncclEpDevHandle* d) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> oldest(d->dev_slot.control->oldest);
    const uint64_t sequence = oldest.load(cuda::memory_order_acquire);
    if (sequence == UINT64_MAX) {
        return ncclInvalidUsage;
    }
    const auto w = bindStoreWave(*d, sequence);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*w.lifetime.active);
    if (active.load(cuda::memory_order_acquire) != sequence) {
        return ncclSuccess;
    }
    const auto status = storeReleaseStatus(w);
    if (status == StoreDispatchStatus::Success) {
        if constexpr (kRetire) {
            advanceStoreWave(w.lifetime, sequence);
        } else {
            markStoreWave(w.lifetime, kStoreStagingReleased);
        }
    }
    return storeCallResult(status);
}

template <bool kRetire, typename Execution>
__device__ __forceinline__ ncclResult_t releaseStoreResources(
    const ncclEpDevHandle* d, Execution execution, bool channel_hierarchy) {
    const uint64_t sequence = storeCallSequence(d->dev_slot.control->oldest, execution);
    if (sequence == UINT64_MAX) {
        return ncclInvalidUsage;
    }
    const auto w = bindStoreWave(*d, sequence);
    auto* status_word = reinterpret_cast<int*>(storeCallScratch(*d, execution));
    const bool reset_at_release = d->store->banks == d->waves_in_flight && !channel_hierarchy;
    if (execution.thread() == 0) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*w.lifetime.active);
        auto status = StoreDispatchStatus::Success;
        if (active.load(cuda::memory_order_acquire) == sequence) {
            status = storeReleaseStatus(w);
            if (status == StoreDispatchStatus::Success && kRetire && d->store->banks > d->waves_in_flight &&
                d->recv_out_policy == NCCL_EP_DEV_RECV_OUT_CONTIGUOUS && !d->zero_copy &&
                d->combine_kernel != LlCombineKernel::k2SidedLamportRmLsa &&
                storeReturnProvesQuiescence(w.transport, w.dispatch)) {
                advanceStoreWave(w.lifetime, sequence);
            } else if (status == StoreDispatchStatus::Success) {
                if (kRetire || d->recv_out_policy != NCCL_EP_DEV_RECV_OUT_INDEXED) {
                    markStoreWave(w.lifetime, kStoreInputsReleased);
                }
                if (kRetire || !d->nvlink_only) {
                    int next_peer = 0;
                    // Whole-role Return follows completed Recv. Its acquisition can release the peer's
                    // private Dispatch bank when receivers keep no references to it.
                    const bool buffered_nvlink = d->nvlink_only && w.transport.attention_ranks == 0 &&
                        w.transport.rank_mask == nullptr && d->recv_out_policy == NCCL_EP_DEV_RECV_OUT_CONTIGUOUS &&
                        d->streaming_return == NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY &&
                        w.transport.direct_output.data_window == ncclWindow_t{} &&
                        w.transport.direct_output.scales_window == ncclWindow_t{};
                    // Checked Lamport uses retirement acknowledgments instead
                    // of round words to protect the previous sentinel segment.
                    const auto* buffered_dispatch = buffered_nvlink &&
                        d->combine_kernel != LlCombineKernel::k2SidedLamportRmLsa ? &w.dispatch : nullptr;
                    status = tryQuiesceStoreWave<kRetire>(w.transport, w.lifetime, w.retirement, buffered_dispatch,
                                                          sequence, next_peer);
                    if constexpr (kRetire) {
                        if (status == StoreDispatchStatus::Pending) {
                            const uint64_t start = clock64();
                            do {
                                status = tryQuiesceStoreWave<true>(w.transport, w.lifetime, w.retirement, buffered_dispatch,
                                                             sequence, next_peer);
                            } while (status == StoreDispatchStatus::Pending &&
                                     clock64() - start < w.transport.timeout_cycles);
                            if (status == StoreDispatchStatus::Pending) {
                                status = storeDispatchFail(w.transport, StoreDispatchStatus::Timeout);
                            }
                        }
                    }
                }
                if (status == StoreDispatchStatus::Success) {
                    status = tryReleaseStoreStaging(w.transport, w.lifetime, sequence, !d->nvlink_only);
                }
                if constexpr (kRetire) {
                    if (!reset_at_release && status == StoreDispatchStatus::Success) {
                        advanceStoreWave(w.lifetime, sequence);
                    }
                }
            }
        }
        *status_word = static_cast<int>(status);
    }
    execution.sync();
    const auto status = static_cast<StoreDispatchStatus>(*status_word);
    execution.sync();
    if constexpr (kRetire) {
        if (reset_at_release && status == StoreDispatchStatus::Success) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*w.lifetime.active);
            if (active.load(cuda::memory_order_acquire) == sequence) {
                StorePartialWave partial{};
                if (storeTracksReceiveProgress(*d)) {
                    partial = bindStorePartialWave(*d, sequence);
                }
                return storeCallResult(tryRetireStoreWave(
                    w.transport, w.dispatch, w.returned, w.lifetime, partial, sequence, status_word, execution));
            }
        }
    }
    return storeCallResult(status);
}

// Keep the GIN acknowledgment path out of the single-wave channel kernel.
template <bool kRetire, typename Execution>
static __device__ __noinline__ ncclResult_t releaseStoreHierarchyFallback(
    const ncclEpDevHandle* d, Execution execution, bool channel_hierarchy) {
    return releaseStoreResources<kRetire>(d, execution, channel_hierarchy);
}

template <bool kRetire, typename Execution>
__device__ __forceinline__ ncclResult_t releaseStoreCall(const ncclEpDevHandle* d, Execution execution) {
    if (!storeHandleValid(d) ||
        !storeExecutionFits(*d, execution)) {
        return ncclInvalidArgument;
    }
    if (get_dynamic_smem_size() < storeCallScratchOffset(*d, execution) + sizeof(int)) {
        return ncclInvalidUsage;
    }
    if constexpr (kStoreHierarchyOnly) {
        if (d->dispatch_algo != LlDispatchAlgo::kHierarchical) {
            return ncclInvalidUsage;
        }
    }
    if (orderedStoreHierarchy(*d)) {
        // The caller orders release after all local users. Each peer
        // acquired our Dispatch before publishing its Return channels.
        if constexpr (kRetire) {
            if (execution.thread() == 0) {
                // Only Dispatch and Recv read the epoch. The channel
                // handoff covers their last use before this release.
                advanceOrderedStoreEpoch(*d->dev_slot.control);
            }
        }
        return ncclSuccess;
    }
    // Hierarchical Dispatch initializes the source counts. Its channel
    // Combine consumes and resets every flag at the handoff. Neither side
    // uses the per-peer census, ready bits or partial Return state.
    const bool channel_hierarchy =
        d->dispatch_algo == LlDispatchAlgo::kHierarchical && d->lsa_shared_stride_per_warp != 0;
    if (channel_hierarchy && d->waves_in_flight == 1 && d->rank_mask == nullptr) {
        // Order every caller's last use before the leader publishes reuse.
        if (execution.threads() == kWarpSize) {
            __syncwarp();
            const int result = execution.thread() == 0 ? releaseStoreHierarchyLeader<kRetire>(d) : ncclSuccess;
            __syncwarp();
            return static_cast<ncclResult_t>(__shfl_sync(kStoreWarpMask, result, 0));
        }
        auto* result = reinterpret_cast<int*>(storeCallScratch(*d, execution));
        execution.sync();
        if (execution.thread() == 0) {
            *result = releaseStoreHierarchyLeader<kRetire>(d);
        }
        execution.sync();
        const int status = *result;
        execution.sync();
        return static_cast<ncclResult_t>(status);
    }
    if constexpr (kStoreHierarchyOnly) {
        return releaseStoreHierarchyFallback<kRetire>(d, execution, channel_hierarchy);
    }
    return releaseStoreResources<kRetire>(d, execution, channel_hierarchy);
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
