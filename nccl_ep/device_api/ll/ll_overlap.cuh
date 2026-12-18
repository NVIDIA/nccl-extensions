/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "ll_calls.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

constexpr int kStoreWholeBlock = -1;

struct StoreReceiveRange {
    int row;
    int count;
};

__device__ __forceinline__ ncclResult_t storeReceiveRange(
    const ncclEpDevHandle& d, const StoreCallWave& wave, uint64_t sequence, int block, int tile,
    StoreReceiveRange& range) {
    const bool rank_major = d.layout == NCCL_EP_LAYOUT_RANK_MAJOR;
    const int blocks = rank_major ? d.num_ranks : d.num_local_experts;
    const int block_rows = d.recv_block_rows;
    const unsigned tile_rows = d.recv_tile_tokens;
    if (block < 0 || block >= blocks) {
        return ncclInvalidArgument;
    }
    if (tile != kStoreWholeBlock && (tile_rows == 0 || static_cast<unsigned>(tile) >= d.recv_tiles_per_block)) {
        return ncclInvalidUsage;
    }
    if (storeDispatchGroupFailed(wave.transport)) {
        return ncclRemoteError;
    }
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*wave.lifetime.active);
    if (active.load(cuda::memory_order_acquire) != sequence) {
        return ncclInProgress;
    }
    const bool recv_done = (loadStoreWave(wave.lifetime) & kStoreRecvFinished) != 0;
    unsigned first = 0;
    if (tile != kStoreWholeBlock) {
        first = static_cast<unsigned>(tile) * tile_rows;
        if (!recv_done) {
            unsigned required = tile_rows;
            if (rank_major) {
                const int encoded = ld_acquire_sys_global(wave.dispatch.ready + block);
                if (encoded == 0) {
                    return ncclInProgress;
                }
                const unsigned count = encoded - 1;
                if (first >= count) {
                    range = {block * block_rows + static_cast<int>(first), 0};
                    return ncclSuccess;
                }
                const unsigned available = count - first;
                required = available < tile_rows ? available : tile_rows;
            }
            // The tile counter acquires row metadata and payload from all producers.
            const auto partial = bindStorePartialWave(d, sequence);
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> copied(
                partial.tiles[static_cast<size_t>(block) * partial.tiles_per_block + tile]);
            if (copied.load(cuda::memory_order_acquire) < required) {
                return ncclInProgress;
            }
            range = {block * block_rows + static_cast<int>(first), static_cast<int>(required)};
            return ncclSuccess;
        }
    } else if (!recv_done) {
        if (!rank_major || block >= wave.transport.sources() || wave.dispatch.recv_copied == nullptr) {
            return ncclInProgress;
        }
        cuda::atomic_ref<int, cuda::thread_scope_device> copied(wave.dispatch.recv_copied[block]);
        if (copied.load(cuda::memory_order_acquire) != -1) {
            return ncclInProgress;
        }
    }
    const unsigned slot = storeSlot(sequence, d.waves_in_flight);
    const auto output = bindStoreReceive(d, slot);
    const int count = rank_major ? wave.dispatch.source_info[block] : output.expert_counts[block];
    if (tile == kStoreWholeBlock) {
        range = {block * block_rows, count};
        return ncclSuccess;
    }
    const unsigned rows = first < static_cast<unsigned>(count) ? count - first : 0;
    range = {block * block_rows + static_cast<int>(first), static_cast<int>(rows < tile_rows ? rows : tile_rows)};
    return ncclSuccess;
}

__device__ __forceinline__ ncclResult_t tryStoreReceiveView(
    const ncclEpDevHandle* d, int block, int tile, ncclEpDevRecvView_t* view) {
    if (!storeHandleValid(d) || view == nullptr || d->rank_owns_experts == 0) {
        return ncclInvalidArgument;
    }
    if (!storeTracksReceiveProgress(*d)) {
        return ncclInvalidUsage;
    }
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> oldest(d->dev_slot.control->oldest);
    const uint64_t sequence = oldest.load(cuda::memory_order_acquire);
    if (sequence == UINT64_MAX) {
        return ncclInvalidUsage;
    }
    const auto wave = bindStoreWave(*d, sequence);
    StoreReceiveRange range{};
    const auto result = storeReceiveRange(*d, wave, sequence, block, tile, range);
    if (result != ncclSuccess) {
        return result;
    }
    const unsigned slot = storeSlot(sequence, d->waves_in_flight);
    const auto output = bindStoreReceive(*d, slot);
    void* rows;
    if (output.references != nullptr) {
        rows = output.references + range.row;
    } else {
        rows = output.data + static_cast<size_t>(range.row) * d->recv_row_bytes;
    }
    *view = {rows, range.row, range.count, slot, output.sources};
    return ncclSuccess;
}

struct StorePartialSelection {
    int block;
    int tile;
    const int* slots;
    int count;
    bool listed;
};

struct StorePartialResult {
    unsigned sent;
    StoreDispatchStatus status;
};

template <typename Wire, ncclEpLayout_t kLayout, int kTopK>
__device__ __forceinline__ StoreDispatchStatus sendStorePartialRow(
    const StoreCallWave& wave, StorePartialRow& entry, const StoreReturnInput& input,
    int row, StoreTmaScratch* scratch, uint8_t* lamport_scratch, int lane) {
    int source_slot = -1;
    if (lane == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> claim(entry.source_slot);
        source_slot = claim.exchange(-1, cuda::memory_order_relaxed);
    }
    source_slot = __shfl_sync(kStoreWarpMask, source_slot, 0);
    if (source_slot < 0) {
        return StoreDispatchStatus::InvalidRoute;
    }
    const int source = source_slot / wave.transport.capacity;
    const int slot = source_slot % wave.transport.capacity;
    if constexpr (!Wire::kNvfp4 &&
                  Wire::kInputBytes % (kStoreTmaTileBytes * nccl_ep::ll::combine_smem::kMinSendUnrolls) == 0) {
        if (lamport_scratch != nullptr) {
            if (nccl_ep::ll::isRankMasked<true>(wave.transport.rank_mask, source)) {
                return StoreDispatchStatus::Success;
            }
            const nccl_ep::ll::CombineSrcToken token{entry.token, row, entry.topk};
            return sendLamportChunks<Wire::kHidden, kTopK, Wire::kDataType, false>(
                wave.transport, wave.buffers, input, {}, source, 0, 1, 1,
                [&](int) { return token; }, lamport_scratch, lane);
        }
    }
    return sendStoreReturnRow<Wire, kLayout, kTopK, true>(
        wave.transport, wave.buffers, input, {source, slot, entry.token, entry.topk, row}, false, false, scratch, lane);
}

template <typename Wire, ncclEpLayout_t kLayout, int kTopK, typename Execution>
__device__ __forceinline__ ncclResult_t returnStoreRange(
    const ncclEpDevHandle& d, const StoreCallWave& wave, uint64_t sequence, StoreReceiveRange range,
    const int* slots, StoreDispatchShare share, Execution execution) {
    const int thread = execution.thread();
    const int lane = thread % kWarpSize;
    const int warps = execution.threads() / kWarpSize;
    const size_t first = static_cast<size_t>(share.index) * warps + thread / kWarpSize;
    const size_t stride = static_cast<size_t>(share.count) * warps;
    const size_t rows = storeLogicalRows(d);
    auto* scratch = wave.buffers.combine_tma ?
        reinterpret_cast<StoreTmaScratch*>(storeCallScratch(d, execution)) + thread / kWarpSize : nullptr;
    uint8_t* lamport_scratch = nullptr;
    if (d.combine_kernel == LlCombineKernel::k2SidedLamportRmLsa) {
        lamport_scratch = storeCallScratch(d, execution) + (thread / kWarpSize) * d.lsa_shared_stride_per_warp;
        fence_proxy_async_global();
    }
    const auto partial = bindStorePartialWave(d, sequence);
    if (!claimStoreReturn(*partial.submission, kStoreReturnSelectedRows, execution)) {
        return ncclInvalidUsage;
    }
    const auto input = bindStoreReturn(d, storeSlot(sequence, d.waves_in_flight), nullptr);
    StorePartialResult local{0, StoreDispatchStatus::Success};
    for (size_t item = first; item < static_cast<size_t>(range.count); item += stride) {
        const int row = slots == nullptr ? range.row + static_cast<int>(item) : slots[item];
        if (row < 0 || static_cast<size_t>(row) >= rows) {
            local.status = StoreDispatchStatus::InvalidRoute;
            break;
        }
        if (slots != nullptr) {
            const int source = row / wave.transport.capacity;
            if (source >= wave.transport.sources() ||
                row % wave.transport.capacity >= wave.dispatch.source_info[source]) {
                continue;
            }
        }
        local.status = sendStorePartialRow<Wire, kLayout, kTopK>(
            wave, partial.rows[row], input, row, scratch, lamport_scratch, lane);
        if (local.status != StoreDispatchStatus::Success) {
            break;
        }
        ++local.sent;
    }
    __shared__ StorePartialResult results[kMaxWarpsPerCta];
    const int first_warp = (threadIdx.x - thread) / kWarpSize;
    if (lane == 0) {
        results[first_warp + thread / kWarpSize] = local;
        if (local.status != StoreDispatchStatus::Success) {
            storeDispatchFail(wave.transport, local.status);
        }
    }
    execution.sync();
    if (thread == 0) {
        auto total = local;
        for (int warp = 1; warp < warps; ++warp) {
            const auto result = results[first_warp + warp];
            total.sent += result.sent;
            if (result.status > total.status) {
                total.status = result.status;
            }
        }
        if (total.status == StoreDispatchStatus::Success) {
            if (storeDispatchGroupFailed(wave.transport)) {
                total.status = StoreDispatchStatus::GroupFailed;
            } else if (total.sent != 0) {
                updateStorePartialReturn(wave.lifetime, partial.returned, partial.next_return, sequence, total.sent);
            }
        }
        results[first_warp] = total;
    }
    execution.sync();
    const auto status = results[first_warp].status;
    execution.sync();
    return storeCallResult(status);
}

template <typename Wire, ncclEpLayout_t kLayout, int kTopK, typename Execution>
__device__ __forceinline__ ncclResult_t runStorePartialReturn(
    const ncclEpDevHandle& d, StorePartialSelection selection, StoreDispatchShare share, Execution execution) {
    const uint64_t sequence = storeCallSequence(d.dev_slot.control->oldest, execution);
    if (sequence == UINT64_MAX) {
        return ncclInvalidUsage;
    }
    const auto wave = bindStoreWave(d, sequence);
    __shared__ StoreReceiveRange ranges[kMaxWarpsPerCta];
    __shared__ ncclResult_t results[kMaxWarpsPerCta];
    const int first = (threadIdx.x - execution.thread()) / kWarpSize;
    if (!waitStoreCall(wave.transport, [&] {
            if (!selection.listed) {
                ranges[first] = {};
                results[first] = storeReceiveRange(d, wave, sequence, selection.block, selection.tile, ranges[first]);
            } else {
                cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*wave.lifetime.active);
                const bool ready = active.load(cuda::memory_order_acquire) == sequence &&
                                   (loadStoreWave(wave.lifetime) & kStoreRecvFinished) != 0;
                ranges[first] = {0, selection.count};
                results[first] = ready ? ncclSuccess : ncclInProgress;
            }
            return results[first] != ncclInProgress;
        }, execution)) {
        return ncclRemoteError;
    }
    const auto result = results[first];
    const auto range = ranges[first];
    execution.sync();
    if (result != ncclSuccess || range.count == 0) {
        return result;
    }
    return returnStoreRange<Wire, kLayout, kTopK>(d, wave, sequence, range, selection.slots, share, execution);
}

template <int kWidth, int kTopK, ncclDataType_t kType, typename Execution>
__device__ __forceinline__ ncclResult_t selectStorePartialReturn(
    const ncclEpDevHandle& d, StorePartialSelection selection, StoreDispatchShare share, Execution execution) {
#if NCCL_EP_HAS_CUDA_FP4_TYPES
    if constexpr (kType == ncclBfloat16 && kWidth % 64 == 0) {
        if (d.combine_quant == NCCL_EP_COMB_QUANT_NVFP4) {
            using Wire = StoreCombineWire<kType, NCCL_EP_COMB_QUANT_NVFP4, kWidth>;
            if (d.layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                return runStorePartialReturn<Wire, NCCL_EP_LAYOUT_RANK_MAJOR, kTopK>(d, selection, share, execution);
            }
            return runStorePartialReturn<Wire, NCCL_EP_LAYOUT_EXPERT_MAJOR, kTopK>(d, selection, share, execution);
        }
    }
#endif
    using Wire = StoreCombineWire<kType, NCCL_EP_COMB_QUANT_NONE, kWidth>;
    if (d.layout == NCCL_EP_LAYOUT_RANK_MAJOR) {
        return runStorePartialReturn<Wire, NCCL_EP_LAYOUT_RANK_MAJOR, kTopK>(d, selection, share, execution);
    }
    return runStorePartialReturn<Wire, NCCL_EP_LAYOUT_EXPERT_MAJOR, kTopK>(d, selection, share, execution);
}

template <int kWidth, int kTopK, typename Index, bool kWhole, uint64_t kStreamingModes, typename Execution>
__device__ __forceinline__ ncclResult_t callStorePartialReturn(
    const ncclEpDevHandle* d, StorePartialSelection selection, int worker, Execution execution) {
    static_assert(kWidth > 0 && kWidth % 16 == 0 && kWidth <= INT32_MAX / 8);
    static_assert(kTopK > 0 && kTopK <= kWarpSize - nccl_ep::ll::kLlDispatchControlWarps);
    static_assert(std::is_same<Index, int32_t>::value || std::is_same<Index, int64_t>::value);
    if (!storeHandleValid(d) || d->hidden != kWidth || d->num_topk != kTopK ||
        d->routing.topk_idx_is_int64 != std::is_same<Index, int64_t>::value ||
        !storeExecutionFits(*d, execution)) {
        return ncclInvalidArgument;
    }
    if (d->streaming_return != NCCL_EP_DEV_RETURN_ALLOW_PARTIAL || d->rank_owns_experts == 0 ||
        (kStreamingModes & storeStreamingBit(*d)) == 0) {
        return ncclInvalidUsage;
    }
    const int workers = kWhole ? 1 : static_cast<int>(d->return_ctas);
    if (worker < 0 || worker >= workers) {
        return ncclInvalidArgument;
    }
    if (selection.listed) {
        if (d->layout != NCCL_EP_LAYOUT_RANK_MAJOR) {
            return ncclInvalidUsage;
        }
        if (selection.count < 0 || static_cast<size_t>(selection.count) > storeLogicalRows(*d) ||
            (selection.count != 0 && selection.slots == nullptr) ||
            reinterpret_cast<uintptr_t>(selection.slots) % alignof(int) != 0) {
            return ncclInvalidArgument;
        }
        if (selection.count == 0) {
            return ncclSuccess;
        }
    }
    const auto stride = d->combine_kernel == LlCombineKernel::k2SidedLamportRmLsa ?
        d->lsa_shared_stride_per_warp : kStoreTmaBytesPerWarp;
    if (d->combine_shared_memory_bytes != 0 &&
        get_dynamic_smem_size() < storeCallScratchOffset(*d, execution) +
            (execution.threads() / kThreadsPerWarp) * stride) {
        return ncclInvalidUsage;
    }
    const StoreDispatchShare share{worker, workers};
    switch (d->return_in_datatype) {
        case ncclBfloat16:
            return selectStorePartialReturn<kWidth, kTopK, ncclBfloat16>(*d, selection, share, execution);
        case ncclFloat16:
            return selectStorePartialReturn<kWidth, kTopK, ncclFloat16>(*d, selection, share, execution);
        case ncclFloat32:
            return selectStorePartialReturn<kWidth, kTopK, ncclFloat32>(*d, selection, share, execution);
        default:
            return ncclInvalidArgument;
    }
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
