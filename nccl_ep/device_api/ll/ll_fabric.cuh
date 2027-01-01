/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "device/ll_ep.cuh"
#include "device/ll/ll_dispatch_cft_lsa.cuh"
#include "device/ll/ll_combine_cft_lsa.cuh"
#include "ll_dispatch.cuh"
#include "../execution.cuh"
#include "ll_combine.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

__device__ __forceinline__ nccl_ep::ll::cft_dispatch_args_t countedDispatchArgs(const cft_dispatch_args_t& bank) {
    nccl_ep::ll::cft_dispatch_args_t args{};
    args.peerLeIds = bank.peerLeIds;
    args.recvBase = bank.recvBase;
    args.parityOff = bank.parityOff;
    args.hdrRegionOff = bank.parityOff;
    args.srcRankRegionBytes = bank.srcRankRegionBytes;
    args.bytesCntrBaseOff = bank.bytesCntrBaseOff;
    args.recvByteCounters = bank.recvByteCounters;
    args.cumulByteExpect = bank.cumulByteExpect;
    args.outputOffset = bank.outputOffset;
    args.scaleOutputOffset = bank.scaleOutputOffset;
    args.countedPayload = bank.countedPayload;
    args.mixedSources = bank.mixedSources;
    return args;
}

// Every remote ordinary source publishes after its final fabric drain.
// The Host wait joins the self stores and transfers fabric visibility to
// generic header and row readers before the caller releases its copy warps.
template <bool kCompactSources = false>
__device__ __forceinline__ StoreDispatchStatus waitLsaCftSource(
    const StoreDispatchTransport& transport, const StoreDispatchWire& wire, int source, int channel) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    nccl_ep::ll::dispatch_kernel_args_t<float> args{};
    args.currRank = transport.rank;
    args.timeoutCycles = transport.timeout_cycles;
    args.asyncErrorFlag = transport.host_error;
    const auto cft = countedDispatchArgs(*transport.cft);
    const auto wait = [&](auto compact, auto mixed) {
        // cft already addresses the copy of this wave. The bank argument only names the copy to tail-fill CTAs,
        // which this launch has not.
        nccl_ep::ll::awaitSourceCountCftLsa<
            decltype(compact)::value, decltype(mixed)::value, /*kTailFillCtas=*/0, /*kGroupRows=*/1,
            /*kCountCta=*/false, /*kLamportHdr=*/false>(
            args, cft, /*bank=*/0, transport.count,
            kCompactSources ? transport.cft->countedBytes : wire.packet_bytes,
            transport.cft_lsa_workers, transport.local_experts, source, channel);
    };
    if constexpr (kCompactSources) {
        if (cft.countedPayload) {
            if (cft.mixedSources) {
                wait(std::true_type{}, std::true_type{});
            } else {
                wait(std::true_type{}, std::false_type{});
            }
        } else if (cft.mixedSources) {
            wait(std::false_type{}, std::true_type{});
        } else {
            wait(std::false_type{}, std::false_type{});
        }
    } else {
        wait(std::false_type{}, std::false_type{});
    }
    if (nccl_ep::ll::lsaCftDecodeCount(transport.count, source) > transport.capacity) {
        return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
    }
    return StoreDispatchStatus::Success;
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

// Independent Recv workers clear their own stale rows. They can copy a
// completed remote source before local senders finish. A partially published
// self count must never block the caller from polling other sources.
__device__ __forceinline__ StoreDispatchStatus tryLsaCftSource(
    const StoreDispatchTransport& transport, int source, int& count) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    namespace host = nccl_ep::ll;
    const bool self = source == transport.rank;
    const auto* flag = transport.count + source;
    const unsigned word = self ? ld_acquire_global(flag) : ld_acquire_sys_global(flag);
    const unsigned arrived = (word >> host::kLsaCftCtaShift) & host::kLsaCftArrivalMask;
    const bool counted = (word & host::kLsaCftCountedFlag) != 0;
    const unsigned expected = host::ll_lsa_cft_expected_arrivals(self, counted, transport.cft_lsa_workers);
    if (arrived < expected) {
        return StoreDispatchStatus::Pending;
    }
    count = static_cast<int>(word & host::kLsaCftTokenMask);
    const auto& bank = *transport.cft;
    if (arrived != expected || count > transport.capacity ||
        ((!bank.mixedSources || self) && counted != bool(bank.countedPayload))) {
        return storeDispatchFail(transport, StoreDispatchStatus::InvalidCount);
    }
    compiler_fence();
    if (!self && counted) {
        // One checked Recv worker owns the source's cumulative byte target.
        // The packed count may arrive ahead of the compact header and rows.
        const auto target = host::cftRecvChannel(countedDispatchArgs(bank), source, 0, 1);
        if (host::cftAwaitPayload(target, count, bank.countedBytes, transport.timeout_cycles,
                                  transport.host_error, transport.rank, source, 0) != count) {
            return storeDispatchFail(transport, StoreDispatchStatus::DeviceFailure);
        }
    } else if (!self) {
        ncclMemFence(ncclCoopThread{}, cuda::memory_order_acquire, ncclMemProxyType::Fabric,
                               ncclMemProxyType::Generic, ncclMemFenceScope::Sys);
    }
    return StoreDispatchStatus::Success;
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

// Only the worker owning the first channel of a destination publishes its count.
// A whole-operation worker may own more than one warp's worth of destinations.
template <typename Index>
__device__ __forceinline__ void publishCountedDispatchChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const Index* experts, int tokens,
    int topk, StoreDispatchChannels channels, int lane) {
    __shared__ int counts[kWarpSize];
    const int local = transport.local_experts;
    // Mirror the Host rank bounds, including the final boundary rank.
    // Only a worker covering more than a warp of destinations reuses counts.
    int begin = channels.first / local;
    const int last = channels.end / local + 1;
    for (int first = channels.first; first < channels.end; begin += kWarpSize) {
        const int end = min(channels.end, (begin + kWarpSize) * local);
        nccl_ep::ll::countTokensPerRankCft(
            experts, tokens, topk, local, begin, min(last, begin + kWarpSize), counts, lane);
        __syncwarp();
        nccl_ep::ll::cftPublishCountEarly(first, end, counts, lane, transport.rank, transport.ranks, local,
            transport.count_offset, transport.count, transport.host_error, transport.windows, transport.comm,
            wave.expected);
        if (end == channels.end) {
            break;
        }
        __syncwarp();
        first = end;
    }
}

#if NCCL_EP_CFT_DEVICE_SUPPORTED
// The Host sender exits after the drain. A Device worker can initialize
// these same slots for another partition or wave in the same CTA.
template <class Geometry>
__device__ __forceinline__ void finishCftSender(
    nccl_ep::ll::CftSendContext<Geometry>& sender, const StoreDispatchTransport& transport) {
    nccl_ep::ll::cftDrainSender(sender, transport.timeout_cycles, transport.host_error, transport.rank);
#pragma unroll
    for (int stage = 0; stage < Geometry::kRingDepth; ++stage) {
        mbarrier_inval(sender.tmaMbars + stage);
    }
    mbarrier_inval(&sender.fabricSmem->bar);
}

// General cftSendToken prefetches a single plane. Forwarded rows load the
// next token and its scales into one tile before issuing the current puts.
template <int kTopK, class Geometry, typename Index>
__device__ __forceinline__ void sendForwardedCftToken(
    nccl_ep::ll::CftSendContext<Geometry>& sender, const nccl_ep::ll::cft_dispatch_args_t& args,
    const nccl_ep::ll::CftSelfDestination& self, const nccl_ep::ll::CftMessageLayout& msg,
    const StoreDispatchTransport& transport, const StoreDispatchInput& input, const Index* experts,
    const uint8_t* header, int* sent, int token, int workers, int lane) {
    namespace host = nccl_ep::ll;
    const int iteration = token / workers;
    const int slot = iteration % Geometry::kRingDepth;
    auto* tile = sender.tile(slot);
    auto* destinations = sender.destScratch + slot * (host::kCftDestScratchInts / 2);
    const auto mask = host::cftPrepareToken<kTopK>(destinations, tile, self, token, experts, header, sent,
                                                   transport.local_experts, transport.rank, msg.hdrBytes, lane);
    if (lane == 0) {
        uint32_t phase = (iteration / Geometry::kRingDepth) & 1;
        if (!host::cftAwaitStagedPayload(sender, slot, &phase, transport.timeout_cycles,
                                         transport.host_error, transport.rank)) {
            return;
        }
        const size_t next = static_cast<size_t>(token) + workers;
        if (next < static_cast<size_t>(input.token_count)) {
            const auto* row = reinterpret_cast<const int4*>(input.tokens + next * msg.hiddenBytes);
            host::cftStagePayload(sender, slot ^ 1, row, msg, input.scales + next * Geometry::kScaleBytes);
        }
        if (mask != 0) {
            const size_t counter = args.parityOff + args.bytesCntrBaseOff +
                                   size_t(transport.rank) * kStoreCftCounterStride;
            host::cftPutToken(sender, args, self, msg, destinations, tile, mask, counter, transport.rank,
                              /*skipHdr=*/false, /*uncountedPayload=*/false);
            host::cftReleaseTile(sender);
            host::cftSettleIfOverBudget(sender, transport.timeout_cycles, transport.host_error, transport.rank);
        }
    }
}
#endif

// The ordered path uses the caller's Dispatch -> Recv handoff for self TMA.
// Independent Recv workers instead acquire the Dispatch completion count,
// published by finishStoreCall after all sending workers drain.
template <bool kChannels, bool kForward, typename Index, typename Weight, int kWidth, int kTopK, ncclEpLayout_t kLayout,
          typename Execution, typename Clear>
__device__ __forceinline__ StoreDispatchStatus sendCountedDispatch(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, StoreDispatchChannels channels, Execution execution,
    Clear clear) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    namespace host = nccl_ep::ll;
    constexpr int kTokenBytes = kForward ? kWidth : kWidth * host::kCftElementBytes;
    constexpr int kScaleBytes = kForward ? generalCftScaleBytes(kWidth) : 0;
    using Geometry = host::CftTileGeometry<kWidth, kTopK, kLayout, false, kTokenBytes, kScaleBytes>;
    const int warp = execution.thread() / kWarpSize;
    const int lane = execution.thread() % kWarpSize;
    const int send_threads = static_cast<int>(execution.threads()) - kWarpSize;
    const auto* experts = static_cast<const Index*>(input.experts);
    if (execution.thread() >= send_threads) {
        if constexpr (kChannels) {
            clear(lane);
            publishCountedDispatchChannels(transport, wave, experts, input.token_count, kTopK, channels, lane);
        }
        return StoreDispatchStatus::Success;
    }

    extern __shared__ __align__(128) uint8_t tiles[];
    __shared__ ncclCftSmem fabric;
    __shared__ __align__(8) uint64_t barriers[Geometry::kRingDepth];
    const auto args = countedDispatchArgs(*transport.cft);
    host::CftSendContext<Geometry> sender;
    host::cftCarveSendContext(sender, tiles, &fabric, barriers, transport.ranks);
    // Both self and fabric use absolute source slots in this allocation.
    auto* base = transport.receive + transport.rank * wire.source_region_bytes;
    const host::CftSelfDestination self{base, base + wire.split_headers_bytes, nullptr};
    const host::CftMessageLayout msg{
        wire.header_bytes, kTokenBytes, Geometry::kPayloadBytes, wire.packet_bytes, transport.capacity};
    const auto* tokens = reinterpret_cast<const int4*>(input.tokens);
    constexpr size_t kVectors = kTokenBytes / sizeof(int4);
    if (warp == 0) {
        host::cftInitSender(sender, args.peerLeIds, transport.ranks, lane);
        if (lane == 0 && share.index < input.token_count) {
            const auto* scales = kForward ? input.scales + size_t(share.index) * kScaleBytes : nullptr;
            host::cftStagePayload(sender, 0, tokens + share.index * kVectors, msg, scales);
        }
    }
    for (int token = share.index; token < input.token_count; token += share.count) {
        auto* row = transport.staging + token * wire.header_bytes;
        auto* header = reinterpret_cast<host::DispatchHdr<kLayout>*>(row);
        const size_t route = static_cast<size_t>(token) * kTopK + warp;
        const Index expert = warp < kTopK ? ld_volatile_global(experts + route) : -1;
        if (warp < kTopK && lane == 0) {
            if (warp == 0) {
                header->token_id = token;
            }
            header->rtr[warp].expert_id = expert < 0 ? kStoreNoExpert : static_cast<uint16_t>(expert);
            if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
                header->rtr[warp].topk_weight = static_cast<const Weight*>(input.weights)[route];
            } else if (wave.return_rows != nullptr && expert >= 0) {
                // A single fabric row can feed multiple experts at this peer.
                // Each valid route returns independently in streaming mode.
                atomicAdd(wave.return_rows + static_cast<int>(expert) / transport.local_experts, 1);
            }
        }
        // Join the header writers before warp zero issues the payload.
        execution.subgroup_sync(1, send_threads);
        if (warp == 0) {
            auto* sent = kChannels ? wave.sent : wave.expected;
            if constexpr (kForward) {
                sendForwardedCftToken<kTopK>(sender, args, self, msg, transport, input, experts, row, sent,
                                              token, share.count, lane);
            } else {
                host::cftSendToken<kTopK>(sender, args, self, msg, token, share.count, input.token_count, experts,
                    tokens, kVectors, row, sent, transport.local_experts, transport.rank, lane,
                    transport.timeout_cycles, transport.host_error);
            }
        }
    }
    if (warp == 0 && lane == 0) {
        finishCftSender(sender, transport);
    }
    return StoreDispatchStatus::Success;
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

__device__ __forceinline__ StoreDispatchStatus acquireCountedDispatch(
    const StoreDispatchTransport& transport, int source, int channel, int count, size_t row_bytes) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    if (source != transport.rank) {
        const auto args = countedDispatchArgs(*transport.cft);
        const auto target = nccl_ep::ll::cftRecvChannel(args, source, channel, transport.local_experts);
        if (nccl_ep::ll::cftAwaitPayload(target, count, row_bytes, transport.timeout_cycles, transport.host_error,
                                        transport.rank, source, channel) != count) {
            return storeDispatchFail(transport, StoreDispatchStatus::DeviceFailure);
        }
    }
    return StoreDispatchStatus::Success;
#else
    return StoreDispatchStatus::UnsupportedTransport;
#endif
}

#if NCCL_EP_CFT_DEVICE_SUPPORTED
// Keep Dispatch's bank-relative base. The remote addresses include the
// registered endpoint offset, whereas the local ones use the matching pointer.
__device__ __forceinline__ nccl_ep::ll::cft_combine_args_t countedCombineArgs(
    const cft_dispatch_args_t& dispatch, const CountedCombineOffsets& offsets) {
    auto* inbox = static_cast<uint8_t*>(dispatch.recvBase);
    auto* targets = reinterpret_cast<uint8_t*>(dispatch.cumulByteExpect);
    nccl_ep::ll::cft_combine_args_t args{};
    args.peerLeIds = dispatch.peerLeIds;
    args.recvBase = inbox;
    args.parityOff = dispatch.parityOff;
    args.dataBaseOff = offsets.data;
    args.bytesCntrBaseOff = offsets.counters;  // also locates the local counters, behind recvBase
    args.cumulByteExpect = reinterpret_cast<uint64_t*>(targets + offsets.targets);
    args.completionMarkerOff = dispatch.parityOff + offsets.completion_markers;
    args.completionCounterOff = dispatch.parityOff + offsets.completion_counters;
    args.completionCounters = reinterpret_cast<uint64_t*>(inbox + offsets.completion_counters);
    return args;
}

template <int kWidth, int kTopK, ncclDataType_t kType, bool kOrdered>
__device__ __forceinline__ void returnCountedChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnInput& input,
    const nccl_ep::ll::cft_combine_args_t& args, StoreDispatchShare share, StoreChannelPartition partition,
    uint8_t* scratch, int warp, int lane) {
    namespace host = nccl_ep::ll;
    namespace smem = host::combine_smem;
    namespace cft = nccl_ep::cft;
    constexpr int kBytes = ncclTypeSize(kType);
    constexpr int kVectors = smem::hidden_int4(kWidth, kBytes);
    constexpr int kUnrolls = smem::send_unrolls(kWidth, kBytes);
    constexpr int kStageBytes = smem::recv_tile_int4(kUnrolls) * sizeof(int4) + smem::kTmaBarrierAndPaddingBytes;
    // One TMA chunk of a row: the data part of a stage.
    constexpr int kChunkBytes = smem::recv_tile_int4(kUnrolls) * int(sizeof(int4));
    constexpr int kRowBytes = kWidth * kBytes;
    const int group = warp / partition.warps_per_channel;
    const int sub_warp = warp % partition.warps_per_channel;
    if (group >= partition.channels_per_worker) {
        return;
    }
    const int stride = partition.warps_per_channel * transport.local_experts;
    auto* buffer = scratch + warp * smem::send_warp_smem_bytes_lsa(kWidth, kBytes);
    auto tiles = PatternVisitor([=](int stage) {
        return reinterpret_cast<int4*>(buffer + stage * kStageBytes);
    });
    auto barriers = storeReturnBarriers<kWidth, kType>(buffer);
    auto load = [&](int stage, const int4* source, int bytes) {
        tma_load_1d(tiles[stage], source, barriers[stage], bytes);
        mbarrier_arrive_and_expect_tx(barriers[stage], bytes);
    };
    __shared__ ncclCftSmem tracking[kMaxWarpsPerCta];
    auto* inbox = static_cast<uint8_t*>(args.recvBase) + args.dataBaseOff;
    const size_t counter = args.parityOff + args.bytesCntrBaseOff + size_t(transport.rank) * kStoreCftCounterStride;
    for (int channel = share.index * partition.channels_per_worker + group; channel < partition.channels;
         channel += share.count * partition.channels_per_worker) {
        const int peer = channel / transport.local_experts;
        const int first = sub_warp * transport.local_experts + channel % transport.local_experts;
        // Ordered Return follows Recv. Use ordinary coherent reads for
        // its local counts and routing records, as in returnLamportShare.
        const int count = kOrdered ? dispatch.source_info[peer] : ld_volatile_global(dispatch.source_info + peer);
        const int rows = __shfl_sync(kStoreWarpMask, count, 0);
        const auto* records = dispatch.source_info + transport.ranks + size_t(peer) * transport.capacity * (kTopK + 1);
        cft::Cft<ncclCoopThread> fabric{};
        ncclCftSmem* const slot = tracking + warp;
        if (lane == 0) {
            fabric.init(ncclCoopThread{}, *slot);
            fence_proxy_async_global();
        }
        if (lane < smem::kNumStages) {
            mbarrier_init(barriers[lane], 1);
            fence_barrier_init();
        }
        __syncwarp();
        uint32_t phase = 0;
        for (unsigned row = first; row < static_cast<unsigned>(rows); row += stride) {
            const auto token = loadStoreSendItem<NCCL_EP_LAYOUT_RANK_MAJOR, kTopK, kOrdered>(records, row);
            if (token.returnTopkIndex < 0) {
                continue;
            }
            const auto* source = reinterpret_cast<const int4*>(input.rows) + size_t(token.dataSlot) * kVectors;
            const size_t offset = (size_t(token.tokenId) * kTopK + token.returnTopkIndex) * kRowBytes;
            host::processAndSendTokenCft<kVectors * int(sizeof(int4)), kChunkBytes, smem::kNumStages,
                                         /*kCountedPayload=*/true>(
                source, reinterpret_cast<int4*>(inbox + offset), peer, transport.rank,
                args.parityOff + args.dataBaseOff + offset, counter, args, fabric,
                tiles, barriers, phase, load, lane, transport.timeout_cycles);
        }
        // A timed-out report can still target this warp's shared barrier.
        // As in CFT Dispatch, never release the tile to the caller on failure.
        if (lane == 0 && fabric.pendingTxCount != 0 && !fabric.flush(ncclCoopThread{}, transport.timeout_cycles)) {
            host::cftReportSendFailure(transport.host_error, transport.rank, peer, "Combine payload");
        }
        finishStoreReturnStripe<kWidth, kType>(buffer, lane);
        tma_store_wait_complete<0>();
        if (lane == 0) {
            // The next channel can initialize this warp's tracking slot again.
            mbarrier_inval(&slot->bar);
            cft::cft_publish_bulk_stores_global();
        }
    }
}

// A byte arrival does not release readers. The first worker acknowledges
// every peer, including ranks with no tokens, only after all reductions and
// their TMA stores have drained. Each physical bank has its own counter.
__device__ __forceinline__ void completeCountedReaders(
    const StoreDispatchTransport& transport, const nccl_ep::ll::cft_combine_args_t& args,
    uint64_t generation, uint8_t* scratch) {
    namespace cft = nccl_ep::cft;
    static_assert(sizeof(ncclCftSmem) <= kCountedMarkerBytes);
    auto* marker = reinterpret_cast<uint64_t*>(scratch + kCountedMarkerBytes);
    const uint64_t target = generation * kCountedMarkerBytes;
    marker[0] = target;
    marker[1] = transport.rank;
    cft::Cft<ncclCoopThread> fabric{};
    auto* const slot = reinterpret_cast<ncclCftSmem*>(scratch);
    fabric.init(ncclCoopThread{}, *slot);
    ncclMemFence(ncclCoopThread{}, cuda::memory_order_release, ncclMemProxyType::Generic,
                  ncclMemProxyType::Fabric, ncclMemFenceScope::Sys);
    for (int peer = 0; peer < transport.ranks; ++peer) {
        if (peer != transport.rank) {
            fabric.putCounted(ncclCoopThread{}, args.peerLeIds[peer],
                args.completionMarkerOff + size_t(transport.rank) * kCountedMarkerBytes,
                args.completionCounterOff + size_t(transport.rank) * kStoreCftCounterStride,
                marker, kCountedMarkerBytes);
        }
    }
    if (fabric.txCount() != 0) {
        fabric.submit(ncclCoopThread{});
        fabric.flushSmem(ncclCoopThread{});
        if (!fabric.flush(ncclCoopThread{}, transport.timeout_cycles)) {
            nccl_ep::ll::cftReportSendFailure(transport.host_error, transport.rank, -1, "Combine read completion");
        }
    }
    // The caller owns this payload scratch again after the completion join.
    mbarrier_inval(&slot->bar);
    for (int peer = 0; peer < transport.ranks; ++peer) {
        const auto* counter = args.completionCounters + size_t(peer) * (kStoreCftCounterStride / sizeof(uint64_t));
        if (peer != transport.rank && cft::waitCounted(ncclCoopThread{}, cuda::memory_order_acquire,
                ncclMemProxyType::Generic, counter, target, transport.timeout_cycles) != ncclSuccess) {
            nccl_ep::ll::cftReportRecvFailure(transport.host_error, transport.rank, peer, 0, "Combine read completion");
        }
    }
}

template <int kWidth, int kTopK, typename Index, ncclDataType_t kType, typename Join>
__device__ __forceinline__ StoreDispatchStatus combineCountedChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch,
    const nccl_ep::ll::cft_combine_args_t& args, StoreDispatchShare share, const Index* routes,
    const uint64_t* expert_mask, int tokens, void* output, uint8_t* scratch, uint64_t generation,
    bool defer_completion, Join join) {
    namespace host = nccl_ep::ll;
    namespace smem = host::combine_smem;
    namespace cft = nccl_ep::cft;
    constexpr int kBytes = ncclTypeSize(kType);
    const int thread = threadIdx.x;
    const int threads = __shfl_sync(kStoreWarpMask, static_cast<int>(blockDim.x), 0);
    const int warp = __shfl_sync(kStoreWarpMask, thread / kWarpSize, 0);
    const int lane = get_lane_id();
    __shared__ uint32_t active[smem::kCftActiveRankMaskWords];
    host::clearRankMaskLocal(active, smem::kCftActiveRankMaskWords, thread, threads);
    if (share.index == 0) {
        // Dispatch elects one route per distinct destination rank per token.
        for (int peer = thread; peer < transport.ranks; peer += threads) {
            if (peer != transport.rank) {
                args.cumulByteExpect[peer] += size_t(dispatch.expected[peer]) * kWidth * kBytes;
            }
        }
    }
    if (!join()) {
        return StoreDispatchStatus::GroupFailed;
    }
    const auto* const counters = reinterpret_cast<const uint64_t*>(
        static_cast<const uint8_t*>(args.recvBase) + args.bytesCntrBaseOff);
    for (int peer = thread; peer < transport.ranks; peer += threads) {
        const auto* counter = counters + size_t(peer) * (kStoreCftCounterStride / sizeof(uint64_t));
        if (peer != transport.rank && cft::waitCounted(ncclCoopThread{}, cuda::memory_order_acquire,
                ncclMemProxyType::Generic, counter, args.cumulByteExpect[peer], transport.timeout_cycles) != ncclSuccess) {
            host::cftReportRecvFailure(transport.host_error, transport.rank, peer, 0, "Combine payload");
        }
        host::setRankActiveLocal(active, peer);
    }
    if (!join()) {
        return StoreDispatchStatus::GroupFailed;
    }
    auto* inbox = static_cast<uint8_t*>(args.recvBase) + args.dataBaseOff;
    bool readers_done;
    if (expert_mask != nullptr) {
        // The Host counted reducer reads unfiltered indices. With an expert
        // mask, deduplicate only the surviving routes, exactly as Dispatch
        // did. Keep the original top-k slot when addressing the inbox.
        const StoreCombineInput input{routes, nullptr, expert_mask, tokens};
        const auto select_peer = [&](int token, int route) {
            const int peer = storeCombinePeer<Index, kTopK>(transport, input, token, route);
            return host::warpFirstTopKOccurence(peer, 1, route);
        };
        const auto find_row = [&](int token, int route, int) {
            return inbox + (size_t(token) * kTopK + route) * kWidth * kBytes;
        };
        fence_proxy_async_global();
        combineStoreRowsTma<kWidth, kTopK, kType, smem::recv_unrolls(kWidth, kBytes)>(
            scratch, output, tokens, share, CtaExecution{}, select_peer, find_row);
        readers_done = join();
    } else {
        host::combineRecvTokensCft<kWidth, kTopK, kType>(routes, inbox, output, scratch, active,
            share.index, share.count, threads, warp, lane, tokens, transport.local_experts);
        tma_store_wait_complete<0>();
        readers_done = join();
        // Join always drains local readers. Even on a worker timeout the caller
        // can reuse this CTA's scratch, so invalidate every live stage barrier.
        constexpr int kGroupWarps = smem::recv_decode_warps(kWidth, kBytes) + smem::kNumRecvTmaWarps;
        constexpr int kGroupBytes = smem::recv_group_smem_bytes_lsa(kWidth, kBytes);
        constexpr int kStageBytes = smem::recv_tma_buffer_bytes(kWidth, kBytes, false);
        const int groups = min(smem::max_recv_groups(kBytes), threads / kWarpSize / kGroupWarps);
        if (thread < groups * smem::kNumStages) {
            auto* stage = scratch + (thread / smem::kNumStages) * kGroupBytes + (thread % smem::kNumStages) * kStageBytes;
            mbarrier_inval(reinterpret_cast<uint64_t*>(stage));
            mbarrier_inval(reinterpret_cast<uint64_t*>(stage + smem::kRecvTmaEmptyBarrierOffsetBytes));
            fence_barrier_init();
        }
    }
    if (!readers_done) {
        __syncthreads();
        return StoreDispatchStatus::GroupFailed;
    }
    if (defer_completion) {
        // All local readers have joined. ReleaseMetadata will acknowledge
        // the caller's last read as well, before any reuse of this slot.
        __syncthreads();
        return StoreDispatchStatus::Success;
    }
    if (share.index == 0 && thread == 0) {
        completeCountedReaders(transport, args, generation, scratch + smem::kRecvTmaPayloadOffsetBytes);
    }
    return join() ? StoreDispatchStatus::Success : StoreDispatchStatus::GroupFailed;
}
#endif

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
