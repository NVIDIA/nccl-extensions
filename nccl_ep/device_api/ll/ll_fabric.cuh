/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "device/ll_ep.cuh"
#include "device/ll/ll_dispatch_cft_lsa.cuh"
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
    mbarrier_inval(&sender.fabric.smem->bar);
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
    __shared__ nccl_ep::cft::Smem fabric;
    __shared__ __align__(8) uint64_t barriers[Geometry::kRingDepth];
    const auto args = countedDispatchArgs(*transport.cft);
    auto sender = host::cftCarveSendContext<Geometry>(tiles, &fabric, barriers, transport.ranks);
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

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
