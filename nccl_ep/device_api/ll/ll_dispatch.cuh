/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <climits>

#include "device/ll/ll_mask.cuh"
#include "device/ll/ll_common.cuh"
#include "device/ll/ll_dispatch_lsa.cuh"
#include "../types.hpp"
#include "ll_dispatch_wire.cuh"
#include "workspace.hpp"

namespace nccl_ep {
namespace device_api {
namespace ll {

constexpr unsigned kStoreWarpMask = 0xffffffffu;

// For d > 0, mulhi(n, floor((2^32 - 1) / d)) is at most one below n / d.
__device__ __forceinline__ int storeQuotient(unsigned n, unsigned d, unsigned reciprocal) {
    const unsigned rank = __umulhi(n, reciprocal);
    return rank + (n - rank * d >= d);
}

// Wave-selected windows for eligible rank-major contiguous NVLink output.
// An empty window leaves that tensor in the transport buffer for Recv to copy.
struct StoreDirectOutput {
    ncclWindow_t data_window;
    ncclWindow_t scales_window;
    size_t data_offset;
    size_t scales_offset;
};

// All offsets, products, alignments and pointer extents are checked by the
// caller before entry. Fabric peers agree on the channel count and symmetric
// window offsets. The group zeros the signal banks before first use.
struct StoreDispatchTransport {
    ncclDevComm* comm;
    const ncclWindow_t* windows;
    uint8_t* staging;
    uint8_t* receive;
    int* count;
    size_t staging_offset;
    size_t receive_offset;
    size_t count_offset;
    size_t signals_offset; // [fabric_channels(), ranks] in windows[0]
    int gin_contexts; // fabric peers require strong and VA signals
    int rank;
    int ranks;
    int attention_ranks;
    int local_experts;
    int capacity;
    uint64_t timeout_cycles;
    int* rank_mask;
    int* group_error;
    StoreDirectOutput direct_output{};
    // Mirror failures for host polling, including a stalled copy-engine drain.
    int* host_error = nullptr;
    const cft_dispatch_args_t* cft = nullptr;
    int cft_lsa_workers = 0; // nonzero for the packed CFT LSA count protocol

    __host__ __device__ int sources() const {
        return attention_ranks == 0 ? ranks : attention_ranks;
    }

    __device__ __forceinline__ bool uses_nvlink(int peer) const {
        if (peer == rank) {
            return true;
        }
        return ncclTeamRankIsMember(ncclTeamLsa(*comm), ncclTeamWorld(*comm), peer);
    }

    __device__ __forceinline__ int fabric_channels() const {
        return gin_contexts < local_experts ? gin_contexts : local_experts;
    }

    __device__ __forceinline__ int fabric_signals(int count) const {
        // Stripe an empty exchange's count through channel zero.
        if (count == 0) {
            return 1;
        }
        const int channels = fabric_channels();
        return count < channels ? count : channels;
    }

    // Only call for a channel with at least one packet.
    __device__ __forceinline__ bool fabric_single_packet(int count, int channel) const {
        return count - channel <= fabric_channels();
    }

    __device__ __forceinline__ uint64_t fabric_signal_value(int count, int channel) const {
        return channel == 0 ? static_cast<uint64_t>(count) + 1 : 1;
    }

    __device__ __forceinline__ size_t fabric_signal_offset(size_t base, int source, int channel) const {
        return base + (static_cast<size_t>(channel) * ranks + source) * sizeof(uint64_t);
    }

    __device__ __forceinline__ int fabric_context(int destination, int channel) const {
        // Spread small exchanges across contexts and stripe large exchanges per peer.
        return (static_cast<unsigned>(destination) + channel) % gin_contexts;
    }
};

__device__ __forceinline__ void putStorePacketWithCompletion(
    const StoreDispatchTransport& transport, int context, int peer, size_t destination, ncclWindow_t source_window,
    size_t source, size_t bytes, size_t signal_offset, uint64_t value) {
    ncclGin net(*transport.comm, context);
    const auto world = ncclTeamWorld(*transport.comm);
    const auto window = transport.windows[0];
    // The proxy queues a VA signal separately from its payload put.
    if (net._ginBackend == NCCL_NET_DEVICE_GIN_GDAKI) {
        net.put(world, peer, window, destination, source_window, source, bytes,
                ncclGin_WeakVASignalAdd{window, signal_offset, value}, ncclGin_None{}, ncclCoopThread{});
    } else {
        net.put(world, peer, window, destination, source_window, source, bytes,
                ncclGin_StrongVASignalAdd{window, signal_offset, value}, ncclGin_None{}, ncclCoopThread{});
    }
}

// Reset before exposing the wave to peers. A failed group must retire or
// quiesce the transport before it can reset or reuse any of these banks.
struct StoreDispatchWave {
    int* expected;    // [ranks], zero before the routing census
    int* sent;        // [ranks], zero before send, allocates slots for peers with multiple packets
    int* completed;   // [ranks], zero before send, gates standalone completion signals
    int* destinations; // [capacity, topk], (rank, slot) pairs for pull-capable LSA
    int* source_info; // [ranks] counts, then [ranks, capacity, topk + 1] return metadata
    int* ready;       // [ranks], zero before receive, released as count + 1
    int* return_rows = nullptr; // [ranks], only for expert-major streaming Return
    int* recv_copied = nullptr; // [ranks], only for rank-major streaming Recv block readiness
};

// Each share is a distinct logical worker, even if one placed group runs
// several. Every thread in the execution group enters with the same share.
struct StoreDispatchShare {
    int index;
    int count;
};

struct StoreDispatchChannels {
    int per_worker;
    int warps_per_channel;
    int first;
    int end;
};

__device__ __forceinline__ int storeDispatchCompletionTag(const StoreDispatchTransport& transport) {
    // Payload arrivals alone must never reach the published target.
    return max(FINISHED_SUM_TAG, transport.capacity + 1);
}

struct StoreDispatchInput {
    const void* experts;
    const void* weights;
    const uint8_t* tokens;
    const uint8_t* scales;
    const uint64_t* expert_mask; // global experts, or null
    int token_count;
    bool round_scale;
};

enum class StoreDispatchStatus : int {
    Success = 0,
    Pending,
    Timeout,
    InvalidRoute,
    InvalidCount,
    UnmappedPeer,
    UnsupportedTransport,
    RowCapacity,
    GroupFailed,
    DeviceFailure,
};

__device__ __forceinline__ bool storeDispatchGroupFailed(const StoreDispatchTransport& transport) {
    cuda::atomic_ref<int, cuda::thread_scope_device> error(*transport.group_error);
    return error.load(cuda::memory_order_acquire) != 0;
}

// Keep the local readiness word as the sole acquire on short waits.
// Check the deadline on every miss and the sticky error on longer waits.
__device__ __forceinline__ bool storeChannelWaitFailed(
    const StoreDispatchTransport& transport, uint64_t start, unsigned& misses) {
    constexpr unsigned kErrorPollInterval = 1024;
    return clock64() - start >= transport.timeout_cycles ||
        (++misses % kErrorPollInterval == 0 && storeDispatchGroupFailed(transport));
}

__device__ __forceinline__ StoreDispatchStatus storeDispatchFail(
    const StoreDispatchTransport& transport, StoreDispatchStatus status) {
    cuda::atomic_ref<int, cuda::thread_scope_device> error(*transport.group_error);
    if (status == StoreDispatchStatus::DeviceFailure) {
        error.store(kStoreDeviceError, cuda::memory_order_release);
        if (transport.host_error != nullptr) {
            st_release_sys_global(transport.host_error, kStoreDeviceError);
        }
    } else {
        int healthy = 0;
        if (error.compare_exchange_strong(healthy, kStoreGroupError, cuda::memory_order_release,
                                          cuda::memory_order_relaxed) && transport.host_error != nullptr) {
            cuda::atomic_ref<int, cuda::thread_scope_system> host(*transport.host_error);
            host.compare_exchange_strong(healthy, kStoreGroupError, cuda::memory_order_release,
                                         cuda::memory_order_relaxed);
        }
    }
    return status;
}

__device__ __forceinline__ size_t storeSourceSlot(const StoreDispatchTransport& transport, int source, int dest) {
    if (transport.attention_ranks == 0) {
        return nccl_ep::ll::dispatchSourceRankSlot<false>(source, dest, transport.ranks, 0);
    }
    return nccl_ep::ll::dispatchSourceRankSlot<true>(source, dest, transport.ranks, transport.attention_ranks);
}

template <typename Index, typename Weight, ncclEpLayout_t kLayout, int kTopK>
__device__ __forceinline__ StoreDispatchStatus routeStoreToken(
    const StoreDispatchTransport& transport, const StoreDispatchInput& input, int token, int lane,
    int64_t& expert, float& weight, int& peer, unsigned& matches, bool match_peers) {
    const size_t topk_offset = static_cast<size_t>(token) * kTopK + lane;
    if (lane < kTopK) {
        expert = ld_volatile_global(static_cast<const Index*>(input.experts) + topk_offset);
        if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            weight = static_cast<float>(static_cast<const Weight*>(input.weights)[topk_offset]);
        }
    }
    const int expert_count = (transport.ranks - transport.attention_ranks) * transport.local_experts;
    if (__any_sync(kStoreWarpMask, expert >= expert_count)) {
        return StoreDispatchStatus::InvalidRoute;
    }
    const bool enabled = expert >= 0 && (input.expert_mask == nullptr ||
        ((input.expert_mask[expert / 64] >> (expert % 64)) & 1u) != 0);
    if (!enabled) {
        expert = kStoreNoExpert;
    }
    // Hierarchical channel Return signals every stripe, including empty
    // stripes. It needs the masked header but no per-peer routing census.
    if (match_peers) {
        if (enabled) {
            peer = static_cast<int>(expert) / transport.local_experts + transport.attention_ranks;
        }
        matches = __match_any_sync(kStoreWarpMask, peer);
    }
    return StoreDispatchStatus::Success;
}

template <typename Index, typename Weight, ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, int kTopK,
          bool kNvlinkOnly>
__device__ __forceinline__ StoreDispatchStatus stageStoreToken(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, int token, int lane) {
    int64_t expert = -1;
    float weight = 0;
    int peer = -1;
    unsigned matches = 0;
    const auto status = routeStoreToken<Index, Weight, kLayout, kTopK>(
        transport, input, token, lane, expert, weight, peer, matches, true);
    if (status != StoreDispatchStatus::Success) {
        return status;
    }
    const size_t topk_offset = static_cast<size_t>(token) * kTopK + lane;
    const bool sends = peer >= 0 && lane == __ffs(matches) - 1 &&
                       !nccl_ep::ll::isRankMasked(transport.rank_mask, peer);
    if (lane < kTopK) {
        wave.destinations[topk_offset] = sends ? peer : -1;
    }
    if (sends) {
        if (input.token_count == 1) {
            // One token and one elected lane per peer give this count a sole writer.
            wave.expected[peer] = 1;
        } else {
            atomicAdd(wave.expected + peer, 1);
        }
        if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
            if (wave.return_rows != nullptr) {
                const int rows = __popc(matches);
                if (input.token_count == 1) {
                    wave.return_rows[peer] = rows;
                } else {
                    atomicAdd(wave.return_rows + peer, rows);
                }
            }
        }
    }
    if (!__any_sync(kStoreWarpMask, sends)) {
        return StoreDispatchStatus::Success;
    }

    const auto staging_stride = wire.stagingStride(!kNvlinkOnly && transport.gin_contexts > 0);
    auto* header = transport.staging + static_cast<size_t>(token) * staging_stride;
    writeStoreHeader<kLayout, kTopK>(header, token, lane, static_cast<uint16_t>(expert), weight);
    if (!kNvlinkOnly && __any_sync(kStoreWarpMask, sends && !transport.uses_nvlink(peer))) {
        if (transport.gin_contexts <= 0) {
            return StoreDispatchStatus::UnsupportedTransport;
        }
        const uint8_t* scales = nullptr;
        if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
            scales = input.scales + static_cast<size_t>(token) * wire.scale_bytes;
        }
        const auto* data = input.tokens + static_cast<size_t>(token) * wire.input_bytes;
        auto* payload = header + wire.header_bytes;
        storeDispatchPayload<kRecipe>(wire, data, scales, payload, payload + wire.data_bytes, lane, input.round_scale);
    }
    return StoreDispatchStatus::Success;
}

template <typename Index, typename Weight, ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, int kTopK,
          bool kNvlinkOnly, typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus stageStoreDispatchShare(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, Execution execution) {
    if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (transport.rank >= transport.sources() || nccl_ep::ll::isRankMasked<true>(transport.rank_mask, transport.rank)) {
        return StoreDispatchStatus::Success;
    }
    const int thread = execution.thread();
    const int lane = thread % kWarpSize;
    const size_t warps = execution.threads() / kWarpSize;
    for (size_t token = static_cast<size_t>(share.index) * warps + thread / kWarpSize;
         token < static_cast<size_t>(input.token_count); token += static_cast<size_t>(share.count) * warps) {
        const auto status = stageStoreToken<Index, Weight, kLayout, kRecipe, kTopK, kNvlinkOnly>(
            transport, wave, wire, input, static_cast<int>(token), lane);
        if (status != StoreDispatchStatus::Success) {
            if (lane == 0) {
                storeDispatchFail(transport, status);
            }
            return status;
        }
    }
    return StoreDispatchStatus::Success;
}

// One caller per destination: either the last packet writer or the worker
// assigned that destination by the empty-count pass.
template <bool kNvlinkOnly>
__device__ __forceinline__ StoreDispatchStatus publishStoreCount(
    const StoreDispatchTransport& transport, int peer, int count) {
    if (storeDispatchGroupFailed(transport)) {
        return StoreDispatchStatus::GroupFailed;
    }
    const size_t offset = transport.count_offset + static_cast<size_t>(transport.rank) * sizeof(int);
    if (kNvlinkOnly || transport.uses_nvlink(peer)) {
        const auto address = nccl_ep::ll::ncclGetP2pPtr(
            reinterpret_cast<uint64_t>(transport.count + transport.rank), offset, transport.rank, peer,
            transport.windows, transport.comm);
        if (address == 0) {
            return storeDispatchFail(transport, StoreDispatchStatus::UnmappedPeer);
        }
        st_release_sys_global(reinterpret_cast<int*>(address), count + 1);
    } else {
        if (transport.gin_contexts <= 0) {
            return storeDispatchFail(transport, StoreDispatchStatus::UnsupportedTransport);
        }
        // A context with multiple packets needs a strong signal after all
        // submissions. Single-packet contexts signal on their packet itself.
        const int signals = transport.fabric_signals(count);
        for (int channel = 0; channel < signals; ++channel) {
            if (count > 0 && transport.fabric_single_packet(count, channel)) {
                break;
            }
            ncclGin net(*transport.comm, transport.fabric_context(peer, channel));
            net.signal(ncclTeamWorld(*transport.comm), peer,
                       ncclGin_StrongVASignalAdd{
                           transport.windows[0],
                           transport.fabric_signal_offset(transport.signals_offset, transport.rank, channel),
                           transport.fabric_signal_value(count, channel)});
        }
    }
    return StoreDispatchStatus::Success;
}

// The window binding is warp-uniform. Keep peer address lookup off the
// fallback path, and do it once for a direct destination.
__device__ __forceinline__ uint8_t* resolveStoreOutput(
    uint8_t* staging, ncclWindow_t window, size_t offset, size_t row, size_t row_bytes, int peer, int lane) {
    if (window == ncclWindow_t{}) {
        return staging;
    }
    unsigned long long address = 0;
    if (lane == 0) {
        address = reinterpret_cast<unsigned long long>(
            nccl_ep::ll::resolveLsaRecvPointer(staging, window, offset, row, row_bytes, peer));
    }
    return reinterpret_cast<uint8_t*>(__shfl_sync(kStoreWarpMask, address, 0));
}

template <ncclEpDispQuant_t kRecipe, typename WriteHeader>
__device__ __forceinline__ StoreDispatchStatus sendStoreNvlinkPacket(
    const StoreDispatchTransport& transport, const StoreDispatchWire& wire, const StoreDispatchInput& input,
    int token, int peer, int slot, int lane, WriteHeader write_header) {
    const size_t region = storeSourceSlot(transport, transport.rank, peer) * wire.source_region_bytes;
    uint64_t address = 0;
    if (lane == 0) {
        address = nccl_ep::ll::ncclGetP2pPtr(reinterpret_cast<uint64_t>(transport.receive + region),
                                            transport.receive_offset + region, transport.rank, peer,
                                            transport.windows, transport.comm);
    }
    address = __shfl_sync(kStoreWarpMask, static_cast<unsigned long long>(address), 0);
    if (address == 0) {
        return StoreDispatchStatus::UnmappedPeer;
    }
    auto* base = reinterpret_cast<uint8_t*>(address);
    write_header(wire.header(base, slot, true));
    const uint8_t* scales = nullptr;
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
        scales = input.scales + static_cast<size_t>(token) * wire.scale_bytes;
    }
    auto* payload = wire.payload(base, slot, true);
    const size_t row = nccl_ep::ll::getLsaRecvSlot(transport.rank, transport.capacity, slot);
    const auto& direct = transport.direct_output;
    auto* dst_data = resolveStoreOutput(payload, direct.data_window, direct.data_offset, row, wire.data_bytes,
                                        peer, lane);
    auto* dst_scales = payload + wire.data_bytes;
    if constexpr (kRecipe != NCCL_EP_DISP_QUANT_NONE) {
        dst_scales = resolveStoreOutput(dst_scales, direct.scales_window, direct.scales_offset, row,
                                        wire.scale_bytes, peer, lane);
    }
    if (dst_data == nullptr || dst_scales == nullptr) {
        return StoreDispatchStatus::UnmappedPeer;
    }
    const auto* data = input.tokens + static_cast<size_t>(token) * wire.input_bytes;
    storeDispatchPayload<kRecipe>(wire, data, scales, dst_data, dst_scales, lane, input.round_scale);
    return StoreDispatchStatus::Success;
}

// All lanes send one packet. Peers with work still outstanding use a last-writer gate.
template <ncclEpDispQuant_t kRecipe, bool kNvlinkOnly>
__device__ __forceinline__ StoreDispatchStatus sendStorePacket(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, int token, int peer, int lane) {
    const int expected = wave.expected[peer];
    if (expected <= 0 || expected > transport.capacity) {
        return StoreDispatchStatus::InvalidCount;
    }
    int slot = 0;
    if (expected > 1) {
        if (lane == 0) {
            slot = atomicAdd(wave.sent + peer, 1);
        }
        slot = __shfl_sync(kStoreWarpMask, slot, 0);
        if (slot < 0 || slot >= expected) {
            return StoreDispatchStatus::InvalidCount;
        }
    }
    const size_t stage = static_cast<size_t>(token) * wire.stagingStride(!kNvlinkOnly && transport.gin_contexts > 0);
    const bool nvlink = kNvlinkOnly || transport.uses_nvlink(peer);
    if (nvlink) {
        const auto status = sendStoreNvlinkPacket<kRecipe>(
            transport, wire, input, token, peer, slot, lane, [&](uint8_t* address) {
                auto* header = reinterpret_cast<uint4*>(address);
                const auto* staged_header = reinterpret_cast<const uint4*>(transport.staging + stage);
                if (lane < wire.header_bytes / sizeof(uint4)) {
                    header[lane] = ld_volatile_global(staged_header + lane);
                }
            });
        if (status != StoreDispatchStatus::Success) {
            return status;
        }
        if (peer != transport.rank) {
            __threadfence_system();
        }
    } else {
        if (transport.gin_contexts <= 0) {
            return StoreDispatchStatus::UnsupportedTransport;
        }
        const int channels = transport.fabric_channels();
        const bool one_packet_per_channel = expected <= channels;
        if (lane == 0) {
            const int channel = one_packet_per_channel ? slot : slot % channels;
            const int context = transport.fabric_context(peer, channel);
            const size_t region = storeSourceSlot(transport, transport.rank, peer) * wire.source_region_bytes;
            const size_t dst = transport.receive_offset + region + slot * wire.packet_bytes;
            const size_t src = transport.staging_offset + stage;
            if (transport.fabric_single_packet(expected, channel)) {
                putStorePacketWithCompletion(
                    transport, context, peer, dst, transport.windows[0], src, wire.packet_bytes,
                    transport.fabric_signal_offset(transport.signals_offset, transport.rank, channel),
                    transport.fabric_signal_value(expected, channel));
            } else {
                nccl_ep::ll::ginPut(transport.comm, context, peer, transport.windows[0], dst, src, wire.packet_bytes,
                                   ncclGin_None{});
            }
        }
        if (one_packet_per_channel) {
            return StoreDispatchStatus::Success;
        }
    }
    __syncwarp();
    auto status = StoreDispatchStatus::Success;
    if (lane == 0) {
        compiler_fence();
        if (expected == 1) {
            status = publishStoreCount<kNvlinkOnly>(transport, peer, expected);
        } else if (atomic_add_release_sys_global(wave.completed + peer, 1) == expected - 1) {
            // Acquire all packet writers through the release sequence.
            ld_acquire_sys_global(wave.completed + peer);
            compiler_fence();
            status = publishStoreCount<kNvlinkOnly>(transport, peer, expected);
        }
    }
    return static_cast<StoreDispatchStatus>(__shfl_sync(kStoreWarpMask, static_cast<int>(status), 0));
}

// NVLink can allocate each row as it is sent. The last worker publishes the
// resulting per-peer counts after all senders have fenced their writes.
template <typename Index, typename Weight, ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, int kTopK,
          typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus sendStoreNvlinkShare(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, Execution execution) {
    if (transport.rank >= transport.sources() || nccl_ep::ll::isRankMasked<true>(transport.rank_mask, transport.rank)) {
        return StoreDispatchStatus::Success;
    }
    const int thread = execution.thread();
    const int lane = thread % kWarpSize;
    const size_t warps = execution.threads() / kWarpSize;
    for (size_t token = static_cast<size_t>(share.index) * warps + thread / kWarpSize;
         token < static_cast<size_t>(input.token_count); token += static_cast<size_t>(share.count) * warps) {
        int64_t expert = -1;
        float weight = 0;
        int peer = -1;
        unsigned matches = 0;
        const auto route_status = routeStoreToken<Index, Weight, kLayout, kTopK>(
            transport, input, token, lane, expert, weight, peer, matches, true);
        if (route_status != StoreDispatchStatus::Success) {
            return route_status;
        }
        const bool sends = peer >= 0 && lane == __ffs(matches) - 1 &&
                           !nccl_ep::ll::isRankMasked(transport.rank_mask, peer);
        int slot = 0;
        if (sends) {
            if (input.token_count == 1) {
                wave.expected[peer] = 1;
            } else {
                slot = atomicAdd(wave.expected + peer, 1);
            }
            if constexpr (kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR) {
                if (wave.return_rows != nullptr) {
                    atomicAdd(wave.return_rows + peer, __popc(matches));
                }
            }
        }
        unsigned pending = __ballot_sync(kStoreWarpMask, sends);
        bool wrote_peer = false;
        while (pending != 0) {
            const int sender = __ffs(pending) - 1;
            const int destination = __shfl_sync(kStoreWarpMask, peer, sender);
            const int packet = __shfl_sync(kStoreWarpMask, slot, sender);
            auto status = StoreDispatchStatus::InvalidCount;
            if (packet >= 0 && packet < transport.capacity) {
                status = sendStoreNvlinkPacket<kRecipe>(
                    transport, wire, input, token, destination, packet, lane, [&](uint8_t* header) {
                        writeStoreHeader<kLayout, kTopK>(header, token, lane, static_cast<uint16_t>(expert), weight);
                    });
            }
            if (status != StoreDispatchStatus::Success) {
                return status;
            }
            wrote_peer |= destination != transport.rank;
            pending &= pending - 1;
        }
        if (wrote_peer) {
            __threadfence_system();
        }
    }
    return StoreDispatchStatus::Success;
}

// All staging shares must be complete and visible before any send share enters.
// The rank mask is fixed until the wave finishes or the group is poisoned.
template <ncclEpDispQuant_t kRecipe, int kTopK, bool kNvlinkOnly, typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus sendStoreDispatchShare(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, Execution execution) {
    if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (transport.rank >= transport.sources() || nccl_ep::ll::isRankMasked<true>(transport.rank_mask, transport.rank)) {
        return StoreDispatchStatus::Success;
    }
    const int thread = execution.thread();
    const int threads = execution.threads();
    const size_t first = static_cast<size_t>(share.index) * threads + thread;
    const size_t all_threads = static_cast<size_t>(share.count) * threads;
    auto empty_status = StoreDispatchStatus::Success;
    // An empty destination has no last packet to publish its count.
    for (size_t peer = transport.attention_ranks + first; peer < static_cast<size_t>(transport.ranks);
         peer += all_threads) {
        if (wave.expected[peer] == 0 && !nccl_ep::ll::isRankMasked(transport.rank_mask, peer)) {
            empty_status = publishStoreCount<kNvlinkOnly>(transport, static_cast<int>(peer), 0);
            if (empty_status != StoreDispatchStatus::Success) {
                break;
            }
        }
    }
    const unsigned failures = __ballot_sync(kStoreWarpMask, empty_status != StoreDispatchStatus::Success);
    if (failures != 0) {
        return static_cast<StoreDispatchStatus>(
            __shfl_sync(kStoreWarpMask, static_cast<int>(empty_status), __ffs(failures) - 1));
    }
    const int lane = thread % kWarpSize;
    const size_t routes = static_cast<size_t>(input.token_count) * kTopK;
    for (size_t route = first / kWarpSize; route < routes; route += all_threads / kWarpSize) {
        const int peer = wave.destinations[route];
        if (peer < 0) {
            continue;
        }
        if (__shfl_sync(kStoreWarpMask, static_cast<int>(storeDispatchGroupFailed(transport)), 0)) {
            return StoreDispatchStatus::GroupFailed;
        }
        const auto status = sendStorePacket<kRecipe, kNvlinkOnly>(
            transport, wave, wire, input, static_cast<int>(route / kTopK), peer, lane);
        if (status != StoreDispatchStatus::Success) {
            if (lane == 0) {
                storeDispatchFail(transport, status);
            }
            return status;
        }
    }
    return StoreDispatchStatus::Success;
}

// Match dispatchSendTokenLsa. Forwarding warps quantize a single shared
// row, including its inverse scales, before the routing-header handoff.
template <int kWidth>
__device__ __forceinline__ void quantizeLsaSimtRow(
    const StoreDispatchInput& input, int token, int thread, int threads, uint8_t* scratch) {
    namespace quant = nccl_ep::ll::ds_fp8;
    constexpr int kVectors = kWidth / kBf16PerInt4;
    const auto* src = reinterpret_cast<const int4*>(input.tokens) + static_cast<size_t>(token) * kVectors;
    auto* values = reinterpret_cast<int2*>(scratch);
    auto* scales = reinterpret_cast<float*>(scratch + kWidth);
#pragma unroll
    for (int i = thread; i < kVectors; i += threads) {
        float scale;
        values[i] = nccl_ep::ll::quantizeDsFp8Vector(src[i], input.round_scale, scale);
        if (i % quant::kLanesPerScale == 0) {
            scales[i / quant::kLanesPerScale] = scale;
        }
    }
}

template <bool kLsa, int kWidth, ncclDataType_t kType, int kTopK, ncclEpDispQuant_t kRecipe>
__device__ __forceinline__ StoreDispatchStatus sendStoreDispatchChannelRow(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, const uint8_t* header, int token, int peer, int lane, const uint8_t* quantized, int& slot) {
    slot = lane == 0 ? atomicAdd(wave.sent + peer, 1) : 0;
    slot = __shfl_sync(kStoreWarpMask, slot, 0);
    if (slot < 0 || slot >= transport.capacity) {
        return StoreDispatchStatus::InvalidCount;
    }
    const size_t offset = storeSourceSlot(transport, transport.rank, peer) * wire.source_region_bytes;
    const auto address = nccl_ep::ll::ncclGetP2pPtr(reinterpret_cast<uint64_t>(transport.receive + offset),
        transport.receive_offset + offset, transport.rank, peer, transport.windows, transport.comm);
    if (address == 0) {
        return StoreDispatchStatus::UnmappedPeer;
    }
    auto* base = reinterpret_cast<uint8_t*>(address);
    auto* dst_header = reinterpret_cast<int4*>(wire.header(base, slot, true));
    auto* payload = wire.payload(base, slot, true);
    auto* scales = payload + wire.data_bytes;
    if constexpr (kLsa) {
        const auto& direct = transport.direct_output;
        const size_t row = nccl_ep::ll::getLsaRecvSlot(transport.rank, transport.capacity, slot);
        payload = resolveStoreOutput(payload, direct.data_window, direct.data_offset, row, wire.data_bytes, peer, lane);
        if constexpr (kRecipe != NCCL_EP_DISP_QUANT_NONE) {
            scales = resolveStoreOutput(scales, direct.scales_window, direct.scales_offset, row,
                                        wire.scale_bytes, peer, lane);
        }
        if (payload == nullptr || scales == nullptr) {
            return StoreDispatchStatus::UnmappedPeer;
        }
    }
    auto* dst_data = reinterpret_cast<int4*>(payload);
    const auto* src_header = reinterpret_cast<const int4*>(header);
    constexpr int kHeaderVectors = nccl_ep::ll::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(kTopK) / sizeof(int4);
    constexpr int kPayloadVectors = static_cast<size_t>(kWidth) * size_u8<kType>() / sizeof(int4);
    const auto* src_data = reinterpret_cast<const int4*>(input.tokens) + static_cast<size_t>(token) * kPayloadVectors;
    for (int i = lane; i < kHeaderVectors; i += kWarpSize) {
        st_na_global(dst_header + i, src_header[i]);
    }
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        if (quantized == nullptr) {
            storeDispatchPayload<kRecipe>(wire, reinterpret_cast<const uint8_t*>(src_data), nullptr,
                                          payload, scales, lane, input.round_scale);
        } else {
            const auto* src = reinterpret_cast<const int4*>(quantized);
            for (int i = lane; i < static_cast<int>(kWidth / sizeof(int4)); i += kWarpSize) {
                dst_data[i] = src[i];
            }
            const auto* src_scales = reinterpret_cast<const float*>(quantized + kWidth);
            for (int i = lane; i < kWidth / kDsFp8E3M4ElementsPerScale; i += kWarpSize) {
                reinterpret_cast<float*>(scales)[i] = src_scales[i];
            }
        }
        return StoreDispatchStatus::Success;
    }
    // Load a group of vectors before issuing any peer stores. A fused
    // producer may have written the input earlier in this kernel.
    constexpr int kUnroll = kLsa ? 8 : 7;
    constexpr int kStep = kUnroll * kWarpSize;
    const auto load = [](const int4* ptr) { return *ptr; };
    const auto store = [](int4* ptr, int4 value) { *ptr = value; };
#pragma unroll
    for (int first = 0; first < kPayloadVectors; first += kStep) {
        const int vectors = min(kStep, kPayloadVectors - first);
        UNROLLED_WARP_COPY(kUnroll, lane, vectors, dst_data + first, src_data + first, load, store);
    }
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
        const auto* src = reinterpret_cast<const int4*>(input.scales + static_cast<size_t>(token) * wire.scale_bytes);
        for (int i = lane; i < static_cast<int>(wire.scale_bytes / sizeof(int4)); i += kWarpSize) {
            reinterpret_cast<int4*>(scales)[i] = src[i];
        }
    }
    if constexpr (!kLsa) {
        __syncwarp();
        if (lane == 0) {
            compiler_fence();
            atomic_add_release_global(wave.completed + peer, 1);
        }
    }
    return StoreDispatchStatus::Success;
}

template <typename Index>
__device__ __forceinline__ int storeDispatchChannelExpert(const StoreDispatchInput& input, size_t entry, int experts) {
    const Index id = ld_volatile_global(static_cast<const Index*>(input.experts) + entry);
    if (id >= experts) {
        return experts;
    }
    if (id < 0 || (input.expert_mask != nullptr && !test_bit(input.expert_mask, static_cast<int>(id)))) {
        return -1;
    }
    return static_cast<int>(id);
}

template <bool kLsa, typename Index, typename Weight, int kWidth, ncclDataType_t kType, int kTopK,
          ncclEpDispQuant_t kRecipe = NCCL_EP_DISP_QUANT_NONE, typename Execution>
__device__ __forceinline__ StoreDispatchStatus sendStoreDispatchChannelRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, int send_warps, bool separate_control, Execution execution,
    uint8_t* quantized = nullptr, int* destinations = nullptr) {
    using Header = nccl_ep::ll::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>;
    const int warp = execution.thread() / kWarpSize;
    const int lane = execution.thread() % kWarpSize;
    const int experts = transport.ranks * transport.local_experts;
    auto result = StoreDispatchStatus::Success;
    for (int64_t token = share.index; token < input.token_count; token += share.count) {
        auto* staging = transport.staging + token * wire.header_bytes;
        auto* header = reinterpret_cast<Header*>(staging);
        int first_expert = -1;
        for (int route = warp; route < kTopK; route += send_warps) {
            const auto entry = static_cast<size_t>(token) * kTopK + route;
            int expert = storeDispatchChannelExpert<Index>(input, entry, experts);
            if (expert == experts) {
                if (lane == 0) {
                    result = storeDispatchFail(transport, StoreDispatchStatus::InvalidRoute);
                }
                expert = -1;
            }
            if (route == warp) {
                first_expert = expert;
            }
            if (lane == 0) {
                if (route == 0) {
                    header->token_id = static_cast<int>(token);
                }
                header->rtr[route].expert_id = static_cast<uint16_t>(expert);
                if (!kLsa || !wire.rank_header) {
                    header->rtr[route].topk_weight = static_cast<const Weight*>(input.weights)[entry];
                }
            }
        }
        if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
            if (quantized != nullptr) {
                quantizeLsaSimtRow<kWidth>(input, static_cast<int>(token), execution.thread(),
                                           send_warps * kWarpSize, quantized);
            }
        }
        const auto sync_senders = [&] {
            if (separate_control) {
                execution.subgroup_sync(1, send_warps * kWarpSize);
            } else {
                execution.sync();
            }
        };
        sync_senders();
        for (int route = warp; route < kTopK; route += send_warps) {
            // Host assigns one route per warp. Smaller groups also service later routes.
            const int expert = route == warp ? first_expert : header->rtr[route].expert_id;
            if (expert < 0 || expert == kStoreNoExpert) {
                if (destinations != nullptr) {
                    nccl_ep::ll::recordDstInfoLsa<true>(destinations, token, kTopK, route, lane, false, -1, -1);
                }
                continue;
            }
            const int peer = expert / transport.local_experts;
            int first = kTopK;
            if (lane < kTopK) {
                const int other = header->rtr[lane].expert_id;
                if (other != kStoreNoExpert && other / transport.local_experts == peer) {
                    first = lane;
                }
            }
            if constexpr (kLsa) {
                if (nccl_ep::ll::isRankMasked<true>(transport.rank_mask, peer)) {
                    if (destinations != nullptr) {
                        nccl_ep::ll::recordDstInfoLsa<true>(destinations, token, kTopK, route, lane, false, -1, -1);
                    }
                    continue;
                }
                if (wave.return_rows != nullptr && lane == 0) {
                    atomicAdd(wave.return_rows + peer, 1);
                }
            }
            int slot = -1;
            if (warp_reduce_min(first) == route) {
                const auto status = sendStoreDispatchChannelRow<kLsa, kWidth, kType, kTopK, kRecipe>(
                    transport, wave, wire, input, staging, static_cast<int>(token), peer, lane, quantized, slot);
                if (status != StoreDispatchStatus::Success && lane == 0) {
                    result = storeDispatchFail(transport, status);
                }
            }
            if (destinations != nullptr) {
                nccl_ep::ll::recordDstInfoLsa<true>(destinations, token, kTopK, route, lane, slot >= 0, peer, slot);
            }
        }
        if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
            if (quantized != nullptr) {
                sync_senders(); // All peer copies precede reuse by the next token.
            }
        }
    }
    return result;
}

template <typename Index, typename Weight, int kWidth, ncclDataType_t kType, int kTopK,
          ncclEpDispQuant_t kRecipe = NCCL_EP_DISP_QUANT_NONE, typename Execution, typename ClearIdle>
__device__ __forceinline__ StoreDispatchStatus sendLsaSimt(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, Execution execution, ClearIdle clear_idle,
    uint8_t* quantized = nullptr, int* destinations = nullptr) {
    const int warps = execution.threads() / kWarpSize;
    const int warp = execution.thread() / kWarpSize;
    const bool separate = warps > 1 && execution.subgroup_fits(1, (warps - 1) * kWarpSize);
    if (warp == warps - 1) {
        clear_idle(execution.thread() % kWarpSize);
    }
    if (warp < warps - separate) {
        return sendStoreDispatchChannelRows<true, Index, Weight, kWidth, kType, kTopK, kRecipe>(
            transport, wave, wire, input, share, warps - separate, separate, execution, quantized, destinations);
    }
    return StoreDispatchStatus::Success;
}

[[nodiscard]] __device__ __forceinline__ bool waitStoreTmaStage(
    uint64_t* barrier, int stage, unsigned& phase, const StoreDispatchTransport& transport) {
    const unsigned parity = (phase >> stage) & 1u;
    // Carry the first miss across retries. Separate clock reads can
    // both be emitted inside the loop, reversing the elapsed time.
    uint64_t start = 0;
    bool started = false;
    while (!mbarrier_test_wait_parity(barrier, parity)) {
        const uint64_t now = clock64();
        if (!started) {
            start = now;
            started = true;
        } else if (now - start >= transport.timeout_cycles) {
            storeDispatchFail(transport, StoreDispatchStatus::DeviceFailure);
            return false;
        }
    }
    phase ^= 1u << stage;
    return true;
}

// A TMA stage contains a row, its routing header and the load barrier.
// The rank pointer cache follows the ring, as in dispatchSendTmaControlWarp.
struct LsaDispatchRing {
    uint8_t* base;
    size_t input_bytes;
    size_t forwarded_bytes;
    size_t header_bytes;
    size_t stride;

    __device__ __forceinline__ uint8_t* data(int stage) const {
        return base + stage * stride;
    }

    __device__ __forceinline__ uint8_t* header(int stage) const {
        return data(stage) + input_bytes + forwarded_bytes;
    }

    __device__ __forceinline__ uint64_t* barrier(int stage) const {
        return reinterpret_cast<uint64_t*>(header(stage) + header_bytes);
    }

    template <ncclEpDispQuant_t kRecipe>
    __device__ __forceinline__ void load(int stage, const StoreDispatchInput& input, int token, int lane) const {
        if (lane == 0) {
            tma_load_1d(data(stage), input.tokens + static_cast<size_t>(token) * input_bytes, barrier(stage), input_bytes);
            if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
                tma_load_1d(data(stage) + input_bytes, input.scales + static_cast<size_t>(token) * forwarded_bytes,
                            barrier(stage), forwarded_bytes);
            }
            mbarrier_arrive_and_expect_tx(barrier(stage), input_bytes + forwarded_bytes);
        }
        __syncwarp();
    }
};

template <int kTopK, ncclEpDispQuant_t kRecipe>
__device__ __forceinline__ void storeLsaTmaDestinations(
    const LsaDispatchRing& ring, const StoreDispatchWire& wire, int stage, int lane,
    uint8_t* header, uint8_t* data, uint8_t* scales) {
    const unsigned winners = __ballot_sync(kStoreWarpMask, header != nullptr);
    for (int i = 0; i < kTopK; ++i) {
        if ((winners & (1u << i)) != 0) {
            const auto dst_header = __shfl_sync(kStoreWarpMask, reinterpret_cast<uint64_t>(header), i);
            const auto dst_data = __shfl_sync(kStoreWarpMask, reinterpret_cast<uint64_t>(data), i);
            uint64_t dst_scales = 0;
            if constexpr (kRecipe != NCCL_EP_DISP_QUANT_NONE) {
                dst_scales = __shfl_sync(kStoreWarpMask, reinterpret_cast<uint64_t>(scales), i);
            }
            if (lane == 0) {
                tma_store_1d_no_commit(ring.header(stage), reinterpret_cast<void*>(dst_header), ring.header_bytes);
                tma_store_1d_no_commit(ring.data(stage), reinterpret_cast<void*>(dst_data), wire.data_bytes);
                if constexpr (kRecipe != NCCL_EP_DISP_QUANT_NONE) {
                    tma_store_1d_no_commit(ring.data(stage) + wire.data_bytes,
                                           reinterpret_cast<void*>(dst_scales), wire.scale_bytes);
                }
            }
        }
    }
    // Empty tokens consume a group too, so the ring's reuse distance stays constant.
    if (lane == 0) {
        tma_store_commit_group();
    }
}

// The wait depth is a PTX immediate. Specialize only the wait instruction,
// keeping one copy of the send loop for all prepared ring depths.
template <int kStages>
__device__ __forceinline__ void waitLsaTmaReuse(int stages) {
    if constexpr (kStages > 1) {
        if (stages != kStages) {
            waitLsaTmaReuse<kStages - 1>(stages);
            return;
        }
    }
    tma_store_wait<kStages - 1>();
}

__device__ __forceinline__ void syncLsaTmaQuant(int workers) {
    namespace smem = nccl_ep::ll::dispatch_tma_smem;
    nccl_ep::ll::syncSmGroup<true>(smem::kQuantReadyBarrier, (smem::kControlWarps + workers) * kWarpSize);
}

// dispatchSendTmaQuantWarps with the ring depth selected at preparation.
// Only the worker count changes the register tile shape.
template <int kWidth, int kWorkers = nccl_ep::ll::dispatch_tma_smem::kMinQuantWarps>
__device__ __forceinline__ void quantizeLsaTmaRows(
    const LsaDispatchRing& ring, int rows, int stages, int workers, int warp, int lane, bool round_scale) {
    namespace smem = nccl_ep::ll::dispatch_tma_smem;
    namespace quant = nccl_ep::ll::ds_fp8;
    if constexpr (kWorkers < smem::kMaxQuantWarps) {
        if (workers != kWorkers) {
            quantizeLsaTmaRows<kWidth, kWorkers + 1>(ring, rows, stages, workers, warp, lane, round_scale);
            return;
        }
    }
    constexpr int kTiles = kWidth / quant::kElementsPerWarp;
    constexpr int kIterations = ceil_div(kTiles, kWorkers);
    syncLsaTmaQuant(kWorkers); // The controller initialized every stage barrier.
    unsigned phase = 0;
    int stage = 0;
    for (int i = 0; i < rows; ++i) {
        mbarrier_wait<true, true>(ring.barrier(stage), phase, stage);
        auto* data = ring.data(stage);
        int4 tiles[kIterations];
#pragma unroll
        for (int j = 0; j < kIterations; ++j) {
            const int tile = warp - smem::kControlWarps + j * kWorkers;
            if (tile < kTiles) {
                tiles[j] = reinterpret_cast<const int4*>(data)[tile * kWarpSize + lane];
            }
        }
        // All BF16 reads precede any in-place FP8 write.
        nccl_ep::ll::syncSmGroup<true>(smem::kQuantReadBarrier, kWorkers * kWarpSize);
#pragma unroll
        for (int j = 0; j < kIterations; ++j) {
            const int tile = warp - smem::kControlWarps + j * kWorkers;
            if (tile < kTiles) {
                float scale;
                const int2 value = nccl_ep::ll::quantizeDsFp8Vector(tiles[j], round_scale, scale);
                if (lane % quant::kLanesPerScale == 0) {
                    reinterpret_cast<float*>(data + kWidth)[tile * quant::kScalesPerWarp +
                                                           lane / quant::kLanesPerScale] = scale;
                }
                reinterpret_cast<int2*>(data)[tile * kWarpSize + lane] = value;
            }
        }
        tma_store_fence<true>();
        syncLsaTmaQuant(kWorkers);
        stage = stage + 1 == stages ? 0 : stage + 1;
    }
}

template <typename Index, typename Weight, int kTopK, ncclEpDispQuant_t kRecipe>
__device__ __forceinline__ StoreDispatchStatus forwardLsaTmaRow(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, const LsaDispatchRing& ring, const uint64_t* peers,
    int token, int& stage, int lane, unsigned& phase, int stages, int quant_warps, int next, int* destinations) {
    const size_t entry = static_cast<size_t>(token) * kTopK + lane;
    const int experts = transport.local_experts * transport.ranks;
    int expert = lane < kTopK ? storeDispatchChannelExpert<Index>(input, entry, experts) : -1;
    auto status = StoreDispatchStatus::Success;
    if (expert == experts) {
        status = storeDispatchFail(transport, StoreDispatchStatus::InvalidRoute);
        expert = -1;
    }
    auto* header = reinterpret_cast<nccl_ep::ll::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(ring.header(stage));
    if (lane == 0) {
        header->token_id = token;
    }
    if (lane < kTopK) {
        header->rtr[lane].expert_id = static_cast<uint16_t>(expert);
        if (!wire.rank_header) {
            header->rtr[lane].topk_weight = static_cast<const Weight*>(input.weights)[entry];
        }
    }
    __syncwarp();
    tma_store_fence();
    uint8_t* dst_header = nullptr;
    uint8_t* dst_data = nullptr;
    uint8_t* dst_scales = nullptr;
    const int first = nccl_ep::ll::warpFirstTopKOccurence(expert, transport.local_experts, lane);
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        if (stages > 1 && next >= 0) {
            // The current token has not committed yet. Only N-2 older groups
            // may still read shared memory when the next stage is reloaded.
            if (lane == 0) {
                waitLsaTmaReuse<nccl_ep::ll::dispatch_tma_smem::kMaxStages - 1>(stages - 1);
            }
            __syncwarp();
            ring.load<kRecipe>(stage + 1 == stages ? 0 : stage + 1, input, next, lane);
        }
    }
    const int peer = expert >= 0 ? expert / transport.local_experts : -1;
    // Each top-k lane can target a different peer. Only valid lanes read the mask.
    const bool active = peer >= 0 && !nccl_ep::ll::isRankMasked(transport.rank_mask, peer);
    if (active && wave.return_rows != nullptr) {
        atomicAdd(wave.return_rows + peer, 1);
    }
    int slot = -1;
    if (first >= 0 && active) {
        slot = atomicAdd(wave.sent + peer, 1);
        auto* base = reinterpret_cast<uint8_t*>(peers[peer]);
        if (base == nullptr || static_cast<unsigned>(slot) >= static_cast<unsigned>(transport.capacity)) {
            status = storeDispatchFail(transport, base == nullptr ? StoreDispatchStatus::UnmappedPeer :
                                                                  StoreDispatchStatus::InvalidCount);
        } else {
            dst_header = wire.header(base, slot, true);
            const auto& direct = transport.direct_output;
            const size_t row = nccl_ep::ll::getLsaRecvSlot(transport.rank, transport.capacity, slot);
            auto* payload = wire.payload(base, slot, true);
            dst_data = nccl_ep::ll::resolveLsaRecvPointer(
                payload, direct.data_window, direct.data_offset, row, wire.data_bytes, peer);
            if constexpr (kRecipe != NCCL_EP_DISP_QUANT_NONE) {
                dst_scales = nccl_ep::ll::resolveLsaRecvPointer(
                    payload + wire.data_bytes, direct.scales_window, direct.scales_offset, row, wire.scale_bytes, peer);
            }
            if (dst_data == nullptr || (kRecipe != NCCL_EP_DISP_QUANT_NONE && dst_scales == nullptr)) {
                status = storeDispatchFail(transport, StoreDispatchStatus::UnmappedPeer);
                dst_header = nullptr;
            }
        }
    }
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        syncLsaTmaQuant(quant_warps);
    } else {
        auto* barrier = ring.barrier(stage);
        if (!waitStoreTmaStage(barrier, stage, phase, transport)) {
            // A timed-out load still owns its stage until the engine drains.
            mbarrier_wait<true>(barrier, phase, stage);
            status = StoreDispatchStatus::DeviceFailure;
        }
    }
    storeLsaTmaDestinations<kTopK, kRecipe>(ring, wire, stage, lane, dst_header, dst_data, dst_scales);
    // As in dispatchSendPhaseLsaTma, issue the next load before
    // recording the current row's pull destination.
    if (next >= 0) {
        stage = stage + 1 == stages ? 0 : stage + 1;
        if (kRecipe != NCCL_EP_DISP_QUANT_DS_FP8E3M4 || stages == 1) {
            if (lane == 0) {
                waitLsaTmaReuse<nccl_ep::ll::dispatch_tma_smem::kMaxStages>(stages);
            }
            __syncwarp();
            ring.load<kRecipe>(stage, input, next, lane);
        }
    }
    if (destinations != nullptr) {
        nccl_ep::ll::recordDstInfoLsa<true>(destinations, token, kTopK, lane, 0, dst_header != nullptr, peer, slot);
    }
    return status;
}

template <typename Index, typename Weight, int kTopK, int kWidth, ncclEpDispQuant_t kRecipe>
__device__ __forceinline__ StoreDispatchStatus sendLsaTmaRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, int stages, uint8_t* scratch, int thread,
    int quant_warps, int* destinations) {
    if (share.index >= input.token_count) {
        return StoreDispatchStatus::Success;
    }
    namespace smem = nccl_ep::ll::dispatch_tma_smem;
    constexpr bool kQuant = kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4;
    const int rows = ceil_div(input.token_count - share.index, share.count);
    const int lane = thread % kWarpSize;
    const size_t fwd = kRecipe == NCCL_EP_DISP_QUANT_FWD ? wire.scale_bytes : 0;
    const LsaDispatchRing ring{scratch, wire.input_bytes, fwd, wire.header_bytes,
        static_cast<size_t>(smem::per_stage_bytes(wire.input_bytes + fwd, wire.header_bytes))};
    if constexpr (kQuant) {
        if (thread >= kWarpSize) {
            quantizeLsaTmaRows<kWidth>(ring, rows, stages, quant_warps, thread / kWarpSize, lane, input.round_scale);
            return StoreDispatchStatus::Success;
        }
    }
    auto* peers = reinterpret_cast<uint64_t*>(ring.data(stages));
    for (int peer = lane; peer < transport.ranks; peer += kWarpSize) {
        const size_t offset = storeSourceSlot(transport, transport.rank, peer) * wire.source_region_bytes;
        peers[peer] = nccl_ep::ll::ncclGetP2pPtr(reinterpret_cast<uint64_t>(transport.receive + offset),
            transport.receive_offset + offset, transport.rank, peer, transport.windows, transport.comm);
    }
    if (lane < stages) {
        mbarrier_init(ring.barrier(lane), 1);
        fence_barrier_init();
    }
    __syncwarp();
    fence_proxy_async_global();
    if constexpr (kQuant) {
        syncLsaTmaQuant(quant_warps);
    }
    ring.load<kRecipe>(0, input, share.index, lane);
    unsigned phase = 0;
    int stage = 0;
    auto result = StoreDispatchStatus::Success;
    for (int i = 0; i < rows; ++i) {
        const int token = share.index + i * share.count;
        const int next = i + 1 < rows ? token + share.count : -1;
        const auto sent = forwardLsaTmaRow<Index, Weight, kTopK, kRecipe>(
            transport, wave, wire, input, ring, peers, token, stage, lane, phase, stages, quant_warps, next, destinations);
        if (sent != StoreDispatchStatus::Success) {
            result = sent;
        }
    }
    tma_store_wait_complete<0>();
    __syncwarp();
    if (lane < stages) {
        mbarrier_inval(ring.barrier(lane));
        fence_barrier_init();
    }
    __syncwarp();
    return result;
}

template <typename Index, typename Weight, int kTopK, int kWidth,
          ncclEpDispQuant_t kRecipe = NCCL_EP_DISP_QUANT_NONE, typename Execution, typename ClearIdle>
__device__ __forceinline__ StoreDispatchStatus sendLsaTma(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, int stages, Execution execution, ClearIdle clear_idle,
    int quant_warps = 0, int* destinations = nullptr) {
    extern __shared__ __align__(nccl_ep::ll::dispatch_tma_smem::kDynamicSmemAlign) uint8_t dispatchRing[];
    const int thread = execution.thread();
    const int workers = kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4 ? quant_warps : 0;
    const int send_threads = (nccl_ep::ll::dispatch_tma_smem::kControlWarps + workers) * kWarpSize;
    if (thread < send_threads) {
        return sendLsaTmaRows<Index, Weight, kTopK, kWidth, kRecipe>(
            transport, wave, wire, input, share, stages, dispatchRing, thread, workers, destinations);
    }
    clear_idle(thread - send_threads, execution.threads() - send_threads);
    return StoreDispatchStatus::Success;
}

// syncAndSendCounts scoped to Dispatch workers. The last control warp acquires
// the other workers' writes before publishing a single count per destination.
template <typename Execution>
__device__ __forceinline__ StoreDispatchStatus finishLsaDispatch(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, StoreDispatchShare share,
    StoreDispatchStatus status, Execution execution) {
    const int lane = execution.thread() % kWarpSize;
    const bool sent = execution.sync_all(status == StoreDispatchStatus::Success);
    if (!sent) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (execution.thread() >= execution.threads() - kWarpSize) {
        const int done = lane == 0 ? atomic_add_release_global(wave.completed, 1) : 0;
        if (__shfl_sync(kStoreWarpMask, done, 0) + 1 == share.count) {
            memory_fence_acquire_gpu();
            __syncwarp();
            memory_fence_release_sys();
            for (int peer = lane; peer < transport.ranks; peer += kWarpSize) {
                const size_t offset = transport.count_offset + static_cast<size_t>(transport.rank) * sizeof(int);
                const auto address = nccl_ep::ll::ncclGetP2pPtr(
                    reinterpret_cast<uint64_t>(transport.count + transport.rank), offset, transport.rank, peer,
                    transport.windows, transport.comm);
                if (address == 0) {
                    return storeDispatchFail(transport, StoreDispatchStatus::UnmappedPeer);
                }
                st_relaxed_sys_global(reinterpret_cast<int*>(address), -wave.sent[peer] - 1);
                wave.sent[peer] = 0;
            }
            if (lane == 0) {
                *wave.completed = 0;
            }
        }
    }
    return StoreDispatchStatus::Success;
}

template <typename Index, int kTopK>
__device__ __forceinline__ void countStoreDispatchChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchInput& input,
    StoreDispatchChannels channels, int* counts, int lane) {
    if (channels.first == channels.end) {
        return;
    }
    const int local_experts = transport.local_experts;
    const int experts = transport.ranks * local_experts;
    const int tag = storeDispatchCompletionTag(transport);
    const int first_peer = channels.first / local_experts;
    for (int peer = first_peer; peer * local_experts < channels.end; ++peer) {
        const int first = peer * local_experts;
        const bool first_channel = first >= channels.first;
        if (!first_channel && counts == nullptr) {
            continue;
        }
        int count = 0;
        // Unroll the routes within one token without duplicating the volatile loads across tokens.
#pragma unroll 1
        for (int64_t token = lane; token < input.token_count; token += kWarpSize) {
            bool matched = false;
#pragma unroll
            for (int route = 0; route < kTopK; ++route) {
                const int expert = storeDispatchChannelExpert<Index>(
                    input, static_cast<size_t>(token) * kTopK + route, experts);
                matched |= expert >= first && expert < first + local_experts;
            }
            count += matched;
        }
        count = warp_reduce_sum(count);
        if (lane == 0) {
            if (counts != nullptr) {
                counts[peer - first_peer] = count;
            }
            if (first_channel) {
                wave.expected[peer] = count;
                compiler_fence();
                atomic_add_release_global(wave.completed + peer, tag - count);
            }
        }
    }
}

__device__ __forceinline__ StoreDispatchStatus publishStoreDispatchChannel(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, int channel, const int* count) {
    const int peer = channel / transport.local_experts;
    const int local_channel = channel % transport.local_experts;
    const unsigned target = 2u * storeDispatchCompletionTag(transport);
    const uint64_t start = clock64();
    unsigned misses = 0;
    while (static_cast<unsigned>(ld_acquire_global(wave.completed + peer)) != target) {
        if (storeChannelWaitFailed(transport, start, misses)) {
            return storeDispatchGroupFailed(transport) ? StoreDispatchStatus::GroupFailed :
                storeDispatchFail(transport, StoreDispatchStatus::Timeout);
        }
    }
    const size_t word = static_cast<size_t>(local_channel) * transport.ranks + transport.rank;
    const auto address = nccl_ep::ll::ncclGetP2pPtr(reinterpret_cast<uint64_t>(transport.count + word),
        transport.count_offset + word * sizeof(int), transport.rank, peer, transport.windows, transport.comm);
    if (address == 0) {
        return storeDispatchFail(transport, StoreDispatchStatus::UnmappedPeer);
    }
    compiler_fence();
    const int rows = count == nullptr ? wave.expected[peer] : *count;
    st_release_sys_global(reinterpret_cast<int*>(address), -rows - 1);
    return StoreDispatchStatus::Success;
}

template <typename Index, typename Weight, int kWidth, ncclDataType_t kType, int kTopK,
          typename Execution, typename ClearIdle>
__device__ __forceinline__ StoreDispatchStatus sendStoreDispatchChannels(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, StoreDispatchChannels channels, Execution execution,
    ClearIdle clear_idle) {
    const int warps = execution.threads() / kWarpSize;
    const int warp = execution.thread() / kWarpSize;
    const int lane = execution.thread() % kWarpSize;
    const int first_peer = channels.first / transport.local_experts;
    constexpr int kMaxPeers = nccl_ep::ll::kLlDispatchMaxWarpGroups;
    __shared__ int counts[Execution::kPlaced ? kMaxWarpsPerCta : 1][kMaxPeers];
    const int first_warp = (threadIdx.x - execution.thread()) / kWarpSize;
    const int peers = ceil_div(channels.end, transport.local_experts) - first_peer;
    int* local_counts = peers <= kMaxPeers ? counts[first_warp] : nullptr;
    const bool separate_control = warps > 1 && execution.subgroup_fits(1, (warps - 1) * kWarpSize);
    const int send_warps = warps - separate_control;
    auto result = StoreDispatchStatus::Success;
    // Keep the control warp's idle-bank state out of the unrolled payload copy.
    // With a dedicated warp, counting and sending still run concurrently.
    if (warp == warps - 1) {
        clear_idle(lane);
        countStoreDispatchChannels<Index, kTopK>(transport, wave, input, channels, local_counts, lane);
    }
    if (warp < send_warps) {
        result = sendStoreDispatchChannelRows<false, Index, Weight, kWidth, kType, kTopK>(
            transport, wave, wire, input, share, send_warps, separate_control, execution);
    }
    // Fold the sender vote into the existing barrier. The per-peer count
    // still waits for every CTA contributing a row to that peer.
    const bool sent = execution.sync_all(result == StoreDispatchStatus::Success);
    const int channel_warps = channels.warps_per_channel;
    if (sent && warp % channel_warps == 0) {
        // Each group owns one channel at full placement. When a worker
        // serves more channels than groups, publish them across the lanes.
        const int groups = warps / channel_warps;
        for (int channel = channels.first + warp / channel_warps + lane * groups; channel < channels.end;
             channel += kWarpSize * groups) {
            const int peer = channel / transport.local_experts;
            const int* count = local_counts == nullptr ? nullptr : local_counts + peer - first_peer;
            const auto status = publishStoreDispatchChannel(transport, wave, channel, count);
            if (status != StoreDispatchStatus::Success) {
                return status;
            }
        }
    }
    return result;
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
