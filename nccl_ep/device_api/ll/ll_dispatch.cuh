/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <climits>

#include "device/ll/ll_mask.cuh"
#include "ll_dispatch_wire.cuh"
#include "workspace.hpp"

namespace nccl_ep {
namespace device_api {
namespace ll {

constexpr unsigned kStoreWarpMask = 0xffffffffu;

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
    int* destinations; // [capacity, topk], one entry per first route to each destination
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
    int64_t& expert, float& weight, int& peer, unsigned& matches) {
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
    if (expert >= 0 && (input.expert_mask == nullptr ||
                       ((input.expert_mask[expert / 64] >> (expert % 64)) & 1u) != 0)) {
        peer = static_cast<int>(expert) / transport.local_experts + transport.attention_ranks;
    } else {
        expert = kStoreNoExpert;
    }

    matches = __match_any_sync(kStoreWarpMask, peer);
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
        transport, input, token, lane, expert, weight, peer, matches);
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
            transport, input, token, lane, expert, weight, peer, matches);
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

template <int kWidth, ncclDataType_t kType, int kTopK>
__device__ __forceinline__ StoreDispatchStatus sendStoreDispatchChannelRow(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, const uint8_t* header, int token, int peer, int lane) {
    int slot = lane == 0 ? atomicAdd(wave.sent + peer, 1) : 0;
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
    auto* dst_data = reinterpret_cast<int4*>(wire.payload(base, slot, true));
    const auto* src_header = reinterpret_cast<const int4*>(header);
    constexpr int kHeaderVectors = nccl_ep::ll::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(kTopK) / sizeof(int4);
    constexpr int kPayloadVectors = static_cast<size_t>(kWidth) * size_u8<kType>() / sizeof(int4);
    const auto* src_data = reinterpret_cast<const int4*>(input.tokens) + static_cast<size_t>(token) * kPayloadVectors;
    for (int i = lane; i < kHeaderVectors; i += kWarpSize) {
        st_na_global(dst_header + i, src_header[i]);
    }
    // Load a group of vectors before issuing any peer stores. A fused
    // producer may have written the input earlier in this kernel.
    constexpr int kUnroll = 7;
    constexpr int kStep = kUnroll * kWarpSize;
    const auto load = [](const int4* ptr) { return *ptr; };
    const auto store = [](int4* ptr, int4 value) { *ptr = value; };
#pragma unroll
    for (int first = 0; first < kPayloadVectors; first += kStep) {
        const int vectors = min(kStep, kPayloadVectors - first);
        UNROLLED_WARP_COPY(kUnroll, lane, vectors, dst_data + first, src_data + first, load, store);
    }
    __syncwarp();
    if (lane == 0) {
        compiler_fence();
        atomic_add_release_global(wave.completed + peer, 1);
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

template <typename Index, typename Weight, int kWidth, ncclDataType_t kType, int kTopK, typename Execution>
__device__ __forceinline__ StoreDispatchStatus sendStoreDispatchChannelRows(
    const StoreDispatchTransport& transport, const StoreDispatchWave& wave, const StoreDispatchWire& wire,
    const StoreDispatchInput& input, StoreDispatchShare share, int send_warps, bool separate_control, Execution execution) {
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
                header->rtr[route].topk_weight = static_cast<const Weight*>(input.weights)[entry];
            }
        }
        if (separate_control) {
            execution.subgroup_sync(1, send_warps * kWarpSize);
        } else {
            execution.sync();
        }
        for (int route = warp; route < kTopK; route += send_warps) {
            // Host assigns one route per warp. Smaller groups also service later routes.
            const int expert = route == warp ? first_expert : header->rtr[route].expert_id;
            if (expert < 0 || expert == kStoreNoExpert) {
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
            if (warp_reduce_min(first) == route) {
                const auto status = sendStoreDispatchChannelRow<kWidth, kType, kTopK>(
                    transport, wave, wire, input, staging, static_cast<int>(token), peer, lane);
                if (status != StoreDispatchStatus::Success && lane == 0) {
                    result = storeDispatchFail(transport, status);
                }
            }
        }
    }
    return result;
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
        result = sendStoreDispatchChannelRows<Index, Weight, kWidth, kType, kTopK>(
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
