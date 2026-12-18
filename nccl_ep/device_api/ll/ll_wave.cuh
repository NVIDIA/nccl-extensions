/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "ll_return.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

enum StoreWaveMilestone : unsigned {
    kStoreDispatchSubmitted = 1u << 0,
    kStoreRecvFinished = 1u << 1,
    kStoreReturnSubmitted = 1u << 2,
    kStoreCombineFinished = 1u << 3,
    kStoreInputsReleased = 1u << 4,  // includes indexed Recv users
    kStoreStagingReleased = 1u << 5,
    kStorePeersQuiesced = 1u << 6,   // peer agreement for this sequence, including empty roles
    kStoreRetireAckSent = 1u << 7,
    kStoreStagingAckSent = 1u << 8,
};

struct StoreWaveLifetime {
    uint64_t* oldest;      // handle-wide sequence eligible for FIFO retirement
    uint64_t* active;      // sequence bound to this wave slot
    unsigned* milestones; // wave-local, initialized to zero
};

struct StoreWaveRetirement {
    uint64_t* acknowledgments; // [ranks] in this wave slot's registered window
    size_t offset_bytes;
    unsigned slots;       // FIFO sequences start at zero and rotate over these slots
    bool split_release = false; // indexed readers may outlive asynchronous source staging
};

struct StorePartialWave {
    StorePartialRow* rows;
    unsigned* tiles;
    unsigned* used_tiles;
    unsigned blocks;
    unsigned tiles_per_block;
    unsigned block_rows;
    unsigned tile_tokens;
    unsigned* received;
    uint64_t* returned;
    unsigned* submission;
    uint64_t* next_return;
};

// Indexed fabric exchanges use odd acknowledgments for source consumption
// and even ones for receive-bank reuse. Metadata-only callers signal both at
// once. The same thresholds apply to local and network peers in a mixed group.
struct StoreWaveAck {
    uint64_t target;
    uint64_t increment;

    __host__ __device__ constexpr bool reached(uint64_t observed, bool split_release) const {
        // Counters can wrap. Peers cannot get a full bank generation ahead
        // without our acknowledgment of the preceding generation.
        return split_release ? observed - target < (uint64_t{1} << 63) : observed >= target;
    }
};

__host__ __device__ constexpr StoreWaveAck storeWaveAck(
    uint64_t generation, bool split_release, bool staging_only, unsigned completed) {
    if (!split_release) {
        return {generation, 1};
    }
    const bool split = staging_only || (completed & kStoreStagingAckSent) != 0;
    return {2 * generation - staging_only, split ? 1u : 2u};
}

// A role leader marks completion only after acquiring all participating
// workers' completion for this wave.
__device__ __forceinline__ void markStoreWave(const StoreWaveLifetime& lifetime, StoreWaveMilestone milestone) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> bits(*lifetime.milestones);
    bits.fetch_or(milestone, cuda::memory_order_release);
}

__device__ __forceinline__ unsigned loadStoreWave(const StoreWaveLifetime& lifetime) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> bits(*lifetime.milestones);
    return bits.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void advanceStoreReturnCursor(uint64_t* next, uint64_t sequence) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> cursor(*next);
    cursor.compare_exchange_strong(sequence, sequence + 1, cuda::memory_order_release, cuda::memory_order_relaxed);
}

// Low word counts submitted rows. Recv seals the total in the high word,
// encoded as total + 1 so an empty wave can also complete Return.
__device__ __forceinline__ void updateStorePartialReturn(
    const StoreWaveLifetime& lifetime, uint64_t* progress, uint64_t* next_return, uint64_t sequence,
    uint64_t increment) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> state(*progress);
    const uint64_t updated = state.fetch_add(increment, cuda::memory_order_acq_rel) + increment;
    const unsigned encoded = updated >> 32;
    if (encoded != 0 && static_cast<unsigned>(updated) == encoded - 1) {
        if (encoded > 1) {
            advanceStoreReturnCursor(next_return, sequence);
        }
        markStoreWave(lifetime, kStoreReturnSubmitted);
    }
}

// A completed Return in each direction proves that both ranks finished Recv.
__device__ __forceinline__ bool storeReturnProvesQuiescence(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch) {
    for (int peer = 0; peer < transport.ranks; ++peer) {
        if (peer != transport.rank && (dispatch.expected[peer] <= 0 || dispatch.source_info[peer] <= 0)) {
            return false;
        }
    }
    return true;
}

// Publish acknowledgments before waiting for any peer. For buffered NVLink,
// a nonempty Return can prove that the peer finished reading its Dispatch bank.
// Start next_peer at zero for each wave and retain it across polls.
template <bool kRetire>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus tryQuiesceStoreWave(
    const StoreDispatchTransport& transport, const StoreWaveLifetime& lifetime, const StoreWaveRetirement& retirement,
    const StoreDispatchWave* buffered_dispatch, uint64_t sequence, int& next_peer) {
    if (storeDispatchGroupFailed(transport)) {
        return StoreDispatchStatus::GroupFailed;
    }
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*lifetime.active);
    if (active.load(cuda::memory_order_acquire) != sequence || sequence == UINT64_MAX ||
        (retirement.slots != 1 && retirement.slots != 2)) {
        return StoreDispatchStatus::InvalidCount;
    }
    constexpr unsigned kLocalDone = kStoreDispatchSubmitted | kStoreRecvFinished | kStoreReturnSubmitted |
                                    kStoreCombineFinished;
    const unsigned completed = loadStoreWave(lifetime);
    const bool staging_only = !kRetire && retirement.split_release;
    const auto done = staging_only ? kStoreStagingReleased : kStorePeersQuiesced;
    const auto sent = staging_only ? kStoreStagingAckSent : kStoreRetireAckSent;
    if ((completed & done) != 0) {
        return StoreDispatchStatus::Success;
    }
    if ((completed & kLocalDone) != kLocalDone || (!staging_only && (completed & kStoreInputsReleased) == 0)) {
        return StoreDispatchStatus::Pending;
    }
    const uint64_t generation = sequence / retirement.slots + 1;
    const auto signal = storeWaveAck(generation, retirement.split_release, staging_only, completed);
    // A masked wave may skip the receives that prove remote writes completed.
    // Leave its bank for group recovery to quiesce.
    if ((completed & sent) == 0) {
        const size_t offset = retirement.offset_bytes + static_cast<size_t>(transport.rank) * sizeof(uint64_t);
        if (transport.rank_mask != nullptr) {
            for (int rank = 0; rank < transport.ranks; ++rank) {
                if (nccl_ep::ll::isRankMasked(transport.rank_mask, rank)) {
                    return storeDispatchFail(transport, StoreDispatchStatus::GroupFailed);
                }
            }
        }
        for (int peer = 0; peer < transport.ranks; ++peer) {
            // This peer's Combine waits for our Return of these rows.
            if (peer == transport.rank || (buffered_dispatch != nullptr && buffered_dispatch->source_info[peer] > 0)) {
                continue;
            }
            if (transport.uses_nvlink(peer)) {
                const auto address = nccl_ep::ll::ncclGetP2pPtr(
                    reinterpret_cast<uint64_t>(retirement.acknowledgments + transport.rank), offset,
                    transport.rank, peer, transport.windows, transport.comm);
                if (address == 0) {
                    return storeDispatchFail(transport, StoreDispatchStatus::UnmappedPeer);
                }
                cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ack(*reinterpret_cast<uint64_t*>(address));
                ack.store(signal.target, cuda::memory_order_release);
            } else {
                if (transport.gin_contexts <= 0) {
                    return storeDispatchFail(transport, StoreDispatchStatus::UnsupportedTransport);
                }
                ncclGin net(*transport.comm, transport.fabric_context(peer, 0));
                net.signal(ncclTeamWorld(*transport.comm), peer,
                           ncclGin_WeakVASignalAdd{transport.windows[0], offset, signal.increment},
                           ncclCoopThread{}, ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_system);
            }
        }
        markStoreWave(lifetime, sent);
    }
    for (; next_peer < transport.ranks; ++next_peer) {
        const int peer = next_peer;
        // Our Combine acquired the peer's Return after it completed Recv.
        if (peer == transport.rank || (buffered_dispatch != nullptr && buffered_dispatch->expected[peer] > 0)) {
            continue;
        }
        uint64_t observed;
        if (transport.uses_nvlink(peer)) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ack(retirement.acknowledgments[peer]);
            observed = ack.load(cuda::memory_order_acquire);
        } else {
            ncclGin net(*transport.comm, transport.fabric_context(transport.rank, 0));
            const size_t offset = retirement.offset_bytes + static_cast<size_t>(peer) * sizeof(uint64_t);
            observed = net.readSignal(transport.windows[0], offset);
        }
        // Never reset acknowledgments. A fast peer can advance this slot
        // before a slower peer finishes observing its previous generation.
        if (!signal.reached(observed, retirement.split_release)) {
            return StoreDispatchStatus::Pending;
        }
    }
    markStoreWave(lifetime, done);
    return StoreDispatchStatus::Success;
}

// On GIN, peer quiescence proves the receivers acquired every put before
// the source staging bank can be reused.
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus tryReleaseStoreStaging(
    const StoreDispatchTransport& transport, const StoreWaveLifetime& lifetime, uint64_t sequence,
    bool has_fabric_peers) {
    if (storeDispatchGroupFailed(transport)) {
        return StoreDispatchStatus::GroupFailed;
    }
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*lifetime.active);
    if (active.load(cuda::memory_order_acquire) != sequence) {
        return StoreDispatchStatus::InvalidCount;
    }
    constexpr unsigned kSendersDone = kStoreDispatchSubmitted | kStoreReturnSubmitted;
    const unsigned completed = loadStoreWave(lifetime);
    if ((completed & kStoreStagingReleased) != 0) {
        return StoreDispatchStatus::Success;
    }
    if ((completed & kSendersDone) != kSendersDone) {
        return StoreDispatchStatus::Pending;
    }
    if (has_fabric_peers && (completed & kStorePeersQuiesced) == 0) {
        return StoreDispatchStatus::Pending;
    }
    markStoreWave(lifetime, kStoreStagingReleased);
    return StoreDispatchStatus::Success;
}

__device__ __forceinline__ void resetStoreBankMetadata(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnWave& returned,
    unsigned thread, unsigned threads) {
    for (size_t peer = thread; peer < static_cast<size_t>(transport.ranks); peer += threads) {
        dispatch.expected[peer] = 0;
        dispatch.sent[peer] = 0;
        dispatch.completed[peer] = 0;
        dispatch.ready[peer] = 0;
        if (dispatch.return_rows != nullptr) {
            dispatch.return_rows[peer] = 0;
        }
        if (dispatch.recv_copied != nullptr) {
            dispatch.recv_copied[peer] = 0;
        }
        returned.arrived[peer] = 0;
        returned.ready[peer] = 0;
        // Remote Return for this bank follows our next Dispatch.
        if (returned.peer_flags != nullptr) {
            st_relaxed_sys_global(returned.peer_flags + peer, 0);
        }
    }
}

__device__ __forceinline__ void advanceStoreWave(const StoreWaveLifetime& lifetime, uint64_t sequence) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> bits(*lifetime.milestones);
    bits.store(0, cuda::memory_order_relaxed);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> oldest(*lifetime.oldest);
    oldest.store(sequence + 1, cuda::memory_order_release);
}

// The caller assigns one execution group to retirement, including its scratch
// status word. A poisoned wave remains quarantined until group recovery.
template <typename Execution>
[[nodiscard]] __device__ __forceinline__ StoreDispatchStatus tryRetireStoreWave(
    const StoreDispatchTransport& transport, const StoreDispatchWave& dispatch, const StoreReturnWave& returned,
    const StoreWaveLifetime& lifetime, const StorePartialWave& partial, uint64_t sequence,
    int* status_word, Execution execution) {
    constexpr unsigned kRetirable = kStoreDispatchSubmitted | kStoreRecvFinished | kStoreReturnSubmitted |
                                    kStoreCombineFinished | kStoreInputsReleased | kStoreStagingReleased |
                                    kStorePeersQuiesced;
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> oldest(*lifetime.oldest);
    const int thread = execution.thread();
    if (thread == 0) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device> active(*lifetime.active);
        const uint64_t current = oldest.load(cuda::memory_order_acquire);
        auto status = StoreDispatchStatus::Success;
        if (storeDispatchGroupFailed(transport)) {
            status = StoreDispatchStatus::GroupFailed;
        } else if (active.load(cuda::memory_order_acquire) != sequence || sequence < current || sequence == UINT64_MAX) {
            status = StoreDispatchStatus::InvalidCount;
        } else if (sequence != current || (loadStoreWave(lifetime) & kRetirable) != kRetirable) {
            status = StoreDispatchStatus::Pending;
        }
        *status_word = static_cast<int>(status);
    }
    execution.sync();
    const auto status = static_cast<StoreDispatchStatus>(*status_word);
    execution.sync();
    if (status != StoreDispatchStatus::Success) {
        return status;
    }
    resetStoreBankMetadata(transport, dispatch, returned, thread, execution.threads());
    if (partial.tiles != nullptr) {
        for (unsigned block = thread; block < partial.blocks; block += execution.threads()) {
            const unsigned tiles = partial.used_tiles[block];
            for (unsigned tile = 0; tile < tiles; ++tile) {
                partial.tiles[static_cast<size_t>(block) * partial.tiles_per_block + tile] = 0;
            }
            partial.used_tiles[block] = 0;
        }
    }
    execution.sync();
    if (thread == 0) {
        if (partial.rows != nullptr) {
            *partial.received = 0;
            *partial.returned = 0;
            *partial.submission = kStoreReturnUnselected;
            // An empty wave can retire without either Return form claiming it.
            advanceStoreReturnCursor(partial.next_return, sequence);
        }
        advanceStoreWave(lifetime, sequence);
    }
    execution.sync();
    return StoreDispatchStatus::Success;
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
