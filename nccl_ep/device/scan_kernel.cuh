/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once
#include "common.hpp"
#include "device_primitives.cuh"
#include "ht/ht_common.cuh"
#include <cooperative_groups.h>

namespace ht_common {

enum scan_state {
    EMPTY = 0,
    PRIV_SUM = 1
};

struct tmp_state_t {
    scan_state state;
    int32_t value;
};

static constexpr int WARP_SIZE = 32;

template <int NUM_MASK_WORDS>
struct rank_mask_t {
    uint64_t words[NUM_MASK_WORDS];

    __device__ __forceinline__ bool test(int r) const {
        return (words[r >> 6] >> (r & 63)) & 1ull;
    }
    __device__ __forceinline__ void set(int r) {
        words[r >> 6] |= 1ull << (r & 63);
    }
    __device__ __forceinline__ bool any() const {
        uint64_t v = 0;
#pragma unroll
        for (int i = 0; i < NUM_MASK_WORDS; i++) v |= words[i];
        return v != 0;
    }
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int i = 0; i < NUM_MASK_WORDS; i++) words[i] = 0;
    }
};

// Shared-memory layout for the scan. Owns BOTH the FLAT rank-scan region and the
// (mutually exclusive) optional add-ons: per-expert counts (FLAT) OR the EM-permute
// region. All offsets are derived sequentially in from_raw() so the sub-regions
// provably do not overlap, and byte_size() is the single source of truth shared by
// the device carve and the host launch-config sizing.
struct scan_flat_smem_t {
    // FLAT rank-scan region.
    int32_t* warp_rank_sums;      // [num_warps * num_ranks]
    int32_t* block_prefix;        // [num_ranks]
    int32_t* warp_prefix;         // [num_warps * num_ranks]
    int32_t* expert_counts;       // [experts_per_rank] iff has_expert_counts, else null
    // EM-permute region (all null unless has_em_permute).
    int32_t* expert_warp_sums;    // [num_warps * experts_per_rank]
    int32_t* expert_block_prefix; // [experts_per_rank]
    int32_t* expert_total;        // [experts_per_rank]
    int32_t* expert_base;         // [experts_per_rank]
    int32_t* warp_expert_prefix;  // [num_warps * experts_per_rank]
    int32_t* expert_delivered_local; // [experts_per_rank] post-drop delivered tally (drop mode only)
    int32_t* overflow_flag;       // [1] Phase 1's overflow verdict, broadcast to Phase 2

    // Total int32 slots the layout needs -- must mirror from_raw()'s advances.
    static __host__ __device__ size_t num_ints(
        int num_warps, int num_ranks, int experts_per_rank, bool has_expert_counts, bool has_em_permute) {
        size_t n = static_cast<size_t>(2 * num_warps + 1) * num_ranks;  // rank region
        if (has_expert_counts) n += static_cast<size_t>(experts_per_rank);
        if (has_em_permute) n += static_cast<size_t>(2 * num_warps + 4) * experts_per_rank + 1;
        return n;
    }
    static __host__ __device__ size_t byte_size(
        int num_warps, int num_ranks, int experts_per_rank, bool has_expert_counts, bool has_em_permute) {
        return num_ints(num_warps, num_ranks, experts_per_rank, has_expert_counts, has_em_permute) * sizeof(int32_t);
    }

    template <bool ENABLE_PER_EXPERT_COUNTS, bool ENABLE_EM_PERMUTE>
    __device__ static scan_flat_smem_t from_raw(
        uint8_t* smem, int num_warps, int num_ranks, int experts_per_rank) {
        scan_flat_smem_t s{};
        int32_t* p = reinterpret_cast<int32_t*>(smem);
        // FLAT rank region.
        s.warp_rank_sums = p; p += num_warps * num_ranks;
        s.block_prefix   = p; p += num_ranks;
        s.warp_prefix    = p; p += num_warps * num_ranks;
        // Mutually exclusive add-ons carved immediately after the rank region.
        if constexpr (ENABLE_PER_EXPERT_COUNTS) { s.expert_counts = p; p += experts_per_rank; }
        if constexpr (ENABLE_EM_PERMUTE) {
            s.expert_warp_sums    = p; p += num_warps * experts_per_rank;
            s.expert_block_prefix = p; p += experts_per_rank;
            s.expert_total        = p; p += experts_per_rank;
            s.expert_base         = p; p += experts_per_rank;
            s.warp_expert_prefix  = p; p += num_warps * experts_per_rank;
            s.expert_delivered_local = p; p += experts_per_rank;
            s.overflow_flag       = p; p += 1;
        }
        return s;
    }
};

// Shared geometry used by both FLAT and EM scan entries (computed by
// compute_scan_geometry). Passed by reference into the scan helpers.
struct scan_geometry_t {
    int num_of_total_attn_tokens;
    int num_of_tokens_per_thread;
    int num_of_tokens_per_warp;
    int num_of_tokens_per_block;
    int rdma_to_attn_per_lsa_sz;
    int experts_per_lsa_team_packed;
    int packed_row_bytes;
    int experts_per_lsa_team;   // = experts_per_rank * LSA_TEAM_SIZE (pull topk_idx decode)
    int thread_starting_token;
    int warp_id;
    int lane_id;
};

static __device__ __forceinline__ bool
bitmap_range_has_set_bit(const uint8_t* bitmap_row, int bit_begin, int bit_count) {
    if (bit_count <= 0) return false;

    const int bit_end = bit_begin + bit_count;
    const int first_byte = bit_begin >> 3;
    const int last_byte = (bit_end - 1) >> 3;
    const int first_bit = bit_begin & 7;
    const int last_bit = (bit_end - 1) & 7;

    if (first_byte == last_byte) {
        const uint8_t left_mask = static_cast<uint8_t>(0xFFu << first_bit);
        const uint8_t right_mask = static_cast<uint8_t>((last_bit == 7) ? 0xFFu : ((1u << (last_bit + 1)) - 1u));
        return (bitmap_row[first_byte] & static_cast<uint8_t>(left_mask & right_mask)) != 0;
    }

    const uint8_t first_mask = static_cast<uint8_t>(0xFFu << first_bit);
    if ((bitmap_row[first_byte] & first_mask) != 0) return true;

    uint8_t middle_or = 0;
    for (int b = first_byte + 1; b < last_byte; b++) middle_or |= bitmap_row[b];
    if (middle_or != 0) return true;

    const uint8_t last_mask = static_cast<uint8_t>((last_bit == 7) ? 0xFFu : ((1u << (last_bit + 1)) - 1u));
    return (bitmap_row[last_byte] & last_mask) != 0;
}

template <int NUM_MASK_WORDS, int LSA_TEAM_SIZE>
static __device__ __forceinline__ rank_mask_t<NUM_MASK_WORDS>
bitmap_row_to_rank_mask(const uint8_t* bitmap_row, int experts_per_rank) {
    rank_mask_t<NUM_MASK_WORDS> rank_mask;
    rank_mask.clear();
#pragma unroll
    for (int rank = 0; rank < LSA_TEAM_SIZE; rank++) {
        const int bit_begin = rank * experts_per_rank;
        if (bitmap_range_has_set_bit(bitmap_row, bit_begin, experts_per_rank)) {
            rank_mask.set(rank);
        }
    }
    return rank_mask;
}

// Pull dispatch (USE_TOPK_IDX): the topk_idx list is each token's top-k global expert
// ids as uint16 (row stride = num_topk), kTopkIdxInvalid for empty slots. These helpers
// are the order-preserving analogs of the bitmap membership primitives above.

// Per-token destination-rank mask from a uint16 topk row (mirrors bitmap_row_to_rank_mask).
// One O(num_topk) pass: map each in-team expert straight to its owning rank, instead of
// scanning the topk list once per rank.
template <int NUM_MASK_WORDS, int LSA_TEAM_SIZE>
static __device__ __forceinline__ rank_mask_t<NUM_MASK_WORDS>
topk_idx_row_to_rank_mask(const uint16_t* row, int num_topk, int experts_per_lsa_team,
                        int experts_per_rank, int lsa_team_id) {
    rank_mask_t<NUM_MASK_WORDS> rank_mask;
    rank_mask.clear();
    const int team_base = lsa_team_id * experts_per_lsa_team;
    for (int p = 0; p < num_topk; p++) {
        const int local = static_cast<int>(row[p]) - team_base;
        // In-team experts land in [0, experts_per_lsa_team); out-of-team ids and
        // kTopkIdxInvalid fall outside and are skipped.
        if (local >= 0 && local < experts_per_lsa_team) {
            rank_mask.set(local / experts_per_rank);
        }
    }
    return rank_mask;
}

// Source top-k position of target_expert in a uint16 topk row, or -1 if absent.
static __device__ __forceinline__ int
topk_idx_find_pos(const uint16_t* row, int num_topk, int target_expert) {
    for (int p = 0; p < num_topk; p++) {
        if (static_cast<int>(row[p]) == target_expert) return p;
    }
    return -1;
}

// Fold a token's uint16 topk row into this rank's local-expert hit mask (bit d = local
// expert d). Sized by the JIT-baked EXPERTS_PER_RANK, so it covers any rank fan-out.
// TODO: emit a per-local-expert source top-k position (d -> p) instead of a hit bit, so the
// em-permute path reads it directly and topk_idx_find_pos can be removed.
template <int EXPERTS_PER_RANK>
static __device__ __forceinline__ void
fold_topk_idx_local_hits(const uint16_t* row, int num_topk, int local_expert_global_base,
                       uint64_t* hit) {
    constexpr int NWORDS = (EXPERTS_PER_RANK + 63) / 64;
#pragma unroll
    for (int w = 0; w < NWORDS; w++) hit[w] = 0;
    for (int p = 0; p < num_topk; p++) {
        const uint16_t e = row[p];
        if (e == kTopkIdxInvalid) continue;
        const int d = static_cast<int>(e) - local_expert_global_base;
        if (d >= 0 && d < EXPERTS_PER_RANK) {
            hit[d >> 6] |= (1ull << (d & 63));
        }
    }
}

// Scans the range of assigned tokens (defined by the scan geometry)
// * Typically each thread gets at most one token (512 threads/block x 16 blocks is 8K threads)
// Logic for each token:
// * Calculate `token_rank_mask` indicating which rank from local LSA team receives this token
// * Mark all tokens that are sent from ranks having the same local rank as the caller
//   * This is required to understand what to expect from RDMA rail-partners
// * Accumulate `rank_sums` for each local rank in LSA team (rank-scan prefix sum)
// * When `smem` is provided (FLAT rank-scan path), perform warp-reduce of the
//   per-thread rank_sums
template <int LSA_TEAM_SIZE, int NUM_MASK_WORDS, bool USE_TOPK_IDX = false, bool OVERFLOW_DROP>
__device__ __forceinline__ void extract_lsa_ranks_meta(
    const uint8_t* input_routing_map,
    rank_mask_t<NUM_MASK_WORDS>* token_rank_mask,
    bool* rdma_to_attn_map,
    bool* rdma_to_attn_map_wo_drop,
    const scan_geometry_t& g,
    int tokens_per_rank,
    int experts_per_rank,
    int lsa_team_id,
    int local_rank,
    int num_topk,
    scan_flat_smem_t* smem) {
    int32_t rank_sums[LSA_TEAM_SIZE];
#pragma unroll
    for (int i = 0; i < LSA_TEAM_SIZE; i++) rank_sums[i] = 0;

    for (int i = 0; i < g.num_of_tokens_per_thread; i++) {
        int token_id = g.thread_starting_token + i * WARP_SIZE;
        if (token_id >= g.num_of_total_attn_tokens) break;

        const int TOKENS_PER_LSA_TEAM = tokens_per_rank * LSA_TEAM_SIZE;
        int src_lsa_team = token_id / TOKENS_PER_LSA_TEAM;
        int src_local_rank = (token_id % TOKENS_PER_LSA_TEAM) / tokens_per_rank;
        int src_token_id = token_id % tokens_per_rank;
        int rdma_map_id = src_lsa_team * g.rdma_to_attn_per_lsa_sz + src_token_id;

        rank_mask_t<NUM_MASK_WORDS> rank_mask;
        if constexpr (USE_TOPK_IDX) {
            const uint16_t* topk_idx_row =
                reinterpret_cast<const uint16_t*>(input_routing_map) + static_cast<size_t>(token_id) * num_topk;
            rank_mask = topk_idx_row_to_rank_mask<NUM_MASK_WORDS, LSA_TEAM_SIZE>(
                topk_idx_row, num_topk, g.experts_per_lsa_team, experts_per_rank, lsa_team_id);
        } else {
            const uint8_t* bitmap_row =
                input_routing_map + token_id * g.packed_row_bytes + lsa_team_id * g.experts_per_lsa_team_packed;
            rank_mask = bitmap_row_to_rank_mask<NUM_MASK_WORDS, LSA_TEAM_SIZE>(bitmap_row, experts_per_rank);
        }

        // Accumulate unconditionally; discarded by callers that pass no smem.
#pragma unroll
        for (int j = 0; j < LSA_TEAM_SIZE; j++) {
            rank_sums[j] += rank_mask.test(j);
        }
        token_rank_mask[token_id] = rank_mask;

        if (src_local_rank == local_rank) {
            const bool routed = rank_mask.any();
            rdma_to_attn_map[rdma_map_id] = routed;
            // Keep a copy: tokens past the allocated recv capacity are later dropped from
            // rdma_to_attn_map. Combine needs both sets to tell a real token from a dropped
            // one, which it still has to forward to the caller as zeros.
            if constexpr (OVERFLOW_DROP) {
                rdma_to_attn_map_wo_drop[rdma_map_id] = routed;
            }
        }
    }

    // Reduce the per-thread local rank counts to warp-level sums (FLAT path only).
    if (smem != nullptr) {
#pragma unroll
        for (int rank = 0; rank < LSA_TEAM_SIZE; rank++) {
            int32_t rank_sum = __reduce_add_sync(~0u, rank_sums[rank]);
            if (g.lane_id == 0) {
                smem->warp_rank_sums[g.warp_id * LSA_TEAM_SIZE + rank] = rank_sum;
            }
        }
    }
}


// Inter-block prefix scan for ranks
template <int NUM_THREADS_PER_BLOCK, int NUM_OF_WARPS_PER_BLOCK, int LSA_TEAM_SIZE>
__device__ __forceinline__ void
cross_block_prefix_scan_ranks(scan_flat_smem_t& smem, tmp_state_t* tmp, int block_id) {

    // Publish per-rank block sums using `PRIV_SUM` as an atomic signal for other blocks
    for (int i = threadIdx.x; i < LSA_TEAM_SIZE; i += NUM_THREADS_PER_BLOCK) {
        int32_t rank_acc = 0;
#pragma unroll
        for (int j = 0; j < NUM_OF_WARPS_PER_BLOCK; j++) {
            rank_acc += smem.warp_rank_sums[j * LSA_TEAM_SIZE + i];
        }

        tmp_state_t tmp_data{PRIV_SUM, rank_acc};
        uint64_t data = *reinterpret_cast<uint64_t*>(&tmp_data);
        nccl_ep::st_relaxed_gpu_global(reinterpret_cast<uint64_t*>(&tmp[block_id * LSA_TEAM_SIZE + i]), data);
    }

    // Traverse LSA team ranks (assigned to threads). For each rank, scan through all blocks
    // and accumulate the per-rank block sums.
    //   * wait on the `PRIV_SUM` signal to ensure block arrival
    //   * Calculate the per-rank block prefix by adding the accumulated block sums
    for (int i = threadIdx.x; i < LSA_TEAM_SIZE; i += NUM_THREADS_PER_BLOCK) {
        int32_t previous_block_sum_for_current_rank = 0;
        for (int j = 0; j < block_id; j++) {
            tmp_state_t tmp_data{EMPTY, 0};
            tmp_state_t* tmp_src = &tmp[j * LSA_TEAM_SIZE + i];
            do {
                uint64_t data = nccl_ep::ld_relaxed_gpu_global(reinterpret_cast<const uint64_t*>(tmp_src));
                tmp_data = *reinterpret_cast<tmp_state_t*>(&data);
            } while (tmp_data.state != PRIV_SUM);
            previous_block_sum_for_current_rank += tmp_data.value;
        }
        smem.block_prefix[i] = previous_block_sum_for_current_rank;
    }
}

template <int NUM_OF_WARPS_PER_BLOCK, int LSA_TEAM_SIZE>
__device__ __forceinline__ void init_warp_rank_prefixes(scan_flat_smem_t& smem) {
    if (threadIdx.x < LSA_TEAM_SIZE) {
        const int rank = threadIdx.x;
        int32_t prefix = smem.block_prefix[rank];
#pragma unroll
        for (int warp = 0; warp < NUM_OF_WARPS_PER_BLOCK; warp++) {
            smem.warp_prefix[warp * LSA_TEAM_SIZE + rank] = prefix;
            prefix += smem.warp_rank_sums[warp * LSA_TEAM_SIZE + rank];
        }
    }
}

__device__ __forceinline__ int32_t warp_excl_scan(bool participates, int lane_id, int32_t& tile_sum_out) {
    int32_t temp_scan = participates ? 1 : 0;
#pragma unroll
    for (int k = 1; k < WARP_SIZE; k *= 2) {
        int32_t temp = __shfl_up_sync(~0u, temp_scan, k);
        if (lane_id >= k) temp_scan += temp;
    }

    tile_sum_out = __shfl_sync(~0u, temp_scan, WARP_SIZE - 1);
    int32_t exclusive_scan = __shfl_up_sync(~0u, temp_scan, 1);
    return (lane_id >= 1) ? exclusive_scan : 0;
}

template <bool ENABLE_PER_EXPERT_COUNTS, bool ENABLE_EM_PERMUTE = false, bool USE_TOPK_IDX = false,
          int EXPERTS_PER_RANK = 0>
__device__ __forceinline__ void write_local_routing(
    const uint8_t* input_routing_map,
    bool* local_expert_routing_map,
    scan_flat_smem_t& smem,
    const scan_geometry_t& g,
    int current_token_id,
    int token_out_of_bound,
    bool token_needed_by_local_rank,
    int32_t local_rank_slot,
    int lsa_team,
    int local_rank,
    int experts_per_rank,
    int num_topk,
    // EM-permute related params
    int32_t* flat2em_slot_map = nullptr,
    int em_top_k = 0,
    bool allow_overflow_drop = false,
    int max_recv_tokens_per_rank = 0,
    // Pull dispatch (USE_TOPK_IDX): source top-k position of each hit, parallel to flat2em.
    int32_t* srcpos_map = nullptr,
    // True iff this call's true (pre-drop) total exceeds capacity (Phase 1's
    // em_populate_cnt_tensors verdict, broadcast via smem); gates the delivered-count
    // tally below so non-overflowing calls pay nothing extra.
    bool overflow_this_call = false) {

    // A token routed to this rank is counted toward FLAT per-expert hit counts whether or not
    // it kept a slot (handle-time counts are pre-drop; see ncclEpLayoutInfo_t::expert_counters).
    const bool lane_counted = (token_out_of_bound == 0) && token_needed_by_local_rank;
    // Protect from writing invalid and overflowing slots
    const bool lane_participates = lane_counted && (local_rank_slot >= 0);
    const uint8_t* local_rank_bitmap_row = nullptr;
    const uint16_t* local_rank_topk_idx_row = nullptr;
    bool* local_expert_routing_map_store_base_addr = nullptr;
    // Global expert id base of this rank's local experts (topk_idx membership).
    const int local_expert_global_base = lsa_team * g.experts_per_lsa_team + local_rank * experts_per_rank;

    if (lane_counted) {
        if constexpr (USE_TOPK_IDX) {
            local_rank_topk_idx_row =
                reinterpret_cast<const uint16_t*>(input_routing_map) + static_cast<size_t>(current_token_id) * num_topk;
        } else {
            local_rank_bitmap_row =
                input_routing_map + current_token_id * g.packed_row_bytes + lsa_team * g.experts_per_lsa_team_packed;
        }
    }
    if (lane_participates && local_expert_routing_map != nullptr) {
        local_expert_routing_map_store_base_addr = local_expert_routing_map + local_rank_slot * experts_per_rank;
    }

    // topk_idx: fold the row into a per-local-expert hit mask in a single O(num_topk) pass so
    // the per-expert loop stays a bit-test. The mask is sized by the JIT-baked EXPERTS_PER_RANK,
    // so it covers any rank fan-out (no 64-expert cap).
    constexpr int TOPK_HIT_EPR = (EXPERTS_PER_RANK > 0) ? EXPERTS_PER_RANK : 1;
    constexpr int TOPK_HIT_WORDS = (TOPK_HIT_EPR + 63) / 64;
    uint64_t topk_idx_hit[TOPK_HIT_WORDS];
    if constexpr (USE_TOPK_IDX) {
        if (lane_counted) {
            fold_topk_idx_local_hits<TOPK_HIT_EPR>(
                local_rank_topk_idx_row, num_topk, local_expert_global_base, topk_idx_hit);
        }
    }

    int em_k = 0;  // number of local-expert hits emitted for this lane's token
    const int local_expert_bit_base = local_rank * experts_per_rank;
    for (int k = 0; k < experts_per_rank; k++) {
        int expert_bit = local_expert_bit_base + k;
        // hit: this token names local expert k (pre-drop); routed_to_expert: and it kept a slot.
        bool hit = false;
        if (lane_counted) {
            if constexpr (USE_TOPK_IDX) {
                hit = ((topk_idx_hit[k >> 6] >> (k & 63)) & 1ull) != 0;
            } else {
                hit = ((local_rank_bitmap_row[expert_bit / 8] >> (expert_bit % 8)) & 1u) != 0;
            }
        }
        const bool routed_to_expert = hit && lane_participates;
        // Pull dispatch leaves local_expert_routing_map null (LERM unused); skip the store.
        if (lane_participates && local_expert_routing_map != nullptr) {
            local_expert_routing_map_store_base_addr[k] = routed_to_expert;
        }

        if constexpr (USE_TOPK_IDX && !ENABLE_EM_PERMUTE) {
            if (routed_to_expert && srcpos_map != nullptr && em_k < num_topk) {
                const int pos = topk_idx_find_pos(local_rank_topk_idx_row, num_topk, local_expert_global_base + k);
                srcpos_map[static_cast<size_t>(local_rank_slot) * num_topk + em_k++] = flat_route_pack(k, pos);
            }
        }
        if constexpr (ENABLE_EM_PERMUTE) {
            // Each thread is processing a unique token (assigned to it by the scan geometry)
            // 1. If thread's current token is routed to the local expert k, 
            //    the ballot_sync establishes its sequential number across all warp threads
            //    routing their tokens to the same local expert
            // 2. `em_k` is used to track the number of local-expert hits emitted for this lane's token
            // 3. `pref_k` is initialized by `init_warp_expert_prefixes()` to it's initial offset
            //    and is advanced every iteration by the number of local-expert hits observed
            //    cumulatively by all warp's lanes: `__popc(expert_mask)`
            const unsigned expert_mask = __ballot_sync(~0u, routed_to_expert);
            const int pref_k = smem.warp_expert_prefix[g.warp_id * experts_per_rank + k];  // read before update
            if (routed_to_expert) {
                const int within = __popc(expert_mask & ((1u << g.lane_id) - 1u));
                const int em_slot = smem.expert_base[k] + pref_k + within;
                if (em_k < em_top_k) {
                    // Drop policy: a slot at/above capacity would OOB the recv buffer
                    // (expert_base stays the unclamped padded prefix); emit the -1
                    // sentinel AT POSITION so the entry keeps pairing with the k-th
                    // LERM hit / FLAT-scratch weight. Mirrors build_em_tables_impl.
                    const bool dropped =
                        allow_overflow_drop && slot_overflows(em_slot, max_recv_tokens_per_rank);
                    flat2em_slot_map[static_cast<size_t>(local_rank_slot) * em_top_k + em_k] =
                        dropped ? -1 : em_slot;
                    if constexpr (USE_TOPK_IDX) {
                        // Source top-k position of this hit's expert, so pull reads the
                        // correct topk_weights slot (order-preserving weights).
                        if (srcpos_map != nullptr) {
                            const int pos = dropped
                                ? -1
                                : topk_idx_find_pos(local_rank_topk_idx_row, num_topk, local_expert_global_base + k);
                            srcpos_map[static_cast<size_t>(local_rank_slot) * em_top_k + em_k] = pos;
                        }
                    }
                }
                em_k++;
            }
            __syncwarp();  // all lanes read pref_k before lane 0 overwrites it
            if (g.lane_id == 0) {
                const int count = __popc(expert_mask);
                // Post-drop delivered tally, closed form: within this warp's em_slot run
                // [base_offset, base_offset + count), em_slot is monotonic in lane order, so
                // the dropped/kept boundary is a single threshold crossing (no per-lane ballot
                // needed) -- the delivered count is the run's overlap with
                // [0, max_recv_tokens_per_rank). Only computed on overflowing calls, since
                // otherwise delivered == assigned and Phase 1's count already holds.
                if (overflow_this_call) {
                    const int base_offset = smem.expert_base[k] + pref_k;
                    const int room = max_recv_tokens_per_rank - base_offset;
                    const int delivered_this_warp_k = min(count, max(0, room));
                    if (delivered_this_warp_k > 0) {
                        atomicAdd(smem.expert_delivered_local + k, delivered_this_warp_k);
                    }
                }
                smem.warp_expert_prefix[g.warp_id * experts_per_rank + k] = pref_k + count;
            }
            __syncwarp();  // publish update before the next tile re-reads this slot
        } else if constexpr (ENABLE_PER_EXPERT_COUNTS) {
            // FLAT per-expert hit counts are pre-drop (same meaning as the count path's
            // handle-time counts); dropped tokens still count.
            unsigned expert_mask = __ballot_sync(~0u, hit);
            if (g.lane_id == 0) {
                int warp_expert_count = __popc(expert_mask);
                if (warp_expert_count > 0) {
                    atomicAdd(smem.expert_counts + k, warp_expert_count);
                }
            }
        }
    }

    if constexpr (USE_TOPK_IDX && !ENABLE_EM_PERMUTE) {
        if (lane_participates && srcpos_map != nullptr) {
            for (int k = em_k; k < num_topk; ++k) {
                srcpos_map[static_cast<size_t>(local_rank_slot) * num_topk + k] = -1;
            }
        }
    }
    // Pad trailing flat2em slots with -1 so the copy kernel skips them.
    if constexpr (ENABLE_EM_PERMUTE) {
        if (lane_participates) {
            for (int k = em_k; k < em_top_k; k++) {
                flat2em_slot_map[static_cast<size_t>(local_rank_slot) * em_top_k + k] = -1;
                if constexpr (USE_TOPK_IDX) {
                    if (srcpos_map != nullptr) srcpos_map[static_cast<size_t>(local_rank_slot) * em_top_k + k] = -1;
                }
            }
        }
    }
}

template <int NUM_RANK_TILES, int LSA_TEAM_SIZE, int NUM_MASK_WORDS, bool ENABLE_PER_EXPERT_COUNTS,
          bool ENABLE_EM_PERMUTE = false, bool USE_TOPK_IDX = false, int EXPERTS_PER_RANK = 0>
__device__ __forceinline__ void assign_recv_slots(
    const uint8_t* input_routing_map,
    int32_t* sparse_to_dense_map,
    rank_mask_t<NUM_MASK_WORDS>* token_rank_mask,
    bool* local_expert_routing_map,
    int32_t* num_of_tokens_for_experts,
    void* recv_total_counter,
    scan_flat_smem_t& smem,
    const scan_geometry_t& g,
    int tokens_per_rank,
    int experts_per_rank,
    int lsa_team,
    int local_rank,
    bool out_is_int64,
    int max_recv_tokens_per_rank,
    bool allow_overflow_drop,
    bool* rdma_to_attn_map,
    int32_t* token_to_recv_slot = nullptr,
    // EM-permute outputs (ENABLE_EM_PERMUTE only)
    int32_t* flat2em_slot_map = nullptr,
    int em_top_k = 0,
    // Pull dispatch: recv slot -> global source token id (inverse of token_to_recv_slot).
    int32_t* recv_slot_to_src = nullptr,
    int num_topk = 0,
    int32_t* srcpos_map = nullptr,
    // True iff this call's true (pre-drop) total exceeds capacity; see write_local_routing.
    bool overflow_this_call = false) {

    // Scan the range of assigned tokens (defined by the scan geometry)
    for (int i = 0; i < g.num_of_tokens_per_thread; i++) {
        int current_token_id = g.thread_starting_token + i * WARP_SIZE;
        int token_out_of_bound = 0;
        if (current_token_id >= g.num_of_total_attn_tokens) token_out_of_bound = 1;
        if (__all_sync(~0u, token_out_of_bound) != 0) break;

        const int TOKENS_PER_LSA_TEAM = tokens_per_rank * LSA_TEAM_SIZE;
        int src_lsa_team = current_token_id / TOKENS_PER_LSA_TEAM;
        int src_local_rank = (current_token_id % TOKENS_PER_LSA_TEAM) / tokens_per_rank;
        int src_token_id = current_token_id % tokens_per_rank;

        rank_mask_t<NUM_MASK_WORDS> rank_mask;
        rank_mask.clear();
        if (token_out_of_bound == 0)
            rank_mask = token_rank_mask[current_token_id];

        bool token_needed_by_local_rank = false;
        int32_t local_rank_slot = -1;
        int32_t local_rank_prefix_after_scan = 0;
        // Drop policy: track whether any destination slot for this token survived.
        bool token_any_slot_kept = false;

#pragma unroll NUM_RANK_TILES
        for (int tile = 0; tile < NUM_RANK_TILES; tile++) {
            const int rank_base = tile * 32;
            const int tile_width = (LSA_TEAM_SIZE - rank_base < 32) ? (LSA_TEAM_SIZE - rank_base) : 32;

            int32_t previous_token_sum[32];
#pragma unroll
            for (int j = 0; j < tile_width; j++) {
                previous_token_sum[j] = smem.warp_prefix[g.warp_id * LSA_TEAM_SIZE + rank_base + j];
            }

#pragma unroll
            for (int j = 0; j < tile_width; j++) {
                const int rank = rank_base + j;
                bool token_needed_by_this_rank = (rank < LSA_TEAM_SIZE) && rank_mask.test(rank);
                int32_t temp_sum = 0;
                int32_t temp_scan =
                    warp_excl_scan(token_out_of_bound == 0 && token_needed_by_this_rank, g.lane_id, temp_sum);
                int32_t final_ex_scan = token_needed_by_this_rank ? previous_token_sum[j] + temp_scan : -1;
                previous_token_sum[j] += temp_sum;

                if (token_out_of_bound == 0 && src_local_rank == local_rank &&
                    rank < LSA_TEAM_SIZE) {
                    // Drop policy: slot at/above capacity OOBs the recv buffer; mark -1.
                    int32_t slot = drop_overflow_slot(final_ex_scan, allow_overflow_drop, max_recv_tokens_per_rank);
                    // Pull dispatch leaves sparse_to_dense_map null (S2D unused); skip the store.
                    if (sparse_to_dense_map != nullptr) {
                        sparse_to_dense_map
                            [(src_lsa_team * tokens_per_rank + src_token_id) *
                                 LSA_TEAM_SIZE +
                             rank] = slot;
                    }
                    if (slot != -1) token_any_slot_kept = true;
                }

                if (rank == local_rank) {
                    token_needed_by_local_rank = token_needed_by_this_rank;
                    // If the slot is overflowing, clamp it to the -1 sentinel
                    // to prevent write_local_routing() from writing to invalid memory
                    // If policy drop is off - the token will be dropped,
                    // otherwise - an error will be triggered later on.
                    local_rank_slot = slot_overflows(final_ex_scan, max_recv_tokens_per_rank)
                                          ? -1 : final_ex_scan;
                    local_rank_prefix_after_scan = previous_token_sum[j];
                }
            }

            if (g.lane_id == 0) {
#pragma unroll
                for (int j = 0; j < tile_width; j++) {
                    smem.warp_prefix[g.warp_id * LSA_TEAM_SIZE + rank_base + j] = previous_token_sum[j];
                }
            }
            __syncwarp();
        }

        // Drop policy: clear combine gate for fully-dropped tokens to avoid combine deadlock.
        if (allow_overflow_drop && token_out_of_bound == 0 &&
            src_local_rank == local_rank && rank_mask.any() && !token_any_slot_kept) {
            rdma_to_attn_map[src_lsa_team * g.rdma_to_attn_per_lsa_sz +
                             src_token_id] = false;
        }

        write_local_routing<ENABLE_PER_EXPERT_COUNTS, ENABLE_EM_PERMUTE, USE_TOPK_IDX, EXPERTS_PER_RANK>(
            input_routing_map,
            local_expert_routing_map,
            smem,
            g,
            current_token_id,
            token_out_of_bound,
            token_needed_by_local_rank,
            local_rank_slot,
            lsa_team,
            local_rank,
            experts_per_rank,
            num_topk,
            flat2em_slot_map,
            em_top_k,
            allow_overflow_drop,
            max_recv_tokens_per_rank,
            srcpos_map,
            overflow_this_call);

        // EM-permute updates warp_expert_prefix in smem; keep the warp converged
        // before the next tile re-reads it.
        if constexpr (ENABLE_EM_PERMUTE)
            __syncwarp();

        // em-permute: persist recv slot; -1 if no local hit or dropped. The fused
        // em-permute scan leaves token_to_recv_slot null (recv slot goes straight to
        // flat2em_slot_map), so gate recv_slot_to_src independently.
        if ((token_to_recv_slot != nullptr || recv_slot_to_src != nullptr) && token_out_of_bound == 0) {
            int32_t slot = drop_overflow_slot(token_needed_by_local_rank ? local_rank_slot : -1,
                                              allow_overflow_drop, max_recv_tokens_per_rank);
            if (token_to_recv_slot != nullptr) token_to_recv_slot[current_token_id] = slot;
            // Pull dispatch: record the inverse for kept slots so the receiver can pull
            // the source row. current_token_id encodes (src rank, src token) in the scan frame.
            if (recv_slot_to_src != nullptr && slot >= 0) recv_slot_to_src[slot] = current_token_id;
        }

        if (current_token_id == g.num_of_total_attn_tokens - 1) {
            const int32_t true_total = local_rank_prefix_after_scan;
            const bool overflow = true_total > max_recv_tokens_per_rank;
            if (overflow && !allow_overflow_drop) {
                printf(
                    "ncclEpUpdateHandle: HT FLAT actual recv tokens %d > "
                    "max_recv_tokens_per_rank %d on (LSA team %d local %d); "
                    "increase ncclEpGroupConfig_t::max_recv_tokens_per_rank "
                    "or set ncclEpGroupConfig_t::overflow_policy = NCCL_EP_OVERFLOW_DROP\n",
                    true_total,
                    max_recv_tokens_per_rank,
                    lsa_team,
                    local_rank);
                __trap();
            }
            // Internal count drives recv processing, so clamp to capacity (slots above
            // it were dropped). recv_total_counter reports the true pre-drop total.
            *num_of_tokens_for_experts = overflow ? max_recv_tokens_per_rank : true_total;
            // EM-permute reports the padded total via recv_total_counter (written
            // in scan_impl_flat's EM block); don't clobber it with the unpadded
            // FLAT count here.
            if constexpr (!ENABLE_EM_PERMUTE) {
                if (recv_total_counter) {
                    if (out_is_int64) {
                        *static_cast<int64_t*>(recv_total_counter) = static_cast<int64_t>(true_total);
                    } else {
                        *static_cast<int32_t*>(recv_total_counter) = true_total;
                    }
                }
            }
        }
    }
}

template <int NUM_LSA_TEAMS, int NUM_THREADS_PER_BLOCK, int NUM_OF_BLOCKS, int LSA_TEAM_SIZE>
__device__ __forceinline__ void fill_attn_to_rdma(
    const uint8_t* input_routing_map,
    bool* attn_to_rdma_map,
    const scan_geometry_t& g,
    int num_of_tokens_per_rank,
    int experts_per_rank,
    int lsa_team,
    int local_rank) {
    if constexpr (NUM_LSA_TEAMS == 1) return;

    constexpr int NUM_OF_TOTAL_THREADS = NUM_THREADS_PER_BLOCK * NUM_OF_BLOCKS;
    const int num_of_total_token_rows = (NUM_LSA_TEAMS - 1) * num_of_tokens_per_rank;
    const int num_of_token_rows_per_thread = ((num_of_total_token_rows - 1) / NUM_OF_TOTAL_THREADS) + 1;
    int tid = threadIdx.x + blockIdx.x * NUM_THREADS_PER_BLOCK;
    const int experts_per_lsa_team = experts_per_rank * LSA_TEAM_SIZE;

    for (int i = 0; i < num_of_token_rows_per_thread; i++) {
        int current_token_id = i * NUM_OF_TOTAL_THREADS + tid;
        if (current_token_id >= num_of_total_token_rows) break;

        int attn_lsa_id = current_token_id % (NUM_LSA_TEAMS - 1);
        int token_lsa_team = attn_lsa_id < lsa_team ? attn_lsa_id : attn_lsa_id + 1;
        int current_token_local_id = current_token_id / (NUM_LSA_TEAMS - 1);

        const uint8_t* bitmap_row =
            input_routing_map +
            ((lsa_team * LSA_TEAM_SIZE + local_rank) * num_of_tokens_per_rank + current_token_local_id) *
                g.packed_row_bytes +
            token_lsa_team * g.experts_per_lsa_team_packed;

        bool* attn_to_rdma_map_base_addr =
            attn_to_rdma_map + (current_token_local_id * (NUM_LSA_TEAMS - 1) + attn_lsa_id);
        *attn_to_rdma_map_base_addr = bitmap_range_has_set_bit(bitmap_row, 0, experts_per_lsa_team);
    }
}

template <int NUM_THREADS_PER_BLOCK, int NUM_OF_BLOCKS, int NUM_LSA_TEAMS, int LSA_TEAM_SIZE>
__device__ __forceinline__ scan_geometry_t
compute_scan_geometry(int num_of_tokens_per_rank, int experts_per_rank) {
    constexpr int NUM_OF_WARPS_PER_BLOCK = NUM_THREADS_PER_BLOCK / WARP_SIZE;
    constexpr int NUM_OF_TOTAL_THREADS = NUM_THREADS_PER_BLOCK * NUM_OF_BLOCKS;

    scan_geometry_t g;
    g.num_of_total_attn_tokens = num_of_tokens_per_rank * LSA_TEAM_SIZE * NUM_LSA_TEAMS;
    g.num_of_tokens_per_thread = ((g.num_of_total_attn_tokens - 1) / NUM_OF_TOTAL_THREADS) + 1;
    g.num_of_tokens_per_warp = g.num_of_tokens_per_thread * WARP_SIZE;
    g.num_of_tokens_per_block = g.num_of_tokens_per_warp * NUM_OF_WARPS_PER_BLOCK;
    g.rdma_to_attn_per_lsa_sz = rdma_to_attn_row_stride(num_of_tokens_per_rank);

    const int experts_per_lsa_team = experts_per_rank * LSA_TEAM_SIZE;
    g.experts_per_lsa_team = experts_per_lsa_team;
    g.experts_per_lsa_team_packed = (experts_per_lsa_team + 7) / 8;
    g.packed_row_bytes = g.experts_per_lsa_team_packed * NUM_LSA_TEAMS;

    const int block_starting_token = blockIdx.x * g.num_of_tokens_per_block;
    g.warp_id = threadIdx.x / WARP_SIZE;
    g.lane_id = threadIdx.x % WARP_SIZE;
    const int warp_starting_token = block_starting_token + g.warp_id * g.num_of_tokens_per_warp;
    g.thread_starting_token = warp_starting_token + g.lane_id;
    return g;
}

// ---------------------------------------------------------------------------
// EM-permute fusion helpers: extra phases that let scan_impl_flat also produce the
// em-permute outputs (flat2em_slot_map + per-expert padded zone geometry) that
// em_scan_kernel used to build, so the second cooperative scan can be dropped.
// Gated at the scan_impl_flat call sites by `if constexpr (ENABLE_EM_PERMUTE)`.
// ---------------------------------------------------------------------------

// Scans the range of assigned tokens (defined by the scan geometry)
// * Typically each thread gets at most one token (512 threads/block x 16 blocks is 8K threads)
// Logic for each token:
// * Calculate per-local-expert `expert_sums` indicating how many tokens each local expert receives
// * Warp-reduces `expert_sums` into `smem.expert_warp_sums`
template <int EXPERTS_PER_RANK, bool USE_TOPK_IDX = false>
__device__ __forceinline__ void extract_local_experts_meta(
    const uint8_t* input_routing_map,
    scan_flat_smem_t& smem,
    const scan_geometry_t& g,
    int lsa_team_id,
    int local_rank,
    int num_topk) {
    int32_t expert_sums[EXPERTS_PER_RANK];
#pragma unroll
    for (int k = 0; k < EXPERTS_PER_RANK; k++) expert_sums[k] = 0;

    const int local_expert_bit_base = local_rank * EXPERTS_PER_RANK;
    // Global expert id base of this rank's local experts (topk_idx membership).
    const int local_expert_global_base = lsa_team_id * g.experts_per_lsa_team + local_rank * EXPERTS_PER_RANK;
    for (int i = 0; i < g.num_of_tokens_per_thread; i++) {
        const int tok = g.thread_starting_token + i * WARP_SIZE;
        if (tok >= g.num_of_total_attn_tokens) break;
        if constexpr (USE_TOPK_IDX) {
            const uint16_t* topk_idx_row =
                reinterpret_cast<const uint16_t*>(input_routing_map) + static_cast<size_t>(tok) * num_topk;
            constexpr int TOPK_HIT_WORDS = (EXPERTS_PER_RANK + 63) / 64;
            uint64_t topk_idx_hit[TOPK_HIT_WORDS];
            fold_topk_idx_local_hits<EXPERTS_PER_RANK>(
                topk_idx_row, num_topk, local_expert_global_base, topk_idx_hit);
#pragma unroll
            for (int k = 0; k < EXPERTS_PER_RANK; k++) {
                if ((topk_idx_hit[k >> 6] >> (k & 63)) & 1ull) expert_sums[k]++;
            }
            continue;
        }
        const uint8_t* row =
            input_routing_map + static_cast<size_t>(tok) * g.packed_row_bytes +
            lsa_team_id * g.experts_per_lsa_team_packed;
#pragma unroll
        for (int k = 0; k < EXPERTS_PER_RANK; k++) {
            const int bit = local_expert_bit_base + k;
            if ((row[bit >> 3] >> (bit & 7)) & 1u) expert_sums[k]++;
        }
    }
    // All lanes converge here (loop exit); reduce per-lane sums per expert.
#pragma unroll
    for (int k = 0; k < EXPERTS_PER_RANK; k++) {
        const int32_t s = __reduce_add_sync(~0u, expert_sums[k]);
        if (g.lane_id == 0) smem.expert_warp_sums[g.warp_id * EXPERTS_PER_RANK + k] = s;
    }
}

template <int NUM_THREADS_PER_BLOCK, int NUM_OF_WARPS_PER_BLOCK, int NUM_OF_BLOCKS>
__device__ __forceinline__ void cross_block_prefix_scan_experts(
    scan_flat_smem_t& smem,
    tmp_state_t* expert_scan_tmp,
    int experts_per_rank,
    int block_id) {

    // Publish per-expert block sums using `PRIV_SUM` as an atomic signal for other blocks
    for (int e = threadIdx.x; e < experts_per_rank; e += NUM_THREADS_PER_BLOCK) {
        int32_t acc = 0;
#pragma unroll
        for (int w = 0; w < NUM_OF_WARPS_PER_BLOCK; w++) acc += smem.expert_warp_sums[w * experts_per_rank + e];
        tmp_state_t data{PRIV_SUM, acc};
        uint64_t bits = *reinterpret_cast<uint64_t*>(&data);
        nccl_ep::st_relaxed_gpu_global(
            reinterpret_cast<uint64_t*>(&expert_scan_tmp[block_id * experts_per_rank + e]), bits);
    }

    // Traverse local rank's experts (assigned to threads). For each local expert, scan through all blocks
    // and accumulate the per-expert block sums.
    //   * wait on the `PRIV_SUM` signal to ensure block arrival
    //   * Calculate the per-expert block prefix by adding the accumulated block sums
    //   * Calculate the grand total across ALL blocks by summing the accumulated block sums
    for (int e = threadIdx.x; e < experts_per_rank; e += NUM_THREADS_PER_BLOCK) {
        int32_t prefix = 0;
        int32_t total = 0;
        for (int b = 0; b < NUM_OF_BLOCKS; b++) {
            tmp_state_t data{EMPTY, 0};
            tmp_state_t* src = &expert_scan_tmp[b * experts_per_rank + e];
            do {
                uint64_t bits = nccl_ep::ld_relaxed_gpu_global(reinterpret_cast<const uint64_t*>(src));
                data = *reinterpret_cast<tmp_state_t*>(&bits);
            } while (data.state != PRIV_SUM);
            if (b < block_id) prefix += data.value;
            total += data.value;
        }
        smem.expert_block_prefix[e] = prefix;
        smem.expert_total[e] = total;
    }
}

// Drop-mode delivered-count tally: adds this block's Phase-2 post-drop delivered
// count (smem.expert_delivered_local) straight into em_actual_counts_out, which
// the host zeroed via cudaMemsetAsync before this launch (call_metadata_preprocessing).
template <int NUM_THREADS_PER_BLOCK>
__device__ __forceinline__ void reduce_delivered_counts(
    scan_flat_smem_t& smem,
    int experts_per_rank,
    int32_t* em_actual_counts_out) {
    if (em_actual_counts_out == nullptr) return;
    for (int e = threadIdx.x; e < experts_per_rank; e += NUM_THREADS_PER_BLOCK) {
        const int32_t delivered = smem.expert_delivered_local[e];
        if (delivered != 0) atomicAdd(em_actual_counts_out + e, delivered);
    }
}

// Thread 0 turns the per-expert cross-block grand totals (smem.expert_total)
// into padded per-expert zone bases (smem.expert_base, computed by every block),
// and block 0 additionally publishes the global EM count/offset tensors
// (internal offsets, padded/actual counts, out offsets, and the optional padded
// recv_total_counter). If the padded EM total exceeds the recv budget it traps,
// unless allow_overflow_drop is set, in which case reported counts are clamped to
// the budget and recv_total_counter reports the true pre-drop total.
template <typename EM_OUT_T>
__device__ __forceinline__ void em_populate_cnt_tensors(
    scan_flat_smem_t& smem,
    int experts_per_rank,
    int em_alignment,
    int64_t* em_internal_offsets,
    EM_OUT_T* em_padded_out_counts,
    EM_OUT_T* em_out_offsets,
    bool em_out_offsets_has_total,  // em_out_offsets has experts_per_rank + 1 entries
    int32_t* em_actual_counts_out,
    void* recv_total_counter,
    bool out_is_int64,
    int max_recv_tokens_per_rank,
    bool allow_overflow_drop,
    // Flat count mode (unfused UpdateHandle path): no EM zones, so the per-expert sums feed
    // only the caller's expert_counters as raw (pre-drop) hit counts, never clamped against a
    // zone prefix. The recv-budget check and recv_total_counter use flat_recv_total (rank-level
    // dedup count) instead of the per-expert sum, which can exceed the budget when the real
    // recv count fits. See ncclEpLayoutInfo_t::expert_counters.
    bool is_flat,
    int flat_recv_total) {
    if (threadIdx.x == 0) {
        const int align = (em_alignment > 1) ? em_alignment : 1;
        // Predetermine the overflow verdict (same padded-total computation the main loop
        // below repeats while accumulating cum) so it's known before that loop needs it
        // to decide whether to seed em_actual_counts_out with the assigned count or defer
        // to Phase 2's post-drop recount.
        int predicted_total = 0;
        for (int k = 0; k < experts_per_rank; k++) {
            const int c = smem.expert_total[k];
            const int padded = (align > 1 && c > 0) ? ((c + align - 1) / align) * align : c;
            predicted_total += padded;
        }
        // Flat: the per-expert sum is not a valid overflow signal (see is_flat); the Flat budget
        // check against flat_recv_total happens at the end.
        const bool overflow = !is_flat && predicted_total > max_recv_tokens_per_rank;
        int cum = 0;
        for (int k = 0; k < experts_per_rank; k++) {
            const int c = smem.expert_total[k];
            smem.expert_base[k] = cum;
            const int padded = (align > 1 && c > 0) ? ((c + align - 1) / align) * align : c;
            if (blockIdx.x == 0) {
                // Drop policy: clamp reported counts to remaining budget; expert_base / cum
                // (slot assignment) stay unchanged so emit-phase slots still match.
                int rep_actual = c;
                int rep_padded = padded;
                if (allow_overflow_drop && !is_flat) {
                    const int room = (cum < max_recv_tokens_per_rank) ? (max_recv_tokens_per_rank - cum) : 0;
                    rep_actual = (c < room) ? c : room;
                    rep_padded = (padded < room) ? padded : room;
                }
                // Published zone base: clamp to capacity so post-capacity experts (which
                // carry clamped count 0) don't advertise offsets past the recv buffer. cum
                // stays the true prefix, so kept-token slots and the true total are unaffected.
                const int zone_base =
                    (allow_overflow_drop && cum > max_recv_tokens_per_rank) ? max_recv_tokens_per_rank : cum;
                if (em_internal_offsets) em_internal_offsets[k] = zone_base;
                // On an overflowing call, Phase 2 recounts the true post-drop delivered count
                // and atomicAdds it into this slot after assign_recv_slots runs; the host has
                // already zeroed em_actual_counts_out, so skip writing here (a write from just
                // this block would race the other blocks' atomicAdd).
                if (em_actual_counts_out && !overflow) em_actual_counts_out[k] = rep_actual;
                if (em_padded_out_counts) em_padded_out_counts[k] = static_cast<EM_OUT_T>(rep_padded);
                if (em_out_offsets) em_out_offsets[k] = static_cast<EM_OUT_T>(zone_base);
            }
            cum += padded;
        }
        const int true_total = cum;  // == predicted_total; recomputed above via the same padded sums.
        // Broadcast to Phase 2 (every block computes the same true_total/overflow from
        // its own cross-block-reduced smem.expert_total, so this is already per-block
        // consistent; no cross-block communication needed here).
        smem.overflow_flag[0] = overflow ? 1 : 0;
        if (blockIdx.x == 0) {
            // Internal total drives recv processing, so clamp to capacity (slots above it
            // were dropped); recv_total_counter still reports the true pre-drop padded total.
            const int kept_total = overflow ? max_recv_tokens_per_rank : true_total;
            if (em_internal_offsets)
                em_internal_offsets[experts_per_rank] = kept_total;
            if (em_out_offsets && em_out_offsets_has_total) {
                em_out_offsets[experts_per_rank] = static_cast<EM_OUT_T>(kept_total);
            }
            // EM user-visible recv-token count is the padded total (matches
            // getNumRecvTokens). num_of_tokens_for_experts stays the unpadded
            // FLAT count (the permute/dispatch path relies on it); only the
            // optional user recv_total_counter reports the padded total, and
            // the FLAT branch of assign_recv_slots is suppressed for it.
            if (recv_total_counter) {
                const int reported_total = is_flat ? flat_recv_total : true_total;
                if (out_is_int64) {
                    *static_cast<int64_t*>(recv_total_counter) = static_cast<int64_t>(reported_total);
                } else {
                    *static_cast<int32_t*>(recv_total_counter) = reported_total;
                }
            }
        }
        if (is_flat && !allow_overflow_drop && flat_recv_total > max_recv_tokens_per_rank) {
            printf("ncclEp HT Flat count layout (UpdateHandle): recv tokens %d exceed max_recv_tokens_per_rank %d; "
                   "increase ncclEpGroupConfig_t::max_recv_tokens_per_rank "
                   "or set overflow_policy = NCCL_EP_OVERFLOW_DROP\n",
                   flat_recv_total, max_recv_tokens_per_rank);
            __trap();
        }
        if (overflow && !allow_overflow_drop) {
            printf("scan_impl_flat(em): padded EM slots %d > max_recv_tokens_per_rank %d; "
                   "increase ncclEpGroupConfig_t::max_recv_tokens_per_rank "
                   "or set overflow_policy = NCCL_EP_OVERFLOW_DROP\n",
                   true_total, max_recv_tokens_per_rank);
            __trap();
        }
    }
}

// EM-permute counterpart of init_warp_rank_prefixes: seed each warp's per-expert
// prefix with the block predecessor prefix plus the sums of earlier warps.
template <int NUM_OF_WARPS_PER_BLOCK>
__device__ __forceinline__ void init_warp_expert_prefixes(scan_flat_smem_t& smem, int experts_per_rank) {
    if (threadIdx.x < experts_per_rank) {
        const int e = threadIdx.x;
        int32_t prefix = smem.expert_block_prefix[e];
#pragma unroll
        for (int w = 0; w < NUM_OF_WARPS_PER_BLOCK; w++) {
            smem.warp_expert_prefix[w * experts_per_rank + e] = prefix;
            prefix += smem.expert_warp_sums[w * experts_per_rank + e];
        }
    }
}

// FLAT-layout scan, optionally fused with EM-permute. Always produces
// token_rank_mask, rdma/attn maps, sparse_to_dense (rank-major), and recv-slot
// prefixes. Two mutually-exclusive add-ons, selected at compile time:
//   ENABLE_PER_EXPERT_COUNTS -> FLAT per-expert hit counts (pre-drop).
//   ENABLE_EM_PERMUTE           -> em-permute outputs: flat2em_slot_map and the
//                               [experts_per_rank(+1)] padded zone geometry
//                               (replaces the standalone em_scan_kernel).
// The EM add-on requires expert_scan_tmp + the em_* outputs + EXPERTS_PER_RANK and
// its smem region carved past the FLAT region; all are ignored when disabled, so
// the FLAT instantiation is byte-identical and pays no register/smem cost.
template <
    int NUM_THREADS_PER_BLOCK,
    int NUM_OF_BLOCKS,
    int NUM_LSA_TEAMS,
    int LSA_TEAM_SIZE,
    bool ENABLE_PER_EXPERT_COUNTS,
    bool ENABLE_EM_PERMUTE = false,
    int EXPERTS_PER_RANK = 0,
    typename EM_OUT_T = int32_t,  // dtype of em_padded_out_counts / em_out_offsets
    bool USE_TOPK_IDX = false,  // pull dispatch: metadata is the uint16 topk_idx list, not a bitmap
    bool OVERFLOW_DROP>  // NCCL_EP_OVERFLOW_DROP: also emit the pristine rdma_to_attn_map_wo_drop
__device__ __forceinline__ void scan_impl_flat(
    const uint8_t* input_routing_map,
    tmp_state_t* tmp,
    int32_t* sparse_to_dense_map,
    bool* rdma_to_attn_map,
    bool* rdma_to_attn_map_wo_drop,
    bool* attn_to_rdma_map,
    rank_mask_t<(LSA_TEAM_SIZE + 63) / 64>* token_rank_mask,
    int32_t* num_of_tokens_for_experts,
    bool* local_expert_routing_map,
    int32_t* per_expert_token_counts,
    const int lsa_team,
    const int local_rank,
    const int num_of_tokens_per_rank,
    const int experts_per_rank,
    void* recv_total_counter,
    bool out_is_int64,
    int max_recv_tokens_per_rank,
    bool allow_overflow_drop,
    int32_t* token_to_recv_slot,
    uint8_t* smem_bytes,
    // EM-permute inputs/outputs; ignored unless ENABLE_EM_PERMUTE.
    tmp_state_t* expert_scan_tmp = nullptr,
    int32_t* flat2em_slot_map = nullptr,
    int em_top_k = 0,
    int em_alignment = 1,
    int64_t* em_internal_offsets = nullptr,
    EM_OUT_T* em_padded_out_counts = nullptr,
    EM_OUT_T* em_out_offsets = nullptr,
    bool em_out_offsets_has_total = false,
    int32_t* em_actual_counts_out = nullptr,
    // Pull dispatch: recv slot -> global source token id. Null unless pull is enabled.
    int32_t* recv_slot_to_src = nullptr,
    // Pull dispatch: source top-k position of each hit (parallel to flat2em_slot_map).
    int32_t* srcpos_map = nullptr) {
    static_assert(
        LSA_TEAM_SIZE <= EM_S2D_MAX_RANKS,
        "em_s2d_pack rank field is 10 bits; LSA team size must fit in 1024");
    static_assert(
        LSA_TEAM_SIZE <= NUM_THREADS_PER_BLOCK,
        "scan_impl_flat requires one block thread per LSA rank to initialize warp prefixes");
    static_assert(
        !(ENABLE_PER_EXPERT_COUNTS && ENABLE_EM_PERMUTE),
        "per-expert-counts and EM-permute both drive the expert ballot; enable at most one");

    constexpr int NUM_OF_WARPS_PER_BLOCK = NUM_THREADS_PER_BLOCK / WARP_SIZE;
    constexpr int NUM_MASK_WORDS = (LSA_TEAM_SIZE + 63) / 64;
    constexpr int NUM_RANK_TILES = (LSA_TEAM_SIZE + 31) / 32;

    const scan_geometry_t g = compute_scan_geometry<NUM_THREADS_PER_BLOCK, NUM_OF_BLOCKS, NUM_LSA_TEAMS, LSA_TEAM_SIZE>(
        num_of_tokens_per_rank,
        experts_per_rank);

    // One layout owns both the rank region and the (mutually exclusive) per-expert
    // counts / EM-permute regions, so the sub-regions can't overlap. Its EM fields
    // (smem.expert_*) are null unless ENABLE_EM_PERMUTE.
    scan_flat_smem_t smem = scan_flat_smem_t::from_raw<ENABLE_PER_EXPERT_COUNTS, ENABLE_EM_PERMUTE>(
        smem_bytes, NUM_OF_WARPS_PER_BLOCK, LSA_TEAM_SIZE, experts_per_rank);

    if constexpr (ENABLE_PER_EXPERT_COUNTS) {
        for (int e = threadIdx.x; e < experts_per_rank; e += NUM_THREADS_PER_BLOCK) {
            smem.expert_counts[e] = 0;
        }
        __syncthreads();
    }
    if constexpr (ENABLE_EM_PERMUTE) {
        for (int e = threadIdx.x; e < experts_per_rank; e += NUM_THREADS_PER_BLOCK) {
            smem.expert_delivered_local[e] = 0;
        }
        __syncthreads();
    }

    // Phase 1: rank tally (+ per-local-expert tally when EM-permute is enabled).
    // Passing &smem drives the warp-reduce of rank counts into smem.warp_rank_sums.
    extract_lsa_ranks_meta<LSA_TEAM_SIZE, NUM_MASK_WORDS, USE_TOPK_IDX, OVERFLOW_DROP>(
        input_routing_map,
        token_rank_mask,
        rdma_to_attn_map,
        rdma_to_attn_map_wo_drop,
        g,
        num_of_tokens_per_rank,
        experts_per_rank,
        lsa_team,
        local_rank,
        em_top_k,
        &smem);

    if constexpr (ENABLE_EM_PERMUTE) {
        extract_local_experts_meta<EXPERTS_PER_RANK, USE_TOPK_IDX>(
            input_routing_map, smem, g, lsa_team, local_rank, em_top_k);
    }

    __syncthreads();

    // Cross-block prefixes: ranks (predecessor-only) + experts (predecessor +
    // grand total for padded bases, EM-permute only).
    cross_block_prefix_scan_ranks<NUM_THREADS_PER_BLOCK, NUM_OF_WARPS_PER_BLOCK, LSA_TEAM_SIZE>(
        smem,
        tmp,
        blockIdx.x);
    if constexpr (ENABLE_EM_PERMUTE) {
        cross_block_prefix_scan_experts<NUM_THREADS_PER_BLOCK, NUM_OF_WARPS_PER_BLOCK, NUM_OF_BLOCKS>(
            smem, expert_scan_tmp, experts_per_rank, blockIdx.x);
    }
    __syncthreads();

    init_warp_rank_prefixes<NUM_OF_WARPS_PER_BLOCK, LSA_TEAM_SIZE>(smem);

    if constexpr (ENABLE_EM_PERMUTE) {
        // Padded per-expert zone bases from grand totals; block 0 publishes the
        // global EM offset arrays. Every block computes expert_base locally.
        em_populate_cnt_tensors<EM_OUT_T>(
            smem,
            experts_per_rank,
            em_alignment,
            em_internal_offsets,
            em_padded_out_counts,
            em_out_offsets,
            em_out_offsets_has_total,
            em_actual_counts_out,
            recv_total_counter,
            out_is_int64,
            max_recv_tokens_per_rank,
            allow_overflow_drop,
            false,
            0);

        // Seed per-warp expert prefixes: block predecessor prefix + earlier warps.
        init_warp_expert_prefixes<NUM_OF_WARPS_PER_BLOCK>(smem, experts_per_rank);
    }
    __syncthreads();

    // Phase 1's overflow verdict (smem.overflow_flag), read after the sync above so
    // it's visible to every thread. Gates Phase 2's delivered-count tally: on
    // non-overflowing calls delivered == assigned, so this stays false and Phase 2
    // does no extra work beyond the pre-existing baseline.
    bool overflow_this_call = false;
    if constexpr (ENABLE_EM_PERMUTE) {
        overflow_this_call = (smem.overflow_flag[0] != 0);
    }

    // Phase 2: single token pass -> FLAT recv slots + FLAT LERM (+ EM slots).
    assign_recv_slots<NUM_RANK_TILES, LSA_TEAM_SIZE, NUM_MASK_WORDS, ENABLE_PER_EXPERT_COUNTS, ENABLE_EM_PERMUTE,
                      USE_TOPK_IDX, EXPERTS_PER_RANK>(
        input_routing_map,
        sparse_to_dense_map,
        token_rank_mask,
        local_expert_routing_map,
        num_of_tokens_for_experts,
        recv_total_counter,
        smem,
        g,
        num_of_tokens_per_rank,
        experts_per_rank,
        lsa_team,
        local_rank,
        out_is_int64,
        max_recv_tokens_per_rank,
        allow_overflow_drop,
        rdma_to_attn_map,
        token_to_recv_slot,
        flat2em_slot_map,
        em_top_k,
        recv_slot_to_src,
        em_top_k,
        srcpos_map,
        overflow_this_call);

    if constexpr (ENABLE_PER_EXPERT_COUNTS) {
        __syncthreads();
        for (int e = threadIdx.x; e < experts_per_rank; e += NUM_THREADS_PER_BLOCK) {
            int32_t block_count = smem.expert_counts[e];
            if (block_count > 0) atomicAdd(per_expert_token_counts + e, block_count);
        }
    }

    // Drop mode: em_actual_counts_out (Phase 1's assigned count) can overstate what
    // Phase 2 actually delivered, since FLAT-level drop cuts a suffix of some
    // experts' hit sequences after Phase 1 already ran. em_populate_cnt_tensors
    // already seeded em_actual_counts_out to 0 for this call; tally each block's
    // delivered count into it so the pad-fill kernels (which read
    // em_actual_counts_out) cover exactly the dropped rows instead of relying on
    // a blanket zero-init of recv_x.
    if constexpr (ENABLE_EM_PERMUTE) {
        if (overflow_this_call) {
            // All warps must finish their write_local_routing atomicAdds into
            // smem.expert_delivered_local before this block's tally reads it.
            __syncthreads();
            reduce_delivered_counts<NUM_THREADS_PER_BLOCK>(smem, experts_per_rank, em_actual_counts_out);
        }
    }

    // Inter-LSA-team fan-out only exists with >1 team; for a single team it is a
    // runtime no-op, and the divisor (NUM_LSA_TEAMS - 1) is 0 at compile time.
    if constexpr (NUM_LSA_TEAMS > 1) {
        fill_attn_to_rdma<NUM_LSA_TEAMS, NUM_THREADS_PER_BLOCK, NUM_OF_BLOCKS, LSA_TEAM_SIZE>(
            input_routing_map,
            attn_to_rdma_map,
            g,
            num_of_tokens_per_rank,
            experts_per_rank,
            lsa_team,
            local_rank);
    }
}

// EM-layout pre-scan: produces only what em_scan_kernel (see ht_ep_adapter.cu)
// and the rest of the EM pipeline still need from the global routing bitmap --
// the per-token rank mask, rdma_to_attn_map (filled by extract_lsa_ranks_meta), and
// attn_to_rdma_map. The FLAT-only prefix scan / sparse_to_dense / per-expert
// counts are skipped entirely.
template <int NUM_THREADS_PER_BLOCK, int NUM_OF_BLOCKS, int NUM_LSA_TEAMS, int LSA_TEAM_SIZE, bool OVERFLOW_DROP>
__device__ __forceinline__ void scan_impl_em(
    const uint8_t* input_routing_map,
    bool* rdma_to_attn_map,
    bool* rdma_to_attn_map_wo_drop,
    bool* attn_to_rdma_map,
    rank_mask_t<(LSA_TEAM_SIZE + 63) / 64>* token_rank_mask,
    const int lsa_team,
    const int local_rank,
    const int num_of_tokens_per_rank,
    const int experts_per_rank) {
    static_assert(
        LSA_TEAM_SIZE <= EM_S2D_MAX_RANKS,
        "em_s2d_pack rank field is 10 bits; LSA team size must fit in 1024");

    constexpr int NUM_MASK_WORDS = (LSA_TEAM_SIZE + 63) / 64;

    const scan_geometry_t g = compute_scan_geometry<NUM_THREADS_PER_BLOCK, NUM_OF_BLOCKS, NUM_LSA_TEAMS, LSA_TEAM_SIZE>(
        num_of_tokens_per_rank,
        experts_per_rank);

    // EM pre-pass: no smem argument -> rank sums are skipped; only token_rank_mask
    // and rdma_to_attn_map are produced.
    extract_lsa_ranks_meta<LSA_TEAM_SIZE, NUM_MASK_WORDS, /*USE_TOPK_IDX=*/false, OVERFLOW_DROP>(
        input_routing_map,
        token_rank_mask,
        rdma_to_attn_map,
        rdma_to_attn_map_wo_drop,
        g,
        num_of_tokens_per_rank,
        experts_per_rank,
        lsa_team,
        local_rank,
        /*num_topk=*/0,      // unused on the bitmap path (USE_TOPK_IDX = false)
        /*smem=*/nullptr);   // no FLAT warp-reduce here

    // Inter-LSA-team fan-out only exists with >1 team; for a single team it is a
    // runtime no-op, and the divisor (NUM_LSA_TEAMS - 1) is 0 at compile time.
    if constexpr (NUM_LSA_TEAMS > 1) {
        fill_attn_to_rdma<NUM_LSA_TEAMS, NUM_THREADS_PER_BLOCK, NUM_OF_BLOCKS, LSA_TEAM_SIZE>(
            input_routing_map,
            attn_to_rdma_map,
            g,
            num_of_tokens_per_rank,
            experts_per_rank,
            lsa_team,
            local_rank);
    }
}

// Parameter packs for the scan JIT entries. Non-templated so the host can build
// them once without knowing LSA_TEAM_SIZE at compile time; the JIT-emitted
// wrappers reinterpret_cast token_rank_mask to rank_mask_t<(LSA_TEAM_SIZE+63)/64>*
// before calling the corresponding scan_impl.
struct scan_flat_kernel_param_t {
    const uint8_t* input_routing_map;
    tmp_state_t* tmp;
    int32_t* sparse_to_dense_map;
    bool* rdma_to_attn_map;
    bool* rdma_to_attn_map_wo_drop;
    bool* attn_to_rdma_map;
    void* token_rank_mask;
    int32_t* num_of_tokens_for_experts;
    bool* local_expert_routing_map;
    int32_t* per_expert_token_counts;
    int lsa_team;
    int local_rank;
    int num_of_tokens_per_rank;
    int experts_per_rank;
    void* recv_total_counter;
    bool out_is_int64;
    int max_recv_tokens_per_rank;
    bool allow_overflow_drop;     // NCCL_EP_OVERFLOW_DROP: drop overflowing tokens instead of trapping.
    int32_t* token_to_recv_slot;  // em-permute scratch; null otherwise.

    // ---- EM-permute fusion outputs (scan_impl_flat<ENABLE_EM_PERMUTE=true> only; null on FLAT path) ----
    // When these are wired, scan_flat also produces what em_scan_kernel used to
    // build on the em-permute path, so em_scan_kernel can be skipped entirely.
    tmp_state_t* expert_scan_tmp;        // [num_of_blocks * experts_per_rank] decoupled-scan state
    int32_t* flat2em_slot_map;       // [num_recv, em_top_k] FLAT recv slot -> EM slot(s)
    int em_top_k;                    // width of flat2em_slot_map inner dim
    int em_alignment;                // per-expert zone padding multiple (>=1)
    int64_t* em_internal_offsets;    // [experts_per_rank + 1] padded zone base + total
    // count and offset datatypes are templated
    void* em_padded_out_counts;
    void* em_out_offsets;
    bool em_out_offsets_has_total;   // em_out_offsets has experts_per_rank + 1 entries
    int32_t* em_actual_counts_out;   // [experts_per_rank] unpadded per-expert counts

    // ---- Pull dispatch output (null unless pull is enabled) ----
    int32_t* recv_slot_to_src;       // [num_recv] recv slot -> global source token id
    int32_t* srcpos_map;             // [num_recv, em_top_k] source top-k position of each hit (pull topk_idx)
};

struct scan_em_kernel_param_t {
    const uint8_t* input_routing_map;
    bool* rdma_to_attn_map;
    bool* rdma_to_attn_map_wo_drop;
    bool* attn_to_rdma_map;
    void* token_rank_mask;
    int lsa_team;
    int local_rank;
    int num_of_tokens_per_rank;
    int experts_per_rank;
};

struct build_em_tables_param_t {
    const uint8_t* input_routing_map;
    const uint64_t* token_rank_mask_words;
    int num_mask_words;
    int num_total_attn_tokens;
    int num_tokens_per_rank;
    int num_lsa_teams;
    int lsa_team;
    int local_rank;
    int s2d_inner_dim;
    int max_recv_tokens_per_rank;
    int em_alignment;
    int32_t* sparse_to_dense_map;
    // NCCL_EP_OVERFLOW_DROP: combine gate; non-null (only under drop) lets the
    // kernel clear it for fully-dropped send tokens. See allow_overflow_drop.
    bool*    rdma_to_attn_map;
    bool*    local_expert_routing_map;
    int32_t* num_tokens_for_experts;
    int64_t* em_internal_offsets;
    int32_t* em_padded_out_counts_i32;
    int64_t* em_padded_out_counts_i64;
    int32_t* em_out_offsets_i32;
    int64_t* em_out_offsets_i64;
    bool     em_out_offsets_has_total;  // em_out_offsets has experts_per_rank + 1 entries
    int32_t* em_actual_counts_out;
    int32_t* recv_total_counter_i32;
    int64_t* recv_total_counter_i64;
    bool     out_is_int64;
    int32_t* emuf_group_buf;
    int32_t* emuf_group_count;
    int      emuf_group_stride;
    int      emuf_max_groups;
    int32_t* gscratch;
    const int32_t* token_to_recv_slot;
    int32_t* flat2em_slot_map;
    int      em_top_k;
    // NCCL_EP_OVERFLOW_DROP: drop overflowing tokens instead of trapping.
    bool     allow_overflow_drop;
};

template<int MAX_EXPERTS_PER_RANK, int LSA_TEAM_SIZE>
__device__ void build_em_tables_impl(const build_em_tables_param_t& p) {
    namespace cg = cooperative_groups;
    extern __shared__ int32_t s_smem[];

    // MAX_EXPERTS_PER_RANK and LSA_TEAM_SIZE are JIT-baked template params.
    const int epr   = MAX_EXPERTS_PER_RANK;
    const int nrpn  = LSA_TEAM_SIZE;
    const int n_dle = nrpn * epr;
    // Byte-padded per LSA-team: row stride = per-team block * team count
    // (matches the producer and the FLAT/EM pre-scan geometry).
    const int local_per_lsa_bytes = ((nrpn * epr) + 7) / 8;
    const int packed_row_bytes = local_per_lsa_bytes * p.num_lsa_teams;

    int32_t* g_block_count = p.gscratch;

    // Matches the combine kernels' rdma_to_attn_map row padding (16 bools/LSA-team).
    const int rdma_to_attn_per_lsa_sz = rdma_to_attn_row_stride(p.num_tokens_per_rank);
    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    const int B         = blockIdx.x;
    const int N         = gridDim.x;
    const int s_warp_stride = n_dle;
    int32_t* s_warp_state = s_smem;
    int32_t* s_offsets    = s_smem + num_warps * n_dle;

    auto grid = cg::this_grid();

    const int tpb = (p.num_total_attn_tokens + N - 1) / N;
    const int bs  = B * tpb;
    const int be  = min(bs + tpb, p.num_total_attn_tokens);
    const int tpw = (be - bs + num_warps - 1) / num_warps;
    const int ws  = bs + warp * tpw;
    const int we  = min(ws + tpw, be);

    for (int i = tid; i < num_warps * n_dle; i += blockDim.x) s_warp_state[i] = 0;
    __syncthreads();

    const int n_local_bits_ph1  = nrpn * epr;
    const int n_local_words_ph1 = (n_local_bits_ph1 + 63) / 64;
    for (int tok = ws + lane; tok < we; tok += 32) {
        const uint64_t* mw = p.token_rank_mask_words + (size_t)tok * p.num_mask_words;
        const uint64_t mw0 = mw[0];
        const uint64_t mw1 = (p.num_mask_words >= 2) ? mw[1] : 0;
        if (mw0 == 0 && mw1 == 0) continue;
        const uint8_t* row = p.input_routing_map + (size_t)tok * packed_row_bytes
                           + (size_t)p.lsa_team * local_per_lsa_bytes;
        for (int wi = 0; wi < n_local_words_ph1; wi++) {
            const int word_bit_base = wi * 64;
            const int remaining = n_local_bits_ph1 - word_bit_base;
            const int word_bits = remaining >= 64 ? 64 : remaining;
            uint64_t s = nccl_ep::em_ld64(row, wi * 8);
            if (word_bits < 64) s &= (uint64_t{1} << word_bits) - 1;
            while (s) {
                const int b = __ffsll(static_cast<long long>(s)) - 1;
                atomicAdd(&s_warp_state[warp * s_warp_stride + word_bit_base + b], 1);
                s &= s - 1;
            }
        }
    }
    __syncthreads();

    for (int dle = tid; dle < n_dle; dle += blockDim.x) {
        int sum = 0;
        for (int w = 0; w < num_warps; w++) sum += s_warp_state[w * s_warp_stride + dle];
        g_block_count[(size_t)B * n_dle + dle] = sum;
    }

    grid.sync();

    for (int dle = tid; dle < n_dle; dle += blockDim.x) {
        int my_prefix = 0;
        int total = 0;
        for (int b = 0; b < N; b++) {
            const int c = g_block_count[(size_t)b * n_dle + dle];
            if (b < B) my_prefix += c;
            total += c;
        }
        s_offsets[dle] = total;
        int cum = my_prefix;
        for (int w = 0; w < num_warps; w++) {
            const int c = s_warp_state[w * s_warp_stride + dle];
            s_warp_state[w * s_warp_stride + dle] = cum;
            cum += c;
        }
    }
    __syncthreads();

    {
        const int align = (p.em_alignment > 1) ? p.em_alignment : 1;
        for (int d = warp; d < nrpn; d += num_warps) {
            if (lane == 0) {
                const bool write_em = (B == 0 && d == p.local_rank);
                int cum = 0;
                for (int k = 0; k < epr; k++) {
                    const int c = s_offsets[d * epr + k];
                    const int padded = (align > 1 && c > 0) ? ((c + align - 1) / align) * align : c;
                    s_offsets[d * epr + k] = cum;
                    if (write_em) {
                        // Drop policy: clamp reported counts to remaining budget. The slot
                        // geometry (s_offsets / cum, read by the emit phase) stays unchanged
                        // so kept-token slots still match.
                        int rep_actual = c;
                        int rep_padded = padded;
                        if (p.allow_overflow_drop) {
                            const int room = (cum < p.max_recv_tokens_per_rank)
                                                 ? (p.max_recv_tokens_per_rank - cum) : 0;
                            rep_actual = (c < room) ? c : room;
                            rep_padded = (padded < room) ? padded : room;
                        }
                        // Published zone base: clamp to capacity so post-capacity experts (which
                        // carry clamped count 0) don't advertise offsets past the recv buffer.
                        // The emit phase reads s_offsets, not these outputs, so slots are unaffected.
                        const int zone_base = (p.allow_overflow_drop && cum > p.max_recv_tokens_per_rank)
                                                  ? p.max_recv_tokens_per_rank : cum;
                        if (p.em_internal_offsets) p.em_internal_offsets[k] = zone_base;
                        if (p.em_actual_counts_out) p.em_actual_counts_out[k] = rep_actual;
                        if (p.out_is_int64) {
                            if (p.em_padded_out_counts_i64) p.em_padded_out_counts_i64[k] = (int64_t)rep_padded;
                            if (p.em_out_offsets_i64) p.em_out_offsets_i64[k] = (int64_t)zone_base;
                        } else {
                            if (p.em_padded_out_counts_i32) p.em_padded_out_counts_i32[k] = (int32_t)rep_padded;
                            if (p.em_out_offsets_i32) p.em_out_offsets_i32[k] = (int32_t)zone_base;
                        }
                    }
                    cum += padded;
                }
                const int true_total = cum;
                const bool overflow = true_total > p.max_recv_tokens_per_rank;
                if (overflow && !p.allow_overflow_drop) {
                    printf("build_em_tables: dest %d padded slots %d > "
                           "max_recv_tokens_per_rank %d; "
                           "increase ncclEpGroupConfig_t::max_recv_tokens_per_rank "
                           "or set overflow_policy = NCCL_EP_OVERFLOW_DROP\n",
                           d, true_total, p.max_recv_tokens_per_rank);
                    __trap();
                }
                if (write_em) {
                    // Clamp to capacity for internal processing; report true total externally.
                    const int kept_total = overflow ? p.max_recv_tokens_per_rank : true_total;
                    if (p.em_internal_offsets) p.em_internal_offsets[epr] = (int64_t)kept_total;
                    if (p.em_out_offsets_has_total) {
                        if (p.em_out_offsets_i64) {
                            p.em_out_offsets_i64[epr] = (int64_t)kept_total;
                        }
                        if (p.em_out_offsets_i32) {
                            p.em_out_offsets_i32[epr] = (int32_t)kept_total;
                        }
                    }
                    if (p.num_tokens_for_experts) *p.num_tokens_for_experts = (int32_t)kept_total;
                    if (p.out_is_int64) {
                        if (p.recv_total_counter_i64) *p.recv_total_counter_i64 = (int64_t)true_total;
                    } else {
                        if (p.recv_total_counter_i32) *p.recv_total_counter_i32 = (int32_t)true_total;
                    }
                }
            }
        }
    }
    __syncthreads();

    const int n_local_bits  = nrpn * epr;
    const int n_local_words = (n_local_bits + 63) / 64;
    const int num_tiles     = (we - ws + 31) / 32;
    const int epr_l2        = __ffs(epr) - 1;
    const int epr_mask      = epr - 1;
    for (int tile = 0; tile < num_tiles; tile++) {
        const int tok = ws + tile * 32 + lane;
        const bool valid = (tok < we);
        bool any_hit = false;
        if (valid) {
            const uint64_t* mw = p.token_rank_mask_words + (size_t)tok * p.num_mask_words;
            const uint64_t mw0 = mw[0];
            const uint64_t mw1 = (p.num_mask_words >= 2) ? mw[1] : 0;
            any_hit = (mw0 != 0) || (mw1 != 0);
        }

        const uint8_t* row_local = nullptr;
        int send_idx = 0;
        bool is_our_send = false;
        int src_lsa_team = 0;
        int src_local_id = 0;
        if (any_hit) {
            row_local = p.input_routing_map + (size_t)tok * packed_row_bytes
                      + (size_t)p.lsa_team * local_per_lsa_bytes;
            const int sgr = tok / p.num_tokens_per_rank;
            const int sn  = sgr / nrpn;
            const int slr = sgr % nrpn;
            const int lti = tok % p.num_tokens_per_rank;
            send_idx = sn * p.num_tokens_per_rank + lti;
            is_our_send = (slr == p.local_rank);
            src_lsa_team = sn;
            src_local_id = lti;
        }

        int my_packed_idx = 0;
        // Drop policy: whether any LSA-local slot for this send token survived.
        bool token_any_slot_kept = false;
        int primary_em_slot = -1;
        int n_local_sec = 0;
        int local_secondaries[MAX_EXPERTS_PER_RANK];

        int my_local_packed_idx = 0;
        int my_recv_s = -1;
        if (p.flat2em_slot_map && any_hit) {
            my_recv_s = p.token_to_recv_slot[tok];
        }

        for (int wi = 0; wi < n_local_words; wi++) {
            const int word_bit_base = wi * 64;
            const int remaining = n_local_bits - word_bit_base;
            const int word_bits = remaining >= 64 ? 64 : remaining;
            uint64_t my_slice = 0;
            if (any_hit) {
                my_slice = nccl_ep::em_ld64(row_local, wi * 8);
                if (word_bits < 64) my_slice &= (uint64_t{1} << word_bits) - 1;
            }
            const uint32_t any_lo = __reduce_or_sync(0xffffffff, (uint32_t)my_slice);
            const uint32_t any_hi = (word_bits > 32)
                ? __reduce_or_sync(0xffffffff, (uint32_t)(my_slice >> 32)) : 0u;
            uint64_t union_slice = ((uint64_t)any_hi << 32) | (uint64_t)any_lo;

            while (union_slice) {
                const int b = __ffsll(static_cast<long long>(union_slice)) - 1;
                const int dle = word_bit_base + b;
                const int d = dle >> epr_l2;
                const int le = dle & epr_mask;
                const bool my_hit = (my_slice >> b) & 1ull;
                const uint32_t mask = __ballot_sync(0xffffffff, my_hit);
                if (my_hit) {
                    const int within = __popc(mask & ((1u << lane) - 1u));
                    const int em_slot = s_offsets[dle] + s_warp_state[warp * s_warp_stride + dle] + within;
                    // Drop policy: slot at/above capacity would OOB recv buffer; mark dropped.
                    const bool dropped = p.allow_overflow_drop && slot_overflows(em_slot, p.max_recv_tokens_per_rank);
                    if (d == p.local_rank) {
                        if (p.local_expert_routing_map && !dropped) {
                            p.local_expert_routing_map[em_slot * epr + le] = true;
                        }
                        if (p.emuf_group_buf != nullptr && !dropped) {
                            if (primary_em_slot < 0) {
                                primary_em_slot = em_slot;
                            } else {
                                local_secondaries[n_local_sec++] = em_slot;
                            }
                        }
                        if (p.flat2em_slot_map && my_recv_s >= 0 &&
                            my_local_packed_idx < p.em_top_k) {
                            p.flat2em_slot_map[(size_t)my_recv_s * p.em_top_k + my_local_packed_idx] =
                                dropped ? -1 : em_slot;
                            my_local_packed_idx++;
                        }
                    }
                    if (is_our_send) {
                        if (p.sparse_to_dense_map) {
                            p.sparse_to_dense_map[(size_t)send_idx * p.s2d_inner_dim + my_packed_idx] =
                                dropped ? -1 : em_s2d_pack(d, em_slot);
                        }
                        if (!dropped) token_any_slot_kept = true;
                        my_packed_idx++;
                    }
                }
                if (lane == 0) {
                    s_warp_state[warp * s_warp_stride + dle] += __popc(mask);
                }
                union_slice &= union_slice - 1;
            }
        }

        if (p.flat2em_slot_map && my_recv_s >= 0) {
            for (int k = my_local_packed_idx; k < p.em_top_k; k++) {
                p.flat2em_slot_map[(size_t)my_recv_s * p.em_top_k + k] = -1;
            }
        }

        // Drop policy: clear combine gate for fully-dropped send tokens; em-permute delegates this to FLAT scan.
        if (p.allow_overflow_drop && p.rdma_to_attn_map != nullptr && p.sparse_to_dense_map != nullptr &&
            is_our_send && my_packed_idx > 0 && !token_any_slot_kept) {
            p.rdma_to_attn_map[src_lsa_team * rdma_to_attn_per_lsa_sz + src_local_id] = false;
        }

        if (p.emuf_group_buf != nullptr && n_local_sec > 0) {
            const int grp = atomicAdd(p.emuf_group_count, 1);
            if (grp >= p.emuf_max_groups) {
                __trap();
            }
            int32_t* row = p.emuf_group_buf + (size_t)grp * p.emuf_group_stride;
            row[0] = primary_em_slot;
            for (int s = 0; s < n_local_sec; s++) row[1 + s] = local_secondaries[s];
            if (1 + n_local_sec < p.emuf_group_stride) {
                row[1 + n_local_sec] = -1;
            }
        }
    }
}

} // namespace ht_common
