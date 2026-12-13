/*
 * Portions of this file are adapted from DeepEP (https://github.com/deepseek-ai/DeepEP).
 * Copyright (c) 2025 DeepSeek. Licensed under the MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include "nccl_device.h"
#include "device/ht_ep_adapter.cuh"
#include "device/ht_ep_configs.cuh"
#include "device/ht/unordered/ep_channel.cuh"
#include "common.hpp"
#include "jit/ht_combine_jit.cuh"
#include "jit/ht_dispatch_jit.cuh"
#include "jit/ht_lsa_sync_jit.cuh"
#include "jit/preprocess_jit.cuh"
#include "jit/ht_compact_prob_jit.cuh"
#include "ht_compact_prob.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

namespace nccl_ep {
namespace ht {

// ============================================================================
// Kernel: Convert sparse topk_idx to dense routing map
// ============================================================================
// cached_topk_idx mirrors topk_idx in its native width (int32 or int64).
template <typename TopkIdxT>
__global__ void convert_topk_to_routing_map_kernel(
    const TopkIdxT* __restrict__ topk_idx,    // [num_tokens, num_topk]
    uint8_t* __restrict__ routing_bitmap,     // [max_tokens, row_bytes] (byte-padded per team)
    int32_t* __restrict__ cached_topk_idx,    // [num_tokens, num_topk]; nullable (expert ids fit int32)
    int num_tokens,
    int max_tokens,                           // tail-zero bound (>= num_tokens)
    int num_topk,
    int experts_per_lsa_team,                 // = LSA_TEAM_SIZE * experts_per_rank
    int experts_per_lsa_team_packed,          // = ceil(experts_per_lsa_team / 8)
    int row_bytes                             // per-token stride = experts_per_lsa_team_packed * num_lsa_teams
) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= max_tokens) return;

    // Each thread exclusively owns its row -- no atomics needed.
    // Zero the row before OR-ing in bits; the caller does not pre-zero.
    // Threads for tail rows [num_tokens, max_tokens) zero and exit, so the
    // downstream ncclAllGather over max_tokens rows ships clean tail bytes.
    // Byte-padded per LSA-team: each team's experts occupy their own
    // ceil(experts_per_lsa_team/8)-byte block (bit = within-team local expert id).
    uint8_t* row = routing_bitmap + token * row_bytes;
    for (int b = 0; b < row_bytes; b++) row[b] = 0;
    if (token >= num_tokens) return;
    const TopkIdxT* in_row = topk_idx + token * num_topk;
    int32_t* out_row = cached_topk_idx ? cached_topk_idx + token * num_topk : nullptr;
    for (int k = 0; k < num_topk; k++) {
        TopkIdxT expert = in_row[k];
        if (out_row) out_row[k] = static_cast<int32_t>(expert);
        if (expert >= 0) {
            // Global expert id = team * experts_per_lsa_team + within-team local id.
            const int team = static_cast<int>(expert) / experts_per_lsa_team;
            const int loc  = static_cast<int>(expert) % experts_per_lsa_team;
            row[team * experts_per_lsa_team_packed + loc / 8] |= (1u << (loc % 8));
        }
    }
}

// ============================================================================
// Convert topk to bitmap routing map
// ============================================================================
template <typename TopkIdxT>
void convert_topk_to_routing_map(
    const TopkIdxT* topk_idx,
    uint8_t* routing_bitmap,
    int32_t* cached_topk_idx,
    int num_tokens,
    int max_tokens,
    int num_topk,
    int experts_per_lsa_team,
    int experts_per_lsa_team_packed,
    int row_bytes,
    cudaStream_t stream) {
    int block_size = 256;
    int grid_size = (max_tokens + block_size - 1) / block_size;

    convert_topk_to_routing_map_kernel<<<grid_size, block_size, 0, stream>>>(
        topk_idx,
        routing_bitmap,
        cached_topk_idx,
        num_tokens,
        max_tokens,
        num_topk,
        experts_per_lsa_team,
        experts_per_lsa_team_packed,
        row_bytes);
}

template void
convert_topk_to_routing_map<int32_t>(const int32_t*, uint8_t*, int32_t*, int, int, int, int, int, int, cudaStream_t);
template void
convert_topk_to_routing_map<int64_t>(const int64_t*, uint8_t*, int32_t*, int, int, int, int, int, int, cudaStream_t);

// ============================================================================
// Count-exchange path: per-destination-rank send-count histogram
// ============================================================================
// For each of this rank's tokens, count destinations into histograms: cnt_rank[r] = send count
// to dest rank r, cnt_expert[e] = send count to global expert e. Ranks are deduped per token, so
// a token hitting several experts on one dest rank counts once (rank-major dispatch sends one
// copy per dest rank).
template <typename TopkIdxT>
void build_count_metadata(
    const TopkIdxT* topk_idx,
    int32_t* cached_topk_idx,
    int num_tokens,
    int num_topk,
    int experts_per_rank,
    int num_world_dst_ranks,
    int num_experts,
    int32_t* cnt_rank,
    int32_t* cnt_expert,
    int tokens_per_chunk,
    int32_t* own_chunk_rank,
    int lsa_team_size,
    int num_lsa_teams,
    uint64_t* token_dst_rank_bitmap,
    int32_t* per_src_lteam_num_tokens,
    int my_lteam,
    bool* rdma_to_attn_map,
    int r2a_offset,
    int num_sms,
    cudaStream_t stream)
{
    EP_HOST_ASSERT(num_experts == experts_per_rank * num_world_dst_ranks &&
           "build_count_metadata: num_experts must equal experts_per_rank * num_world_dst_ranks");
    EP_HOST_ASSERT(cnt_expert && own_chunk_rank && token_dst_rank_bitmap && cached_topk_idx &&
           per_src_lteam_num_tokens && rdma_to_attn_map &&
           "build_count_metadata: required buffers must be non-null");
    EP_HOST_ASSERT(num_lsa_teams == 1 &&
           "build_count_metadata: count mode is single-LSA-team only (num_lsa_teams must be 1)");
    EP_HOST_ASSERT(num_world_dst_ranks == num_lsa_teams * lsa_team_size &&
           "build_count_metadata: num_world_dst_ranks must equal num_lsa_teams * lsa_team_size");
    int block = jit::kBuildCountMetadataBlockDim;
    int grid = nccl_ep::ceil_div(num_tokens, block);
    if (grid < 1) grid = 1;
    // Cap the grid at the scan preprocessing SM count; the kernel grid-strides over the rest.
    if (num_sms > 0 && grid > num_sms) grid = num_sms;
    const int cap = nccl_ep::align(num_world_dst_ranks, 64);   // 64,128,...,1024
    EP_HOST_ASSERT(cap >= 64 && cap <= 1024 && "num_world_dst_ranks exceeds 1024");

    ::ht_common::build_count_metadata_param_t param{};
    param.topk_idx                          = topk_idx;
    param.cached_topk_idx                   = cached_topk_idx;
    param.cnt_rank                          = cnt_rank;
    param.cnt_expert                        = cnt_expert;
    param.own_chunk_rank                    = own_chunk_rank;
    param.token_dst_rank_bitmap             = token_dst_rank_bitmap;
    param.per_src_lteam_num_tokens          = per_src_lteam_num_tokens;
    param.rdma_to_attn_map                  = rdma_to_attn_map;
    param.num_tokens                        = num_tokens;
    param.num_topk                          = num_topk;
    param.tokens_per_chunk                  = tokens_per_chunk;
    param.my_lteam                          = my_lteam;
    param.r2a_offset                        = r2a_offset;

    jit::launch_build_count_metadata_jit(
        cap, experts_per_rank, lsa_team_size, sizeof(TopkIdxT) == 8, param, grid, stream);
}

template void build_count_metadata<int32_t>(
    const int32_t*, int32_t*, int, int, int, int, int, int32_t*, int32_t*, int, int32_t*, int, int,
    uint64_t*, int32_t*, int, bool*, int, int, cudaStream_t);
template void build_count_metadata<int64_t>(
    const int64_t*, int32_t*, int, int, int, int, int, int32_t*, int32_t*, int, int32_t*, int, int,
    uint64_t*, int32_t*, int, bool*, int, int, cudaStream_t);

// ============================================================================
// Flat count-mode LERM populate (see launch_lerm_flat_copy in the header).
// One thread per kept recv slot: copies the slot's packed LERM row and, when the
// caller asked for per-expert counts, tallies the row's set bits per local expert
// (block-shared partials, one atomicAdd per expert per block). Rows at or beyond
// the device recv count were dropped (DROP) or never routed, so the tally is the
// delivered (post-drop) hit count.
// ============================================================================
__global__ void lerm_flat_copy_kernel(
    uint64_t* __restrict__ lerm_out,
    const uint64_t* __restrict__ lerm_in,
    const int32_t* __restrict__ num_recv_tokens_dev,
    int lerm_words,
    int experts_per_rank,
    int32_t* __restrict__ caller_counts) {
    extern __shared__ int32_t s_expert_hits[]; // [experts_per_rank], used when caller_counts
    if (caller_counts) {
        for (int e = threadIdx.x; e < experts_per_rank; e += blockDim.x) {
            s_expert_hits[e] = 0;
        }
        __syncthreads();
    }
    const int32_t num_recv = *num_recv_tokens_dev;
    for (int32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
         slot < num_recv;
         slot += gridDim.x * blockDim.x) {
        const size_t base = static_cast<size_t>(slot) * lerm_words;
        for (int w = 0; w < lerm_words; w++) {
            const uint64_t word = lerm_in[base + w];
            lerm_out[base + w] = word;
            if (caller_counts) {
                uint64_t bits = word;
                while (bits != 0) {
                    const int bit = __ffsll(static_cast<long long>(bits)) - 1;
                    // The producer only sets bits below experts_per_rank (see build_lerm).
                    EP_DEVICE_ASSERT(w * 64 + bit < experts_per_rank);
                    atomicAdd(&s_expert_hits[w * 64 + bit], 1);
                    bits &= bits - 1;
                }
            }
        }
    }
    if (caller_counts) {
        __syncthreads();
        for (int e = threadIdx.x; e < experts_per_rank; e += blockDim.x) {
            if (s_expert_hits[e] != 0) {
                atomicAdd(&caller_counts[e], s_expert_hits[e]);
            }
        }
    }
}

void launch_lerm_flat_copy(
    bool* lerm_out,
    const bool* lerm_in,
    const int32_t* num_recv_tokens_dev,
    int experts_per_rank,
    int max_recv_tokens,
    int32_t* caller_counts,
    cudaStream_t stream) {
    EP_HOST_ASSERT(lerm_out != nullptr && lerm_in != nullptr && num_recv_tokens_dev != nullptr &&
           "launch_lerm_flat_copy: required buffers must be non-null");
    const int lerm_words = nccl_ep::bit_words(experts_per_rank);
    constexpr int block_threads = 256;
    const int max_blocks = nccl_ep::ceil_div(max_recv_tokens, block_threads);
    const int grid = std::min(max_blocks, 65535);
    if (grid < 1) {
        return;
    }
    const size_t smem = caller_counts ? static_cast<size_t>(experts_per_rank) * sizeof(int32_t) : 0;
    lerm_flat_copy_kernel<<<grid, block_threads, smem, stream>>>(
        reinterpret_cast<uint64_t*>(lerm_out),
        reinterpret_cast<const uint64_t*>(lerm_in),
        num_recv_tokens_dev,
        lerm_words,
        experts_per_rank,
        caller_counts);
}

// ============================================================================
// compute_layout_info (unfused count path): reduces the world-AllGathered
// per-source count rows into this rank's per-expert recv counts and emits the
// caller layout tensors. Order-independent, so valid whether count mode's current
// single-LSA-team constraint holds or is later lifted to multiple LSA teams
// (multinode). Counts exclude dropped tokens; recv_total_counter reports the
// pre-drop total (same DROP contract as scan mode: em_populate_cnt_tensors).
// ============================================================================
template <typename EM_OUT_T>
__global__ void compute_layout_info_kernel(
    const int32_t* __restrict__ cached_cnt_rows,   // [num_src_ranks * (num_src_ranks + num_experts)]
    int num_src_ranks,
    int num_experts,
    int experts_per_rank,
    int my_rank,
    int em_alignment,
    int max_recv_tokens_per_rank,
    bool allow_overflow_drop,
    bool out_is_int64,
    int64_t* em_internal_offsets,     // [experts_per_rank + 1] handle expert_token_offsets
    EM_OUT_T* em_padded_out_counts,   // caller expert_counters
    EM_OUT_T* em_out_offsets,         // caller expert_offsets
    bool em_out_offsets_has_total,    // em_out_offsets has experts_per_rank + 1 entries
    int32_t* em_actual_counts_out,    // handle authoritative per-expert counts
    void* recv_total_counter,
    int32_t* num_tokens_for_experts,    // handle FLAT recv count (unpadded); nullable
    bool is_flat) {                     // Flat layout: no EM zones, budget/total use the rank-level count
    extern __shared__ int32_t s_raw[]; // [2 * experts_per_rank + 1]: expert_total | expert_base | overflow_flag
    ::ht_common::scan_flat_smem_t smem{};
    smem.expert_total = s_raw;
    smem.expert_base = s_raw + experts_per_rank;
    smem.overflow_flag = s_raw + 2 * experts_per_rank;
    const size_t row_ints = (size_t)num_src_ranks + (size_t)num_experts;
    // Unpadded FLAT recv total: sum this rank's per-rank block entry across all source
    // rows (matches the fused push-count path's num_recv_out; see dispatch_push_map_publish_outputs).
    // Only thread 0 computes it; em_populate_cnt_tensors reads it on thread 0 as well.
    int32_t tot = 0;
    if (threadIdx.x == 0) {
        for (int s = 0; s < num_src_ranks; s++) {
            tot += cached_cnt_rows[(size_t)s * row_ints + my_rank];
        }
        if (num_tokens_for_experts) {
            *num_tokens_for_experts =
                (allow_overflow_drop && tot > max_recv_tokens_per_rank) ? max_recv_tokens_per_rank : tot;
        }
    }
    for (int e = threadIdx.x; e < experts_per_rank; e += blockDim.x) {
        // my_rank is the world rank, so my experts are [my_rank*epr, ...) in the world-global
        // expert id space; this indexing holds whether count mode's current single-LSA-team
        // constraint holds or is later lifted to multiple LSA teams (multinode).
        const int ge = my_rank * experts_per_rank + e;
        int c = 0;
        // cached_cnt_rows: one row per source rank, each = [ per-rank counts (num_src_ranks) |
        // per-expert counts (num_experts) ]. Row s starts at s*row_ints; +num_src_ranks skips the
        // per-rank block and +ge indexes this expert in the per-expert block. Sum over all rows.
        for (int s = 0; s < num_src_ranks; s++)
            c += cached_cnt_rows[(size_t)s * row_ints + num_src_ranks + ge];
        smem.expert_total[e] = c;
    }
    __syncthreads();
    ::ht_common::em_populate_cnt_tensors<EM_OUT_T>(
        smem, experts_per_rank, em_alignment, em_internal_offsets,
        em_padded_out_counts, em_out_offsets, em_out_offsets_has_total, em_actual_counts_out,
        recv_total_counter, out_is_int64, max_recv_tokens_per_rank, allow_overflow_drop,
        is_flat, tot);
}

void compute_layout_info(
    const int32_t* cached_cnt_rows,
    int num_src_ranks,
    int num_experts,
    int experts_per_rank,
    int my_rank,
    int em_alignment,
    int max_recv_tokens_per_rank,
    bool allow_overflow_drop,
    bool out_is_int64,
    int64_t* em_internal_offsets,
    void* em_padded_out_counts,
    void* em_out_offsets,
    bool em_out_offsets_has_total,
    int32_t* em_actual_counts_out,
    void* recv_total_counter,
    int32_t* num_tokens_for_experts,
    bool is_flat,
    cudaStream_t stream)
{
    assert(num_experts == num_src_ranks * experts_per_rank);
    // One thread per local expert for the count reduction (up to 1024); the stride loop
    // still covers experts_per_rank > blockDim. The prefix-scan stays single-threaded.
    const int block = 1024;
    const size_t smem_bytes = ((size_t)2 * experts_per_rank + 1) * sizeof(int32_t);
    if (out_is_int64) {
        compute_layout_info_kernel<int64_t><<<1, block, smem_bytes, stream>>>(
            cached_cnt_rows, num_src_ranks, num_experts, experts_per_rank, my_rank,
            em_alignment, max_recv_tokens_per_rank, allow_overflow_drop, out_is_int64,
            em_internal_offsets, static_cast<int64_t*>(em_padded_out_counts),
            static_cast<int64_t*>(em_out_offsets), em_out_offsets_has_total, em_actual_counts_out, recv_total_counter,
            num_tokens_for_experts, is_flat);
    } else {
        compute_layout_info_kernel<int32_t><<<1, block, smem_bytes, stream>>>(
            cached_cnt_rows, num_src_ranks, num_experts, experts_per_rank, my_rank,
            em_alignment, max_recv_tokens_per_rank, allow_overflow_drop, out_is_int64,
            em_internal_offsets, static_cast<int32_t*>(em_padded_out_counts),
            static_cast<int32_t*>(em_out_offsets), em_out_offsets_has_total, em_actual_counts_out, recv_total_counter,
            num_tokens_for_experts, is_flat);
    }
}

// ============================================================================
// Convert topk to uint16 topk routing map (pull dispatch only)
// ============================================================================
// Alternative to the bitmap routing map: keep each token's top-k global expert
// ids in order (uint16), so the scan preserves the source top-k position of each
// hit (needed for correct pull weight scatter). Invalid/padding slots and tail
// rows [num_tokens, max_tokens) are filled with kTopkIdxInvalid so the AllGather
// over max_tokens rows ships clean tails.
template <typename TopkIdxT>
__global__ void pack_topk_idx_kernel(
    const TopkIdxT* __restrict__ topk_idx,     // [num_tokens, num_topk]
    uint16_t* __restrict__ topk_idx_u16,       // [max_tokens, num_topk]
    uint16_t* __restrict__ cached_topk_idx,    // [max_tokens, num_topk]; nullable
    int num_tokens,
    int max_tokens,                            // tail-fill bound (>= num_tokens)
    int num_topk) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= max_tokens) return;
    const size_t row_off = static_cast<size_t>(token) * num_topk;
    uint16_t* out = topk_idx_u16 + row_off;
    uint16_t* out_cache = cached_topk_idx ? cached_topk_idx + row_off : nullptr;
    if (token >= num_tokens) {
        for (int k = 0; k < num_topk; k++) {
            out[k] = kTopkIdxInvalid;
            if (out_cache) out_cache[k] = kTopkIdxInvalid;
        }
        return;
    }
    const TopkIdxT* in_row = topk_idx + row_off;
    for (int k = 0; k < num_topk; k++) {
        TopkIdxT expert = in_row[k];
        const uint16_t u = (expert >= 0) ? static_cast<uint16_t>(expert) : kTopkIdxInvalid;
        out[k] = u;
        if (out_cache) out_cache[k] = u;
    }
}

template <typename TopkIdxT>
void pack_topk_idx(
    const TopkIdxT* topk_idx,
    uint16_t* topk_idx_u16,
    uint16_t* cached_topk_idx,
    int num_tokens,
    int max_tokens,
    int num_topk,
    cudaStream_t stream) {
    int block_size = 256;
    int grid_size = (max_tokens + block_size - 1) / block_size;
    pack_topk_idx_kernel<<<grid_size, block_size, 0, stream>>>(
        topk_idx, topk_idx_u16, cached_topk_idx, num_tokens, max_tokens, num_topk);
}

template void pack_topk_idx<int32_t>(const int32_t*, uint16_t*, uint16_t*, int, int, int, cudaStream_t);
template void pack_topk_idx<int64_t>(const int64_t*, uint16_t*, uint16_t*, int, int, int, cudaStream_t);

// ============================================================================
// Pull-native metadata (gated by NCCL_EP_HT_AG_SCAN_MODE, see dispatch_pull_count_capable):
// count-row histogram + map build
// ============================================================================
// Shared-memory histogram budget of pack_topk_and_count_row_kernel.
// Derived from 32 KB (well under the static smem ceiling), expressed as an int count.
constexpr int kPackHistBudgetBytes = 32 * 1024;
constexpr int kPackHistMaxInts = kPackHistBudgetBytes / static_cast<int>(sizeof(int32_t));
__host__ __device__ inline bool s_hist_ints_fit(int num_experts, int n_ranks) {
    return num_experts + n_ranks <= kPackHistMaxInts;
}

// The count row is zeroed in-kernel. row_sync is the handle's [arrivals and departures | row zeroed], zero between
// launches: the first block to arrive zeroes the row and raises row_sync[1], every block waits for it before its
// first count, and the last block to leave resets both words. The zeroing block waits on nothing first, so no
// co-residency is needed.
template <bool FlatChunks>
__device__ __forceinline__ void count_row_zero_if_first(
    int32_t* row_sync, int32_t* cnt_rank, int32_t* cnt_expert, int32_t* chunk_counts, int n_ranks, int num_experts,
    int max_tokens) {
    __shared__ int s_first;
    if (threadIdx.x == 0) {
        s_first = atomicAdd(&row_sync[0], 1) == 0;
    }
    __syncthreads();
    if (!s_first) {
        return;
    }
    for (int i = threadIdx.x; i < n_ranks; i += blockDim.x) {
        cnt_rank[i] = 0;
    }
    for (int i = threadIdx.x; i < num_experts; i += blockDim.x) {
        cnt_expert[i] = 0;
    }
    if constexpr (FlatChunks) {
        const int chunk_ints = nccl_ep::ceil_div(max_tokens, kFlatMetadataChunkTokens) * n_ranks;
        for (int i = threadIdx.x; i < chunk_ints; i += blockDim.x) {
            chunk_counts[i] = 0;
        }
    }
    // The block's zeroes, then the flag (bar.sync, then a gpu-scope release).
    __syncthreads();
    if (threadIdx.x == 0) {
        nccl_ep::st_release_gpu_global(&row_sync[1], 1);
    }
}

// Block-uniform: returns once the count row is zeroed.
__device__ __forceinline__ void count_row_wait_zeroed(const int32_t* row_sync) {
    if (threadIdx.x == 0) {
        const long long start = clock64();
        while (nccl_ep::ld_acquire_global(&row_sync[1]) == 0) {
            if (clock64() - start > NUM_TIMEOUT_CYCLES) {
                printf("ncclEpUpdateHandle: count row zeroing timed out\n");
                __trap();
            }
        }
    }
    __syncthreads();
}

// Block-uniform, after the block's last count: the last block to leave resets row_sync for the next launch.
__device__ __forceinline__ void count_row_leave(int32_t* row_sync) {
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&row_sync[0], 1) == 2 * static_cast<int>(gridDim.x) - 1) {
        row_sync[0] = 0;
        row_sync[1] = 0;
    }
}

// Pack the handle-local top-k snapshot and accumulate its send-count histogram into the count row, which it zeroes.
template <typename TopkIdxT, bool FlatChunks>
__global__ void pack_topk_and_count_row_kernel(
    const TopkIdxT* __restrict__ topk_idx, uint16_t* __restrict__ topk_idx_u16, int num_tokens,
    int max_tokens, int num_topk, int experts_per_rank, int num_experts,
    int32_t* __restrict__ cnt_rank, int32_t* __restrict__ cnt_expert,
    int32_t* __restrict__ chunk_counts, int32_t* row_sync) {
    // Per-CTA histogram in shared memory ([cnt_expert(num_experts) | cnt_rank(nRanks)], sized by the launcher; empty
    // when it does not fit, then the counts go straight to global memory as before), flushed once per CTA.
    extern __shared__ int32_t s_hist[];
    const int n_ranks = (num_experts + experts_per_rank - 1) / experts_per_rank;
    count_row_zero_if_first<FlatChunks>(row_sync, cnt_rank, cnt_expert, chunk_counts, n_ranks, num_experts,
                                        max_tokens);
    const bool use_smem = s_hist_ints_fit(num_experts, n_ranks);
    // Without the smem histogram, and for the flat chunk counts, the token loop counts in global memory.
    const bool count_in_loop = !use_smem || FlatChunks;
    int32_t* const h_expert = use_smem ? s_hist : cnt_expert;
    int32_t* const h_rank = use_smem ? s_hist + num_experts : cnt_rank;
    if (use_smem) {
        for (int i = threadIdx.x; i < num_experts + n_ranks; i += blockDim.x) s_hist[i] = 0;
        __syncthreads();
    }
    if (count_in_loop) {
        count_row_wait_zeroed(row_sync);
    }
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int token = blockIdx.x * blockDim.x + threadIdx.x; token < max_tokens; token += stride) {
        const size_t row_off = static_cast<size_t>(token) * num_topk;
        uint16_t* out = topk_idx_u16 + row_off;
        if (token >= num_tokens) {
            for (int k = 0; k < num_topk; k++) out[k] = kTopkIdxInvalid;
            continue;
        }
        const TopkIdxT* in_row = topk_idx + row_off;
        unsigned long long seen[nccl_ep::bit_words(::ht_ep::kPullMaxLsaRanks)] = {0};
        for (int k = 0; k < num_topk; k++) {
            const TopkIdxT expert = in_row[k];
            // Validate before the uint16_t cast, else an out-of-range id can wrap into a valid one.
            const bool valid = expert >= 0 && expert < static_cast<TopkIdxT>(num_experts);
            const uint16_t u = valid ? static_cast<uint16_t>(expert) : kTopkIdxInvalid;
            out[k] = u;
            if (!valid) continue;
            atomicAdd(&h_expert[static_cast<int>(u)], 1);
            const int dr = static_cast<int>(u) / experts_per_rank;
            if (nccl_ep::test_bit(seen, dr)) continue;
            nccl_ep::set_bit(seen, dr);
            atomicAdd(&h_rank[dr], 1);
            if constexpr (FlatChunks) {
                atomicAdd(chunk_counts + static_cast<size_t>(token / kFlatMetadataChunkTokens) * n_ranks + dr, 1);
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        if (!count_in_loop) {
            count_row_wait_zeroed(row_sync);
        }
        for (int i = threadIdx.x; i < num_experts; i += blockDim.x)
            if (s_hist[i] != 0) atomicAdd(&cnt_expert[i], s_hist[i]);
        for (int i = threadIdx.x; i < n_ranks; i += blockDim.x)
            if (s_hist[num_experts + i] != 0) atomicAdd(&cnt_rank[i], s_hist[num_experts + i]);
    }
    count_row_leave(row_sync);
}

template <typename TopkIdxT>
void pack_topk_and_count_row(
    const TopkIdxT* topk_idx, uint16_t* topk_idx_u16, int num_tokens, int max_tokens, int num_topk,
    int experts_per_rank, int num_experts, int32_t* cnt_rank, int32_t* cnt_expert, int num_sms,
    cudaStream_t stream, int32_t* chunk_counts, int32_t* row_sync) {
    // Dynamic shared memory: one per-CTA histogram of num_experts + nRanks ints when it fits, else none.
    const int n_ranks = (num_experts + experts_per_rank - 1) / experts_per_rank;
    const bool use_smem_hist = s_hist_ints_fit(num_experts, n_ranks);
    const size_t smem = use_smem_hist
        ? static_cast<size_t>(num_experts + n_ranks) * sizeof(int32_t) : 0;
    // 128 threads for the smem-histogram path (lower register pressure); 256 for the global-atomic
    // fallback to preserve original thread count and avoid halving throughput on large histograms.
    int block = use_smem_hist ? 128 : 256;
    int grid = nccl_ep::ceil_div(max_tokens, block);
    if (grid < 1) grid = 1;
    if (num_sms > 0 && grid > num_sms) grid = num_sms;
    if (chunk_counts != nullptr) {
        pack_topk_and_count_row_kernel<TopkIdxT, true><<<grid, block, smem, stream>>>(
            topk_idx, topk_idx_u16, num_tokens, max_tokens, num_topk, experts_per_rank, num_experts,
            cnt_rank, cnt_expert, chunk_counts, row_sync);
    } else {
        pack_topk_and_count_row_kernel<TopkIdxT, false><<<grid, block, smem, stream>>>(
            topk_idx, topk_idx_u16, num_tokens, max_tokens, num_topk, experts_per_rank, num_experts,
            cnt_rank, cnt_expert, nullptr, row_sync);
    }
}

template void pack_topk_and_count_row<int32_t>(
    const int32_t*, uint16_t*, int, int, int, int, int, int32_t*, int32_t*, int, cudaStream_t, int32_t*, int32_t*);
template void pack_topk_and_count_row<int64_t>(
    const int64_t*, uint16_t*, int, int, int, int, int, int32_t*, int32_t*, int, cudaStream_t, int32_t*, int32_t*);

// ============================================================================
// Kernel: Convert sparse topk_weights to dense prob
// ============================================================================
template <typename TopkIdxT>
__global__ void sparse_to_dense_prob_kernel(
    const TopkIdxT* __restrict__ topk_idx,     // [num_tokens, topk]
    const float* __restrict__ topk_weights,    // [num_tokens, topk]
    float* __restrict__ dense_prob,            // [num_tokens, num_experts]
    int num_tokens,
    int num_topk,
    int num_experts) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int token = tid / num_topk;
    int k = tid % num_topk;

    if (token >= num_tokens) return;

    int64_t expert = static_cast<int64_t>(topk_idx[token * num_topk + k]);
    float weight = topk_weights[token * num_topk + k];

    // Scatter weight to the correct expert position
    if (expert >= 0 && expert < num_experts) {
        dense_prob[token * num_experts + expert] = weight;
    }
}

// ============================================================================
// Convert sparse to dense prob
// ============================================================================
template <typename TopkIdxT>
void sparse_to_dense_prob(
    const TopkIdxT* topk_idx,
    const float* topk_weights,
    float* dense_prob,
    int num_tokens,
    int num_topk,
    int num_experts,
    cudaStream_t stream) {
    if (num_tokens <= 0) return; // zero work; grid_size == 0 is an invalid launch config
    int total_elements = num_tokens * num_topk;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    sparse_to_dense_prob_kernel<<<grid_size, block_size, 0, stream>>>(
        topk_idx,
        topk_weights,
        dense_prob,
        num_tokens,
        num_topk,
        num_experts);
}

template void sparse_to_dense_prob<int32_t>(const int32_t*, const float*, float*, int, int, int, cudaStream_t);
template void sparse_to_dense_prob<int64_t>(const int64_t*, const float*, float*, int, int, int, cudaStream_t);

// FWD-only original-order weights with inline expert IDs.
template <typename TopkIdxT>
__device__ __forceinline__ uint16_t compact_valid_id(TopkIdxT id, int num_experts) {
    // Validate in the caller's original width BEFORE narrowing. Large int64
    // IDs must not alias real experts when truncated to uint16 or even int32.
    const int64_t wide = static_cast<int64_t>(id);
    return (wide >= 0 && wide < num_experts && wide < kCompactMaxExperts) ?
        static_cast<uint16_t>(wide) : kCompactInvalidExpert;
}

// Per-token FWD wire row (K = num_topk):
//   [K float32 weights][K uint16 global expert IDs][zero tail to 16 bytes]
// Weights and IDs retain the caller's top-k order. Padding rounds the complete
// row to 16 bytes; the ID field starts immediately after the K weights.
template <typename TopkIdxT>
__global__ void dispatch_prob_input_to_compact_kernel(
    const TopkIdxT* __restrict__ topk_idx,
    const float* __restrict__ topk_weights,
    float* __restrict__ wire_prob,
    size_t words, int num_topk, int num_experts, int wire_prob_floats) {
    // One writer per 32-bit output word, including two packed uint16 IDs per
    // ID word. No overlapping subword stores and no preceding memset.
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < words; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t token = i / wire_prob_floats;
        const int col = static_cast<int>(i % wire_prob_floats);
        const TopkIdxT* ids = topk_idx + token * num_topk;
        if (col < num_topk) {
            const bool valid = compact_valid_id(ids[col], num_experts) != kCompactInvalidExpert;
            wire_prob[i] = valid ? topk_weights[token * num_topk + col] : 0.0f;
        } else {
            const int k = 2 * (col - num_topk);
            // Bytes beyond K IDs are zero tail, not additional ID entries.
            const uint32_t lo = k < num_topk ? compact_valid_id(ids[k], num_experts) : 0;
            const uint32_t hi = k + 1 < num_topk ? compact_valid_id(ids[k + 1], num_experts) : 0;
            wire_prob[i] = __uint_as_float(lo | (hi << 16));
        }
    }
}

template <typename TopkIdxT>
void dispatch_prob_input_to_compact(
    const TopkIdxT* topk_idx, const float* topk_weights, float* wire_prob,
    int num_tokens, int num_topk, int num_experts, int wire_prob_floats, cudaStream_t stream) {
    assert(num_topk > 0 && num_topk <= kCompactMaxExperts &&
           num_experts > 0 && num_experts <= kCompactMaxExperts);
    assert(wire_prob_floats >= dispatch_compact_prob_row_floats(num_topk));
    if (num_tokens <= 0) return;
    const size_t words = static_cast<size_t>(num_tokens) * wire_prob_floats;
    constexpr int block_threads = 256;
    // CUDA grid.x supports up to INT_MAX blocks; grid-striding covers larger rows.
    const int grid = static_cast<int>(std::min<size_t>((words - 1) / block_threads + 1, INT_MAX));
    dispatch_prob_input_to_compact_kernel<<<grid, block_threads, 0, stream>>>(
        topk_idx, topk_weights, wire_prob, words, num_topk, num_experts, wire_prob_floats);
}

template void dispatch_prob_input_to_compact<int32_t>(const int32_t*, const float*, float*, int, int, int, int, cudaStream_t);
template void dispatch_prob_input_to_compact<int64_t>(const int64_t*, const float*, float*, int, int, int, int, cudaStream_t);

void dispatch_prob_compact_to_output(
    const float* wire_prob, const bool* local_expert_routing_map,
    void* wire_prob_pos,
    float* recv_topk_weights, int64_t* recv_topk_idx, int num_recv_tokens,
    const int32_t* num_recv_tokens_dev,
    int topk, int experts_per_rank, int wire_prob_floats, int global_expert_offset,
    ncclEpExpertIdKind_t recv_topk_idx_kind, bool expert_major, bool lerm_bitmap,
    const int64_t* expert_token_offsets, const int32_t* per_expert_counts_active,
    int32_t* flat_expert_ids, bool topk_order, cudaStream_t stream) {
    assert(topk > 0 && topk <= kCompactMaxExperts &&
           wire_prob_floats >= dispatch_compact_prob_row_floats(topk));
    assert(global_expert_offset >= 0 && experts_per_rank >= 0 &&
           static_cast<int64_t>(global_expert_offset) + experts_per_rank <= kCompactMaxExperts);
    assert(expert_major || recv_topk_idx_kind == NCCL_EP_EXPERT_ID_LOCAL ||
           recv_topk_idx_kind == NCCL_EP_EXPERT_ID_GLOBAL);
    if (num_recv_tokens <= 0) return;
    assert(wire_prob_pos != nullptr && recv_topk_weights != nullptr);
    assert(!expert_major || (expert_token_offsets != nullptr && per_expert_counts_active != nullptr));
    constexpr int block_threads = jit::kCompactProbOutputThreads;
    const int grid = (num_recv_tokens - 1) / block_threads + 1;
    compact_prob_output_param_t p{};
    p.wire_prob = wire_prob;
    p.local_expert_routing_map = local_expert_routing_map;
    p.wire_prob_pos = wire_prob_pos;
    p.recv_topk_weights = recv_topk_weights;
    p.recv_topk_idx = recv_topk_idx;
    p.num_recv_tokens = num_recv_tokens;
    p.num_recv_tokens_dev = num_recv_tokens_dev;
    p.topk = topk;
    p.experts_per_rank = experts_per_rank;
    p.wire_prob_floats = wire_prob_floats;
    p.global_expert_offset = global_expert_offset;
    p.recv_topk_idx_kind = recv_topk_idx_kind;
    p.expert_major = expert_major;
    p.lerm_bitmap = lerm_bitmap;
    p.expert_token_offsets = expert_token_offsets;
    p.per_expert_counts_active = per_expert_counts_active;
    p.flat_expert_ids = flat_expert_ids;
    jit::launch_compact_prob_output(grid, compact_prob_pos_bytes(topk) == sizeof(uint16_t),
                                   !topk_order, p, stream);
}

// ============================================================================
// Kernel: Convert sparse topk_weights to dense prob for combine input
// ============================================================================
// Used for combine backward pass. Uses local_expert_routing_map to determine
// which experts each token is routed to, matching the order from dispatch output.
// Each thread handles one token.
__global__ void sparse_to_dense_prob_combine_kernel(
    const float* __restrict__ topk_weights,           // [num_tokens, topk]
    const bool* __restrict__ local_expert_routing_map, // [num_tokens, experts_per_rank] (bitmap if lerm_bitmap)
    float* __restrict__ dense_prob,                   // [num_tokens, experts_per_lsa_team]
    int num_tokens,
    int num_topk,
    int experts_per_rank,
    int experts_per_lsa_team,
    int local_rank,
    bool lerm_bitmap) { // true only for count mode; scan mode passes false (bool-per-expert LERM)
    // TODO: switch all modes to the packed bitmap LERM and drop the bool-per-expert path.
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;

    // Count mode packs LERM as ceil(epr/64) u64 words per token; scan mode is one bool per expert.
    const int lerm_words = nccl_ep::bit_words(experts_per_rank);
    const uint64_t* lerm_bits = reinterpret_cast<const uint64_t*>(local_expert_routing_map);
    auto routed = [&](int e) -> bool {
        return lerm_bitmap ? nccl_ep::test_bit(lerm_bits + (size_t)token * lerm_words, e)
                           : local_expert_routing_map[(size_t)token * experts_per_rank + e];
    };

    // Scan local experts in order (matches dense_to_sparse_prob output order)
    int k_in = 0;
    for (int e = 0; e < experts_per_rank && k_in < num_topk; e++) {
        if (routed(e)) {
            // This expert is active for this token - take next weight from sparse input
            float weight = topk_weights[token * num_topk + k_in];

            // Place at correct position in dense matrix
            // Local expert e on local_rank maps to: local_rank * experts_per_rank + e
            int dense_idx = token * experts_per_lsa_team + local_rank * experts_per_rank + e;
            dense_prob[dense_idx] = weight;

            k_in++;
        }
    }
}

// ============================================================================
// Convert sparse to dense prob for combine input
// ============================================================================
void sparse_to_dense_prob_combine(
    const float* topk_weights,
    const bool* local_expert_routing_map,
    float* dense_prob,
    int num_tokens,
    int num_topk,
    int experts_per_rank,
    int experts_per_lsa_team,
    int local_rank,
    bool lerm_bitmap,
    cudaStream_t stream) {
    if (num_tokens <= 0) return; // zero work; grid_size == 0 is an invalid launch config
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;

    sparse_to_dense_prob_combine_kernel<<<grid_size, block_size, 0, stream>>>(
        topk_weights,
        local_expert_routing_map,
        dense_prob,
        num_tokens,
        num_topk,
        experts_per_rank,
        experts_per_lsa_team,
        local_rank,
        lerm_bitmap);
}

// ============================================================================
// Kernel: Convert sparse topk_weights to compact wire rows for combine input
// ============================================================================
// Forward decoding saved the source's original top-k column for each returned
// weight. Scatter independent gradients to those columns, without scanning
// experts or reconstructing sorted positions. The caller zeroes the wire row.
template <typename PosT>
__global__ void combine_prob_input_to_compact_kernel(
    const float* __restrict__ topk_weights, // [num_tokens, prob_stride]
    const PosT* __restrict__ wire_prob_pos, // same shape as topk_weights
    float* __restrict__ compact_prob,      // [num_tokens, prob_row_floats] (pre-zeroed)
    size_t entries,
    int prob_stride,
    int num_topk,
    int prob_row_floats) {
    constexpr PosT invalid_pos = static_cast<PosT>(-1);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < entries; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const PosT source_k = wire_prob_pos[i];
        // Do not read caller padding/DROP weights, which need not be initialized.
        if (source_k == invalid_pos) continue;
        EP_DEVICE_ASSERT(static_cast<int>(source_k) < num_topk);
        if (static_cast<int>(source_k) >= num_topk) continue;
        const size_t token = i / prob_stride;
        compact_prob[token * prob_row_floats + source_k] = topk_weights[i];
    }
}

void combine_prob_input_to_compact(
    const float* topk_weights,
    const void* wire_prob_pos,
    float* compact_prob,
    int num_tokens,
    int prob_stride,
    int num_topk,
    int prob_row_floats,
    cudaStream_t stream) {
    assert(num_topk > 0 && num_topk <= kCompactMaxExperts && prob_row_floats >= num_topk);
    assert(prob_stride == 1 || prob_stride == num_topk);
    if (num_tokens <= 0) return;
    assert(wire_prob_pos != nullptr);
    const size_t entries = static_cast<size_t>(num_tokens) * prob_stride;
    constexpr int block_threads = 256;
    // Clamp only to CUDA's grid.x limit; the kernel grid-strides over all entries.
    const int grid = static_cast<int>(std::min<size_t>((entries - 1) / block_threads + 1, INT_MAX));
    const auto launch = [&](auto tag) {
        using PosT = decltype(tag);
        combine_prob_input_to_compact_kernel<PosT><<<grid, block_threads, 0, stream>>>(
            topk_weights, static_cast<const PosT*>(wire_prob_pos), compact_prob,
            entries, prob_stride, num_topk, prob_row_floats);
    };
    if (compact_prob_pos_bytes(num_topk) == sizeof(uint8_t)) launch(uint8_t{});
    else launch(uint16_t{});
}

// ============================================================================
// Kernel: Convert dense prob output to sparse format
// ============================================================================
// One thread per token. Output by layout:
//   FLAT/RM: recv_topk_weights[token, k_out] zero-filled tail; recv_topk_idx parallel.
//   EM:      recv_topk_weights[token] (single scalar; slot = (token, local_expert)); recv_topk_idx unused.
// recv_topk_idx numbering: per-rank local id when kind=LOCAL (default), or
// wire-format global id (= global_expert_offset + local_expert) when kind=GLOBAL.
// kind must be resolved (no AUTO) by the host wrapper.
__global__ void dense_to_sparse_prob_kernel(
    const float* __restrict__ dense_prob,              // [num_recv_tokens, experts_per_lsa_team]
    const bool* __restrict__ local_expert_routing_map, // [num_recv_tokens, experts_per_rank]
    float* __restrict__ recv_topk_weights,             // EM: [N]; FLAT/RM: [N, topk]
    int64_t* __restrict__ recv_topk_idx,               // [num_recv_tokens, topk]; nullptr under EM
    int num_recv_tokens,
    const int32_t* num_recv_tokens_dev,
    int topk,
    int experts_per_rank,
    int experts_per_lsa_team,
    int local_rank,
    int global_expert_offset, // = group_rank * experts_per_rank; added to local id under GLOBAL
    ncclEpExpertIdKind_t recv_topk_idx_kind,
    bool expert_major,
    bool lerm_bitmap) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_recv_tokens || token >= *num_recv_tokens_dev) return;

    // Count mode packs LERM as ceil(epr/64) u64 words per token; scan mode is one bool per expert.
    const int lerm_words = nccl_ep::bit_words(experts_per_rank);
    const uint64_t* lerm_bits = reinterpret_cast<const uint64_t*>(local_expert_routing_map);
    auto routed = [&](int e) -> bool {
        return lerm_bitmap ? nccl_ep::test_bit(lerm_bits + (size_t)token * lerm_words, e)
                           : local_expert_routing_map[(size_t)token * experts_per_rank + e];
    };

    if (expert_major) {
    // Each slot has at most one matching local expert (the one defining the slot).
    // Write the single scalar weight at recv_topk_weights[token]; default 0.
        float weight = 0.0f;
        for (int e = 0; e < experts_per_rank; e++) {
            if (routed(e)) {
                int dense_idx = token * experts_per_lsa_team + local_rank * experts_per_rank + e;
                weight = dense_prob[dense_idx];
                break;
            }
        }
        recv_topk_weights[token] = weight;
        return;
    }

    int k_out = 0;

  // Caller must resolve AUTO before kernel launch -- the kernel only
  // understands LOCAL and GLOBAL.
    EP_DEVICE_ASSERT(recv_topk_idx_kind == NCCL_EP_EXPERT_ID_LOCAL || recv_topk_idx_kind == NCCL_EP_EXPERT_ID_GLOBAL);

  // Scan local experts (the ones this rank is responsible for)
    for (int e = 0; e < experts_per_rank && k_out < topk; e++) {
    // Check if this token is routed to expert e
        if (routed(e)) {
      // Numbering: LOCAL writes within-rank id e; GLOBAL adds the per-group offset.
            int64_t expert_id = (recv_topk_idx_kind == NCCL_EP_EXPERT_ID_GLOBAL) ?
                                    static_cast<int64_t>(global_expert_offset + e) :
                                    static_cast<int64_t>(e);

      // Get weight from dense output (indexed by local expert within LSA team)
            // dense_prob layout: [token, experts_per_lsa_team] where experts_per_lsa_team = experts_per_rank * ranks_per_lsa_team
            // Local rank's experts are at offset: local_rank * experts_per_rank
            int dense_idx = token * experts_per_lsa_team + local_rank * experts_per_rank + e;
            float weight = dense_prob[dense_idx];

            // Write outputs
            if (recv_topk_idx != nullptr) {
                recv_topk_idx[token * topk + k_out] = expert_id;
            }
            recv_topk_weights[token * topk + k_out] = weight;
            k_out++;
        }
    }

    // Zero-fill remaining topk slots if fewer than topk experts found
    for (; k_out < topk; k_out++) {
        if (recv_topk_idx != nullptr) {
            recv_topk_idx[token * topk + k_out] = -1; // Invalid expert marker
        }
        recv_topk_weights[token * topk + k_out] = 0.0f;
    }
}

// O(top_k) lookup from cached_topk_idx; k-slot order preserves FWD input.
template <typename TopkIdxT>
__global__ void dense_to_sparse_prob_combine_kernel(
    const float* __restrict__ dense_prob, // [num_tokens, num_experts]
    const TopkIdxT* __restrict__ cached_topk_idx, // [num_tokens, topk]
    float* __restrict__ combined_topk_weights, // [num_tokens, topk]
    int num_tokens,
    int topk,
    int num_experts) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;

    for (int k = 0; k < topk; k++) {
        int64_t e = static_cast<int64_t>(cached_topk_idx[token * topk + k]);
        float weight = (e >= 0 && e < num_experts) ? dense_prob[token * num_experts + e] : 0.0f;
        combined_topk_weights[token * topk + k] = weight;
    }
}

template <typename TopkIdxT>
void dense_to_sparse_prob_combine(
    const float* dense_prob,
    const TopkIdxT* cached_topk_idx,
    float* combined_topk_weights,
    int num_tokens,
    int topk,
    int num_experts,
    cudaStream_t stream) {
    if (num_tokens <= 0) return; // zero work; grid_size == 0 is an invalid launch config
    int block_size = 256;
    int grid_size = (num_tokens + block_size - 1) / block_size;

    dense_to_sparse_prob_combine_kernel<<<grid_size, block_size, 0, stream>>>(
        dense_prob,
        cached_topk_idx,
        combined_topk_weights,
        num_tokens,
        topk,
        num_experts);
}

template void dense_to_sparse_prob_combine<int32_t>(const float*, const int32_t*, float*, int, int, int, cudaStream_t);
template void dense_to_sparse_prob_combine<int64_t>(const float*, const int64_t*, float*, int, int, int, cudaStream_t);

// ============================================================================
// Dense to sparse prob
// ============================================================================
void dense_to_sparse_prob(
    const float* dense_prob,
    const bool* local_expert_routing_map,
    float* recv_topk_weights,
    int64_t* recv_topk_idx,
    int num_recv_tokens,
    const int32_t* num_recv_tokens_dev,
    int topk,
    int experts_per_rank,
    int experts_per_lsa_team,
    int local_rank,
    int global_expert_offset,
    ncclEpExpertIdKind_t recv_topk_idx_kind,
    bool expert_major,
    bool lerm_bitmap,
    cudaStream_t stream) {
    if (num_recv_tokens <= 0) return; // zero work; grid_size == 0 is an invalid launch config
    int block_size = 256;
    int grid_size = (num_recv_tokens + block_size - 1) / block_size;

    dense_to_sparse_prob_kernel<<<grid_size, block_size, 0, stream>>>(
        dense_prob,
        local_expert_routing_map,
        recv_topk_weights,
        recv_topk_idx,
        num_recv_tokens,
        num_recv_tokens_dev,
        topk,
        experts_per_rank,
        experts_per_lsa_team,
        local_rank,
        global_expert_offset,
        recv_topk_idx_kind,
        expert_major,
        lerm_bitmap);
}

// ============================================================================
// Call metadata preprocessing
// ============================================================================
ncclResult_t call_metadata_preprocessing(
    const uint8_t* global_routing_map,
    int32_t* sparse_to_dense_map,
    bool* rdma_to_attn_map,
    bool* rdma_to_attn_map_wo_drop,
    bool* attn_to_rdma_map,
    void* token_rank_mask,
    int32_t* num_tokens_for_experts,
    bool* local_expert_routing_map,
    int32_t* per_expert_token_counts,
    void* ranks_scan_tmp,
    int lsa_team,
    int local_rank,
    int num_tokens_per_rank,
    int num_lsa_teams,
    int lsa_team_size,
    int experts_per_rank,
    bool expert_major,
    int64_t* internal_offsets,
    void* padded_out_counts,
    void* out_offsets,
    bool out_offsets_has_total,
    size_t alignment,
    int32_t* actual_counts_out,
    int s2d_inner_dim,
    void* recv_total_counter,
    bool out_is_int64,
    int max_recv_tokens_per_rank,
    int32_t* emuf_group_buf,
    int32_t* emuf_group_count,
    int emuf_group_stride,
    int emuf_max_groups,
    int num_blocks,
    void* scan_gscratch,
    bool em_permute,
    int32_t* token_to_recv_slot,
    int32_t* flat2em_slot_map,
    int em_top_k,
    bool allow_overflow_drop,
    // Pull dispatch: recv slot -> global source token id. Null unless pull is enabled.
    int32_t* recv_slot_to_src,
    // Pull dispatch: source top-k position of each hit (parallel to flat2em).
    int32_t* srcpos_map,
    // Pull dispatch: order-preserving uint16 topk routing map + gate. When use_topk_idx
    // is set, the em-permute scan consumes global_topk_idx instead of the bitmap.
    const uint16_t* global_topk_idx,
    bool use_topk_idx,
    cudaStream_t stream) {
    if (expert_major && per_expert_token_counts == nullptr) {
        std::fprintf(stderr, "[nccl_ep] EXPERT_MAJOR remap requires per_expert_token_counts != nullptr\n");
        return ncclInvalidArgument;
    }
    if (expert_major && scan_gscratch == nullptr) {
        std::fprintf(stderr, "[nccl_ep] EM scan requires scan_gscratch != nullptr\n");
        return ncclInvalidArgument;
    }

    constexpr int NUM_THREADS_PER_BLOCK = NCCL_EP_HT_NUM_THREADS_PER_BLOCK_PREPROCESSING;
    const int NUM_OF_BLOCKS = num_blocks;
    constexpr int NUM_OF_WARPS_PER_BLOCK_SCAN = NUM_THREADS_PER_BLOCK / 32;

    if (expert_major) {
        // The EM scan's gscratch is the shared ep_workspace (NUM_WORKSPACE_BYTES).
        // Verify the selected path's requirement fits before using it.
        const size_t gscratch_needed =
            get_em_scan_gscratch_size(lsa_team_size, experts_per_rank, NUM_OF_BLOCKS, em_permute);
        if (gscratch_needed > NUM_WORKSPACE_BYTES) {
            std::fprintf(stderr,
                         "[nccl_ep] EM scan gscratch (%zu B) exceeds ep_workspace (%zu B) for "
                         "lsa_team_size=%d experts_per_rank=%d num_sms=%d local_permute=%d\n",
                         gscratch_needed, static_cast<size_t>(NUM_WORKSPACE_BYTES), lsa_team_size,
                         experts_per_rank, NUM_OF_BLOCKS, static_cast<int>(em_permute));
            return ncclInvalidUsage;
        }

        if (em_permute) {
            const size_t preprocessing_tmp_sz = NUM_OF_BLOCKS * lsa_team_size * sizeof(::ht_common::tmp_state_t);
            CUDA_CHECK(cudaMemsetAsync(ranks_scan_tmp, 0, preprocessing_tmp_sz, stream));

            // The shared gscratch (ep_workspace, fit-checked above) doubles as the
            // fused scan's per-expert decoupled-scan state; gscratch_needed is its
            // exact byte size on the local-permute path.
            auto* expert_scan_tmp = reinterpret_cast<::ht_common::tmp_state_t*>(scan_gscratch);
            CUDA_CHECK(cudaMemsetAsync(expert_scan_tmp, 0, gscratch_needed, stream));

            // Rank region + EM-permute region; sized by the single scan_flat_smem_t layout.
            const int dynamic_smem_bytes = static_cast<int>(::ht_common::scan_flat_smem_t::byte_size(
                NUM_OF_WARPS_PER_BLOCK_SCAN, lsa_team_size, experts_per_rank,
                /*has_expert_counts=*/false, /*has_em_permute=*/true));

            ::ht_common::scan_flat_kernel_param_t sp{};
            sp.input_routing_map =
                use_topk_idx ? reinterpret_cast<const uint8_t*>(global_topk_idx) : global_routing_map;
            sp.tmp = reinterpret_cast<::ht_common::tmp_state_t*>(ranks_scan_tmp);
            sp.sparse_to_dense_map = sparse_to_dense_map;
            sp.rdma_to_attn_map = rdma_to_attn_map;
            sp.rdma_to_attn_map_wo_drop = rdma_to_attn_map_wo_drop;
            sp.attn_to_rdma_map = attn_to_rdma_map;
            sp.token_rank_mask = token_rank_mask;
            // Initialize Flat parameters
            sp.num_of_tokens_for_experts = num_tokens_for_experts;
            sp.local_expert_routing_map = local_expert_routing_map;
            sp.per_expert_token_counts = nullptr; // unused for Expert-major path
            sp.lsa_team = lsa_team;
            sp.local_rank = local_rank;
            sp.num_of_tokens_per_rank = num_tokens_per_rank;
            sp.experts_per_rank = experts_per_rank;
            sp.recv_total_counter = recv_total_counter;
            sp.out_is_int64 = out_is_int64;
            sp.max_recv_tokens_per_rank = max_recv_tokens_per_rank;
            sp.allow_overflow_drop = allow_overflow_drop;
            sp.token_to_recv_slot = nullptr;  // not needed: recv slot known at emit
            // EM-permute outputs.
            sp.expert_scan_tmp = expert_scan_tmp;
            sp.flat2em_slot_map = flat2em_slot_map;
            sp.em_top_k = em_top_k;
            sp.em_alignment = static_cast<int>(alignment);
            sp.em_internal_offsets = internal_offsets;
            // dtype (int32/int64) is a template parameter
            sp.em_padded_out_counts = padded_out_counts;
            sp.em_out_offsets = out_offsets;
            sp.em_out_offsets_has_total = out_offsets_has_total;
            sp.em_actual_counts_out = actual_counts_out;
            // Pull dispatch: inverse recv-slot map (null unless pull is enabled).
            sp.recv_slot_to_src = recv_slot_to_src;
            sp.srcpos_map = srcpos_map;
            jit::launch_scan_flat(
                NUM_THREADS_PER_BLOCK,
                NUM_OF_BLOCKS,
                num_lsa_teams,
                lsa_team_size,
                experts_per_rank,
                /*enable_per_expert_counts=*/false,
                /*enable_em_permute=*/true,
                out_is_int64,
                use_topk_idx,
                sp.rdma_to_attn_map_wo_drop != nullptr,
                sp,
                dynamic_smem_bytes,
                stream);

            (void)s2d_inner_dim;
            (void)emuf_group_buf;
            (void)emuf_group_count;
            (void)emuf_group_stride;
            (void)emuf_max_groups;
            (void)token_to_recv_slot;
            return ncclSuccess;
        } else {
            // nvlink_dup / local_dup EM path: produce only the per-token rank mask + RDMA/attn
            // maps in the scan, then let em_scan_kernel build S2D / LERM / em offsets.
            ::ht_common::scan_em_kernel_param_t sp;
            sp.input_routing_map = global_routing_map;
            sp.rdma_to_attn_map = rdma_to_attn_map;
            sp.rdma_to_attn_map_wo_drop = rdma_to_attn_map_wo_drop;
            sp.attn_to_rdma_map = attn_to_rdma_map;
            sp.token_rank_mask = token_rank_mask;
            sp.lsa_team = lsa_team;
            sp.local_rank = local_rank;
            sp.num_of_tokens_per_rank = num_tokens_per_rank;
            sp.experts_per_rank = experts_per_rank;

            jit::launch_scan_em(
                NUM_THREADS_PER_BLOCK, NUM_OF_BLOCKS, num_lsa_teams, lsa_team_size,
                sp.rdma_to_attn_map_wo_drop != nullptr, sp,
                stream);
        }

        const int num_mask_words = nccl_ep::bit_words(lsa_team_size);
        const int num_total_attn_tokens = num_tokens_per_rank * lsa_team_size * num_lsa_teams;
        launch_build_em_tables(
            global_routing_map,
            token_rank_mask,
            num_mask_words,
            num_total_attn_tokens,
            num_tokens_per_rank,
            lsa_team_size,
            experts_per_rank,
            num_lsa_teams,
            lsa_team,
            local_rank,
            s2d_inner_dim,
            max_recv_tokens_per_rank,
            static_cast<int>(alignment),
            // em-permute: scan_flat_kernel already wrote the unified s2d in
            // FLAT shape; suppress em_scan_kernel's EM-shape writes.
            em_permute ? nullptr : sparse_to_dense_map,
            // Combine gate: em_scan_kernel clears it for fully-dropped send tokens
            // in the non-permute path (where it owns the s2d); the null s2d above
            // disables the clear under em-permute, leaving the gate to the FLAT scan.
            rdma_to_attn_map,
            // em-permute: scan_flat_kernel already wrote the unified FLAT LERM;
            // suppress em_scan_kernel's EM-shape writes.
            em_permute ? nullptr : local_expert_routing_map,
            // em-permute: num_tokens_for_experts already holds FLAT num_recv.
            em_permute ? nullptr : num_tokens_for_experts,
            internal_offsets,
            padded_out_counts,
            out_offsets,
            out_offsets_has_total,
            actual_counts_out,
            recv_total_counter,
            out_is_int64,
            emuf_group_buf,
            emuf_group_count,
            emuf_group_stride,
            emuf_max_groups,
            static_cast<int32_t*>(scan_gscratch),
            NUM_OF_BLOCKS,
            em_permute ? token_to_recv_slot : nullptr,
            em_permute ? flat2em_slot_map : nullptr,
            em_permute ? em_top_k : 0,
            allow_overflow_drop,
            stream);
        return ncclSuccess;
    }

    // FLAT path.
    if (per_expert_token_counts != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(per_expert_token_counts, 0, experts_per_rank * sizeof(int32_t), stream));
    }

    const size_t preprocessing_tmp_sz = NUM_OF_BLOCKS * lsa_team_size * sizeof(::ht_common::tmp_state_t);
    CUDA_CHECK(cudaMemsetAsync(ranks_scan_tmp, 0, preprocessing_tmp_sz, stream));

    // Rank region (+ optional per-expert counts); sized by the single scan_flat_smem_t layout.
    const int dynamic_smem_bytes = static_cast<int>(::ht_common::scan_flat_smem_t::byte_size(
        NUM_OF_WARPS_PER_BLOCK_SCAN, lsa_team_size, experts_per_rank,
        /*has_expert_counts=*/per_expert_token_counts != nullptr, /*has_em_permute=*/false));

    ::ht_common::scan_flat_kernel_param_t sp{};
    sp.input_routing_map = use_topk_idx ? reinterpret_cast<const uint8_t*>(global_topk_idx) : global_routing_map;
    sp.tmp = reinterpret_cast<::ht_common::tmp_state_t*>(ranks_scan_tmp);
    sp.sparse_to_dense_map = sparse_to_dense_map;
    sp.rdma_to_attn_map = rdma_to_attn_map;
    sp.rdma_to_attn_map_wo_drop = rdma_to_attn_map_wo_drop;
    sp.attn_to_rdma_map = attn_to_rdma_map;
    sp.token_rank_mask = token_rank_mask;
    sp.num_of_tokens_for_experts = num_tokens_for_experts;
    sp.local_expert_routing_map = local_expert_routing_map;
    sp.per_expert_token_counts = per_expert_token_counts;
    sp.lsa_team = lsa_team;
    sp.local_rank = local_rank;
    sp.num_of_tokens_per_rank = num_tokens_per_rank;
    sp.experts_per_rank = experts_per_rank;
    sp.recv_total_counter = recv_total_counter;
    sp.out_is_int64 = out_is_int64;
    sp.max_recv_tokens_per_rank = max_recv_tokens_per_rank;
    sp.allow_overflow_drop = allow_overflow_drop;
    sp.token_to_recv_slot = nullptr;
    sp.em_top_k = em_top_k; // top-k row stride for uint16 routing, including flat pull
    sp.recv_slot_to_src = recv_slot_to_src;
    sp.srcpos_map = srcpos_map;

    jit::launch_scan_flat(
        NUM_THREADS_PER_BLOCK,
        NUM_OF_BLOCKS,
        num_lsa_teams,
        lsa_team_size,
        experts_per_rank,
        per_expert_token_counts != nullptr,
        /*enable_em_permute=*/false,
        out_is_int64,
        use_topk_idx,
        sp.rdma_to_attn_map_wo_drop != nullptr,
        sp,
        dynamic_smem_bytes,
        stream);

    // Suppress unused-parameter warnings for EM-only outputs.
    (void)internal_offsets;
    (void)padded_out_counts;
    (void)out_offsets;
    (void)out_offsets_has_total;
    (void)actual_counts_out;
    (void)alignment;
    (void)s2d_inner_dim;
    (void)scan_gscratch;
    return ncclSuccess;
}

size_t get_preprocessing_scan_tmp_size(int num_blocks, int lsa_team_size) {
    return static_cast<size_t>(num_blocks) * lsa_team_size * sizeof(::ht_common::tmp_state_t);
}

size_t get_rank_mask_elem_size(int lsa_team_size) {
    return nccl_ep::bit_words(lsa_team_size) * sizeof(uint64_t);
}


void launch_build_em_tables(
    const uint8_t* input_routing_map,
    const void* token_rank_mask,
    int num_mask_words,
    int num_total_attn_tokens,
    int num_tokens_per_rank,
    int lsa_team_size,
    int experts_per_rank,
    int num_lsa_teams,
    int lsa_team,
    int local_rank,
    int s2d_inner_dim,
    int max_recv_tokens_per_rank,
    int em_alignment,
    int32_t* sparse_to_dense_map,
    bool* rdma_to_attn_map,
    bool* local_expert_routing_map,
    int32_t* num_tokens_for_experts,
    int64_t* em_internal_offsets,
    void* em_padded_out_counts,
    void* em_out_offsets,
    bool em_out_offsets_has_total,
    int32_t* em_actual_counts_out,
    void* recv_total_counter,
    bool out_is_int64,
    int32_t* emuf_group_buf,
    int32_t* emuf_group_count,
    int emuf_group_stride,
    int emuf_max_groups,
    int32_t* gscratch,
    int num_sms,
    const int32_t* token_to_recv_slot,
    int32_t* flat2em_slot_map,
    int em_top_k,
    bool allow_overflow_drop,
    cudaStream_t stream) {
    if (num_total_attn_tokens <= 0 || lsa_team_size <= 0 || experts_per_rank <= 0) return;
    assert((experts_per_rank & (experts_per_rank - 1)) == 0 && "experts_per_rank must be a power of two");
    assert(num_mask_words >= 1 && num_mask_words <= 2 && "lsa_team_size must be <= 128");
    assert(num_sms > 0 && "launch_build_em_tables requires num_sms > 0");
    const int n_dle = lsa_team_size * experts_per_rank;

    constexpr int kNumWarps = jit::kBuildEmTablesBlockDim / 32;
    const size_t smem_bytes = static_cast<size_t>(kNumWarps + 1) * n_dle * sizeof(int32_t);

    ::ht_common::build_em_tables_param_t p{};
    p.input_routing_map        = input_routing_map;
    p.token_rank_mask_words    = static_cast<const uint64_t*>(token_rank_mask);
    p.num_mask_words           = num_mask_words;
    p.num_total_attn_tokens    = num_total_attn_tokens;
    p.num_tokens_per_rank      = num_tokens_per_rank;
    p.num_lsa_teams            = num_lsa_teams;
    p.lsa_team                = lsa_team;
    p.local_rank               = local_rank;
    p.s2d_inner_dim            = s2d_inner_dim;
    p.max_recv_tokens_per_rank = max_recv_tokens_per_rank;
    p.em_alignment             = em_alignment;
    p.sparse_to_dense_map      = sparse_to_dense_map;
    // Drop policy: em_scan owns the combine gate here; pass the map only when
    // dropping is enabled so the device side clears it for fully-dropped tokens.
    p.rdma_to_attn_map         = allow_overflow_drop ? rdma_to_attn_map : nullptr;
    p.local_expert_routing_map = local_expert_routing_map;
    p.num_tokens_for_experts   = num_tokens_for_experts;
    p.em_internal_offsets      = em_internal_offsets;
    p.em_padded_out_counts_i32 = out_is_int64 ? nullptr : static_cast<int32_t*>(em_padded_out_counts);
    p.em_padded_out_counts_i64 = out_is_int64 ? static_cast<int64_t*>(em_padded_out_counts) : nullptr;
    p.em_out_offsets_i32       = out_is_int64 ? nullptr : static_cast<int32_t*>(em_out_offsets);
    p.em_out_offsets_i64       = out_is_int64 ? static_cast<int64_t*>(em_out_offsets) : nullptr;
    p.em_out_offsets_has_total   = em_out_offsets_has_total;
    p.em_actual_counts_out     = em_actual_counts_out;
    p.recv_total_counter_i32   = out_is_int64 ? nullptr : static_cast<int32_t*>(recv_total_counter);
    p.recv_total_counter_i64   = out_is_int64 ? static_cast<int64_t*>(recv_total_counter) : nullptr;
    p.out_is_int64             = out_is_int64;
    p.emuf_group_buf           = emuf_group_buf;
    p.emuf_group_count         = emuf_group_count;
    p.emuf_group_stride        = emuf_group_stride;
    p.emuf_max_groups          = emuf_max_groups;
    p.gscratch                 = gscratch;
    p.token_to_recv_slot       = token_to_recv_slot;
    p.flat2em_slot_map         = flat2em_slot_map;
    p.em_top_k                 = em_top_k;
    p.allow_overflow_drop      = allow_overflow_drop;

    jit::launch_build_em_tables_jit(experts_per_rank, lsa_team_size, p, static_cast<int>(smem_bytes),
                                    num_sms, stream);
}

size_t get_em_scan_gscratch_size(int lsa_team_size, int experts_per_rank, int num_sms, bool is_local_permute) {
    assert(num_sms > 0);
    if (is_local_permute) {
        // Fused em-permute scan: per-expert decoupled-scan state for the assigned-count
        // reduction (expert_scan_tmp), [num_sms * experts_per_rank] tmp_state_t
        // (independent of nrpn). The drop-mode post-drop delivered count is tallied
        // straight into em_actual_counts_out (atomicAdd), so it needs no scratch.
        return static_cast<size_t>(num_sms) * experts_per_rank * sizeof(::ht_common::tmp_state_t);
    }
    // em_scan_kernel (kLocalDup / nvlink_dup path): block_count[num_sms][nrpn*epr] int32.
    return static_cast<size_t>(num_sms) * lsa_team_size * experts_per_rank * sizeof(int32_t);
}

int env_or_default(const ncclEpEnvVar* var, int default_value) {
    if (var == nullptr || !var->is_set) return default_value;
    return var->value.ul <= static_cast<unsigned long>(INT_MAX) ? static_cast<int>(var->value.ul) : 0;
}

// Result of fitting the dispatch SMEM config to the device limit.
struct dispatch_smem_fit_t {
    int num_pipelines;
    int num_of_stages;  // total stages (== num_pipelines * stages_per_pipeline)
    size_t smem_size;
    bool feasible;
};

// Choose (pipelines, total stages) that fit within the SMEM budget.
//
// Uses the bilinear coefficients (size = fixed + P*per_pipeline + S*per_stage,
// rounded to 128B) to solve for the stage count directly -- no binary search.
//   - Any env-pinned value is honored exactly and never reduced.
//   - Pipelines are scanned from the requested count down to 1 (skipped when
//     env-pinned); each candidate uses the most stages that fit, capped at the
//     requested target and floored at min_stages_per_pipeline per pipeline.
//   - Among feasible candidates the one wasting the least SMEM wins; ties favor
//     more pipelines (the scan starts high and only a strictly larger footprint
//     replaces the incumbent).
static dispatch_smem_fit_t choose_dispatch_smem_config(
    const ::ht_ep::disp_smem_cost_t& terms,
    size_t budget,
    int target_stages,
    bool stages_fixed,
    int target_pipelines,
    bool pipelines_fixed,
    int min_stages_per_pipeline,
    int max_pipelines) {
    dispatch_smem_fit_t best{0, 0, 0, false};
    const int hi_p = pipelines_fixed ? target_pipelines : std::min(target_pipelines, max_pipelines);
    const int lo_p = pipelines_fixed ? target_pipelines : 1;

    for (int P = hi_p; P >= lo_p && P >= 1; --P) {
        int stages = 0;
        if (stages_fixed) {
            // Env-pinned stage count: use exactly, only if it is valid for this P.
            if (target_stages % P != 0 || target_stages / P < min_stages_per_pipeline) continue;
            stages = target_stages;
        } else {
            // Largest stages-per-pipeline within budget, capped at the target.
            // smem <= budget  <=>  pre-round sum <= (budget rounded down to 128B).
            const size_t base = terms.fixed + static_cast<size_t>(P) * terms.per_pipeline;
            const size_t budget_presum = budget & ~static_cast<size_t>(127);
            if (terms.per_stage == 0 || base > budget_presum) continue;
            const size_t spp_by_budget =
                (budget_presum - base) / (static_cast<size_t>(P) * terms.per_stage);
            const int spp = static_cast<int>(
                std::min<size_t>(spp_by_budget, static_cast<size_t>(target_stages / P)));
            if (spp < min_stages_per_pipeline) continue;
            stages = spp * P;
        }
        const size_t smem = ::ht_ep::calc_disp_smem(terms, P, stages);
        if (smem > budget) continue;
        if (!best.feasible || smem > best.smem_size) {
            best = dispatch_smem_fit_t{P, stages, smem, true};
        }
    }
    return best;
}

// Result of fitting the combine SMEM config to the device limit.
struct combine_smem_fit_t {
    int num_pipelines;
    int num_of_stages_g2s;
    int num_of_stages_s2g;
    size_t smem_size;
    bool feasible;
};

// Choose (pipelines, g2s stages, s2g stages) that fit within the SMEM budget.
//
// Combine performs accumulation, so it prioritizes keeping the pipeline count:
// unlike dispatch there is NO min-waste search across pipeline counts. The scan
// starts at the requested pipeline count and the FIRST value that admits a fit
// wins; a lower count is tried only when the current one cannot fit even at the
// minimum stage depth. Within a pipeline count, both stage axes are capped at
// their requested targets and reduced to fit, shaving G2S first (the deeper
// buffer) and only then S2G. Any env-pinned value is honored exactly.
static combine_smem_fit_t choose_combine_smem_config(
    const ::ht_ep::comb_smem_cost_t& cost,
    size_t budget,
    int req_g2s, bool g2s_fixed,
    int req_s2g, bool s2g_fixed,
    int req_pipelines, bool pipelines_fixed,
    int min_stages_per_pipeline,
    int red_warps) {
    combine_smem_fit_t best{0, 0, 0, 0, false};
    const size_t budget_presum = budget & ~static_cast<size_t>(127);

    // Largest multiple of P in [.., hi] whose axis contribution (var * unit)
    // keeps the footprint within budget while the other axis holds `other_bytes`.
    // May return a value below the caller's lo, signalling "does not fit".
    auto max_multiple = [&](int hi, size_t unit, size_t other_bytes, int P) -> int {
        if (cost.fixed + other_bytes > budget_presum) return -1;
        if (unit == 0) return hi;  // this axis is free -> take the cap
        const size_t room = budget_presum - cost.fixed - other_bytes;
        const int by_budget = static_cast<int>(std::min<size_t>(static_cast<size_t>(hi), room / unit));
        return (by_budget / P) * P;  // round down to a multiple of P
    };

    for (int P = req_pipelines; P >= 1; --P) {
        if (pipelines_fixed && P != req_pipelines) break;
        if (red_warps % P != 0) continue;  // pipelines must divide the reduction warps
        // Pinned stages must be a multiple of this P to be usable.
        if (g2s_fixed && req_g2s % P != 0) continue;
        if (s2g_fixed && req_s2g % P != 0) continue;

        const int g2s_hi = g2s_fixed ? req_g2s : (req_g2s / P) * P;
        const int s2g_hi = s2g_fixed ? req_s2g : (req_s2g / P) * P;
        const int g2s_lo = g2s_fixed ? req_g2s : P * min_stages_per_pipeline;
        const int s2g_lo = s2g_fixed ? req_s2g : P * min_stages_per_pipeline;
        if (g2s_hi < g2s_lo || s2g_hi < s2g_lo) continue;

        // Reduce G2S first, holding S2G at its cap; if even the minimum G2S with
        // full S2G overflows, pin G2S at its minimum and reduce S2G instead.
        int g2s = max_multiple(g2s_hi, cost.per_g2s_stage,
                               static_cast<size_t>(s2g_hi) * cost.per_s2g_stage, P);
        int s2g = s2g_hi;
        if (g2s < g2s_lo) {
            g2s = g2s_lo;
            s2g = max_multiple(s2g_hi, cost.per_s2g_stage,
                               static_cast<size_t>(g2s_lo) * cost.per_g2s_stage, P);
            if (s2g < s2g_lo) continue;  // infeasible for this pipeline count
        }
        const size_t smem = ::ht_ep::calc_comb_smem(cost, g2s, s2g);
        if (smem > budget) continue;
        best = combine_smem_fit_t{P, g2s, s2g, smem, true};
        break;  // first (highest) feasible pipeline count wins
    }
    return best;
}

// ============================================================================
// Dispatch wrapper implementation
// ============================================================================

// Helper to populate the fixed-size dispatch parameter fields from DispatchParams.
template <typename TOKEN_DATA_TYPE>
::ht_ep::dispatch_kernel_param_base_t<TOKEN_DATA_TYPE> build_dispatch_param_base(const DispatchParams& params) {
    ::ht_ep::dispatch_kernel_param_base_t<TOKEN_DATA_TYPE> kp{};
    // Model configuration
    kp.hidden_dim = params.hidden_dim;
    kp.experts_per_rank = params.experts_per_rank;
    kp.ranks_per_lsa_team = params.lsa_team_size;
    kp.compact_prob = params.compact_prob;
    kp.wire_prob_floats = params.wire_prob_floats;
    // User input buffers
    kp.attn_input_token = reinterpret_cast<const TOKEN_DATA_TYPE*>(params.attn_input_token);
    kp.attn_input_prob = params.attn_input_prob;
    kp.attn_input_token_scaling_factor = static_cast<const uint8_t*>(params.attn_input_scaling_factor);

    // Metadata and sync flags
    kp.rdma_to_attn_map = params.rdma_to_attn_map;
    kp.attn_to_rdma_map = params.attn_to_rdma_map;
    kp.sparse_to_dense_map = params.sparse_to_dense_map;
    kp.s2d_inner_dim = params.s2d_inner_dim;
    kp.pad_actual_counts = params.pad_actual_counts;
    kp.pad_expert_token_offsets = params.pad_expert_token_offsets;
    kp.pad_alignment = params.pad_alignment;
    kp.expected_gin_flag_val = params.expected_gin_flag_val;
    kp.expected_lsa_flag_val = params.expected_lsa_flag_val;
    kp.expected_tail_signal_val = params.expected_tail_signal_val;
    kp.gin_G2S_flags = params.gin_G2S_flags;
    kp.lsa_S2G_flags = params.lsa_S2G_flags;
    kp.dispatch_grid_barrier_counter = params.dispatch_grid_barrier_counter;

    // Runtime config
    kp.local_rank = params.local_rank;
    kp.lsa_team = params.lsa_team;
    kp.num_of_tokens_per_rank = params.tokens_per_lsa;
    kp.work_tokens_per_rank = params.work_tokens_per_rank;
    kp.local_dup_enabled = (params.local_dup_num_sms > 0);
    kp.guard_enabled = params.guard_enabled;
    kp.max_recv_tokens_per_rank = params.max_recv_tokens_per_rank;

    // Count-exchange in-kernel s2d build.
    kp.dispatch_push_count.active = params.dispatch_push_count.active;
    kp.dispatch_push_count.own_row = params.dispatch_push_count.own_row;
    kp.dispatch_push_count.cached_cnt_rows = params.dispatch_push_count.cached_cnt_rows;
    kp.dispatch_push_count.fused_meta_dispatch = params.dispatch_push_count.fused_meta_dispatch;
    kp.dispatch_push_count.s2d_out = params.dispatch_push_count.s2d_out;
    kp.dispatch_push_count.published_offset = params.dispatch_push_count.published_offset;
    kp.dispatch_push_count.per_src_lteam_chunk_rank = params.dispatch_push_count.per_src_lteam_chunk_rank;
    kp.dispatch_push_count.cached_topk_idx = params.dispatch_push_count.cached_topk_idx;
    kp.dispatch_push_count.num_recv_out = params.dispatch_push_count.num_recv_out;
    kp.dispatch_push_count.per_src_lteam_num_tokens = params.dispatch_push_count.per_src_lteam_num_tokens;
    kp.dispatch_push_count.num_topk = params.dispatch_push_count.num_topk;
    kp.dispatch_push_count.num_src_ranks = params.dispatch_push_count.num_src_ranks;
    kp.dispatch_push_count.lsa_team_size = params.dispatch_push_count.lsa_team_size;
    kp.dispatch_push_count.token_dst_rank_bitmap = params.dispatch_push_count.token_dst_rank_bitmap;
    kp.dispatch_push_count.recv_tables_ptrs = params.dispatch_push_count.recv_tables_ptrs;
    kp.dispatch_push_count.recv_max_slots = params.dispatch_push_count.recv_max_slots;
    kp.dispatch_push_count.allow_overflow_drop = params.dispatch_push_count.allow_overflow_drop;
    kp.dispatch_push_count.expert_token_offsets_out = params.dispatch_push_count.expert_token_offsets_out;
    kp.dispatch_push_count.per_expert_counts_out = params.dispatch_push_count.per_expert_counts_out;
    kp.dispatch_push_count.caller_offsets = params.dispatch_push_count.caller_offsets;
    kp.dispatch_push_count.caller_offsets_has_total = params.dispatch_push_count.caller_offsets_has_total;
    kp.dispatch_push_count.caller_counts = params.dispatch_push_count.caller_counts;
    kp.dispatch_push_count.caller_recv_total = params.dispatch_push_count.caller_recv_total;
    kp.dispatch_push_count.caller_out_is_int64 = params.dispatch_push_count.caller_out_is_int64;
    kp.dispatch_push_count.em_alignment = params.dispatch_push_count.em_alignment;
    kp.dispatch_push_count.is_flat = params.dispatch_push_count.is_flat;

    // Pass device communicator and windows
    kp.dcomm = params.dcomm;
    kp.token_window = params.nccl_token_window;
    kp.prob_window = params.nccl_prob_window;
    kp.sf_window = params.nccl_sf_window;
    kp.dest_window = params.nccl_internal_window;
    kp.num_ctx_per_comm = params.num_ctx_per_comm;
    kp.gin_base_ptr = params.gin_base_ptr;
    // Use offsets relative to gin_base_ptr
    kp.mr_info = {
        .attn_input_token_offset = params.mr_info.attn_input_token_offset,
        .attn_input_prob_offset = params.mr_info.attn_input_prob_offset,
        .attn_input_scaling_factor_offset = params.mr_info.attn_input_scaling_factor_offset,
        // Batched staging parameters (packed layout)
        .gin_send_staging_offset = params.mr_info.gin_send_staging_offset,
        .gin_recv_staging_offset = params.mr_info.gin_recv_staging_offset,
        .guard_offset = params.mr_info.guard_offset,
        .bytes_per_entry = params.mr_info.bytes_per_entry,
        .max_tokens_per_dest = params.mr_info.max_tokens_per_dest,
        // Streaming signal parameters
        .signals_tail_base = params.mr_info.signals_tail_base,
        .num_max_rdma_chunked_send_tokens = params.mr_info.num_max_rdma_chunked_send_tokens
    };

    return kp;
}

template <typename TOKEN_DATA_TYPE>
std::vector<uint8_t> build_dispatch_arg_buffer(
    const ::ht_ep::dispatch_kernel_param_base_t<TOKEN_DATA_TYPE>& kp,
    const DispatchParams& params,
    bool unordered) {
    using ParamBase = ::ht_ep::dispatch_kernel_param_base_t<TOKEN_DATA_TYPE>;
    static_assert(sizeof(ParamBase) % alignof(void*) == 0);

    const size_t base_size = sizeof(ParamBase);
    const size_t token_offset = base_size;
    const size_t prob_offset = token_offset + params.lsa_team_size * sizeof(TOKEN_DATA_TYPE*);
    const size_t sf_offset = prob_offset + params.lsa_team_size * sizeof(float*);
    size_t total_size = sf_offset + params.lsa_team_size * sizeof(float*);
    // The unordered kernel takes rdma_to_attn_map_wo_drop as its second argument.
    const size_t wo_drop_offset = total_size;
    if (unordered) {
        total_size += sizeof(const bool*);
    }

    std::vector<uint8_t> arg(total_size);
    std::memcpy(arg.data(), &kp, sizeof(kp));

    auto* token_ptrs = reinterpret_cast<TOKEN_DATA_TYPE**>(arg.data() + token_offset);
    auto* prob_ptrs = reinterpret_cast<float**>(arg.data() + prob_offset);
    auto* sf_ptrs = reinterpret_cast<uint8_t**>(arg.data() + sf_offset);
    for (int i = 0; i < params.lsa_team_size; i++) {
        token_ptrs[i] = reinterpret_cast<TOKEN_DATA_TYPE*>(params.expert_output_token_ptrs[i]);
        prob_ptrs[i] = params.expert_output_prob_ptrs ? params.expert_output_prob_ptrs[i] : nullptr;
        sf_ptrs[i] = nullptr;
        if (params.expert_output_scaling_factor_ptrs) {
            sf_ptrs[i] = static_cast<uint8_t*>(params.expert_output_scaling_factor_ptrs[i]);
        }
    }
    if (unordered) {
        std::memcpy(arg.data() + wo_drop_offset, &params.rdma_to_attn_map_wo_drop, sizeof(const bool*));
    }

    return arg;
}

// Host dispatch launcher. The JIT source owns all device-kernel specialization;
// the host only asks ht_ep for the matching dynamic-SMEM size.
ncclResult_t dispatch_impl(
    const DispatchParams& params,
    int max_dispatch_tokens_per_rank,
    int num_tokens_per_chunk,
    int unordered_dispatch_tokens_per_batch,
    int num_lsa_teams,
    ncclEpPassDir_t pass_direction,
    int num_blocks,
    int max_dynamic_smem,
    int sf_bytes_per_token,
    const ncclEpEnvConfig* env,
    cudaStream_t stream,
    const DispatchKernelSpec& kernel_spec) {
    {
        // env is a required argument: callers pass &group->env, which is never null.
        assert(env != nullptr && "dispatch_impl requires a non-null env config");
        const bool forward_dispatch = (pass_direction == NCCL_EP_FWD_PASS);
        // The dispatch param/arg buffers are pointer-only (wire-width-invariant), so the
        // host packs with one fixed type; the JIT specializes the actual kernel by
        // token_dtype (dispatch_token_data_type_literal in launch_dispatch). No host-side
        // compile-time token-type switch is needed -- rely on the JIT.
        using TOKEN_DATA_TYPE = uint16_t;
        // TMA requires prob buffer (experts_per_lsa_team * sizeof(float)) to be 16B aligned
        // Check alignment at runtime now that experts_per_rank is dynamic
        const int experts_per_lsa_team = params.experts_per_rank * params.lsa_team_size;
        assert(
            (experts_per_lsa_team * sizeof(float)) % 16 == 0 && "experts_per_lsa_team must be multiple of 4 for TMA alignment");
        // 16B cp.async.bulk alignment for the S2D map fetch; matters when s2d_inner_dim < 4.
        assert(
            (static_cast<int64_t>(params.tokens_per_lsa) * params.s2d_inner_dim) % 4 == 0 &&
            "Dispatch S2D cp.async.bulk: num_tokens_per_rank * s2d_inner_dim must be a "
            "multiple of 4 (flat layout with lsa_team_size <= 3 requires even num_tokens_per_rank)");

        auto kp = build_dispatch_param_base<TOKEN_DATA_TYPE>(params);

        ::ht_ep::dispatch_config_t d_config{};
        d_config.num_of_stages = env_or_default(
            &env->dispatch_num_stages, NCCL_EP_HT_DISPATCH_STAGES);
        ::ht_ep::model_config_t d_model;
        d_config.num_pipelines = env_or_default(
            &env->dispatch_num_pipelines, NCCL_EP_HT_DISPATCH_PIPELINES);
        d_config.num_of_in_flight_s2g = NCCL_EP_HT_DISPATCH_IN_FLIGHT_S2G;
        d_config.num_of_tokens_per_chunk = num_tokens_per_chunk;
        d_config.num_of_blocks = num_blocks;
        d_config.forward_dispatch = forward_dispatch;
        d_config.sf_bytes_per_token = sf_bytes_per_token;
        d_config.s2d_inner_dim = kp.s2d_inner_dim;
        d_config.compact_prob = params.compact_prob;
        d_config.wire_prob_floats = params.wire_prob_floats;
        if (d_config.num_of_stages <= 0 || d_config.num_pipelines <= 0) {
            std::fprintf(stderr, "[nccl_ep] invalid dispatch config: stages=%d, pipelines=%d\n",
                         d_config.num_of_stages, d_config.num_pipelines);
            return ncclInvalidArgument;
        }

        d_model.hidden_dim = kp.hidden_dim;
        d_model.max_num_of_tokens_per_rank = max_dispatch_tokens_per_rank;
        d_model.num_of_experts_per_rank = kp.experts_per_rank;
        d_model.ranks_per_lsa_team = kp.ranks_per_lsa_team;
        d_model.num_lsa_teams = num_lsa_teams;

        // Requested config (env-pinned values are honored exactly, never reduced).
        const bool stages_from_env = env->dispatch_num_stages.is_set;
        const bool pipelines_from_env = env->dispatch_num_pipelines.is_set;
        const int requested_stages = d_config.num_of_stages;
        const int requested_pipelines = d_config.num_pipelines;
        const int requested_in_flight = d_config.num_of_in_flight_s2g;
        // Absolute floor: a pipeline needs at least this many stages for the FIFO
        // to make progress. The S2G-overlap requirement (stages/pipeline strictly
        // greater than in_flight_s2g) is layered on during fitting, but since
        // in_flight_s2g can itself be reduced, it does not gate validity here.
        constexpr int kMinStagesPerPipeline = 3;

        // A fully env-pinned config must be internally valid on its own -- the
        // fitter reshapes neither count, so it cannot fix a bad combination.
        if (stages_from_env && pipelines_from_env &&
            (requested_stages % requested_pipelines != 0 ||
             requested_stages / requested_pipelines < kMinStagesPerPipeline)) {
            std::fprintf(
                stderr,
                "[nccl_ep] invalid dispatch config: stages=%d must be a multiple of pipelines=%d "
                "with at least %d stages per pipeline.\n",
                requested_stages, requested_pipelines, kMinStagesPerPipeline);
            return ncclInvalidArgument;
        }

        // Warp budget caps the pipeline count (2 warps per pipeline). Count mode swaps the
        // EM PAD warp for a 2-warp MAP group (see compute_dispatch_warp_layout), so it must
        // be reserved here too.
        // Unordered multi-node: each pipeline is a whole channel, N2N + G2S + S2G = 3 warps per pipeline.
        const bool unordered_multi_node = ht_select_kernel_impl(env) == HtKernelImpl::kUnordered && num_lsa_teams > 1;
        // The pipeline count stays fixed (never reduced by the fit) when set from env, and always for
        // unordered multi-node. There each pipeline is one balanced channel end to end, N2N -> G2S -> S2G:
        // one producer per consumer, so every channel carries an even share of the traffic and none
        // waits on another. The group sizes its per-channel GIN resources for this count. Ordered N2N
        // warps are a shared pool, so only an env value fixes the count there.
        const bool pipelines_fixed = pipelines_from_env || unordered_multi_node;
        const int fixed_warps =
            (num_lsa_teams != 1 && !unordered_multi_node ? NCCL_EP_HT_DISPATCH_N2N_WARPS : 0) +
            (params.dispatch_push_count.active ? 2 : (params.layout == NCCL_EP_LAYOUT_EXPERT_MAJOR ? 1 : 0));
        const int max_pipelines = (32 - fixed_warps) / (unordered_multi_node ? 3 : 2);
        if (pipelines_fixed && requested_pipelines > max_pipelines) {
            std::fprintf(stderr, "[nccl_ep] dispatch pipelines=%d exceeds block limit; maximum=%d.\n",
                         requested_pipelines, max_pipelines);
            return ncclInvalidArgument;
        }
        // The fit only lowers stages, so the requested count must already give 3 per pipeline.
        if (unordered_multi_node && ((stages_from_env && requested_stages % requested_pipelines != 0) ||
                                     requested_stages / requested_pipelines < kMinStagesPerPipeline)) {
            std::fprintf(stderr,
                         "[nccl_ep] unordered dispatch: stages=%d for %d pipelines needs at least %d stages per "
                         "pipeline (and a multiple when set); set NCCL_EP_DISPATCH_NUM_STAGES.\n",
                         requested_stages, requested_pipelines, kMinStagesPerPipeline);
            return ncclInvalidArgument;
        }

        // Bilinear SMEM coefficients: size = fixed + P*per_pipeline + S*per_stage.
        // Unordered multi-node: the per-pipeline s2d stages hold one batch-sized slice of the channel the
        // kernel walks (the kernel derives the same values from the same helpers), and its layout has no
        // attn_to_rdma rows; the group chunk itself reaches the kernel unchanged.
        ::ht_ep::dispatch_config_t cost_config = d_config;
        int s2d_slice_tokens = 0;
        if (unordered_multi_node) {
            s2d_slice_tokens = ::nccl_ep::ht_dense::dispatch_s2d_slice_tokens(
                ::nccl_ep::ht_dense::tokens_per_channel(
                    max_dispatch_tokens_per_rank, num_blocks * requested_pipelines),
                unordered_dispatch_tokens_per_batch);
            cost_config.num_of_tokens_per_chunk = 0;
        }
        ::ht_ep::disp_smem_cost_t terms = ::ht_ep::calc_disp_smem_cost(
            params.layout, kernel_spec.payload_bytes, cost_config, d_model);
        if (unordered_multi_node) {
            ::ht_ep::dispatch_config_t s2d_cost_config = cost_config;
            s2d_cost_config.num_of_tokens_per_chunk = s2d_slice_tokens;
            terms.per_pipeline = ::ht_ep::calc_disp_per_pipeline_smem(s2d_cost_config);
        }
        if (terms.per_stage == 0) {
            std::fprintf(stderr, "NCCL EP warning: unsupported HT dispatch token size %u\n",
                         kernel_spec.payload_bytes);
            return ncclInvalidArgument;
        }

        // The kernel's static __shared__ comes out of the same device limit.
        const int static_smem = static_cast<int>(::ht_ep::calc_disp_static_smem(d_model));
        const int max_smem = std::max(0, max_dynamic_smem - static_smem);
        // Fit within the SMEM budget. If the requested in_flight_s2g admits no
        // fit (its min-stages floor is too tall), reduce it toward 1 -- lowering
        // in_flight_s2g lowers the required stages/pipeline. in_flight_s2g is
        // never env-pinned, so it is always free to reduce; the largest value
        // that fits is kept, preserving as much S2G overlap as possible.
        dispatch_smem_fit_t fit{0, 0, 0, false};
        int chosen_in_flight = requested_in_flight;
        for (int in_flight = requested_in_flight; in_flight >= 1; --in_flight) {
            const int min_stages_per_pipeline = std::max(kMinStagesPerPipeline, in_flight + 1);
            fit = choose_dispatch_smem_config(
                terms, static_cast<size_t>(max_smem),
                requested_stages, stages_from_env,
                requested_pipelines, pipelines_fixed,
                min_stages_per_pipeline, max_pipelines);
            if (fit.feasible) {
                chosen_in_flight = in_flight;
                break;
            }
        }

        const size_t requested_smem =
            ::ht_ep::calc_disp_smem(terms, requested_pipelines, requested_stages);
        if (!fit.feasible) {
            std::fprintf(
                stderr,
                "[nccl_ep] dispatch shared memory cannot be fit to the device limit: requested "
                "stages=%d, pipelines=%d need %zu bytes, limit=%d bytes (%d reserved for static __shared__)%s.\n",
                requested_stages, requested_pipelines, requested_smem, max_smem, static_smem,
                (stages_from_env || pipelines_from_env) ? " (env-pinned values cannot be reduced)" : "");
            return ncclInvalidArgument;
        }

        d_config.num_of_in_flight_s2g = chosen_in_flight;
        d_config.num_pipelines = fit.num_pipelines;
        d_config.num_of_stages = fit.num_of_stages;
        d_config.stages_per_pipeline = fit.num_of_stages / fit.num_pipelines;
        const size_t smem_size = fit.smem_size;

        // Report the resolved config (once per distinct outcome) when verbose is
        // requested -- always, whether or not auto-fit changed anything.
        if (nccl_ep_env_verbose(*env)) {
            std::ostringstream key;
            key << "ht_dispatch_smem_fit:" << requested_stages << ':' << requested_pipelines << ':'
                << requested_in_flight << ':' << d_config.num_of_stages << ':' << d_config.num_pipelines
                << ':' << d_config.num_of_in_flight_s2g << ':' << smem_size;
            if (::nccl_ep::jit::announce_once(key.str())) {
                std::fprintf(
                    stderr,
                    "[nccl_ep][env] HT dispatch SMEM fit:\n"
                    "[nccl_ep][env]   stages=%d (req %d), pipelines=%d (req %d), in_flight_s2g=%d (req %d)\n"
                    "[nccl_ep][env]   smem=%zu bytes (req %zu, limit %d)\n"
                    "[nccl_ep][env]   cost: fixed=%zu, per_pipeline=%zu, per_stage=%zu bytes\n",
                    d_config.num_of_stages, requested_stages,
                    d_config.num_pipelines, requested_pipelines,
                    d_config.num_of_in_flight_s2g, requested_in_flight,
                    smem_size, requested_smem, max_smem,
                    terms.fixed, terms.per_pipeline, terms.per_stage);
            }
        }

#ifdef NCCL_EP_HT_ENABLE_WARP_TIMING
        const jit::dispatch_warp_layout_t dispatch_layout =
            jit::compute_dispatch_warp_layout(num_lsa_teams, params.layout, d_config.num_pipelines,
                                              params.dispatch_push_count.active,
                                              ht_select_kernel_impl(env) == HtKernelImpl::kUnordered);
        const int dispatch_wt_total = num_blocks * (dispatch_layout.block_dim / 32);
        ::ht_ep::dispatch_warp_timing_entry_t* d_wt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wt, dispatch_wt_total * sizeof(::ht_ep::dispatch_warp_timing_entry_t)));
        CUDA_CHECK(
            cudaMemsetAsync(d_wt, 0, dispatch_wt_total * sizeof(::ht_ep::dispatch_warp_timing_entry_t), stream));
        kp.warp_timing = d_wt;
#endif

        // Unordered only: pack the entries into send staging before the dispatch kernel. The inputs
        // are 16B aligned here; ncclEpDispatch stages them first when they are not.
        if (ht_select_kernel_impl(env) == HtKernelImpl::kUnordered && num_lsa_teams > 1) {
            ::nccl_ep::ht_dense::pack_args_t pa{};
            pa.send_staging =
                reinterpret_cast<uint8_t*>(params.gin_base_ptr) + params.mr_info.gin_send_staging_offset;
            pa.attn_input_token = reinterpret_cast<const uint8_t*>(params.attn_input_token);
            pa.attn_input_prob = forward_dispatch
                                     ? reinterpret_cast<const uint8_t*>(params.attn_input_prob)
                                     : nullptr;
            pa.attn_input_sf = sf_bytes_per_token > 0
                                   ? reinterpret_cast<const uint8_t*>(params.attn_input_scaling_factor)
                                   : nullptr;
            pa.attn_to_rdma_map = params.attn_to_rdma_map;
            pa.guard_flags = reinterpret_cast<const uint64_t*>(
                reinterpret_cast<const uint8_t*>(params.gin_base_ptr) + params.mr_info.guard_offset);
            pa.expected_gin_flag_val = params.expected_gin_flag_val;
            pa.bytes_per_entry = params.mr_info.bytes_per_entry;
            pa.token_bytes = static_cast<size_t>(kp.hidden_dim) * kernel_spec.payload_bytes;
            // Zero without prob: it is also the scales' offset, read at token_bytes + (fwd ? prob : 0).
            pa.prob_bytes = pa.attn_input_prob == nullptr
                                ? 0
                                : static_cast<size_t>(::ht_ep::prob_row_floats(d_config, d_model)) *
                                      sizeof(float);
            pa.compact_prob = d_config.compact_prob;
            pa.sf_bytes = static_cast<size_t>(sf_bytes_per_token);
            pa.max_tokens_per_dest = static_cast<int>(params.mr_info.max_tokens_per_dest);
            pa.num_of_tokens_per_rank = kp.num_of_tokens_per_rank;
            pa.max_tokens_per_rank = max_dispatch_tokens_per_rank;
            pa.num_channels = num_blocks * d_config.num_pipelines;
            pa.lsa_teams = num_lsa_teams;
            pa.my_lteam = kp.lsa_team;
            if (ncclResult_t r = jit::launch_local_dispatch_pack(forward_dispatch, sf_bytes_per_token > 0,
                                                                 params.guard_enabled,
                                                                 params.local_dispatch_pack_num_sms, pa, stream);
                r != ncclSuccess)
                return r;
        }

        std::vector<uint8_t> kernel_arg =
            build_dispatch_arg_buffer(kp, params, ht_select_kernel_impl(env) == HtKernelImpl::kUnordered);
        if (ncclResult_t r = jit::launch_dispatch(
            d_config,
            max_dispatch_tokens_per_rank,
            params.work_tokens_per_rank,
            num_lsa_teams,
            params.lsa_team_size,
            params.layout,
            kp.hidden_dim,
            sf_bytes_per_token,
            params.experts_per_rank,
            env,
            kernel_arg.data(),
            kernel_arg.size(),
            static_cast<int>(smem_size),
            stream,
            kernel_spec,
            params.dispatch_push_count.active,
            unordered_dispatch_tokens_per_batch,
            params.unordered_share_signals_across_lsa_teams); r != ncclSuccess)
            return r;

#ifdef NCCL_EP_HT_ENABLE_WARP_TIMING
        jit::dispatch_dump_warp_timing(dispatch_layout, num_blocks, d_wt, stream);
        CUDA_CHECK(cudaFree(d_wt));
#endif
    }
    return ncclSuccess;
}

ncclResult_t call_dispatch(
    const DispatchParams& params,
    int max_dispatch_tokens_per_rank,
    int num_tokens_per_chunk,
    int unordered_dispatch_tokens_per_batch,
    int num_lsa_teams,
    ncclEpDispQuant_t recipe,
    ncclEpPassDir_t pass_direction,
    int num_blocks,
    int max_dynamic_smem,
    int sf_bytes_per_token,
    const ncclEpEnvConfig* env,
    cudaStream_t stream,
    ncclDataType_t token_dtype) {
    DispatchKernelSpec kernel_spec;
    if (ncclResult_t r = resolveDispatchKernelSpec(recipe, token_dtype, params.scale_dtype, &kernel_spec);
        r != ncclSuccess) {
        return r;
    }
    return dispatch_impl(
        params, max_dispatch_tokens_per_rank, num_tokens_per_chunk, unordered_dispatch_tokens_per_batch, num_lsa_teams,
        pass_direction, num_blocks, max_dynamic_smem, sf_bytes_per_token, env, stream, kernel_spec);
}

// ============================================================================
// Combine wrapper implementation
// ============================================================================

// Helper to populate the fixed-size combine parameter fields from CombineParams.
::ht_ep::combine_kernel_param_base_t build_combine_param_base(const CombineParams& params) {
    ::ht_ep::combine_kernel_param_base_t kp{};
    // Model configuration
    kp.hidden_dim = params.hidden_dim;
    kp.experts_per_rank = params.experts_per_rank;
    kp.ranks_per_lsa_team = params.lsa_team_size;
    kp.compact_prob = params.compact_prob;
    kp.wire_prob_floats = params.wire_prob_floats;
    // User output buffers
    kp.attn_output_token = reinterpret_cast<uint16_t*>(params.attn_output_token);
    kp.attn_output_prob = params.attn_output_prob;
    kp.output_prob_floats = params.output_prob_floats;

    // RDMA buffers (multiple LSA teams only)
    kp.combine_gin_RED_tokens = params.combine_gin_RED_tokens;
    kp.combine_gin_RED_prob = params.combine_gin_RED_prob;
    kp.combine_gin_G2S_tokens = params.combine_gin_G2S_tokens;
    kp.combine_gin_G2S_prob = params.combine_gin_G2S_prob;

    // Metadata
    kp.sparse_to_dense_map = params.sparse_to_dense_map;
    kp.s2d_inner_dim = params.s2d_inner_dim;
    kp.rdma_to_attn_map = params.rdma_to_attn_map;
    kp.attn_to_rdma_map = params.attn_to_rdma_map;

    // Sync flags
    kp.expected_gin_flag_val = params.expected_gin_flag_val;
    kp.expected_lsa_flag_val = params.expected_lsa_flag_val;
    kp.gin_G2S_flags = params.gin_G2S_flags;
    kp.lsa_S2G_flags = params.lsa_S2G_flags;
    kp.combine_grid_barrier_counter = params.combine_grid_barrier_counter;
    kp.guard_enabled = params.guard_enabled;
    kp.combine_barrier_offset = params.combine_barrier_offset;

    // Runtime config
    kp.local_rank = params.local_rank;
    kp.lsa_team = params.lsa_team;
    kp.num_of_tokens_per_rank = params.tokens_per_lsa;
    kp.num_real_tokens = params.num_real_tokens;
    kp.combine_local_reduce_enabled = params.combine_local_reduce_enabled;

    // Pass device communicator and windows
    kp.dcomm = params.dcomm;
    kp.token_window = params.nccl_token_window;
    kp.prob_window = params.nccl_prob_window;
    kp.dest_window = params.nccl_internal_window;
    kp.num_ctx_per_comm = params.num_ctx_per_comm;
    kp.gin_base_ptr = params.gin_base_ptr;
    kp.signals_base = params.signals_base;
    kp.combine_signal_offset = params.combine_signal_offset;
    // Use offsets relative to gin_base_ptr
    kp.mr_info = {
        .combine_red_token_offset = params.mr_info.combine_red_token_offset,
        .combine_g2s_token_offset = params.mr_info.combine_g2s_token_offset,
        .combine_red_prob_offset = params.mr_info.combine_red_prob_offset,
        .combine_g2s_prob_offset = params.mr_info.combine_g2s_prob_offset,
        .guard_offset = params.mr_info.guard_offset
    };

    return kp;
}

std::vector<uint8_t> build_combine_arg_buffer(
    const ::ht_ep::combine_kernel_param_base_t& kp,
    const CombineParams& params,
    bool unordered) {
    using ParamBase = ::ht_ep::combine_kernel_param_base_t;
    static_assert(sizeof(ParamBase) % alignof(void*) == 0);

    // Must match combine_kernel_param_t<LSA_TEAM_SIZE> exactly: base, then the
    // expert_input_token[LSA] and expert_input_prob[LSA] pointer arrays. MXFP8 needs no
    // scale fields: E8M0 rows ride in the packed token row emitted by the prologue.
    const size_t base_size = sizeof(ParamBase);
    const size_t token_offset = base_size;
    const size_t prob_offset = token_offset + params.lsa_team_size * sizeof(uint16_t*);
    size_t total_size = prob_offset + params.lsa_team_size * sizeof(float*);
    total_size = (total_size + alignof(void*) - 1) & ~(alignof(void*) - 1);
    // The unordered kernel takes rdma_to_attn_map_wo_drop as its second argument.
    const size_t wo_drop_offset = total_size;
    if (unordered) {
        total_size += sizeof(const bool*);
    }

    std::vector<uint8_t> arg(total_size);
    std::memcpy(arg.data(), &kp, sizeof(kp));

    auto* token_ptrs = reinterpret_cast<uint16_t**>(arg.data() + token_offset);
    auto* prob_ptrs = reinterpret_cast<float**>(arg.data() + prob_offset);
    for (int i = 0; i < params.lsa_team_size; i++) {
        token_ptrs[i] = params.expert_input_token_ptrs[i];
        prob_ptrs[i] = params.expert_input_prob_ptrs ? params.expert_input_prob_ptrs[i] : nullptr;
    }
    if (unordered) {
        std::memcpy(arg.data() + wo_drop_offset, &params.rdma_to_attn_map_wo_drop, sizeof(const bool*));
    }

    return arg;
}

// Template combine launcher for forward/backward
template <bool BACKWARD_COMBINE>
ncclResult_t combine_impl(
    const CombineParams& params,
    int max_dispatch_tokens_per_rank,
    int num_tokens_per_chunk,
    int unordered_combine_tokens_per_batch,
    int num_lsa_teams,
    int num_blocks,
    int max_dynamic_smem,
    const ncclEpEnvConfig* env,
    cudaStream_t stream) {
    // env is a required argument: callers pass &group->env, which is never null.
    assert(env != nullptr && "combine_impl requires a non-null env config");
    // TMA requires prob buffer (experts_per_lsa_team * sizeof(float)) to be 16B aligned
    const int experts_per_lsa_team = params.experts_per_rank * params.lsa_team_size;
    assert((experts_per_lsa_team * sizeof(float)) % 16 == 0 && "experts_per_lsa_team must be multiple of 4 for TMA alignment");

    auto kp = build_combine_param_base(params);

    const bool multi_lsa = (num_lsa_teams != 1);
    ::ht_ep::combine_config_t c_config{};
    c_config.num_of_stages_g2s = env_or_default(
        &env->combine_num_stages_g2s,
        multi_lsa ? NCCL_EP_HT_COMBINE_CROSS_LSA_STAGES_G2S :
                    NCCL_EP_HT_COMBINE_LSA_STAGES_G2S);
    c_config.num_of_stages_s2g = env_or_default(
        &env->combine_num_stages_s2g,
        multi_lsa ? NCCL_EP_HT_COMBINE_CROSS_LSA_STAGES_S2G :
                    NCCL_EP_HT_COMBINE_LSA_STAGES_S2G);
    c_config.num_pipelines = env_or_default(
        &env->combine_num_pipelines,
        multi_lsa ? NCCL_EP_HT_COMBINE_CROSS_LSA_PIPELINES :
                    NCCL_EP_HT_COMBINE_LSA_PIPELINES);

    // Mechanism A: auto-reduce pipelines to keep NUM_ACC within MAX_ACC.
    //
    // NUM_ACC = ceil(H/2 / THRDS_PER_PIPELINE) where THRDS = (RED_WARPS/P)*32.
    // 1-node default P=2: H=7168 → NUM_ACC=56 ≤ 64 (safe, no change).
    //                     H=16384 → NUM_ACC=128 > 64 → NVCC partial-unroll spills
    //                     acc_token_fp32[] to local memory → +15% vs BF16.
    // Auto-reducing to P=1: THRDS=128, NUM_ACC=64 ≤ 64 → fully register-resident.
    // Multi-node already uses P=1 (CROSS_LSA default); this path does nothing.
    // Override: NCCL_EP_COMBINE_NUM_PIPELINES=<P> pins the count and disables this.
    if (!env->combine_num_pipelines.is_set) {
        const int red_warps = NCCL_EP_HT_COMBINE_RED_WARPS;
        const int orig_auto_p = c_config.num_pipelines;
        while (c_config.num_pipelines > 1) {
            const int thrds = (red_warps / c_config.num_pipelines) * 32;
            const int num_acc = nccl_ep::ceil_div(kp.hidden_dim / 2, thrds);
            if (num_acc <= NCCL_EP_COMBINE_MAX_ACC) break;
            int new_p = c_config.num_pipelines - 1;
            while (new_p > 1 && red_warps % new_p != 0) --new_p;
            c_config.num_pipelines = new_p;
        }
        // Diagnostics only: keep the ostringstream and the announce_once mutex off the
        // launch path when verbose logging is disabled.
        if (c_config.num_pipelines != orig_auto_p && nccl_ep_env_verbose(*env)) {
            const int thrds_old = (NCCL_EP_HT_COMBINE_RED_WARPS / orig_auto_p) * 32;
            const int num_acc_old = nccl_ep::ceil_div(kp.hidden_dim / 2, thrds_old);
            const int thrds_new = (NCCL_EP_HT_COMBINE_RED_WARPS / c_config.num_pipelines) * 32;
            const int num_acc_new = nccl_ep::ceil_div(kp.hidden_dim / 2, thrds_new);
            std::ostringstream auto_key;
            auto_key << "auto_reduce_pipelines:" << kp.hidden_dim << ':'
                     << orig_auto_p << ':' << c_config.num_pipelines;
            if (::nccl_ep::jit::announce_once(auto_key.str())) {
                std::fprintf(stderr,
                    "[nccl_ep][auto] H=%d: reduced combine pipelines %d→%d "
                    "(NUM_ACC %d→%d fits MAX_ACC=%d; fully register-resident). "
                    "Set NCCL_EP_COMBINE_NUM_PIPELINES=%d to pin the original count.\n",
                    kp.hidden_dim, orig_auto_p, c_config.num_pipelines,
                    num_acc_old, num_acc_new, NCCL_EP_COMBINE_MAX_ACC, orig_auto_p);
            }
        }
    }

    c_config.num_of_tokens_per_chunk = num_tokens_per_chunk;
    c_config.kernel_impl = ht_select_kernel_impl(env);
    c_config.unordered_combine_tokens_per_batch = unordered_combine_tokens_per_batch;
    c_config.num_of_tokens_per_group = NCCL_EP_HT_COMBINE_TOK_PER_GROUP;
    c_config.num_of_blocks = num_blocks;
    c_config.backward_combine = BACKWARD_COMBINE;
    c_config.compact_prob = params.compact_prob;
    c_config.wire_prob_floats = params.wire_prob_floats;
    // Requested config (env-pinned values are honored exactly, never reduced).
    const bool g2s_from_env = env->combine_num_stages_g2s.is_set;
    const bool s2g_from_env = env->combine_num_stages_s2g.is_set;
    const bool pipelines_from_env = env->combine_num_pipelines.is_set;
    const int requested_g2s_stages = c_config.num_of_stages_g2s;
    const int requested_s2g_stages = c_config.num_of_stages_s2g;
    const int requested_pipelines = c_config.num_pipelines;
    constexpr int kMinStagesPerPipeline = 1;  // combine needs >= 1 stage/pipeline per axis

    if (requested_g2s_stages <= 0 || requested_s2g_stages <= 0 || requested_pipelines <= 0) {
        std::fprintf(stderr, "[nccl_ep] invalid combine config: g2s_stages=%d, s2g_stages=%d, pipelines=%d\n",
                     requested_g2s_stages, requested_s2g_stages, requested_pipelines);
        return ncclInvalidArgument;
    }
    // An env-pinned pipeline count must divide the reduction warps, and any
    // env-pinned stage count must be a multiple of it -- the fitter reshapes
    // only non-pinned counts and cannot fix a bad pinned combination.
    if (pipelines_from_env &&
        (NCCL_EP_HT_COMBINE_RED_WARPS % requested_pipelines != 0 ||
         (g2s_from_env && requested_g2s_stages % requested_pipelines != 0) ||
         (s2g_from_env && requested_s2g_stages % requested_pipelines != 0))) {
        std::fprintf(
            stderr,
            "[nccl_ep] invalid combine config: pipelines=%d must divide reduction warps=%d and any "
            "pinned stage count; g2s_stages=%d, s2g_stages=%d.\n",
            requested_pipelines, NCCL_EP_HT_COMBINE_RED_WARPS,
            requested_g2s_stages, requested_s2g_stages);
        return ncclInvalidArgument;
    }

    ::ht_ep::model_config_t model;
    model.hidden_dim = kp.hidden_dim;
    model.max_num_of_tokens_per_rank = max_dispatch_tokens_per_rank;
    model.num_of_experts_per_rank = kp.experts_per_rank;
    model.ranks_per_lsa_team = kp.ranks_per_lsa_team;
    model.num_lsa_teams = num_lsa_teams;

    // Bilinear SMEM coefficients: size = fixed + G2S*per_g2s + S2G*per_s2g.
    // Layout size depends only on element width, so FP16 and BF16 (both 2 B)
    // share the BF16 instantiation; only FP32 (4 B) is distinct.
    // MXFP8 sizes both G2S token rings to the packed row (H + H/32 bytes, vs 2H for BF16);
    // the E8M0 scales ride in the token stage tail, so there is no separate scale region.
    // S2G output buffers stay at the output dtype width. Size with the recipe on the BF16
    // instantiation to pick up the reduced G2S cost.
    const ::ht_ep::comb_smem_cost_t cost =
        (params.token_dtype == ncclFloat32) ?
            ::ht_ep::calc_comb_smem_cost<ncclFloat32, NCCL_EP_COMB_QUANT_NONE>(
                max_dispatch_tokens_per_rank, num_lsa_teams, c_config, model) :
        (params.combine_recipe == NCCL_EP_COMB_QUANT_MXFP8) ?
            ::ht_ep::calc_comb_smem_cost<ncclBfloat16, NCCL_EP_COMB_QUANT_MXFP8>(
                max_dispatch_tokens_per_rank, num_lsa_teams, c_config, model) :
            ::ht_ep::calc_comb_smem_cost<ncclBfloat16, NCCL_EP_COMB_QUANT_NONE>(
                max_dispatch_tokens_per_rank, num_lsa_teams, c_config, model);

    const int max_smem = max_dynamic_smem;
    const combine_smem_fit_t fit = choose_combine_smem_config(
        cost, static_cast<size_t>(max_smem),
        requested_g2s_stages, g2s_from_env,
        requested_s2g_stages, s2g_from_env,
        requested_pipelines, pipelines_from_env,
        kMinStagesPerPipeline, NCCL_EP_HT_COMBINE_RED_WARPS);

    const size_t requested_smem =
        ::ht_ep::calc_comb_smem(cost, requested_g2s_stages, requested_s2g_stages);
    if (!fit.feasible) {
        std::fprintf(
            stderr,
            "[nccl_ep] combine shared memory cannot be fit to the device limit: requested g2s_stages=%d, "
            "s2g_stages=%d, pipelines=%d need %zu bytes, limit=%d bytes%s.\n",
            requested_g2s_stages, requested_s2g_stages, requested_pipelines, requested_smem, max_smem,
            (g2s_from_env || s2g_from_env || pipelines_from_env) ? " (env-pinned values cannot be reduced)" : "");
        return ncclInvalidArgument;
    }

    c_config.num_pipelines = fit.num_pipelines;
    c_config.num_of_stages_g2s = fit.num_of_stages_g2s;
    c_config.num_of_stages_s2g = fit.num_of_stages_s2g;
    const size_t smem_size = fit.smem_size;

    // Report the resolved config (once per distinct outcome) when verbose is
    // requested -- always, whether or not auto-fit changed anything.
    if (nccl_ep_env_verbose(*env)) {
        std::ostringstream key;
        key << "ht_combine_smem_fit:" << requested_g2s_stages << ':' << requested_s2g_stages << ':'
            << requested_pipelines << ':' << c_config.num_of_stages_g2s << ':' << c_config.num_of_stages_s2g << ':'
            << c_config.num_pipelines << ':' << smem_size;
        if (::nccl_ep::jit::announce_once(key.str())) {
            std::fprintf(
                stderr,
                "[nccl_ep][env] HT combine SMEM fit:\n"
                "[nccl_ep][env]   g2s_stages=%d (req %d), s2g_stages=%d (req %d), pipelines=%d (req %d)\n"
                "[nccl_ep][env]   smem=%zu bytes (req %zu, limit %d)\n"
                "[nccl_ep][env]   cost: fixed=%zu, per_g2s_stage=%zu, per_s2g_stage=%zu bytes\n",
                c_config.num_of_stages_g2s, requested_g2s_stages,
                c_config.num_of_stages_s2g, requested_s2g_stages,
                c_config.num_pipelines, requested_pipelines,
                smem_size, requested_smem, max_smem,
                cost.fixed, cost.per_g2s_stage, cost.per_s2g_stage);
        }
    }

#ifdef NCCL_EP_HT_ENABLE_WARP_TIMING
    const jit::combine_warp_layout_t combine_layout =
        jit::compute_combine_warp_layout(num_lsa_teams, c_config.num_pipelines);
    const int combine_wt_total = num_blocks * (combine_layout.block_dim / 32);
    ::ht_ep::combine_warp_timing_entry_t* d_wt = nullptr;
    ::ht_ep::combine_block_timing_entry_t* d_bt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wt, combine_wt_total * sizeof(::ht_ep::combine_warp_timing_entry_t)));
    CUDA_CHECK(cudaMalloc(&d_bt, num_blocks * sizeof(::ht_ep::combine_block_timing_entry_t)));
    CUDA_CHECK(cudaMemsetAsync(d_wt, 0, combine_wt_total * sizeof(::ht_ep::combine_warp_timing_entry_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_bt, 0, num_blocks * sizeof(::ht_ep::combine_block_timing_entry_t), stream));
    kp.warp_timing = d_wt;
    kp.block_timing = d_bt;
#endif

    const bool unordered = ht_select_kernel_impl(env) == HtKernelImpl::kUnordered;
    std::vector<uint8_t> kernel_arg = build_combine_arg_buffer(kp, params, unordered);
    // Captured rather than NCCLCHECK'd inline so the warp-timing buffers below are still
    // freed on the failure path.
    const ncclResult_t combine_res = jit::launch_combine(
        c_config,
        max_dispatch_tokens_per_rank,
        num_lsa_teams,
        params.lsa_team_size,
        params.layout,
        kp.hidden_dim,
        env,
        params.rdma_to_attn_map_wo_drop != nullptr,
        kernel_arg.data(),
        kernel_arg.size(),
        static_cast<int>(smem_size),
        stream,
        params.token_dtype,
        params.combine_recipe,
        unordered_combine_tokens_per_batch,
        params.unordered_share_signals_across_lsa_teams);

#ifdef NCCL_EP_HT_ENABLE_WARP_TIMING
    if (combine_res == ncclSuccess)
        jit::combine_dump_warp_timing(combine_layout, num_blocks, d_wt, d_bt, stream);
    CUDA_CHECK(cudaFree(d_wt));
    CUDA_CHECK(cudaFree(d_bt));
#endif
    NCCLCHECK(combine_res);
    return ncclSuccess;
}

void call_local_dup(
    void* expert_output_token,
    float* expert_output_prob,
    const int32_t* emuf_group_buf,
    const int32_t* emuf_group_count,
    int emuf_group_stride,
    const uint32_t* lsa_S2G_flag,
    uint32_t* expected_lsa_flag_val,
    uint32_t* grid_barrier_counter,
    int hidden_dim,
    int experts_per_rank,
    int ranks_per_lsa_team,
    int prob_row_floats, // dense: epr * ranks_per_lsa_team; compact: round_up(top_k, 4)
    bool forward_dispatch,
    int num_blocks,
    cudaStream_t stream,
    ncclDataType_t token_dtype,
    ncclEpDispQuant_t recipe,
    void* expert_output_scale,
    int scale_row_bytes) {
    constexpr int kPipeDepth = NCCL_EP_HT_LOCAL_DUP_PIPE_DEPTH;
    // local_dup is a byte-relocation fan-out: the wire type only sets the per-token
    // width (fp8 -> uint8_t, FP16/BF16 -> uint16_t, FP32 -> uint32_t). QUANT_FWD
    // fans a per-token scale row (scale_row_bytes) out alongside the token.
    auto run = [&](auto tag) {
        using TOKEN_DATA_TYPE = decltype(tag);
        const int smem_bytes = ::ht_ep::local_dup_dynamic_smem_bytes(
            hidden_dim,
            kPipeDepth,
            forward_dispatch,
            prob_row_floats,
            sizeof(TOKEN_DATA_TYPE),
            scale_row_bytes);

        ::ht_ep::local_dup_kernel_param_t<TOKEN_DATA_TYPE> pp{};
        pp.expert_output_token = reinterpret_cast<TOKEN_DATA_TYPE*>(expert_output_token);
        pp.expert_output_prob = expert_output_prob;
        pp.emuf_group_buf = emuf_group_buf;
        pp.emuf_group_count = emuf_group_count;
        pp.emuf_group_stride = emuf_group_stride;
        pp.lsa_S2G_flag = lsa_S2G_flag;
        pp.expected_lsa_flag_val = expected_lsa_flag_val;
        pp.grid_barrier_counter = grid_barrier_counter;
        pp.experts_per_rank = experts_per_rank;
        pp.ranks_per_lsa_team = ranks_per_lsa_team;
        pp.prob_row_floats = prob_row_floats;
        pp.expert_output_scale = expert_output_scale;
        pp.scale_row_bytes = scale_row_bytes;
        jit::launch_local_dup<TOKEN_DATA_TYPE>(
            hidden_dim,
            kPipeDepth,
            forward_dispatch,
            recipe,
            num_blocks,
            pp,
            smem_bytes,
            stream);
    };
    if (token_dtype == ncclFloat32) run(uint32_t{});
    else if (token_dtype == ncclFloat8e4m3 || token_dtype == ncclFloat8e5m2 ||
             token_dtype == ncclFloat4x2) run(uint8_t{});
    else run(uint16_t{});
}

void call_local_reduce(
    void* expert_input_token,
    float* expert_input_prob,
    const int32_t* emuf_group_buf,
    const int32_t* emuf_group_count,
    int emuf_group_stride,
    int hidden_dim,
    int experts_per_rank,
    int ranks_per_lsa_team,
    int prob_dim, // dense: epr * ranks_per_lsa_team; compact: round_up(top_k, 4)
    bool backward_combine,
    int num_blocks,
    cudaStream_t stream,
    ncclDataType_t token_dtype) {
    // The reduce decodes/accumulates/re-encodes per token_dtype; the param/sizeof
    // type collapses FP16->uint16_t (layout-identical), FP32 -> uint32_t.
    auto run = [&](auto tag) {
        using T = decltype(tag);
        ::ht_ep::local_reduce_kernel_param_t<T> lp{};
        lp.expert_input_token = reinterpret_cast<T*>(expert_input_token);
        lp.expert_input_prob = expert_input_prob;
        lp.emuf_group_buf = emuf_group_buf;
        lp.emuf_group_count = emuf_group_count;
        lp.emuf_group_stride = emuf_group_stride;
        lp.experts_per_rank = experts_per_rank;
        lp.ranks_per_lsa_team = ranks_per_lsa_team;
        lp.prob_dim = prob_dim;
        jit::launch_local_reduce<T>(hidden_dim, backward_combine, experts_per_rank, num_blocks, lp, stream, token_dtype);
    };
    if (token_dtype == ncclFloat32) run(uint32_t{});
    else run(uint16_t{});
}

ncclResult_t call_combine(
    const CombineParams& params,
    int max_dispatch_tokens_per_rank,
    int num_tokens_per_chunk,
    int unordered_combine_tokens_per_batch,
    int num_lsa_teams,
    bool backward_combine,
    int num_blocks,
    int max_dynamic_smem,
    const ncclEpEnvConfig* env,
    cudaStream_t stream) {
    if (backward_combine) {
        return combine_impl<true>(
            params,
            max_dispatch_tokens_per_rank,
            num_tokens_per_chunk,
            unordered_combine_tokens_per_batch,
            num_lsa_teams,
            num_blocks,
            max_dynamic_smem,
            env,
            stream);
    }
    return combine_impl<false>(
        params,
        max_dispatch_tokens_per_rank,
        num_tokens_per_chunk,
        unordered_combine_tokens_per_batch,
        num_lsa_teams,
        num_blocks,
        max_dynamic_smem,
        env,
        stream);
}

// Grid sizing for local-permute kernels: one block per SM. Latency is hidden
// by in-flight loads in dup/reduce, so block-level oversubscription is moot.
static inline unsigned int local_permute_grid(int sm_count, unsigned int shuffle_sms) {
    unsigned int grid = (shuffle_sms != 0) ? shuffle_sms : static_cast<unsigned int>(sm_count);
    if (grid == 0) grid = 1;
    return grid;
}

__device__ __forceinline__ void dispatch_copy_segment(
    const void* src, void* dst, size_t bytes) {
    if (src == nullptr) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | bytes;
    if ((alignment & (sizeof(uint4) - 1)) == 0) {
        const auto* input = static_cast<const uint4*>(src);
        auto* output = static_cast<uint4*>(dst);
        for (size_t i = tid; i < bytes / sizeof(uint4); i += stride) output[i] = input[i];
    } else {
        const auto* input = static_cast<const uint8_t*>(src);
        auto* output = static_cast<uint8_t*>(dst);
        for (size_t i = tid; i < bytes; i += stride) output[i] = input[i];
    }
}

__global__ void dispatch_copy_epilogue_kernel(
    const int32_t* flat_count, const int64_t* em_count,
    size_t capacity, size_t staging_capacity,
    const void* token_src, void* token_dst, size_t token_row_bytes,
    const void* scale_src, void* scale_dst, size_t scale_row_bytes) {
    const int64_t count = em_count != nullptr ? *em_count : *flat_count;
    const bool valid = count >= 0 && static_cast<size_t>(count) <= capacity &&
                       static_cast<size_t>(count) <= staging_capacity;
    if (!valid) {
        if (blockIdx.x == 0 && threadIdx.x == 0) EP_DEVICE_ASSERT(valid);
        return;
    }
    dispatch_copy_segment(token_src, token_dst, static_cast<size_t>(count) * token_row_bytes);
    dispatch_copy_segment(scale_src, scale_dst, static_cast<size_t>(count) * scale_row_bytes);
}

constexpr int kDispatchCopyStages = 8;
constexpr size_t kDispatchCopyTileBytes = 16384;

__device__ void dispatch_copy_segment_tma(
    const void* src, void* dst, size_t bytes, uint8_t* tiles, uint64_t* barriers) {
    if (src == nullptr || bytes == 0) return;
    EP_DEVICE_ASSERT(((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | bytes) & 15) == 0);
    if (threadIdx.x != 0) return;
    const size_t stride = static_cast<size_t>(gridDim.x) * kDispatchCopyTileBytes;
    size_t offset = static_cast<size_t>(blockIdx.x) * kDispatchCopyTileBytes;
    if (offset >= bytes) return;
    uint32_t phase[kDispatchCopyStages] = {};
    for (int s = 0; s < kDispatchCopyStages; ++s) mbarrier_init(barriers + s, 1);
    fence_barrier_init();
    auto load_tile = [&](int slot, size_t pos) {
        const int n = static_cast<int>(min(kDispatchCopyTileBytes, bytes - pos));
        mbarrier_arrive_and_expect_tx(barriers + slot, n);
        tma_load_1d(tiles + slot * kDispatchCopyTileBytes, static_cast<const uint8_t*>(src) + pos,
                    barriers + slot, n, false);
    };
    for (int s = 0; s < kDispatchCopyStages && offset + s * stride < bytes; ++s)
        load_tile(s, offset + s * stride);
    size_t iteration = 0;
    for (; offset < bytes; offset += stride, ++iteration) {
        const int slot = iteration % kDispatchCopyStages;
        mbarrier_wait(barriers + slot, phase[slot]);
        const int n = static_cast<int>(min(kDispatchCopyTileBytes, bytes - offset));
        tma_store_1d(tiles + slot * kDispatchCopyTileBytes, static_cast<uint8_t*>(dst) + offset, n, false);
        // Refill older tiles while newer stores remain in flight.
        constexpr int pending = 3;
        if (iteration >= pending) {
            tma_store_wait<pending>();
            const size_t next = offset + (kDispatchCopyStages - pending) * stride;
            if (next < bytes) load_tile((iteration - pending) % kDispatchCopyStages, next);
        }
    }
    tma_store_wait_complete<0>();
    for (int s = 0; s < kDispatchCopyStages; ++s) mbarrier_inval(barriers + s);
}

__global__ void dispatch_copy_epilogue_tma_kernel(
    const int32_t* flat_count, const int64_t* em_count,
    size_t capacity, size_t staging_capacity,
    const void* token_src, void* token_dst, size_t token_row_bytes,
    const void* scale_src, void* scale_dst, size_t scale_row_bytes) {
    extern __shared__ __align__(128) uint8_t tiles[];
    __shared__ __align__(8) uint64_t barriers[kDispatchCopyStages];
    const int64_t count = em_count != nullptr ? *em_count : *flat_count;
    const bool valid = count >= 0 && static_cast<size_t>(count) <= capacity &&
                       static_cast<size_t>(count) <= staging_capacity;
    if (!valid) {
        if (blockIdx.x == 0 && threadIdx.x == 0) EP_DEVICE_ASSERT(valid);
        return;
    }
    dispatch_copy_segment_tma(token_src, token_dst, static_cast<size_t>(count) * token_row_bytes, tiles, barriers);
    dispatch_copy_segment_tma(scale_src, scale_dst, static_cast<size_t>(count) * scale_row_bytes, tiles, barriers);
}

ncclResult_t configure_dispatch_copy_tma() {
    const cudaError_t status = cudaFuncSetAttribute(
        dispatch_copy_epilogue_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        kDispatchCopyStages * kDispatchCopyTileBytes);
    if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported) {
        (void)cudaGetLastError(); // Clear the recoverable opt-in error before CE fallback.
        return ncclInvalidUsage;
    }
    return status == cudaSuccess ? ncclSuccess : ncclUnhandledCudaError;
}

void launch_dispatch_copy_epilogue(
    const int32_t* flat_count, const int64_t* em_count,
    size_t capacity, size_t staging_capacity,
    const void* token_src, void* token_dst, size_t token_row_bytes,
    const void* scale_src, void* scale_dst, size_t scale_row_bytes,
    unsigned int copy_sms, DispatchCopyMode mode, cudaStream_t stream) {
    assert((flat_count != nullptr) != (em_count != nullptr));
    assert((token_src == nullptr) == (token_dst == nullptr));
    assert((scale_src == nullptr) == (scale_dst == nullptr));
    assert(token_src != nullptr || scale_src != nullptr);
    assert(capacity > 0 && staging_capacity > 0);
    assert(token_src == nullptr || token_row_bytes <= SIZE_MAX / capacity);
    assert(scale_src == nullptr || scale_row_bytes <= SIZE_MAX / capacity);
    assert(copy_sms > 0 && mode != DispatchCopyMode::kCe);
    if (mode == DispatchCopyMode::kTma) {
        dispatch_copy_epilogue_tma_kernel<<<copy_sms, 32, kDispatchCopyStages * kDispatchCopyTileBytes, stream>>>(
            flat_count, em_count, capacity, staging_capacity,
            token_src, token_dst, token_row_bytes, scale_src, scale_dst, scale_row_bytes);
        return;
    }
    dispatch_copy_epilogue_kernel<<<copy_sms, 1024, 0, stream>>>(
        flat_count, em_count, capacity, staging_capacity,
        token_src, token_dst, token_row_bytes, scale_src, scale_dst, scale_row_bytes);
}

void launch_dispatch_permute(
    void* recv_x_em,
    float* recv_topk_weights_em,
    const void* flat_staging,
    const float* recv_topk_weights_flat,
    const int32_t* flat2em_slot_map,
    const int32_t* num_recv_tokens_dev,
    const int64_t* expert_token_offsets,
    int32_t* per_expert_counts_active,
    int top_k,
    int experts_per_rank,
    int row_bytes,
    int sm_count,
    unsigned int shuffle_sms,
    int caller_num_recv_tokens,
    cudaStream_t stream,
    ncclEpDispQuant_t recipe,
    void* recv_scales_em,
    const void* flat_scale_staging,
    int scale_row_bytes,
    int32_t* flat2em_out,
    const bool* lerm_in,
    bool* lerm_out,
    int32_t* em_permute_scratch,
    bool allow_overflow_drop,
    bool flat2em_expert_ids) {
    assert(experts_per_rank > 0 && top_k <= ::ht_ep::kLocalPermuteMaxActivePerToken);
    assert(flat2em_expert_ids || (flat2em_out == nullptr) == (lerm_in == nullptr));
    assert((lerm_in == nullptr) == (lerm_out == nullptr));
    assert(!flat2em_expert_ids || flat2em_out != nullptr);
    assert((flat2em_out == nullptr) == (em_permute_scratch == nullptr));
    assert(row_bytes > 0 && (row_bytes % 16) == 0);
    assert(top_k > 0);
    assert(sm_count > 0);
    assert((recv_topk_weights_em == nullptr) == (recv_topk_weights_flat == nullptr));
    // QUANT_FWD: scale rows relocate alongside tokens; 16B-aligned like tokens.
    assert(scale_row_bytes >= 0 && (scale_row_bytes % 16) == 0);
    assert((scale_row_bytes > 0) == (recv_scales_em != nullptr && flat_scale_staging != nullptr));

    const unsigned int grid = local_permute_grid(sm_count, shuffle_sms);

    ::ht_ep::local_permute_dup_param_t p{};
    p.recv_x_em = recv_x_em;
    p.recv_topk_weights_em = recv_topk_weights_em;
    p.flat_staging = flat_staging;
    p.recv_topk_weights_flat = recv_topk_weights_flat;
    p.flat2em_slot_map = flat2em_slot_map;
    p.num_recv_tokens_dev = num_recv_tokens_dev;
    p.expert_token_offsets = expert_token_offsets;
    p.per_expert_counts_active = per_expert_counts_active;
    p.top_k = top_k;
    p.experts_per_rank = experts_per_rank;
    p.row_bytes = row_bytes;
    p.caller_num_recv_tokens = caller_num_recv_tokens;
    p.recv_scales_em = recv_scales_em;
    p.flat_scale_staging = flat_scale_staging;
    p.scale_row_bytes = scale_row_bytes;
    p.flat2em_out = flat2em_out;
    p.lerm_in = lerm_in;
    p.lerm_out = lerm_out;
    p.em_permute_scratch = em_permute_scratch;
    p.allow_overflow_drop = allow_overflow_drop;

    ::nccl_ep::ht::jit::launch_local_permute_dup(static_cast<int>(grid), p, recipe, flat2em_expert_ids, stream);
}

// Fused pull-count metadata publish, standalone ahead of the unfused head-sync kernel.
__global__ void lsa_map_publish_kernel(::ht_ep::lsa_map_publish_param_t p) {
    // Reset layout_ready to 0 before any publish stores complete so the downstream head-sync
    // kernel (ordered after this kernel on the same stream) sees a clean state for this round.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ::ht_ep::pull_layout_ready_reset(p.layout_ready);
    }
    const size_t meta_stride = ::ht_ep::pull_meta_stride(p.topk_off_bytes, p.tokens_per_rank);
    ::ht_ep::dispatch_pull_map_publish_grid(p.own_row, p.own_topk_snapshot, p.meta_ptrs, meta_stride,
        p.topk_off_bytes, p.tokens_per_rank, p.num_tokens, p.top_k, p.my_rank, p.lsa_team_size);
}

void launch_lsa_map_publish(
    const int32_t* own_row,
    const uint16_t* own_topk_snapshot,
    const uint8_t* const* meta_ptrs,
    int topk_off_bytes,
    int tokens_per_rank,
    int num_tokens,
    int top_k,
    int my_rank,
    int lsa_team_size,
    int32_t* layout_ready,
    int num_blocks,
    cudaStream_t stream) {
    EP_HOST_ASSERT(lsa_team_size > 0 && lsa_team_size <= ::ht_ep::kPullMaxLsaRanks);
    ::ht_ep::lsa_map_publish_param_t p{};
    p.own_row = own_row;
    p.own_topk_snapshot = own_topk_snapshot;
    for (int i = 0; i < lsa_team_size; i++) p.meta_ptrs[i] = meta_ptrs[i];
    p.topk_off_bytes = topk_off_bytes;
    p.tokens_per_rank = tokens_per_rank;
    p.num_tokens = num_tokens;
    p.top_k = top_k;
    p.my_rank = my_rank;
    p.lsa_team_size = lsa_team_size;
    p.layout_ready = layout_ready;
    lsa_map_publish_kernel<<<num_blocks, 256, 0, stream>>>(p);
}

ncclResult_t launch_dispatch_pull(
    void* recv_x_em,
    float* recv_topk_weights_em,
    void* recv_x_scale_em,
    int32_t* flat2em_slot_map,
    int32_t* srcpos_map,
    int32_t* recv_slot_to_src,
    const void* const* peer_input_ptrs,
    const float* const* peer_weight_ptrs,
    const void* const* peer_scale_ptrs,
    int32_t* num_recv_tokens_dev,
    int64_t* expert_token_offsets,
    int32_t* per_expert_counts_active,
    int top_k,
    int experts_per_rank,
    int row_bytes,
    int scale_row_bytes,
    int caller_num_recv_tokens,
    int tokens_per_rank,
    int lsa_team_size,
    int sm_count,
    unsigned int shuffle_sms,
    ncclEpDispQuant_t recipe,
    ncclDevComm_t* dcomm,
    uint32_t* head_sync_flag,
    uint32_t* grid_barrier_counter,
    cudaStream_t stream,
    bool unfused_sync,
    // A null layout_ready selects the prebuilt scan maps.
    const uint8_t* const* meta_ptrs,
    int topk_off_bytes,
    int32_t* rank_cursor,
    int32_t* expert_cursor,
    int32_t* layout_ready,
    int my_rank,
    int max_recv_tokens_per_rank,
    int flat_recv_capacity,
    int em_alignment,
    bool allow_overflow_drop,
    const int32_t* own_row,
    const uint16_t* own_topk_snapshot,
    int num_tokens,
    uint8_t* own_meta_staging,
    const int32_t* cached_cnt_rows,
    void* caller_offsets,
    bool caller_offsets_has_total,
    void* caller_counts,
    void* caller_recv_total,
    bool caller_out_is_int64,
    bool nucs,
    bool flat,
    int64_t* recv_topk_idx,
    int output_expert_base,
    int32_t* retained_slots,
    bool claim_dynamic,
    bool source_order,
    const dispatch_signal_param_t& signal,
    bool use_pdl,
    const float* stage_weights_src,
    float* stage_weights_dst,
    int stage_weights_count) {
    assert(experts_per_rank > 0 && top_k <= ::ht_ep::kPullDispatchMaxActive);
    assert(row_bytes > 0 && (row_bytes % 16) == 0);
    assert(top_k > 0);
    assert(sm_count > 0);
    assert(tokens_per_rank > 0 && lsa_team_size > 0);
    assert((recv_topk_weights_em == nullptr) == (peer_weight_ptrs == nullptr));
    const bool fwd = recipe == NCCL_EP_DISP_QUANT_FWD;
    // Couple scale operands to scale_row_bytes: a zero-recv (eager) fwd rank relocates no rows.
    assert(scale_row_bytes >= 0 && (scale_row_bytes % 16) == 0);
    assert((scale_row_bytes > 0) == (recv_x_scale_em != nullptr && peer_scale_ptrs != nullptr));

    const unsigned int grid = local_permute_grid(sm_count, shuffle_sms);

    ::ht_ep::dispatch_pull_param_t p{};
    p.flat = flat;
    p.recv_topk_idx = recv_topk_idx;
    p.output_expert_base = output_expert_base;
    p.retained_slots = retained_slots;
    p.recv_x_em = recv_x_em;
    p.recv_topk_weights_em = recv_topk_weights_em;
    p.recv_x_scale_em = fwd ? static_cast<uint8_t*>(recv_x_scale_em) : nullptr;
    p.flat2em_slot_map = flat2em_slot_map;
    p.srcpos_map = srcpos_map;
    p.recv_slot_to_src = recv_slot_to_src;
    EP_HOST_ASSERT(lsa_team_size > 0 && lsa_team_size <= ::ht_ep::kPullMaxLsaRanks);
    for (int i = 0; i < lsa_team_size; i++) {
        p.peer_input_ptrs[i] = peer_input_ptrs[i];
        if (peer_weight_ptrs != nullptr) p.peer_weight_ptrs[i] = peer_weight_ptrs[i];
        if (peer_scale_ptrs != nullptr) p.peer_scale_ptrs[i] = peer_scale_ptrs[i];
    }
    p.num_recv_tokens_dev = num_recv_tokens_dev;
    p.expert_token_offsets = expert_token_offsets;
    p.per_expert_counts_active = per_expert_counts_active;
    p.top_k = top_k;
    p.experts_per_rank = experts_per_rank;
    p.row_bytes = row_bytes;
    p.scale_row_bytes = fwd ? scale_row_bytes : 0;
    p.caller_num_recv_tokens = caller_num_recv_tokens;
    p.tokens_per_rank = tokens_per_rank;
    p.lsa_team_size = lsa_team_size;
    p.dcomm = dcomm;
    p.head_sync_flag = head_sync_flag;
    p.grid_barrier_counter = grid_barrier_counter;
    p.unfused_sync = unfused_sync;
    p.sig = signal;
    assert(!unfused_sync || !use_pdl);
    assert(!flat || !use_pdl);
    assert(stage_weights_count == 0 || (layout_ready != nullptr && !unfused_sync));
    p.use_pdl = use_pdl;
    p.stage_weights_src = stage_weights_src;
    p.stage_weights_dst = stage_weights_dst;
    p.stage_weights_count = stage_weights_count;
    // Every path: the signaled pull also uses them to find the tile an overflow-drop budget ends inside.
    p.max_recv_tokens_per_rank = max_recv_tokens_per_rank;
    p.allow_overflow_drop = allow_overflow_drop;
    // Fused pull-count: layout_ready != nullptr is what jit::launch_dispatch_pull checks to
    // select the MAP-warp-group variant, so every field here must be set together.
    if (layout_ready != nullptr) {
        for (int i = 0; i < lsa_team_size; i++) p.meta_ptrs[i] = meta_ptrs[i];
        p.topk_off_bytes = topk_off_bytes;
        p.rank_cursor = rank_cursor;
        p.expert_cursor = expert_cursor;
        p.layout_ready = layout_ready;
        p.my_rank = my_rank;
        p.flat_recv_capacity = flat_recv_capacity;
        p.em_alignment = em_alignment;
        p.claim_dynamic = claim_dynamic;
        p.source_order = source_order;
        p.own_row = own_row;
        p.own_topk_snapshot = own_topk_snapshot;
        p.num_tokens = num_tokens;
        p.own_meta_staging = own_meta_staging;
        p.cached_cnt_rows = cached_cnt_rows;
        p.caller_offsets = caller_offsets;
        p.caller_offsets_has_total = caller_offsets_has_total;
        p.caller_counts = caller_counts;
        p.caller_recv_total = caller_recv_total;
        p.caller_out_is_int64 = caller_out_is_int64;
    }

    if (unfused_sync) {
        if (layout_ready != nullptr) {
            launch_lsa_map_publish(own_row, own_topk_snapshot, meta_ptrs, topk_off_bytes, tokens_per_rank, num_tokens,
                top_k, my_rank, lsa_team_size, layout_ready, static_cast<int>(grid), stream);
        }
        NCCLCHECK(jit::launch_lsa_head_sync(dcomm, head_sync_flag, stream));
    }
    const ncclResult_t status =
        ::nccl_ep::ht::jit::launch_dispatch_pull(static_cast<int>(grid), p, recipe, stream, nucs);
    if (status != ncclSuccess) return status; // skip the tail sync: the kernel never launched
    if (unfused_sync) {
        NCCLCHECK(jit::launch_lsa_tail_sync(dcomm, grid_barrier_counter, head_sync_flag, stream));
    }
    return ncclSuccess;
}

size_t dispatch_permute_scratch_ints(int experts_per_rank, size_t tiles) {
    return ::ht_ep::local_permute_scratch_ints(experts_per_rank, tiles);
}

int dispatch_permute_num_blocks(
    int sm_count, unsigned int shuffle_sms, int row_bytes, int scale_row_bytes, int experts_per_rank, bool rebuild) {
    const int smem = ::nccl_ep::ht::jit::local_permute_dup_dynamic_smem_bytes(
        row_bytes, scale_row_bytes, experts_per_rank, rebuild);
    return static_cast<int>(local_permute_grid(sm_count, shuffle_sms)) *
           ::nccl_ep::ht::jit::pick_dup_blocks_per_sm(row_bytes / 16, smem);
}

size_t dispatch_permute_smem_bytes(int row_bytes, int scale_row_bytes, int experts_per_rank, bool rebuild) {
    return static_cast<size_t>(::nccl_ep::ht::jit::kLocalPermuteDupStaticSmemBytes +
                               ::nccl_ep::ht::jit::local_permute_dup_dynamic_smem_bytes(
                                   row_bytes, scale_row_bytes, experts_per_rank, rebuild));
}

size_t dispatch_pull_smem_bytes(int hidden_int4, bool flat) {
    return ::nccl_ep::ht::jit::pull_static_smem_bytes(1, 0, flat, false) +
           static_cast<size_t>(::nccl_ep::ht::jit::pull_dynamic_smem_bytes(hidden_int4, 0, 1));
}

size_t dispatch_pull_chunk_table_bytes(int lsa_team_size, int tokens_per_rank) {
    return static_cast<size_t>(lsa_team_size) * nccl_ep::ceil_div(tokens_per_rank, ::ht_ep::kPullDispatchChunkTokens) *
           ::ht_ep::kPullDispatchChunkEntryBytes;
}

size_t dispatch_pull_cursor_ints(int lsa_team_size, int experts_per_rank, int tokens_per_rank, bool lookback) {
    const size_t rows = lookback ? static_cast<size_t>(lsa_team_size) * experts_per_rank : 0u;
    return ::ht_ep::pull_lookback_offset_ints(lsa_team_size, experts_per_rank) +
           rows * ::ht_ep::pull_lookback_row_ints(tokens_per_rank);
}

bool dispatch_pull_lookback_used(int lsa_team_size, int tokens_per_rank, int sm_count) {
    return ::ht_ep::pull_lookback_used(lsa_team_size, tokens_per_rank, sm_count);
}

size_t comb_stage_stride_bytes(int row_bytes, bool reserve_prob) {
    return static_cast<size_t>(::ht_ep::comb_stage_stride_bytes(row_bytes, reserve_prob));
}

int combine_push_tile_bytes(int row_bytes, int chunk_bytes) {
    return ::ht_ep::combine_push_chunk_tile_int4(row_bytes / 16, chunk_bytes / 16) * 16;
}

int combine_push_max_signal_chunks(int row_bytes, int chunk_bytes, int top_k) {
    const int lanes = ::ht_ep::combine_push_group_threads(row_bytes / 16, chunk_bytes / 16, top_k);
    return ::ht_ep::combine_push_max_signal_chunks(lanes, top_k);
}

size_t dispatch_pull_order_bucket_bytes(int lsa_team_size, int tokens_per_rank) {
    return ::ht_ep::pull_order_bucket_bytes(lsa_team_size, tokens_per_rank);
}

size_t dispatch_pull_order_pool_cap_bytes() {
    return ::ht_ep::kPullOrderMaxPoolBytes;
}

ncclResult_t launch_combine_reduce(
    void* flat_staging,
    const void* recv_x_em,
    const int32_t* flat2em_slot_map,
    const int32_t* num_recv_tokens_dev,
    const float* em_weights_in,
    float* flat_weights_out,
    int top_k,
    int hidden,
    int input_row_bytes,
    int caller_num_recv_tokens,
    int sm_count,
    unsigned int shuffle_sms,
    cudaStream_t stream,
    ncclDataType_t token_dtype,
    ncclEpCombQuant_t combine_recipe) {
    assert(input_row_bytes > 0 && (input_row_bytes % 16) == 0);
    assert(top_k > 0);
    assert(sm_count > 0);
    assert((em_weights_in == nullptr) == (flat_weights_out == nullptr));
    // The row the kernel writes: the caller's row for NONE, the packed
    // [FP8 H | E8M0 H/32] row for MXFP8. Derived forwards from hidden.
    const int packed_row_bytes =
        ::nccl_ep::combine_recipe_packed_row_bytes(combine_recipe, hidden, input_row_bytes);
    // MXFP8 needs hidden a multiple of NCCL_EP_MXFP8_HIDDEN_ALIGN so the scale row is
    // 16B-aligned for TMA; validateCombineRecipe enforces it at the API boundary.
    if (combine_recipe == NCCL_EP_COMB_QUANT_MXFP8 && (hidden % NCCL_EP_MXFP8_HIDDEN_ALIGN) != 0) {
        fprintf(stderr,
                "NCCL EP error: MXFP8 combine reduce hidden=%d is not a multiple of %d\n",
                hidden, NCCL_EP_MXFP8_HIDDEN_ALIGN);
        return ncclInternalError;
    }

    const unsigned int grid = local_permute_grid(sm_count, shuffle_sms);

    ::ht_ep::local_permute_reduce_param_t p{};
    p.flat_staging = flat_staging;
    p.recv_x_em = recv_x_em;
    p.flat2em_slot_map = flat2em_slot_map;
    p.num_recv_tokens_dev = num_recv_tokens_dev;
    p.em_weights_in = em_weights_in;
    p.flat_weights_out = flat_weights_out;
    p.top_k = top_k;
    p.row_bytes = packed_row_bytes;
    p.caller_num_recv_tokens = caller_num_recv_tokens;

    return ::nccl_ep::ht::jit::launch_local_permute_reduce(
        top_k,
        input_row_bytes,
        static_cast<int>(grid),
        p,
        stream,
        token_dtype,
        combine_recipe);
}

ncclResult_t launch_combine_push(
    void* const* peer_staging_ptrs,
    const void* recv_x_em,
    const int32_t* flat2em_slot_map,
    const int32_t* recv_slot_to_src,
    const int32_t* num_recv_tokens_dev,
    ncclDevComm_t* dcomm,
    uint32_t* head_sync_flag,
    uint32_t* grid_barrier_counter,
    int top_k,
    int row_bytes,
    int caller_num_recv_tokens,
    int my_lsa_rank,
    int tokens_per_rank,
    int lsa_team_size,
    int ep_size,
    unsigned int device_sm,
    int sm_count,
    unsigned int shuffle_sms,
    cudaStream_t stream,
    ncclDataType_t token_dtype,
    ncclEpCombQuant_t combine_recipe,
    const int32_t* ready,
    int chunk_int4,
    int chunk_begin,
    int chunk_end,
    const float* topk_weights_em,
    const int32_t* srcpos_map,
    bool backward,
    bool unfused_sync,
    bool claim_dynamic,
    bool nucs,
    bool flat,
    size_t row_flag_offset,
    ::nccl_ep::CombinePushStore store,
    bool force_ring,
    ::nccl_ep::CombinePushLaunch* launch_record,
    uint32_t* push_done,
    uint64_t* push_call,
    bool use_pdl,
    const uint32_t* peer_gate_inbox,
    const uint32_t* peer_gate_count,
    uint64_t peer_gate_timeout_ns) {
    assert(row_bytes > 0 && (row_bytes % 16) == 0);
    assert(top_k > 0);
    assert(sm_count > 0);
    assert(tokens_per_rank > 0 && lsa_team_size > 0);
    assert(!use_pdl || (ready == nullptr && !flat && !unfused_sync));
    assert((push_done != nullptr) == (ready != nullptr) && (ready == nullptr || !unfused_sync));
    assert((ready != nullptr) == (chunk_int4 > 0));
    assert(0 <= chunk_begin && chunk_begin < chunk_end && (ready != nullptr || chunk_begin == 0));
    assert(my_lsa_rank >= 0 && my_lsa_rank < lsa_team_size);
    // Checked in release builds too: a wrong gate setup skips the head barrier without a gate.
    if ((peer_gate_inbox == nullptr) != (peer_gate_count == nullptr)) {
        std::fprintf(stderr, "[nccl_ep] combine push: peer gate needs both the inbox and the count\n");
        return ncclInvalidArgument;
    }
    if (ready != nullptr && peer_gate_inbox != nullptr) {  // the gate needs unfused sync; a signaled push rejects it
        std::fprintf(stderr, "[nccl_ep] combine push: the signaled push does not support the peer gate\n");
        return ncclInvalidArgument;
    }
    if (flat && peer_gate_inbox != nullptr) {  // the flat push has no peer gate: it keeps the head barrier
        std::fprintf(stderr, "[nccl_ep] combine push: the flat layout does not support the peer gate\n");
        return ncclInvalidArgument;
    }
    assert(ready == nullptr || !flat);
    assert(push_call == nullptr || (row_flag_offset != 0 && chunk_begin == 0 && !flat));
    // A zero-recv rank (eager mode) pushes nothing but must still launch to
    // participate in the head-gate and tail sync; its empty EM input
    // weights are null, so only require topk_weights_em when it has recv tokens.
    assert(!backward || (srcpos_map != nullptr &&
                         (topk_weights_em != nullptr || caller_num_recv_tokens == 0)));
    // The packed MXFP8 row is only 16B-aligned for hidden multiples of NCCL_EP_MXFP8_HIDDEN_ALIGN,
    // and only the expert-major reduce quantizes; validateCombineRecipe enforces both at the API.
    if (combine_recipe == NCCL_EP_COMB_QUANT_MXFP8 &&
        (flat || token_dtype != ncclBfloat16 || ((row_bytes / 2) % NCCL_EP_MXFP8_HIDDEN_ALIGN) != 0)) {
        fprintf(stderr, "NCCL EP error: MXFP8 push combine needs expert-major BF16 rows, hidden a multiple of %d\n",
                NCCL_EP_MXFP8_HIDDEN_ALIGN);
        return ncclInternalError;
    }

    const unsigned int grid = local_permute_grid(sm_count, shuffle_sms);

    ::ht_ep::combine_push_param_t p{};
    p.flat = flat;
    EP_HOST_ASSERT(lsa_team_size > 0 && lsa_team_size <= ::ht_ep::kPullMaxLsaRanks);
    for (int i = 0; i < lsa_team_size; i++) {
        p.peer_staging_ptrs[i] = peer_staging_ptrs[i];
    }
    p.recv_x_em = recv_x_em;
    p.flat2em_slot_map = flat2em_slot_map;
    p.recv_slot_to_src = recv_slot_to_src;
    p.num_recv_tokens_dev = num_recv_tokens_dev;
    p.dcomm = dcomm;
    p.head_sync_flag = head_sync_flag;
    p.grid_barrier_counter = grid_barrier_counter;
    p.top_k = top_k;
    p.row_bytes = row_bytes;
    p.caller_num_recv_tokens = caller_num_recv_tokens;
    p.my_lsa_rank = my_lsa_rank;
    p.tokens_per_rank = tokens_per_rank;
    p.lsa_team_size = lsa_team_size;
    p.topk_weights_em = topk_weights_em;
    p.srcpos_map = srcpos_map;
    p.unfused_sync = unfused_sync;
    // A signaled push claims each chunk's rows dynamically.
    p.claim_dynamic = claim_dynamic || ready != nullptr;
    p.row_flag_offset = row_flag_offset;
    p.ready = ready;
    p.chunk_int4 = chunk_int4;
    p.chunk_begin = chunk_begin;
    p.chunk_end = chunk_end;
    p.push_done = push_done;
    p.push_call = push_call;
    p.use_pdl = use_pdl;
    p.peer_gate_inbox = peer_gate_inbox;
    p.peer_gate_count = peer_gate_count;
    p.peer_gate_timeout_ns = peer_gate_timeout_ns;

    // The peer gate (checked inside the push, see combine_push kPeerGate) replaces the head barrier.
    if (unfused_sync && peer_gate_inbox == nullptr) NCCLCHECK(jit::launch_lsa_head_sync(dcomm, head_sync_flag, stream));
    const ncclResult_t status = ::nccl_ep::ht::jit::launch_combine_push(
        top_k, row_bytes, static_cast<int>(grid), ep_size, device_sm, p, stream, combine_recipe,
        token_dtype, backward, nucs, store, force_ring, launch_record);
    if (status != ncclSuccess) return status; // skip the tail sync: the kernel never launched
    if (unfused_sync) {
        NCCLCHECK(jit::launch_lsa_tail_sync(dcomm, grid_barrier_counter, head_sync_flag, stream));
    }
    return ncclSuccess;
}

ncclResult_t launch_comb_peer_signal(
    uint32_t* const* peer_slots,
    uint32_t* count,
    int lsa_team_size,
    cudaStream_t stream) {
    assert(lsa_team_size > 0 && lsa_team_size <= ::ht_ep::kPullMaxLsaRanks);
    ::ht_ep::comb_peer_signal_param_t p{};
    for (int i = 0; i < lsa_team_size; i++) p.peer_slots[i] = peer_slots[i];
    p.count = count;
    p.lsa_team_size = lsa_team_size;
    return jit::launch_comb_peer_signal(p, stream);
}

ncclResult_t launch_combine_reduce_stage(
    void* attn_output,
    const void* staging,
    const uint16_t* topk_idx,
    int num_topk,
    int experts_per_rank,
    int experts_per_lsa_team,
    int num_combined_tokens,
    int lsa_team_size,
    int row_bytes,
    int sm_count,
    unsigned int shuffle_sms,
    cudaStream_t stream,
    ncclDataType_t token_dtype,
    ncclEpCombQuant_t combine_recipe,
    float* combined_topk_weights,
    int top_k,
    bool backward,
    int32_t* retained_slots,
    bool flat,
    int col_begin_int4,
    int col_end_int4,
    uint32_t* push_done,
    const uint64_t* push_call) {
    assert(row_bytes > 0 && (row_bytes % 16) == 0);
    assert(sm_count > 0);
    assert(lsa_team_size > 0);
    assert(0 <= col_begin_int4 && col_begin_int4 < col_end_int4 && col_end_int4 <= row_bytes / 16);
    // A rank with no source tokens has no local reduction work and may have null output storage. A reduce that
    // counts its call still launches.
    if (num_combined_tokens == 0 && push_done == nullptr) {
        return ncclSuccess;
    }
    assert(!backward || top_k > 0);
    // A split reduce gathers the weights in one of its launches only.
    assert(!backward || combined_topk_weights != nullptr || num_combined_tokens == 0 || col_begin_int4 != 0 ||
           col_end_int4 != row_bytes / 16);

    const unsigned int grid = local_permute_grid(sm_count, shuffle_sms);

    ::ht_ep::combine_reduce_param_t p{};
    p.retained_slots = retained_slots;
    p.attn_output = attn_output;
    p.staging = staging;
    p.topk_idx = topk_idx;
    p.num_topk = num_topk;
    p.experts_per_rank = experts_per_rank;
    p.experts_per_lsa_team = experts_per_lsa_team;
    p.num_combined_tokens = num_combined_tokens;
    p.lsa_team_size = lsa_team_size;
    p.row_bytes = row_bytes;
    p.combined_topk_weights = combined_topk_weights;
    p.top_k = top_k;
    p.col_begin_int4 = col_begin_int4;
    p.col_end_int4 = col_end_int4;
    p.push_done = push_done;
    p.push_call = push_call;

    return ::nccl_ep::ht::jit::launch_combine_reduce_stage(
        row_bytes, static_cast<int>(grid), p, stream, combine_recipe, token_dtype, backward, flat);
}

} // namespace ht
} // namespace nccl_ep
