/*
 * Portions of this file are adapted from DeepEP (https://github.com/deepseek-ai/DeepEP).
 * Copyright (c) 2025 DeepSeek. Licensed under the MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "nccl_ep.h"
#include "quantization_recipe.hpp"
#include <cstdint>
#include <cuda_runtime.h>
#include <nccl.h>
#include "nccl_device.h"
#include "ep_enums.h"
#include "common.hpp"
#include "nccl_ep_env.h"
#include "ht_ep_configs.cuh"

namespace nccl_ep {
struct CombinePushLaunch;  // ht_chunk_config.hpp
namespace ht {

// Paths of the implementation headers.
#define NCCL_EP_HT_ORDERED_IMPL_HEADER "device/ht_ep.cuh"
#define NCCL_EP_HT_UNORDERED_IMPL_HEADER "device/ht/unordered/ht_ep_unordered.cuh"

inline HtKernelImpl ht_select_kernel_impl(const ncclEpEnvConfig* env) {
    // Index into nccl_ep_env.h's ht_gin_protocols: 0 = ORDERED, 1 = UNORDERED.
    const bool unordered = env != nullptr && env->ht_gin_protocol.is_set && env->ht_gin_protocol.value.ul == 1;
    return unordered ? HtKernelImpl::kUnordered : HtKernelImpl::kOrdered;
}

// Path of the implementation header, as the JIT -I roots resolve it.
inline const char* ht_impl_header(HtKernelImpl impl) {
    return impl == HtKernelImpl::kUnordered ? NCCL_EP_HT_UNORDERED_IMPL_HEADER : NCCL_EP_HT_ORDERED_IMPL_HEADER;
}

// Namespace enclosing the kernel templates in that header.
inline const char* ht_impl_namespace(HtKernelImpl impl) {
    return impl == HtKernelImpl::kUnordered ? "ht_gin_unordered" : "ht_ep";
}

// Source-token granularity of flat fused metadata. Each chunk carries one
// deduplicated count per destination rank; payload width does not affect it.
constexpr int kFlatMetadataChunkTokens = 256;

// Count-mode receiver-table row width cap (fixed [flat2em|weights] row stride in the group
// IPC tables). Also caps HT EM local-permute num_topk (local_permute_reduce packs in
// ceil(kEpCountMaxTopk/32) warp chunks).
constexpr int kEpCountMaxTopk = 64;

// ============================================================================
// Runtime constants (from ep_group, not hardcoded):
//   lsa_team_size  - ncclTeamLsa(comm).nRanks  (1..NCCL_EP_HT_MAX_LSA_TEAM_SIZE)
//   rdma_team_size - ncclTeamRail(comm).nRanks
//   num_local_experts, hidden
//
// Kernels are JIT-compiled per (lsa_team_size, num_lsa_teams, ...); templates
// size their register/SMEM arrays exactly to the JIT lsa_team_size, so any
// value in [1, NCCL_EP_HT_MAX_LSA_TEAM_SIZE] works.  The only runtime
// precondition is the S2D cp.async.bulk alignment asserted in dispatch_impl
// (matters when s2d_inner_dim is not a multiple of 4).
// ============================================================================

// ============================================================================
// Kernel: Convert sparse topk_idx to dense routing map
// ============================================================================
// NCCL API uses sparse format: topk_idx[token][k] = expert_id
// HT uses bitmap format, byte-padded per LSA-team: each team's experts occupy
// their own ceil(experts_per_lsa_team/8)-byte block within the row.
// cached_topk_idx stores expert ids as int32 (narrower than any caller int64 topk_idx; expert
// ids always fit int32).
template <typename TopkIdxT>
void convert_topk_to_routing_map(
    const TopkIdxT* topk_idx,
    uint8_t* routing_bitmap,
    int32_t* cached_topk_idx,  // nullable; when non-null, caches the row in the same pass
    int num_tokens,
    int max_tokens,            // tail bound; rows [num_tokens, max_tokens) are zeroed
    int num_topk,
    int experts_per_lsa_team,        // = LSA_TEAM_SIZE * experts_per_rank
    int experts_per_lsa_team_packed, // = ceil(experts_per_lsa_team / 8)
    int row_bytes,                   // per-token stride = experts_per_lsa_team_packed * num_lsa_teams
    cudaStream_t stream);

// ============================================================================
// Count-exchange (push dispatch): builds per-source-rank count rows from topk_idx
// and reduces them into receiver layout on the unfused path. Push-dispatch only;
// pull dispatch (below) uses its own count-row builder.
// ============================================================================

// Count-exchange path: per-destination-rank and per-expert send-count histogram from topk_idx.
// topk_idx is read in its native width; cached_topk_idx stores expert ids as int32.
template <typename TopkIdxT>
void build_count_metadata(
    const TopkIdxT* topk_idx,
    int32_t* cached_topk_idx,  // [num_tokens, num_topk] cache copy for prob rebuild + combine, nullable
    int num_tokens,
    int num_topk,
    int experts_per_rank,
    int num_world_dst_ranks,
    int num_experts,           // num_world_dst_ranks * experts_per_rank
    int32_t* cnt_rank,         // [num_world_dst_ranks], pre-zeroed
    int32_t* cnt_expert,       // [num_experts], pre-zeroed, nullable
    int tokens_per_chunk,      // dispatch source-chunk width
    int32_t* own_chunk_rank,   // own-LSA-team slice [num_chunks, lsa_team_size], pre-zeroed, nullable
    int lsa_team_size,                       // dest ranks per LSA team
    int num_lsa_teams,                       // must be 1 (count mode is single-LSA-team only)
    uint64_t* token_dst_rank_bitmap, // [num_tokens] per-token dest-rank bitmap, nullable
    int32_t* per_src_lteam_num_tokens, // [num_lsa_teams] token counts; only own slot written (single-LSA: [1]), nullable
    int my_lteam,
    bool* rdma_to_attn_map,    // this-LSA-team slice; rdma_to_attn_map[r2a_offset+token], nullable
    int r2a_offset,            // my_lteam * rdma_per_lsa_sz
    int num_sms,               // grid cap = scan preprocessing SM count; kernel grid-strides
    cudaStream_t stream);

// compute_layout_info: unfused count path (EM and Flat). Reduces the world-AllGathered
// per-source count rows into per-expert recv counts and writes the caller layout
// tensors. The reduction is order-independent, so it is valid whether count mode's
// current single-LSA-team constraint holds or is later lifted to multiple LSA teams
// (multinode). Counts/offsets exclude dropped tokens; recv_total_counter reports
// the pre-drop total (same DROP contract as scan mode).
void compute_layout_info(
    const int32_t* cached_cnt_rows,    // [num_src_ranks * (num_src_ranks + num_experts)]
    int num_src_ranks,             // nRanks
    int num_experts,               // num_src_ranks * experts_per_rank (world)
    int experts_per_rank,
    int my_rank,
    int em_alignment,              // dispatch_output_per_expert_alignment
    int max_recv_tokens_per_rank,  // recv budget / DROP capacity
    bool allow_overflow_drop,
    bool out_is_int64,             // dtype of caller counts/offsets
    int64_t* em_internal_offsets,  // [experts_per_rank + 1] handle expert_token_offsets
    void* em_padded_out_counts,    // caller expert_counters
    void* em_out_offsets,          // caller expert_offsets, nullable
    bool em_out_offsets_has_total, // em_out_offsets has experts_per_rank + 1 entries
    int32_t* em_actual_counts_out, // handle authoritative counts, nullable
    void* recv_total_counter,      // caller recv_total_counter, nullable
    int32_t* num_tokens_for_experts, // handle FLAT recv count (unpadded); nullable
    bool is_flat,                  // Flat layout: recv budget check and recv_total_counter use the
                                   // rank-level count, not the per-expert sum (no EM zones)
    cudaStream_t stream);

// ============================================================================
// Pull dispatch (kPullPush): order-preserving uint16 topk map, replacing the bitmap
// routing map. Pull-side count-exchange helpers (receiver count-row build) belong
// here too, next to pack_topk_idx.
// ============================================================================

// Pull dispatch: order-preserving alternative to the bitmap routing map. Emits each
// token's top-k global expert ids as uint16 (row stride = num_topk), kTopkIdxInvalid
// for empty slots and tail rows [num_tokens, max_tokens). cached_topk_idx mirrors the
// uint16 output into a handle-local snapshot for push combine; nullable.
template <typename TopkIdxT>
void pack_topk_idx(
    const TopkIdxT* topk_idx,
    uint16_t* topk_idx_u16,
    uint16_t* cached_topk_idx,
    int num_tokens,
    int max_tokens,
    int num_topk,
    cudaStream_t stream);

// Fused pull-count: pack the handle-local top-k snapshot to uint16 and accumulate its
// send-count histogram (per-source-rank and per-expert) in one pass, feeding
// dispatch_pull_param_t's own_row/own_topk_snapshot inputs directly. The kernel zeroes the count
// row first; row_sync is the handle's [2] words, zero between launches.
template <typename TopkIdxT>
void pack_topk_and_count_row(
    const TopkIdxT* topk_idx,
    uint16_t* topk_idx_u16,
    int num_tokens,
    int max_tokens,
    int num_topk,
    int experts_per_rank,
    int num_experts,
    int32_t* cnt_rank,
    int32_t* cnt_expert,
    int num_sms,
    cudaStream_t stream,
    int32_t* chunk_counts,
    int32_t* row_sync);

// ============================================================================
// Kernel: Convert sparse topk_weights to dense prob (for dispatch input)
// ============================================================================
// NCCL API uses sparse format: topk_weights[token][k] = weight, topk_idx[token][k] = expert_id
// HT uses dense format: prob[token][expert] = weight (0 for non-selected)
template <typename TopkIdxT>
void sparse_to_dense_prob(
    const TopkIdxT* topk_idx,     // [num_tokens, topk] - which experts
    const float* topk_weights,    // [num_tokens, topk] - weights for those experts
    float* dense_prob,            // [num_tokens, num_experts] - output dense prob (pre-zeroed)
    int num_tokens,
    int num_topk,
    int num_experts,
    cudaStream_t stream);


// ============================================================================
// Compact FWD payload: original-order [K fp32 weights][K uint16 IDs],
// padded as one byte row to 16 bytes. Every output word is written (no clear).
// num_experts <= 65535; 65535 is reserved as the invalid-ID sentinel.
template <typename TopkIdxT>
void dispatch_prob_input_to_compact(
    const TopkIdxT* topk_idx, const float* topk_weights, float* wire_prob,
    int num_tokens, int num_topk, int num_experts, int wire_prob_floats, cudaStream_t stream);

// Decode compact rows in source top-k order, or ascending expert order when
// topk_order=false. FLAT rows have a packed prefix; EM has one weight per slot.
// Save each weight's source column for backward (uint8 when topk <= 255, otherwise
// uint16; the maximum value marks padding). Optional flat_expert_ids stores local
// IDs that EM permutation replaces with matching output slots.
void dispatch_prob_compact_to_output(
    const float* wire_prob, const bool* local_expert_routing_map,
    void* wire_prob_pos,
    float* recv_topk_weights, int64_t* recv_topk_idx, int num_recv_tokens,
    const int32_t* num_recv_tokens_dev,
    int topk, int experts_per_rank, int wire_prob_floats, int global_expert_offset,
    ncclEpExpertIdKind_t recv_topk_idx_kind, bool expert_major, bool lerm_bitmap,
    const int64_t* expert_token_offsets, const int32_t* per_expert_counts_active,
    int32_t* flat_expert_ids, bool topk_order, cudaStream_t stream);

// ============================================================================
// Kernel: Convert sparse topk_weights to dense prob (for combine input)
// ============================================================================
// Used for combine backward pass. Unlike dispatch which has explicit topk_idx,
// combine uses local_expert_routing_map to determine expert positions.
// The order matches dispatch output (dense_to_sparse_prob): experts scanned in order 0,1,2...
// NOTE: No topk_idx needed - expert mapping comes from local_expert_routing_map
void sparse_to_dense_prob_combine(
    const float* topk_weights, // [num_tokens, topk] - sparse weights from combine input
    const bool* local_expert_routing_map, // [num_tokens, experts_per_rank] - from handle
    float* dense_prob, // [num_tokens, experts_per_lsa_team] - output (pre-zeroed)
    int num_tokens,
    int num_topk,
    int experts_per_rank,
    int experts_per_lsa_team, // = experts_per_rank * ranks_per_lsa_team
    int local_rank, // rank within lsa team
    bool lerm_bitmap, // count mode: LERM is a ceil(epr/64)-word packed bitmap per token
    cudaStream_t stream);

// Scatter gradients to source top-k columns saved by the preceding FWD decode.
// Padding positions are skipped without reading the corresponding input weight.
void combine_prob_input_to_compact(
    const float* topk_weights, // [num_tokens, prob_stride] - sparse weights from combine input
    const void* wire_prob_pos, // same shape; uint8 for num_topk<=255, otherwise uint16
    float* compact_prob, // [num_tokens, prob_row_floats] - output (pre-zeroed)
    int num_tokens,
    int prob_stride, // FLAT/em-permute: num_topk; EM 1D: 1
    int num_topk,
    int prob_row_floats, // = round_up(num_topk, 4)
    cudaStream_t stream);

// ============================================================================
// Kernel: Convert dense prob output to sparse format (for dispatch output)
// ============================================================================
// HT outputs: dense_prob[recv_token][experts_per_lsa_team]
// HT expects: recv_topk_weights[recv_token][topk], recv_topk_idx[recv_token][topk]
// Uses local_expert_routing_map to know which experts each token is routed to.
// recv_topk_idx numbering is selected by recv_topk_idx_kind:
//   LOCAL  -- per-rank local expert id (0-based within this rank); default.
//   GLOBAL -- wire-format global expert id (= global_expert_offset + local_id),
//             matching the LL rank-major GLOBAL contract.
// recv_topk_idx_kind must be resolved (no AUTO) by the caller.
void dense_to_sparse_prob(
    const float* dense_prob, // [num_recv_tokens, experts_per_lsa_team] - from IPC buffer
    const bool* local_expert_routing_map, // [num_recv_tokens, experts_per_rank] - from preprocessing
    float* recv_topk_weights, // EM: [N]; FLAT/RM: [N, topk]
    int64_t* recv_topk_idx, // [num_recv_tokens, topk] - LOCAL or GLOBAL expert id (see kind); nullptr under EM
    int num_recv_tokens,
    const int32_t* num_recv_tokens_dev, // Flat rows, or padded extent for direct EM.
    int topk,
    int experts_per_rank,
    int experts_per_lsa_team, // = experts_per_rank * ranks_per_lsa_team
    int local_rank, // rank within lsa team
    int global_expert_offset, // = group_rank * experts_per_rank; added to local id under GLOBAL
    ncclEpExpertIdKind_t recv_topk_idx_kind,
    bool expert_major, // true = 1D recv_topk_weights, false = 2D
    bool lerm_bitmap, // count mode: LERM is a ceil(epr/64)-word packed bitmap per token
    cudaStream_t stream);

// Combine BWD output: sparse k-slot writeback keyed by FWD-input cached_topk_idx.
template <typename TopkIdxT>
void dense_to_sparse_prob_combine(
    const float* dense_prob, // [num_tokens, num_experts]
    const TopkIdxT* cached_topk_idx, // [num_tokens, topk]
    float* combined_topk_weights, // [num_tokens, topk]
    int num_tokens,
    int topk,
    int num_experts,
    cudaStream_t stream);

// ============================================================================
// Preprocessing wrapper with template parameter resolution
// ============================================================================

// Helper to call metadata_preprocessing with resolved template parameters.
// Caller must provide a pre-allocated scan temp buffer (see get_preprocessing_scan_tmp_size).
// When alignment > 0, the kernel also fuses the expert-major remap pass.
ncclResult_t call_metadata_preprocessing(
    const uint8_t* global_routing_map, // Already allgathered bitmap routing map
    int32_t*
        sparse_to_dense_map, // Output: unified S2D — flat stores token->rank->slot; expert-major stores packed (rank, slot) entries
    bool* rdma_to_attn_map, // Output: which tokens come from RDMA
    bool* rdma_to_attn_map_wo_drop, // Output: pristine pre-drop copy; null unless policy is DROP
    bool* attn_to_rdma_map, // Output: which tokens go to RDMA
    void* token_rank_mask, // Scratch rank masks, sized by get_rank_mask_elem_size().
    int32_t* num_tokens_for_experts, // Output: total tokens for local experts
    bool* local_expert_routing_map, // Output: per-expert routing for local tokens
    int32_t* per_expert_token_counts, // Optional output: per-expert counts (nullptr to skip)
    void* ranks_scan_tmp, // Pre-allocated per-rank scan state (from get_preprocessing_scan_tmp_size)
    int lsa_team, // This LSA team's index (0 to num_lsa_teams-1)
    int local_rank, // Rank within lsa team (0 to lsa_team_size-1)
    int num_tokens_per_rank, // Actual tokens per rank this iteration (runtime)
    int num_lsa_teams, // Number of LSA teams (RDMA domain size)
    int lsa_team_size, // Ranks per LSA (NVLink) team
    int experts_per_rank, // Experts per GPU
    bool expert_major = false, // true = expert-major layout (gates fused remap)
    int64_t* internal_offsets = nullptr, // Expert-major: per-expert zone offsets consumed by dispatch
    void* padded_out_counts =
        nullptr, // Expert-major: per-expert padded counts (caller tensor, nullable; int32 or int64)
    void* out_offsets = nullptr, // Expert-major: per-expert offsets (caller tensor, nullable; int32 or int64)
    bool out_offsets_has_total = false, // out_offsets has experts_per_rank + 1 entries
    size_t alignment =
        0, // Per-expert zone alignment in tokens (pow2; 0/1 = no padding). Ignored when expert_major=false.
    int32_t* actual_counts_out = nullptr, // Expert-major: authoritative per-expert dispatch counts
    int s2d_inner_dim = 0, // 0 = flat (ranks_per_lsa_team); >0 = expert-major (top_k)
    void* recv_total_counter = nullptr, // Optional scalar: total recv tokens (int32 or int64; nullable)
    bool out_is_int64 = true, // Shared dtype for the 3 int output tensors above
    int max_recv_tokens_per_rank = 0, // HT recv-budget; __trap on overflow.
    int32_t* emuf_group_buf = nullptr, // Local-fanout dup-groups (nullable; EM only): [num_groups, group_stride]
    int32_t* emuf_group_count = nullptr, // Scalar group counter (zeroed by caller)
    int emuf_group_stride = 0, // Row width (= experts_per_rank)
    int emuf_max_groups = 0, // Row capacity; kernel __trap on overflow.
    int num_blocks = 16, // Number of SMs for the kernel grid
    void* scan_gscratch = nullptr, // EM cooperative scan scratch (required when expert_major)
    // EM-permute mode: when true, FLAT scan replaces scan_em and writes the
    // unified (FLAT-shaped) sparse_to_dense_map + FLAT-shape LERM;
    // em_scan_kernel produces only EM offsets / counts / em_slot table.
    bool em_permute = false,
    int32_t* token_to_recv_slot = nullptr,
    int32_t* flat2em_slot_map = nullptr,
    int em_top_k = 0,
    // NCCL_EP_OVERFLOW_DROP: drop tokens whose recv slot exceeds the budget
    // instead of trapping on overflow.
    bool allow_overflow_drop = false,
    // Pull dispatch: recv slot -> global source token id. Null unless pull is enabled.
    int32_t* recv_slot_to_src = nullptr,
    // Pull dispatch: source top-k position of each hit (parallel to flat2em).
    int32_t* srcpos_map = nullptr,
    // Pull dispatch: order-preserving uint16 topk routing map + gate.
    const uint16_t* global_topk_idx = nullptr,
    bool use_topk_idx = false,
    cudaStream_t stream = 0);

// Returns required size in bytes for the scan temp buffer used by call_metadata_preprocessing.
// Caller must allocate at least this many bytes and pass the pointer to call_metadata_preprocessing.
// num_blocks must be >= the block count the scan is launched with (see the
// preprocessing SM count resolved in ncclEpCreateGroup); size with the device
// SM count to cover any NCCL_EP_PREPROCESS_NUM_SMS override.
size_t get_preprocessing_scan_tmp_size(int num_blocks, int lsa_team_size);

// Returns sizeof(rank_mask_t<ceil(lsa_team_size/64)>) for the given lsa_team_size.
// Formula: ceil(lsa_team_size / 64) * sizeof(uint64_t).
size_t get_rank_mask_elem_size(int lsa_team_size);

// Cooperative kernel that consumes the preprocessing scan outputs (rank mask)
// and builds the EM-layout index tables: S2D, LERM, per-expert counts/offsets,
// em_slot. Used when expert_major=true. Requires lsa_team_size <= 128
// (fits in 2 x uint64 mask words) and experts_per_rank to be a power of two.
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
    int32_t*
        emuf_group_buf, // Local-fanout dup-groups (nullable): [num_groups, group_stride] = [primary, sec0, ..., -1]
    int32_t* emuf_group_count, // Scalar group counter
    int emuf_group_stride, // Row width (= experts_per_rank)
    int emuf_max_groups, // Row capacity; kernel __trap on overflow.
    int32_t* gscratch,
    int num_sms,
    const int32_t* token_to_recv_slot,
    int32_t* flat2em_slot_map,
    int em_top_k,
    bool allow_overflow_drop,
    cudaStream_t stream);

// The size of gscratch (ep_workspace) consumed by the EM scan
size_t get_em_scan_gscratch_size(int lsa_team_size, int experts_per_rank,
                                 int num_sms, bool is_local_permute);

// Copy only device-counted rows from dispatch staging.
enum class DispatchCopyMode : unsigned int { kCe = 0, kSimt = 1, kTma = 2 };
constexpr unsigned int dispatch_copy_tma_sms(unsigned int device_sm, unsigned int device_sm_count) {
    const unsigned int sms = (device_sm == 100 || device_sm == 103) ? 96u : 128u;
    return device_sm_count < sms ? device_sm_count : sms;
}
ncclResult_t configure_dispatch_copy_tma();

// The env variable's value when set, else default_value.
int env_or_default(const ncclEpEnvVar* var, int default_value);

void launch_dispatch_copy_epilogue(
    const int32_t* flat_count, const int64_t* em_count,
    size_t capacity, size_t staging_capacity,
    const void* token_src, void* token_dst, size_t token_row_bytes,
    const void* scale_src, void* scale_dst, size_t scale_row_bytes,
    unsigned int copy_sms, DispatchCopyMode mode, cudaStream_t stream);

// Scatter FLAT staging rows into EM zones using flat2em_slot_map (written by
// em_scan_kernel during UpdateHandle); zero-fill per-expert pad rows.
// shuffle_sms=0 picks sm_count. Count mode passes flat2em_out/lerm_in/lerm_out/em_permute_scratch
// (all non-null) to build the flat2em rows inline from the LERM rows instead of consuming a
// pre-built map; em_permute_scratch is the zero-seeded slot scratch (see
// local_permute_dup_param_t in ht_ep.cuh) and lerm_out persists the LERM row for combine.
void launch_dispatch_permute(
    void* recv_x_em,
    float* recv_topk_weights_em,
    const void* flat_staging,
    const float* recv_topk_weights_flat,
    const int32_t* flat2em_slot_map,
    const int32_t* num_recv_tokens_dev,
    const int64_t* expert_token_offsets,
    // Mutable: DROP-mode phantom-row fixup corrects it in place (see allow_overflow_drop
    // below and local_permute_dup_param_t in ht_ep.cuh).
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
    // Map rebuild + DROP: gates an in-kernel phantom-row correction (see
    // local_permute_dup_param_t::allow_overflow_drop in ht_ep.cuh for why it's needed).
    // Ignored (no correction) when em_permute_scratch is null.
    bool allow_overflow_drop,
    // Compact decoder stored packed local IDs in flat2em_out; convert them
    // to EM slots in place. This also supports scan metadata, without LERM copies.
    bool flat2em_expert_ids);

// em_permute_scratch ints with hits rows for tiles local_permute_dup blocks.
size_t dispatch_permute_scratch_ints(int experts_per_rank, size_t tiles);

// Blocks launch_dispatch_permute launches local_permute_dup on; rebuild: em_permute_scratch is non-null.
int dispatch_permute_num_blocks(
    int sm_count, unsigned int shuffle_sms, int row_bytes, int scale_row_bytes, int experts_per_rank, bool rebuild);

// Shared-memory bytes, static and dynamic, of one local_permute_dup block. Callers compare this against the device
// opt-in smem cap.
size_t dispatch_permute_smem_bytes(int row_bytes, int scale_row_bytes, int experts_per_rank, bool rebuild);

// Flat count-mode dispatch has no per-expert zones to permute into, so it skips
// launch_dispatch_permute entirely; this persists the MAP-warp-published LERM row
// (lerm_in) into the handle's private local_expert_routing_map (lerm_out) so combine
// reads the same private copy EM local-permute gives it. max_recv_tokens sizes the
// launch grid (upper bound); num_recv_tokens_dev (device int32) bounds the copy loop.
// caller_counts (nullable, int32 [experts_per_rank], caller must zero it first) receives
// the delivered per-expert hit count accumulated from the copied rows: the Flat
// ncclEpLayoutInfo_t::expert_counters at dispatch time.
void launch_lerm_flat_copy(
    bool* lerm_out,
    const bool* lerm_in,
    const int32_t* num_recv_tokens_dev,
    int experts_per_rank,
    int max_recv_tokens,
    int32_t* caller_counts,
    cudaStream_t stream);

// Pull EM dispatch (MNNVL): each receiver reads its source rows and topk weights
// directly from the source ranks' input buffers over NVLink and scatters them into
// EM zones. peer_input_ptrs / peer_weight_ptrs are device arrays [lsa_team_size] of
// source base pointers. shuffle_sms=0 picks sm_count.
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
    // When true, run the intra-LSA head/tail sync as separate kernels around this launch.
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
    // This rank's tokens; peers skip its later top-k rows when they keep source order.
    int num_tokens,
    uint8_t* own_meta_staging,
    const int32_t* cached_cnt_rows,
    // Caller's dispatch-time layout_info outputs (mirrors dispatch_push_count's caller_offsets/
    // caller_counts/caller_recv_total); null when the caller didn't request them.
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
    // Claim MAP chunks dynamically (true) or keep the static chunk assignment (false).
    bool claim_dynamic,
    // Expert-major fused map: fill each expert zone in source order (true) or in arrival order (false).
    bool source_order,
    // Per-tile completion flags (EM only, tile_size 0: off).
    const dispatch_signal_param_t& signal,
    // Launch as the programmatic dependent (PDL) of the kernel before it (fused sync only).
    bool use_pdl,
    // Fused sync: source top-k weights the kernel copies to this rank's staging (count 0: none).
    const float* stage_weights_src,
    float* stage_weights_dst,
    int stage_weights_count);

// Minimum shared-memory bytes launch_dispatch_pull requires for a given row width
// (int4 units) and layout: what a single pull warp needs, static and dynamic. Callers compare this
// against the device opt-in smem cap; a row that does not fit one warp is unsupported.
size_t dispatch_pull_smem_bytes(int hidden_int4, bool flat);

// Bytes of the ordered signaled pull's chunk table for lsa_team_size ranks of tokens_per_rank tokens.
size_t dispatch_pull_chunk_table_bytes(int lsa_team_size, int tokens_per_rank);

// pull_recv_cursor ints through the EM look-back words, or through the cursors and flags without them.
size_t dispatch_pull_cursor_ints(int lsa_team_size, int experts_per_rank, int tokens_per_rank, bool lookback);

// Whether an expert-major pull-count dispatch on sm_count SMs may use the EM look-back words (at one block per SM).
bool dispatch_pull_lookback_used(int lsa_team_size, int tokens_per_rank, int sm_count);

// Push-combine staging row stride (bytes) for a given token row width. The combine
// input staging must be sized by this so the buffer matches the stride combine_push
// writes and combine_reduce reads. reserve_prob (backward) co-locates the prob row
// in the token row's trailing pad. MXFP8 rows are staged at the BF16 row width; the device
// stride (comb_stage_push_stride_bytes) rounds the packed row up to 128 B.
size_t comb_stage_stride_bytes(int row_bytes, bool reserve_prob);

// Push tile width (bytes) of an expert-major push combine of rows of row_bytes for a signaled chunk of chunk_bytes
// (0: the row's tile); a signaled chunk is whole tiles of this width.
int combine_push_tile_bytes(int row_bytes, int chunk_bytes);

// Most chunks a signaled push combine of rows of row_bytes, in chunks of chunk_bytes, takes at top_k.
int combine_push_max_signal_chunks(int row_bytes, int chunk_bytes, int top_k);

// Ordered-pull pool bytes per expert bucket a signaled forward dispatch that builds its maps needs, and the pool cap.
size_t dispatch_pull_order_bucket_bytes(int lsa_team_size, int tokens_per_rank);
size_t dispatch_pull_order_pool_cap_bytes();

// Push EM combine (mirror of pull EM dispatch). The push kernel does the local
// gather-reduce + remote push with the head/tail intra-LSA syncs fused in; the reduce
// kernel does the final team_size sum. peer_staging_ptrs is a [lsa_team_size] array of
// peer-writable dst staging bases (indexed by dst_rank == the source rank's slot in the team).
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
    // MXFP8 quantizes in the push and stages the packed [FP8 H | E8M0 H/32] row.
    ncclEpCombQuant_t combine_recipe,
    // combine_signal flags (EM only, null: plain push); see combine_push_param_t.
    const int32_t* ready,
    // Signaled push: the chunk width in int4, whole tiles of combine_push_tile_bytes; 0 on a plain push.
    int chunk_int4,
    // Signaled push: chunks [chunk_begin, chunk_end) of the row (combine_push_param_t::chunk_begin).
    int chunk_begin,
    int chunk_end,
    // Backward combine (sparse-direct prob scatter into the token staging pad); null/false on forward.
    const float* topk_weights_em,
    const int32_t* srcpos_map,
    bool backward,
    // When true, run the intra-LSA head/tail sync as separate kernels around this launch.
    bool unfused_sync,
    // Claim rows dynamically (true) or walk static per-warp ranges (false).
    bool claim_dynamic,
    bool nucs,
    bool flat,
    // Overflow-drop expert-major: byte offset from a peer staging base to its row flags (0 = off).
    size_t row_flag_offset,
    // Chunk store mode (NCCL_EP_HT_COMBINE_PUSH_STORE); see combine_push_direct_store.
    ::nccl_ep::CombinePushStore store,
    // Tests: use the load ring on any device where it fits (false: ht_combine_push_ring_enabled).
    bool force_ring,
    // Optional: receives the resolved chunk width and architecture of the launch (tests).
    ::nccl_ep::CombinePushLaunch* launch_record,
    // Signaled push whose reduce waits on this done word (combine_push_param_t::push_done); null otherwise.
    uint32_t* push_done,
    // Overflow drop, a push of a row's first chunk: its call word (combine_push_param_t::push_call); null otherwise.
    uint64_t* push_call,
    // Enables PDL for an unsignaled push (combine_push_param_t::use_pdl); a signaled push enables it independently.
    bool use_pdl,
    // Peer gate (NCCL_EP_HT_COMBINE_PEER_GATE): replaces the head barrier; null = off.
    const uint32_t* peer_gate_inbox = nullptr,
    const uint32_t* peer_gate_count = nullptr,
    // Peer gate wait limit in ns before trapping (0 = no limit).
    uint64_t peer_gate_timeout_ns = 0);

// Publish this rank's finished push-combine reduce count to every team peer (peer gate).
ncclResult_t launch_comb_peer_signal(
    uint32_t* const* peer_slots,
    uint32_t* count,
    int lsa_team_size,
    cudaStream_t stream);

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
    // Backward combine: gather each srcpos weight from the token staging pad into combined_topk_weights.
    float* combined_topk_weights,
    int top_k,
    bool backward,
    int32_t* retained_slots,
    bool flat,
    // Row columns [col_begin_int4, col_end_int4) to reduce; a part of the row only in a split signaled combine.
    int col_begin_int4,
    int col_end_int4,
    // The push's done and call words when the reduce waits on its push's done word, which launches one extra
    // block; null otherwise. See combine_reduce_param_t::push_done.
    uint32_t* push_done,
    // Expert-major overflow drop: the push's call word (combine_reduce_param_t::push_call); null otherwise.
    const uint64_t* push_call);

// Inverse of launch_dispatch_permute: gather caller EM combine input into
// FLAT staging by summing the top_k EM rows per FLAT recv slot. Optional
// em_weights_in / flat_weights_out pair fuses a 1D EM to [num_flat, top_k]
// FLAT weight gather (BWD combine); pass nullptr for both on FWD.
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
    ncclEpCombQuant_t combine_recipe);

// ============================================================================
// Memory region info structs for GIN
// All buffers are part of a single large gin_base_ptr buffer
// Offsets are relative to gin_base_ptr (stored as size_t for offset calculation)
// ============================================================================

struct dispatch_memory_region_info_t {
    // Offsets relative to gin_base_ptr for RDMA operations
    size_t attn_input_token_offset; // Offset of token staging buffer from gin_base_ptr
    size_t attn_input_prob_offset; // Offset of prob staging buffer from gin_base_ptr
    size_t attn_input_scaling_factor_offset; // Offset of scaling factor staging buffer
    // Batched RDMA staging (packed layout: token+prob+sf per entry)
    size_t gin_send_staging_offset; // Offset of per-destination staging buffer
    size_t gin_recv_staging_offset; // Offset of packed receive buffer (token+prob+sf per entry)
    size_t guard_offset; // Offset of RDMA sync-guard readiness flags (NUM_LSA_TEAMS uint64 slots)
    size_t bytes_per_entry; // Size of packed entry (token + prob + sf)
    size_t max_tokens_per_dest; // Max tokens that can be staged per destination
    // Streaming RDMA signals
    unsigned signals_tail_base; // Base signal ID for tail tracking (sender -> receiver)
    // Streaming buffer configuration
    int num_max_rdma_chunked_send_tokens; // Batch size per RDMA put (default: 6)
};

struct combine_memory_region_info_t {
    // Offsets relative to gin_base_ptr for RDMA operations
    size_t combine_red_token_offset; // Offset of combine LSA-team-reduced token buffer
    size_t combine_g2s_token_offset; // Offset of combine cross-LSA-team (N2N RDMA) token buffer
    size_t combine_red_prob_offset; // Offset of combine LSA-team-reduced prob buffer
    size_t combine_g2s_prob_offset; // Offset of combine cross-LSA-team (N2N RDMA) prob buffer
    size_t guard_offset; // Offset of combine's RDMA sync-guard readiness flags
};

// ============================================================================
// Dispatch wrapper with template parameter resolution
// ============================================================================

// Count-exchange dispatch payload: buffers and tunables the MAP warps consume to
// rebuild the receiver s2d/LERM/flat2em tables inside dispatch. Disabled
// (active=false) leaves the scan comm path untouched. Set together in the
// dispatch caller so the top-level DispatchParams stays scannable.
struct DispatchPushCountParams {
    bool active = false;                                    // gate: MAP warps build s2d/LERM in-kernel
    const int32_t* own_row = nullptr;                       // fused-path per-handle own count row (head fan-out source)
    const int32_t* cached_cnt_rows = nullptr;               // unfused: AllGathered count rows (per-handle), nullable
    bool fused_meta_dispatch = true;                        // fused meta delivery (intra-LSA fan-out); false = unfused, MAP reads cached_cnt_rows
    int32_t* s2d_out = nullptr;                             // writable s2d [max_tokens, lsa_team_size], host-set 0xFF
    size_t published_offset = 0;                            // count rows offset in the peer table regions
    const int32_t* per_src_lteam_chunk_rank = nullptr;       // [num_chunks, lsa_team_size] per-chunk send counts
    const int32_t* cached_topk_idx = nullptr;               // cached sender topk_idx [max_tokens, num_topk] (int32 expert ids)
    int32_t* num_recv_out = nullptr;                        // FLAT recv count (num_tokens_for_experts)
    const int32_t* per_src_lteam_num_tokens = nullptr;       // [1] real token count for the sender's stream
    int num_topk = 0;
    int num_src_ranks = 0;                                  // nRanks (== lsa_team_size in count mode)
    int lsa_team_size = 0;
    const uint64_t* token_dst_rank_bitmap = nullptr;        // [max_tokens] per-token global dest-rank bitmap
    uint8_t* const* recv_tables_ptrs = nullptr;             // per-peer EM table region base
    int recv_max_slots = 0;
    bool allow_overflow_drop = false;                       // clamp published per-expert offsets/counts to recv_max_slots
    int64_t* expert_token_offsets_out = nullptr;            // [experts_per_rank + 1]
    int32_t* per_expert_counts_out = nullptr;               // [experts_per_rank] unpadded counts
    void* caller_offsets = nullptr;
    bool caller_offsets_has_total = false;                  // caller_offsets has experts_per_rank + 1 entries
    void* caller_counts = nullptr;
    void* caller_recv_total = nullptr;                      // caller recv_total_counter scalar (pre-drop padded total), nullable
    bool caller_out_is_int64 = false;
    int em_alignment = 1;
    bool is_flat = false;                                   // see dispatch_push_count_kparams_t::is_flat
};

// All parameters needed for dispatch kernel, needed redifine because those in ht_ep.cuh are with template on data type.
struct DispatchParams {
    // User inputs
    int hidden_dim; // Model hidden dimension
    int experts_per_rank; // Experts per GPU
    int lsa_team_size; // Ranks per LSA (NVLink) team
    const void* attn_input_token;
    const float* attn_input_prob; // Forward dispatch only
    const void* attn_input_scaling_factor;     // QUANT_FWD input; runtime-typed storage
    ncclDataType_t scale_dtype;                // QUANT_FWD tensor dtype; selects ScaleT in JIT

    // IPC-mapped output buffers (from ep_group)
    // Pointer tables are expected to be device-resident (d_* arrays).
    void* const* expert_output_token_ptrs; // Array[lsa_team_size]
    float* const* expert_output_prob_ptrs; // Forward only
    void* const* expert_output_scaling_factor_ptrs;    // QUANT_FWD outputs; runtime-typed storage

    // Metadata (from handle->ht preprocessing outputs)
    const bool* rdma_to_attn_map;
    const bool* attn_to_rdma_map;
    const int32_t* sparse_to_dense_map;
    int s2d_inner_dim; // Inner dim of unified S2D (num_topk in expert-major, ranks per LSA team in flat).
    ncclEpLayout_t layout; // Output layout (selects kernel template specialization).

    // EM zero-padding inputs for the in-kernel PAD warp (alignment==0 disables; ptrs may be null).
    const int32_t* pad_actual_counts;
    const int64_t* pad_expert_token_offsets;
    int pad_alignment;

    // Device pointers to the expected counters; initialized at bootstrap and
    // bumped by the dispatch kernel tail so CUDA-graph replays self-sequence.
    uint64_t* expected_gin_flag_val;
    uint32_t* expected_lsa_flag_val;
    // Tail round counter; aliases expected_gin_flag_val unless split pass grids keep one per direction.
    uint64_t* expected_tail_signal_val;
    uint64_t* gin_G2S_flags;
    uint32_t* lsa_S2G_flags;
    // Dispatch tail counter followed by its head-sync counter.
    uint32_t* dispatch_grid_barrier_counter;

    // GIN context (from ep_group, multi-LSA-team only)
    ncclDevComm* dcomm; // Device communicator
    ncclWindow_t nccl_token_window; // Source window handle for token data
    ncclWindow_t nccl_prob_window; // Registered window handle for probability data
    ncclWindow_t nccl_sf_window; // Registered window handle for scaling-factor data
    ncclWindow_t nccl_internal_window; // Internal destination window handle
    int num_ctx_per_comm; // Number of contexts per communicator
    void* gin_base_ptr; // Base pointer for offset calculations
    const bool* rdma_to_attn_map_wo_drop; // pre-drop copy; null unless DROP (unordered only)
    dispatch_memory_region_info_t mr_info;

    // Runtime config
    int local_rank;
    int lsa_team;
    int tokens_per_lsa;
    int work_tokens_per_rank; // Local source work; capacity for multi-LSA dispatch.

    // EM local-fanout: > 0 enables sender S2G dedup + a receiver local_dup kernel.
    int local_dup_num_sms = 0;
    // Unordered multi-LSA pack prologue grid cap (preprocessing SM count).
    int local_dispatch_pack_num_sms = 0;

    bool guard_enabled = false; // RDMA + LSA buffer guard on/off
    // Unordered kernel JIT argument: one GIN signal id per batch, shared by every sending LSA team.
    bool unordered_share_signals_across_lsa_teams = false;

    // Backstop bound for recv slot indices (see dispatch_kernel_param_base_t).
    int max_recv_tokens_per_rank = 0;

    // Count-exchange payload (fused-meta-dispatch). See DispatchPushCountParams.
    DispatchPushCountParams dispatch_push_count;
    // Automatically selected compact-prob wire format. false = dense per-LSA-
    // team rows (fallback). true = token-scoped opaque weights+IDs rows with
    // wire_prob_floats 32-bit words; the ID tail is copied, never reduced.
    bool compact_prob = false;
    int wire_prob_floats = 0;
};

// Call dispatch kernel. Recipe and pass-direction enums remain explicit until
// the JIT boundary selects its compile-time specialization.
// Returns ncclInvalidArgument if the dispatch SMEM exceeds the device limit.
ncclResult_t call_dispatch(
    const DispatchParams& params,
    int max_dispatch_tokens_per_rank, // Max tokens for buffer sizing (chunk-aligned)
    int num_tokens_per_chunk, // Dispatch/combine tokens per chunk (resolved per group)
    int unordered_dispatch_tokens_per_batch, // tokens per gin.put, resolved per group
    int num_lsa_teams, // Number of LSA teams (RDMA domain size)
    ncclEpDispQuant_t recipe,
    ncclEpPassDir_t pass_direction,
    int num_blocks, // Number of SMs/blocks for the kernel grid
    int max_dynamic_smem, // Cached opt-in dynamic shared-memory limit for this group
    int sf_bytes_per_token, // Total scale bytes per token (pre-computed on host)
    const ncclEpEnvConfig* env, // Group env config; gates rank-0 verbose param dump (may be null)
    cudaStream_t stream,
    ncclDataType_t token_dtype = ncclBfloat16);

// ============================================================================
// Combine wrapper with template parameter resolution
// ============================================================================

// All parameters needed for combine kernel
struct CombineParams {
    // IPC-mapped input buffers (expert outputs from MLP)
    // NOTE: Pass HOST arrays containing device pointers (not device arrays).
    // These pointers are copied into the kernel param struct for fast __grid_constant__ access.
    int hidden_dim; // Model hidden dimension
    int experts_per_rank; // Experts per GPU
    int lsa_team_size; // Ranks per LSA (NVLink) team
    uint16_t* const* expert_input_token_ptrs; // HOST array[lsa_team_size], BF16 only
    float* const* expert_input_prob_ptrs; // HOST array, backward only

    // User output buffers
    void* attn_output_token;
    float* attn_output_prob; // Backward only: caller top-k rows for compact, dense staging otherwise
    int output_prob_floats = 0; // Compact caller row width, without wire alignment padding

    // RDMA buffers (multi-LSA-team only, from ep_group)
    uint16_t* combine_gin_RED_tokens;
    float* combine_gin_RED_prob; // Backward only
    const uint16_t* combine_gin_G2S_tokens;
    const float* combine_gin_G2S_prob; // Backward only

    // Metadata (from handle->ht preprocessing outputs)
    const int32_t* sparse_to_dense_map;
    int s2d_inner_dim; // Inner dim of unified S2D (num_topk in expert-major, ranks per LSA team in flat).
    ncclEpLayout_t layout; // Output layout (selects kernel template specialization).
    const bool* rdma_to_attn_map;
    const bool* rdma_to_attn_map_wo_drop;
    const bool* attn_to_rdma_map; // For multi-LSA-team RDMA routing
    const bool* local_expert_routing_map; // For backward gradient routing

    // Device pointers to the expected counters; initialized at bootstrap and
    // bumped by the combine kernel tail so CUDA-graph replays self-sequence.
    uint64_t* expected_gin_flag_val;
    uint32_t* expected_lsa_flag_val;
    uint64_t* gin_G2S_flags;
    uint32_t* lsa_S2G_flags;
    // Combine tail counter followed by its head-sync counter.
    uint32_t* combine_grid_barrier_counter;

    // GIN context (multi-LSA-team only)
    ncclDevComm_t* dcomm; // Device communicator (device pointer)
    ncclWindow_t nccl_token_window; // Source window handle for token data
    ncclWindow_t nccl_prob_window; // Source window handle for probability data
    ncclWindow_t nccl_internal_window; // Internal destination window handle
    int num_ctx_per_comm; // Number of contexts per communicator
    void* gin_base_ptr; // Base pointer for offset calculations
    unsigned signals_base; // Base signal ID
    unsigned combine_signal_offset; // Signal offset for combine operations
    combine_memory_region_info_t mr_info;

    // Runtime config
    int local_rank;
    int lsa_team;
    int tokens_per_lsa; // Stride for map indexing (= max_tokens_per_rank)
    int num_real_tokens; // Actual token count for output write gate
    int num_recv_tokens; // Actual received tokens this rank

    // EM unfused-combine: combine skips secondary em_slots; primaries hold the
    // pre-reduced sum written by local_reduce.
    bool combine_local_reduce_enabled = false;
    ncclDataType_t token_dtype = ncclBfloat16;  // Actual token wire dtype

    bool guard_enabled = false; // RDMA + LSA buffer guard on/off
    // Unordered kernel JIT argument: one GIN signal id per batch, shared by every sending LSA team.
    bool unordered_share_signals_across_lsa_teams = false;
    uint32_t combine_barrier_offset; // Reserved LSA barrier session index, not a byte offset

    ncclEpCombQuant_t combine_recipe = NCCL_EP_COMB_QUANT_NONE;

    // BWD compact rows contain FP32 gradients only (round_up(top_k, 4));
    // unlike FWD DispatchParams, these rows contain no integer IDs.
    bool compact_prob = false;
    int wire_prob_floats = 0;
};

// Call combine kernel with runtime template parameter resolution
ncclResult_t call_combine(
    const CombineParams& params,
    int max_dispatch_tokens_per_rank, // Max tokens for buffer sizing (chunk-aligned)
    int num_tokens_per_chunk, // Dispatch/combine tokens per chunk (resolved per group)
    int unordered_combine_tokens_per_batch, // tokens per gin.put, resolved per group
    int num_lsa_teams, // Number of LSA teams (RDMA domain size)
    bool backward_combine, // True for backward (training), false for forward
    int num_blocks, // Number of SMs/blocks for the kernel grid
    int max_dynamic_smem, // Cached opt-in dynamic shared-memory limit for this group
    const ncclEpEnvConfig* env, // Group env config; gates rank-0 verbose param dump (may be null)
    cudaStream_t stream);

// EM local-fanout: fill secondary em_slots from primaries after dispatch.
void call_local_dup(
    void* expert_output_token, // [recv_total, hidden]
    float* expert_output_prob, // forward: [recv_total, epr * ranks_per_lsa_team]
    const int32_t* emuf_group_buf, // device [num_groups, group_stride]
    const int32_t* emuf_group_count, // device scalar (read by kernel)
    int emuf_group_stride,
    const uint32_t* lsa_S2G_flag,
    uint32_t* expected_lsa_flag_val,
    uint32_t* grid_barrier_counter,
    int hidden_dim,
    int experts_per_rank,
    int ranks_per_lsa_team,
    int prob_row_floats, // dense: epr * ranks_per_lsa_team; compact FWD: aligned weight/ID words
    bool forward_dispatch,
    int num_blocks,
    cudaStream_t stream,
    ncclDataType_t token_dtype,
    ncclEpDispQuant_t recipe,
    void* expert_output_scale,
    int scale_row_bytes);

// EM local-fanout: pre-sum secondaries into primaries before combine.
void call_local_reduce(
    void* expert_input_token, // [recv_total, hidden]
    float* expert_input_prob, // backward: [recv_total, epr * ranks_per_lsa_team]
    const int32_t* emuf_group_buf, // device [num_groups, group_stride]
    const int32_t* emuf_group_count, // device scalar (read by kernel)
    int emuf_group_stride, // row width (= experts_per_rank)
    int hidden_dim,
    int experts_per_rank,
    int ranks_per_lsa_team,
    int prob_dim, // dense: epr * ranks_per_lsa_team; compact: round_up(top_k, 4)
    bool backward_combine,
    int num_blocks,
    cudaStream_t stream,
    ncclDataType_t token_dtype = ncclBfloat16);

} // namespace ht
} // namespace nccl_ep
