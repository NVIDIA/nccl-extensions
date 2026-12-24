/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <cuda_runtime.h>

#include "common.hpp"

#include <cstddef>
#include <cstdint>

namespace nccl_ep::ll::combine_smem {

// Wire sizes of a combine slot (common.hpp), under the names this namespace has always used.
using combine_wire::align_to_int4;
using combine_wire::kLogFmtElementsPerMeta;
using combine_wire::kMetaElementBytes;
using combine_wire::kNvfp4ElementsPerPackedByte;
using combine_wire::kNvfp4ElementsPerScale;
using combine_wire::kNvfp4GlobalScaleBytes;
using combine_wire::meta_bytes;
using combine_wire::none_slot_bytes;
using combine_wire::nvfp4_slot_bytes;

// These values define the LL combine kernel's dynamic shared-memory layout.
// Keep all host launch accounting and device layout derivations based on them.
constexpr int kWarpSize = 32;
constexpr int kMaxSendUnrolls = 4;
constexpr int kMinSendUnrolls = 2;
// Receive-side unroll factor: each decode warp owns kWarpSize * unrolls int4 of
// the token and keeps elements_per_int4 * unrolls fp32 accumulators per lane.
// A receive group = recv_decode_warps(hidden) decode warps + kNumRecvTmaWarps,
// and the whole group must fit in one CTA (kMaxCtaWarps). recv_unrolls() picks
// the smallest factor in [kMinRecvUnrolls, kMaxRecvUnrolls] that satisfies that,
// so every hidden size that fit before keeps the historical factor of 2 and only
// larger tokens (bf16 hidden > 15872, i.e. H=16384) move to 4 (16 decode warps,
// 32 accumulators per lane). kMaxRecvUnrolls must not exceed the kernels'
// kNumMaxUnrolls (jit::kLlCombineMaxUnrolls).
constexpr int kMinRecvUnrolls = 2;
constexpr int kMaxRecvUnrolls = 4;
constexpr int kMaxCtaWarps = 32;
constexpr int kNumStages = 3;
constexpr int kNumTmaPrefetch = 1;
constexpr int kNumRecvTmaWarps = 1;
constexpr int kSendTmaBarrierBytes = sizeof(std::uint64_t);
constexpr int kSendTmaPaddingBytes = sizeof(std::uint64_t);
constexpr int kTmaBarrierAndPaddingBytes = kSendTmaBarrierBytes + kSendTmaPaddingBytes;
constexpr int kNumRecvTmaBarriers = 2;
constexpr int kRecvTmaBarrierBytes = kNumRecvTmaBarriers * sizeof(std::uint64_t);
constexpr int kRecvTmaPaddingBytes = sizeof(int4);
constexpr int kRecvTmaEmptyBarrierOffsetBytes = sizeof(std::uint64_t);
constexpr int kRecvTmaPayloadOffsetBytes = kRecvTmaBarrierBytes;
constexpr int kLogFmtInputBytesPerChunk = 16;
constexpr int kLogFmtOutputBytesPerChunk = 10;
constexpr int kNumRecvMetaBuffers = 3;
constexpr int kTwoByteElementBytes = sizeof(std::uint16_t);
constexpr int kMaxRecvGroupsForTwoByteElements = 2;
constexpr int kMaxRecvGroupsForOtherElements = 1;

constexpr int elements_per_int4(int elem_bytes) {
    return static_cast<int>(sizeof(int4)) / elem_bytes;
}

constexpr int send_unrolls(int hidden, int elem_bytes) {
    return hidden % (kWarpSize * kMaxSendUnrolls * elements_per_int4(elem_bytes)) == 0 ? kMaxSendUnrolls :
                                                                                           kMinSendUnrolls;
}

constexpr int padded_hidden_int4(int hidden, int elem_bytes) {
    const int unrolls = send_unrolls(hidden, elem_bytes);
    const int num_int4 = hidden / elements_per_int4(elem_bytes);
    const int alignment = kWarpSize * unrolls;
    return ((num_int4 + alignment - 1) / alignment) * alignment;
}

constexpr int hidden_int4(int hidden, int elem_bytes) {
    const int per_int4 = elements_per_int4(elem_bytes);
    return (hidden + per_int4 - 1) / per_int4;
}

constexpr int recv_tile_int4(int unrolls) {
    return kWarpSize * unrolls;
}

constexpr int recv_decode_warps_at(int hidden, int elem_bytes, int unrolls) {
    const int tile = recv_tile_int4(unrolls);
    return (hidden_int4(hidden, elem_bytes) + tile - 1) / tile;
}

// Smallest receive unroll factor whose receive group (decode warps + TMA warp)
// fits in one CTA; 0 when none does (the token is too wide for LL combine).
constexpr int recv_unrolls(int hidden, int elem_bytes) {
    for (int unrolls = kMinRecvUnrolls; unrolls <= kMaxRecvUnrolls; unrolls *= 2) {
        if (recv_decode_warps_at(hidden, elem_bytes, unrolls) + kNumRecvTmaWarps <= kMaxCtaWarps) return unrolls;
    }
    return 0;
}

// Token length in int4 rounded up to a whole receive tile (one decode warp's slice).
constexpr int recv_padded_hidden_int4(int hidden, int elem_bytes) {
    const int unrolls = recv_unrolls(hidden, elem_bytes);
    if (unrolls == 0) return hidden_int4(hidden, elem_bytes);
    const int tile = recv_tile_int4(unrolls);
    return ((hidden_int4(hidden, elem_bytes) + tile - 1) / tile) * tile;
}

// Decode warps per receive group. When no unroll factor fits, returns kMaxCtaWarps
// so that num_warps / (decode_warps + 1) == 0 and the host reports "cannot fit".
constexpr int recv_decode_warps(int hidden, int elem_bytes) {
    const int unrolls = recv_unrolls(hidden, elem_bytes);
    return unrolls == 0 ? kMaxCtaWarps : recv_padded_hidden_int4(hidden, elem_bytes) / recv_tile_int4(unrolls);
}

constexpr int max_recv_groups(int elem_bytes) {
    return elem_bytes == kTwoByteElementBytes ? kMaxRecvGroupsForTwoByteElements : kMaxRecvGroupsForOtherElements;
}

constexpr int send_warp_smem_bytes(int hidden, int elem_bytes) {
    const int tma_bytes = kWarpSize * static_cast<int>(sizeof(int4)) * send_unrolls(hidden, elem_bytes) +
                          kTmaBarrierAndPaddingBytes;
    // Each warp owns TMA buffers followed by a 4-byte-granular metadata tail.
    // Round the complete stride so every warp's first TMA buffer remains aligned.
    return align_to_int4(kNumStages * tma_bytes + meta_bytes(hidden));
}

// LSA combine kernels (ll/ll_combine_lsa.cuh) stride send warps by the TMA stages alone: LogFMT is not
// LSA-eligible, so they carry no metadata tail.
constexpr int send_warp_smem_bytes_lsa(int hidden, int elem_bytes) {
    const int tma_bytes = kWarpSize * static_cast<int>(sizeof(int4)) * send_unrolls(hidden, elem_bytes) +
                          kTmaBarrierAndPaddingBytes;
    return align_to_int4(kNumStages * tma_bytes);
}

constexpr int send_smem_bytes(int hidden, int elem_bytes, int num_warps, bool lsa_layout) {
    return num_warps * (lsa_layout ? send_warp_smem_bytes_lsa(hidden, elem_bytes) :
                                     send_warp_smem_bytes(hidden, elem_bytes));
}

constexpr int recv_tma_buffer_bytes(int hidden, int elem_bytes, bool nvfp4) {
    const int padded_token_bytes = recv_padded_hidden_int4(hidden, elem_bytes) * static_cast<int>(sizeof(int4));
    return kRecvTmaBarrierBytes + (nvfp4 ? nvfp4_slot_bytes(hidden) : kRecvTmaPaddingBytes + padded_token_bytes);
}

constexpr int recv_group_smem_bytes(int hidden, int elem_bytes, bool nvfp4) {
    const int tma_bytes = recv_tma_buffer_bytes(hidden, elem_bytes, nvfp4);
    const int padded_token_bytes = recv_padded_hidden_int4(hidden, elem_bytes) * static_cast<int>(sizeof(int4));
    // Every receive group contains TMA barriers and bulk-copy buffers. Keep the
    // group stride int4-aligned so group 1+ has the same alignment as group 0.
    // The metadata tail is only 4-byte granular and can otherwise leave the
    // next group 8 bytes off a TMA-compatible address (for example H=2880).
    return align_to_int4(
        kNumStages * tma_bytes + padded_token_bytes + kNumStages * meta_bytes(hidden) * kNumRecvMetaBuffers);
}

// LSA receive groups have no LogFMT scratch (logAmax/logAmin/castInfo): stages plus the padded token.
constexpr int recv_group_smem_bytes_lsa(int hidden, int elem_bytes) {
    const int tma_bytes = recv_tma_buffer_bytes(hidden, elem_bytes, /*nvfp4=*/false);
    const int padded_token_bytes = recv_padded_hidden_int4(hidden, elem_bytes) * static_cast<int>(sizeof(int4));
    return align_to_int4(kNumStages * tma_bytes + padded_token_bytes);
}

// lsa_layout selects the LSA kernels' layout (no LogFMT metadata); false is the general kernel's.
constexpr int dynamic_smem_bytes(
    int hidden, int elem_bytes, int num_warps, int num_recv_groups, bool nvfp4, bool lsa_layout) {
    const int send_bytes = send_smem_bytes(hidden, elem_bytes, num_warps, lsa_layout);
    const int group_bytes =
        lsa_layout ? recv_group_smem_bytes_lsa(hidden, elem_bytes) : recv_group_smem_bytes(hidden, elem_bytes, nvfp4);
    const int recv_bytes = num_recv_groups * group_bytes;
    return send_bytes > recv_bytes ? send_bytes : recv_bytes;
}

// Size of the LSA combine kernels' CTA-local active-rank bitmask
// (ll/ll_combine_lsa.cuh). Bounds numRanks, except in their kElastic
// specialization, where it bounds only the unmasked peers (slots past the LSA
// team are always masked). 512 matches the LSA-CFT dispatch admission
// (kLlLsaCftMaxRanks in ll_ep_adapter.cuh); the HT pull path keeps its own
// kPullMaxLsaRanks = 128. The mask is 16 words (64 B) of static shared memory.
constexpr int kMaxLsaCombineRanks = 512;
constexpr int kActiveRankMaskWords = (kMaxLsaCombineRanks + 31) / 32;

// Static __shared__ footprint of the LSA combine kernels, as the driver reports it. It is separate
// from the dynamic budget above and must be reserved out of max_dynamic_smem by the host. The raw
// state (this bitmask plus a few flags) is tiny, but the dynamic array is declared
// __align__(kDynamicSmemAlign), so the footprint is padded up to that alignment.
constexpr int kLsaDynamicSmemAlign = 1024;
constexpr int kLsaRawStaticSmemBytes = kActiveRankMaskWords * static_cast<int>(sizeof(std::uint32_t));
constexpr int kLsaStaticSmemBytes =
    (kLsaRawStaticSmemBytes + kLsaDynamicSmemAlign - 1) / kLsaDynamicSmemAlign * kLsaDynamicSmemAlign;
static_assert(kLsaStaticSmemBytes == 1024, "LSA combine static smem footprint changed; re-measure on the loaded cubin");

// CFT combine keeps its 512-rank mask, one completion mbarrier per warp,
// and the last-sender CTA election flag.
constexpr int kMaxCftCombineRanks = 512;
constexpr int kCftActiveRankMaskWords = (kMaxCftCombineRanks + 31) / 32;
// The static footprint also includes one 16-byte Fabric tracking slot per warp.
constexpr int kCftRawStaticSmemBytes =
    kCftActiveRankMaskWords * static_cast<int>(sizeof(std::uint32_t)) + 32 * 16 + static_cast<int>(sizeof(bool));
constexpr int kCftStaticSmemBytes =
    (kCftRawStaticSmemBytes + kLsaDynamicSmemAlign - 1) / kLsaDynamicSmemAlign * kLsaDynamicSmemAlign;
static_assert(kCftStaticSmemBytes == 1024, "CFT combine static smem footprint changed; re-measure on the loaded cubin");

} // namespace nccl_ep::ll::combine_smem

// ============================================================================
// Shared-memory budget for the TMA-pipelined LL dispatch SEND phase
// (dispatch_kernel_impl_2sided_lsa_tma, ll/ll_dispatch_lsa.cuh).
//
// Unlike combine_smem::dynamic_smem_bytes above, this budget is NOT divided across warps:
// dispatch_kernel_impl_2sided_lsa_tma uses exactly one warp per CTA to drive the whole
// token-send pipeline (see that file's header comment for why), so the entire per-CTA dynamic
// shared-memory budget is available to that single warp's stage ring.
//
// Compile-time vs runtime split (important): num_stages here is resolved ONCE, host-side, at
// JIT-variant-selection time, from (hidden, dtype, max_dynamic_smem) alone -- the same inputs that
// already key the JIT variant cache. It is NOT re-derived per dispatch call from that call's actual
// token count, because the per-call token count (numTokens) does not participate in JIT variant
// selection today (only hidden/layout/topk/nvlinkOnly/dtype do) -- keying the smem allocation to a
// runtime-varying quantity would mean a new compiled kernel per distinct numTokens/numSms ratio,
// which defeats JIT caching. Instead, num_stages here is an upper bound on allocated stages; the
// kernel itself clamps how many stages it actually *uses* for prefetch to
// min(kNumStages, ceil_div(numTokens, numSms)) at runtime, so a CTA with fewer tokens than stages
// simply prefetches fewer of them -- no wasted work, same fixed allocation.
// ============================================================================

namespace nccl_ep::ll::dispatch_tma_smem {

constexpr int kMinQuantWarps = 2;
constexpr int kMaxQuantWarps = 6;
constexpr int kControlWarps = 1;
constexpr int kCleanupWarps = 1;
constexpr int kQuantReadyBarrier = 1;
constexpr int kQuantReadBarrier = 2;

constexpr int kTmaBarrierBytes = sizeof(std::uint64_t);
constexpr int kTmaPaddingBytes = sizeof(std::uint64_t);
constexpr int kTmaBarrierAndPaddingBytes = kTmaBarrierBytes + kTmaPaddingBytes; // 16

// Upper bound on the number of pipeline stages, independent of smem capacity -- keeps the
// mbarrier array and ring-index arithmetic a small, compile-time-friendly size. This many
// in-flight TMA loads is already enough to hide typical NVLink load latency behind issue-rate;
// going deeper trades shared memory for diminishing returns.
constexpr int kMaxStages = 8;

// Per-stage layout: [payload (hiddenBytes, TMA-loaded from args.inData)]
//                   [header (dispatch_hdr_sz bytes, assembled in-place by lanes, 16B-aligned
//                    already by get_dispatch_hdr_sz's own alignment)]
//                   [mbarrier + padding (kTmaBarrierAndPaddingBytes), tracks the payload load only
//                    -- the header has no load to wait on, it's written directly by lanes and only
//                    needs the warp's own __syncwarp() before being read back out for the store]
__host__ __device__ __forceinline__ int per_stage_bytes(int hidden_bytes, int dispatch_hdr_sz) {
    return hidden_bytes + dispatch_hdr_sz + kTmaBarrierAndPaddingBytes;
}

// Per-CTA (not per-stage) resolved-P2P-pointer cache, one uint64_t per destination rank. See
// dispatchSendPhaseLsaTma's doc comment: ncclGetP2pPtr's result for a given dstRank is loop
// invariant (depends only on currRank/dstRank/recvOff, none of which change across this CTA's
// token range), so it's resolved once into this cache before the send loop instead of once per
// (token, winning lane) -- removing a redundant team-membership check + window-table lookup from
// the hot loop. Placed immediately after the stage ring in the same dynamic smem allocation.
__host__ __device__ __forceinline__ int rank_cache_bytes(int num_ranks) {
    return static_cast<int>(static_cast<size_t>(num_ranks) * sizeof(std::uint64_t));
}

struct DispatchTmaSmemConfig {
    int num_stages;
    int dynamic_smem_bytes; // stage ring + rank-pointer cache, total
    bool feasible;
};

// Static smem footprint of the TMA kernel, as the driver reports it
// (CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES). It is separate from this namespace's dynamic budget, so
// the caller must reserve it out of max_dynamic_smem before choose_config. Raw static state is
// only syncAndSendCounts's `__shared__ bool shIsLastCta`, but the dynamic array is declared
// __align__(kDynamicSmemAlign), so the footprint is the raw size padded up to that alignment.
// Revisit if the TMA kernel's call path gains more static __shared__ state.
constexpr int kDynamicSmemAlign = 1024;
constexpr int kRawStaticSmemBytes = static_cast<int>(sizeof(bool));
constexpr int kStaticSmemBytes = (kRawStaticSmemBytes + kDynamicSmemAlign - 1) / kDynamicSmemAlign * kDynamicSmemAlign;
static_assert(kStaticSmemBytes == 1024, "TMA dispatch static smem footprint changed; re-measure on the loaded cubin");

// hidden_bytes/dispatch_hdr_sz: per the doc comment above, resolved once per JIT variant from
// (hidden, dtype, numTopk) -- the same quantities already baked into that variant's template args.
// max_dynamic_smem: group->max_dynamic_smem (cudaDevAttrMaxSharedMemoryPerBlockOptin), the same
// host-cached value combine's smem config already uses.
// num_ranks: this EP group's world size -- sizes the rank-pointer cache (see rank_cache_bytes
// above); reserved out of the budget before sizing the stage ring, since the cache is a small,
// fixed, per-CTA cost independent of how many stages end up allocated.
__host__ __device__ __forceinline__ DispatchTmaSmemConfig choose_config(
    int hidden_bytes, int dispatch_hdr_sz, int max_dynamic_smem, int num_ranks) {
    const int stage_bytes = per_stage_bytes(hidden_bytes, dispatch_hdr_sz);
    const int cache_bytes = rank_cache_bytes(num_ranks);
    const int stage_budget = max_dynamic_smem - cache_bytes;
    if (stage_bytes <= 0 || stage_budget <= 0) return DispatchTmaSmemConfig{0, 0, false};
    int num_stages = stage_budget / stage_bytes;
    num_stages = num_stages < kMaxStages ? num_stages : kMaxStages;
    if (num_stages <= 0) return DispatchTmaSmemConfig{0, 0, false};
    return DispatchTmaSmemConfig{num_stages, num_stages * stage_bytes + cache_bytes, true};
}

} // namespace nccl_ep::ll::dispatch_tma_smem
