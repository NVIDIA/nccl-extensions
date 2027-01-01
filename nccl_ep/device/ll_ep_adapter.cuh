/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "nccl_ep.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include "nccl_device.h"
#include "ep_enums.h"
#include "common.hpp"
#include "ll/ll_ep_smem.cuh"

namespace nccl_ep {
namespace ll {

// Balance expert groups or token rows across the available CTAs.
constexpr int llGeneralGridCtas(int work, int smBudget) {
    return work == 0 ? 0 : ceil_div(work, ceil_div(work, smBudget));
}

// Selects which LL dispatch kernel family an LSA-eligible call uses, driven by the
// NCCL_EP_DISPATCH_LSA env var (see nccl_ep_env.h): "simt" -> kSimt (dispatch_kernel_impl_2sided_lsa_simt),
// "tma" -> kTma (dispatch_kernel_impl_2sided_lsa_tma, the default), "universal" -> kUniversal (forces
// the general dispatch_kernel_impl in ll_ep.cuh even when the call would otherwise be LSA-eligible).
// kUniversal always wins regardless of eligibility. Both STORE LSA families support NONE, FWD and
// fused DS_FP8E3M4, with rank-major or expert-major output. Eligible CFT calls use their separate LSA
// kernel in either kSimt or kTma mode (rank-major only);
// non-LSA-eligible calls and partial input warp tiles use the general kernel; a kTma call whose stage ring
// cannot fit uses the kSimt kernel (ll_dispatch_launch_algo).
// See ll_dispatch_select_algo in device/jit/ll_dispatch_jit.cuh.
enum class NcclEpDispatchLsaMode { kSimt, kTma, kUniversal };

// How an LL dispatch places the rows of each source rank in a rank-major output. kNone: source r owns rows from
// r * handleMaxTokens. The others serve NCCL_EP_LAYOUT_FLAT, where the blocks are back to back from row 0
// (NCCL_EP_LL_FLAT_PLACEMENT, see nccl_ep_env.h): kPrefix sums the counts of the preceding sources, kAtomic reserves
// each block with an atomic add as the source's count arrives. kRankOrder serves the compact rank-major output
// (ncclEpHandleConfig_t::dispatch_output_compact), with the blocks in ascending source-rank order: the LSA-CFT
// kernel compiles it, where kPrefix puts the rank's own block first; the other kernels run kPrefix, which is in
// rank order there (ll_dispatch_flat_placement). See ll/ll_dispatch_recv.cuh.
enum class LlFlatPlacement { kNone, kPrefix, kAtomic, kRankOrder };
// Ints of the placement state (dispatch_kernel_args_t::flatState): a header, then a 64-bit row count and a 64-bit
// first row per source rank. See DispatchFlatOutput in ll/ll_dispatch_recv.cuh.
constexpr int kLlFlatHeaderInts = 4;
constexpr int ll_flat_state_ints(int numRanks) {
    return kLlFlatHeaderInts + 4 * numRanks;
}

// Both the NCCL_EP_COMBINE_LSA request for one ncclEpCombine call (see nccl_ep_env.h) and the
// concrete LL combine kernel ll_combine_select_kernel (jit/ll_combine_jit.cuh) resolves it to --
// one enum for requests and resolved kernels. Not every value
// is meaningful in both roles:
//   kNone:        valid only as a request -- NCCL_EP_COMBINE_LSA unset; defer to
//                 eligibility (ll_combine_select_kernel's kNone case). Never a resolved kernel.
//   kDefault:     the general kernel. Valid as a request ("universal", always honorable) and as
//                 the resolved kernel (ineligible for any LSA-only kernel).
//   k2SidedLsa / k1SidedLsa: valid as a request ("2sided"/"1sided") and as the resolved
//                 kernel for that request.
//   kAutoLsa:   the on-device 1-sided-vs-2-sided auto-pick kernel. Only ever a resolved
//                 kernel (for an unenforced, eligible call) -- nothing can request it directly.
//   kInvalid:     an enforced request eligibility can't honor. Only ever a resolved kernel;
//                 callers must check for it and fail, never launch a kernel.
//   k2SidedLamportLsa: opt-in only ("lamport"), never auto-selected. 2-sided send phase, barrier-free receive that
//                 polls a sentinel-poisoned landing region (nccl_ep::LamportRegion).
//   kCftRm / kCftRmReady: explicit "cft_counted" / "cft_rank_ready" requests.
//   kCftAuto:     "cft_auto" request only; resolved per call to kCftRm or kCftRmReady from the call's
//                 step bound (ll_combine_select_kernel). Never a resolved kernel.
// k2SidedLsa and k2SidedLamportLsa run rank-major and expert-major; k1SidedLsa and kAutoLsa
// rank-major only (ll_combine_request_takes_layout).
enum class LlCombineKernel {
    kNone, kDefault, k2SidedLsa, k1SidedLsa, kAutoLsa, kInvalid, k2SidedLamportLsa, kCftRm, kCftRmReady, kCftAuto
};

// A resolved CFT combine kernel; false for the kCftAuto request (see ll_combine_requests_cft).
inline constexpr bool ll_combine_uses_cft(LlCombineKernel kernel) {
    return kernel == LlCombineKernel::kCftRm || kernel == LlCombineKernel::kCftRmReady;
}

// A request that can resolve to a CFT combine kernel: either explicit protocol or cft_auto.
inline constexpr bool ll_combine_requests_cft(LlCombineKernel request) {
    return ll_combine_uses_cft(request) || request == LlCombineKernel::kCftAuto;
}

inline constexpr bool ll_combine_uses_lsa_smem_layout(LlCombineKernel kernel) {
    return kernel == LlCombineKernel::k2SidedLsa || kernel == LlCombineKernel::k1SidedLsa ||
        kernel == LlCombineKernel::kAutoLsa || kernel == LlCombineKernel::k2SidedLamportLsa ||
        ll_combine_uses_cft(kernel);
}

inline constexpr bool ll_cft_combine_rank_count_supported(int numRanks) {
    return numRanks > 0 && numRanks <= combine_smem::kMaxCftCombineRanks;
}

inline constexpr bool ll_cft_combine_row_supported(size_t maxTokenBytes) {
    // The smallest CFT-combine row is H1024 in BF16/FP16.
    return maxTokenBytes >= 1024 * sizeof(uint16_t);
}

inline constexpr bool ll_combine_can_select_cft(LlCombineKernel request, size_t maxTokenBytes) {
    return ll_combine_requests_cft(request) && ll_cft_combine_row_supported(maxTokenBytes);
}

// Keep shared-quantization eligibility identical in the host geometry, JIT
// launch bounds, and device staging allocation.
// Tuning-derived cutoff: shared staging was validated through H=16384 on
// GB200. This is not a correctness limit; capacity is checked separately.
constexpr int kLlDsFp8SharedHiddenLimit = 16384;
constexpr int kLlDsFp8CompactWarps = 16;

// Conservative allowance for epoch scratch and static-allocation alignment.
// Staging is static shared memory, so do not use the opt-in budget above 48 KiB.
inline bool ll_dispatch_stage_quant(int hidden, int max_shared_bytes) {
    if (hidden <= 0 || hidden > kLlDsFp8SharedHiddenLimit) return false;
    const int required = hidden + (hidden / 128) * sizeof(float) + 32;
    return required <= std::min(max_shared_bytes, 48 * 1024);
}

// CFT currently stages BF16/FP16 payload elements.
constexpr int kCftElementBytes = sizeof(uint16_t);

// QUANT_FWD over LSA-CFT forwards the token row and the scale row as opaque
// bytes; TMA and fabric puts need each to be a nonzero multiple of 16 bytes.
__host__ __device__ constexpr bool ll_cft_forward_rows_supported(size_t tokenRowBytes, size_t scaleRowBytes) {
    return tokenRowBytes != 0 && tokenRowBytes % 16 == 0 && scaleRowBytes != 0 && scaleRowBytes % 16 == 0;
}

// Uses the actual dispatch selector so public output binding and launch agree.
// General CFT zero-copy is unsupported; STORE zero-copy is unaffected.
// cftLsa: LlCftDispatchSettings::lsa (NCCL_EP_LL_CFT_LSA).
bool ll_cft_zero_copy_supported(
    bool nvlinkOnly, ncclEpDispQuant_t recipe, ncclEpLayout_t layout,
    NcclEpDispatchLsaMode lsaMode, int hidden, ncclDataType_t tokenDtype, bool cftLsa = true);

// Whether a STORE dispatch launches the TMA kernel: the selection of the launch itself
// (ll_dispatch_launch_algo), for a caller that prepares TMA-only options.
bool ll_dispatch_launches_tma(
    bool nvlinkOnly, ncclEpDispQuant_t recipe, ncclEpLayout_t layout, NcclEpDispatchLsaMode lsaMode, int hidden,
    ncclDataType_t tokenDtype, int numAttnRanks, int scaleBytesPerToken, int numTopk, int maxDynamicSmem,
    int numRanks);

// LSA-CFT sources of a compact shape (ll_lsa_cft_compact_shape) with at most
// this many tokens use the compact counted kernel (counted writes, counts
// published right after routing). Larger sends use ordinary writes in the
// general kernel and publish after completion. Each rank chooses from its own
// token count. Unless no rank of the group can leave the compact kernel
// (ll_lsa_cft_always_compact), both kernels are therefore built to receive
// from either form (ll_lsa_cft_mixed_sources), so ranks on both sides of the
// threshold can share one dispatch, at 0.1 to 0.2 us per dispatch on 8 and
// 16 ranks.
// NCCL_EP_LL_CFT_MIXED_SOURCES=1 builds them that way for every group, and
// =0 builds each kernel for sources of its own form only: every rank of a
// dispatch then has to be on the same side of the threshold, and a source of
// the other form ends the dispatch with an error that names the two
// settings. The default is 64: up to there the compact kernel is ahead of
// both the store path and the general kernel on every measured shape, and
// from 128 tokens it is not. NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS=0 turns it
// off.
constexpr int kLlLsaCftCountedMaxTokensDefault = 64;

// cft_auto: bounds <= this use counted arrival, larger rank-ready.
// OCI GB200 EP8/EP16, H7168 BF16, top-8, E256, T==capacity, counted in two 3 KiB stages
// (2026-12-16): counted leads by 9-12% at T=128 and is at least as fast at T=256; ready
// leads by about 5% at T=512. A bound above the live batch favors the larger cut-off.
constexpr int kLlCftAutoReadyThresholdDefault = 256;

// The LSA-CFT dispatch settings of a group: the NCCL_EP_LL_CFT_* tuning
// variables of nccl_ep_env.h, parsed and checked once at group creation, with
// their defaults. The host passes them to call_dispatch (DispatchParams) and
// call_combine; nothing below reads the environment.
struct LlCftDispatchSettings {
    // NCCL_EP_LL_CFT_LSA: rank-major CFT dispatch runs the LSA-CFT kernel
    // (ll/ll_dispatch_cft_lsa.cuh). Off selects staged general CFT dispatch and,
    // unless NCCL_EP_COMBINE_LSA selects a CFT combine (which does not depend on
    // this setting), the general combine. CFT zero-copy requires LSA-CFT dispatch.
    bool lsa = true;
    // NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS: 0 = the compact counted kernel is off.
    int countedMaxTokens = kLlLsaCftCountedMaxTokensDefault;
    // NCCL_EP_LL_CFT_MIXED_SOURCES: 1 = both kernels receive from sources of
    // either form, so ranks on both sides of the threshold can share a
    // dispatch (ll_lsa_cft_mixed_sources); 0 = each kernel receives from its
    // own form only; -1 (unset) = automatic, on unless every rank of the
    // group always runs the compact kernel (ll_lsa_cft_mixed_sources_requested).
    int mixedSources = -1;
    // NCCL_EP_LL_CFT_TAIL_FILL_CTAS: -1 automatic, 0 off, n > 0 forced
    // (ll_lsa_cft_tail_fill_ctas).
    int tailFillCtas = -1;
    // NCCL_EP_LL_CFT_COUNT_CTA: false = no count CTA (ll_lsa_cft_compact_launch).
    bool countCta = true;
    // NCCL_EP_LL_CFT_DEST_SPLIT: -1 automatic, 1 off, 2 or 4 an upper bound
    // (ll_lsa_cft_dest_split).
    int destSplit = -1;
    // NCCL_EP_LL_CFT_COUNTED_MAX_MB in bytes: -1 automatic (the bound of the
    // rank count, ll_lsa_cft_compact_max_bytes), 0 no send-volume bound,
    // n > 0 a fixed bound (ll_lsa_cft_compact_volume_ok).
    long long countedMaxBytes = -1;
    // NCCL_EP_LL_CFT_MIN_CTAS: 0 off, n > 0 the floor of CTAs that receive in
    // a compact counted launch (ll_lsa_cft_recv_only_ctas).
    int minCtas = 0;
    // Early polling requires each aligned header word to arrive indivisibly.
    bool lamportHdr = false;
};
constexpr int kLlCftCompactRecvMaxTokens = 4096;
constexpr int kLlCftCompactRecvWarps = 8;
constexpr int kLlCftRecvRowsPerWarpDefault = 8;
constexpr int kLlCftRecvRowsMinTokensDefault = 64;
constexpr int kLlCftRecvRowsFallbackPerWarpDefault = 4;
constexpr int kLlCftRecvRowsFallbackMinTokensDefault = 32;

// The compact counted wire keeps token identity, uint16 expert IDs, and FP32
// weights in contiguous planes: a 4-byte token index, top-k 2-byte IDs padded
// to a 4-byte boundary, top-k 4-byte weights, rounded up to 16 bytes. That is
// 48 bytes at top-6/7, 64 at top-8 and 112 at top-16 (the ordinary rank-major
// header needs 64, 80 and 144). Every row remains a valid 16-byte
// counted-write payload. Zero means no compact header for this top-k.
constexpr int kLlLsaCftCompactMaxTopk = 16;
__host__ __device__ constexpr int ll_lsa_cft_counted_wire_header_bytes(int numTopk) {
    return numTopk >= 1 && numTopk <= kLlLsaCftCompactMaxTopk
        ? ((((4 + 2 * numTopk + 3) & ~3) + 4 * numTopk + 15) & ~15)
        : 0;
}

// Ahead of the token payload, retain the compact wire header, 16-byte
// transport state, one packed destination word per route, and two control
// words. Round the complete region to the payload's 16-byte alignment.
__host__ __device__ constexpr int ll_lsa_cft_counted_tile_header_bytes(int numTopk) {
    const int wireBytes = ll_lsa_cft_counted_wire_header_bytes(numTopk);
    return wireBytes == 0
        ? 0
        : ((wireBytes + 16 + numTopk * static_cast<int>(sizeof(int)) +
            2 * static_cast<int>(sizeof(int)) + 15) & ~15);
}

// Top-k values beyond the compact header's range use the general kernel only.
__host__ __device__ constexpr bool ll_lsa_cft_inline_counted_shape(int numTopk) {
    return ll_lsa_cft_counted_wire_header_bytes(numTopk) != 0;
}

// Compact counted geometry depends on the workload, not a particular GPU's
// physical SM count. Group creation separately verifies native CFT support.
// Keep admission explicit for the CFT architectures it was validated on; the
// probed count continues to bound concurrent SM use, not the token grid.
__host__ __device__ constexpr bool ll_lsa_cft_compact_device_supported(
    int deviceSm, int deviceSmCount) {
    return deviceSmCount > 0 &&
        (deviceSm == 100 || deviceSm == 103 || deviceSm == 107);
}

// LSA-CFT dispatch admits one NCCL LSA team of up to 512 ranks.
// Per-destination routing state is
// sized by the JIT rank template (LsaCftSmem in ll/ll_dispatch_cft_lsa.cuh),
// so this bounds admission, not the shared-memory footprint of smaller teams.
constexpr int kLlLsaCftMaxRanks = 512;

// Group shapes the compact counted kernel takes: any hidden size and payload
// form the LSA-CFT kernel admits, a top-k within the compact header's range,
// experts sharded evenly over the ranks of one LSA team (kLlLsaCftMaxRanks).
// The receive side covers the source ranks in successive group rounds, so
// the rank count does not change the one-CTA-per-token launch.
// The compact wire header carries an expert ID in 16 bits, and a masked
// entry (-1) travels as 0xffff. With more than this many experts an ID
// would be cut, and at 65536 experts the masked value would name the last
// expert. Larger expert counts run the general kernel.
constexpr int kLlLsaCftCompactMaxExperts = 65535;
__host__ __device__ constexpr bool ll_lsa_cft_compact_shape(
    int numTopk, int numExperts, int numRanks, int deviceSm, int deviceSmCount) {
    return ll_lsa_cft_inline_counted_shape(numTopk) &&
        numRanks > 0 && numRanks <= kLlLsaCftMaxRanks &&
        numExperts > 0 && numExperts <= kLlLsaCftCompactMaxExperts && numExperts % numRanks == 0 &&
        ll_lsa_cft_compact_device_supported(deviceSm, deviceSmCount);
}

// The two/four-token deterministic slot optimization uses one uint32 bit per
// destination rank. Larger EP sizes retain the same counted launch but use the
// general atomic slot reservation.
__host__ __device__ constexpr int ll_lsa_cft_tiny_num_sms(
    bool countedPayload, int numSms, int numRanks) {
    return countedPayload && numRanks <= 32 && numSms >= 1 && numSms <= 4
        ? numSms
        : 0;
}

// Group-level: whether a rank of the group can select the compact counted
// kernel at all (a qualified shape, direct output windows, a compact header
// shape and a positive threshold). Nothing here depends on one rank's token
// count, so every rank of a dispatch agrees.
__host__ __device__ constexpr bool ll_lsa_cft_compact_selectable(
    bool compactShape, bool zeroCopy, int numTopk, int countedMaxTokens) {
    return compactShape && zeroCopy && ll_lsa_cft_inline_counted_shape(numTopk) && countedMaxTokens > 0;
}

// Ranks choose the compact counted or the general kernel from their own token
// count. With mixed sources (requested:
// ll_lsa_cft_mixed_sources_requested) one dispatch can contain both:
// whenever the compact kernel is selectable for the group, every rank's
// kernel is built to receive from either form (kCftMixedSources). Otherwise
// both keep their single-form receive path and report a source of the other
// form (cftReportOtherKernelSource).
__host__ __device__ constexpr bool ll_lsa_cft_mixed_sources(
    bool compactShape, bool zeroCopy, int numTopk, int countedMaxTokens, bool requested) {
    return requested && ll_lsa_cft_compact_selectable(compactShape, zeroCopy, numTopk, countedMaxTokens);
}

// The compact kernel pays the counted-write cost on every byte and launches
// one CTA per token, so it loses to the general kernel once a dispatch is
// bound by volume, not latency. Besides the token threshold, a source
// therefore uses it only while its estimated send volume stays within a
// bound. The estimate assumes uniformly random routing: top-k experts hit
// R * (1 - (1 - 1/R)^k) distinct ranks of R, one of them local in 1 of R cases.
// The general kernel's fixed work is per rank (header batches, count
// publication, the completion handshake), so the crossover moves up with the
// team: the bound is kLlLsaCftCompactMaxBytes up to
// kLlLsaCftCompactBoundRanks ranks and grows in proportion above, 1 MiB per
// rank. The measured crossovers are in the design note
// (docs/plc/ll-cft-compact-dispatch, Results, "Send-volume bound").
constexpr long long kLlLsaCftCompactMaxBytes = 16ll * 1024 * 1024;
constexpr int kLlLsaCftCompactBoundRanks = 16;
__host__ __device__ constexpr long long ll_lsa_cft_compact_max_bytes(int numRanks) {
    return kLlLsaCftCompactMaxBytes *
        (numRanks > kLlLsaCftCompactBoundRanks ? numRanks : kLlLsaCftCompactBoundRanks) /
        kLlLsaCftCompactBoundRanks;
}
__host__ __device__ constexpr long long ll_lsa_cft_estimated_send_bytes(
    int numTokens, int numTopk, int numRanks, long long messageBytes) {
    if (numTokens <= 0 || numTopk <= 0 || numRanks <= 1 || messageBytes <= 0) {
        return 0;
    }
    double miss = 1.0;
    for (int k = 0; k < numTopk; ++k) {
        miss *= 1.0 - 1.0 / numRanks;
    }
    const double remoteRanks = (numRanks - 1) * (1.0 - miss);
    return static_cast<long long>(numTokens * remoteRanks * static_cast<double>(messageBytes));
}
// maxBytes (LlCftDispatchSettings::countedMaxBytes): negative for the bound
// of the rank count, 0 for no bound, otherwise a fixed bound in bytes. Each
// source applies the bound to its own launch. The bound in bytes, 0 for
// none, is the same on every rank of a group (the group vote).
__host__ __device__ constexpr long long ll_lsa_cft_compact_volume_bound(int numRanks, long long maxBytes) {
    return maxBytes < 0 ? ll_lsa_cft_compact_max_bytes(numRanks) : maxBytes;
}
__host__ __device__ constexpr bool ll_lsa_cft_compact_volume_ok(
    int numTokens, int numTopk, int numRanks, long long messageBytes, long long maxBytes) {
    const long long bound = ll_lsa_cft_compact_volume_bound(numRanks, maxBytes);
    return bound == 0 || ll_lsa_cft_estimated_send_bytes(numTokens, numTopk, numRanks, messageBytes) <= bound;
}

// A compact counted receive warp can divide its 32 lanes into independent
// metadata-row groups: four rows from batch 32 and eight rows from batch 64
// (ll_lsa_cft_default_recv_rows_per_warp). A lane decodes at most two top-k
// entries of a compact header, so eight rows (four-lane groups) cover top-k
// up to 8, four rows up to 16. A larger request is reduced to that maximum;
// invalid or ineligible requests fall back to one row.
__host__ __device__ constexpr int ll_lsa_cft_max_recv_rows_per_warp(int numTopk) {
    return numTopk <= 8 ? 8 : numTopk <= 16 ? 4 : numTopk <= 32 ? 2 : 1;
}
// Rows one warp records from ordinary rank-major headers (one top-k entry per
// lane), used when a compact counted kernel receives a general-kernel source.
__host__ __device__ constexpr int ll_lsa_cft_ordinary_rows_per_warp(int numTopk) {
    return numTopk <= 8 ? 4 : numTopk <= 16 ? 2 : 1;
}
__host__ __device__ constexpr int ll_lsa_cft_select_recv_rows_per_warp(
    bool countedPayload, bool zeroCopy, int numTopk, int requested) {
    return countedPayload && zeroCopy && numTopk > 0 && numTopk <= 32 &&
            (requested == 2 || requested == 4 || requested == 8)
        ? (requested < ll_lsa_cft_max_recv_rows_per_warp(numTopk)
               ? requested
               : ll_lsa_cft_max_recv_rows_per_warp(numTopk))
        : 1;
}
__host__ __device__ constexpr int ll_lsa_cft_default_recv_rows_per_warp(int numTokens) {
    return numTokens >= kLlCftRecvRowsMinTokensDefault
        ? kLlCftRecvRowsPerWarpDefault
        : numTokens >= kLlCftRecvRowsFallbackMinTokensDefault
        ? kLlCftRecvRowsFallbackPerWarpDefault
        : 1;
}

// Size receive warps from capacity: even zero-token ranks may receive peer traffic.
// Keep a sender/helper pair and the validated per-group warp ceiling.
inline int ll_lsa_cft_choose_warps_per_group(
    int currentWarpsPerGroup, int maxTokensPerRank, int numLocalExperts) {
    const int tokensPerGroup = static_cast<int>(
        nccl_ep::ceil_div<int64_t>(maxTokensPerRank, numLocalExperts));
    int requested = 2;
    while (requested < currentWarpsPerGroup && requested < tokensPerGroup) {
        requested *= 2;
    }
    return std::min(currentWarpsPerGroup, requested);
}

// LSA-CFT per-CTA dynamic shared memory for the precomputed destination list:
// list[tokensPerCta][numTopk] destination ranks plus nd[tokensPerCta] counts.
// Shared by the host sizing (ll_ep_adapter.cu) and the device carve.
__host__ __device__ constexpr int ll_lsa_cft_tokens_per_cta(int maxTokensPerRank, int numSms) {
    return nccl_ep::ceil_div(maxTokensPerRank, numSms);
}
// The compact counted protocol assigns exactly one live token to every CTA.
// Requiring grid==tokens also prevents a raised counted threshold or a low
// device-SM budget from silently retaining the compact geometry after the
// counted transport has become ineligible.
__host__ __device__ constexpr bool ll_lsa_cft_use_compact_counted_geometry(
    bool countedPayload, int numTokens, int numSms, int destSplit = 1) {
    return countedPayload && numTokens > 0 && destSplit >= 1 && numSms == numTokens * destSplit;
}
// Tail-fill CTAs of the compact counted kernel. Its grid is one CTA per token,
// so a small batch on a large-capacity handle left the -1 fill of the unused
// ID rows [n, R) of every source to one warp per source on one to eight SMs:
// 15 us at one token and R = 4096, 2.5 us from eight tokens. The launch
// appends this many CTAs that do nothing but that fill (lsaCftTailFillCta),
// 16 KiB each, and adds none beyond a grid of kLlCftTailFillMaxGrid blocks.
// That number is an upper bound for the fill-only CTAs, not a residency
// guarantee: how many blocks the device holds at once follows from the
// registers of the compiled kernel, and launch_ll_dispatch checks the whole
// grid against that occupancy before it launches (check_grid_residency).
// numOtherCtas is the grid without them: the count CTA, the token CTAs and
// the receive-only CTAs.
// requested: -1 automatic, 0 off, n > 0 forced (NCCL_EP_LL_CFT_TAIL_FILL_CTAS).
constexpr int kLlCftTailFillMaxCtas = 64;  // one request bit per fill CTA
constexpr int kLlCftTailFillBytesPerCta = 16 * 1024;
constexpr int kLlCftTailFillMinBytes = 64 * 1024;
constexpr int kLlCftTailFillMaxGrid = 320;
__host__ __device__ constexpr int ll_lsa_cft_tail_fill_ctas(
    int numRanks, int maxTokensPerRank, int numTokens, int numTopk, int numOtherCtas, int requested) {
    if (requested == 0 || numRanks <= 0 || numTopk <= 0 || numOtherCtas <= 0 ||
        maxTokensPerRank <= numTokens) {
        return 0;
    }
    const long long bytes = static_cast<long long>(numRanks) * (maxTokensPerRank - numTokens) *
        numTopk * static_cast<long long>(sizeof(int));
    if (requested < 0 && bytes < kLlCftTailFillMinBytes) {
        return 0;
    }
    long long want = requested > 0
        ? requested
        : (bytes + kLlCftTailFillBytesPerCta - 1) / kLlCftTailFillBytesPerCta;
    if (want > kLlCftTailFillMaxCtas) want = kLlCftTailFillMaxCtas;
    if (want > kLlCftTailFillMaxGrid - numOtherCtas) want = kLlCftTailFillMaxGrid - numOtherCtas;
    return want > 0 ? static_cast<int>(want) : 0;
}
// A compact counted receive group records groupRows rows per iteration (its
// warps times the rows per warp, both chosen from the local token count). A
// source with more than this many iterations of rows is handed to the
// tail-fill CTAs instead (kCftUnusedTopkRowsFillRecordFlag). A uniform batch never
// reaches the limit: the group size grows with the local token count.
constexpr int kLlCftWideRecvIterations = 16;
__host__ __device__ constexpr bool ll_lsa_cft_wide_recv(int numRows, int groupRows) {
    return numRows > kLlCftWideRecvIterations * groupRows;
}
// Count CTA of the compact counted kernel. Without it the counts of a source
// are published by the token CTA that finished routing last, before it issues
// its own writes: about 2 us on the path of that token, which every receiver
// waits for. The launch therefore starts with one CTA that sends nothing
// (block 0): it counts the tokens per
// destination from the routing input, publishes the counts, and resets the
// slot counters and advances the epoch once every token CTA has routed.
// Token CTAs only take their slots and send.
// The fill-only CTAs of such a launch watch the count words of the sources
// themselves and start a source's fill as its count arrives; the count CTA
// holds the epoch until each of them has read it. Nothing in the count CTA
// depends on the size of the team. Its per-destination counters and peer
// pointers use the CTA's dynamic shared memory (kLlCftCountCtaBytesPerRank:
// a counter and a pointer per rank, with alignment), which a compact counted
// launch sizes for them (ll_lsa_cft_count_cta_smem_bytes).
// ll_lsa_cft_compact_launch decides whether a launch has the count CTA;
// LlCftDispatchSettings::countCta off keeps the publication in the token CTAs.
constexpr int kLlCftCountCtaBytesPerRank = 16;
__host__ __device__ constexpr int ll_lsa_cft_count_cta_smem_bytes(int numRanks) {
    return numRanks > 0 ? numRanks * kLlCftCountCtaBytesPerRank : 0;
}
// Dynamic shared memory per CTA of a compact counted launch: the staging
// tile of a token CTA, and at least the counters and peer pointers of the
// count CTA.
__host__ __device__ constexpr int ll_lsa_cft_compact_smem_bytes(int tileBytes, int numRanks) {
    return tileBytes > ll_lsa_cft_count_cta_smem_bytes(numRanks)
        ? tileBytes
        : ll_lsa_cft_count_cta_smem_bytes(numRanks);
}
__host__ __device__ constexpr bool ll_lsa_cft_use_count_cta(
    bool countedPayload, int numTokens, int numRanks, int dynamicSmemBytes) {
    return countedPayload && numTokens >= 1 && numRanks >= 1 &&
        dynamicSmemBytes >= ll_lsa_cft_count_cta_smem_bytes(numRanks);
}
// Destination split of the compact counted kernel. One lane issues all
// writes of a CTA, about 0.1 us each: three per destination with forwarded
// scales, so a top-16 token on 16 ranks spends 4 us issuing 45 writes. With a
// split of S the token gets S CTAs; each stages the payload and takes every
// S-th distinct destination, and the grid has S CTAs per token. The split is
// the largest of 4, 2, 1 that leaves at least two destinations per CTA and at
// most kLlCftDestSplitMaxTokenCtas token CTAs; it needs the count CTA.
// requested: -1 automatic, 1 off, 2 or 4 an upper bound (NCCL_EP_LL_CFT_DEST_SPLIT).
constexpr int kLlCftDestSplitMaxTokenCtas = 64;
__host__ __device__ constexpr int ll_lsa_cft_dest_split(
    int numTokens, int numTopk, int numRanks, int requested) {
    const int dests = numTopk < numRanks ? numTopk : numRanks - 1;
    int split = requested == 2 ? 2 : (requested == 1 ? 1 : 4);
    while (split > 1 &&
           (numTokens <= 0 || numTokens * split > kLlCftDestSplitMaxTokenCtas || dests < 2 * split)) {
        split /= 2;
    }
    return split;
}
// Receive-only CTAs of the compact counted kernel (opt-in,
// LlCftDispatchSettings::minCtas). Its grid is one CTA per token (times the
// destination split) and the same CTAs receive, so a launch of one or two
// tokens has a handful of CTAs for all source ranks, and the two send warps
// of each delay the sources whose receive group they are in. With a floor
// the launch appends CTAs that send nothing and only receive, until that
// many CTAs receive. The receive groups are spread over all of them, the
// receive-only CTAs first.
// The floor is at most the rank count (a receiving CTA per source rank) and
// at most an explicitly set dispatch SM budget (smBudget > 0); the count CTA
// and the token CTAs are outside that budget, as without a floor. At most
// kLlCftRecvOnlyMaxCtas are appended: their number is a kernel template
// argument, and the count CTA waits for a report of each.
// The count CTA advances the epoch only after each of these CTAs has read
// it, so they need the count CTA.
// requestedFloor: 0 off, n > 0 the floor (NCCL_EP_LL_CFT_MIN_CTAS).
constexpr int kLlCftRecvOnlyMaxCtas = 32;
__host__ __device__ constexpr int ll_lsa_cft_recv_only_ctas(
    bool countCta, int tokenCtas, int numRanks, int requestedFloor, int smBudget) {
    if (!countCta || tokenCtas < 1 || numRanks < 2 || requestedFloor <= 0) {
        return 0;
    }
    int floor = requestedFloor;
    if (floor > numRanks) {
        floor = numRanks;
    }
    if (smBudget > 0 && floor > smBudget) {
        floor = smBudget;
    }
    int extra = floor - tokenCtas;
    if (extra > kLlCftRecvOnlyMaxCtas) {
        extra = kLlCftRecvOnlyMaxCtas;
    }
    return extra > 0 ? extra : 0;
}
// Receive warp groups per CTA when recvCtas CTAs share the receive groups:
// the smallest power of two that gives every source rank a group, at most
// one group per warp. A power of two always leaves a CTA of numWarps warps.
__host__ __device__ constexpr int ll_lsa_cft_recv_warp_groups(int numRecvGroups, int recvCtas, int numWarps) {
    int groups = 1;
    while (groups < numWarps && groups * recvCtas < numRecvGroups) {
        groups *= 2;
    }
    return groups;
}
// Lamport header arrival of the compact counted kernel: its receivers poll each row's header words until none is the
// sentinel (lamport::kSentinel) and re-arm them; the host poisons the header regions at creation. No header word is
// the sentinel on the wire: token id >= 0, expert ids as id + 1 (0 for none), a weight with its bits as a quiet NaN
// (the sender sees to both, prepareCountedTokenCftLsa). Dedicated receive CTAs, no receive-only and no
// fill-only CTAs. On whenever ll_lsa_cft_lamport_off_reason finds nothing against it.
// What a weight with the sentinel's bits (a NaN) travels as: the canonical quiet NaN.
constexpr uint32_t kLlCftLamportWeightNan = 0x7FC00000u;
// An expert id travels as id + 1 in 16 bits and must not be 0xffff: two of them, or the last one of an odd top-k
// beside its padding, make the sentinel.
constexpr int kLlLsaCftLamportMaxExperts = 65534;
// Lamport headers: receive CTAs per source. Each polls an interleaved slice of the source's rows, so a large batch is
// polled by many CTAs at once.
//   maxRecvCtas (ll_lsa_cft_lamport_recv_ctas_bound): 0 = the receive CTAs follow the batch: one CTA per group of
//     rows the receive group records at once (max(numRanks, numTokens) receive CTAs). n > 0 = at most n receive
//     CTAs: as many slices as let one pass of the receive groups (groupRows rows each) cover a full batch, reduced
//     to n receive CTAs (ll_lsa_cft_lamport_warp_groups packs the sources into them).
__host__ __device__ constexpr int ll_lsa_cft_recv_slices(
    int numTokens, int numRecvGroups, int warpGroupsPerCta, int groupRows, int maxRecvCtas) {
    if (maxRecvCtas > 0) {
        const long long maxSlices =
            numRecvGroups > 0 ? static_cast<long long>(maxRecvCtas) * warpGroupsPerCta / numRecvGroups : 1;
        long long slices = groupRows > 0 ? ceil_div<long long>(numTokens, groupRows) : 1;
        if (slices > maxSlices) {
            slices = maxSlices;
        }
        return slices < 1 ? 1 : static_cast<int>(slices);
    }
    return numRecvGroups > 0 && numTokens > numRecvGroups ? numTokens / numRecvGroups : 1;
}
// Lamport headers: receive CTAs of a launch, one warp group per receive group and slice.
__host__ __device__ constexpr int ll_lsa_cft_lamport_recv_ctas(int numRecvGroups, int recvSlices, int warpGroupsPerCta) {
    const long long groups = static_cast<long long>(numRecvGroups) * recvSlices;
    return static_cast<int>(ceil_div<long long>(groups, warpGroupsPerCta));
}
// Upper bound of the grid of a Lamport launch for a handle of this token bound, over every token count t of a rank:
// the count CTA, at most 4t and kLlCftDestSplitMaxTokenCtas token CTAs with a destination split and t without, and
// receive CTAs: at most maxRecvCtas (0: as many as token CTAs or tokens, ll_lsa_cft_recv_slices), or one per
// kLlCftCompactRecvWarps source ranks.
__host__ __device__ constexpr int ll_lsa_cft_lamport_token_ctas_bound(int handleMaxTokens) {
    const int splitCtas = 4 * handleMaxTokens < kLlCftDestSplitMaxTokenCtas
        ? 4 * handleMaxTokens
        : kLlCftDestSplitMaxTokenCtas;
    return handleMaxTokens > splitCtas ? handleMaxTokens : splitCtas;
}
__host__ __device__ constexpr int ll_lsa_cft_lamport_min_recv_ctas(int numRanks) {
    return ceil_div(numRanks, kLlCftCompactRecvWarps);
}
__host__ __device__ constexpr int ll_lsa_cft_lamport_grid_bound(int handleMaxTokens, int numRanks, int maxRecvCtas) {
    const int tokenCtas = ll_lsa_cft_lamport_token_ctas_bound(handleMaxTokens);
    const int rankCtas = ll_lsa_cft_lamport_min_recv_ctas(numRanks);
    const int batchCtas = maxRecvCtas > 0 ? maxRecvCtas : tokenCtas;
    return 1 + tokenCtas + (batchCtas > rankCtas ? batchCtas : rankCtas);
}
// Blocks of a Lamport launch per SM that a device holds whatever the compiled kernel needs.
constexpr int kLlCftLamportBlocksPerSm = 1;
// Each bound row needs at least one token CTA. A destination split can reduce the admissible bound further.
inline constexpr size_t ll_lsa_cft_lamport_hdr_rows(
    size_t capacity, int countedMaxTokens, int numRanks, int deviceBlocks) {
    const int tokenBudget = deviceBlocks - 1 - ll_lsa_cft_lamport_min_recv_ctas(numRanks);
    const int rows = std::min({countedMaxTokens, kLlCftCompactRecvMaxTokens, tokenBudget});
    return rows > 0 ? std::min(capacity, static_cast<size_t>(rows)) : 0;
}
// The bound on the receive CTAs of a Lamport launch (maxRecvCtas of the helpers above) for a handle of this token
// bound, from values every rank shares:
//   0    they follow the batch: that grid has at most deviceBlocks blocks;
//   n    at most n: what fits beside the count CTA and the token CTAs;
//   -1   one receive CTA per kLlCftCompactRecvWarps source ranks does not fit: no Lamport headers.
//   deviceBlocks: SMs of the device times kLlCftLamportBlocksPerSm. The group vote rejects ranks whose SM counts
//                 differ: they could decide differently.
__host__ __device__ constexpr int ll_lsa_cft_lamport_recv_ctas_bound(
    int handleMaxTokens, int numRanks, int deviceBlocks) {
    const int rankCtas = ll_lsa_cft_lamport_min_recv_ctas(numRanks);
    const int room = deviceBlocks - 1 - ll_lsa_cft_lamport_token_ctas_bound(handleMaxTokens);
    if (room < rankCtas) {
        return -1;
    }
    if (ll_lsa_cft_lamport_grid_bound(handleMaxTokens, numRanks, 0) <= deviceBlocks) {
        return 0;
    }
    return room;
}
// Empty sources still receive compact counted rows from nonempty peers. One
// control CTA publishes zero counts and performs the same R=1 receive protocol.
// It is outside the positive-token one-CTA-per-token performance contract.
__host__ __device__ constexpr bool ll_lsa_cft_use_empty_counted_geometry(
    bool countedPayload, int numTokens, int numSms) {
    return countedPayload && numTokens == 0 && numSms == 1;
}
// This source's choice between the two LSA-CFT kernels. `selectable` is the
// group-level answer (ll_lsa_cft_compact_selectable); the source then takes the
// compact counted kernel when its own token count is within the threshold
// and the compact receive bound, and its send volume within the volume bound.
__host__ __device__ constexpr bool ll_lsa_cft_use_compact_kernel(
    bool selectable, int numTokens, int numTopk, int numRanks, int countedMaxTokens, long long messageBytes,
    long long maxBytes) {
    return selectable && numTokens >= 0 && numTokens <= countedMaxTokens &&
        numTokens <= kLlCftCompactRecvMaxTokens &&
        ll_lsa_cft_compact_volume_ok(numTokens, numTopk, numRanks, messageBytes, maxBytes);
}
// Whether a handle with an explicit token bound (the max_num_tokens of the handle update, which the caller passes
// on every rank) stays within the compact counted kernel for every token count of a rank: the bound is within the
// threshold and the volume bound. `selectable`: ll_lsa_cft_compact_selectable.
__host__ __device__ constexpr bool ll_lsa_cft_compact_handle(
    bool selectable, int handleMaxTokens, int numTopk, int numRanks, int countedMaxTokens, long long messageBytes,
    long long maxBytes) {
    return handleMaxTokens >= 1 &&
        ll_lsa_cft_use_compact_kernel(selectable, handleMaxTokens, numTopk, numRanks, countedMaxTokens, messageBytes,
                                      maxBytes);
}
// Lamport header area: a region of the group's CFT receive buffer, per parity and source rank, that only kernels
// with Lamport headers write (the compact header rows of their puts) and read. It holds the sentinel wherever a
// row is not in flight: the sender's rows carry the sentinel in their padding, and the receiver re-arms every other
// word of a row it has recorded. A kernel without Lamport headers keeps its headers in the ordinary source regions,
// so handles of both kinds, and Lamport handles of different top-k or token bounds, share a group.
// Whether a source's part (hdrStride bytes, 0 = no area) holds handleMaxTokens rows of this top-k.
__host__ __device__ constexpr bool ll_lsa_cft_lamport_hdr_area_fits(int handleMaxTokens, int numTopk, size_t hdrStride) {
    const int rowBytes = ll_lsa_cft_counted_wire_header_bytes(numTopk);
    return rowBytes > 0 && handleMaxTokens >= 1 && hdrStride > 0 &&
        static_cast<size_t>(handleMaxTokens) <= hdrStride / static_cast<size_t>(rowBytes);
}
// The one decision on Lamport headers for a dispatch call: nullptr when the launch uses them, else why not. Every
// argument is the same on all ranks of the call, so every rank then runs the Lamport compact counted kernel,
// whatever its own token count. Without them each rank chooses its kernel from its own token count.
//   requested:      LlCftDispatchSettings::lamportHdr.
//   explicitBound:  the handle update gave max_num_tokens.
//   compactHandle:  ll_lsa_cft_compact_handle.
//   fullPhases:     SEND and RECV in one launch.
//   recvCtasBound:  ll_lsa_cft_lamport_recv_ctas_bound of the token bound: negative when no grid for it is
//                   resident for certain.
//   hdrAreaFits:    ll_lsa_cft_lamport_hdr_area_fits.
__host__ __device__ constexpr const char* ll_lsa_cft_lamport_off_reason(
    bool requested, bool explicitBound, bool compactHandle, int numExperts, bool fullPhases, int recvCtasBound,
    bool hdrAreaFits) {
    if (!requested) {
        return "NCCL_EP_LL_CFT_LAMPORT_HDR is unset or 0";
    }
    if (!explicitBound) {
        return "the handle update gave no max_num_tokens";
    }
    if (!compactHandle) {
        return "the handle's token bound does not keep every rank on the compact counted kernel";
    }
    if (numExperts > kLlLsaCftLamportMaxExperts) {
        return "more than 65534 experts";
    }
    if (!fullPhases) {
        return "a send_only dispatch";
    }
    if (recvCtasBound < 0) {
        return "the grid for the handle's token bound has more blocks than the device has SMs";
    }
    if (!hdrAreaFits) {
        return "the group's Lamport header area does not hold the handle's token bound";
    }
    return nullptr;
}
// Whether every rank of a group runs the compact counted kernel in every
// dispatch, so that no kernel of the group ever meets a source of the other
// form: a full batch (the capacity, maxTokensPerRank) is within the
// threshold, the compact receive bound and the send-volume bound, and the
// largest compact grid any rank of the group can launch (its token CTAs and
// fill-only CTAs, ll_lsa_cft_token_and_fill_ctas_bound, the count CTA, and
// with a receive floor the receive-only CTAs it can add) is within
// kLlCftSingleFormMaxGrid blocks. A device
// holds one block per SM at least, so a grid of that size is resident on
// every device the kernel runs on and the residency fallback cannot move a
// rank to the general kernel. A rank with fewer tokens sends less; its grid
// can be larger than that of a full batch (the destination split, the
// fill-only CTAs), which the bound covers. Every argument is the same on all
// ranks of the group, so they reach the same answer; a rank's own token
// count must not enter here.
constexpr int kLlCftSingleFormMaxGrid = 129;
// Upper bound of the token CTAs plus the fill-only CTAs of a compact launch
// in a group of this capacity, over every token count t of the rank:
// - Token CTAs: t without a destination split. The split gives a token 4 or 2
//   CTAs up to kLlCftDestSplitMaxTokenCtas token CTAs, so 4t up to a quarter
//   of that many tokens, 2t up to half of it, t beyond.
// - Fill-only CTAs, automatic: one per kLlCftTailFillBytesPerCta of unused ID
//   rows, at most kLlCftTailFillMaxCtas. At the largest compact shape
//   (kLlLsaCftMaxRanks ranks, top-kLlLsaCftCompactMaxTopk) that is two per
//   unused row of the capacity, so with the token CTAs at most
//   4t + 2 (capacity - t) while the split is 4 and 2 * capacity beyond.
// - Fill-only CTAs, forced (requestedTailFillCtas > 0): that many beside any
//   token count below the capacity, so the two maxima add up.
static_assert(static_cast<long long>(kLlLsaCftMaxRanks) * kLlLsaCftCompactMaxTopk * static_cast<long long>(sizeof(int)) <=
                  2LL * kLlCftTailFillBytesPerCta,
              "at most two automatic fill-only CTAs per unused ID row of the capacity");
__host__ __device__ constexpr int ll_lsa_cft_token_and_fill_ctas_bound(
    int maxTokensPerRank, int requestedTailFillCtas) {
    const int splitCtas = 4 * maxTokensPerRank < kLlCftDestSplitMaxTokenCtas
        ? 4 * maxTokensPerRank
        : kLlCftDestSplitMaxTokenCtas;
    const int tokenCtas = maxTokensPerRank > splitCtas ? maxTokensPerRank : splitCtas;
    const int fillCtas = requestedTailFillCtas > 0 && requestedTailFillCtas < kLlCftTailFillMaxCtas
        ? requestedTailFillCtas
        : kLlCftTailFillMaxCtas;
    const int apart = tokenCtas + fillCtas;
    if (requestedTailFillCtas > 0) {
        return apart;
    }
    const int together = 2 * maxTokensPerRank + kLlCftDestSplitMaxTokenCtas / 2;
    return together < apart ? together : apart;
}
// requestedTailFillCtas: LlCftDispatchSettings::tailFillCtas.
__host__ __device__ constexpr bool ll_lsa_cft_always_compact(
    int maxTokensPerRank, int numTopk, int numRanks, int countedMaxTokens, long long messageBytes,
    long long maxBytes, int requestedMinCtas, int requestedTailFillCtas) {
    return maxTokensPerRank >= 1 && maxTokensPerRank <= countedMaxTokens &&
        maxTokensPerRank <= kLlCftCompactRecvMaxTokens &&
        ll_lsa_cft_token_and_fill_ctas_bound(maxTokensPerRank, requestedTailFillCtas) + 1 +
                (requestedMinCtas > 0 ? kLlCftRecvOnlyMaxCtas : 0) <=
            kLlCftSingleFormMaxGrid &&
        ll_lsa_cft_compact_volume_ok(maxTokensPerRank, numTopk, numRanks, messageBytes, maxBytes);
}
// The request for mixed sources of a group. setting is
// LlCftDispatchSettings::mixedSources: 1 on, 0 off, -1 automatic. Automatic
// asks for them unless every rank always runs the compact kernel.
__host__ __device__ constexpr bool ll_lsa_cft_mixed_sources_requested(
    int setting, int maxTokensPerRank, int numTopk, int numRanks, int countedMaxTokens, long long messageBytes,
    long long maxBytes, int requestedMinCtas, int requestedTailFillCtas) {
    return setting > 0 ||
        (setting < 0 && !ll_lsa_cft_always_compact(maxTokensPerRank, numTopk, numRanks, countedMaxTokens,
                                                   messageBytes, maxBytes, requestedMinCtas,
                                                   requestedTailFillCtas));
}
// Receive warp groups of a compact counted launch without receive-only
// CTAs. The token CTAs share the source ranks, one receive lane per rank: a
// CTA has ceil(ranks / token CTAs) groups, at most kLlCftCompactRecvWarps,
// and its warps are split evenly over them. Five, six and seven groups
// therefore leave a CTA of five, six and seven warps.
__host__ __device__ constexpr int ll_lsa_cft_compact_warp_groups(int numRanks, int tokenCtas) {
    const int groups = tokenCtas > 0 ? (numRanks + tokenCtas - 1) / tokenCtas : 1;
    return groups < 1 ? 1 : (groups > kLlCftCompactRecvWarps ? kLlCftCompactRecvWarps : groups);
}
__host__ __device__ constexpr int ll_lsa_cft_compact_warps_per_group(int numWarpGroups) {
    return numWarpGroups > 0 && numWarpGroups <= kLlCftCompactRecvWarps
        ? kLlCftCompactRecvWarps / numWarpGroups
        : 1;
}
// Receive warp groups per receive CTA of a Lamport launch. Without a bound on the receive CTAs (maxRecvCtas 0) as
// ll_lsa_cft_compact_warp_groups; with one, the source ranks are packed so that one slice needs at most maxRecvCtas
// receive CTAs (or one per kLlCftCompactRecvWarps ranks).
__host__ __device__ constexpr int ll_lsa_cft_lamport_warp_groups(int numRanks, int tokenCtas, int maxRecvCtas) {
    return ll_lsa_cft_compact_warp_groups(
        numRanks, maxRecvCtas > 0 && maxRecvCtas < tokenCtas ? maxRecvCtas : tokenCtas);
}
// Launch geometry of one compact counted dispatch call.
struct LlCftCompactLaunch {
    bool compact = false;      // false: not a compact launch
    bool countCta = false;     // the grid has the count CTA
    int destSplit = 1;         // token CTAs per token
    int tokenCtas = 0;         // tokens * destSplit; one control CTA for an empty source
    int recvOnlyCtas = 0;      // receive-only CTAs (ll_lsa_cft_recv_only_ctas)
    int numWarpGroups = 0;     // receive groups per CTA that receives
    int numWarpsPerGroup = 0;
    int numWarps = 0;          // per CTA, every CTA of the grid
    int tailFillCtas = 0;      // fill-only CTAs
    // The grid: count CTA, token CTAs, receive-only CTAs, fill-only CTAs, in that order.
    int numBlocks = 0;
};
// The one place that decides that geometry (call_dispatch launches what it
// returns): count CTA, destination split, token CTAs, receive-only CTAs,
// warp grouping, fill-only CTAs and the grid.
//
// A launch with tokens that runs SEND and RECV has the count CTA unless it
// is switched off; the size of the team and of the CTA do not matter. With
// the count CTA the launch takes the destination split of
// ll_lsa_cft_dest_split and, with a floor, the receive-only CTAs of
// ll_lsa_cft_recv_only_ctas. Without it the launch has neither: one CTA per
// token, counts published by the token CTA elected last.
//   fullPhases:             SEND and RECV in one launch.
//   requestedDestSplit:     see ll_lsa_cft_dest_split.
//   requestedTailFillCtas:  see ll_lsa_cft_tail_fill_ctas.
//   tailFillEligible:       the call has the ID output and the group's fill
//                           request state.
//   requestedMinCtas, smBudget: see ll_lsa_cft_recv_only_ctas.
__host__ __device__ constexpr LlCftCompactLaunch ll_lsa_cft_compact_launch(
    int numTokens, int numTopk, int numRanks, int maxTokensPerRank, bool fullPhases,
    bool countCtaRequested, int requestedDestSplit, int requestedTailFillCtas, bool tailFillEligible,
    int requestedMinCtas, int smBudget) {
    LlCftCompactLaunch launch{};
    if (numTokens < 0 || numTopk <= 0 || numRanks <= 0) {
        return launch;
    }
    launch.compact = true;
    if (numTokens >= 1 && fullPhases && countCtaRequested) {
        launch.countCta = true;
        launch.destSplit = ll_lsa_cft_dest_split(numTokens, numTopk, numRanks, requestedDestSplit);
    }
    launch.tokenCtas = (numTokens > 0 ? numTokens : 1) * launch.destSplit;
    launch.recvOnlyCtas = ll_lsa_cft_recv_only_ctas(
        launch.countCta, launch.tokenCtas, numRanks, requestedMinCtas, smBudget);
    launch.numWarpGroups = launch.recvOnlyCtas > 0
        ? ll_lsa_cft_recv_warp_groups(numRanks, launch.tokenCtas + launch.recvOnlyCtas, kLlCftCompactRecvWarps)
        : ll_lsa_cft_compact_warp_groups(numRanks, launch.tokenCtas);
    launch.numWarpsPerGroup = ll_lsa_cft_compact_warps_per_group(launch.numWarpGroups);
    launch.numWarps = launch.numWarpGroups * launch.numWarpsPerGroup;
    const int controlCtas = launch.countCta ? 1 : 0;
    launch.tailFillCtas = fullPhases && tailFillEligible
        ? ll_lsa_cft_tail_fill_ctas(numRanks, maxTokensPerRank, numTokens, numTopk,
                                    controlCtas + launch.tokenCtas + launch.recvOnlyCtas, requestedTailFillCtas)
        : 0;
    launch.numBlocks = controlCtas + launch.tokenCtas + launch.recvOnlyCtas + launch.tailFillCtas;
    return launch;
}
// What the compact counted kernel needs of its launch, checked by
// launch_ll_dispatch before it builds the kernel: the first rule a launch
// breaks, or nullptr. dynamicSmemBytes is the dynamic shared memory per CTA.
__host__ __device__ constexpr const char* ll_lsa_cft_compact_launch_error(
    const LlCftCompactLaunch& launch, int numTokens, int numRanks, int dynamicSmemBytes, bool fullPhases) {
    if (!launch.compact) {
        return "not a compact counted launch";
    }
    if (launch.destSplit != 1 && launch.destSplit != 2 && launch.destSplit != 4) {
        return "the destination split is not 1, 2 or 4";
    }
    if (launch.destSplit > 1 && !launch.countCta) {
        return "a destination split needs the count CTA";
    }
    if (!ll_lsa_cft_use_compact_counted_geometry(true, numTokens, launch.tokenCtas, launch.destSplit) &&
        !(launch.destSplit == 1 && ll_lsa_cft_use_empty_counted_geometry(true, numTokens, launch.tokenCtas))) {
        return "the token CTAs are not one per token and destination split part";
    }
    // Warps 0 and 1 send; a one-token launch keeps its last warp for the count
    // publication.
    if (launch.numWarpGroups <= 0 || launch.numWarpsPerGroup <= 0 ||
        launch.numWarps != launch.numWarpGroups * launch.numWarpsPerGroup ||
        launch.numWarps < 4 || launch.numWarps > kLlCftCompactRecvWarps) {
        return "the warp groups do not make a CTA of 4 to 8 warps";
    }
    if (launch.countCta && !fullPhases) {
        return "the count CTA needs SEND and RECV in one launch";
    }
    if (launch.countCta && !ll_lsa_cft_use_count_cta(true, numTokens, numRanks, dynamicSmemBytes)) {
        return "the count CTA needs a token and, in shared memory, a counter and a peer pointer per rank";
    }
    if (launch.recvOnlyCtas < 0 || launch.recvOnlyCtas > kLlCftRecvOnlyMaxCtas) {
        return "the receive-only CTAs are out of range";
    }
    if (launch.recvOnlyCtas > 0 && !launch.countCta) {
        return "receive-only CTAs need the count CTA";
    }
    if (launch.recvOnlyCtas > 0 && launch.tokenCtas + launch.recvOnlyCtas > numRanks) {
        return "more CTAs receive than the team has source ranks";
    }
    if (launch.tailFillCtas < 0 || launch.tailFillCtas > kLlCftTailFillMaxCtas ||
        (launch.tailFillCtas > 0 && !fullPhases)) {
        return "the fill-only CTAs are out of range or in a one-phase launch";
    }
    if (launch.numBlocks !=
        (launch.countCta ? 1 : 0) + launch.tokenCtas + launch.recvOnlyCtas + launch.tailFillCtas) {
        return "the grid is not the sum of its count, token, receive-only and fill-only CTAs";
    }
    return nullptr;
}
__host__ __device__ constexpr int ll_lsa_cft_list_bytes(int maxTokensPerRank, int numSms, int numTopk) {
    return (ll_lsa_cft_tokens_per_cta(maxTokensPerRank, numSms) * numTopk +
            ll_lsa_cft_tokens_per_cta(maxTokensPerRank, numSms)) * static_cast<int>(sizeof(int));
}
// Space for one CTA's routing-header batches, used by zero-copy sends.
__host__ __device__ constexpr int ll_lsa_cft_hdr_batch_bytes(int maxTokensPerRank, int numSms, int numTopk, int hdrBytes) {
    return ll_lsa_cft_tokens_per_cta(maxTokensPerRank, numSms) * numTopk * hdrBytes;
}
constexpr int kLlLsaCftMaxTokensPerCta = 512;   // 8 x 64-bit token masks per destination

// Token-mask words per destination for the LSA-CFT kernel: the smallest of
// 1, 2, 4 and 8 64-bit words that covers the tokens of one CTA (64, 128, 256
// and kLlLsaCftMaxTokensPerCta tokens).
__host__ __device__ constexpr int ll_lsa_cft_mask_words(int tokensPerCta) {
    return tokensPerCta <= 64 ? 1 : tokensPerCta <= 128 ? 2 : tokensPerCta <= 256 ? 4 : kLlLsaCftMaxTokensPerCta / 64;
}
// Static shared memory of the general LSA-CFT kernel's per-destination routing
// state (LsaCftSmem: tokMask[ranks][words] plus base/cnt/off[ranks]) as
// instantiated for the JIT rank and mask templates: 160 B at EP8 with one word,
// 608 B at EP8 with eight words, 10240 B / 38912 B at EP512.
__host__ __device__ constexpr int ll_lsa_cft_routing_smem_bytes(int numRanks, int maskWords) {
    return (numRanks * (maskWords * 8 + 3 * 4) + 7) & ~7;
}
// Static shared memory of the LSA-CFT kernel as the driver reports it
// (CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES): the routing state plus the kernel's
// fixed state (the CFT barrier word, the two TMA barriers of the stage ring
// and the last-CTA flag: 40 B with their alignment), padded to the alignment
// of the dynamic array (cft_dyn_smem_ is declared __align__(128)): 256 B at
// EP8 with one mask word, 768 B with eight. The driver requires static plus
// dynamic shared memory to fit the opt-in limit, so the host reserves this
// footprint and the JIT launch cross-checks it against the loaded cubin.
// Revisit kLlLsaCftFixedStaticSmemBytes if the kernel gains static
// __shared__ state.
constexpr int kLlLsaCftDynamicSmemAlign = 128;
constexpr int kLlLsaCftFixedStaticSmemBytes = 40;
__host__ __device__ constexpr int ll_lsa_cft_static_smem_bytes(int numRanks, int maskWords) {
    return (ll_lsa_cft_routing_smem_bytes(numRanks, maskWords) + kLlLsaCftFixedStaticSmemBytes +
            kLlLsaCftDynamicSmemAlign - 1) / kLlLsaCftDynamicSmemAlign * kLlLsaCftDynamicSmemAlign;
}
constexpr int kLlLsaCftCtaShift = 20;           // packed count word: flag << 31 | arrivals << 20 | tokens
constexpr int kLlLsaCftArrivalBits = 11;        // Remote/counted self: 1; uncounted self: 2 * numSms.
__host__ __device__ constexpr unsigned ll_lsa_cft_expected_arrivals(
    bool selfSource, bool countedPayload, int numSms) {
    return selfSource && !countedPayload ? 2u * static_cast<unsigned>(numSms) : 1u;
}

// A one-token counted launch has a 0/1 count for every destination.  Carry the
// destination mask beside selfSlot+1 in the existing 32-bit shared control word
// instead of round-tripping those unit counts through the global rank counter.
// The low 20 bits already match the public counted slot bound; EP<=12 fits the
// remaining bits.
constexpr int kLlCftUnitCountRankLimit = 32 - kLlLsaCftCtaShift;
constexpr unsigned kLlCftUnitCountSlotMask = (1u << kLlLsaCftCtaShift) - 1u;
__host__ __device__ constexpr unsigned ll_lsa_cft_pack_unit_count_control(
    unsigned selfSlotPlusOne, unsigned destinationMask) {
    return (destinationMask << kLlLsaCftCtaShift) |
           (selfSlotPlusOne & kLlCftUnitCountSlotMask);
}
__host__ __device__ constexpr int ll_lsa_cft_unit_count_self_slot(unsigned control) {
    return static_cast<int>(control & kLlCftUnitCountSlotMask) - 1;
}
__host__ __device__ constexpr unsigned ll_lsa_cft_unit_count_destination_mask(unsigned control) {
    return control >> kLlLsaCftCtaShift;
}

// Two token-parity banks of 32 (rank, slot) pairs. Shared by host sizing and
// the device layout; allocated only when CFT is active.
constexpr int kCftDestScratchInts = 2 * 2 * 32;
constexpr int kCftDestScratchBytes = kCftDestScratchInts * static_cast<int>(sizeof(int));
static_assert(kCftDestScratchBytes == 512, "CFT dest scratch is 512 B by layout contract");

// A compact counted CTA owns one token and needs at most top-k destination
// descriptors. Pack its rank and slot into one word: nine rank bits cover the
// 512-rank LSA-CFT admission (kLlLsaCftMaxRanks) and 23 slot bits are well
// above the public 20-bit counted-token limit. The general two-stage path
// retains the parity-banked pair layout above.
constexpr unsigned kLlCftCountedDestRankBits = 9;
constexpr unsigned kLlCftCountedDestRankMask =
    (1u << kLlCftCountedDestRankBits) - 1u;
constexpr unsigned kLlCftCountedDestSlotLimit =
    1u << (32 - kLlCftCountedDestRankBits);
static_assert(kLlCftCountedDestRankMask >= static_cast<unsigned>(kLlLsaCftMaxRanks - 1),
              "packed counted destination covers every admitted LSA-CFT rank");
static_assert(kLlCftCountedDestSlotLimit >= (1u << kLlLsaCftCtaShift),
              "packed counted destination covers the public slot field");
__host__ __device__ constexpr unsigned ll_lsa_cft_pack_counted_dest(
    unsigned rank, unsigned slot) {
    return (slot << kLlCftCountedDestRankBits) | rank;
}
__host__ __device__ constexpr int ll_lsa_cft_counted_dest_rank(unsigned packed) {
    return static_cast<int>(packed & kLlCftCountedDestRankMask);
}
__host__ __device__ constexpr int ll_lsa_cft_counted_dest_slot(unsigned packed) {
    return static_cast<int>(packed >> kLlCftCountedDestRankBits);
}

// LL combine uses dynamic shared memory for independent send and receive
// phases. Keep this host-side accounting next to the launch parameters so it
// can be checked before configuring a JIT kernel.
struct combine_smem_config_t {
    int num_warps_per_group;
    int num_warps;
    int num_recv_groups;
    int dynamic_smem_bytes;
    bool feasible;
};

static_assert(combine_smem::kMaxLsaCombineRanks >= kLlLsaCftMaxRanks,
              "LSA combine active-rank mask covers every admitted LSA-CFT rank");

inline int ll_combine_dynamic_smem_bytes(
    int hidden,
    ncclDataType_t token_dtype,
    ncclEpCombQuant_t quantization_recipe,
    int num_warps,
    bool lsa_layout,
    int* num_recv_groups) {
    const int elem_bytes = token_dtype == ncclFloat32 ? 4 : 2;
    const bool nvfp4 = quantization_recipe == NCCL_EP_COMB_QUANT_NVFP4;
    const int decode_warps = combine_smem::recv_decode_warps(hidden, elem_bytes);
    const int recv_groups = std::min(combine_smem::max_recv_groups(elem_bytes), num_warps / (decode_warps + 1));
    if (num_recv_groups != nullptr) *num_recv_groups = recv_groups;
    return combine_smem::dynamic_smem_bytes(hidden, elem_bytes, num_warps, recv_groups, nvfp4, lsa_layout);
}

// Keep the requested mapping from warp groups to experts, reducing only the
// per-group parallelism. This preserves correctness while trading throughput
// to fit the device's opt-in dynamic shared-memory limit.
//
// lsa_layout selects the LSA kernels' smem layout (see combine_smem::dynamic_smem_bytes).
//
// max_dynamic_smem is taken as the exact usable dynamic-smem budget --
// callers that also need to reserve room for a kernel's static __shared__
// usage must subtract it before calling this.
inline combine_smem_config_t choose_combine_smem_config(
    int hidden,
    ncclDataType_t token_dtype,
    ncclEpCombQuant_t quantization_recipe,
    int num_warp_groups,
    int requested_warps_per_group,
    bool lsa_layout,
    int max_dynamic_smem) {
    combine_smem_config_t result{0, 0, 0, 0, false};
    if (hidden <= 0 || num_warp_groups <= 0 || requested_warps_per_group < 2 || max_dynamic_smem <= 0) return result;

    for (int warps_per_group = requested_warps_per_group; warps_per_group >= 2; --warps_per_group) {
        const int num_warps = num_warp_groups * warps_per_group;
        if (num_warps > 32) continue;
        int num_recv_groups = 0;
        const int smem =
            ll_combine_dynamic_smem_bytes(hidden, token_dtype, quantization_recipe, num_warps, lsa_layout, &num_recv_groups);
        if (num_recv_groups == 0 || smem > max_dynamic_smem) continue;
        return combine_smem_config_t{warps_per_group, num_warps, num_recv_groups, smem, true};
    }
    return result;
}

// Launch shape of the Lamport combine (NCCL_EP_COMBINE_LSA=lamport). The kernel splits its work by CTA, warp and
// thread only (see combineSendChunksLsa and the receive loop), so the shape comes from the combine SM budget, the
// number of ranks and the batch, never from the number of experts.
struct lamport_combine_shape_t {
    int num_ctas;           // grid size: a multiple of num_ranks, so every destination rank owns the same number
    int num_warps;          // warps per CTA
    int ctas_per_sm;        // resident CTAs per SM: the kernel's launch bound
    int dynamic_smem_bytes; // per CTA: the send rings; the receive uses no shared memory
    bool feasible;
};

// Warps an SM holds over all its resident CTAs, and the default cap on those CTAs.
constexpr int kLamportSmWarps = combine_smem::kWarpSize;
constexpr int kLamportMaxCtasPerSm = 4;

// cta_warps: 1..32 forces the warps per CTA, 0 one 32-warp CTA per SM, negative picks them from the batch.
// max_ctas_per_sm: non-positive for kLamportMaxCtasPerSm. The rule is in docs/plc/417-ll-combine-lamport-small-cta.
inline lamport_combine_shape_t lamport_combine_shape(
    int num_sms,
    int num_ranks,
    int num_combined_tokens,
    int hidden,
    ncclDataType_t token_dtype,
    int cta_warps,
    int max_ctas_per_sm,
    int max_dynamic_smem) {
    lamport_combine_shape_t none{0, 0, 0, 0, false};
    if (num_sms <= 0 || num_ranks <= 0 || hidden <= 0 || cta_warps > combine_smem::kWarpSize) {
        return none;
    }
    const int elem_bytes = static_cast<int>(ncclTypeSize(token_dtype));
    const int cta_cap = max_ctas_per_sm > 0 ? max_ctas_per_sm : kLamportMaxCtasPerSm;
    const auto shape_for = [&](int warps) {
        const int smem = combine_smem::send_smem_bytes(hidden, elem_bytes, warps, /*lsa_layout=*/true);
        const int cta_smem = smem + combine_smem::kLsaStaticSmemBytes;
        if (cta_smem > max_dynamic_smem) {
            return none;
        }
        const int ctas_per_sm = std::min({cta_cap, kLamportSmWarps / warps, max_dynamic_smem / cta_smem});
        // The same number of CTAs for every destination rank.
        const int num_ctas = align_down(num_sms * ctas_per_sm, num_ranks);
        if (num_ctas == 0) {
            return none;
        }
        return lamport_combine_shape_t{num_ctas, warps, ceil_div(num_ctas, num_sms), smem, true};
    };
    if (cta_warps > 0) {
        return shape_for(cta_warps);
    }
    if (cta_warps < 0) {
        const int64_t vectors =
            static_cast<int64_t>(num_combined_tokens) * hidden * elem_bytes / static_cast<int64_t>(sizeof(int4));
        for (const int warps : {4, 8}) {
            const lamport_combine_shape_t shape = shape_for(warps);
            if (shape.feasible && static_cast<int64_t>(shape.num_ctas) * warps * combine_smem::kWarpSize >= vectors) {
                return shape;
            }
        }
    }
    // One CTA per SM, as many warps as its send rings fit.
    for (int warps = combine_smem::kWarpSize; warps >= 1; --warps) {
        const lamport_combine_shape_t shape = shape_for(warps);
        if (shape.feasible) {
            return shape;
        }
    }
    return none;
}

// ============================================================================
// Packed kernel parameter structs.
//
// The host adapters pack these structs for the JIT entry points. Dispatch
// implementations take the whole struct; combine and clean entries unpack it.
// Keep their bindings in sync when adding fields.
// ============================================================================

// CFT dispatch parameters, zero-initialized unless collective setup succeeded.
// CFT carries payloads; token counts still use recvCntBuf.
// Cache identity is refreshed by device execution, including CUDA Graph replay.
struct cft_return_rows_state_t {
    uint64_t owner;
    int numTokens;
    int reserved;
};

__host__ __device__ inline bool cft_return_rows_valid(
    const cft_return_rows_state_t* state, uint64_t owner, int numTokens) {
    return state != nullptr && owner != 0 && state->owner == owner && state->numTokens == numTokens;
}

// The receive region, its hardware byte counters, the byte targets and the row cache exist in two parity copies.
// A dispatch uses the copy of its LL epoch bank (epoch & 1), like the count words: the kernel argument addresses
// copy 0, and a kernel resolves the fields marked "per parity" with cftDispatchArgsOfBank once it has read the
// epoch of its operation. Copy 1 of the receive region and its counters lies parityStride bytes behind copy 0; the
// byte targets and the row cache are [2][...] arrays whose copy 1 follows copy 0.
struct cft_dispatch_args_t {
    const uint32_t* peerLeIds;         // device [numRanks]: peer endpoint IDs; 0 is valid, [currRank] is unused
    void*           recvBase;          // per parity: this rank's source header regions (receiver reads here)
    uint64_t        bytesCntrBaseOff;  // byte offset to the byte-counter region within each peer's fabric buf
    // Per parity: endpoint offset of a rank's receive buffer, the same on every rank. Remote puts add it.
    uint64_t        parityOff;
    // Per parity: peer endpoint offset of source header region 0: parityOff, or the Lamport header area of a
    // launch with Lamport headers (ncclEpLlCftBuffers::lamport_hdr_off). recvBase is the same place locally.
    uint64_t        hdrRegionOff;
    size_t          srcRankRegionBytes; // bytes per srcRank slot group in the data region
                                        // (tokensPerRank * worst-case slot stride); the per-source stride of
                                        // the Lamport header area in a launch with Lamport headers
    uint64_t*       recvByteCounters;   // per parity: this rank's byte counter array [numRanks * (256/8)]
    uint64_t*       cumulByteExpect;    // per parity: device [2][numRanks*numLocalExperts] cumulative expected bytes
    uint64_t        outputOffset;       // peer endpoint offset of zero-copy output row zero
    uint64_t        scaleOutputOffset;  // peer endpoint offset of zero-copy scale row zero
    int             countedPayload;      // LSA-CFT: 1 = this rank's payload puts are counted in this dispatch
    int             recvLanesPerRank;    // LSA-CFT receive lanes per source rank; <= numLocalExperts
    int             mixedSources;        // LSA-CFT: 1 = a peer may run the other (compact counted / general) kernel
    // Compact counted launch geometry (ll_lsa_cft_compact_launch), 0 / 1 / 0 / 0 for the general kernel.
    int             countCta;            // 1 = the launch has the count CTA
    int             destSplit;           // token CTAs per token, 1 without count CTA
    int             recvOnlyCtas;        // receive-only CTAs behind the token CTAs (ll_lsa_cft_recv_only_ctas)
    int             tailFillCtas;        // fill-only CTAs of the grid
    uint64_t* unusedTopkRowsFill; // group-owned [numRanks][kCftUnusedTopkRowsFillWords]; tail-fill requests (ll/ll_cft_common.cuh)
    int* expectedReturnRows;                  // per parity: row cache [2][numRanks], null without one
    cft_return_rows_state_t* returnRowsState; // row cache identity of both copies [2], null without one
    uint64_t parityStride;                    // bytes from copy 0 to copy 1 of the receive buffer
    uint64_t returnRowsOwner;
    int             lamportHdr;          // compact counted: this launch runs with Lamport headers (ll_lsa_cft_lamport_off_reason)
    int             recvSlices;          // Lamport: receive CTAs per source, each polling an interleaved slice of its rows (ll_lsa_cft_recv_slices)
};

// The arguments of a dispatch that runs in `bank` (0 or 1): every per-parity field addresses that copy. The caller
// has read the LL epoch of its operation; numRanks and numLocalExperts are those of the kernel. Without a row
// cache its pointer stays null. returnRowsState is not resolved: the kernel entry indexes it by bank.
__host__ __device__ inline cft_dispatch_args_t cftDispatchArgsOfBank(
    const cft_dispatch_args_t& args, size_t bank, int numRanks, int numLocalExperts) {
    cft_dispatch_args_t cft = args;
    const uint64_t parityBytes = static_cast<uint64_t>(bank) * args.parityStride;
    cft.recvBase = static_cast<uint8_t*>(args.recvBase) + parityBytes;
    cft.parityOff = args.parityOff + parityBytes;
    cft.hdrRegionOff = args.hdrRegionOff + parityBytes;
    cft.recvByteCounters =
        reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(args.recvByteCounters) + parityBytes);
    // The byte targets are null in a kernel without CFT: no offset is applied to a null pointer.
    cft.cumulByteExpect = args.cumulByteExpect == nullptr
        ? nullptr
        : args.cumulByteExpect + bank * static_cast<size_t>(numRanks) * numLocalExperts;
    if (args.expectedReturnRows != nullptr) {
        cft.expectedReturnRows = args.expectedReturnRows + bank * static_cast<size_t>(numRanks);
    }
    return cft;
}

// Shared buffer layout is independent of each rank's physical launch geometry.
struct HierDispatchResources {
    unsigned signalBase = 0;
    ncclWindow_t window{};
    uint8_t* buffer = nullptr;
    size_t controlBankStride = 0;
    size_t relayOffset = 0;
    size_t finalOffset = 0;
    size_t readyOffset = 0;
    size_t doneOffset = 0;
    size_t arrivalsOffset = 0;
    size_t flatCompletionOffset = 0;
    size_t slotBytes = 0;
    int headerBytes = 0;
    int numLogicalCtas = 0;
};

template <typename WeightT>
struct dispatch_kernel_args_t {
    HierDispatchResources hier;
    // INPUT
    const void* inData;
    const void* inScalesBuf;      // non-null for QUANT_FWD; runtime-typed storage
    const void* inTopkIdx;        // cast to const TopkIdxT* by dispatch_kernel_impl
    const WeightT* inTopkWeights;
    int* rankMask;
    int* asyncErrorFlag;
    // OUTPUT
    void* outDataBuf;
    void* outScalesBuf;
    int* outSrcInfo;
    // Sender-side (dstRank, slotIdx) info for combine_kernel_impl_1sided_lsa, written
    // ADDITIONALLY to outSrcInfo above (see kRecordDstInfo in ll/ll_dispatch_lsa.cuh).
    int* outDstInfo;
    // Handle-owned want-1-sided output for NCCL_EP_COMBINE_LSA auto mode -- dispatch itself compares
    // every active peer's published count against combineLsaThreshold below and publishes the
    // combined 0/1 answer (see computeAndPublishWant1SidedLsa in ll/ll_dispatch_lsa.cuh); same gate
    // as outDstInfo above.
    int* outWant1Sided;
    int* outRecvRankCounter;
    int64_t* outLayout;
    int* outCnt;
    WeightT* outRecvTopkWeights;
    int32_t* outRecvTopkIdx;
    // Every CFT receive clears non-live ID rows through handleMaxTokens;
    // caller-owned storage is never trusted based only on pointer reuse.
    // INTERMEDIATE
    void* rdmaBuf;
    size_t sendOff;
    size_t recvOff;
    size_t recvCntOff;
    // Per-peer "total tokens I'm dispatching this round" publish region (see
    // LowLatencyBuffer::dispatch_rdma_total_token_buffer_offset's doc comment): buffer-relative
    // offset, banked by epoch parity using signalSlotStride below (shared by every signaling kind
    // -- see its doc comment in common.hpp). Only read/written under the same kRecordDstInfo gate
    // as outDstInfo.
    size_t totalTokenOff;
    int* rankSentCnt;
    int* rankArrivedCnt;
    int* rankDone;
    int* recvStats;
    int64_t* waitStats;
    LowLatencyEpochState* epochState;
    size_t payloadSlotStride;
    size_t signalSlotStride;
    // CONFIG
    int numTokens;
    // Derived from validated inputs->scales->sizes[1].
    int scalesPerToken;
    // QUANT_FWD forwarded scale bytes per token (scalesPerToken * scale element size); 0 otherwise.
    int scaleBytesPerToken;
    int groupTokenCapacity; // per-source-rank capacity for transport addressing
    int handleMaxTokens;    // per-source-rank pitch for caller output and receive records
    int numExperts;
    int currRank;
    int numRanks;
    // AFD attention-rank count. Non-zero calls always use the universal LL kernel.
    int numAttnRanks;
    int numWarpGroups;
    int numWarpsPerGroup;
    bool roundScale;
    // NCCL_EP_COMBINE_LSA_1SIDED_THRESH; only read when outWant1Sided above is non-null. See
    // computeAndPublishWant1SidedLsa in ll/ll_dispatch_lsa.cuh.
    int combineLsaThreshold;
    // recv_topk_idx numbering (LOCAL/GLOBAL); resolved on the host (never AUTO).
    ncclEpExpertIdKind_t recvTopkIdxKind;
    int phases;
    ncclDevComm* devComm;
    const ncclWindow_t* windows;
    unsigned signalsBase;
    uint64_t timeoutCycles;
    // Non-null windows enable peer payload writes.
    ncclWindow_t recvDataWindow;
    size_t recvDataOffset;
    ncclWindow_t rcvScalesWin;
    size_t rcvScalesOffs;
    // LL CFT (counted fabric transport) parameters; see cft_dispatch_args_t.
    cft_dispatch_args_t cft;
    // Flat and compact rank-major outputs only (see LlFlatPlacement). flatState: placement words, see
    // DispatchFlatOutput in ll/ll_dispatch_recv.cuh. outRecvTotal: optional recv_total_counter, int32 or
    // (outRecvTotalIs64) int64.
    int* flatState;
    void* outRecvTotal;
    bool outRecvTotalIs64;
    int* outRecvRankOffsets; // optional src_rank_offsets: first row of each source rank's block
};

// The inbox, its hardware byte counters and the byte targets exist in two parity copies. A combine uses the copy
// of its LL epoch bank (epoch & 1): the kernel argument addresses copy 0, and the kernel resolves recvBase,
// parityOff and cumulByteExpect with cftCombineArgsOfBank once it has read the epoch of its operation.
struct cft_combine_args_t {
    const uint32_t* peerLeIds;
    void* recvBase;               // per parity: this rank's receive buffer
    uint64_t parityOff;           // per parity: endpoint offset of a rank's receive buffer
    uint64_t dataBaseOff;
    uint64_t bytesCntrBaseOff;    // the byte counters of a copy start this far behind its recvBase and parityOff
    uint64_t parityStride;        // bytes from copy 0 to copy 1 of the receive buffer
    uint64_t* cumulByteExpect;    // per parity: device [2][numRanks] cumulative expected bytes
    // Row cache of dispatch, both copies: [2][numRanks] row counts and [2] identities. A combine reads the copy
    // its handle owns, whichever bank that dispatch ran in.
    const int* expectedReturnRows;
    const cft_return_rows_state_t* returnRowsState;
    uint64_t returnRowsOwner;
    // Absolute group-global completion state; recvBase above is parity-relative.
    uint64_t completionMarkerOff;
    uint64_t completionCounterOff;
    const uint64_t* completionCounters;
    uint64_t* completionEpoch;
};

// The arguments of a combine that runs in `bank` (0 or 1). The row cache is not resolved: see above.
__host__ __device__ inline cft_combine_args_t cftCombineArgsOfBank(
    const cft_combine_args_t& args, size_t bank, int numRanks) {
    cft_combine_args_t cft = args;
    const uint64_t parityBytes = static_cast<uint64_t>(bank) * args.parityStride;
    cft.recvBase = static_cast<uint8_t*>(args.recvBase) + parityBytes;
    cft.parityOff = args.parityOff + parityBytes;
    cft.cumulByteExpect = args.cumulByteExpect == nullptr
        ? nullptr
        : args.cumulByteExpect + bank * static_cast<size_t>(numRanks);
    return cft;
}

template <typename WeightT>
struct combine_kernel_args_t {
    // INPUT
    const void* inData;
    const float* inGlobalScales;
    const int* srcInfo;
    // Sender-side (dstRank, slotIdx) info read by combine_kernel_impl_1sided_lsa; non-null
    // only when that kernel is selected (see ncclEpCombine's combine_1sided gating).
    const int* dstInfo;
    // inData's own window registration + base offset, resolved by ncclEpCombine for the
    // 1-sided pull path (combine_kernel_impl_1sided_lsa reads other ranks' inData directly
    // via ncclGetPeerPointer(inDataWindow, ...)). ncclWindow_t{} when unused (2-sided path).
    ncclWindow_t inDataWindow;
    size_t inDataWindowOffset;
    const int64_t* layoutRange;
    const void* inTopkIdx;        // cast to const TopkIdxT* by the JIT entry
    const WeightT* topkWeights;
    int* rankMask;
    int* asyncErrorFlag;
    // OUTPUT
    void* outData;
    // INTERMEDIATE
    void* rdmaBuf;
    size_t sendOff;
    size_t recvOff;
    size_t recvFlagOff;
    // k2SidedLamportLsa only: the sentinel-poisoned landing region, two segments
    // (LamportRegion::recv_offset, segment_stride), the per-peer round words
    // (LamportRegion::round_offset) and the double-buffering counter that selects the segment. The Lamport combine uses
    // `lamport` (the region's offsets and the round counter) instead of the LL epoch: it neither reads nor advances the
    // epoch, only epochState->send_in_flight.
    LamportView lamport;
    // combine_kernel_impl_1sided_lsa's read-done signaling region (see
    // LowLatencyBuffer::combine_rdma_read_done_buffer_offset's doc comment); banked using
    // signalSlotStride below, shared by every signaling kind (see its doc comment in common.hpp).
    // Unused by the 2-sided kernel.
    size_t readDoneOffBase;
    // NCCL_EP_COMBINE_SYNC_COUNT-element array of grid-wide election counters; see ctaSync's doc
    // comment in ll_combine_lsa.cuh.
    int* combineSync;
    // NCCL_EP_COMBINE_LSA auto mode's want-1-sided input: dispatch has already compared every
    // active peer's count against combineLsaThreshold and published the combined 0/1 answer (see
    // dispatch_kernel_args_t::outWant1Sided / computeAndPublishWant1SidedLsa). A plain read -- no
    // reset needed, dispatch overwrites it fresh each round.
    int* want1SidedBuf;
    // Ints of one bank's signal + read-done span. Only the CFT combine's read completion clears the banks.
    int signalResetInts;
    int64_t* waitStats;
    LowLatencyEpochState* epochState;
    size_t payloadSlotStride;
    size_t signalSlotStride;
    // CONFIG
    int numCombinedTokens;
    int hidden;
    int handleMaxTokens; // per-source-rank pitch for caller input and receive records
    int numExperts;
    int currRank;
    int numRanks;
    // AFD attention-rank count. Non-zero calls always use the universal LL kernel.
    int numAttnRanks;
    int numWarpGroups;
    int numWarpsPerGroup;
    int phases;
    bool zeroCopy;
    ncclDevComm* devComm;
    const ncclWindow_t* windows;
    unsigned signalsBase;
    uint64_t timeoutCycles;
    cft_combine_args_t cft;
};

struct clean_low_latency_buffer_kernel_args_t {
    int* clean_0;
    int num_clean_int_0;
    int* clean_1;
    int num_clean_int_1;
    int* rankMask;
    int* syncBuffer;
    ncclWindow_t* syncWindow;
    ncclDevComm* devComm;
    unsigned barrierSignalBase;
    uint64_t timeoutCycles;
    // Lamport combine's region, re-created in the zero step (null and zero when the group has none).
    LamportReset lamport;
};

struct comm_barrier_kernel_args_t {
    ncclDevComm* devComm;
    bool useGin;
    uint64_t timeoutCycles;
    int* timedOut; // Host-mapped
};

// ============================================================================
// Public host-side parameter structs.
//
// Callers fill in a *Params struct once and pass it to call_dispatch /
// call_combine / call_clean_low_latency_buffer along with the few flags that
// vary per call (template-affecting bools, phases, stream). Grouping the many
// arguments into a struct keeps the call sites readable and lets fields default.
// ============================================================================

// Test/diagnostic record of the LSA-CFT dispatch kernel a launch resolved to.
struct LlCftDispatchLaunch {
    int compact = -1;      // 1 compact counted kernel, 0 general kernel, -1 no LSA-CFT launch
    int tailFillCtas = 0;  // fill-only CTAs appended to the grid
    int mixedSources = 0;  // built to receive from sources of either kernel
    int numBlocks = 0;     // launched grid: count CTA, token CTAs, receive-only CTAs and fill-only CTAs
    int countCta = 0;      // 1: the grid starts with the count CTA
    int destSplit = 1;     // token CTAs per token
    // 1: the call chose the compact kernel, its grid was larger than the device holds at once,
    // and the general kernel was launched instead (the fields above describe that launch).
    int compactNotResident = 0;
    int recvOnlyCtas = 0;  // receive-only CTAs behind the token CTAs
    int lamportHdr = 0;    // 1: the launch has Lamport headers
};

template <typename WeightT>
struct DispatchParams {
    HierDispatchResources hier;
    bool roundRobinReceiveSupported = false; // Host-only topology/context capability, not a device argument.
    bool* resolvedCftOut = nullptr;
    int maxDynamicSmem = 0; // Cached device capacity; also honors the test override.
    // User inputs
    const void* inData;
    const void* inScalesBuf = nullptr;     // non-null for QUANT_FWD; runtime-typed storage
    const void* inTopkIdx;                  // int32_t* or int64_t*; see topkIdxIsInt64
    bool topkIdxIsInt64 = true;             // selects the TopkIdxT kernel specialization
    // Derived from inputs->scales->sizes[1] by ncclEpDispatch.
    int scalesPerToken = 0;
    int scaleBytesPerToken = 0;            // scalesPerToken * sizeof(scale element); QUANT_FWD only
    ncclDataType_t scaleDtype;              // QUANT_FWD tensor dtype; selects ScaleT in JIT
    const WeightT* inTopkWeights;

    // User / pre-allocated output buffers
    void* outDataBuf;
    void* outScalesBuf;
    int* outSrcInfo;
    int* outDstInfo = nullptr; // non-null only when 1-sided combine could be selected
    int* outWant1Sided = nullptr; // non-null only when 1-sided combine could be selected
    int* outRecvRankCounter;       // rank-major only; nullptr otherwise
    void* outRecvTotal = nullptr;  // flat and compact rank-major outputs only; see dispatch_kernel_args_t
    bool outRecvTotalIs64 = false;
    int* outRecvRankOffsets = nullptr; // see dispatch_kernel_args_t
    int64_t* outLayout;
    int* outCnt;
    WeightT* outRecvTopkWeights;     // rank-major only; nullptr otherwise
    int32_t* outRecvTopkIdx;       // rank-major only; nullptr otherwise

    // Intermediate RDMA buffers + window-relative offsets
    void* rdmaBuf;
    size_t sendOff;
    size_t recvOff;
    size_t recvCntOff;
    size_t totalTokenOff = 0;      // see dispatch_kernel_args_t::totalTokenOff
    int* recvStats;
    int64_t* waitStats;

    LowLatencyEpochState* epochState = nullptr;
    size_t payloadSlotStride = 0;
    size_t signalSlotStride = 0;

    // Sizes / identifiers
    int numTokens;
    int hidden;
    int maxTokensPerRank;
    int recvTokensPerRank; // caller-visible pitch, in token rows per source rank
    // The handle update gave recvTokensPerRank as max_num_tokens: the caller passes the same bound on every rank.
    bool tokenBoundExplicit = false;
    int numTopk;
    int numExperts;
    int currRank;
    int numRanks;
    int numAttnRanks = 0;
    ncclEpLayout_t layout;

    // GIN / NCCL device context
    ncclDevComm* devComm;
    const ncclWindow_t* windows;
    unsigned signalsBase;

    // Runtime workspace + error tracking. Each pointer is a dedicated,
    // non-overlapping region computed once at group-creation time
    int* rankSentCnt;
    int* rankArrivedCnt;
    int* rankDone;
    int* flatState = nullptr;        // see dispatch_kernel_args_t
    int numDeviceSms;
    unsigned int deviceSm = 0;       // Host-only mask-specialization eligibility.
    unsigned int deviceSmCount = 0;  // Physical SM count, distinct from the requested budget.
    int* rankMask = nullptr;
    int* asyncErrorFlag = nullptr;
    uint64_t timeoutCycles = NUM_TIMEOUT_CYCLES;

    // Per-call behavior toggles that do not affect the quantization recipe.
    bool roundScale = false;
    bool nvlinkOnly = false;
    // recv_topk_idx numbering; the host wrapper resolves AUTO -> LOCAL before
    // launch, so the kernel only ever sees LOCAL or GLOBAL.
    ncclEpExpertIdKind_t recvTopkIdxKind = NCCL_EP_EXPERT_ID_LOCAL;
    int phases = 0;

    // Zero-copy dispatch output (rank-major + nvlinkOnly). Each supplied
    // token or QUANT_FWD scale window is written directly to its peer output.
    ncclWindow_t recvDataWindow = ncclWindow_t{};
    size_t recvDataOffset = 0;
    ncclWindow_t rcvScalesWin = ncclWindow_t{};
    size_t rcvScalesOffs = 0;

    // Actual token wire dtype. Selects the kTokenDtype kernel specialization;
    // FP16 and BF16 share the same two-byte copy specialization.
    ncclDataType_t tokenDtype = ncclBfloat16;

    // Selects which LSA-eligible LL dispatch kernel family gets JIT-compiled (NCCL_EP_DISPATCH_LSA
    // env var; see NcclEpDispatchLsaMode's doc comment above). A build-time/JIT-variant selector,
    // not data threaded into dispatch_kernel_args_t. When kTma is (effectively) selected, the TMA
    // variant's stage ring (see ll/ll_ep_smem.cuh's dispatch_tma_smem namespace) is sized from
    // maxDynamicSmem above.
    NcclEpDispatchLsaMode lsaMode = NcclEpDispatchLsaMode::kTma;
    // Flat or compact rank-major handle: the placement to compile in; `layout` stays rank-major.
    LlFlatPlacement flatPlacement = LlFlatPlacement::kNone;
    bool flatKernelDefault = false; // The launched kernel picks prefix or atomic: see ll_dispatch_flat_placement
    int* flatPlacementOut = nullptr; // Host-only test output: the placement the launch compiled in
    // JIT specialization only; does not change launch geometry or shared memory.
    int tmaQuantWarps = dispatch_tma_smem::kMinQuantWarps;

    // True whenever 1-sided combine could be selected for this call
    bool recordDstInfo = false;
    // NCCL_EP_COMBINE_LSA_1SIDED_THRESH; only read when recordDstInfo above is true. See
    // dispatch_kernel_args_t::combineLsaThreshold.
    int combineLsaThreshold = 0;
    // INPUT/OUTPUT: the caller seeds *dstInfoDisqualifiedOut with its own already-known
    // disqualifying reasons (true if it never wants 1-sided enabled this call, regardless of
    // dispatch's kernel selection), and call_dispatch ORs in whether THIS call's actual kernel
    // selection ALSO disqualifies 1-sided combine (see launch_ll_dispatch's dstInfoDisqualifiedOut
    // doc comment) -- the single source of truth ncclEpHandle::ll.dispatch_1sided_disqualified
    // must be set from, instead of re-deriving it from lsaMode alone.
    bool* dstInfoDisqualifiedOut = nullptr;
    int* selectedAlgoOut = nullptr; // Host-only test/diagnostic output: the selected jit::LlDispatchAlgo

    // Populated after CFT setup succeeds on every rank. Copy 0 of everything that exists per parity (see
    // cft_dispatch_args_t); the kernel selects the copy.
    const uint32_t* cftPeerLeIds = nullptr;
    void*           cftRecvBase = nullptr;
    uint64_t        cftBytesCntrBaseOff = 0;
    uint64_t        cftParityOff = 0;
    uint64_t        cftParityStride = 0;
    size_t          cftSrcRankRegionBytes = 0;
    uint64_t*       cftRecvByteCounters = nullptr;
    uint64_t*       cftCumulByteExpect = nullptr;
    bool            cftZeroCopy = false; // selects the JIT specialization after collective output binding
    uint64_t        cftOutputOffset = 0;
    uint64_t        cftScaleOutputOffset = 0;
    uint64_t* cftUnusedTopkRowsFill = nullptr;
    // The group's LSA-CFT dispatch settings (NCCL_EP_LL_CFT_*).
    LlCftDispatchSettings cftSettings;
    // The dispatch SM budget when the caller set one (dispatch_num_sms or max_num_sms of the group
    // configuration, NCCL_EP_DISPATCH_SMS or NCCL_EP_COMM_SMS), 0 when it is the default. Bounds the
    // receive-only CTA floor (ll_lsa_cft_recv_only_ctas).
    int explicitDispatchSms = 0;
    // Optional: receives the LSA-CFT kernel this call launches.
    LlCftDispatchLaunch* cftLaunchOut = nullptr;
    // NCCL_EP_LL_PDL: the LSA-CFT kernels launch as programmatic dependents.
    bool pdl = false;
    // The group's Lamport header area (ncclEpLlCftBuffers::lamport_hdr_off, lamport_hdr_stride): its offset in a
    // parity of the receive buffer and the bytes per source rank. A stride of 0: the group has none.
    uint64_t cftLamportHdrOff = 0;
    size_t cftLamportHdrStride = 0;
    // Host-only diagnostic (NCCL_EP_DEBUG): say once that the compact counted kernel is selectable, and the
    // decision on Lamport headers.
    bool debug = false;
    int* cftExpectedReturnRows = nullptr;
    cft_return_rows_state_t* cftReturnRowsState = nullptr;
    uint64_t cftReturnRowsOwner = 0;
};

template <typename WeightT>
struct CombineParams {
    // User inputs
    const void* inData;
    const float* inGlobalScales = nullptr;
    const int* srcInfo;
    const int* dstInfo = nullptr;      // 1-sided only; see combine_kernel_args_t
    ncclWindow_t inDataWindow = ncclWindow_t{};
    size_t inDataWindowOffset = 0;
    const int64_t* layoutRange;
    const void* inTopkIdx;        // int32_t* or int64_t*; see topkIdxIsInt64
    bool topkIdxIsInt64 = true;   // selects the TopkIdxT kernel specialization
    const WeightT* topkWeights;

    // User output
    void* outData;

    // Intermediate RDMA buffers + window-relative offsets
    void* rdmaBuf;
    size_t sendOff;
    size_t recvOff;
    size_t recvFlagOff;
    LamportView lamport;           // k2SidedLamportLsa only; see combine_kernel_args_t
    int lamportCtaWarps = -1;      // k2SidedLamportLsa: see lamport_combine_shape's cta_warps
    int lamportCtasPerSm = 0;      // k2SidedLamportLsa: see lamport_combine_shape's max_ctas_per_sm
    size_t readDoneOffBase = 0;    // 1-sided only; see combine_kernel_args_t
    int signalResetInts = 0;       // see combine_kernel_args_t
    int64_t* waitStats;

    LowLatencyEpochState* epochState = nullptr;
    size_t payloadSlotStride = 0;
    size_t signalSlotStride = 0;

    // Sizes / identifiers
    int numCombinedTokens;
    int hidden;
    int maxTokensPerRank;
    int numTopk;
    int numExperts;
    int currRank;
    int numRanks;
    int numAttnRanks = 0;
    // Elasticity mode: selects the LSA combine kernels' kElastic specialization (see kMaxLsaCombineRanks).
    bool elastic = false;
    ncclEpLayout_t layout;

    // GIN / NCCL device context
    ncclDevComm* devComm;
    const ncclWindow_t* windows;
    unsigned signalsBase;

    // Runtime workspace + error tracking. Each pointer is a dedicated,
    // non-overlapping region computed once at group-creation time.
    int* combineSync; // NCCL_EP_COMBINE_SYNC_COUNT ints; see combine_kernel_args_t
    int* want1SidedBuf = nullptr; // auto mode only; see combine_kernel_args_t
    int numDeviceSms;
    unsigned int deviceSm;
    int maxDynamicSmem;
    int* resolvedWarpsPerGroup = nullptr; // Host-only test/diagnostic output
    int* resolvedKernelOut = nullptr;     // Host-only test/diagnostic output: the resolved LlCombineKernel
    bool logFallback = false;             // Host-only diagnostic (NCCL_EP_DEBUG): say once when an enforced kernel falls back
    int* rankMask = nullptr;
    int* asyncErrorFlag = nullptr;
    uint64_t timeoutCycles = NUM_TIMEOUT_CYCLES;

    // CFT availability gates only explicitly requested CFT combine kernels.
    bool cftEnabled = false;
    // Keep forced-general CFT dispatch paired with its consumer-clearing combine.
    NcclEpDispatchLsaMode lsaMode = NcclEpDispatchLsaMode::kTma;
    // LlCftDispatchSettings::lsa of the group (NCCL_EP_LL_CFT_LSA).
    bool cftLsa = true;
    // NCCL_EP_LL_PDL: the Lamport kernel launches as a programmatic dependent.
    bool pdl = false;
    cft_combine_args_t cft{};
    size_t maxTokenBytes = 0; // Must be set to the group's row-byte bound.
    // cft_auto: the voted group threshold; a step bound (maxTokensPerRank) above it selects rank-ready.
    int cftReadyThreshold = kLlCftAutoReadyThresholdDefault;

    // Per-call behavior toggles that select the JIT kernel specialization.
    bool useLogFmt = false;
    bool zeroCopy = false;
    int phases = 0;

    // Token wire dtype (unquantized payload width). Combine decodes + reduces,
    // so BF16/FP16/FP32 are three distinct kernel specializations (FP32 also
    // halves kMaxNumGroups to stay within the dynamic-SMEM cap).
    ncclDataType_t tokenDtype = ncclBfloat16;
    ncclEpCombQuant_t quantizationRecipe = NCCL_EP_COMB_QUANT_NONE;

    // True when every destination is NVLink-reachable (the whole world fits in
    // one LSA team). One of the inputs call_combine passes to ll_combine_lsa_eligible;
    // ignored by the general (kDefault) JIT path.
    bool nvlinkOnly = false;

    // NCCL_EP_COMBINE_LSA request for this call, as a kernel (see LlCombineKernel's doc comment
    // above) -- kNone unless "2sided"/"1sided"/"universal" was set.
    LlCombineKernel enforced = LlCombineKernel::kNone;

    // The two extra inputs call_combine needs, beyond the fields above, to compute 1-sided
    // eligibility itself (see ll_combine_lsa_eligible/ll_combine_select_kernel's doc comments).
    bool groupZeroCopyOn = false;
    bool dispatch1SidedDisqualified = false;
    // Flat or compact rank-major handle: an enforced 1-sided combine that would run is refused with its own message.
    bool llFlat = false;
};

struct CleanLowLatencyBufferParams {
    unsigned int deviceSm;
    int* clean_0;
    int num_clean_int_0;
    int* clean_1;
    int num_clean_int_1;
    int* rankMask;
    int* syncBuffer;
    ncclWindow_t* syncWindow;
    ncclDevComm* devComm;
    unsigned barrierSignalBase;
    uint64_t timeoutCycles = NUM_TIMEOUT_CYCLES;
    LamportReset lamport;           // see clean_low_latency_buffer_kernel_args_t
};

// ============================================================================
// Host-side wrappers.
//
// Each wrapper resolves all runtime template parameters (hidden, layout,
// nvlinkOnly and useLogFmt) and dispatches to a per-variant
// JIT-compiled kernel.
// ============================================================================

template <typename WeightT>
ncclResult_t call_dispatch(
    const DispatchParams<WeightT>& params,
    ncclEpDispQuant_t recipe,
    cudaStream_t stream,
    bool nucs);

template <typename WeightT>
ncclResult_t call_combine(const CombineParams<WeightT>& params, cudaStream_t stream, bool nucs);

ncclResult_t preload_clean_low_latency_buffer(unsigned int device_sm, bool nucs);

ncclResult_t call_clean_low_latency_buffer(
    const CleanLowLatencyBufferParams& params,
    cudaStream_t stream = 0,
    bool nucs = false);

ncclResult_t call_comm_barrier(const comm_barrier_kernel_args_t& args, cudaStream_t stream);

} // namespace ll
} // namespace nccl_ep
