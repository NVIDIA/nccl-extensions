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
#include <cstdint>

// ============================================================================
// Configuration constants
// ============================================================================

#define NUM_MAX_RDMA_PEERS 20
#define NUM_WORKSPACE_BYTES (32 * 1024 * 1024)
#define NUM_MAX_LOCAL_EXPERTS 1024
#define NUM_BUFFER_ALIGNMENT_BYTES 128
#define MAX_HIDDEN_DIM 16384
#define MAX_NUM_TOPK 32
// Sentinel for empty/padding slots in the uint16 topk routing map (pull dispatch).
static constexpr uint16_t kTopkIdxInvalid = 0xFFFFu;
static constexpr int kPullMaxLsaRanks = 128;
#define MAX_NCCL_GIN_CTX_PER_COMM 4
// Universal LL keys GIN contexts on the local expert (e % MAX_LL_GIN_CTX_PER_COMM) and requests
// this many under NCCL_EP_AUTO without hierarchy. Hierarchical LL keeps MAX_NCCL_GIN_CTX_PER_COMM.
#define MAX_LL_GIN_CTX_PER_COMM 8
#define NUM_WAIT_NANOSECONDS 500
#define MAX_SUPPORTED_TOKENS_PER_RANK 8192  // Must match kernel template in ht_ep_adapter.cu
#define FINISHED_SUM_TAG (MAX_SUPPORTED_TOKENS_PER_RANK * 2)
// Two dedicated grid-wide election counters for combine_kernel_impl_1sided_lsa (see ctaSync's
// doc comment in ll/ll_combine_lsa.cuh) -- never shared, since they're not separated by a
// grid-wide barrier.
#define NCCL_EP_COMBINE_SYNC_COUNT 2

// Timeout for GPU-side wait loops. When exceeded, the peer is masked (if active-mask
// is enabled) or the kernel traps. Setting this too low risks false positives: a rank
// that is merely slow may be marked as failed. Asymmetric timeouts across ranks can
// produce inconsistent masks (rank A masks rank B, but rank B does not mask rank A).
// Mask consistency is a framework-level concern -- the application should query the
// mask after detecting an error and reconcile as needed (e.g., via EPLB rebalance).
#ifndef ENABLE_FAST_DEBUG
#define NUM_CPU_TIMEOUT_SECS 100
#define NUM_TIMEOUT_CYCLES 200000000000ull // 200G cycles ~= 100s
#else
#define NUM_CPU_TIMEOUT_SECS 10
#define NUM_TIMEOUT_CYCLES 20000000000ull // 20G cycles ~= 10s
#endif

#define LOW_LATENCY_SEND_PHASE 1
#define LOW_LATENCY_RECV_PHASE 2

// NCCL GIN Configuration

// Make CLion CUDA indexing work
#ifdef __CLION_IDE__
#define __CUDA_ARCH__ 900 // NOLINT(*-reserved-identifier)
#define __CUDACC_RDC__ // NOLINT(*-reserved-identifier)
#endif

// Remove Torch restrictions
#ifdef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#endif
#ifdef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_OPERATORS__
#endif
#ifdef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_HALF2_OPERATORS__
#endif
#ifdef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#endif
#ifdef __CUDA_NO_BFLOAT162_OPERATORS__
#undef __CUDA_NO_BFLOAT162_OPERATORS__
#endif

// ============================================================================
// Standard includes
// ============================================================================
#include <cassert>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <cuda_bf16.h>
#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define NCCL_EP_HAS_CUDA_FP4_TYPES 1
#endif
#endif
#ifndef NCCL_EP_HAS_CUDA_FP4_TYPES
#define NCCL_EP_HAS_CUDA_FP4_TYPES 0
#endif
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "nccl.h"
#include "nccl_device.h"
#include "device/macros.cuh"
#include "ep_enums.h"
#include "cuda_fp_features.h"

// Library-side NCCLCHECK: for ncclResult_t-returning functions. The
// app/exit-on-error flavor used by ep_bench/ep_test is defined locally in
// those TUs (they exit rather than return).
#ifndef NCCLCHECK
#define NCCLCHECK(cmd) \
    do { \
        ncclResult_t _ncclcheck_res = (cmd); \
        if (_ncclcheck_res != ncclSuccess) { \
            fprintf(stderr, "NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(_ncclcheck_res)); \
            return _ncclcheck_res; \
        } \
    } while (0)
#endif

namespace nccl_ep {

constexpr int kBf16PerInt4 = sizeof(int4) / sizeof(nv_bfloat16);

inline constexpr std::string_view host_device_fp4_target_arch(unsigned int sm) {
    switch (sm) {
    case 100:
    case 103: return "sm_100f";
    case 107: return "sm_107f";
    case 110: return "sm_110f";
    case 120:
    case 121: return "sm_120f";
    default: return {};
    }
}

inline constexpr bool host_device_supports_fp4(unsigned int sm) {
    return !host_device_fp4_target_arch(sm).empty();
}

// cuda_fp4.h first ships in CUDA 12.8, but NVFP4 family targets require CUDA 12.9.
inline constexpr bool host_build_supports_fp4() {
    return NCCL_EP_HAS_CUDA_FP4_TYPES && CUDART_VERSION >= 12090;
}

// cuda_fp8.h ships E4M3 from CUDA 11.8; __nv_fp8_e8m0 (and therefore the
// preferred MXFP8 reciprocal-scale path) requires CUDA 12.8. Device headers
// still compile on older toolkits via a software fallback; the API rejects
// MXFP8 there so the fallback is compile-only.
inline constexpr bool host_build_supports_mxfp8() {
    return NCCL_EP_HAS_CUDA_E8M0_TYPE;
}

constexpr int kDsFp8E3M4ElementsPerScale = 128;

// Bytes per element of an ncclDataType_t, keyed on the compile-time dtype the
// kernels are instantiated for. A dtype without a specialization fails to
// compile. ncclUint8 is the raw byte form of QUANT_FWD scales; the integer and
// fp64 entries exist for the generic size query (ncclTypeSize) only.
template <ncclDataType_t kDt>
__host__ __device__ constexpr int size_u8();
template <>
__host__ __device__ constexpr int size_u8<ncclFloat32>() {
    return sizeof(uint32_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclFloat16>() {
    return sizeof(uint16_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclBfloat16>() {
    return sizeof(uint16_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclFloat8e4m3>() {
    return sizeof(uint8_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclFloat8e5m2>() {
    return sizeof(uint8_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclFloat4x2>() {
    return sizeof(uint8_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclUint8>() {
    return sizeof(uint8_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclInt8>() {
    return sizeof(int8_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclInt32>() {
    return sizeof(int32_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclUint32>() {
    return sizeof(uint32_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclInt64>() {
    return sizeof(int64_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclUint64>() {
    return sizeof(uint64_t);
}
template <>
__host__ __device__ constexpr int size_u8<ncclFloat64>() {
    return sizeof(double);
}

// Runtime form of size_u8 for host code that only has the dtype as a value
// (ncclEpTensor_t::datatype, LL kernel selection and sizing before the JIT
// variant is fixed). Every case forwards to the size_u8 table so the two
// cannot disagree. Returns 0 for a dtype without a wire size; callers that
// divide by it or size a buffer from it must handle 0.
__host__ __device__ constexpr size_t ncclTypeSize(ncclDataType_t dt) {
    switch (dt) {
    case ncclFloat32:    return size_u8<ncclFloat32>();
    case ncclFloat16:    return size_u8<ncclFloat16>();
    case ncclBfloat16:   return size_u8<ncclBfloat16>();
    case ncclFloat8e4m3: return size_u8<ncclFloat8e4m3>();
    case ncclFloat8e5m2: return size_u8<ncclFloat8e5m2>();
    case ncclFloat4x2:   return size_u8<ncclFloat4x2>();
    case ncclUint8:      return size_u8<ncclUint8>();
    case ncclInt8:       return size_u8<ncclInt8>();
    case ncclInt32:      return size_u8<ncclInt32>();
    case ncclUint32:     return size_u8<ncclUint32>();
    case ncclInt64:      return size_u8<ncclInt64>();
    case ncclUint64:     return size_u8<ncclUint64>();
    case ncclFloat64:    return size_u8<ncclFloat64>();
    default:             return 0;
    }
}

// low-latency kernels
namespace ll {

// LL dispatch/send maps one 32-thread warp to each forwarding top-k entry and
// reserves one control warp. For send/recv phase synchronization, its warps
// split into groups of at least two; named barriers currently limit this to 14.
constexpr int kLlDispatchControlWarps = 1;
constexpr int kLlDispatchMaxWarpGroups = 14;
constexpr int kLlMaxForwardingTopk = MAX_NUM_TOPK - kLlDispatchControlWarps;

// CFT endpoints are group-scoped while LL handles are created later. A
// nonzero group top-k is their documented upper bound; zero preserves the
// largest launchable header for backward compatibility.
__host__ __device__ constexpr int cft_group_topk_bound(int configured_topk) {
    return configured_topk > 0 && configured_topk < kLlMaxForwardingTopk
        ? configured_topk
        : kLlMaxForwardingTopk;
}

// Helper function for alignment (host/device compatible)
template <typename dtype_t>
__host__ __device__ constexpr dtype_t align(dtype_t a, dtype_t b) {
    return ((a + b - 1) / b) * b;
}

// Expert / rank index arithmetic of the LL dispatch protocol, kept next to the
// header layout it addresses so other device headers and host code can reuse it.
__host__ __device__ __forceinline__ int getLocalExpertIdx(int expertIdx, int numLocalExperts) {
    return (expertIdx >= 0) ? expertIdx % numLocalExperts : -1;
}

// Sender's slot relative to the receiver around the rank ring, in [0, numRanks).
// Relative indexing distributes the NVLink staging addresses across receivers.
__host__ __device__ __forceinline__ int relativeRankSlot(int senderRank, int receiverRank, int numRanks) {
    return (senderRank >= receiverRank) ? (senderRank - receiverRank)
                                         : (senderRank - receiverRank + numRanks);
}

// Return the dispatch receive-buffer row assigned to a sender on a receiver.
// Classic EP rotates over the entire world-rank space. AFD rotates over its
// contiguous attention-source rows using the FFN-local receiver rank, wrapping
// receivers when the A:F partition is not square.
template <bool kAfd>
__host__ __device__ __forceinline__ int
dispatchSourceRankSlot(int senderRank, int receiverRank, int numRanks, int numAttnRanks) {
    if constexpr (!kAfd) return relativeRankSlot(senderRank, receiverRank, numRanks);

    const int receiverSourceSlot = (receiverRank - numAttnRanks) % numAttnRanks;
    return relativeRankSlot(senderRank, receiverSourceSlot, numAttnRanks);
}

__host__ __device__ __forceinline__ int getExpertRankIdx(int expertIdx, int numLocalExperts) {
    return (expertIdx >= 0) ? expertIdx / numLocalExperts : -1;
}

// Per-hop routing entry in the dispatch message header.
// Rank-major carries the topk weight on the wire so the receiver can write
// outRecvTopkWeights without an extra round-trip. Expert-major omits it,
// keeping the per-entry overhead at 2 bytes regardless of num_topk.
template <ncclEpLayout_t kLayout>
struct DispatchRouter;

template <>
struct DispatchRouter<NCCL_EP_LAYOUT_RANK_MAJOR> {
    float topk_weight;  // written to outRecvTopkWeights on the receive side
    uint16_t expert_id;
    // sizeof = 8: float(4) + uint16_t(2) + 2 bytes implicit pad
};

template <>
struct DispatchRouter<NCCL_EP_LAYOUT_EXPERT_MAJOR> {
    uint16_t expert_id;
    // sizeof = 2
};

static_assert(sizeof(DispatchRouter<NCCL_EP_LAYOUT_RANK_MAJOR>) == 8, "unexpected rank-major router size");
static_assert(sizeof(DispatchRouter<NCCL_EP_LAYOUT_EXPERT_MAJOR>) == 2, "unexpected expert-major router size");

// Dispatch message header: token identity + per-topk routing entries.
// alignas(16): header objects are 16-byte aligned in the RDMA buffer.
template <ncclEpLayout_t kLayout>
struct alignas(16) DispatchHdr {
    int token_id;
    DispatchRouter<kLayout> rtr[];  // Flexible array member (Note: this is not a C++ standard, but a CUDA extension)
};

static_assert(offsetof(DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>, rtr) == 4, "unexpected rank-major rtr offset");
static_assert(offsetof(DispatchHdr<NCCL_EP_LAYOUT_EXPERT_MAJOR>, rtr) == 4, "unexpected expert-major rtr offset");

// Dispatch header wire size: token_id prefix through last rtr entry, rounded up
// to int4 (16-byte) boundary for vectorized RDMA access.
template <ncclEpLayout_t kLayout>
__host__ __device__ __forceinline__ constexpr size_t get_dispatch_hdr_sz(int num_topk) {
    const size_t base_sz =
        offsetof(DispatchHdr<kLayout>, rtr) + static_cast<size_t>(num_topk) * sizeof(DispatchRouter<kLayout>);
    return align<size_t>(base_sz, sizeof(int4));
}

// Runtime overload: selects the correct template specialisation based on layout.
__host__ __forceinline__ size_t get_dispatch_hdr_sz(int num_topk, ncclEpLayout_t layout) {
    return layout == NCCL_EP_LAYOUT_RANK_MAJOR ? get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(num_topk) :
                                                 get_dispatch_hdr_sz<NCCL_EP_LAYOUT_EXPERT_MAJOR>(num_topk);
}

// Wire size of one LL combine receive slot, per recipe: what the buffer layout reserves and what the kernels index
// with. Shared by host and device (the shared-memory layout of the combine kernel is in device/ll/ll_ep_smem.cuh).
namespace combine_wire {

constexpr int kMetaElementBytes = sizeof(std::uint32_t);
constexpr int kLogFmtElementsPerMeta = 128;
constexpr int kNvfp4ElementsPerPackedByte = 2;
constexpr int kNvfp4ElementsPerScale = 16;
constexpr int kNvfp4GlobalScaleBytes = sizeof(float);

// Reserved metadata space of a token of `hidden` elements: one element per kLogFmtElementsPerMeta.
constexpr int meta_bytes(int hidden) {
    return hidden / kLogFmtElementsPerMeta * kMetaElementBytes;
}

constexpr int align_to_int4(int bytes) {
    return ((bytes + static_cast<int>(sizeof(int4)) - 1) / static_cast<int>(sizeof(int4))) *
           static_cast<int>(sizeof(int4));
}

constexpr int nvfp4_payload_bytes(int hidden) {
    return hidden / kNvfp4ElementsPerPackedByte + hidden / kNvfp4ElementsPerScale + kNvfp4GlobalScaleBytes;
}

constexpr int nvfp4_slot_bytes(int hidden) {
    return align_to_int4(nvfp4_payload_bytes(hidden));
}

// The NONE recipe: the token plus the reserved metadata space, 16-byte aligned.
constexpr int none_slot_bytes(int hidden, int elem_bytes) {
    return align_to_int4(hidden * elem_bytes + meta_bytes(hidden));
}

} // namespace combine_wire
} // namespace ll

template <typename dtype_t>
__host__ __device__ constexpr dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

template <typename dtype_t>
__host__ __device__ constexpr dtype_t align(dtype_t a, dtype_t b) {
    return ceil_div<dtype_t>(a, b) * b;
}

// Round a nonnegative value down to a multiple of a positive alignment.
template <typename dtype_t>
__host__ __device__ constexpr dtype_t align_down(dtype_t a, dtype_t b) {
    return (a / b) * b;
}

// Dispatch signal workspace, in 32-bit words: two uint16 tile counters per word, then, for the per-call row map, one
// entry per row. The map takes the last rows words of the workspace, past the counters of tile size 1 of every budget
// the workspace was sized for, so it does not move with the tile size and no handle's counters reach another's map.
__host__ __device__ constexpr int dispatch_signal_scratch_words(int rows, int tile_size, bool row_map) {
    return row_map ? ceil_div(rows, 2) + rows : ceil_div(ceil_div(rows, tile_size), 2);
}
// The largest power-of-two dispatch signal tile whose row count fits a uint16 tile counter.
constexpr int kDispatchSignalMaxTileRows = 1 << 15;
static_assert(kDispatchSignalMaxTileRows <= UINT16_MAX, "a full tile's row count fits a uint16 tile counter");

// Signaled combine counter words, from a push's done word: its reduce's call word, and the done word of a split's
// head chunks, which have their own pair.
constexpr int kCombineReduceCallWord = 1;
constexpr int kCombineHeadDoneWord = 2;

// Opt-in per-tile completion signaling of the pull dispatch (tile_size 0: off).
struct dispatch_signal_param_t {
    int tile_size;
    int32_t* signal;                    // [tiles] caller flags: signal[t] == t once tile t is complete
    // Layout, with rows = max_recv_tokens_per_rank (the EM-slot budget, not the caller's row
    // capacity) and tiles = ceil(rows / tile_size): [ceil(tiles / 2)] tile row counts (two uint16 per word) | ... |
    // [rows] row map, the last rows of scratch_words: recv slot + 1 of the token whose lowest EM row this is, else 0;
    // only a pull that does not build its maps. Zeroed when reserved and left zero by each call, so only the tile
    // counters are zeroed per dispatch.
    // Sized from the budget, not the caller's tensor: fixed for a fixed budget, grown by an eager group per handle.
    uint32_t* scratch;
    int scratch_words;                  // words the group reserved in scratch; the kernel traps rather than exceed it
    // Ordered pull: [lsa_team_size * ceil(tokens_per_rank / 32)] chunk entries, written before use.
    uint8_t* chunk_table;
};

// Packed bitmap stored as little-endian 64-bit words: word count, word index, single-bit test/set.
__host__ __device__ constexpr int bit_words(int n) { return ceil_div(n, 64); }
__host__ __device__ constexpr int bit_word(int i) { return i >> 6; }
template <typename WordT>
__host__ __device__ __forceinline__ bool test_bit(const WordT* words, int i) {
    return (words[i >> 6] >> (i & 63)) & WordT{1};
}
template <typename WordT>
__host__ __device__ __forceinline__ void set_bit(WordT* words, int i) {
    words[i >> 6] |= (WordT{1} << (i & 63));
}
// OR-reduces bits [lo, hi) of a packed bitmap; lo/hi need not be word-aligned or word-sized
// (partial words at either end are masked off before the OR). The first word keeps bits
// [lo%64, 64), interior words are taken whole, and the last word keeps bits [0, hi%64).
template <typename WordT>
__host__ __device__ __forceinline__ bool bit_range_any(const WordT* words, int lo, int hi) {
    if (lo == hi) return false;
    const WordT whole_word_mask = ~WordT{0};
    const WordT first_word_mask = ~((WordT{1} << (lo & 63)) - WordT{1});
    const WordT last_word_mask = ((hi & 63) == 0) ? whole_word_mask : ((WordT{1} << (hi & 63)) - WordT{1});
    WordT acc = 0;
    WordT cur_mask = first_word_mask;
    int wi = bit_word(lo);
    for (; wi < bit_words(hi) - 1; wi++) {
        acc |= words[wi] & cur_mask;
        cur_mask = whole_word_mask;
    }
    cur_mask &= last_word_mask;
    return (acc | (words[wi] & cur_mask)) != 0;
}

// One cell of the LL signaling banks (dispatch counts, combine flags, read-done): the epoch tag of the operation that
// wrote it in the high half, the value in the low half. A reader takes a cell only when its tag is that of the
// reader's epoch, so a cell left by an earlier use of the bank reads as not arrived and no kernel clears a cell that
// a peer writes. The tag is never zero, so a zeroed bank holds no arrived cell.
using LlSignalWord = uint64_t;
constexpr uint32_t kLlSignalTagValid = 0x80000000u;

__host__ __device__ constexpr uint32_t ll_signal_tag(uint64_t epoch) {
    return kLlSignalTagValid | static_cast<uint32_t>(epoch);
}

__host__ __device__ constexpr LlSignalWord ll_signal_word(uint32_t tag, int value) {
    return (static_cast<LlSignalWord>(tag) << 32) | static_cast<uint32_t>(value);
}

// The value of a cell, or zero while the cell is not of the epoch `tag`. No value a kernel publishes is zero.
__host__ __device__ constexpr int ll_signal_value(LlSignalWord word, uint32_t tag) {
    return static_cast<uint32_t>(word >> 32) == tag ? static_cast<int>(static_cast<uint32_t>(word)) : 0;
}

// Buffer-relative offsets into rdma_buffer. Pointers are resolved at use time
// against the group's current rdma_buffer base, so the buffer can be
// reallocated (e.g., grown for a larger layout) without invalidating any
// cached layout state on live handles.
struct LowLatencyBuffer {
    // Ints of one bank's signal + read-done span (signaling_reset_bytes), for clean_low_latency_buffer.
    int num_clean_int = 0;

    size_t dispatch_rdma_send_buffer_offset = 0;
    size_t dispatch_rdma_recv_data_buffer_offset = 0;
    size_t dispatch_rdma_recv_count_buffer_offset = 0;

    size_t combine_rdma_send_buffer_offset = 0;
    size_t combine_rdma_recv_data_buffer_offset = 0;
    size_t combine_rdma_recv_flag_buffer_offset = 0;

    size_t combine_rdma_send_buffer_data_start_offset = 0;
    size_t num_bytes_per_combine_msg = 0;

    // "Every peer confirms it's done reading my inData", for combine_kernel_impl_1sided_lsa
    // (ll/ll_combine_lsa.cuh). Allocated unconditionally (numRanks cells), packed immediately after
    // the signal region within the same per-bank span -- see LowLatencyLayout::signal_slot_stride's
    // doc comment for why.
    size_t combine_rdma_read_done_buffer_offset = 0;

    // Per-peer "total tokens dispatched this round" publish, for NCCL_EP_COMBINE_LSA's auto-mode
    // want-1-sided decision (see ll::computeAndPublishWant1SidedLsa). Same rationale as above, packed right
    // after combine_rdma_read_done_buffer_offset. Plain-overwritten every round and read only behind the
    // source's count word, so it carries no tag.
    size_t dispatch_rdma_total_token_buffer_offset = 0;

    // (count-buffer offset, count) for clean_low_latency_buffer. Dispatch
    // recv-count and combine recv-flag share the same signaling slot.
    std::pair<size_t, int> clean_meta_offset() const {
        EP_HOST_ASSERT(dispatch_rdma_recv_count_buffer_offset == combine_rdma_recv_flag_buffer_offset);
        return {dispatch_rdma_recv_count_buffer_offset, num_clean_int};
    }

    // Bytes of one bank's signal + read-done span: what a reset of the group zeroes in
    // both banks (the cells carry epoch tags, so no kernel clears them).
    size_t signaling_reset_bytes = 0;
};

struct LowLatencyEpochState {
    uint64_t epoch = 0;
    uint64_t pending_epoch = 0;
    unsigned int send_in_flight = 0;
    // Optional CFT bank-reuse credits, separate from transient LL controls.
    ncclWindow_t cft_credit_window{};
    uint64_t cft_credit_offset = 0;
    const uint64_t* cft_credits = nullptr;
    int cft_rank = 0;
    int cft_ranks = 0;
    // Lamport-header dispatch: CTAs that have read the epoch. Own line: every CTA loads the words above at entry.
    alignas(128) unsigned int epoch_readers = 0;
};
static_assert(offsetof(LowLatencyEpochState, epoch_readers) == 128 && sizeof(LowLatencyEpochState) == 256,
              "epoch_readers must own its 128-byte line");

// Double-buffering state of the Lamport combine (NCCL_EP_COMBINE_LSA=lamport): the counterpart of LowLatencyEpochState
// for the sentinel-poisoned landing region (LamportRegion). One per group, device resident. The LL epoch
// belongs to dispatch and to the non-Lamport combine kernels; the Lamport combine neither reads nor advances the epoch,
// so a call that falls back to a non-Lamport combine kernel needs no coordination between the two counters. It shares
// only send_in_flight, which allows one staged (send-only) call per group whichever kernel runs it.
struct LamportEpochState {
    // Lamport combines completed on this rank. Its parity selects the landing segment, and round + 1 is what the rank
    // publishes into its peers' round words. Advanced by the last CTA of the combine's receive; reset to zero together
    // with the round words (buffer reallocation, ncclEpMaskClean).
    unsigned int round = 0;
};

// Landing region of the Lamport combine, at the tail of the group's RDMA buffer. Its contents persist across calls
// (the sentinel poison, the round words), so its offset cannot come from a handle's layout; no handle layout reaches
// the tail, because a handle needs its layout bytes plus the region.
//
//   [round words][segment 0][segment 1]
//
// Round words: one int per peer, the number of rounds that peer has started. They sit at the region start, so
// growing the segments never moves them.
//
// The segment stride is a capacity: the largest top-k of any handle of the group. A handle addresses
// its receive slots as (token * top-k + j) * slot_bytes inside a segment, so a handle with a smaller top-k fits in a
// larger stride and the unused bytes stay sentinel.
//
// A larger capacity re-creates the region (by reallocating the group buffer, or in place in a fixed-size one):
// poisoned segments, zero round words, round counter at zero. See docs/plc/401-ll-combine-lamport.
struct LamportRegion {
    // The region starts at a multiple of this, wherever the buffer ends: the round words are zeroed with 16-byte
    // stores and the segments are polled and written as 16-byte vectors.
    static constexpr size_t kAlign = 256;

    size_t round_offset = 0;    // buffer-relative start of the region == the round words
    size_t recv_offset = 0;     // segment 0
    size_t segment_stride = 0;
    size_t slot_bytes = 0;      // one combine receive slot (LowLatencyBuffer::num_bytes_per_combine_msg)
    size_t bytes = 0;           // the whole region; zero when the group has none
    size_t reserved_bytes = 0;  // to leave for it at the end of a buffer: bytes plus the slack of aligning its start
    int capacity_topk = 0;      // the top-k the segments are sized for

    bool valid() const { return bytes != 0; }
};

// What the Lamport combine kernels need of the region: byte offsets from the RDMA buffer base, and the group's
// device-resident round counter.
struct LamportView {
    size_t recv_offset = 0;    // segment 0 (the other follows at segment_stride)
    size_t segment_stride = 0;
    size_t round_offset = 0;   // the per-peer "rounds started" words
    LamportEpochState* state = nullptr;

    LamportView() = default;
    LamportView(const LamportRegion& region, LamportEpochState* round_state)
        : recv_offset(region.recv_offset),
          segment_stride(region.segment_stride),
          round_offset(region.round_offset),
          state(round_state) {}
};

// What ncclEpMaskClean's clean kernel resets in the Lamport region: both segments (poison), the round words and the
// round counter. Null and zero when the group has none.
struct LamportReset {
    uint4* poison = nullptr;
    size_t poison_bytes = 0;
    uint4* words = nullptr;
    size_t word_bytes = 0;
    unsigned int* round = nullptr;

    LamportReset() = default;
    // The reset of `region`, placed in the RDMA buffer that starts at `rdma_base`, and of the counter in `round_state`
    // (device memory: only its address is computed here).
    LamportReset(char* rdma_base, const LamportRegion& region, LamportEpochState* round_state)
        : poison(reinterpret_cast<uint4*>(rdma_base + region.recv_offset)),
          poison_bytes(2 * region.segment_stride),
          words(reinterpret_cast<uint4*>(rdma_base + region.round_offset)),
          word_bytes(region.recv_offset - region.round_offset),
          round(reinterpret_cast<unsigned int*>(
              reinterpret_cast<char*>(round_state) + offsetof(LamportEpochState, round))) {}
};

// The combine receive slot as the buffer layout sizes it. The dtype is not known when the layout is sized, so the token
// is counted as 2-byte elements: exact for BF16 and FP16, an upper bound for FP32 (the kernels use the exact size,
// ll::combine_wire::none_slot_bytes with the real element size).
inline size_t ll_layout_combine_slot_bytes(size_t max_token_bytes) {
    return static_cast<size_t>(ll::combine_wire::none_slot_bytes(
        static_cast<int>(max_token_bytes / sizeof(nv_bfloat16)), static_cast<int>(sizeof(nv_bfloat16))));
}

// Size of the region for a given capacity, independent of where it is placed.
inline LamportRegion lamport_region_shape(
    int num_max_dispatch_tokens_per_rank, size_t max_token_bytes, int num_ranks, int capacity_topk) {
    LamportRegion r;
    if (capacity_topk <= 0) {
        return r;
    }
    r.slot_bytes = ll_layout_combine_slot_bytes(max_token_bytes); // as LowLatencyLayout sizes it
    r.segment_stride = align<size_t>(
        static_cast<size_t>(num_max_dispatch_tokens_per_rank) * r.slot_bytes * capacity_topk, 256);
    const size_t round_bytes = align<size_t>(static_cast<size_t>(num_ranks) * sizeof(int), 256);
    r.recv_offset = round_bytes; // relative to the region until placed
    r.bytes = round_bytes + 2 * r.segment_stride;
    r.reserved_bytes = r.bytes + LamportRegion::kAlign - 1;
    r.capacity_topk = capacity_topk;
    return r;
}

// The region placed at the tail of an RDMA buffer of `alloc_bytes`, which need not be aligned: the start is rounded
// down to kAlign, so a buffer meant to hold the region must have shape.reserved_bytes to spare.
inline LamportRegion lamport_region_at_tail(LamportRegion shape, size_t alloc_bytes) {
    shape.round_offset = (alloc_bytes - shape.bytes) & ~(LamportRegion::kAlign - 1);
    shape.recv_offset += shape.round_offset;
    return shape;
}

struct LowLatencyLayout {
    size_t total_bytes = 0;
    LowLatencyBuffer buffer;
    // Stride between the two payload banks; launches use ep_group->ll_payload_slot_stride, not this.
    size_t payload_slot_stride = 0;
    // Shared bank-to-bank stride for every signaling buffer kind (recv-count/recv-flag,
    // read-done, total-token -- see their offset fields' doc comments in
    // LowLatencyBuffer): they're packed bank-major, one combined span per bank
    // ([signal][read_done][total_token], then the same again for bank 1), not
    // kind-major with independent strides. Dispatch and combine alternate between the two banks
    // whichever kernel runs; the signal and read-done cells are LlSignalWords.
    size_t signal_slot_stride = 0;

    // Raises the payload bank stride to a group-wide one and recomputes the total.
    void set_payload_slot_stride(size_t stride) {
        payload_slot_stride = std::max(payload_slot_stride, stride);
        total_bytes = buffer.dispatch_rdma_send_buffer_offset + 2 * payload_slot_stride;
    }

    template <typename out_ptr_t = void*, typename count_ptr_t = uint8_t*, typename in_ptr_t = void*>
    static out_ptr_t advance(const in_ptr_t& ptr, size_t count) {
        return reinterpret_cast<out_ptr_t>(reinterpret_cast<count_ptr_t>(ptr) + count);
    }

    // dispatch_hdr_layout: the layout of the dispatch wire header the buffer is sized for. The LSA dispatch
    // kernels put the rank-major header on the wire for either layout, so every handle is sized for it; the
    // smaller header of an expert-major handle is what the general dispatch kernel sends.
    LowLatencyLayout(
        int num_max_dispatch_tokens_per_rank,
        size_t max_token_bytes,
        int num_ranks,
        int num_experts,
        int num_topk,
        ncclEpLayout_t layout,
        int num_attn_ranks,
        ncclEpLayout_t dispatch_hdr_layout) {
        // Two physical payload and signaling banks are addressed from one base
        // layout by the device-selected epoch parity.

        // Per-slot sizes for buffer allocation are datatype-agnostic at the API;
        // max_token_bytes upper-bounds the entire dispatch payload. Recipe
        // validation ensures the selected token and scale payload fits that bound.
        size_t disp_hdr_sz = ll::get_dispatch_hdr_sz(num_topk, dispatch_hdr_layout);
        size_t num_bytes_per_dispatch_msg = disp_hdr_sz + max_token_bytes;
        // Combine reserves its existing per-128-token-element metadata space.
        size_t num_bytes_per_combine_msg = ll_layout_combine_slot_bytes(max_token_bytes);

        // Per-op send and recv sizes. AFD rank-major groups split the world
        // into token-owning attention ranks and expert-owning FFN ranks. Only
        // attention ranks can populate a source-rank row, so the wire's active
        // rank prefix is num_attn_ranks rather than num_ranks.
        const bool afd_role_split =
            num_attn_ranks > 0 && layout == NCCL_EP_LAYOUT_RANK_MAJOR;
        const size_t num_active_token_ranks = afd_role_split
            ? static_cast<size_t>(num_attn_ranks)
            : static_cast<size_t>(num_ranks);

        // Combine send buffer holds one slot per outbound message produced on
        // the sender side: expert-major fans tokens out per expert (num_experts
        // slots), while rank-major fans them out per destination rank
        // (num_ranks slots). Sizing per layout avoids over-allocating in the
        // rank-major case (typically num_ranks < num_experts).
        size_t combine_send_slots =
            (layout == NCCL_EP_LAYOUT_RANK_MAJOR) ? num_active_token_ranks : static_cast<size_t>(num_experts);
        size_t dispatch_send_buffer_bytes = num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg;
        size_t combine_send_buffer_bytes =
            combine_send_slots * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg;

        // The RDMA wire is rank-major regardless of user-facing layout. In AFD,
        // only the attention-rank prefix owns tokens and therefore needs source
        // rows in an FFN rank's dispatch receive buffer.
        size_t dispatch_recv_data_buffer_bytes = num_active_token_ranks *
                                                 static_cast<size_t>(num_max_dispatch_tokens_per_rank) *
                                                 num_bytes_per_dispatch_msg;
        size_t combine_recv_buffer_bytes = static_cast<size_t>(num_max_dispatch_tokens_per_rank) *
                                           num_bytes_per_combine_msg * static_cast<size_t>(num_topk);

        // All four buffers feed vectorized int4 loads/stores; their starts (and
        // therefore their sizes, since they share slots) must be 16-byte aligned.
        EP_HOST_ASSERT(dispatch_send_buffer_bytes % sizeof(int4) == 0);
        EP_HOST_ASSERT(dispatch_recv_data_buffer_bytes % sizeof(int4) == 0);
        EP_HOST_ASSERT(combine_send_buffer_bytes % sizeof(int4) == 0);
        EP_HOST_ASSERT(combine_recv_buffer_bytes % sizeof(int4) == 0);

        // Dispatch and combine never run concurrently and don't carry state in
        // their recv buffers across the boundary (each kernel copies received
        // payloads out to user tensors before exit). So one shared slot can
        // hold either op's (send + recv) pair, sized to the worst case.
        //
        // AFD has the stronger invariant that, within either operation, a rank
        // is exclusively a sender or receiver. All ranks still need an
        // identical registered-window layout, but the mutually exclusive
        // logical regions can alias at slot_base:
        //
        //   Classic: dispatch [dispatch-send][dispatch-recv]
        //            combine  [combine-send ][combine-recv ]
        //
        //   A rank:  dispatch [dispatch-send]
        //            combine  [combine-recv ]
        //   F rank:  dispatch [dispatch-recv]
        //            combine  [combine-send ]
        //                     ^ slot_base; AFD slot size = max(all four)
        // Two slots for double-buffering.
        size_t slot_bytes;
        if (afd_role_split) {
            slot_bytes = std::max(
                std::max(dispatch_send_buffer_bytes, dispatch_recv_data_buffer_bytes),
                std::max(combine_send_buffer_bytes, combine_recv_buffer_bytes));
        } else {
            size_t dispatch_combo_bytes = dispatch_send_buffer_bytes + dispatch_recv_data_buffer_bytes;
            size_t combine_combo_bytes = combine_send_buffer_bytes + combine_recv_buffer_bytes;
            slot_bytes = std::max(dispatch_combo_bytes, combine_combo_bytes);
        }
        payload_slot_stride = slot_bytes;
        total_bytes += payload_slot_stride * 2;

        // Dispatch addresses each epoch bank as [localExpert][worldSrcRank],
        // which requires L * R counters. Combine needs one flag per expert (E).
        // Both operations reuse the same bank, so size it for max(L * R, E).
        // In classic EP every rank owns experts, hence L * R == E; AFD has only
        // F expert ranks, so L = E / F and the dispatch bank grows to L * R.
        const int num_expert_ranks = num_ranks - num_attn_ranks;
        // Public group validation establishes this before any layout is built.
        assert(num_expert_ranks > 0 && num_experts % num_expert_ranks == 0);
        const size_t num_dispatch_signals =
            static_cast<size_t>(num_experts / num_expert_ranks) * num_ranks;
        size_t dispatch_recv_count_buffer_bytes = num_dispatch_signals * sizeof(LlSignalWord);
        size_t combine_recv_flag_buffer_bytes = static_cast<size_t>(num_experts) * sizeof(LlSignalWord);
        size_t signaling_buffer_bytes = std::max(dispatch_recv_count_buffer_bytes, combine_recv_flag_buffer_bytes);

        // Read-done (combine_kernel_impl_1sided_lsa) and total-token (NCCL_EP_COMBINE_LSA auto
        // mode) buffers -- see their offset fields' doc comments above. Packed immediately after
        // the signal region within the same per-bank span (signal_slot_stride's doc comment
        // explains why), both sized by num_ranks and fixed for the group's lifetime (ranks never
        // change once a group is created), so sharing one stride introduces no later-growth
        // coupling. total_token goes last, outside signaling_reset_bytes.
        size_t read_done_buffer_bytes = static_cast<size_t>(num_ranks) * sizeof(LlSignalWord);
        size_t total_token_buffer_bytes = static_cast<size_t>(num_ranks) * sizeof(int);
        size_t signaling_bank_bytes = signaling_buffer_bytes + read_done_buffer_bytes + total_token_buffer_bytes;
        signal_slot_stride = align<size_t>(signaling_bank_bytes, 128);
        total_bytes += signal_slot_stride * 2;

        // Bank-0 offsets within the shared signaling span; the device derives bank 1 by adding
        // signal_slot_stride to each.
        const size_t read_done_base = signaling_buffer_bytes;
        const size_t total_token_base = read_done_base + read_done_buffer_bytes;
        const size_t slot_base = signal_slot_stride * 2;
        buffer = LowLatencyBuffer{
            .num_clean_int = static_cast<int>(total_token_base / sizeof(int)),
            .dispatch_rdma_send_buffer_offset = slot_base,
            .dispatch_rdma_recv_data_buffer_offset =
                slot_base + (afd_role_split ? 0 : dispatch_send_buffer_bytes),
            .dispatch_rdma_recv_count_buffer_offset = 0,
            .combine_rdma_send_buffer_offset = slot_base,
            .combine_rdma_recv_data_buffer_offset =
                slot_base + (afd_role_split ? 0 : combine_send_buffer_bytes),
            .combine_rdma_recv_flag_buffer_offset = 0,
            .combine_rdma_send_buffer_data_start_offset = slot_base,
            .num_bytes_per_combine_msg = num_bytes_per_combine_msg,
            .combine_rdma_read_done_buffer_offset = read_done_base,
            .dispatch_rdma_total_token_buffer_offset = total_token_base,
            .signaling_reset_bytes = total_token_base,
        };
    }
};

} // namespace nccl_ep
