/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "nccl_ep_device.h"
#include "types.hpp"
#include "ll/workspace.hpp"

namespace nccl_ep {
namespace device_api {

// Maximum number of wave slots supported by this implementation.
constexpr int kDevWaveSets = 2;

// Offsets are in 32-bit words, except fields explicitly naming uint64_t words.
struct DevSlotLayout {
    size_t sent;          // [ranks] tokens sent per destination rank
    size_t arrived;       // [ranks] receive channels that read their count, per source rank
    size_t done;          // [ranks] count-publication gate per destination rank
    size_t recv_done;     // [1] Recv shares finished, when the role's completion has a reader
    size_t wave_mask;     // one uint64_t: the wave's mask word (DevWaveSet::mask)
    size_t wave_ints;     // the five above, one set per wave parity: parity 1's follows parity 0's
    size_t census;        // [2] kDevCensus*
    size_t team_barrier;  // [1] Combine-team arrivals, bit 31 the generation
    size_t self_drain;    // [1] general CFT: Dispatch CTAs whose own rows have landed
    size_t waves;         // [2] waves Dispatch has opened, waves ReleaseMetadata has ended
    size_t recv_mask_epoch;  // one uint64_t: kDevRecvMaskCleared | the epoch whose mask_out Recv cleared
    size_t share_state;   // [maxShares * kDevShareStateInts] whole-role calls
    size_t mask_words;    // [kDevWaveSets * bit_words(experts)] uint64_t: Dispatch's copy of each set's wave mask
    size_t ints;          // total
};

struct DevTileLayout {
    size_t sources;   // [blocks * rows per block] per recv_out row: (source rank * T + its token) * top_k + k
    size_t counts;    // [blocks * tiles per block] rows Recv copied into each tile
    size_t returned;  // [blocks] rows returned per block, plus kDevExpertRecvDone once the sends are open
    size_t stream;    // [2] the epoch of the wave's Recv; whether its Return operation's sends are open
    size_t received;  // [blocks] rank-major: receive channels of each source rank whose Recv CTA has finished
    size_t wave_ints; // 32-bit words in one wave's tile state
    size_t ints;      // total
};

struct DevWaveSet {
    int* sent;
    int* arrived;
    int* done;
    int* recv_done;
    uint64_t* mask;        // the wave's mask word (kDevWaveEvery, kDevWaveMasked)
    uint64_t* mask_words;  // the wave's expert mask, as Dispatch took it
    int* src_info;      // Recv's per-source-token record, which Return reads: the parent's, or a second one
    int* returned;      // DevTileLayout's on a tiled handle, else null
    int* stream;
    int* received;
    int* tile_sources; // per-wave tile map, null on an untiled handle
    int* tile_counts;
};

// Exact for nonnegative signed indices. As in HT decode_src_fast, the
// implicit high bit keeps power-of-two divisors, including one, branchless.
struct DevDivisor {
    uint32_t magic;
    uint32_t shift;
};

struct DevLamportGeometry {
    unsigned ctas_per_rank;
    DevDivisor cta_divisor;
    DevDivisor expert_divisor;
};

struct DevCftRecvGeometry {
    // With at most 32 warps, rounding up this reciprocal changes a
    // quotient by less than 1/32, so truncating still gives warp / width.
    static constexpr int kWarpScale = 1 << 15;
    uint16_t groups;
    uint16_t group_reciprocal;
};

struct DevSlot {
    ll::StoreControl* control;
    ncclWindow_t workspace_window;
    size_t local_stride_bytes;
    int* expected;
    uint64_t* expert_mask;
    int recv_channels_per_worker;
    int recv_warps_per_channel;
    uint8_t return_channels_per_worker;
    uint8_t return_warps_per_channel;
    uint8_t dispatch_stages;
    bool channel_dispatch;
    bool skip_stale_fill;
    uint8_t cft_mask_words;
    uint16_t cft_rows_per_worker; // complete rounds, before distributing the remainder
    DevWaveSet wave[kDevWaveSets];
};

struct DevVariant {
    uint8_t dispatch_algo;      // ncclEpDevDispatchAlgo_t; NONE before selection
    uint8_t combine_algo;       // ncclEpDevCombineAlgo_t; NONE before selection
    uint8_t layout;             // ncclEpLayout_t
    uint8_t dispatch_quant;     // ncclEpDispQuant_t
    uint8_t combine_quant;      // ncclEpCombQuant_t
    uint8_t dispatch_row_type;  // ncclEpDevRowType_t
    uint8_t combine_row_type;   // ncclEpDevRowType_t
    uint8_t rank_role;          // ncclEpDevRankRole_t
    uint8_t streaming;          // ncclEpDevStreaming_t
    uint8_t zero_copy;          // CFT_LSA: peers write recv_out in place; CFT_LSA_COMPACT: always
    uint8_t one_word;           // CFT_LSA: a Dispatch CTA's tokens fit one token-mask word
    uint8_t lamport_header;     // CFT_LSA_COMPACT: the receive polls Lamport headers
    uint8_t records_dst;        // LSA_SIMT, LSA_TMA: records the destinations a 1-sided combine reads
};

struct DevRouting {
    const void* topk_idx;  // the parent's [num_tokens, topk] routing tensor
    int32_t num_tokens;
    int32_t topk_idx_is_int64;
};

struct DevWindow {
    ncclWindow_t window;
    void* base;
};

struct DevWaveWindowStrides {
    size_t recv_out_slot_bytes;
    size_t return_in_slot_bytes;
    size_t recv_out_scales_slot_bytes;
};

} // namespace device_api
} // namespace nccl_ep

// Immutable descriptor prepared by the host; all referenced allocations have
// group, parent-handle or caller ownership. Copying it does not transfer ownership.
struct ncclEpDevHandle {
    uint32_t size;  // sizeof(ncclEpDevHandle) of the library that wrote it
    uint32_t magic; // NCCL_EP_MAGIC

    // Kernel families, picked during device-handle preparation for this configuration.
    nccl_ep::device_api::ll::LlDispatchAlgo dispatch_algo;
    nccl_ep::device_api::ll::LlCombineKernel combine_kernel;
    uint32_t dispatch_cft; // dispatch payloads use the counted fabric transport
    uint32_t zero_copy;    // peers write recv_out (and NCCL-window recv_out_scales) directly

    // Per-call pointers are supplied by device calls. Weight pointers use
    // topk_weights_datatype despite the arguments' FP32-weight type.
    nccl_ep::device_api::DevVariant variant;
    uint32_t nvlink_only;      // every peer is in this rank's NVLink (LSA) team
    uint32_t rank_owns_experts;
    nccl_ep::device_api::DevSlot dev_slot;
    nccl_ep::device_api::ll::dispatch_kernel_args_t<float> dispatch;
    nccl_ep::device_api::ll::StoreHierarchyBinding hierarchy;
    nccl_ep::device_api::ll::combine_kernel_args_t<float> combine;

    // EP group resources.
    ncclDevComm* dev_comm;
    const ncclWindow_t* windows;
    void* rdma_buffer;  // fixed while device handles live: ncclEpInitHandle refuses to grow it
    nccl_ep::LowLatencyEpochState* epoch_state;
    int* rank_mask;
    int* async_error_flag;
    uint64_t timeout_cycles;
    // Counted fabric transport: the dispatch arguments of each parity, and the group's parity
    // word, which every CFT dispatch operation flips.
    nccl_ep::device_api::ll::cft_dispatch_args_t cft[2];
    int* cft_parity;
    // This handle's counters in the group workspace; zero between waves.
    int* slot;
    uint32_t slot_ints;
    uint32_t expert_tiles;  // streaming without recv_tile_tokens: one tile per expert, no tile calls

    // The parent's LL buffer geometry and routing state.
    nccl_ep::LowLatencyBuffer buffer;
    size_t payload_slot_stride;
    size_t signal_slot_stride;
    int* src_info;
    int64_t* layout_range;
    int* want_1sided;
    int* dst_info;
    nccl_ep::device_api::DevRouting routing;

    // Shape and formats.
    int32_t hidden;
    int32_t num_topk;
    int32_t num_experts;
    int32_t num_local_experts;
    int32_t num_ranks;
    int32_t rank;
    int32_t max_tokens_per_rank;
    ncclEpLayout_t layout;
    ncclEpDispQuant_t dispatch_quant;
    ncclEpCombQuant_t combine_quant;
    uint32_t dispatch_round_scale;
    int32_t scales_per_token;
    ncclDataType_t dispatch_in_datatype;
    ncclDataType_t recv_out_datatype;
    ncclDataType_t return_in_datatype;
    ncclDataType_t combine_out_datatype;
    ncclDataType_t scale_datatype;
    ncclDataType_t topk_weights_datatype;  // of topk_weights and recv_topk_weights: FP32 or BF16
    ncclEpExpertIdKind_t recv_topk_idx_type;

    // The four blocks' windows and the caller's tensors.
    nccl_ep::device_api::DevWindow dispatch_in;
    nccl_ep::device_api::DevWindow recv_out;
    nccl_ep::device_api::DevWindow return_in;
    nccl_ep::device_api::DevWindow combine_out;
    nccl_ep::device_api::DevWaveWindowStrides wave_window_strides;
    const void* topk_weights;
    int* recv_expert_token_counts;
    const void* dispatch_in_scales;
    void* recv_out_scales;
    ncclWindow_t recv_out_scales_window;
    size_t recv_out_scales_offset;
    const float* return_in_scales;
    int32_t* recv_topk_idx;
    void* recv_topk_weights;
    int* recv_rank_token_counts;
    ncclEpDevRecvSource_t* recv_sources;  // INDEXED: slot 0's source table base; else null

    // Execution.
    uint32_t threads_per_cta;
    uint32_t dispatch_ctas;
    uint32_t recv_ctas;
    uint32_t return_ctas;
    uint32_t combine_ctas;
    uint32_t recv_tile_tokens;
    uint32_t streaming_return;
    uint32_t waves_in_flight;    // prepared wave capacity, identical on every rank
    ncclEpDevRecvOutPolicy_t recv_out_policy;
    uint32_t recv_row_bytes;     // one recv_out row: a reference under INDEXED
    int32_t tma_quant_warps;     // quantizing warps of the TMA DS_FP8E3M4 dispatch
    uint32_t combine_balanced_send;  // balanced send for the 2-sided LSA combine
    size_t combine_shared_memory_bytes;   // Return and Combine's (ncclEpQueryDevGeometry)
    size_t dispatch_shared_memory_bytes;  // Dispatch and Recv's
    unsigned lsa_shared_stride_per_warp;  // zero selects the ordinary STORE scratch stride
    nccl_ep::device_api::DevCftRecvGeometry cft_recv;
    const nccl_ep::device_api::ll::StoreBinding* store;
    uint32_t recv_block_rows;
    uint32_t recv_tiles_per_block;
    // Only the selected Combine protocol consumes these arguments.
    union {
        nccl_ep::device_api::ll::CountedCombineOffsets counted_combine;
        nccl_ep::device_api::DevLamportGeometry lamport;
    };
};

static_assert(std::is_standard_layout<ncclEpDevHandle>::value, "the descriptor has a stable field layout");
static_assert(std::is_trivially_copyable<ncclEpDevHandle>::value, "the descriptor is copied to device memory");
static_assert(sizeof(ncclEpDevHandle) <= 2048, "a device handle descriptor stays under 2 KiB");
