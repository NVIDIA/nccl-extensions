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

// Source and installed copies can enter the same translation unit.
#ifndef NCCL_EP_HT_EP_CONFIGS_CUH_
#define NCCL_EP_HT_EP_CONFIGS_CUH_

namespace nccl_ep {
enum class HtDispatchSchedule { Coarse, Redistributed };
inline constexpr int kHtDispatchTailChunkTokens = 16;
// HT push combine chunk store, in the order of NCCL_EP_HT_COMBINE_PUSH_STORE's choices.
enum class CombinePushStore : unsigned int { kAuto = 0, kTma = 1, kDirect = 2 };
inline constexpr int kLocalPermuteMaxBlocksPerSm = 2; // most EM local permute blocks per SM
namespace ht {
// Selects which HT kernel implementation gets JIT-compiled.
//   kOrdered:   NCCL_EP_HT_ORDERED_IMPL_HEADER, namespace ht_ep. The default.
//   kUnordered: NCCL_EP_HT_UNORDERED_IMPL_HEADER, namespace ht_gin_unordered.
// Honoured by the dispatch and combine entry points only; see the
// NCCL_EP_HT_GIN_PROTOCOL section of README.md for the scope.
enum class HtKernelImpl { kOrdered, kUnordered };
}  // namespace ht
}

// ============================================================================
// HT-specific configuration constants
// ============================================================================
#define NCCL_EP_HT_DFLT_NUM_SMS 16
// Default HT tokens-per-chunk for RDMA / multi-LSA-team configurations. Single-LSA
// configs use a grid-proportional default instead; either can be overridden via
// NCCL_EP_TOKENS_PER_CHUNK. Resolved per group into ht_combine_tokens_per_chunk;
// dispatch may use an independent override or a smaller per-handle selection.
#define HT_TOKENS_PER_CHUNK_RDMA_DEFAULT 64
// Default unordered HT tokens per gin.put, used when NCCL_EP_UNORDERED_DISPATCH_TOKENS_PER_BATCH /
// NCCL_EP_UNORDERED_COMBINE_TOKENS_PER_BATCH is unset or outside 1..4096 and the GIN contexts fit
// kHtUnorderedGinResourceBudget with it. On multi-node, when they would not, the default is raised until
// they do (ht_resolve_unordered_tokens_per_batch), unless NCCL_EP_HT_GIN_UNORDERED_RELAX_RESOURCE_BUDGET=1.
// Resolved per group into
// ht_unordered_dispatch_tokens_per_batch / ht_unordered_combine_tokens_per_batch.
#define HT_UNORDERED_DISPATCH_TOKENS_PER_BATCH_DEFAULT 64
#define HT_UNORDERED_COMBINE_TOKENS_PER_BATCH_DEFAULT 32
#define HT_UNORDERED_TOKENS_PER_BATCH_MAX 4096
// ============================================================================
// Dispatch configuration constants
// ============================================================================
// Defaults for NCCL_EP_DISPATCH_STAGES / NCCL_EP_DISPATCH_PIPELINES.
#define NCCL_EP_HT_DISPATCH_STAGES 12
#define NCCL_EP_HT_DISPATCH_IN_FLIGHT_S2G 4
#define NCCL_EP_HT_DISPATCH_BLOCKS NCCL_EP_HT_DFLT_NUM_SMS
#define NCCL_EP_HT_DISPATCH_PIPELINES 2
#define NCCL_EP_HT_DISPATCH_N2N_WARPS 2
// GIN data contexts the unordered dispatch puts each channel's batches on. The dispatch kernel puts each channel
// on its own context (gin_channel_ctx), so this is 1; the host sizes the signal pool with it.
#define NCCL_EP_HT_DISPATCH_GIN_CTX_PER_CHANNEL 1
// Chunks a dispatch N2N channel keeps in flight per rail peer; the GIN queue depth is sized for it.
#define NCCL_EP_HT_DISPATCH_GIN_WINDOW 8
// Maximum consecutive tokens batched into a single RDMA put in the ordered combine N2N, streaming off.
// Larger batches reduce NIC doorbell overhead but may delay first-byte latency.
#define NCCL_EP_HT_COMBINE_RDMA_BATCH_SIZE 4

// ============================================================================
// Combine configuration constants
// ============================================================================
// Single-LSA-team configuration: optimized for intra-LSA only (2 pipelines, deep FIFO)
#define NCCL_EP_HT_COMBINE_LSA_STAGES_G2S 12
#define NCCL_EP_HT_COMBINE_LSA_STAGES_S2G 2
#define NCCL_EP_HT_COMBINE_LSA_PIPELINES 2

// Multi-LSA-team configuration: optimized for cross-LSA-team RDMA (1 pipeline, shallow FIFO)
#define NCCL_EP_HT_COMBINE_CROSS_LSA_STAGES_G2S 4
#define NCCL_EP_HT_COMBINE_CROSS_LSA_STAGES_S2G 2
#define NCCL_EP_HT_COMBINE_CROSS_LSA_PIPELINES 1

#define NCCL_EP_HT_COMBINE_RED_WARPS 4
#define NCCL_EP_HT_COMBINE_N2N_WARPS 1

#define NCCL_EP_HT_COMBINE_TOK_PER_GROUP 4
#define NCCL_EP_HT_COMBINE_BLOCKS NCCL_EP_HT_DFLT_NUM_SMS

// Streaming overlap: tokens between drain+signal from reduction warp to RDMA warp.
// 0 = disable streaming (fall back to chunk-level mbarrier only). Unused by the unordered combine.
#define NCCL_EP_HT_COMBINE_RDMA_STREAMING_BATCH 8

// ============================================================================
// GIN context reservation
// ============================================================================
// Context 0 is reserved for the RDMA guard, so its posts never share a QP with a data channel.
#define NCCL_EP_HT_RESERVED_GIN_GPU_CTXS 1

// cp.async.bulk (TMA) address and size granularity, in bytes.
#define NCCL_EP_HT_TMA_ALIGN 16

// ============================================================================
// Preprocessing kernel configuration
// ============================================================================
#define NCCL_EP_HT_NUM_THREADS_PER_BLOCK_PREPROCESSING 512

// ============================================================================
// EM local-fanout kernels (local_dup, local_reduce).
// Used only when NCCL_EP_HT_EM_LOCAL_DUP=1.
// ============================================================================
#define NCCL_EP_HT_LOCAL_DUP_PIPE_DEPTH 8
#define NCCL_EP_HT_LOCAL_REDUCE_PIPE_DEPTH 8
#define NCCL_EP_HT_LOCAL_REDUCE_OUT_STAGES 2

// local_reduce uses __shfl_sync over lanes 0..PIPE_DEPTH-1 for the cooperative
// G2S source-list broadcast, so PIPE_DEPTH must fit in a warp.
static_assert(
    NCCL_EP_HT_LOCAL_REDUCE_PIPE_DEPTH <= 32,
    "NCCL_EP_HT_LOCAL_REDUCE_PIPE_DEPTH must be <= 32 (warp shuffle width)");

#endif // NCCL_EP_HT_EP_CONFIGS_CUH_
