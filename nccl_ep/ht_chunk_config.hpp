/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "nccl_ep_env.h"
#include "ht_sm_policy.hpp"
#include "device/ht_ep_configs.cuh"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>

inline int nccl_ep_resolve_combine_chunk(const ncclEpEnvConfig& cfg, int dispatch_num_sms, int num_lsa_teams) {
    // RDMA (multi-LSA-team) configs use the 64-token default; single-LSA configs
    // use NCCL_EP_HT_COMBINE_TOK_PER_GROUP tokens per dispatch SM. Keeping this
    // tied to the dispatch budget prevents combine-grid tuning from changing the
    // dispatch fallback. NCCL_EP_TOKENS_PER_CHUNK overrides either default.
    // Chunks must be multiples of 32 (warp width, uint4 routing-map loads and
    // token-group granularity), so non-conforming values are rounded with a warning.
    auto round_up_32 = [](int v) { return (v + 31) & ~31; };
    int chunk = num_lsa_teams > 1 ? HT_TOKENS_PER_CHUNK_RDMA_DEFAULT
                                 : round_up_32(NCCL_EP_HT_COMBINE_TOK_PER_GROUP * dispatch_num_sms);
    const auto& var = cfg.tokens_per_chunk;
    if (var.is_set && var.value.ul > 0) {
        if (var.value.ul > static_cast<unsigned long>(std::numeric_limits<int>::max() - 31)) {
            std::fprintf(stderr, "[nccl_ep] %s=%lu ignored (value is too large)\n",
                         var.name, var.value.ul);
            return chunk;
        }
        const int requested = static_cast<int>(var.value.ul);
        chunk = round_up_32(requested);
        if (chunk != requested) {
            std::fprintf(stderr, "[nccl_ep] %s=%d rounded up to %d (must be a multiple of 32)\n",
                         var.name, requested, chunk);
        }
    }
    return chunk;
}

inline int nccl_ep_resolve_dispatch_chunk(const ncclEpEnvConfig& cfg, int combine_chunk, int num_lsa_teams) {
    const auto& var = cfg.dispatch_tokens_per_chunk;
    if (!var.is_set) return combine_chunk;
    const unsigned long chunk = var.value.ul;
    // Both kernels use capacity padded to the combine chunk.
    if (num_lsa_teams != 1 || chunk < 32 || chunk % 32 != 0 ||
        chunk > static_cast<unsigned long>(combine_chunk) || combine_chunk % chunk != 0) {
        if (cfg.rank == 0) {
            std::fprintf(stderr, "[nccl_ep] %s=%lu ignored (requires one LSA team and a multiple of 32 dividing %d)\n",
                         var.name, chunk, combine_chunk);
        }
        return combine_chunk;
    }
    return static_cast<int>(chunk);
}

// Unordered HT tokens per gin.put from var. Returns true and writes *tokens_per_batch when var is set and in
// 1..4096; returns false otherwise, and the caller uses its default. Resolved once at group creation.
inline bool nccl_ep_resolve_unordered_tokens_per_batch(const ncclEpEnvConfig& cfg, const ncclEpEnvVar& var,
                                                       int* tokens_per_batch) {
    if (!var.is_set) return false;
    if (var.value.ul == 0 || var.value.ul > HT_UNORDERED_TOKENS_PER_BATCH_MAX) {
        if (cfg.rank == 0) {
            std::fprintf(stderr, "[nccl_ep] %s=%lu ignored (must be 1..%d); using the default\n",
                         var.name, var.value.ul, HT_UNORDERED_TOKENS_PER_BATCH_MAX);
        }
        return false;
    }
    *tokens_per_batch = static_cast<int>(var.value.ul);
    return true;
}

// Unordered HT dispatch: tokens per gin.put. *is_set, when given, tells whether the value came from the variable.
inline int nccl_ep_resolve_unordered_dispatch_tokens_per_batch(const ncclEpEnvConfig& cfg, bool* is_set = nullptr) {
    int tokens_per_batch = 0;
    const bool set =
        nccl_ep_resolve_unordered_tokens_per_batch(cfg, cfg.unordered_dispatch_tokens_per_batch, &tokens_per_batch);
    if (!set) tokens_per_batch = HT_UNORDERED_DISPATCH_TOKENS_PER_BATCH_DEFAULT;
    if (is_set != nullptr) *is_set = set;
    return tokens_per_batch;
}

// Unordered HT combine: tokens per gin.put, as for dispatch.
inline int nccl_ep_resolve_unordered_combine_tokens_per_batch(const ncclEpEnvConfig& cfg, bool* is_set = nullptr) {
    int tokens_per_batch = 0;
    const bool set =
        nccl_ep_resolve_unordered_tokens_per_batch(cfg, cfg.unordered_combine_tokens_per_batch, &tokens_per_batch);
    if (!set) tokens_per_batch = HT_UNORDERED_COMBINE_TOKENS_PER_BATCH_DEFAULT;
    if (is_set != nullptr) *is_set = set;
    return tokens_per_batch;
}

namespace nccl_ep {

inline HtDispatchSchedule ht_dispatch_schedule(int work_tokens, int chunk, int blocks, int lsa_teams) {
    // Cover all chunk sizes produced by the adaptive dispatch policy.
    const bool supported_chunk = chunk >= 32 && chunk <= 256 && (chunk & (chunk - 1)) == 0;
    if (lsa_teams != 1 || work_tokens <= 0 || blocks < 16 || blocks > 64 || !supported_chunk) {
        return HtDispatchSchedule::Coarse;
    }
    const int64_t wave = int64_t{chunk} * blocks;
    if (work_tokens > wave && work_tokens % wave != 0) {
        return HtDispatchSchedule::Redistributed;
    }
    return HtDispatchSchedule::Coarse;
}

class HtDispatchChunkPolicy {
public:
    // An explicit chunk is already resolved and disables automatic selection.
    HtDispatchChunkPolicy(std::optional<int> explicit_chunk, int default_chunk,
                          int num_lsa_teams, int dispatch_num_sms, bool supported_layout)
        : default_chunk_(explicit_chunk.value_or(default_chunk)), dispatch_num_sms_(0) {
        // RDMA keeps the group chunk to preserve shared buffer and signal strides.
        // Other guards bound the validated tuning scope, not hardware support.
        if (supported_layout && !explicit_chunk.has_value() &&
            num_lsa_teams == 1 &&
            (default_chunk == 64 || default_chunk == 128 || default_chunk == 256) &&
            dispatch_num_sms >= 16 && dispatch_num_sms <= 64) {
            dispatch_num_sms_ = dispatch_num_sms;
        }
    }

    // Reserve scratch for any selection, independent of the current batch size.
    int minimum() const { return dispatch_num_sms_ != 0 ? 32 : default_chunk_; }

    int select(int num_tokens) const {
        if (dispatch_num_sms_ == 0 || num_tokens <= 32) return default_chunk_;
        // Target one chunk per CTA without increasing the group fallback.
        for (int chunk = 32; chunk < default_chunk_; chunk *= 2) {
            if (num_tokens <= chunk * dispatch_num_sms_) return chunk;
        }
        return default_chunk_;
    }

private:
    int default_chunk_;
    int dispatch_num_sms_;
};

// Message the combine-push launcher logs once per hidden size for the
// NCCL_EP_HT_COMBINE_PUSH_CHUNK_SIZE override: kInvalid warns about a malformed
// value, kExplicitWidth reports an accepted nonzero one, kNone logs nothing (unset or 0).
enum class CombinePushChunkMessage { kNone, kInvalid, kExplicitWidth };

struct CombinePushChunkResolution {
    int requested_int4;             // chunk width (int4) before tile rounding; 0 is the whole row
    CombinePushChunkMessage message;
};

// Chunk width of the last combine-push launch, for tests: int4 after tile rounding, the
// architecture it was resolved for, its load-ring depth (0: no ring), whether it stored chunks directly, and whether
// it launched as a PDL dependent.
struct CombinePushLaunch {
    int chunk_int4;
    unsigned int device_sm;
    int ring;
    bool direct_store;
    bool use_pdl;
};

// Resolve the expert-major combine-push chunk width (int4) before tile rounding.
// NCCL_EP_HT_COMBINE_PUSH_CHUNK_SIZE (in hidden elements, scaled by elem_bytes) wins:
// 0 forces the whole row, a positive value rounds up to whole tiles, and an empty or
// malformed value falls back to the arch/EP default (one tile on Rubin, whole row from
// EP16 elsewhere).
inline CombinePushChunkResolution resolve_combine_push_chunk(
    unsigned int device_sm, int ep_size, int elem_bytes, const std::string& env_value) {
    constexpr int kOneTile = 1;  // rounds up to one tile in combine_push_chunk_size
    const int auto_default = ht_combine_push_default_whole_row(device_sm, ep_size) ? 0 : kOneTile;
    if (env_value.empty()) {
        return {auto_default, CombinePushChunkMessage::kNone};
    }
    char* end = nullptr;
    const long elems = std::strtol(env_value.c_str(), &end, 10);
    if (end == env_value.c_str() || *end != '\0' || elems < 0 ||
        elems > std::numeric_limits<int>::max() / 4) {
        return {auto_default, CombinePushChunkMessage::kInvalid};
    }
    if (elems == 0) {
        return {0, CombinePushChunkMessage::kNone};
    }
    const int int4s = static_cast<int>((elems * elem_bytes + 15) / 16);
    return {int4s, CombinePushChunkMessage::kExplicitWidth};
}

} // namespace nccl_ep
