/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "device/ht_ep_configs.cuh"

namespace nccl_ep {

inline constexpr unsigned int kHtLargeBatchTokens = 8192;
inline constexpr int kHtCombinePushWholeRowEpSize = 16;
// Rubin is SM107. A numeric >= comparison also matches Blackwell SM110/120/121.
inline constexpr unsigned int kHtRubinSm = 107;
inline constexpr unsigned int kHtBlackwellSm = 100;
inline constexpr unsigned int kHtBlackwellUltraSm = 103;

// AUTO SM budgets of one HT GIN protocol and architecture. Explicit overrides take precedence.
struct HtSmDefaults {
    unsigned int flat_dispatch;
    unsigned int flat_combine;
    unsigned int flat_combine_large_batch;  // max_dispatch_tokens_per_rank >= kHtLargeBatchTokens
    unsigned int expert_major_dispatch;
    unsigned int expert_major_combine;
};

inline constexpr HtSmDefaults kHtOrderedSmDefaults{16, 16, 32, 24, 24};
inline constexpr HtSmDefaults kHtOrderedRubinSmDefaults{16, 16, 32, 32, 32};
inline constexpr HtSmDefaults kHtUnorderedSmDefaults{16, 16, 16, 16, 16};

constexpr HtSmDefaults ht_sm_defaults(unsigned int device_sm, bool unordered) {
    if (unordered) {
        return kHtUnorderedSmDefaults;
    }
    return device_sm == kHtRubinSm ? kHtOrderedRubinSmDefaults : kHtOrderedSmDefaults;
}

constexpr unsigned int ht_flat_combine_default_sms(
    const HtSmDefaults& defaults, unsigned int max_dispatch_tokens_per_rank) {
    return max_dispatch_tokens_per_rank >= kHtLargeBatchTokens ? defaults.flat_combine_large_batch
                                                               : defaults.flat_combine;
}

// Widest dispatch grid over both layouts and passes; sizes resources shared by all of them.
constexpr unsigned int ht_dispatch_sms_capacity(
    unsigned int fwd_dispatch, unsigned int fwd_flat_dispatch,
    unsigned int bwd_dispatch, unsigned int bwd_flat_dispatch) {
    const unsigned int fwd = fwd_dispatch > fwd_flat_dispatch ? fwd_dispatch : fwd_flat_dispatch;
    const unsigned int bwd = bwd_dispatch > bwd_flat_dispatch ? bwd_dispatch : bwd_flat_dispatch;
    return fwd > bwd ? fwd : bwd;
}

// Whole-row push-combine default: never on Rubin (SM107), else from EP16.
constexpr bool ht_combine_push_default_whole_row(unsigned int device_sm, int ep_size) {
    if (device_sm == kHtRubinSm) {
        return false;
    }
    return ep_size >= kHtCombinePushWholeRowEpSize;
}

// Combine-push load ring: measured faster on Rubin (SM107) only.
constexpr bool ht_combine_push_ring_enabled(unsigned int device_sm) {
    return device_sm == kHtRubinSm;
}

// Combine-push store of a group: AUTO keeps its team and chunk rule (combine_push_direct_store) on Blackwell
// (SM100, SM103) and Rubin (SM107), where the direct store was measured, and is the TMA store elsewhere.
constexpr CombinePushStore ht_combine_push_store(CombinePushStore requested, unsigned int device_sm) {
    if (requested != CombinePushStore::kAuto || device_sm == kHtBlackwellSm || device_sm == kHtBlackwellUltraSm ||
        device_sm == kHtRubinSm) {
        return requested;
    }
    return CombinePushStore::kTma;
}

} // namespace nccl_ep
