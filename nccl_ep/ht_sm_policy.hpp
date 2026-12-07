/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "device/ht_ep_configs.cuh"

namespace nccl_ep {

inline constexpr unsigned int kHtFlatDefaultSms = 16;
inline constexpr unsigned int kHtExpertMajorDefaultSms = 24;
inline constexpr unsigned int kHtRubinExpertMajorSms = 32;
inline constexpr unsigned int kHtFlatCombineLargeBatchSms = 32;
inline constexpr unsigned int kHtLargeBatchTokens = 8192;
inline constexpr int kHtCombinePushWholeRowEpSize = 16;
inline constexpr unsigned int kHtRubinSm = 107;
inline constexpr unsigned int kHtBlackwellSm = 100;
inline constexpr unsigned int kHtBlackwellUltraSm = 103;

// Rubin is SM107. A numeric >= comparison also matches Blackwell SM110/120/121.
constexpr unsigned int ht_default_comm_sms(unsigned int device_sm, bool expert_major) {
    if (expert_major && device_sm == kHtRubinSm) {
        return kHtRubinExpertMajorSms;
    }
    return expert_major ? kHtExpertMajorDefaultSms : kHtFlatDefaultSms;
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

constexpr unsigned int ht_flat_combine_default_sms(unsigned int max_dispatch_tokens_per_rank) {
    if (max_dispatch_tokens_per_rank >= kHtLargeBatchTokens) {
        return kHtFlatCombineLargeBatchSms;
    } else {
        return kHtFlatDefaultSms;
    }
}

} // namespace nccl_ep
