/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdlib>
#include <string>

namespace nccl_ep {

// Host selection of the expert-major push-combine variant (the kPV template argument of
// ht_ep::combine_push; the bit layout is documented next to ht_ep::kCombinePushPvMaxRing).
// pv == 0 is the unchanged kernel: that is the result whenever every knob is unset.
inline constexpr int kCombinePushPvMaxRingHost = 8;

// What launch_combine_push already chose for this push, before the variant knobs are read.
struct CombinePushPvShape {
    bool flat = false;
    bool mxfp8 = false;
    int num_chunks = 1;        // chunks per row (combine_push_num_chunks)
    bool signaled = false;     // a signaled (chunk-major) push, split or not
    bool direct_store = false; // the row is stored int4 by int4 to the peer (combine_push_direct_store)
    int gather_ring = 0;       // depth of the TMA load ring of the gather (combine_push_ring_depth)
    int lanes = 32;            // lanes per slot (combine_push_group_threads)
};

struct CombinePushPv {
    int ring = 1;        // per-warp chunk push ring depth (1 = no push ring)
    bool relay = false;  // n == 1 rows TMA-load -> TMA-push through the push ring
    int la = 0;          // relay load lookahead in chunks, 0 = ring depth - 1
    bool order = false;  // phased (strided, rank-rotated) slot order
    int bits = 0;        // the kPV template argument
};

// env(name) returns the variable's value, or an empty string if it is unset.
//   NCCL_EP_HT_COMBINE_PUSH_RING=<2..8>, NCCL_EP_HT_COMBINE_PUSH_RELAY=1,
//   NCCL_EP_HT_COMBINE_PUSH_RELAY_LA=<k>, NCCL_EP_HT_COMBINE_PUSH_ORDER=0|1
// All four apply only to an unsignaled expert-major BF16/caller-dtype push with one warp per slot. Flat, MXFP8
// (whole-row), signaled (chunk-major claim) and narrow-slot pushes ignore them.
// RING, RELAY and RELAY_LA also need more than one chunk per row, the TMA store (not the direct store) and no gather
// load ring: these push from the smem chunk buffers that the direct store skips, and the gather ring already holds
// those buffers. ORDER applies at any chunking; it defaults to on with RELAY, off otherwise.
template <typename Env>
CombinePushPv combine_push_select_pv(const CombinePushPvShape& shape, Env&& env) {
    auto env_int = [&](const char* name, int dflt) {
        const std::string v = env(name);
        if (v.empty()) return dflt;
        return static_cast<int>(std::strtol(v.c_str(), nullptr, 10));
    };
    CombinePushPv pv;
    const bool pv_ok = !shape.flat && !shape.mxfp8 && !shape.signaled && shape.lanes == 32;
    const bool ring_ok = pv_ok && shape.num_chunks > 1 && !shape.direct_store && shape.gather_ring == 0;
    pv.ring = ring_ok ? env_int("NCCL_EP_HT_COMBINE_PUSH_RING", 1) : 1;
    if (pv.ring < 1) pv.ring = 1;
    if (pv.ring > kCombinePushPvMaxRingHost) pv.ring = kCombinePushPvMaxRingHost;
    pv.relay = ring_ok && pv.ring >= 2 && env_int("NCCL_EP_HT_COMBINE_PUSH_RELAY", 0) != 0;
    pv.la = pv.relay ? env_int("NCCL_EP_HT_COMBINE_PUSH_RELAY_LA", 0) : 0;
    if (pv.la < 0 || pv.la >= pv.ring) pv.la = 0;
    pv.order = pv_ok && env_int("NCCL_EP_HT_COMBINE_PUSH_ORDER", pv.relay ? 1 : 0) != 0;
    pv.bits = ((pv.ring - 1) << 4) | (pv.relay ? (1 << 9) : 0) | (pv.order ? (1 << 10) : 0) | (pv.la << 12);
    return pv;
}

}  // namespace nccl_ep
