/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Host-only checks of the expert-major push-combine variant selection (no GPU).
// The regression check: with every knob unset, pv must be 0, which selects the unchanged kernel.
#include <gtest/gtest.h>
#include <map>
#include <string>
#include "ht_combine_push_pv.hpp"

using nccl_ep::CombinePushPv;
using nccl_ep::CombinePushPvShape;

namespace {
// The TMA-store, LDG-gather, one-warp-slot unsignaled push that the variants target.
CombinePushPvShape em(int num_chunks, bool flat = false, bool mxfp8 = false) {
    CombinePushPvShape shape;
    shape.flat = flat;
    shape.mxfp8 = mxfp8;
    shape.num_chunks = num_chunks;
    return shape;
}
template <typename Env>
CombinePushPv select(const CombinePushPvShape& shape, const Env& env) {
    return nccl_ep::combine_push_select_pv(shape, env);
}
}  // namespace

namespace {

struct FakeEnv {
    std::map<std::string, std::string> vars;
    std::string operator()(const char* name) const {
        auto it = vars.find(name);
        return it == vars.end() ? std::string() : it->second;
    }
};

const FakeEnv kUnset{};
const FakeEnv kAllSet{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "6"},
                       {"NCCL_EP_HT_COMBINE_PUSH_RELAY", "1"},
                       {"NCCL_EP_HT_COMBINE_PUSH_RELAY_LA", "3"},
                       {"NCCL_EP_HT_COMBINE_PUSH_ORDER", "1"}}};

void expect_unchanged(const CombinePushPv& pv) {
    EXPECT_EQ(pv.bits, 0);
    EXPECT_EQ(pv.ring, 1);
    EXPECT_FALSE(pv.relay);
    EXPECT_EQ(pv.la, 0);
    EXPECT_FALSE(pv.order);
}

}  // namespace

// Every knob unset: pv == 0 for every push kind and chunk count.
TEST(HtCombinePushPv, UnsetSelectsUnchangedKernel) {
    for (bool flat : {false, true}) {
        for (bool mxfp8 : {false, true}) {
            for (int num_chunks : {1, 2, 7, 64}) {
                SCOPED_TRACE(testing::Message() << "flat " << flat << " mxfp8 " << mxfp8 << " chunks " << num_chunks);
                expect_unchanged(select(em(num_chunks, flat, mxfp8), kUnset));
            }
        }
    }
}

// Knobs set to an empty string count as unset.
TEST(HtCombinePushPv, EmptyValueIsUnset) {
    const FakeEnv empty{{{"NCCL_EP_HT_COMBINE_PUSH_RING", ""},
                         {"NCCL_EP_HT_COMBINE_PUSH_RELAY", ""},
                         {"NCCL_EP_HT_COMBINE_PUSH_RELAY_LA", ""},
                         {"NCCL_EP_HT_COMBINE_PUSH_ORDER", ""}}};
    expect_unchanged(select(em(7, false, false), empty));
}

// Flat and MXFP8 pushes ignore every knob.
TEST(HtCombinePushPv, FlatAndMxfp8IgnoreKnobs) {
    for (int num_chunks : {1, 7}) {
        expect_unchanged(select(em(num_chunks, true, false), kAllSet));
        expect_unchanged(select(em(num_chunks, false, true), kAllSet));
        expect_unchanged(select(em(num_chunks, true, true), kAllSet));
    }
}

// Knob values that switch nothing on keep pv == 0.
TEST(HtCombinePushPv, NoOpValuesKeepUnchangedKernel) {
    const FakeEnv ring1{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "1"}}};
    const FakeEnv ring0{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "0"}}};
    const FakeEnv relay_no_ring{{{"NCCL_EP_HT_COMBINE_PUSH_RELAY", "1"}}};
    const FakeEnv relay0{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "1"}, {"NCCL_EP_HT_COMBINE_PUSH_RELAY", "0"}}};
    const FakeEnv la_only{{{"NCCL_EP_HT_COMBINE_PUSH_RELAY_LA", "3"}}};
    const FakeEnv order0{{{"NCCL_EP_HT_COMBINE_PUSH_ORDER", "0"}}};
    for (const FakeEnv* env : {&ring1, &ring0, &relay_no_ring, &relay0, &la_only, &order0}) {
        expect_unchanged(select(em(7, false, false), *env));
    }
}

// Single-chunk (whole-row) push: ring and relay do not apply; only ORDER can change the kernel.
TEST(HtCombinePushPv, SingleChunkIgnoresRingAndRelay) {
    const FakeEnv ring_relay{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "6"}, {"NCCL_EP_HT_COMBINE_PUSH_RELAY", "1"}}};
    expect_unchanged(select(em(1, false, false), ring_relay));
    const CombinePushPv pv = select(em(1, false, false), kAllSet);
    EXPECT_EQ(pv.ring, 1);
    EXPECT_FALSE(pv.relay);
    EXPECT_TRUE(pv.order);
    EXPECT_EQ(pv.bits, 1 << 10);
}

// The set case, to pin the bit layout (ring 6, relay, LA 3, order = 0x3650).
TEST(HtCombinePushPv, AllSetBits) {
    const CombinePushPv pv = select(em(7, false, false), kAllSet);
    EXPECT_EQ(pv.ring, 6);
    EXPECT_TRUE(pv.relay);
    EXPECT_EQ(pv.la, 3);
    EXPECT_TRUE(pv.order);
    EXPECT_EQ(pv.bits, (5 << 4) | (1 << 9) | (1 << 10) | (3 << 12));
}

// ORDER defaults to on with RELAY and can be turned off; ring depth is clamped to 8.
TEST(HtCombinePushPv, OrderDefaultAndClamp) {
    const FakeEnv relay{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "4"}, {"NCCL_EP_HT_COMBINE_PUSH_RELAY", "1"}}};
    EXPECT_TRUE(select(em(7, false, false), relay).order);
    FakeEnv relay_order0 = relay;
    relay_order0.vars["NCCL_EP_HT_COMBINE_PUSH_ORDER"] = "0";
    EXPECT_FALSE(select(em(7, false, false), relay_order0).order);
    const FakeEnv deep{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "99"}}};
    EXPECT_EQ(select(em(7, false, false), deep).ring, nccl_ep::kCombinePushPvMaxRingHost);
    const FakeEnv bad_la{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "4"},
                          {"NCCL_EP_HT_COMBINE_PUSH_RELAY", "1"},
                          {"NCCL_EP_HT_COMBINE_PUSH_RELAY_LA", "4"}}};
    EXPECT_EQ(select(em(7, false, false), bad_la).la, 0);
}

// Features of the push that the variants do not serve: every knob is ignored (pv == 0), or only ORDER applies.
TEST(HtCombinePushPv, MainFeaturesIgnoreKnobs) {
    // Signaled (chunk-major claim, split or not) and narrow-slot pushes: all four knobs are ignored.
    CombinePushPvShape signaled = em(7);
    signaled.signaled = true;
    expect_unchanged(select(signaled, kAllSet));
    CombinePushPvShape narrow = em(7);
    narrow.lanes = 16;
    expect_unchanged(select(narrow, kAllSet));
    // Direct store and the gather load ring: no push ring and no relay; only ORDER applies.
    CombinePushPvShape direct = em(7);
    direct.direct_store = true;
    CombinePushPvShape gather = em(7);
    gather.gather_ring = 2;
    for (const CombinePushPvShape* shape : {&direct, &gather}) {
        const FakeEnv ring_relay{{{"NCCL_EP_HT_COMBINE_PUSH_RING", "6"}, {"NCCL_EP_HT_COMBINE_PUSH_RELAY", "1"}}};
        expect_unchanged(select(*shape, ring_relay));
        const CombinePushPv pv = select(*shape, kAllSet);
        EXPECT_EQ(pv.ring, 1);
        EXPECT_FALSE(pv.relay);
        EXPECT_TRUE(pv.order);
        EXPECT_EQ(pv.bits, 1 << 10);
    }
    // Every knob unset: pv == 0 with each feature too.
    for (const CombinePushPvShape* shape : {&signaled, &narrow, &direct, &gather}) {
        expect_unchanged(select(*shape, kUnset));
    }
}
