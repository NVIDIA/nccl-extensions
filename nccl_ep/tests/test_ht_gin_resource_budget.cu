/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Host checks of the unordered HT GIN resource budget (kHtUnorderedGinResourceBudget): the ids per context it
// allows, and the smallest tokens per batch that keeps a phase within them.
#include <gtest/gtest.h>
#include "device/ht/unordered/ht_gin_batch.cuh"

using namespace nccl_ep::ht;

// contexts x (fixed + ids per context) stays within kHtUnorderedGinResourceBudget, and one more id per context
// would not.
TEST(HtGinResourceBudget, MaxIdsPerContext) {
    for (int contexts = 2; contexts <= 129; ++contexts) {
        const int ids = unordered_gin_max_ids_per_ctx(contexts);
        if (ids < 0) continue;
        EXPECT_LE(contexts * (kHtUnorderedGinFixedResourcesPerCtx + ids), kHtUnorderedGinResourceBudget) << contexts;
        EXPECT_GT(contexts * (kHtUnorderedGinFixedResourcesPerCtx + ids + 1), kHtUnorderedGinResourceBudget)
            << contexts;
    }
    // 8, 12, 16, 24, 32 SMs at 2 pipelines: 17, 25, 33, 49, 65 contexts.
    EXPECT_EQ(unordered_gin_max_ids_per_ctx(17), 23);
    EXPECT_EQ(unordered_gin_max_ids_per_ctx(25), 15);
    EXPECT_EQ(unordered_gin_max_ids_per_ctx(33), 11);
    EXPECT_EQ(unordered_gin_max_ids_per_ctx(49), 6);
    EXPECT_EQ(unordered_gin_max_ids_per_ctx(65), 4);
}

// min_tokens_per_batch is the smallest batch whose ids per context (as init_ht_internode sizes them) fit max_ids.
TEST(HtGinResourceBudget, MinTokensPerBatch) {
    const auto check = [](bool shared, int tokens, int channels, int remote_teams, int ctx_per_channel, int max_ids) {
        const auto ids_per_ctx = [&](int b) {
            return shared ? signals_per_ctx<true>(tokens, channels, b, remote_teams, ctx_per_channel)
                          : signals_per_ctx<false>(tokens, channels, b, remote_teams, ctx_per_channel);
        };
        const int b = shared
            ? min_tokens_per_batch<true>(tokens, channels, max_ids, remote_teams, ctx_per_channel)
            : min_tokens_per_batch<false>(tokens, channels, max_ids, remote_teams, ctx_per_channel);
        if (max_ids / (shared ? 1 : remote_teams) < 1) {
            EXPECT_EQ(b, -1);
            return;
        }
        ASSERT_GE(b, 1);
        EXPECT_LE(ids_per_ctx(b), max_ids)
            << tokens << " " << channels << " " << remote_teams << " " << ctx_per_channel;
        if (b > 1) {
            EXPECT_GT(ids_per_ctx(b - 1), max_ids)
                << tokens << " " << channels << " " << remote_teams << " " << ctx_per_channel;
        }
    };
    for (int tokens : {64, 1000, 4096, 8192, 16384, 22528, 65536, 131072}) {
        for (int channels : {8, 16, 24, 32, 48, 64}) {
            for (int remote_teams : {1, 3}) {
                for (int ctx_per_channel : {1, 2, 3}) {
                    for (int max_ids = 0; max_ids <= 40; ++max_ids) {
                        check(false, tokens, channels, remote_teams, ctx_per_channel, max_ids);
                        check(true, tokens, channels, remote_teams, ctx_per_channel, max_ids);
                    }
                }
            }
        }
    }
    // 65536 tokens at 16 SMs, 33 contexts: dispatch runs on 32 channels; combine runs on 16 channels over 2
    // contexts each.
    EXPECT_EQ(min_tokens_per_batch<true>(65536, 32, unordered_gin_max_ids_per_ctx(33), 1, 1), 187);
    EXPECT_EQ(min_tokens_per_batch<true>(65536, 16, unordered_gin_max_ids_per_ctx(33), 1,
                                         nccl_ep::ht_dense::combine_ctx_per_channel(32, 16)),
              187);
}
