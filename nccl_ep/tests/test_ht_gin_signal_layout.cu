/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <gtest/gtest.h>
#include <set>
#include <utility>
#include <vector>
#include "device/ht/ht_gin_signal_layout.cuh"
#include "device/ht/unordered/ht_gin_batch.cuh"

using namespace ht_gin_signals;

namespace {

// Walk every chunk each sender channel owns and check that it lands exactly once, on the
// context the sender signals on, and that the receiver sees the same context.
template <typename ReceiverSignal>
void check_layout(int teams, int num_chunks, int max_chunks, int blocks, int warps, ReceiverSignal receiver) {
    const int channels = blocks * warps;
    std::vector<int> owner(num_chunks, -1);
    std::set<std::pair<int, unsigned>> ids;
    for (int block = 0; block < blocks; ++block) {
        for (int warp = 0; warp < warps; ++warp) {
            const int channel = gin_warp_channel(block, warp, warps);
            const int ctx = gin_channel_ctx(channel, channels);
            const int n = gin_channel_num_chunks(channel, channels, num_chunks);
            for (int k = 0; k < n; ++k) {
                const int cidx = gin_chunk_at(channel, k, channels);
                ASSERT_LT(cidx, num_chunks);
                ASSERT_EQ(owner[cidx], -1) << "chunk " << cidx << " sent twice";
                owner[cidx] = channel;
                EXPECT_EQ(gin_chunk_channel(cidx, channels), channel);
                EXPECT_EQ(gin_chunk_ordinal(cidx, channels), k);
                for (const gin_chunk_signal_t& s : receiver(cidx, channels)) {
                    EXPECT_EQ(s.ctx_idx, ctx) << "chunk " << cidx;
                    EXPECT_LT(s.sig_id, static_cast<unsigned>(gin_signals_per_phase(teams, max_chunks, channels)));
                    EXPECT_TRUE(ids.insert({s.ctx_idx, s.sig_id}).second)
                        << "ctx " << s.ctx_idx << " id " << s.sig_id << " used twice";
                }
            }
        }
    }
    for (int cidx = 0; cidx < num_chunks; ++cidx) EXPECT_NE(owner[cidx], -1) << "chunk " << cidx << " never sent";
}

}  // namespace

TEST(HtGinSignalLayout, Dispatch) {
    for (int teams : {2, 3, 4, 8}) {
        for (int max_chunks : {1, 3, 4, 17, 64, 128}) {
            for (int blocks : {1, 2, 3, 16, 24}) {
                const int warps = NCCL_EP_HT_DISPATCH_N2N_WARPS;
                // Each receiver team waits on one signal per (source team, chunk).
                for (int dst = 0; dst < teams; ++dst) {
                    auto receiver = [&](int cidx, int channels) {
                        std::vector<gin_chunk_signal_t> v;
                        for (int src = 0; src < teams; ++src)
                            if (src != dst)
                                v.push_back(gin_dispatch_chunk_signal(src, dst, cidx, max_chunks, channels, 0));
                        return v;
                    };
                    check_layout(teams, max_chunks, max_chunks, blocks, warps, receiver);
                }
            }
        }
    }
}

TEST(HtGinSignalLayout, DispatchSharedAcrossLsaTeams) {
    for (int teams : {2, 3, 4, 8}) {
        for (int max_chunks : {1, 3, 4, 17, 64, 128}) {
            for (int blocks : {1, 2, 3, 16, 24}) {
                const int warps = NCCL_EP_HT_DISPATCH_N2N_WARPS;
                // Every source team's chunk cidx lands on one id, within the ids of one source team.
                for (int dst = 0; dst < teams; ++dst) {
                    auto receiver = [&](int cidx, int channels) {
                        const int first_source_team = dst == 0 ? 1 : 0;
                        const gin_chunk_signal_t shared_signal =
                            gin_dispatch_chunk_signal<true>(first_source_team, dst, cidx, max_chunks, channels, 0);
                        for (int source_team = 0; source_team < teams; ++source_team) {
                            if (source_team == dst) continue;
                            const gin_chunk_signal_t source_signal =
                                gin_dispatch_chunk_signal<true>(source_team, dst, cidx, max_chunks, channels, 0);
                            EXPECT_EQ(source_signal.ctx_idx, shared_signal.ctx_idx);
                            EXPECT_EQ(source_signal.sig_id, shared_signal.sig_id);
                        }
                        return std::vector<gin_chunk_signal_t>{shared_signal};
                    };
                    check_layout(/*teams=*/2, max_chunks, max_chunks, blocks, warps, receiver);
                }
            }
        }
    }
}

TEST(HtGinSignalLayout, Combine) {
    for (int teams : {2, 3, 4, 8}) {
        for (int max_chunks : {1, 3, 4, 17, 64, 128}) {
            for (int blocks : {1, 2, 3, 16, 32}) {
                // One channel per CTA over the wire index g, (teams - 1) * max_chunks in total.
                auto receiver = [](int g, int channels) {
                    return std::vector<gin_chunk_signal_t>{gin_combine_chunk_signal(g, channels, 0)};
                };
                check_layout(teams, (teams - 1) * max_chunks, max_chunks, blocks, 1, receiver);
            }
        }
    }
}

// Unordered combine: block b puts its batch g to each remote team on the block's context g % gin_ctx_per_channel,
// gin_channel_ctx(g * blocks + b, blocks * gin_ctx_per_channel). Every batch a receiver waits on gets a (context,
// id) within the data contexts and signals_per_ctx: one per (sending team, block, batch) with separate ids, or one
// per (block, batch) that every sending team adds to with shared ids.
TEST(HtGinSignalLayout, UnorderedCombineRoundRobin) {
    using nccl_ep::ht::signals_per_ctx;
    using nccl_ep::ht_dense::batches_per_channel;
    using nccl_ep::ht_dense::combine_ctx_per_channel;
    using nccl_ep::ht_dense::tokens_per_channel;
    const auto batch_signal = [](bool shared, int src, int dst, int gcidx, int max_batches, int contexts) {
        return shared ? gin_dispatch_chunk_signal<true>(src, dst, gcidx, max_batches, contexts, 0)
                      : gin_dispatch_chunk_signal<false>(src, dst, gcidx, max_batches, contexts, 0);
    };
    const auto ids_per_ctx_for = [](bool shared, int tokens, int blocks, int tokens_per_batch, int remote_teams,
                                    int gin_ctx_per_channel) {
        return static_cast<unsigned>(
            shared ? signals_per_ctx<true>(tokens, blocks, tokens_per_batch, remote_teams, gin_ctx_per_channel)
                   : signals_per_ctx<false>(tokens, blocks, tokens_per_batch, remote_teams, gin_ctx_per_channel));
    };
    for (bool shared : {false, true}) {
        for (int teams : {2, 4, 8}) {
            for (int tokens : {2500, 8192}) {
                for (int tokens_per_batch : {8, 64}) {
                    for (int blocks : {1, 3, 16}) {
                        for (int gin_ctx_cnt : {blocks, 32}) {
                            const int gin_ctx_per_channel = combine_ctx_per_channel(gin_ctx_cnt, blocks);
                            const int contexts = blocks * gin_ctx_per_channel;
                            const int batches =
                                batches_per_channel(tokens_per_channel(tokens, blocks), tokens_per_batch);
                            const unsigned ids_per_ctx = ids_per_ctx_for(shared, tokens, blocks, tokens_per_batch,
                                                                         teams - 1, gin_ctx_per_channel);
                            for (int dst = 0; dst < teams; ++dst) {
                                std::set<std::pair<int, unsigned>> ids;
                                for (int src = 0; src < teams; ++src) {
                                    if (src == dst) continue;
                                    std::set<std::pair<int, unsigned>> source_ids;
                                    for (int b = 0; b < blocks; ++b) {
                                        for (int g = 0; g < batches; ++g) {
                                            const gin_chunk_signal_t s =
                                                batch_signal(shared, src, dst, g * blocks + b, batches * blocks,
                                                             contexts);
                                            ASSERT_EQ(s.ctx_idx,
                                                      gin_channel_ctx((g % gin_ctx_per_channel) * blocks + b,
                                                                      contexts));
                                            ASSERT_LT(s.ctx_idx, NCCL_EP_HT_RESERVED_GIN_GPU_CTXS + gin_ctx_cnt);
                                            ASSERT_LT(s.sig_id, ids_per_ctx);
                                            ASSERT_TRUE(source_ids.insert({s.ctx_idx, s.sig_id}).second)
                                                << "ctx " << s.ctx_idx << " id " << s.sig_id << " used twice";
                                            ids.insert({s.ctx_idx, s.sig_id});
                                        }
                                    }
                                }
                                ASSERT_EQ(ids.size(), static_cast<size_t>((shared ? 1 : teams - 1) * blocks * batches));
                            }
                        }
                    }
                }
            }
        }
    }
    // 2 nodes, 8192 tokens, 16 blocks, batch 32: 16 batches per channel. Over 32 data contexts each
    // context carries 8 of them; over 16, all 16.
    EXPECT_EQ(signals_per_ctx<false>(8192, 16, 32, 1, combine_ctx_per_channel(32, 16)), 8);
    EXPECT_EQ(signals_per_ctx<false>(8192, 16, 32, 1, combine_ctx_per_channel(16, 16)), 16);
}
