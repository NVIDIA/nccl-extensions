/*
 * SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#ifndef NCCL_EP_HT_UNORDERED_CHANNEL_CUH_
#define NCCL_EP_HT_UNORDERED_CHANNEL_CUH_

#include "common.hpp"
#include "device/ht_ep_configs.cuh"

namespace nccl_ep {
namespace ht_dense {

// Unordered dispatch and combine: each channel has a sender warp (N2N) and a symmetric receiver warp (G2S).
//
// Example: 8192 tokens, 48 channels, tokens_per_channel = 176, tokens_per_batch = 64 (default):
//
//   channel 0           channel 1           ...   channel 45          channel 46   channel 47
//   token 0..175        token 176..351            token 7920..8095    token 8096..8191     -
//   [ 64 | 64 | 48 ]    [ 64 | 64 | 48 ]          [ 64 | 64 | 48 ]    [ 64 | 32 ]
//     batches 0..2        batches 0..2              batches 0..2        batches 0..1   (empty)
//
// Why the last channel is smaller: each channel's share is rounded up to 16 tokens, so the last channel
// holding tokens can only take the remainder. Here it sends 64 then 32 tokens while the others send
// 64, 64, 48, so it finishes early. That costs a negligible amount of balance.

// Routing map alignment: the dispatch G2S and S2G warps and combine_RED_intra_warp read the routing map
// 16 entries per 16B load from a channel's first token, so every channel starts on a 16-token boundary.
constexpr int kRoutingMapAlignTokens = 16;

// Initial even split, the same for every channel, rounded up to kRoutingMapAlignTokens tokens.
__host__ __device__ constexpr int tokens_per_channel(int num_tokens, int num_channels) {
    return align(ceil_div(num_tokens, num_channels), kRoutingMapAlignTokens);
}

// Tokens a channel actually holds, per the split above. The last channel holding tokens is the
// remainder, and a channel after it can start past the end and carry none. E.g. 8192 tokens over
// 48 channels:
//   channel 0:45 = 176 tokens, channel 46 = 96, channel 47 = 0  (176 * 46 + 96 + 0 = 8192)
__host__ __device__ constexpr int channel_size(int channel_idx, int fix_tokens_per_channel, int num_tokens) {
    const int left = num_tokens - channel_idx * fix_tokens_per_channel;
    if (left <= 0) {
        return 0;
    }
    return left < fix_tokens_per_channel ? left : fix_tokens_per_channel;
}

// Batches a full channel can need.
__host__ __device__ constexpr int batches_per_channel(int fix_tokens_per_channel, int fix_tokens_per_batch) {
    return ceil_div(fix_tokens_per_channel, fix_tokens_per_batch);
}

// GIN data contexts each combine channel puts its batches on, round robin: gin_ctx_cnt / num_channels,
// rounded down, at least 1. E.g. 32 data contexts, 16 channels: 2.
__host__ __device__ constexpr int combine_ctx_per_channel(int gin_ctx_cnt, int num_channels) {
    return gin_ctx_cnt > num_channels ? gin_ctx_cnt / num_channels : 1;
}

// Tokens of one S2D map stage: the S2G warp walks a channel in slices of
// HT_UNORDERED_DISPATCH_TOKENS_PER_BATCH_DEFAULT channel tokens, capped by the channel. The S2G warp
// does not use the tokens per batch, so the stage stays the same size however large the channel or
// the batch gets.
__host__ __device__ constexpr int dispatch_s2d_slice_tokens(int fix_tokens_per_channel) {
    return HT_UNORDERED_DISPATCH_TOKENS_PER_BATCH_DEFAULT < fix_tokens_per_channel
               ? HT_UNORDERED_DISPATCH_TOKENS_PER_BATCH_DEFAULT
               : fix_tokens_per_channel;
}

}  // namespace ht_dense
}  // namespace nccl_ep

#endif  // NCCL_EP_HT_UNORDERED_CHANNEL_CUH_
