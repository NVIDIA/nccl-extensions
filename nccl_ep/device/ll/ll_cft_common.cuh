/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <cstdint>

namespace nccl_ep { namespace ll {
// Definitions the host and the LL CFT dispatch kernels share.

// Unused top-k rows fill state of the compact counted LSA-CFT dispatch
// kernel: two 64-bit words per source rank, owned by the group
// ([numRanks][kCftUnusedTopkRowsFillWords]). The unused rows are the rows of
// a source's region in the top-k expert ID output from the source's token
// count up to the capacity; they are overwritten with -1.
// The receive lane that owns a source's count hands that fill to the
// tail-fill CTAs (lsaCftRequestTailFill / lsaCftTailFillCta): the count word
// is the source's live row count, the request word holds one bit per
// tail-fill CTA that has not finished its slice yet. Both are zero between
// kernels.
// Second use: recording the live rows of a wide source. A compact launch has
// one CTA per local token, so its receive groups are sized for sources about
// as large as this rank. A source that delivers many more rows (a larger
// compact batch, or a general-kernel source of up to the output extent) sets
// kCftUnusedTopkRowsFillRecordFlag in the count word: every tail-fill CTA
// then also records its slice of that source's live rows, from compact
// headers or, with kCftUnusedTopkRowsFillOrdinaryFlag, ordinary ones.
// The headers are in the parity copy of the dispatch, the bank of its LL
// epoch. A tail-fill CTA need not have read that epoch, so the record request
// names the copy: kCftUnusedTopkRowsFillBankFlag is set for copy 1. The
// requesting lane has read the epoch and acquired the headers.
constexpr int kCftUnusedTopkRowsFillWords = 2;
constexpr int kCftUnusedTopkRowsFillCountWord = 0;
constexpr int kCftUnusedTopkRowsFillRequestWord = 1;
constexpr uint64_t kCftUnusedTopkRowsFillRecordFlag = 1ull << 32;
constexpr uint64_t kCftUnusedTopkRowsFillOrdinaryFlag = 1ull << 33;
constexpr uint64_t kCftUnusedTopkRowsFillBankFlag = 1ull << 34;
}} // namespace nccl_ep::ll
