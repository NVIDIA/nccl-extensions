/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <type_traits>
#include "nccl_ep.h"
#include "nccl_device.h"
#include "../device_primitives.cuh"
#include "../lamport.cuh"
#include "../ll_ep_adapter.cuh"
#include "ll_common.cuh"
#include "ll_dispatch_recipe.cuh"
#include "ll_dispatch_recv.cuh"
#include "ll_cft_common.cuh"
#include "ll_lsa_primitives.cuh"
#include "ll_mask.cuh"
#include "../ll_ep_cft.cuh"

namespace nccl_ep {
namespace ll {

// Rank-major CFT dispatch; protocol: docs/plc/298-ll-cft-lsa-dispatch/README.md.
constexpr int kLsaCftCtaShift = kLlLsaCftCtaShift;  // packed word: arrivals << 20 | tokens
constexpr unsigned kLsaCftTokenMask = (1u << kLsaCftCtaShift) - 1u;
constexpr int kLsaCftArrivalBits = kLlLsaCftArrivalBits;
constexpr unsigned kLsaCftArrivalMask = (1u << kLsaCftArrivalBits) - 1u;
constexpr unsigned kLsaCftCountedFlag = 1u << 31;  // set by the publishing CTA when this source counts its payload
constexpr int kLsaCftMaxRanks = kLlLsaCftMaxRanks;  // one NCCL LSA team of up to 512 ranks
constexpr int kLsaCftMaxTokWords = kLlLsaCftMaxTokensPerCta / 64;
constexpr int kLsaCftSendPairBarrier = 1;            // counted warp 0 / helper warps (/ one-token publisher) handoff

// The join before the source-wide election or the publication of the counts, in a compact counted launch without a
// count CTA. Warp 1 streams payloads and must not wait for the others, so it only ARRIVES (it takes no part in
// the wait); every other warp waits, and the barrier counts all kNumWarps warps. Every thread has loaded the LL
// epoch at the kernel entry, before it reaches this point, and a barrier arrival orders that load before
// whatever the waiting warps do once the barrier completes: the elected warp advances the epoch only after it,
// so no warp of this CTA, warp 1 included, can read the next epoch and select the other parity bank (receive
// region, byte counters and targets, count words). The cost is one non-blocking arrival in warp 1; warp 0 and
// the other warps wait for warp 1 to arrive, which it does before its first payload instruction.
template <int kNumWarps>
__device__ __forceinline__ void joinSendPairBarrier(int warpId) {
    if (warpId == 1) {
        arriveSmGroup(kLsaCftSendPairBarrier, kNumWarps * 32);
    } else {
        syncSmGroup(kLsaCftSendPairBarrier, kNumWarps * 32);
    }
}
constexpr int kLsaCftCountBarrier = 1;               // count CTA: its counting warps (no send pair there)
constexpr int kLsaCftGroupBarrierBase = 2;            // named barrier id of receive group g = base + g
constexpr int kLsaCftSelfRemoteBarrier = 10;          // counted warp 0/1 payload issue handoff
static_assert(kLsaCftMaxTokWords * 64 == kLlLsaCftMaxTokensPerCta, "token mask words");

// Static shared state of the LSA-CFT send phase, sized by the JIT rank
// template so EP8 pays 160/608 B and EP512 10240/38912 B (one/eight mask words);
// the host adds ll_lsa_cft_routing_smem_bytes to its feasibility check.
// Count cells of one dispatch: the signal bank of the epoch, its offset in the RDMA window and the
// epoch tag (LlSignalWord). The cell of a source holds its packed count word; the self cell is
// written by this rank only.
struct LsaCftCounts {
    LlSignalWord* bank;
    size_t off;
    uint32_t tag;
};

// The packed count word of a source, or zero until the source has published it for this epoch.
__forceinline__ __device__ unsigned lsaCftLoadCount(const LsaCftCounts& cnt, int srcRank) {
    return static_cast<unsigned>(ldSignalRelaxedSys(cnt.bank + srcRank, cnt.tag));
}

// The same from a plain read, for a lane that has already waited for the word.
__forceinline__ __device__ unsigned lsaCftCountWord(const LsaCftCounts& cnt, int srcRank) {
    return static_cast<unsigned>(ll_signal_value(cnt.bank[srcRank], cnt.tag));
}

template <int kMaskWords, int kNumRanks>
struct LsaCftSmem {
    static_assert(kMaskWords == 1 || kMaskWords == 2 || kMaskWords == 4 || kMaskWords == 8,
                  "supported CFT token mask widths");
    static_assert(kNumRanks > 0 && kNumRanks <= kLsaCftMaxRanks, "LSA-CFT routing state covers one LSA team");
    unsigned long long tokMask[kNumRanks][kMaskWords];  // bit j: token j of this CTA goes to rank r
    int base[kNumRanks];   // first slot of this CTA at destination r
    int cnt[kNumRanks];    // tokens of this CTA to destination r
    int off[kNumRanks];    // header-batch offset (in headers) of destination r
};
static_assert(sizeof(LsaCftSmem<1, 8>) == ll_lsa_cft_routing_smem_bytes(8, 1), "host/device routing smem (EP8, one word)");
static_assert(sizeof(LsaCftSmem<2, 8>) == ll_lsa_cft_routing_smem_bytes(8, 2), "host/device routing smem (EP8, two words)");
static_assert(sizeof(LsaCftSmem<4, 8>) == ll_lsa_cft_routing_smem_bytes(8, 4), "host/device routing smem (EP8, four words)");
static_assert(sizeof(LsaCftSmem<8, 8>) == ll_lsa_cft_routing_smem_bytes(8, 8), "host/device routing smem (EP8, eight words)");
static_assert(sizeof(LsaCftSmem<1, 72>) == ll_lsa_cft_routing_smem_bytes(72, 1), "host/device routing smem (EP72, one word)");
static_assert(sizeof(LsaCftSmem<8, kLsaCftMaxRanks>) == ll_lsa_cft_routing_smem_bytes(kLsaCftMaxRanks, 8),
              "host/device routing smem (max ranks, eight words)");

// The counted launch is resource-matched at one CTA per live token. It does
// not need the general path's per-destination token masks, scans, bases, or header
// offsets. Its 16-byte TMA/fabric transport state lives in existing tile-header
// alignment padding rather than static shared memory. The compact public
// header bytes end at byte 48 or 64, transport and route scratch
// follow, and control words live immediately before the payload. This removes
// the counted kernel's dedicated 16-byte static transport request.
static_assert(sizeof(ncclCftSmem) == 16, "compact counted transport state");

// Compact counted routing wire format. Keeping IDs and weights in separate
// planes fits top-6/7 in 48 bytes, top-8 in one 64-byte cache line and top-16
// in 112 bytes. The ordinary rank-major header needs 80 bytes at top-8 and
// 144 at top-16 because each uint16 ID sits in an 8-byte routing entry.
template <int kNumTopk>
struct alignas(16) LsaCftCountedWireHeader {
    static_assert(kNumTopk >= 1 && kNumTopk <= kLlLsaCftCompactMaxTopk,
                  "compact counted wire header supports top-k 1..16");
    int tokenId;
    uint16_t expertIds[kNumTopk];
    float topkWeights[kNumTopk];
};
static_assert(sizeof(LsaCftCountedWireHeader<6>) == 48, "top-6 counted wire header");
static_assert(sizeof(LsaCftCountedWireHeader<7>) == 48, "top-7 counted wire header");
static_assert(sizeof(LsaCftCountedWireHeader<8>) == 64, "top-8 counted wire header");
static_assert(sizeof(LsaCftCountedWireHeader<16>) == 112, "top-16 counted wire header");
#define NCCL_EP_LSA_CFT_HDR_AGREES(k)                                                     \
    static_assert(sizeof(LsaCftCountedWireHeader<k>) == ll_lsa_cft_counted_wire_header_bytes(k), \
                  "host/device counted header agreement")
NCCL_EP_LSA_CFT_HDR_AGREES(1);  NCCL_EP_LSA_CFT_HDR_AGREES(2);  NCCL_EP_LSA_CFT_HDR_AGREES(3);
NCCL_EP_LSA_CFT_HDR_AGREES(4);  NCCL_EP_LSA_CFT_HDR_AGREES(5);  NCCL_EP_LSA_CFT_HDR_AGREES(6);
NCCL_EP_LSA_CFT_HDR_AGREES(7);  NCCL_EP_LSA_CFT_HDR_AGREES(8);  NCCL_EP_LSA_CFT_HDR_AGREES(9);
NCCL_EP_LSA_CFT_HDR_AGREES(10); NCCL_EP_LSA_CFT_HDR_AGREES(11); NCCL_EP_LSA_CFT_HDR_AGREES(12);
NCCL_EP_LSA_CFT_HDR_AGREES(13); NCCL_EP_LSA_CFT_HDR_AGREES(14); NCCL_EP_LSA_CFT_HDR_AGREES(15);
NCCL_EP_LSA_CFT_HDR_AGREES(16);
#undef NCCL_EP_LSA_CFT_HDR_AGREES

// Routing weights are FP32 in both wire headers; the output tensor has the
// caller's weight type. The cache-bypassing store exists for 4-byte values.
template <typename WeightT>
__forceinline__ __device__ void lsaCftStoreWeight(WeightT* dst, float weight) {
    if constexpr (sizeof(WeightT) == sizeof(float)) {
        st_na_global(dst, weight);
    } else {
        *dst = static_cast<WeightT>(weight);
    }
}

// A conditional expression containing sizeof(CompactHeader<kNumTopk>) still
// instantiates that type on the generic path. Keep the branches discarded at
// template instantiation instead, so top-k values beyond the compact range
// never instantiate the compact layout.
template <int kNumTopk, bool kCompactCountedHeader>
__host__ __device__ constexpr size_t lsaCftWireHeaderBytes() {
    if constexpr (kCompactCountedHeader) {
        return sizeof(LsaCftCountedWireHeader<kNumTopk>);
    } else {
        return get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(kNumTopk);
    }
}
static_assert(lsaCftWireHeaderBytes<24, false>() ==
                  get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(24),
              "a top-k beyond the compact range must not instantiate the compact header");

// Participants: complete helper warps. Deduplicate every token of this CTA by destination
// rank. list[j*K + pos] = rank, nd[j] = number of distinct destinations, and
// tokMask[r] gets bit j. tokMask must be zero on entry.
template <int kNumTopk, typename TopkIdxT, int kMaskWords, int kRanks>
__forceinline__ __device__ void lsaCftPreprocess(
    const TopkIdxT* inTopkIdx, int numTokens, int numSms, int smId, int nTok, int numLocalExperts,
    int helperIdx, int numHelpers, int laneId, int* list, int* nd, LsaCftSmem<kMaskWords, kRanks>& cs) {
    for (int j = helperIdx; j < nTok; j += numHelpers) {
        const int tok = smId + j * numSms;
        int rank = -1;
        if (laneId < kNumTopk) {
            const int e = static_cast<int>(ld_read_only_global(inTopkIdx + static_cast<size_t>(tok) * kNumTopk + laneId));
            rank = getExpertRankIdx(e, numLocalExperts);
        }
        const unsigned same = __match_any_sync(0xffffffffu, rank);
        const bool win = rank >= 0 && laneId == (__ffs(same) - 1);
        const unsigned winMask = __ballot_sync(0xffffffffu, win);
        if (win) {
            const int pos = __popc(winMask & ((1u << laneId) - 1u));
            list[j * kNumTopk + pos] = rank;
            atomic_or_relaxed_shared(&cs.tokMask[rank][::nccl_ep::bit_word(j)], 1ull << (j & 63));
        }
        if (laneId == 0) {
            nd[j] = __popc(winMask);
        }
    }
}

// Participants: complete warp 0, after barrier A publishes helper writes.
// Owns base/cnt/off; the trailing warp barrier publishes them within warp 0.
// Helper header writers require the additional CTA reservation barrier.
template <int kMaskWords, int kRanks>
__forceinline__ __device__ void lsaCftReserve(
    LsaCftSmem<kMaskWords, kRanks>& cs, int* rankSentCnt, int numRanks, int laneId) {
    // Warp-uniform loop over 32-rank chunks: every lane joins every shuffle.
    int carry = 0;  // header-batch offset of the first rank of this chunk
    for (int q = 0; q < numRanks; q += 32) {
        const int r = q + laneId;
        const bool active = r < numRanks;
        int cnt = 0;
        if (active) {
#pragma unroll
            for (int w = 0; w < kMaskWords; ++w) {
                cnt += __popcll(cs.tokMask[r][w]);
            }
        }
        // Inclusive scan of cnt within the chunk (for the header-batch offsets).
        int incl = cnt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, incl, d);
            if (laneId >= d) {
                incl += up;
            }
        }
        const int chunkTotal = __shfl_sync(0xffffffffu, incl, 31);
        if (active) {
            cs.cnt[r] = cnt;
            cs.off[r] = carry + incl - cnt;
            cs.base[r] = cnt != 0 ? atomic_add_relaxed_global(rankSentCnt + r, cnt) : 0;
        }
        carry += chunkTotal;
    }
    __syncwarp();
}

// Participants: the complete elected publisher warp. It has acquired all
// reservations and one publisher owns each remote word. The words carry the
// epoch tag, so the bank needs no preparation.
// Uncounted sources must also acquire completed sends before publishing.
template <bool kUnitCountMask = false>
__forceinline__ __device__ void lsaCftPublishCounts(
    const int* rankSentCnt, int numSms, int numRanks, int currRank, const LsaCftCounts& cnt,
    const ncclWindow_t* windows, ncclDevComm* devComm, int* asyncErrorFlag, int laneId, bool countedPayload,
    unsigned unitCountMask, int* expectedReturnRows = nullptr) {
    // A counted count word carries only a size; the counted CFT byte target is
    // the release/acquire visibility edge for the fabric-delivered routing
    // header and payload, so every counted count store is relaxed.
    // Uncounted payload still uses this word as its completion
    // publication and therefore retains release.
    const unsigned head = (countedPayload ? kLsaCftCountedFlag : 0u) | (1u << kLsaCftCtaShift);
#pragma unroll 1
    for (int r = laneId; r < numRanks; r += 32) {
        const unsigned total = kUnitCountMask
            ? ((unitCountMask >> r) & 1u)
            : static_cast<unsigned>(rankSentCnt[r]);
        if (expectedReturnRows != nullptr) expectedReturnRows[r] = static_cast<int>(total);
        if (r == currRank) {
            continue;
        }
        // Counted CFT is admitted only inside one LSA domain. Resolve the
        // already-validated peer directly instead of reconstructing and
        // testing team membership for every store.
        const auto p2p = r == currRank
            ? reinterpret_cast<uint64_t>(cnt.bank + currRank)
            : reinterpret_cast<uint64_t>(ncclGetPeerPointer(
                  windows[0], cnt.off + static_cast<size_t>(currRank) * sizeof(LlSignalWord), r));
        if (p2p == 0) {
            cftReportSendFailure(asyncErrorFlag, currRank, r, "count publish (no p2p mapping)");
        } else {
            // One publisher owns this remote word; counted payload
            // visibility is independently gated by CFT.
            if (countedPayload) {
                stSignalRelaxedSys(reinterpret_cast<LlSignalWord*>(p2p), cnt.tag, static_cast<int>(head | total));
            } else {
                stSignalReleaseSys(reinterpret_cast<LlSignalWord*>(p2p), cnt.tag, static_cast<int>(head | total));
            }
        }
    }
    __syncwarp();
    if (laneId == 0) {
        if (countedPayload) {
            // The self rows of the caller-visible metadata are written by
            // warp 1 of each token CTA after this publication may have run;
            // like the zero-copy payload they are not read by this kernel.
            // Each issuing CTA still drains its local TMA read, and kernel
            // completion protects the consumer. Publish the final
            // self word once instead of synthesizing the legacy 2*numSms
            // arrival value. Besides matching the single-publisher protocol,
            // this removes the packed arrival field as a counted-grid limit.
            const unsigned selfWord = kLsaCftCountedFlag |
                (1u << kLsaCftCtaShift) |
                (kUnitCountMask
                    ? ((unitCountMask >> currRank) & 1u)
                    : static_cast<unsigned>(rankSentCnt[currRank]));
            st_release_gpu_global(cnt.bank + currRank, ll_signal_word(cnt.tag, static_cast<int>(selfWord)));
        } else {
            // Uncounted self payloads are consumed in-kernel. Every CTA has
            // passed its final barrier before the election, so the elected
            // CTA stores the complete self word (2 * numSms arrivals, see
            // ll_lsa_cft_expected_arrivals) once.
            const unsigned selfWord = (static_cast<unsigned>(2 * numSms) << kLsaCftCtaShift) |
                static_cast<unsigned>(rankSentCnt[currRank]);
            st_release_gpu_global(cnt.bank + currRank, ll_signal_word(cnt.tag, static_cast<int>(selfWord)));
        }
    }
}

// Participants: any lane after reservation state has been acquired; read-only.
// Slot of token j (CTA-local index) at destination r: base[r] plus the number
// of earlier tokens of this CTA that also go to r.
template <int kMaskWords, int kRanks>
__forceinline__ __device__ int lsaCftSlot(const LsaCftSmem<kMaskWords, kRanks>& cs, int r, int j) {
    if constexpr (kMaskWords == 1) {
        return cs.base[r] + __popcll(cs.tokMask[r][0] & ((1ull << (j & 63)) - 1ull));
    } else {
        int before = 0;
        const int w = ::nccl_ep::bit_word(j);
#pragma unroll
        for (int k = 0; k < kMaskWords; ++k) {
            if (k < w) {
                before += __popcll(cs.tokMask[r][k]);
            }
        }
        before += __popcll(cs.tokMask[r][w] & ((1ull << (j & 63)) - 1ull));
        return cs.base[r] + before;
    }
}

// Participants: complete warp 0 for lsaCftSendToken. All lanes stage the header into the tile (and
// the self slot), lane 0 waits for the TMA load, prefetches the next token
// and issues the puts from the precomputed destination list.
#if NCCL_EP_CFT_DEVICE_SUPPORTED
// Lane-zero-only uncounted zero-copy issue. Reservation state and rank lists
// are immutable after the existing CTA handoff. Compute each original slot
// directly, so this path has no shared descriptor producer/consumer handoff.
template <int kNumTopk, class Geometry, int kMaskWords, int kRanks>
__forceinline__ __device__ void lsaCftPutTokenScalar(
    CftSendContext<Geometry>& ctx, const cft_dispatch_args_t& cft, const CftSelfDestination& self,
    const CftMessageLayout& msg, const LsaCftSmem<kMaskWords, kRanks>& cs, const int* list,
    const uint8_t* tile, int j, int nDest, int currRank) {
    static_assert(Geometry::kZeroCopy, "Scalar issue is only used for zero-copy payloads");
    // Payload staging completed through the TMA mbarrier before this helper;
    // routing headers are published separately by lsaCftPutHeaderBatch.
#pragma unroll 1
    for (int d = 0; d < nDest; ++d) {
        const int dstRank = list[j * kNumTopk + d];
        const int slotIdx = lsaCftSlot(cs, dstRank, j);
        [[maybe_unused]] constexpr size_t scaleBytes = Geometry::kScaleBytes;
        if (dstRank == currRank) {
            nccl_ep::cft::cft_tma_s2g(
                self.payloadBase + static_cast<size_t>(slotIdx) * msg.hiddenBytes,
                tile + Geometry::kPayloadOffset, static_cast<unsigned>(msg.hiddenBytes));
            if constexpr (Geometry::kForwardScales) {
                nccl_ep::cft::cft_tma_s2g(
                    self.scaleBase + static_cast<size_t>(slotIdx) * scaleBytes,
                    tile + Geometry::kPayloadOffset + msg.hiddenBytes,
                    static_cast<unsigned>(scaleBytes));
            }
            nccl_ep::cft::cft_bulk_commit();
        } else {
            const uint64_t payloadOff = cft.outputOffset +
                (static_cast<uint64_t>(currRank) * msg.maxTokensPerRank + slotIdx) * msg.hiddenBytes;
            ctx.fabric.put(ncclCoopThread{}, ctx.leMirror[dstRank], payloadOff,
                           tile + Geometry::kPayloadOffset, static_cast<unsigned>(msg.hiddenBytes));
            if constexpr (Geometry::kForwardScales) {
                const uint64_t scaleOff = cft.scaleOutputOffset +
                    (static_cast<uint64_t>(currRank) * msg.maxTokensPerRank + slotIdx) * scaleBytes;
                ctx.fabric.put(ncclCoopThread{}, ctx.leMirror[dstRank], scaleOff,
                               tile + Geometry::kPayloadOffset + msg.hiddenBytes,
                               static_cast<unsigned>(scaleBytes));
            }
        }
    }
}

// Participants: complete warp 0. Owns this token's descriptor scratch and tile header.
// The previous source reads are complete; warp joins publish headers before issue.
template <int kNumTopk, class Geometry, typename TopkIdxT, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ void prepareTokenHeadersCftLsa(
    const CftSelfDestination& self, const CftMessageLayout& msg,
    const LsaCftSmem<kMaskWords, kRanks>& cs, const int* list, int* dscratch,
    uint8_t* tile, uint8_t* hdrBatch, int j, int nDest, int tok,
    const TopkIdxT* inTopkIdx, const WeightT* inTopkWeights, int currRank, int laneId) {
    // Destination list -> (rank, slot) pairs for lane 0; find the self slot.
    int selfSlot = -1;
    if (laneId < nDest) {
        const int r = list[j * kNumTopk + laneId];
        const int slot = lsaCftSlot(cs, r, j);
        dscratch[2 * laneId] = r;
        dscratch[2 * laneId + 1] = slot;
        if (r == currRank) {
            selfSlot = slot;
        }
    }
    selfSlot = __reduce_max_sync(0xffffffffu, selfSlot);

    // Header straight into the tile front (the tile's previous reads were
    // drained by cftReleaseTile two tokens ago; the TMA load fills the
    // payload region only).
    auto* hdr = reinterpret_cast<DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(tile);
    if (laneId == 0) {
        hdr->token_id = tok;
    }
    if (laneId < kNumTopk) {
        const int e = static_cast<int>(ld_read_only_global(inTopkIdx + static_cast<size_t>(tok) * kNumTopk + laneId));
        hdr->rtr[laneId].expert_id = static_cast<uint16_t>(e);
        hdr->rtr[laneId].topk_weight = static_cast<float>(
            ld_read_only_global(inTopkWeights + static_cast<size_t>(tok) * kNumTopk + laneId));
    }
    __syncwarp();
    const int hdrInt4 = static_cast<int>(msg.hdrBytes / sizeof(int4));
    if (selfSlot >= 0) {
        const int4* hdrSrc = reinterpret_cast<const int4*>(tile);
        int4* selfHdrDst = reinterpret_cast<int4*>(self.recvBase + static_cast<size_t>(selfSlot) * msg.hdrBytes);
        for (int i = laneId; i < hdrInt4; i += 32) {
            st_na_global(selfHdrDst + i, hdrSrc[i]);
        }
    }
    if constexpr (Geometry::kZeroCopy) {
        // Copy the header into the batch slot of every remote destination:
        // position = off[r] + (slot - base[r]) in header units.
        const int4* hdrSrc = reinterpret_cast<const int4*>(tile);
        for (int i = laneId; i < nDest * hdrInt4; i += 32) {
            const int d = i / hdrInt4, q = i - d * hdrInt4;
            const int r = dscratch[2 * d];
            if (r == currRank) {
                continue;
            }
            const int pos = cs.off[r] + (dscratch[2 * d + 1] - cs.base[r]);
            reinterpret_cast<int4*>(hdrBatch + static_cast<size_t>(pos) * msg.hdrBytes)[q] = hdrSrc[q];
        }
    }
    __syncwarp();
}

template <int kNumTopk, class Geometry, typename TopkIdxT, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ void lsaCftSendToken(
    CftSendContext<Geometry>& ctx, const cft_dispatch_args_t& cft, const CftSelfDestination& self,
    const CftMessageLayout& msg, const LsaCftSmem<kMaskWords, kRanks>& cs, const int* list, const int* nd, uint8_t* hdrBatch, int j,
    int nTok, int smId, int numSms, const TopkIdxT* inTopkIdx, const WeightT* inTopkWeights, const int4* inDataInt4,
    size_t hiddenInt4, const uint8_t* inScales,
    int currRank, int laneId, uint64_t timeoutCycles, int* asyncErrorFlag) {
    const int tok = smId + j * numSms;
    const int rslot = j % Geometry::kRingDepth;
    int* dscratch = ctx.destScratch + (j & 1) * (kCftDestScratchInts / 2);
    uint8_t* tile = ctx.tile(rslot);
    const int nDest = nd[j];

    static_assert(Geometry::kRingDepth == 2, "the general send path stages two tiles");
    if constexpr (Geometry::kZeroCopy) {
        // Helpers own routing headers. Only lane zero consumes immutable
        // list/mask/base state below; this path has no descriptor scratch writes.
    } else {
        prepareTokenHeadersCftLsa<kNumTopk, Geometry>(
            self, msg, cs, list, dscratch, tile, hdrBatch, j, nDest, tok,
            inTopkIdx, inTopkWeights, currRank, laneId);
    }

    const uint64_t byteCntrOff = cft.parityOff + cft.bytesCntrBaseOff + static_cast<uint64_t>(currRank) * 256;
    uint32_t ringPhase = static_cast<uint32_t>((j / Geometry::kRingDepth) & 1);
    if (laneId == 0) {
        const int ok = cftAwaitStagedPayload(ctx, rslot, &ringPhase, timeoutCycles, asyncErrorFlag, currRank);
        if (ok && j + 1 < nTok) {
            const int nextTok = smId + (j + 1) * numSms;
            const uint8_t* nextScales = Geometry::kForwardScales
                ? inScales + static_cast<size_t>(nextTok) * Geometry::kScaleBytes
                : nullptr;
            cftStagePayload(ctx, rslot ^ 1,
                            inDataInt4 + static_cast<size_t>(nextTok) * hiddenInt4, msg, nextScales);
        }
        if (ok && nDest > 0) {
            if constexpr (Geometry::kZeroCopy) {
                lsaCftPutTokenScalar<kNumTopk>(ctx, cft, self, msg, cs, list, tile, j, nDest, currRank);
            } else {
                cftPutToken(ctx, cft, self, msg, dscratch, tile, (1u << nDest) - 1u, byteCntrOff, currRank,
                            /*skipHdr=*/true, /*uncountedPayload=*/true);
            }
            cftReleaseTile(ctx);
            cftSettleIfOverBudget(ctx, timeoutCycles, asyncErrorFlag, currRank);
        }
    }
}

// Participants: complete helper warps; each warp owns disjoint token headers.
// The reservation barrier publishes base/count/offset and token masks to
// helpers. Each helper warp owns complete token headers, so no two warps
// write one header. No payload tile or sender descriptor scratch is touched.
template <int kNumTopk, typename TopkIdxT, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ void lsaCftPrepareHeaders(
    const CftSelfDestination& self, const CftMessageLayout& msg, const LsaCftSmem<kMaskWords, kRanks>& cs,
    const int* list, const int* nd, uint8_t* hdrBatch, int nTok, int smId, int numSms,
    const TopkIdxT* inTopkIdx, const WeightT* inTopkWeights, int currRank,
    int helperIdx, int numHelpers, int laneId) {
    for (int j = helperIdx; j < nTok; j += numHelpers) {
        const int tok = smId + j * numSms;
        int expert = 0;
        float weight = 0;
        if (laneId < kNumTopk) {
            expert = static_cast<int>(ld_read_only_global(inTopkIdx + static_cast<size_t>(tok) * kNumTopk + laneId));
            weight = static_cast<float>(
                ld_read_only_global(inTopkWeights + static_cast<size_t>(tok) * kNumTopk + laneId));
        }
        const int nDest = nd[j];
        for (int d = 0; d < nDest; ++d) {
            const int r = list[j * kNumTopk + d];
            const int slot = lsaCftSlot(cs, r, j);
            const int pos = cs.off[r] + slot - cs.base[r];
            uint8_t* dst = r == currRank
                ? self.recvBase + static_cast<size_t>(slot) * msg.hdrBytes
                : hdrBatch + static_cast<size_t>(pos) * msg.hdrBytes;
            auto* hdr = reinterpret_cast<DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(dst);
            if (laneId == 0) {
                hdr->token_id = tok;
            }
            if (laneId < kNumTopk) {
                hdr->rtr[laneId].expert_id = static_cast<uint16_t>(expert);
                hdr->rtr[laneId].topk_weight = weight;
            }
        }
    }
}

// Participants: lane 0, after all header writers join (CTA barrier for
// helper-prepared headers; warp sync otherwise). Each destination gets one
// put covering this CTA's contiguous slots. The batch stays live until drain.
// Drain before issue only when the transaction-tracking budget could overflow.
template <class Geometry, int kMaskWords, int kRanks>
__forceinline__ __device__ void lsaCftPutHeaderBatch(
    CftSendContext<Geometry>& ctx, const cft_dispatch_args_t& cft, const CftMessageLayout& msg, const LsaCftSmem<kMaskWords, kRanks>& cs,
    const uint8_t* hdrBatch, int numRanks, int currRank, uint64_t timeoutCycles, int* asyncErrorFlag) {
    unsigned units = 0;
    for (int r = 0; r < numRanks; ++r) {
        if (r != currRank) {
            units += static_cast<unsigned>(cs.cnt[r] * msg.hdrBytes / 16);
        }
    }
    if (units == 0) {
        return;
    }
    // Uncounted sources publish only after both transfers complete.
    if (ctx.fabric.pendingTxCount + units > Geometry::kTxSettleUnits) {
        cftDrainPuts(ctx, timeoutCycles, asyncErrorFlag, currRank);
    }
    ncclMemFence(ncclCoopThread{}, cuda::memory_order_release, ncclMemProxyType::Generic,
                 ncclMemProxyType::Fabric, ncclMemFenceScope::Cta);
    const uint64_t regionOff = cft.hdrRegionOff + static_cast<uint64_t>(currRank) * cft.srcRankRegionBytes;
    static_assert(Geometry::kZeroCopy, "Only zero-copy needs a separate header batch");
#pragma unroll 1
    for (int r = 0; r < numRanks; ++r) {
        if (r == currRank || cs.cnt[r] == 0) {
            continue;
        }
        const uint64_t hdrOff = regionOff + static_cast<uint64_t>(cs.base[r]) * msg.hdrBytes;
        const uint8_t* src = hdrBatch + static_cast<size_t>(cs.off[r]) * msg.hdrBytes;
        const unsigned bytes = static_cast<unsigned>(cs.cnt[r] * msg.hdrBytes);
        ctx.fabric.put(ncclCoopThread{}, ctx.leMirror[r], hdrOff, src, bytes);
    }
    ctx.fabric.submit(ncclCoopThread{});
}
#endif  // NCCL_EP_CFT_DEVICE_SUPPORTED

// Participants: entire CTA after barrier B. The last warp joins the source
// census. The winner acquires completed sends, publishes the counts (the self
// word included) and resets reservations. The final CTA barrier joins both
// warp roles and shares the election.
__forceinline__ __device__ bool lsaCftFinishAndPublish(
    int warpId, int numWarps, int laneId, int* ctaDone, int numSms, int numRanks, int* rankSentCnt,
    int currRank, const LsaCftCounts& cnt, const ncclWindow_t* windows, ncclDevComm* devComm,
    int* asyncErrorFlag, int* expectedReturnRows = nullptr) {
    __shared__ bool shIsLastCtaCft;
    if (warpId == numWarps - 1) {
        int prevDone = 0;
        if (laneId == 0) {
            prevDone = atomic_add_release_global(ctaDone, 1);
        }
        prevDone = __shfl_sync(0xffffffff, prevDone, 0);
        const bool isLastCta = (prevDone + 1 == numSms);
        if (laneId == 0) {
            shIsLastCtaCft = isLastCta;
        }
        if (isLastCta) {
            memory_fence_gpu();
            __syncwarp();
            lsaCftPublishCounts(rankSentCnt, numSms, numRanks, currRank, cnt,
                                windows, devComm, asyncErrorFlag, laneId, /*countedPayload=*/false, 0u, expectedReturnRows);
#pragma unroll 1
            for (int r = laneId; r < numRanks; r += 32) {
                rankSentCnt[r] = 0;
            }
            if (laneId == 0) {
                *ctaDone = 0;
            }
        }
    }
    __syncthreads();
    return shIsLastCtaCft;
}

// Lamport headers without a count CTA: epoch read report. Each dedicated receive CTA reports once (one thread,
// after a CTA barrier that follows all its epoch reads), and so does the advance site of the launch (elected token
// CTA or tiny-grid sender). The reporter that completes `numReaders` (receive CTAs + 1) advances the epoch and
// re-arms the counter. Nothing waits. With a count CTA the receive CTAs report to it instead (rankDone, as the
// receive-only CTAs do) and it advances the epoch alone: see lsaCftCountCta.
// Ordering: a token CTA reads the epoch before its ctaDone / rankDone release, which the advance site acquires before
// it reports. Every report is acq_rel, so each reporter's reads precede the advance of the last one.
__forceinline__ __device__ void lsaCftEpochReadDone(
    LowLatencyEpochState* epochState, int phases, int numReaders) {
    constexpr int kBothPhases = LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE;
    if ((phases & kBothPhases) != kBothPhases) {
        return;  // a split launch advances through selectLowLatencyEpoch; the counter stays untouched
    }
    const int prev = atomic_add_acqrel_global(reinterpret_cast<const int*>(&epochState->epoch_readers), 1);
    if (prev + 1 == numReaders) {
        epochState->epoch_readers = 0;
        completeFullLowLatencyEpochImpl(epochState, phases, /*shouldUpdate=*/true);
    }
}

// Counted compact counterpart. Warp 0 owns all current-bank routing work, so
// it can enter the cross-CTA release sequence directly; helper warps do not
// contribute to this election. The call happens before payload issue (the
// counted byte targets protect payload reads). The elected warp advances the
// epoch itself, avoiding a CTA barrier solely to hand the election result to
// thread 0. A later launch
// on the same stream cannot observe the increment until this kernel completes.
__forceinline__ __device__ bool lsaCftFinishAndPublishCountedWarp(
    int laneId, int* ctaDone, int numSms, int numRanks,
    int* rankSentCnt, int currRank, const LsaCftCounts& cnt,
    const ncclWindow_t* windows, ncclDevComm* devComm, int* asyncErrorFlag,
    LowLatencyEpochState* epochState, int phases, int numEpochReaders, int* expectedReturnRows = nullptr) {
    int prevDone = 0;
    if (laneId == 0) {
        // The elected CTA acquires the preceding CTAs' release sequence. The
        // self rows are not part of it: warp 1 writes them later, for the caller.
        // Epoch protocol: the same acquire orders every token CTA's epoch read before this CTA's report
        // (lsaCftEpochReadDone).
        prevDone = atomic_add_acqrel_global(ctaDone, 1);
    }
    prevDone = __shfl_sync(0xffffffffu, prevDone, 0);
    const bool isLastCta = prevDone + 1 == numSms;
    if (isLastCta) {
        // Hand lane 0's acquire to the publishing lanes. This warp issues no
        // fence: its payload load is outstanding and a fence would wait for
        // it. Counted payload arrival remains protected by the byte counters.
        __syncwarp();
        lsaCftPublishCounts(
            rankSentCnt, numSms, numRanks, currRank, cnt,
            windows, devComm, asyncErrorFlag, laneId, /*countedPayload=*/true, 0u, expectedReturnRows);
#pragma unroll 1
        for (int r = laneId; r < numRanks; r += 32) {
            rankSentCnt[r] = 0;
        }
        if (laneId == 0) {
            *ctaDone = 0;
            if (numEpochReaders == 0) {
                completeFullLowLatencyEpochImpl(epochState, phases, /*shouldUpdate=*/true);
            } else {
                lsaCftEpochReadDone(epochState, phases, numEpochReaders);
            }
        }
    }
    return isLastCta;
}

// Participants: any lane after receive readiness; reads the acquired source word.
// Untagged 32-bit cells: only nccl_ep/device_api uses this overload (its own workspace and protocol).
// Remove it when that API takes the tagged cells.
__forceinline__ __device__ int lsaCftDecodeCount(const int* recvCntBuf, int srcRank) {
    return static_cast<int>(static_cast<unsigned>(recvCntBuf[srcRank]) & kLsaCftTokenMask);
}

__forceinline__ __device__ int lsaCftDecodeCount(const LsaCftCounts& cnt, int srcRank) {
    return static_cast<int>(lsaCftCountWord(cnt, srcRank) & kLsaCftTokenMask);
}

// Participants: one complete warp. Writes -1 over `rows` unused ID rows that
// start at `base`. Match the payload row width instead of issuing one scalar
// store per expert ID: a top-k that is a multiple of four uses 16-byte
// vectors (two per top-8 row), another even top-k 8-byte vectors (three per
// top-6 row, eight-byte aligned at every live boundary), an odd one scalars.
// Adjacent lanes write adjacent vectors so each instruction fills complete sectors.
template <int kNumTopk, bool kScalarIdTail>
__forceinline__ __device__ void lsaCftFillStaleRows(int32_t* base, size_t rows, int laneId) {
    if constexpr (kNumTopk % 4 == 0 && !kScalarIdTail) {
        int4* const staleVec = reinterpret_cast<int4*>(base);
        const int4 invalid = make_int4(-1, -1, -1, -1);
        for (size_t vec = laneId; vec < rows * (kNumTopk / 4); vec += 32) {
            st_na_global(staleVec + vec, invalid);
        }
    } else if constexpr (kNumTopk % 2 == 0 && !kScalarIdTail) {
        int2* const staleVec = reinterpret_cast<int2*>(base);
        const int2 invalid = make_int2(-1, -1);
        for (size_t vec = laneId; vec < rows * (kNumTopk / 2); vec += 32) {
            st_na_global(staleVec + vec, invalid);
        }
    } else {
        const size_t staleEntries = rows * kNumTopk;
        for (size_t i = laneId; i < staleEntries; i += 32) {
            st_na_global(base + i, -1);
        }
    }
}

// Participants: the lane that owns a source's count (lane 0 of receive lane
// zero), once the packed count word is complete. Hands the unused-row fill of
// that source to the tail-fill CTAs: the live row count first, then one
// request bit per CTA. With kCftUnusedTopkRowsFillRecordFlag the CTAs also
// record the source's live rows; the caller has then acquired its headers
// and names their parity copy with kCftUnusedTopkRowsFillBankFlag.
// The request word is zero here: every tail-fill CTA of the preceding kernel
// cleared its bit before that kernel completed.
template <int kTailFillCtas>
__forceinline__ __device__ void lsaCftRequestTailFill(
    uint64_t* fillState, int srcRank, int numRecvTokens, uint64_t recordFlags = 0ull) {
    static_assert(kTailFillCtas > 0 && kTailFillCtas <= kLlCftTailFillMaxCtas &&
                      kLlCftTailFillMaxCtas <= 64,
                  "one request bit per tail-fill CTA");
    uint64_t* const entry = fillState + static_cast<size_t>(srcRank) * kCftUnusedTopkRowsFillWords;
    const uint64_t all = kTailFillCtas == 64 ? ~0ull : ((1ull << kTailFillCtas) - 1ull);
    entry[kCftUnusedTopkRowsFillCountWord] = static_cast<uint64_t>(numRecvTokens) | recordFlags;
    asm volatile("st.release.gpu.global.u64 [%0], %1;"
                 :: "l"(entry + kCftUnusedTopkRowsFillRequestWord), "l"(all) : "memory");
}

template <int kNumTopk, ncclEpExpertIdKind_t kOutputKind, int kRowsPerWarp, typename WeightT>
__forceinline__ __device__ void recordCompactCountedMetadataCftLsa(
    const LsaCftCountedWireHeader<kNumTopk>* hdr, int slot, int laneId, int rowLane,
    bool rowActive, int* recvSrcInfo,
    int32_t* outRecvTopkIdx, WeightT* outRecvTopkWeights,
    int numLocalExperts, int currRank);

// Participants: one complete warp. Records up to four live rows of a
// general-kernel source from their ordinary rank-major headers (two rows
// above top-8, ll_lsa_cft_ordinary_rows_per_warp): with L = 32 / rows lanes
// per row, lanes L*g to L*g + L - 1 own row firstRow + g, and lane L*g + k its
// top-k entry k. The outputs are those of recordRankMajorRecvTokenMetadata,
// which spends a complete warp on one row; the compact counted kernel has few
// warps per source.
template <int kNumTopk, int kNumRanks, ncclEpExpertIdKind_t kOutputKind, typename WeightT>
__forceinline__ __device__ void recordOrdinaryRowsCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const uint8_t* headers, size_t hdrBytes,
    int srcRank, int firstRow, int endRow, int numLocalExperts, int laneId) {
    constexpr int kLsaCftOrdinaryRowsPerWarp = ll_lsa_cft_ordinary_rows_per_warp(kNumTopk);
    static_assert(kNumTopk >= 1 && kNumTopk <= 32 / kLsaCftOrdinaryRowsPerWarp,
                  "one lane group per ordinary row");
    static_assert(kOutputKind == NCCL_EP_EXPERT_ID_LOCAL ||
                      kOutputKind == NCCL_EP_EXPERT_ID_GLOBAL,
                  "output expert IDs must be local or global");
    constexpr int kLanesPerRow = 32 / kLsaCftOrdinaryRowsPerWarp;
    const int rowGroup = laneId / kLanesPerRow;
    const int entry = laneId % kLanesPerRow;
    const bool rowActive = firstRow + rowGroup < endRow;
    const bool entryActive = rowActive && entry < kNumTopk;
    // Inactive groups still take part in the ballot; point them at firstRow
    // and guard every load and store.
    const int row = rowActive ? firstRow + rowGroup : firstRow;
    const int slot = srcRank * args.handleMaxTokens + row;
    const auto* hdr = reinterpret_cast<const DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(
        headers + static_cast<size_t>(row) * hdrBytes);
    int globalExpert = -1;
    float weight = 0.0f;
    if (entryActive) {
        globalExpert = static_cast<int>(hdr->rtr[entry].expert_id);
        weight = hdr->rtr[entry].topk_weight;
    }
    const int localExpert = globalExpert - args.currRank * numLocalExperts;
    const bool local = entryActive && localExpert >= 0 && localExpert < numLocalExperts;
    const unsigned localMask = __ballot_sync(0xffffffffu, local);
    if (entryActive) {
        const int outputExpert = kOutputKind == NCCL_EP_EXPERT_ID_GLOBAL ? globalExpert : localExpert;
        args.outRecvTopkIdx[static_cast<size_t>(slot) * kNumTopk + entry] = local ? outputExpert : -1;
        args.outRecvTopkWeights[static_cast<size_t>(slot) * kNumTopk + entry] = static_cast<WeightT>(weight);
    }
    if (rowActive && entry == 0) {
        int* const recvSrcInfo = args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1);
        recvSrcInfo[0] = hdr->token_id;
        recvSrcInfo[1] = slot;
        if constexpr (kNumTopk > 1) {
            const unsigned rowMask = (localMask >> (rowGroup * kLanesPerRow)) &
                (kLanesPerRow == 32 ? ~0u : (1u << (kLanesPerRow & 31)) - 1u);
            recvSrcInfo[2] = rowMask != 0u ? __ffs(rowMask) - 1 : -1;
        }
    }
}

// Participants: every thread of a tail-fill CTA (the blocks after the token
// CTAs). Warp w serves sources w, w + kNumWarps, ...: its lane 0 waits
// for that source's request bit, the warp writes -1 over slice `fillIdx` of
// the unused rows [n, R), records slice `fillIdx` of the live rows [0, n)
// when the request carries kCftUnusedTopkRowsFillRecordFlag, and lane 0 clears the bit.
// A record request is released after the requesting lane has acquired that
// source's headers, which orders them before this CTA's reads. The
// caller-visible contract is unchanged: every row at or beyond a source's
// count holds -1 when the kernel completes.
// Without kWatchCounts these CTAs read no epoch, count word or transport
// state, so they may start at any time relative to the token CTAs, and
// nothing waits for them except kernel completion; every fill is requested.
// The headers of a record request are the one thing here that depends on
// the epoch: they are in the parity copy of the dispatch. The request names
// that copy (kCftUnusedTopkRowsFillBankFlag), set by a lane that has read
// the epoch, so this CTA resolves the address without reading it.
// With kWatchCounts (a launch with the count CTA) lane 0 also polls the
// source's count word in the signal bank and starts the plain fill of a remote
// compact source as soon as its count arrives, without a request. A request
// then comes only for the self source (from the count CTA) and for a source
// whose rows these CTAs also record (from its receive lane,
// awaitSourceCountCftLsa, by the same wide rule with kGroupRows). The count
// words are in the signal bank of the epoch, so the caller has read the
// epoch and reported that to the count CTA before it calls this.
template <int kNumTopk, int kNumRanks, int kNumWarps, int kTailFillCtas, bool kScalarIdTail,
          int kNumLocalExperts = 1,
          ncclEpExpertIdKind_t kRecvTopkIdxKind = NCCL_EP_EXPERT_ID_LOCAL,
          bool kMixedSources = false, bool kWatchCounts = false, int kGroupRows = 1, typename WeightT>
__forceinline__ __device__ void lsaCftTailFillCta(
    const dispatch_kernel_args_t<WeightT>& args, const LsaCftCounts& cnt, int fillIdx, int warpId, int laneId) {
    constexpr int kRecordBit = 1 << 30;
    constexpr int kOrdinaryBit = 1 << 29;
    constexpr int kBankBit = 1 << 28;  // the row count is below 1 << kLsaCftCtaShift
    constexpr int kCompactRowsPerWarp = ll_lsa_cft_max_recv_rows_per_warp(kNumTopk);
    constexpr int kLsaCftOrdinaryRowsPerWarp = ll_lsa_cft_ordinary_rows_per_warp(kNumTopk);
    const uint64_t myBit = 1ull << fillIdx;
    const size_t extent = static_cast<size_t>(args.handleMaxTokens);
    for (int srcRank = warpId; srcRank < kNumRanks; srcRank += kNumWarps) {
        uint64_t* const entry =
            args.cft.unusedTopkRowsFill + static_cast<size_t>(srcRank) * kCftUnusedTopkRowsFillWords;
        int request = -1;
        // The fill was started from the count word: no request bit to clear.
        bool watched = false;
        if (laneId == 0) {
            const auto startTime = clock64();
            for (;;) {
                uint64_t observed;
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                             : "=l"(observed) : "l"(entry + kCftUnusedTopkRowsFillRequestWord) : "memory");
                if ((observed & myBit) != 0ull) {
                    const uint64_t word = entry[kCftUnusedTopkRowsFillCountWord];
                    request = static_cast<int>(word & static_cast<uint64_t>(kBankBit - 1)) |
                        ((word & kCftUnusedTopkRowsFillRecordFlag) != 0ull ? kRecordBit : 0) |
                        ((word & kCftUnusedTopkRowsFillOrdinaryFlag) != 0ull ? kOrdinaryBit : 0) |
                        ((word & kCftUnusedTopkRowsFillBankFlag) != 0ull ? kBankBit : 0);
                    break;
                }
                if constexpr (kWatchCounts) {
                    if (srcRank != args.currRank) {
                        // A compact source publishes its count word once, so
                        // the word is final when its arrival field is set.
                        const unsigned w = lsaCftLoadCount(cnt, srcRank);
                        const bool counted = !kMixedSources || (w & kLsaCftCountedFlag) != 0u;
                        const int n = static_cast<int>(w & kLsaCftTokenMask);
                        if (((w >> kLsaCftCtaShift) & kLsaCftArrivalMask) == 1u && counted &&
                            !ll_lsa_cft_wide_recv(n, kGroupRows)) {
                            request = n;
                            watched = true;
                            break;
                        }
                    }
                }
                if (static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
                    cftReportRecvFailure(args.asyncErrorFlag, args.currRank, srcRank, -1,
                                         "dispatch tail-fill request");
                    break;
                }
            }
        }
        request = __shfl_sync(0xffffffffu, request, 0);
        if (request < 0) {
            continue;
        }
        const int live = request & (kBankBit - 1);
        const size_t first = static_cast<size_t>(live) < extent ? static_cast<size_t>(live) : extent;
        const size_t rows = extent - first;
        const size_t lo = rows * static_cast<size_t>(fillIdx) / kTailFillCtas;
        const size_t hi = rows * static_cast<size_t>(fillIdx + 1) / kTailFillCtas;
        lsaCftFillStaleRows<kNumTopk, kScalarIdTail>(
            args.outRecvTopkIdx + (static_cast<size_t>(srcRank) * extent + first + lo) * kNumTopk,
            hi - lo, laneId);
        if ((request & kRecordBit) != 0) {
            const int liveLo = static_cast<int>(first * static_cast<size_t>(fillIdx) / kTailFillCtas);
            const int liveHi = static_cast<int>(first * static_cast<size_t>(fillIdx + 1) / kTailFillCtas);
            // The parity copy the request names, not one this CTA derives: see above.
            const uint8_t* const headers = cftRecvRegion(
                cftDispatchArgsOfBank(args.cft, (request & kBankBit) != 0 ? 1 : 0, kNumRanks, kNumLocalExperts),
                srcRank);
            bool ordinary = false;
            if constexpr (kMixedSources) {
                ordinary = (request & kOrdinaryBit) != 0;
                if (ordinary) {
                    constexpr size_t kOrdinaryHdrBytes = get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(kNumTopk);
#pragma unroll 1
                    for (int row = liveLo; row < liveHi; row += kLsaCftOrdinaryRowsPerWarp) {
                        recordOrdinaryRowsCftLsa<kNumTopk, kNumRanks, kRecvTopkIdxKind>(
                            args, headers, kOrdinaryHdrBytes, srcRank, row, liveHi, kNumLocalExperts, laneId);
                    }
                }
            }
            if (!ordinary) {
                constexpr size_t kCompactHdrBytes = sizeof(LsaCftCountedWireHeader<kNumTopk>);
                constexpr int kLanesPerRow = 32 / kCompactRowsPerWarp;
#pragma unroll 1
                for (int rowBase = liveLo; rowBase < liveHi; rowBase += kCompactRowsPerWarp) {
                    const int i = rowBase + laneId / kLanesPerRow;
                    const bool rowActive = i < liveHi;
                    const int safeI = rowActive ? i : rowBase;
                    const int slot = srcRank * args.handleMaxTokens + safeI;
                    recordCompactCountedMetadataCftLsa<kNumTopk, kRecvTopkIdxKind, kCompactRowsPerWarp>(
                        reinterpret_cast<const LsaCftCountedWireHeader<kNumTopk>*>(
                            headers + static_cast<size_t>(safeI) * kCompactHdrBytes),
                        slot, laneId, laneId % kLanesPerRow, rowActive,
                        args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1),
                        args.outRecvTopkIdx, args.outRecvTopkWeights,
                        kNumLocalExperts, args.currRank);
                }
            }
        }
        __syncwarp();
        if (laneId == 0 && !watched) {
            uint64_t previous;
            asm volatile("atom.acq_rel.gpu.global.and.b64 %0, [%1], %2;"
                         : "=l"(previous) : "l"(entry + kCftUnusedTopkRowsFillRequestWord), "l"(~myBit)
                         : "memory");
            (void)previous;
        }
    }
}


// Token rows a count CTA warp handles at once. The lanes of a row hold one
// top-k entry each, so this is the largest power of two of rows whose lane
// groups still hold numTopk entries.
__host__ __device__ constexpr int lsaCftCountRowsPerWarp(int numTopk) {
    int rows = 32;
    while (rows > 1 && 32 / rows < numTopk) {
        rows /= 2;
    }
    return rows;
}

// Participants: every thread of the count CTA, block 0 of a compact counted
// launch that has one (ll_lsa_cft_compact_launch). It sends no token and
// receives none. Every CTA that receives waits for it: it alone publishes the
// counts, the self word included, which every receive lane polls. The host
// launches the grid only when the device holds all of it at once, so the
// CTAs that wait for this one and the CTAs this one waits for are resident
// together (see launch_ll_dispatch).
//   1. The last warp publishes the counts after the CTA barrier. The count
//      words carry the epoch tag, so no bank is cleared and nothing has to
//      be released at system scope before them.
//   2. Meanwhile the other warps count the tokens: one count per distinct
//      destination rank of a token, the rule the token CTAs route by. The
//      first routing rows and the peer pointers of the count words are
//      loaded before anything waits, so those latencies overlap the fence.
//   3. The last warp publishes the counts (remote words relaxed, the self
//      word with release) and requests the fill of the self source's unused
//      rows.
//   4. It waits until every token CTA (numSms of them, kDestSplit per
//      token) has reported its slot reservations and every receive-only
//      and tail-fill CTA (kRecvOnlyCtas, kTailFillCtas) has read the epoch,
//      then clears the slot counters and advances the epoch.
// The tail-fill CTAs watch the count words of the remote sources themselves
// (lsaCftTailFillCta), so nothing here depends on the size of the team: a
// counting thread clears and resolves the rank of its own index and every
// further rank at a distance of the thread count.
// counts points at this CTA's dynamic shared memory: kNumRanks counters and,
// behind them, kNumRanks peer pointers (kLlCftCountCtaBytesPerRank per rank).
template <int kNumTopk, int kNumRanks, int kNumLocalExperts, int kNumWarps, int kTailFillCtas,
          int kPhases, int kDestSplit, int kRecvOnlyCtas, bool kLamportHdr, typename TopkIdxT, typename WeightT>
__forceinline__ __device__ void lsaCftCountCta(
    const dispatch_kernel_args_t<WeightT>& args, const LsaCftCounts& cnt,
    int* counts, int numSms, int numEpochReaders, int threadId, int warpId, int laneId, int* expectedReturnRows) {
    static_assert(kNumWarps >= 2, "the count CTA needs a counting warp and a publishing warp");
    constexpr int kCountWarps = kNumWarps - 1;
    constexpr int kCountThreads = kCountWarps * 32;
    // Ranks one counting thread clears and resolves: threadId, threadId +
    // kCountThreads, ... One for a team of up to kCountThreads ranks.
    constexpr int kOwnedRanks = (kNumRanks + kCountThreads - 1) / kCountThreads;
    // numSms: the token CTAs that send, one per token and destination split part. With Lamport headers the grid
    // may have more (sized for the handle's token bound) and a source may have no token.
    if (threadId == 0) {
        EP_DEVICE_ASSERT(args.numTokens >= (kLamportHdr ? 0 : 1) && numSms == args.numTokens * kDestSplit &&
                         args.rankMask == nullptr);
    }
    // Peer pointer of every remote count word, behind the counters.
    unsigned long long* const cntPtr =
        reinterpret_cast<unsigned long long*>(counts + ((kNumRanks + 1) & ~1));
    // A warp counts kRows tokens at once (lane groups of kLanes lanes, one
    // top-k entry per lane). Counting warp w owns the token rows
    // (b * kCountWarps + w) * kRows + row of batch b.
    constexpr int kRows = lsaCftCountRowsPerWarp(kNumTopk);
    constexpr int kLanes = 32 / kRows;
    static_assert(kNumTopk <= kLanes, "one top-k entry per lane");
    // Batches whose routing rows are loaded before the first wait. Four
    // cover a batch of up to 4 * kCountWarps * kRows tokens (112 at top-8 in
    // a CTA of eight warps) in one load latency; larger batches go on in
    // pairs of loads.
    constexpr int kEarlyBatches = 4;
    const int rowInWarp = laneId / kLanes;
    const int entry = laneId % kLanes;
    const auto loadExpert = [&](int batch) {
        const int tok = (batch * kCountWarps + warpId) * kRows + rowInWarp;
        return entry < kNumTopk && tok < args.numTokens
            ? static_cast<int>(ld_read_only_global(
                  static_cast<const TopkIdxT*>(args.inTopkIdx) +
                  static_cast<size_t>(tok) * kNumTopk + entry))
            : -1;
    };
    const auto countBatch = [&](int expert) {
        // Distinct destination ranks per token: match within the lane group.
        // An expert outside the team counts for no rank; the counters end
        // right before the peer pointers.
        const int rank = expert >= 0 ? getExpertRankIdx(expert, kNumLocalExperts) : -1;
        const int dstRank = rank < kNumRanks ? rank : -1;
        const int key = dstRank >= 0 ? (rowInWarp << 16) | dstRank : -1;
        const unsigned same = __match_any_sync(0xffffffffu, key);
        if (dstRank >= 0 && laneId == (__ffs(same) - 1)) {
            atomicAdd(counts + dstRank, 1);
        }
    };
    if (warpId != kCountWarps) {
        // Issue everything that waits on global memory first: the first
        // routing rows and the peer pointers of this thread's count words (a
        // chain of dependent loads). Their latencies overlap each other and the
        // token CTAs' staging.
        int early[kEarlyBatches];
#pragma unroll
        for (int batch = 0; batch < kEarlyBatches; ++batch) {
            early[batch] = loadExpert(batch);
        }
        unsigned long long peerPtr[kOwnedRanks];
#pragma unroll
        for (int i = 0; i < kOwnedRanks; ++i) {
            const int r = threadId + i * kCountThreads;
            peerPtr[i] = 0ull;
            if (r < kNumRanks) {
                counts[r] = 0;
                if (r != args.currRank) {
                    peerPtr[i] = reinterpret_cast<unsigned long long>(ncclGetPeerPointer(
                        args.windows[0], cnt.off + static_cast<size_t>(args.currRank) * sizeof(LlSignalWord), r));
                }
            }
        }
        syncSmGroup(kLsaCftCountBarrier, kCountThreads);  // counters cleared
#pragma unroll
        for (int batch = 0; batch < kEarlyBatches; ++batch) {
            countBatch(early[batch]);
        }
#pragma unroll 1
        for (int batch = kEarlyBatches; (batch * kCountWarps) * kRows < args.numTokens; batch += 2) {
            const int expert0 = loadExpert(batch);
            const int expert1 = loadExpert(batch + 1);
            countBatch(expert0);
            countBatch(expert1);
        }
#pragma unroll
        for (int i = 0; i < kOwnedRanks; ++i) {
            const int r = threadId + i * kCountThreads;
            if (r < kNumRanks) {
                cntPtr[r] = peerPtr[i];
            }
        }
    }
    __syncthreads();
    if (warpId == kCountWarps) {
        // A counted count word carries only a size (the counted byte target
        // is the visibility edge of the header and payload), so the remote
        // stores are relaxed. The self word is released once.
        const unsigned head = kLsaCftCountedFlag | (1u << kLsaCftCtaShift);
#pragma unroll 1
        for (int r = laneId; r < kNumRanks; r += 32) {
            // The subsequent combine reads these counts after kernel completion.
            const int total = counts[r];
            if (expectedReturnRows != nullptr) expectedReturnRows[r] = total;
            if (r == args.currRank) {
                continue;
            }
            const unsigned long long p2p = cntPtr[r];
            if (p2p == 0ull) {
                cftReportSendFailure(args.asyncErrorFlag, args.currRank, r, "count publish (no p2p mapping)");
            } else {
                stSignalRelaxedSys(reinterpret_cast<LlSignalWord*>(p2p), cnt.tag,
                                   static_cast<int>(head | static_cast<unsigned>(total)));
            }
        }
        __syncwarp();
        if (laneId == 0) {
            st_release_gpu_global(
                cnt.bank + args.currRank,
                ll_signal_word(cnt.tag, static_cast<int>(head | static_cast<unsigned>(counts[args.currRank]))));
            if constexpr (kTailFillCtas > 0) {
                lsaCftRequestTailFill<kTailFillCtas>(
                    args.cft.unusedTopkRowsFill, args.currRank, counts[args.currRank]);
            }
            const auto startTime = clock64();
            // Lamport headers: and every receive CTA (numEpochReaders - 1 of them) has read the epoch.
            const int epochReports = kLamportHdr ? numEpochReaders - 1 : 0;
            while (ld_acquire_global(args.rankDone) != numSms + kRecvOnlyCtas + kTailFillCtas + epochReports) {
                if (static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
                    cftReportSendFailure(args.asyncErrorFlag, args.currRank, -1,
                                         "count CTA: token CTA reservations, receive-only and tail-fill CTAs");
                    break;
                }
            }
        }
        __syncwarp();
#pragma unroll 1
        for (int r = laneId; r < kNumRanks; r += 32) {
            args.rankSentCnt[r] = 0;
        }
        if (laneId == 0) {
            *args.rankDone = 0;
            completeFullLowLatencyEpochImpl(args.epochState, kPhases, /*shouldUpdate=*/true);
        }
    }
}

// Participants: the entire control CTA of a source without tokens, SEND phase. No input, route, scale, weight or
// payload access: publishes zero counts and advances the epoch (numEpochReaders > 0: by its Lamport report,
// lsaCftEpochReadDone). expectedReturnRows: the row cache of this dispatch's bank (cftDispatchArgsOfBank).
template <int kNumWarps, int kNumRanks, typename WeightT>
__forceinline__ __device__ void publishEmptySourceCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const LsaCftCounts& cnt,
    int phases, int numEpochReaders, int threadId, int warpId, int laneId, int* expectedReturnRows) {
    for (int r = threadId; r < kNumRanks; r += kNumWarps * 32) {
        args.rankSentCnt[r] = 0;
    }
    __syncthreads();
    if (warpId == 0) {
        lsaCftPublishCounts(args.rankSentCnt, 1, kNumRanks, args.currRank,
            cnt, args.windows, args.devComm, args.asyncErrorFlag,
            laneId, /*countedPayload=*/true, 0u, expectedReturnRows);
        if (laneId == 0) {
            if (numEpochReaders == 0) {
                completeFullLowLatencyEpochImpl(args.epochState, phases, /*shouldUpdate=*/true);
            } else {
                lsaCftEpochReadDone(args.epochState, phases, numEpochReaders);
            }
        }
    }
}

#if NCCL_EP_CFT_DEVICE_SUPPORTED
// Participants: entire CTA, including RECV-only launches as in the original
// kernel. Warp 0 owns transport initialization; all threads clear disjoint
// token-mask words. The final CTA barrier publishes both before SEND begins.
// Buffer carving uses the unchanged host allocation. Only the existing
// CftSendContext carries transport state; list/count/header pointers describe
// the additional routing workspace, whose lifetime spans the SEND phase.
template <int kNumTopk, class Geometry, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ void initDispatchCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    const CftMessageLayout& msg, void* recvBuf, CftSendContext<Geometry>& sender,
    CftSelfDestination& self, LsaCftSmem<kMaskWords, kRanks>& cs,
    int*& list, int*& nd, uint8_t*& hdrBatch,
    int threadId, int warpId, int laneId, int numSms, int numWarps, int nTokMax) {
    EP_DEVICE_ASSERT(cft.peerLeIds != nullptr && cft.recvByteCounters != nullptr && args.rankMask == nullptr &&
                     (Geometry::kZeroCopy || args.recvDataWindow == ncclWindow_t{}));
    EP_DEVICE_ASSERT(nTokMax <= kMaskWords * 64 &&
                     args.numTokens >= 0 && args.numTokens <= args.groupTokenCapacity &&
                     2 * numSms < (1 << kLsaCftArrivalBits) &&
                     args.groupTokenCapacity < (1 << kLsaCftCtaShift));
    extern __shared__ __align__(128) uint8_t cft_dyn_smem_[];
    __shared__ ncclCftSmem cft_data_smem;
    __shared__ __align__(8) uint64_t cft_tma_mbars[Geometry::kRingDepth];
    cftCarveSendContext(sender, cft_dyn_smem_, &cft_data_smem, cft_tma_mbars, args.numRanks);
    const size_t leMirrorBytes = ::nccl_ep::align<size_t>(static_cast<size_t>(args.numRanks) * sizeof(uint32_t), 16);
    list = reinterpret_cast<int*>(cft_dyn_smem_ + Geometry::kTilesBytes + leMirrorBytes + kCftDestScratchBytes);
    nd = list + nTokMax * kNumTopk;
    hdrBatch = reinterpret_cast<uint8_t*>(
        ::nccl_ep::align<uintptr_t>(reinterpret_cast<uintptr_t>(nd + nTokMax), 16));
    self = cftSelfDestination<Geometry::kZeroCopy>(
        recvBuf, args.outDataBuf, args.currRank, args.numRanks,
        static_cast<size_t>(args.groupTokenCapacity) * msg.msgBytes,
        Geometry::kZeroCopy ? args.handleMaxTokens : args.groupTokenCapacity, msg.hdrBytes, msg.hiddenBytes);
    for (int i = threadId; i < kRanks * kMaskWords; i += numWarps * 32) {
        (&cs.tokMask[0][0])[i] = 0ull;
    }
    if (warpId == 0) {
        cftInitSender(sender, cft.peerLeIds, args.numRanks, laneId);
    }
    __syncthreads();
}

// kPreStaged: the token preamble (issueCountedTokenLoadsCftLsa) already
// initialized the staging barrier and issued the payload load on it.
template <int kNumTopk, int kNumRanks, bool kPreStaged, class Geometry, typename WeightT>
__forceinline__ __device__ void initCountedDispatchCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    const CftMessageLayout& msg, void* recvBuf,
    CftSendContext<Geometry>& sender, CftSelfDestination& self,
    int threadId, int warpId, int laneId,
    int numSms) {
    static_assert(Geometry::kRingDepth == 1, "counted compact init requires one stage");
    static_assert(kNumTopk > 0 && kNumTopk <= 32, "top-k route scratch must fit one warp");
    static_assert(ll_lsa_cft_inline_counted_shape(kNumTopk),
                  "compact counted transport needs a top-k within the compact header range");
    constexpr size_t kTransportOffset =
        static_cast<size_t>(ll_lsa_cft_counted_wire_header_bytes(kNumTopk));
    constexpr size_t kDestScratchOffset =
        kTransportOffset + sizeof(ncclCftSmem);
    static_assert(sizeof(LsaCftCountedWireHeader<kNumTopk>) == kTransportOffset,
                  "compact counted header must end at the transport slot");
    // These are CTA-uniform launch invariants already validated by host
    // admission.  One diagnostic owner is sufficient; making all 256 threads
    // reload and test them only lengthens the latency-critical counted kernel.
    if (threadId == 0) {
        EP_DEVICE_ASSERT(cft.peerLeIds != nullptr && cft.recvByteCounters != nullptr &&
                         args.rankMask == nullptr && args.recvDataWindow != ncclWindow_t{} &&
                         kNumRanks <= kLsaCftMaxRanks &&
                         args.groupTokenCapacity < (1 << kLsaCftCtaShift));
    }
    extern __shared__ __align__(16) uint8_t cft_counted_dyn_smem_[];
    static_assert(
        kDestScratchOffset + kNumTopk * sizeof(int) + 2 * sizeof(int) <=
            Geometry::kPayloadOffset,
        "counted transport, route scratch, and controls must fit tile-header padding");
    static_assert(kTransportOffset % alignof(ncclCftSmem) == 0,
                  "compact counted transport alignment");
    auto* const transport = reinterpret_cast<ncclCftSmem*>(
        cft_counted_dyn_smem_ + kTransportOffset);
    cftCarveSendContext(
        sender, cft_counted_dyn_smem_, transport, &transport->bar, kNumRanks);
    sender.destScratch = reinterpret_cast<int*>(
        cft_counted_dyn_smem_ + kDestScratchOffset);
    self = cftSelfDestination<Geometry::kZeroCopy>(
        recvBuf, args.outDataBuf, args.currRank, kNumRanks,
        static_cast<size_t>(args.groupTokenCapacity) * msg.msgBytes,
        Geometry::kZeroCopy ? args.handleMaxTokens : args.groupTokenCapacity, msg.hdrBytes, msg.hiddenBytes);
    if (warpId == 0) {
        if (laneId == 0) {
            // The same slot is reinitialized for fabric reports only after
            // cftAwaitStagedPayload has consumed this TMA phase.
            if constexpr (!kPreStaged) {
                nccl_ep::cft::cft_tma_mbar_init(&transport->bar);
            }
            sender.leMirror = cft.peerLeIds;
        }
    }
}

// Participants: complete helper warps (all warps except warp 0). Each warp
// owns strided token lists; masks are atomic ORs. Sentinel rows are disjoint
// across all helper threads/CTAs.
// The caller's barrier A joins these writes with warp 0 before reservation.
template <int kNumTopk, typename TopkIdxT, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ void preprocessRoutingCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, int smId, int warpId, int laneId,
    int numSms, int numWarps, int numLocalExperts, int nTok, int* list, int* nd,
    LsaCftSmem<kMaskWords, kRanks>& cs) {
    lsaCftPreprocess<kNumTopk>(
        static_cast<const TopkIdxT*>(args.inTopkIdx), args.numTokens, numSms, smId, nTok,
        numLocalExperts, warpId - 1, numWarps - 1, laneId, list, nd, cs);
    const size_t totalTopkEntries = static_cast<size_t>(args.numRanks) * args.handleMaxTokens * kNumTopk;
    const int helperThreads = (numWarps - 1) * 32;
    const int helperThread = (warpId - 1) * 32 + laneId;
    const size_t totalThreads = static_cast<size_t>(numSms) * helperThreads;
    const size_t globalIdx = static_cast<size_t>(smId) * helperThreads + helperThread;
    if ((reinterpret_cast<uintptr_t>(args.outRecvTopkIdx) & 0xF) == 0) {
        int4* const outRecvTopkIdxVec4 = reinterpret_cast<int4*>(args.outRecvTopkIdx);
        const size_t totalTopkEntriesVec4 = totalTopkEntries / 4;
        const int4 negOnes = make_int4(-1, -1, -1, -1);
        for (size_t i = globalIdx; i < totalTopkEntriesVec4; i += totalThreads) {
            st_na_global(outRecvTopkIdxVec4 + i, negOnes);
        }
        for (size_t i = totalTopkEntriesVec4 * 4 + globalIdx; i < totalTopkEntries; i += totalThreads) {
            st_na_global(args.outRecvTopkIdx + i, -1);
        }
    } else {
        for (size_t i = globalIdx; i < totalTopkEntries; i += totalThreads) {
            st_na_global(args.outRecvTopkIdx + i, -1);
        }
    }
}

#if NCCL_EP_CFT_DEVICE_SUPPORTED
__forceinline__ __device__ int lsaCftPackedOutputExpert(
    int globalExpert, int dstRank, int numLocalExperts, ncclEpExpertIdKind_t outputKind) {
    const int localExpert = globalExpert - dstRank * numLocalExperts;
    const bool valid = localExpert >= 0 && localExpert < numLocalExperts;
    return valid
        ? (outputKind == NCCL_EP_EXPERT_ID_GLOBAL ? globalExpert : localExpert)
        : -1;
}

// Participants: complete warp 0 of a token CTA of the compact counted kernel,
// as the first work of the kernel. Issue-only: the payload load (the longest
// latency of the send path) and the token's routing row go out before the
// CTA waits on anything, so they overlap the epoch load and each other. tok
// is this CTA's token; expert / topkWeight receive the lane's top-k entry
// (lanes below kNumTopk). kPdl: every lane waits for the kernel before this
// one here, behind the send context and the barrier init, before any load.
template <int kNumTopk, int kNumRanks, typename TopkIdxT, class Geometry, bool kPdl, typename WeightT>
__forceinline__ __device__ void issueCountedTokenLoadsCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const CftMessageLayout& msg, int tok, int laneId,
    int& expert, float& topkWeight) {
    static_assert(Geometry::kRingDepth == 1, "compact counted staging uses one stage");
    extern __shared__ __align__(16) uint8_t cft_counted_dyn_smem_[];
    constexpr size_t kTransportOffset =
        static_cast<size_t>(ll_lsa_cft_counted_wire_header_bytes(kNumTopk));
    if (laneId == 0) {
        auto* const transport = reinterpret_cast<ncclCftSmem*>(
            cft_counted_dyn_smem_ + kTransportOffset);
        CftSendContext<Geometry> sender;
        cftCarveSendContext(
            sender, cft_counted_dyn_smem_, transport, &transport->bar, kNumRanks);
        nccl_ep::cft::cft_tma_mbar_init(&transport->bar);
        grid_dependency_wait_and_launch<kPdl>();
        const uint8_t* scales = Geometry::kForwardScales
            ? static_cast<const uint8_t*>(args.inScalesBuf) + static_cast<size_t>(tok) * Geometry::kScaleBytes
            : nullptr;
        cftStagePayload(sender, 0,
                        static_cast<const int4*>(args.inData) +
                            static_cast<size_t>(tok) * (msg.hiddenBytes / sizeof(int4)),
                        msg, scales);
    } else {
        grid_dependency_wait_and_launch<kPdl>();
    }
    if (laneId < kNumTopk) {
        expert = static_cast<int>(ld_read_only_global(
            static_cast<const TopkIdxT*>(args.inTopkIdx) +
            static_cast<size_t>(tok) * kNumTopk + laneId));
        topkWeight = static_cast<float>(ld_read_only_global(
            args.inTopkWeights + static_cast<size_t>(tok) * kNumTopk + laneId));
    }
}

// Warp 0 directly reserves one counted token and prepares its routing header.
// This removes the general multi-token path's rank masks and per-destination prefix
// scan. The compact dynamic scratch is exactly top-k (rank, slot) pairs.
// Payload issue is deliberately separate: every CTA first completes routing,
// then the elected CTA publishes counts while TMA/fabric payload work proceeds.
// smId is the token index of this CTA. With a destination split
// (kDestSplit > 1) the token has kDestSplit CTAs: each stages the payload,
// builds the same header and takes every kDestSplit-th distinct destination
// (`part` selects which), so the writes of one token are issued from several
// CTAs at once. The returned mask holds this CTA's destinations only.
template <int kNumTopk, int kNumRanks, int kNumLocalExperts, int kTinyNumSms,
          ncclEpExpertIdKind_t kOutputKind, bool kCountCta, int kDestSplit, bool kLamportHdr,
          typename TopkIdxT, class Geometry, typename WeightT>
__forceinline__ __device__ unsigned prepareCountedTokenCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, CftSendContext<Geometry>& sender,
    const CftMessageLayout& msg, int smId, int part, int numSms, int laneId,
    int expert, float topkWeight) {
    static_assert(Geometry::kRingDepth == 1, "compact counted routing requires one stage");
    static_assert(kDestSplit >= 1 && (kDestSplit == 1 || (kCountCta && kTinyNumSms == 0)),
                  "a destination split needs the count CTA and the general slot path");
    static_assert(kTinyNumSms == 0 || (kTinyNumSms >= 1 && kTinyNumSms <= 4),
                  "tiny counted grid specialization must be zero or one through four");
    static_assert(kTinyNumSms < 2 || kNumRanks <= 32,
                  "deterministic tiny slots use one destination bit per rank");
    static_assert(kOutputKind == NCCL_EP_EXPERT_ID_LOCAL ||
                      kOutputKind == NCCL_EP_EXPERT_ID_GLOBAL,
                  "counted self metadata requires a concrete expert-ID kind");
    // Host admission for compact counted CFT requires a nonempty exact-token
    // grid (one CTA per live token).  Keep one defensive invariant, then burn
    // that contract into the hot path below instead of reloading numTokens and
    // predicating every stage/header/store as though padded CTAs were possible.
    if (laneId == 0) {
        EP_DEVICE_ASSERT(args.numTokens > 0 && numSms == args.numTokens * kDestSplit &&
                         part >= 0 && part < kDestSplit);
        if constexpr (kTinyNumSms != 0) {
            EP_DEVICE_ASSERT(numSms == kTinyNumSms);
        }
    }
    uint8_t* const tile = sender.tile(0);
    int* const dscratch = sender.destScratch;
    int* const control = reinterpret_cast<int*>(
        tile + Geometry::kPayloadOffset - 2 * sizeof(int));

    // The payload load and this token's routing row (expert, topkWeight; -1
    // and 0 in the lanes at and above kNumTopk) were issued by the preamble
    // (issueCountedTokenLoadsCftLsa).
    // The compact header needs only the routing row. Write it and release it
    // to the Fabric proxy before any slot is reserved: a fence waits for the
    // thread's outstanding global operations, so the reservations below would
    // otherwise sit between the routing row and the first write.
    auto* const hdr = reinterpret_cast<LsaCftCountedWireHeader<kNumTopk>*>(tile);
    if (laneId == 0) {
        hdr->tokenId = smId;
    }
    if (laneId < kNumTopk) {
        int wireExpert = expert;
        float wireWeight = topkWeight;
        if constexpr (kLamportHdr) {
            // No header word may be the sentinel. Ids travel as id + 1, and an id that is negative or not below
            // kLlLsaCftLamportMaxExperts as 0: the receiver records -1 for it. A weight with the sentinel's bits
            // travels as kLlCftLamportWeightNan. The token id is a token index, never -1.
            wireExpert = static_cast<unsigned>(expert) < static_cast<unsigned>(kLlLsaCftLamportMaxExperts)
                ? expert + 1
                : 0;
            wireWeight = __float_as_uint(topkWeight) == lamport::kSentinel
                ? __uint_as_float(kLlCftLamportWeightNan)
                : topkWeight;
        }
        hdr->expertIds[laneId] = static_cast<uint16_t>(wireExpert);
        hdr->topkWeights[laneId] = wireWeight;
    }
    if constexpr (kLamportHdr) {
        // The padding of the row travels as the sentinel: with the words the receiver re-arms, every byte of a
        // recorded row is the sentinel again (Lamport header area, ll_lsa_cft_lamport_hdr_area_fits).
        constexpr size_t kIdEnd = offsetof(LsaCftCountedWireHeader<kNumTopk>, expertIds) + kNumTopk * sizeof(uint16_t);
        constexpr size_t kWeightBegin = offsetof(LsaCftCountedWireHeader<kNumTopk>, topkWeights);
        constexpr size_t kWeightEnd = kWeightBegin + kNumTopk * sizeof(float);
        constexpr size_t kTailWords = (sizeof(LsaCftCountedWireHeader<kNumTopk>) - kWeightEnd) / sizeof(uint32_t);
        static_assert(kWeightBegin - kIdEnd == 0 || kWeightBegin - kIdEnd == sizeof(uint16_t),
                      "at most one id of padding before the weights");
        static_assert(kWeightEnd + kTailWords * sizeof(uint32_t) == sizeof(LsaCftCountedWireHeader<kNumTopk>) &&
                          kTailWords < 32,
                      "the tail padding is whole words, one per lane");
        if (kWeightBegin != kIdEnd && laneId == 0) {
            *reinterpret_cast<uint16_t*>(tile + kIdEnd) = 0xFFFFu;
        }
        if (laneId < static_cast<int>(kTailWords)) {
            *reinterpret_cast<uint32_t*>(tile + kWeightEnd + laneId * sizeof(uint32_t)) = lamport::kSentinel;
        }
    }
    __syncwarp();
    if (laneId == 0) {
        ncclMemFence(ncclCoopThread{}, cuda::memory_order_release,
                     ncclMemProxyType::Generic,
                     ncclMemProxyType::Fabric,
                     ncclMemFenceScope::Cta);
    }
    int dstRank = -1;
    if (laneId < kNumTopk && expert >= 0) {
        dstRank = getExpertRankIdx(expert, kNumLocalExperts);
    }
    const unsigned same = __match_any_sync(0xffffffffu, dstRank);
    const bool win = dstRank >= 0 && laneId == (__ffs(same) - 1);
    const unsigned winMask = __ballot_sync(0xffffffffu, win);
    // The distinct destinations this CTA sends to.
    bool mine = win;
    unsigned mineMask = winMask;
    if constexpr (kDestSplit > 1) {
        mine = win && (__popc(winMask & ((1u << laneId) - 1u)) % kDestSplit) == part;
        mineMask = __ballot_sync(0xffffffffu, mine);
    }
    unsigned currentRanks = 0u;
    if constexpr ((kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit) ||
                  kTinyNumSms >= 2) {
        const unsigned currentBit = dstRank >= 0 ? (1u << dstRank) : 0u;
        currentRanks = __reduce_or_sync(0xffffffffu, currentBit);
    }
    int selfSlot = -1;
    int mySlot = -1;
    if constexpr (kTinyNumSms >= 2) {
        // A two/four-token launch can derive stable destination slots from the
        // complete routing input more cheaply than issuing one global atomic
        // per destination per CTA.  Each previous token contributes at most
        // one slot for a rank, even when multiple experts map there.  The CTA
        // for the final token also overwrites every final rank count before
        // entering the release/acquire publisher election; the elected CTA
        // therefore observes the complete table regardless of arrival order.
        int deterministicSlot = 0;
        int totalForLaneRank = 0;
        // Reuse the routing row already resident in this warp for the current
        // token.  Only earlier rows can affect this token's slot, and only the
        // final-token CTA needs their masks to construct the final counts.
        // Thus CTA i performs i extra coalesced row loads/reductions instead
        // of making every CTA rescan all kTinyNumSms rows.
#pragma unroll
        for (int tok = 0; tok < kTinyNumSms - 1; ++tok) {
            if (tok < smId) {
                int routedRank = -1;
                if (laneId < kNumTopk) {
                    const int routedExpert = static_cast<int>(ld_read_only_global(
                        static_cast<const TopkIdxT*>(args.inTopkIdx) +
                        static_cast<size_t>(tok) * kNumTopk + laneId));
                    if (routedExpert >= 0) {
                        routedRank = getExpertRankIdx(routedExpert, kNumLocalExperts);
                    }
                }
                const unsigned routedBit = routedRank >= 0 ? (1u << routedRank) : 0u;
                const unsigned routedRanks = __reduce_or_sync(0xffffffffu, routedBit);
                if (win) {
                    deterministicSlot += static_cast<int>((routedRanks >> dstRank) & 1u);
                }
                if (smId == kTinyNumSms - 1 && laneId < kNumRanks) {
                    totalForLaneRank += static_cast<int>((routedRanks >> laneId) & 1u);
                }
            }
        }
        if (smId == kTinyNumSms - 1 && laneId < kNumRanks) {
            totalForLaneRank += static_cast<int>((currentRanks >> laneId) & 1u);
        }
        if (win) {
            mySlot = deterministicSlot;
        }
        if constexpr (!kCountCta) {
            // Final counts for the elected publisher; the count CTA derives
            // them from the routing input itself.
            if (smId == kTinyNumSms - 1 && laneId < kNumRanks) {
                args.rankSentCnt[laneId] = totalForLaneRank;
            }
        }
    } else if (mine) {
        if constexpr (kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit) {
            // The exact one-token specialization carries its complete 0/1
            // destination table in shared control state; no global counter
            // update is needed.
            mySlot = 0;
        } else if (args.numTokens == 1) {
            // One token: every destination has exactly one message in slot
            // zero. Without a count CTA the publisher reads the counts from
            // the global counters, so store them there.
            mySlot = 0;
            if constexpr (!kCountCta) {
                args.rankSentCnt[dstRank] = 1;
            }
        } else {
            mySlot = atomic_add_relaxed_global(args.rankSentCnt + dstRank, 1);
        }
    }
    if (mine) {
        const int pos = __popc(mineMask & ((1u << laneId) - 1u));
        // initCountedDispatchCftLsa already enforces ranks<=kLsaCftMaxRanks and a 20-bit
        // max-token stride, so this hot path needs no duplicate device assert.
        dscratch[pos] = static_cast<int>(ll_lsa_cft_pack_counted_dest(
            static_cast<unsigned>(dstRank), static_cast<unsigned>(mySlot)));
        if (dstRank == args.currRank) {
            selfSlot = mySlot;
        }
    }
    if constexpr (kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit) {
        // Every present destination owns slot zero in a one-token round.  The
        // destination mask is already warp-uniform, so derive self presence
        // from it instead of performing a second warp-wide reduction solely
        // to broadcast the winning self lane's zero.
        selfSlot = ((currentRanks >> args.currRank) & 1u) != 0u ? 0 : -1;
    } else {
        selfSlot = __reduce_max_sync(0xffffffffu, selfSlot);
    }
    if (laneId == 0) {
        // Header storage is rounded up to 128 B, leaving at least two aligned
        // control words before the payload begins.
        EP_DEVICE_ASSERT(msg.hdrBytes + 2 * sizeof(int) <= Geometry::kPayloadOffset);
        // Encode the self slot as slot+1 so a second warp can issue the local
        // TMA store without rescanning the destination list. control[1]
        // publishes the winning-lane mask after the staging wait below.
        if constexpr (kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit) {
            control[0] = static_cast<int>(ll_lsa_cft_pack_unit_count_control(
                static_cast<unsigned>(selfSlot + 1), currentRanks));
        } else {
            control[0] = selfSlot + 1;
        }
    }

    // The self row of the caller-visible metadata is written by warp 1 from
    // this header and control[0] (sendPreparedCountedTokenCftLsa), off the
    // path to the first remote write.
    return mineMask;
}

// Warps 0 and 1 consume the route prepared above. Warp 0 waits for the staged
// payload and issues remote counted puts; warp 1 concurrently issues and
// drains the self TMA store. The routing-election winner publishes the complete
// self count once (single-publisher structure). Counted destination
// descriptors are packed into one word, reducing shared memory
// without changing the CTA/grid, wire bytes, or caller-visible layout.
// With a count CTA (kCountCta), warp 0 reports this CTA's slot reservations
// to it once the remote writes are issued; nothing on the way to the first
// write waits for that release. Warp 1 also writes the self row of the
// caller-visible metadata from the header and control[0] that warp 0
// prepared: those rows are consumed after the kernel, so they stay off the
// routing warp. tok is this CTA's token.
template <int kNumTopk, int kNumRanks, int kNumLocalExperts,
          ncclEpExpertIdKind_t kOutputKind, bool kCountCta, bool kLamportHdr, class Geometry, typename WeightT>
__forceinline__ __device__ void sendPreparedCountedTokenCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    CftSendContext<Geometry>& sender, const CftSelfDestination& self,
    const CftMessageLayout& msg,
    int tok, int warpId, int laneId, unsigned winMask) {
    if (laneId == 0) {
        EP_DEVICE_ASSERT(warpId == 0 || warpId == 1);
    }
    uint8_t* const tile = sender.tile(0);
    int* const dscratch = sender.destScratch;
    int* const control = reinterpret_cast<int*>(
        tile + Geometry::kPayloadOffset - 2 * sizeof(int));
    if (warpId == 0 && laneId == 0) {
        uint32_t phase = 0;
        const int ok = cftAwaitStagedPayload(
            sender, 0, &phase, args.timeoutCycles, args.asyncErrorFlag, args.currRank);
        control[1] = ok ? static_cast<int>(winMask) : 0;
    }
    // Publish the completed stage, route scratch and direct headers to the
    // independent remote/self issuers. The barrier is warp-pair scoped so the
    // six receive/helper warps remain available.
    syncSmGroup(kLsaCftSelfRemoteBarrier, 2 * 32);
    if (laneId == 0) {
        if (warpId == 0) {
            // Only the remote issuer consumes the winning-lane mask; avoid a
            // redundant shared load in every lane of both participating warps.
            winMask = static_cast<unsigned>(control[1]);
            if (winMask != 0u) {
                const uint64_t byteCntrOff = cft.parityOff + cft.bytesCntrBaseOff +
                    static_cast<uint64_t>(args.currRank) * 256;
                // The staging mbarrier is no longer live. Reuse its 16-byte
                // slot for fabric reports after explicitly invalidating the
                // completed TMA barrier: NCCL's transport is constructed on
                // it here. No other thread uses that barrier after the
                // warp-pair handoff above.
                mbarrier_inval(&sender.fabricSmem->bar);
                sender.fabric.init(ncclCoopThread{}, *sender.fabricSmem);
                cftPutToken<Geometry, false, true, true>(
                    sender, cft, self, msg, dscratch, tile, winMask,
                    byteCntrOff, args.currRank,
                    /*skipHdr=*/false, /*uncountedPayload=*/false);
                if constexpr (kCountCta) {
                    red_add_release_global(args.rankDone, 1);
                }
                cftReleaseCountedTileTerminal(
                    sender, args.timeoutCycles, args.asyncErrorFlag, args.currRank);
            } else if constexpr (kCountCta) {
                red_add_release_global(args.rankDone, 1);
            }
        } else {
            // The high control bits may carry the one-token destination mask;
            // only the low slot field determines whether self is present.
            const int selfSlot = ll_lsa_cft_unit_count_self_slot(
                static_cast<unsigned>(control[0]));
            if (selfSlot >= 0) {
                // prepareCountedToken published selfSlot+1 explicitly for this
                // issuer. Use it directly instead of rescanning every packed
                // destination descriptor to rediscover the self entry.
                if (Geometry::kForwardScales && self.scaleBase != nullptr) {
                    constexpr size_t scaleBytes = Geometry::kScaleBytes;
                    nccl_ep::cft::cft_tma_s2g(
                        self.payloadBase + static_cast<size_t>(selfSlot) * msg.hiddenBytes,
                        tile + Geometry::kPayloadOffset,
                        static_cast<unsigned>(msg.hiddenBytes));
                    nccl_ep::cft::cft_tma_s2g(
                        self.scaleBase + static_cast<size_t>(selfSlot) * scaleBytes,
                        tile + Geometry::kPayloadOffset + msg.hiddenBytes,
                        static_cast<unsigned>(scaleBytes));
                } else {
                    nccl_ep::cft::cft_tma_s2g(
                        self.payloadBase + static_cast<size_t>(selfSlot) * msg.payloadBytes,
                        tile + Geometry::kPayloadOffset,
                        static_cast<unsigned>(msg.payloadBytes));
                }
                nccl_ep::cft::cft_bulk_commit();
                nccl_ep::cft::cft_bulk_wait_all();
                nccl_ep::cft::cft_publish_bulk_stores_global();
            }
            // The elected routing publisher owns the complete self count.
            // This warp still drains the local TMA source read before exit,
            // but no longer performs a contended per-CTA counter RMW.
        }
    }
    if (warpId == 1) {
        // Self row of the caller-visible metadata. The header holds the
        // routing row exactly as the remote destinations receive it, so the
        // output expert follows the same rule as a remote row.
        const int selfSlot = ll_lsa_cft_unit_count_self_slot(
            static_cast<unsigned>(control[0]));
        const auto* const hdr = reinterpret_cast<const LsaCftCountedWireHeader<kNumTopk>*>(tile);
        int selfOutputExpert = -1;
        float topkWeight = 0.0f;
        if (selfSlot >= 0 && laneId < kNumTopk) {
            int wireExpert = static_cast<int>(hdr->expertIds[laneId]);
            if constexpr (kLamportHdr) {
                wireExpert -= 1;  // wire carries expert + 1 (0 = dropped)
            }
            selfOutputExpert = lsaCftPackedOutputExpert(wireExpert, args.currRank, kNumLocalExperts, kOutputKind);
            topkWeight = hdr->topkWeights[laneId];
        }
        const unsigned selfExpertMask = __ballot_sync(0xffffffffu, selfOutputExpert >= 0);
        if (selfSlot >= 0 && laneId < kNumTopk) {
            const size_t row = static_cast<size_t>(args.currRank) * args.handleMaxTokens + selfSlot;
            st_na_global(args.outRecvTopkIdx + row * kNumTopk + laneId, selfOutputExpert);
            lsaCftStoreWeight(args.outRecvTopkWeights + row * kNumTopk + laneId, topkWeight);
        }
        if (selfSlot >= 0 && laneId == 0) {
            const int slot = args.currRank * args.handleMaxTokens + selfSlot;
            int* const recvSrcInfo =
                args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1);
            recvSrcInfo[0] = tok;
            recvSrcInfo[1] = slot;
            if constexpr (kNumTopk > 1) {
                recvSrcInfo[2] = selfExpertMask != 0u ? __ffs(selfExpertMask) - 1 : -1;
            }
        }
    }
}

template <int kNumTopk, int kNumRanks, int kNumLocalExperts, int kNumWarps,
          int kTinyNumSms, int kPhases,
          ncclEpExpertIdKind_t kOutputKind, bool kCountCta, int kDestSplit, bool kLamportHdr,
          typename TopkIdxT, class Geometry, typename WeightT>
__forceinline__ __device__ bool dispatchCountedSendPhaseCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    CftSendContext<Geometry>& sender, const CftSelfDestination& self,
    const CftMessageLayout& msg,
    const LsaCftCounts& cnt,
    int smId, int warpId, int laneId, int numSms, int numEpochReaders, int preExpert, float preWeight) {
    int* const control = reinterpret_cast<int*>(
        sender.tile(0) + Geometry::kPayloadOffset - 2 * sizeof(int));
    unsigned winMask = 0;
    if (warpId == 0) {
        if (laneId == 0) {
            cftCheckBulkAlignment(self, msg);
            EP_DEVICE_ASSERT(args.recvDataWindow != ncclWindow_t{} && (cft.outputOffset % 16) == 0);
            if (msg.payloadBytes != msg.hiddenBytes) {
                EP_DEVICE_ASSERT(args.rcvScalesWin != ncclWindow_t{} &&
                                 (cft.scaleOutputOffset % 16) == 0);
            }
        }
        winMask = prepareCountedTokenCftLsa<
            kNumTopk, kNumRanks, kNumLocalExperts, kTinyNumSms,
            kOutputKind, kCountCta, kDestSplit, kLamportHdr, TopkIdxT>(
            args, sender, msg, smId / kDestSplit, smId % kDestSplit, numSms, laneId,
            preExpert, preWeight);
    }
    if constexpr (kCountCta) {
        // The count CTA publishes the counts from the routing input and owns
        // the counter reset and the epoch. This token CTA only sends, and
        // reports that its slot reservations are complete once its writes
        // are issued (sendPreparedCountedTokenCftLsa; the reset waits for
        // every token CTA). Every thread of this CTA has loaded the epoch
        // before that report (the barrier at the kernel entry), so the count
        // CTA may advance it as soon as the last report arrives.
        if (warpId == 0 || warpId == 1) {
            sendPreparedCountedTokenCftLsa<kNumTopk, kNumRanks, kNumLocalExperts, kOutputKind, true, kLamportHdr>(
                args, cft, sender, self, msg,
                smId / kDestSplit, warpId, laneId, winMask);
        }
        return true;
    }
    if (numSms == 1) {
        // Hand warp 0's prepared headers/counts to the last warp using a
        // two-warp named barrier. The last warp then publishes counts while
        // warp 0 concurrently issues the payload. This preserves
        // count/payload overlap without a CTA-wide barrier or an uncontended
        // source-wide election.
        EP_DEVICE_ASSERT(kNumWarps > 1);
        // The other warps join too.
        joinSendPairBarrier<kNumWarps>(warpId);
        if (warpId == kNumWarps - 1) {
            if constexpr (kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit) {
                const unsigned unitCountMask = ll_lsa_cft_unit_count_destination_mask(
                    static_cast<unsigned>(control[0]));
                lsaCftPublishCounts<true>(
                    args.rankSentCnt, numSms, kNumRanks, args.currRank,
                    cnt, args.windows, args.devComm,
                    args.asyncErrorFlag, laneId, /*countedPayload=*/true,
                    unitCountMask, cft.expectedReturnRows);
            } else {
                lsaCftPublishCounts(
                    args.rankSentCnt, numSms, kNumRanks, args.currRank,
                    cnt, args.windows, args.devComm,
                    args.asyncErrorFlag, laneId, /*countedPayload=*/true, 0u, cft.expectedReturnRows);
            }
#pragma unroll 1
            if constexpr (!(kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit)) {
                for (int r = laneId; r < kNumRanks; r += 32) {
                    args.rankSentCnt[r] = 0;
                }
            }
        }
        if (warpId == 0 || warpId == 1) {
            sendPreparedCountedTokenCftLsa<kNumTopk, kNumRanks, kNumLocalExperts, kOutputKind, false, kLamportHdr>(
                args, cft, sender, self, msg,
                smId, warpId, laneId, winMask);
            if (warpId == 0 && laneId == 0) {
                if constexpr (kLamportHdr) {
                    lsaCftEpochReadDone(args.epochState, kPhases, numEpochReaders);
                } else {
                    completeFullLowLatencyEpochImpl(
                        args.epochState, kPhases, /*shouldUpdate=*/true);
                }
            }
        }
        return true;
    }

    // Elect and publish as soon as every CTA has completed routing, while
    // counted byte targets independently protect remote payload reads: count
    // propagation overlaps TMA/fabric issue. The election controls publication
    // and epoch advancement only, not receive ownership.
    // Warp 0 first joins the other warps of its CTA; the election then orders every CTA's release before the count
    // words.
    joinSendPairBarrier<kNumWarps>(warpId);
    if (warpId == 0) {
        const bool receiveOwner = lsaCftFinishAndPublishCountedWarp(
            laneId, args.rankDone, numSms, kNumRanks, args.rankSentCnt,
            args.currRank, cnt, args.windows, args.devComm,
            args.asyncErrorFlag, args.epochState, kPhases, kLamportHdr ? numEpochReaders : 0,
            cft.expectedReturnRows);
        (void)receiveOwner;
    }
    if (warpId == 0 || warpId == 1) {
        sendPreparedCountedTokenCftLsa<kNumTopk, kNumRanks, kNumLocalExperts, kOutputKind, false, kLamportHdr>(
            args, cft, sender, self, msg,
            smId, warpId, laneId, winMask);
    }
    // Do not converge the CTA here.  Each remote counted-byte target gates
    // both its header and payload, and nothing in the kernel reads the self
    // rows that warp 1 writes.  The caller consumes direct payloads and
    // metadata only after kernel completion.  Receive-group barriers below still
    // join the warps that share one source, while groups made entirely of
    // helper warps can begin polling/materializing metadata in parallel
    // with warp 0's remote puts and warp 1's self TMA store.
    return true;
}
#endif  // NCCL_EP_CFT_DEVICE_SUPPORTED

// Participants: complete warp 0. Header helpers may run concurrently; they
// never touch payload tiles or descriptor scratch. Per-token source-read waits
// protect the two-slot TMA ring; capacity drains remain inside lsaCftSendToken.
// The final warp barrier joins lane 0's stream before the header-batch handoff.
template <int kNumTopk, typename TopkIdxT, class Geometry, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ void streamPayloadsCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    CftSendContext<Geometry>& sender, const CftSelfDestination& self, const CftMessageLayout& msg,
    const LsaCftSmem<kMaskWords, kRanks>& cs, const int* list, const int* nd, uint8_t* hdrBatch,
    int nTok, int smId, int numSms, int laneId) {
    for (int j = 0; j < nTok; ++j) {
        lsaCftSendToken<kNumTopk>(
            sender, cft, self, msg, cs, list, nd, hdrBatch, j, nTok, smId, numSms,
            static_cast<const TopkIdxT*>(args.inTopkIdx), args.inTopkWeights,
            static_cast<const int4*>(args.inData), msg.hiddenBytes / sizeof(int4),
            static_cast<const uint8_t*>(args.inScalesBuf),
            args.currRank, laneId, args.timeoutCycles, args.asyncErrorFlag);
    }
    __syncwarp();
}

// Participants: entire CTA. Warp 0 streams payloads; helper warps preprocess
// routes/clears and, for zero-copy, prepare independent headers.
// Barrier A joins preprocessing before reservation. The two conditional CTA
// barriers publish reservations to header helpers and join their stores before
// header puts, preserving their overlap with payload streaming.
// Returns the source-wide last-SEND-CTA election after final publication/reset.
template <int kNumTopk, typename TopkIdxT, class Geometry, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ bool dispatchSendPhaseCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    CftSendContext<Geometry>& sender, const CftSelfDestination& self, const CftMessageLayout& msg,
    LsaCftSmem<kMaskWords, kRanks>& cs, int* list, int* nd, uint8_t* hdrBatch,
    const LsaCftCounts& cnt,
    int smId, int warpId, int laneId, int numSms, int numWarps, int numLocalExperts, int nTok) {
    if (warpId == 0) {
        if (laneId == 0) {
            cftCheckBulkAlignment(self, msg);
            if constexpr (Geometry::kZeroCopy) {
                EP_DEVICE_ASSERT(args.recvDataWindow != ncclWindow_t{} && (cft.outputOffset % 16) == 0);
                if constexpr (Geometry::kForwardScales) {
                    EP_DEVICE_ASSERT(args.rcvScalesWin != ncclWindow_t{} &&
                                     (cft.scaleOutputOffset % 16) == 0);
                }
            }
            if (nTok > 0) {
                const uint8_t* firstScales = Geometry::kForwardScales
                    ? static_cast<const uint8_t*>(args.inScalesBuf) +
                        static_cast<size_t>(smId) * Geometry::kScaleBytes
                    : nullptr;
                cftStagePayload(sender, 0, static_cast<const int4*>(args.inData) +
                                static_cast<size_t>(smId) * (msg.hiddenBytes / sizeof(int4)),
                                msg, firstScales);
            }
        }
    } else {
        preprocessRoutingCftLsa<kNumTopk, TopkIdxT>(
            args, smId, warpId, laneId, numSms, numWarps, numLocalExperts, nTok, list, nd, cs);
    }
    __syncthreads();  // barrier A

    if (warpId == 0) {
        lsaCftReserve(cs, args.rankSentCnt, args.numRanks, laneId);
    }
    if constexpr (Geometry::kZeroCopy) {
        __syncthreads();  // reservation handoff to header helpers
        if (warpId != 0) {
            lsaCftPrepareHeaders<kNumTopk>(
                self, msg, cs, list, nd, hdrBatch, nTok, smId, numSms,
                static_cast<const TopkIdxT*>(args.inTopkIdx), args.inTopkWeights, args.currRank,
                warpId - 1, numWarps - 1, laneId);
        }
    }
    if (warpId == 0) {
        streamPayloadsCftLsa<kNumTopk, TopkIdxT>(
            args, cft, sender, self, msg, cs, list, nd, hdrBatch, nTok, smId, numSms, laneId);
    }
    if constexpr (Geometry::kZeroCopy) {
        __syncthreads();  // header stores precede Generic->Fabric release
    }
    // Warp 0 lane 0 completes headers, self TMA stores, and Fabric writes.
    // Barrier B joins that completion before self readiness and final publication.
    // Transport timeouts remain fatal before either readiness publication.
    if (warpId == 0) {
        if constexpr (Geometry::kZeroCopy) {
            if (laneId == 0) {
                lsaCftPutHeaderBatch(sender, cft, msg, cs, hdrBatch, args.numRanks,
                                     args.currRank, args.timeoutCycles, args.asyncErrorFlag);
            }
        }
        if (laneId == 0) {
            cftDrainSender(sender, args.timeoutCycles, args.asyncErrorFlag, args.currRank);
            ncclMemFence(ncclCoopThread{}, cuda::memory_order_release,
                         ncclMemProxyType::Fabric, ncclMemProxyType::Generic,
                         ncclMemFenceScope::Sys);
        }
    }
    __syncthreads();  // barrier B
    return lsaCftFinishAndPublish(
        warpId, numWarps, laneId, args.rankDone, numSms, args.numRanks, args.rankSentCnt,
        args.currRank, cnt, args.windows, args.devComm, args.asyncErrorFlag, cft.expectedReturnRows);
}

// Participants: the first lane of an active receive group. Owns its byte
// target.
//   kLocalCounted: this kernel is the compact counted kernel.
//   kMixedSources: a peer of this operation may use the other kernel, so the
//                  flag in its packed count selects its completion rule.
// A compact counted kernel whose peers are all compact (kLocalCounted without
// kMixedSources) compiles out flag decoding and every ordinary-put branch.
// countedMsgBytes is the message size of a counted source: the compact header
// plus payload whenever a compact source is possible. kGroupRows is the
// number of rows this receive group records per iteration (compact kernel).
// cft addresses the parity copy of this dispatch, `bank` (its epoch bank).
template <bool kLocalCounted, bool kMixedSources, int kTailFillCtas, int kGroupRows,
          bool kCountCta, bool kLamportHdr, typename WeightT>
__forceinline__ __device__ void awaitSourceCountCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft, size_t bank,
    const LsaCftCounts& cnt, size_t countedMsgBytes, int numSms, int numLocalExperts,
    int srcRank, int rankLaneIdx) {
    (void)bank;  // read by the record request of the tail-fill CTAs only
    constexpr bool kAllSourcesCounted = kLocalCounted && !kMixedSources;
    const bool selfSrc = srcRank == args.currRank;
    if constexpr (kLamportHdr) {
        // The receive warps poll a remote source's headers before its count
        // arrives (recordCompactRowsLamportEarlyCftLsa); only self waits here.
        static_assert(kLocalCounted && kTailFillCtas == 0, "Lamport headers: compact counted kernel, no tail-fill CTAs");
        if (!selfSrc) {
            return;
        }
    }
    const auto startTime = clock64();
    unsigned w;
    while (true) {
        w = lsaCftLoadCount(cnt, srcRank);
        unsigned want;
        if constexpr (kLocalCounted) {
            // Every remote source publishes once, and so does the compact
            // counted self word.
            want = 1u;
        } else {
            const bool counted = (w & kLsaCftCountedFlag) != 0u;
            want = ll_lsa_cft_expected_arrivals(selfSrc, counted, numSms);
        }
        const unsigned arrived = (w >> kLsaCftCtaShift) & kLsaCftArrivalMask;
        if (arrived == want) {
            break;
        }
        if (static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
            cftReportRecvFailure(args.asyncErrorFlag, args.currRank, srcRank, -1, "dispatch count (packed word)");
            break;
        }
    }
    if constexpr (!kMixedSources) {
        // Built for sources of this kernel's own form only. The packed word is
        // final here (a timeout has trapped above), and its flag says which
        // kernel the source ran.
        if (!selfSrc && ((w & kLsaCftCountedFlag) != 0u) != kLocalCounted) {
            cftReportOtherKernelSource(args.asyncErrorFlag, args.currRank, srcRank,
                                       (w & kLsaCftCountedFlag) != 0u);
        }
    }
    const bool srcCounted = !selfSrc &&
        (kAllSourcesCounted || (w & kLsaCftCountedFlag) != 0u);
    // Rows of this source that the tail-fill CTAs record instead of this
    // group: every general-kernel source, and a compact source too large for
    // the group (ll_lsa_cft_wide_recv).
    bool wideSrc = false;
    if constexpr (kTailFillCtas > 0) {
        static_assert(kLocalCounted, "tail-fill CTAs belong to the compact counted kernel");
        wideSrc = !selfSrc &&
            (!srcCounted || ll_lsa_cft_wide_recv(static_cast<int>(w & kLsaCftTokenMask), kGroupRows));
        // The packed word is final. Unless the tail-fill CTAs also record
        // this source's rows, request the unused-row fill now, so they work
        // while this lane waits for the payload below. Otherwise the request
        // follows the acquire of the source's headers. With a count CTA in
        // the launch, the tail-fill CTAs start the plain fill of every
        // source themselves as soon as its count arrives (lsaCftTailFillCta,
        // same wide rule).
        if constexpr (!kCountCta) {
            if (!wideSrc) {
                lsaCftRequestTailFill<kTailFillCtas>(
                    args.cft.unusedTopkRowsFill, srcRank, static_cast<int>(w & kLsaCftTokenMask));
            }
        }
    }
    if constexpr (!kLocalCounted) {
        if (!selfSrc) {
            // The general kernel writes -1 over every ID row in its send phase.
            // Wait until every local CTA has marked that pass complete before
            // this group stores live rows, for a counted source as well: its
            // byte target orders its own header and payload, not this rank's
            // sentinel pass. Uncounted rounds also use that publication to join
            // every local CTA before generic receive-buffer reads.
            while (((lsaCftLoadCount(cnt, args.currRank) >>
                     kLsaCftCtaShift) & kLsaCftArrivalMask) < static_cast<unsigned>(numSms)) {
                if (static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
                    cftReportRecvFailure(args.asyncErrorFlag, args.currRank, args.currRank, -1,
                                         "dispatch count (own sentinel mark)");
                    break;
                }
            }
            (void)ld_acquire_global(cnt.bank + args.currRank);
        }
    }
    if (selfSrc) {
        (void)ld_acquire_global(cnt.bank + srcRank);
    } else if constexpr (!kAllSourcesCounted) {
        if (!srcCounted) {
            // An ordinary message is made visible by the source's release count.
            // A counted source carries its header through fabric instead; the CFT
            // byte-counter acquire below is its sole data-visibility edge, so a
            // system acquire on the size-only count is redundant.
            (void)ld_acquire_sys_global(cnt.bank + srcRank);
        }
    }
    compiler_fence();
    if (!selfSrc) {
        const int n = static_cast<int>(w & kLsaCftTokenMask);
        // An uncounted source's packed count is its completion signal. A
        // counted source whose header also traveled through fabric must wait
        // here because metadata consumes that header next.
        if constexpr (kAllSourcesCounted) {
            cftAwaitPayload(
                cftRecvChannel(cft, srcRank, rankLaneIdx, numLocalExperts), n, countedMsgBytes,
                args.timeoutCycles, args.asyncErrorFlag, args.currRank, srcRank, rankLaneIdx);
        } else {
            if (srcCounted) {
                cftAwaitPayload(
                    cftRecvChannel(cft, srcRank, rankLaneIdx, numLocalExperts), n, countedMsgBytes,
                    args.timeoutCycles, args.asyncErrorFlag, args.currRank, srcRank, rankLaneIdx);
            } else {
                ncclMemFence(ncclCoopThread{}, cuda::memory_order_acquire,
                             ncclMemProxyType::Fabric,
                             ncclMemProxyType::Generic,
                             ncclMemFenceScope::Sys);
            }
        }
        if constexpr (kTailFillCtas > 0) {
            if (wideSrc) {
                // The tail-fill CTAs read these headers from the parity copy named here.
                lsaCftRequestTailFill<kTailFillCtas>(
                    args.cft.unusedTopkRowsFill, srcRank, n,
                    kCftUnusedTopkRowsFillRecordFlag | (srcCounted ? 0ull : kCftUnusedTopkRowsFillOrdinaryFlag) |
                        (bank != 0 ? kCftUnusedTopkRowsFillBankFlag : 0ull));
            }
        }
    }
}

// Participants: entire CTA, even when a receive group has no assigned rank lane.
// Each active group's first lane waits for the source count and follows
// its completion rule. Remote Lamport sources skip this wait.
// Named barriers release only that group's warps; with >14 groups the final
// CTA-wide barrier MUST include inactive groups. Compiler fences keep
// ordinary header loads after the acquire and the group/CTA handoff.
template <bool kLocalCounted, bool kMixedSources,
          int kNumRanks, int kNumWarpGroups,
          int kNumWarpsPerGroup, int kRecvLanesPerRank, int kTailFillCtas,
          int kRecvRowsPerWarp, bool kCountCta, bool kLamportHdr, typename WeightT>
__forceinline__ __device__ void syncAndRecvCountsCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft, size_t bank,
    const LsaCftCounts& cnt, size_t countedMsgBytes, int laneId, int numSms, int numLocalExperts,
    int warpGroupId, int subWarpId, int responsibleRecvGroup) {
    constexpr bool kPerGroupRelease = kNumWarpGroups + kLsaCftGroupBarrierBase <= 16;
    if (responsibleRecvGroup < kNumRanks * kRecvLanesPerRank) {
        const int srcRank = responsibleRecvGroup / kRecvLanesPerRank;
        const int rankLaneIdx = responsibleRecvGroup % kRecvLanesPerRank;
        if (subWarpId == 0 && laneId == 0) {
            awaitSourceCountCftLsa<kLocalCounted, kMixedSources, kTailFillCtas,
                                   kNumWarpsPerGroup * kRecvRowsPerWarp, kCountCta, kLamportHdr>(
                args, cft, bank, cnt, countedMsgBytes,
                numSms, numLocalExperts, srcRank, rankLaneIdx);
        }
        if constexpr (kPerGroupRelease) {
            if constexpr (kNumWarpsPerGroup == 1) {
                __syncwarp();
            } else {
                syncSmGroup(kLsaCftGroupBarrierBase + warpGroupId, kNumWarpsPerGroup * 32);
            }
        }
    }
    if constexpr (!kPerGroupRelease) {
        __syncthreads();
    }
    compiler_fence();
}
#endif  // NCCL_EP_CFT_DEVICE_SUPPORTED

// One lane's share of a compact counted wire header: up to two packed
// expert-ID words and weights, and the token index (first lane of the row).
template <int kNumTopk, int kRowsPerWarp>
struct LsaCftCompactRowImage {
    static constexpr int kLanesPerRow = 32 / kRowsPerWarp;
    static constexpr int kEntriesPerLane = (kNumTopk + kLanesPerRow - 1) / kLanesPerRow;
    unsigned packedExperts[kEntriesPerLane];
    float weights[kEntriesPerLane];
    int tokenId;
};

// Issue the loads of one row. Separate from the stores below so that a
// caller can issue the loads of several rows before it consumes any of them:
// the headers were written by the fabric and each batch misses.
template <int kNumTopk, int kRowsPerWarp>
__forceinline__ __device__ LsaCftCompactRowImage<kNumTopk, kRowsPerWarp> loadCompactCountedRowCftLsa(
    const LsaCftCountedWireHeader<kNumTopk>* hdr, int rowLane, bool rowActive) {
    static_assert(kRowsPerWarp == 1 || kRowsPerWarp == 2 ||
                      kRowsPerWarp == 4 || kRowsPerWarp == 8,
                  "counted metadata supports one, two, four, or eight rows per warp");
    using Image = LsaCftCompactRowImage<kNumTopk, kRowsPerWarp>;
    static_assert(Image::kEntriesPerLane <= 2,
                  "a counted metadata lane handles at most two top-k entries");
    Image image;
#pragma unroll
    for (int entry = 0; entry < Image::kEntriesPerLane; ++entry) {
        const int topkLane = rowLane + entry * Image::kLanesPerRow;
        image.packedExperts[entry] = 0u;
        image.weights[entry] = 0.0f;
        if (rowActive && topkLane < kNumTopk) {
            image.packedExperts[entry] = static_cast<unsigned>(ld_nc_global(
                reinterpret_cast<const int*>(hdr->expertIds) + topkLane / 2));
            image.weights[entry] = ld_nc_global(hdr->topkWeights + topkLane);
        }
    }
    image.tokenId = rowActive && rowLane == 0 ? ld_nc_global(&hdr->tokenId) : 0;
    return image;
}

// Materialize one loaded compact header row. This preserves the ordinary
// rank-major output contract while avoiding the ordinary header's per-entry
// padding on the fabric wire. Every lane of the warp executes every ballot.
// kLamportHdr: the image holds the ids as they travel with Lamport headers, id + 1 (0 = dropped).
template <int kNumTopk, ncclEpExpertIdKind_t kOutputKind, int kRowsPerWarp, bool kLamportHdr, typename WeightT>
__forceinline__ __device__ void storeCompactCountedRowCftLsa(
    const LsaCftCompactRowImage<kNumTopk, kRowsPerWarp>& image, int slot, int laneId, int rowLane,
    bool rowActive, int* recvSrcInfo,
    int32_t* outRecvTopkIdx, WeightT* outRecvTopkWeights,
    int numLocalExperts, int currRank) {
    static_assert(kOutputKind == NCCL_EP_EXPERT_ID_LOCAL ||
                      kOutputKind == NCCL_EP_EXPERT_ID_GLOBAL,
                  "compact counted output expert IDs must be local or global");
    constexpr int kLanesPerRow = 32 / kRowsPerWarp;
    constexpr int kEntriesPerLane = (kNumTopk + kLanesPerRow - 1) / kLanesPerRow;
    const int rowGroup = laneId / kLanesPerRow;
    unsigned currRankMask = 0u;
#pragma unroll
    for (int entry = 0; entry < kEntriesPerLane; ++entry) {
        const int topkLane = rowLane + entry * kLanesPerRow;
        int globalExpert = -1;
        if (rowActive && topkLane < kNumTopk) {
            globalExpert = static_cast<int>((image.packedExperts[entry] >> (16 * (topkLane & 1))) & 0xffffu);
            if constexpr (kLamportHdr) {
                globalExpert -= 1;  // wire carries expert + 1 (0 = dropped)
            }
        }
        const int outputExpert = rowActive && topkLane < kNumTopk
            ? lsaCftPackedOutputExpert(globalExpert, currRank, numLocalExperts, kOutputKind)
            : -1;
        // For the eight-row specialization, the first ballot covers top-k
        // entries 0..3 and the second 4..7.
        const unsigned allRowsMask = __ballot_sync(0xffffffffu, outputExpert >= 0);
        unsigned rowMatches;
        if constexpr (kRowsPerWarp == 1) {
            rowMatches = allRowsMask;
        } else {
            constexpr unsigned kRowMask = (1u << kLanesPerRow) - 1u;
            rowMatches = (allRowsMask >> (rowGroup * kLanesPerRow)) & kRowMask;
        }
        // kEntriesPerLane == 2 implies kLanesPerRow <= 16 (top-k <= 32).
        currRankMask |= rowMatches << ((entry * kLanesPerRow) & 31);
        if (rowActive && topkLane < kNumTopk) {
            st_na_global(
                outRecvTopkIdx + static_cast<size_t>(slot) * kNumTopk + topkLane,
                outputExpert);
            lsaCftStoreWeight(
                outRecvTopkWeights + static_cast<size_t>(slot) * kNumTopk + topkLane,
                image.weights[entry]);
        }
    }
    if (rowActive && rowLane == 0) {
        recvSrcInfo[0] = image.tokenId;
        recvSrcInfo[1] = slot;
        if constexpr (kNumTopk > 1) {
            recvSrcInfo[2] = currRankMask != 0u ? __ffs(currRankMask) - 1 : -1;
        }
    }
}

template <int kNumTopk, ncclEpExpertIdKind_t kOutputKind, int kRowsPerWarp, typename WeightT>
__forceinline__ __device__ void recordCompactCountedMetadataCftLsa(
    const LsaCftCountedWireHeader<kNumTopk>* hdr, int slot, int laneId, int rowLane,
    bool rowActive, int* recvSrcInfo,
    int32_t* outRecvTopkIdx, WeightT* outRecvTopkWeights,
    int numLocalExperts, int currRank) {
    const auto image = loadCompactCountedRowCftLsa<kNumTopk, kRowsPerWarp>(hdr, rowLane, rowActive);
    storeCompactCountedRowCftLsa<kNumTopk, kOutputKind, kRowsPerWarp, false>(
        image, slot, laneId, rowLane, rowActive, recvSrcInfo,
        outRecvTopkIdx, outRecvTopkWeights, numLocalExperts, currRank);
}

// Participants: one complete warp of a receive group. Records the compact
// rows this warp owns of a source with numRecvTokens rows: row
// firstRow + j * rowStride + lane group, kRows rows per pass. The loads of
// kLsaCftRecordBatch passes are issued before the first one is consumed, so
// a source of a few passes costs one load latency: the headers were written
// by the fabric and every pass misses. The images of all passes are live at
// once, which costs registers per thread in every CTA of the kernel, and
// with them the blocks of the kernel a device holds at once: 608, 456 and
// 304 on GB200 for 1, 2 and 4 passes. Two passes were as fast as four on 8
// and 16 ranks and up to 0.4 us faster than one (see the design note); this
// constant is the one place to trade the two (1 = no batching). The Lamport
// early poll (pollCompactRowsLamportEarlyCftLsa) batches the same passes.
constexpr int kLsaCftRecordBatch = 2;
template <int kNumTopk, int kNumRanks, ncclEpExpertIdKind_t kOutputKind, int kRows, typename WeightT>
__forceinline__ __device__ void recordCompactRowsCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const uint8_t* headers, int srcRank, int numRecvTokens,
    int firstRow, int rowStride, int numLocalExperts, int laneId) {
    constexpr size_t kCompactHdrBytes = sizeof(LsaCftCountedWireHeader<kNumTopk>);
    constexpr int kLanesPerRow = 32 / kRows;
    const int rowGroup = laneId / kLanesPerRow;
    const int rowLane = laneId % kLanesPerRow;
#pragma unroll 1
    for (int rowBase = firstRow; rowBase < numRecvTokens; rowBase += rowStride * kLsaCftRecordBatch) {
        LsaCftCompactRowImage<kNumTopk, kRows> images[kLsaCftRecordBatch];
#pragma unroll
        for (int pass = 0; pass < kLsaCftRecordBatch; ++pass) {
            const int i = rowBase + pass * rowStride + rowGroup;
            const bool rowActive = i < numRecvTokens;
            // Inactive lane groups still take part in the ballots of the
            // store; point them at row zero and guard every load and store.
            const int safeI = rowActive ? i : 0;
            images[pass] = loadCompactCountedRowCftLsa<kNumTopk, kRows>(
                reinterpret_cast<const LsaCftCountedWireHeader<kNumTopk>*>(
                    headers + static_cast<size_t>(safeI) * kCompactHdrBytes),
                rowLane, rowActive);
        }
#pragma unroll
        for (int pass = 0; pass < kLsaCftRecordBatch; ++pass) {
            const int i = rowBase + pass * rowStride + rowGroup;
            const bool rowActive = i < numRecvTokens;
            const int safeI = rowActive ? i : 0;
            const int slot = srcRank * args.handleMaxTokens + safeI;
            storeCompactCountedRowCftLsa<kNumTopk, kOutputKind, kRows, false>(
                images[pass], slot, laneId, rowLane, rowActive,
                args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1),
                args.outRecvTopkIdx, args.outRecvTopkWeights, numLocalExperts, args.currRank);
        }
    }
}

// The even route owns each packed ID word, including an unpaired final ID.
template <int kNumTopk, int kRowsPerWarp, int kBatch>
__forceinline__ __device__ void lamportRearmConsumedCftLsa(
    const LsaCftCountedWireHeader<kNumTopk>* const* hdrs, int rowLane, unsigned consumed) {
    using Image = LsaCftCompactRowImage<kNumTopk, kRowsPerWarp>;
    constexpr int kWordsPerPass = 2 * Image::kEntriesPerLane + 1;
#pragma unroll
    for (int pass = 0; pass < kBatch; ++pass) {
        const int base = pass * kWordsPerPass;
#pragma unroll
        for (int entry = 0; entry < Image::kEntriesPerLane; ++entry) {
            const int topkLane = rowLane + entry * Image::kLanesPerRow;
            if (((consumed >> (base + 2 * entry)) & 1u) && (topkLane & 1) == 0) {
                st_volatile_global</*memory=*/false>(
                    const_cast<int*>(reinterpret_cast<const int*>(hdrs[pass]->expertIds) + topkLane / 2),
                    lamport::kSentinel);
            }
            if ((consumed >> (base + 2 * entry + 1)) & 1u) {
                st_volatile_global</*memory=*/false>(
                    const_cast<int*>(reinterpret_cast<const int*>(hdrs[pass]->topkWeights + topkLane)),
                    lamport::kSentinel);
            }
        }
        if ((consumed >> (base + 2 * Image::kEntriesPerLane)) & 1u) {
            st_volatile_global</*memory=*/false>(const_cast<int*>(&hdrs[pass]->tokenId), lamport::kSentinel);
        }
    }
}

// A full warp polls one batch of Lamport headers. While n is unknown, lane 0
// also polls the source count and broadcasts it so the warp drops rows at or beyond n.
// Once n is known, the owner (cnt != nullptr) can poll the byte counter along the way.
// On success, n is known and all live header words in the batch have been read.
// The caller stores the rows and re-arms the words marked in `consumed`.
// If `cntPending` is still set, the counter owner finishes the byte wait in
// awaitCounterLamportCftLsa.
template <int kNumTopk, int kRowsPerWarp, int kBatch, typename WeightT>
__forceinline__ __device__ void pollCompactRowsLamportEarlyCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const LsaCftCountedWireHeader<kNumTopk>* const* hdrs,
    const int* rowIdx, bool* rowActive, int rowLane, int laneId, int srcRank,
    LsaCftCompactRowImage<kNumTopk, kRowsPerWarp>* images, const LlSignalWord* cntWord, uint32_t cntTag, int& n,
    const uint64_t* cnt, uint64_t prevTarget, uint64_t bytesPerMsg, uint64_t& cntTarget, bool& cntPending,
    unsigned& consumed) {
    using Image = LsaCftCompactRowImage<kNumTopk, kRowsPerWarp>;
    constexpr int kWordsPerPass = 2 * Image::kEntriesPerLane + 1;
    constexpr int kCntBit = kBatch * kWordsPerPass;
    static_assert(kCntBit + 1 <= 32, "need mask fits one word");
    // Re-arm of a consumed word (sentinel store) is the caller's, behind the row stores.
    unsigned need = 0u;
    consumed = 0u;
    if (n >= 0 && cnt != nullptr && cntPending) {
        need |= 1u << kCntBit;
    }
#pragma unroll
    for (int pass = 0; pass < kBatch; ++pass) {
#pragma unroll
        for (int entry = 0; entry < Image::kEntriesPerLane; ++entry) {
            images[pass].packedExperts[entry] = 0u;
            images[pass].weights[entry] = 0.0f;
            if (rowActive[pass] && rowLane + entry * Image::kLanesPerRow < kNumTopk) {
                need |= 3u << (pass * kWordsPerPass + 2 * entry);
            }
        }
        images[pass].tokenId = 0;
        if (rowActive[pass] && rowLane == 0) {
            need |= 1u << (pass * kWordsPerPass + 2 * Image::kEntriesPerLane);
        }
    }
    const auto startTime = clock64();
    int it = 0;
    // Loop on the header words and the count only: the counter owner polls
    // the byte counter on the way, but its rows are stored as soon as their
    // headers are in; the caller finishes the counter wait after the stores.
    while (__any_sync(0xffffffffu, (need & ~(1u << kCntBit)) != 0u) || n < 0) {
        // Round, step 1: issue every pending load (and the count word while n is unknown).
        unsigned got[kBatch][kWordsPerPass];
        unsigned long long gotCnt = 0ull;
        unsigned gotWord = 0u;
#pragma unroll
        for (int pass = 0; pass < kBatch; ++pass) {
            const int base = pass * kWordsPerPass;
#pragma unroll
            for (int entry = 0; entry < Image::kEntriesPerLane; ++entry) {
                const int topkLane = rowLane + entry * Image::kLanesPerRow;
                got[pass][2 * entry] = lamport::kSentinel;
                got[pass][2 * entry + 1] = lamport::kSentinel;
                if ((need >> (base + 2 * entry)) & 1u) {
                    got[pass][2 * entry] = static_cast<uint32_t>(ld_volatile_global(
                        reinterpret_cast<const int*>(hdrs[pass]->expertIds) + topkLane / 2));
                }
                if ((need >> (base + 2 * entry + 1)) & 1u) {
                    got[pass][2 * entry + 1] = static_cast<uint32_t>(ld_volatile_global(
                        reinterpret_cast<const int*>(hdrs[pass]->topkWeights + topkLane)));
                }
            }
            got[pass][2 * Image::kEntriesPerLane] = lamport::kSentinel;
            if ((need >> (base + 2 * Image::kEntriesPerLane)) & 1u) {
                got[pass][2 * Image::kEntriesPerLane] = static_cast<uint32_t>(ld_volatile_global(&hdrs[pass]->tokenId));
            }
        }
        if ((need >> kCntBit) & 1u) {
            gotCnt = ld_relaxed_sys_global</*memory=*/false>(cnt);
        }
        if (n < 0 && laneId == 0) {
            gotWord = static_cast<unsigned>(ll_signal_value(ld_relaxed_sys_global</*memory=*/false>(cntWord), cntTag));
        }
        // Step 2: consume what arrived.
#pragma unroll
        for (int pass = 0; pass < kBatch; ++pass) {
            const int base = pass * kWordsPerPass;
#pragma unroll
            for (int entry = 0; entry < Image::kEntriesPerLane; ++entry) {
                const unsigned idWord = got[pass][2 * entry];
                if (((need >> (base + 2 * entry)) & 1u) && idWord != lamport::kSentinel) {
                    images[pass].packedExperts[entry] = idWord;
                    need &= ~(1u << (base + 2 * entry));
                    consumed |= 1u << (base + 2 * entry);
                }
                const unsigned wWord = got[pass][2 * entry + 1];
                if (((need >> (base + 2 * entry + 1)) & 1u) && wWord != lamport::kSentinel) {
                    images[pass].weights[entry] = __uint_as_float(wWord);
                    need &= ~(1u << (base + 2 * entry + 1));
                    consumed |= 1u << (base + 2 * entry + 1);
                }
            }
            const unsigned tWord = got[pass][2 * Image::kEntriesPerLane];
            if (((need >> (base + 2 * Image::kEntriesPerLane)) & 1u) && tWord != lamport::kSentinel) {
                images[pass].tokenId = static_cast<int>(tWord);
                need &= ~(1u << (base + 2 * Image::kEntriesPerLane));
                consumed |= 1u << (base + 2 * Image::kEntriesPerLane);
            }
        }
        if (((need >> kCntBit) & 1u) &&
            (gotCnt - static_cast<unsigned long long>(cntTarget)) <= (~0ull >> 1)) {
            need &= ~(1u << kCntBit);
            cntPending = false;
        }
        if (n < 0) {
            // The count word: one publication per remote source.
            int nLane = -1;
            if (laneId == 0 && ((gotWord >> kLsaCftCtaShift) & kLsaCftArrivalMask) == 1u) {
                nLane = static_cast<int>(gotWord & kLsaCftTokenMask);
            }
            nLane = __shfl_sync(0xffffffffu, nLane, 0);
            if (nLane >= 0) {
                n = nLane;
#pragma unroll
                for (int pass = 0; pass < kBatch; ++pass) {
                    if (rowIdx[pass] >= n) {
                        // No row of this dispatch: a word read here is not this dispatch's to re-arm.
                        rowActive[pass] = false;
                        need &= ~(((1u << kWordsPerPass) - 1u) << (pass * kWordsPerPass));
                        consumed &= ~(((1u << kWordsPerPass) - 1u) << (pass * kWordsPerPass));
                    }
                }
                if (cnt != nullptr && cntPending) {
                    cntTarget = prevTarget + static_cast<uint64_t>(n) * bytesPerMsg;
                    need |= 1u << kCntBit;
                }
            }
        }
        if ((++it & 63) == 0 && static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
            if (laneId == 0) {
                if (n < 0) {
                    cftReportRecvFailure(args.asyncErrorFlag, args.currRank, srcRank, -1, "dispatch count (packed word)");
                } else if ((need >> kCntBit) & 1u) {
                    cftReportRecvFailure(args.asyncErrorFlag, args.currRank, srcRank, 0, "dispatch receive (lamport)");
                } else {
                    cftReportRecvFailure(args.asyncErrorFlag, args.currRank, srcRank, 0, "dispatch header (lamport)");
                }
            }
            if (n < 0) {
                // No count: no row of this dispatch is known, so the words stay as they are.
                n = 0;
                consumed = 0u;
            }
            break;
        }
    }
}

// Participants: one complete warp of a receive group, Lamport headers.
// Records the rows this warp owns of a remote source whose count is not yet
// known: the warp polls its rows from the first batch on, bounded by
// the handle token bound until the count arrives (then by the count). cnt (the
// group's counter owner only) is the source's byte counter, polled on the way
// toward cntTarget; cntPending says it is not reached yet and the caller
// finishes the wait (awaitCounterLamportCftLsa). Returns the count. A
// batch's rows are stored as soon as their words are in and its words are
// re-armed behind the stores.
template <int kNumTopk, int kNumRanks, ncclEpExpertIdKind_t kOutputKind, int kRows, typename WeightT>
__forceinline__ __device__ int recordCompactRowsLamportEarlyCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const uint8_t* headers, const LsaCftCounts& counts,
    int srcRank, int firstRow, int rowStride, int numLocalExperts, int laneId, const uint64_t* cnt,
    uint64_t prevTarget, uint64_t bytesPerMsg, uint64_t& cntTarget, bool& cntPending) {
    constexpr size_t kCompactHdrBytes = sizeof(LsaCftCountedWireHeader<kNumTopk>);
    constexpr int kLanesPerRow = 32 / kRows;
    const int rowGroup = laneId / kLanesPerRow;
    const int rowLane = laneId % kLanesPerRow;
    const LlSignalWord* const cntWord = counts.bank + srcRank;
    int n = -1;
    cntPending = cnt != nullptr;
    // Until the count is known: a count timeout leaves the byte target as it was (cftReportRecvFailure).
    cntTarget = prevTarget;
#pragma unroll 1
    for (int rowBase = firstRow;; rowBase += rowStride * kLsaCftRecordBatch) {
        const int bound = n >= 0 ? n : args.handleMaxTokens;
        if (rowBase >= bound) {
            break;
        }
        LsaCftCompactRowImage<kNumTopk, kRows> images[kLsaCftRecordBatch];
        const LsaCftCountedWireHeader<kNumTopk>* hdrs[kLsaCftRecordBatch];
        int rowIdx[kLsaCftRecordBatch];
        bool active[kLsaCftRecordBatch];
        unsigned consumed = 0u;
#pragma unroll
        for (int pass = 0; pass < kLsaCftRecordBatch; ++pass) {
            rowIdx[pass] = rowBase + pass * rowStride + rowGroup;
            active[pass] = rowIdx[pass] < bound;
            const int safeI = active[pass] ? rowIdx[pass] : 0;
            hdrs[pass] = reinterpret_cast<const LsaCftCountedWireHeader<kNumTopk>*>(
                headers + static_cast<size_t>(safeI) * kCompactHdrBytes);
        }
        pollCompactRowsLamportEarlyCftLsa<kNumTopk, kRows, kLsaCftRecordBatch>(
            args, hdrs, rowIdx, active, rowLane, laneId, srcRank, images, cntWord, counts.tag, n,
            cnt, prevTarget, bytesPerMsg, cntTarget, cntPending, consumed);
#pragma unroll
        for (int pass = 0; pass < kLsaCftRecordBatch; ++pass) {
            const int safeI = active[pass] ? rowIdx[pass] : 0;
            const int slot = srcRank * args.handleMaxTokens + safeI;
            storeCompactCountedRowCftLsa<kNumTopk, kOutputKind, kRows, true>(
                images[pass], slot, laneId, rowLane, active[pass],
                args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1),
                args.outRecvTopkIdx, args.outRecvTopkWeights, numLocalExperts, args.currRank);
        }
        // The rows are stored: re-arm their words for the next dispatch on this parity. Still inside this
        // kernel, so the order against that dispatch's writes is unchanged.
        lamportRearmConsumedCftLsa<kNumTopk, kRows, kLsaCftRecordBatch>(hdrs, rowLane, consumed);
    }
    if (n < 0) {
        // This warp owns no row below the handle token bound: wait for the count alone.
        LsaCftCompactRowImage<kNumTopk, kRows> images[kLsaCftRecordBatch];
        const LsaCftCountedWireHeader<kNumTopk>* hdrs[kLsaCftRecordBatch];
        int rowIdx[kLsaCftRecordBatch];
        bool active[kLsaCftRecordBatch];
        unsigned consumed = 0u;
#pragma unroll
        for (int pass = 0; pass < kLsaCftRecordBatch; ++pass) {
            rowIdx[pass] = 0;
            active[pass] = false;
            hdrs[pass] = reinterpret_cast<const LsaCftCountedWireHeader<kNumTopk>*>(headers);
        }
        pollCompactRowsLamportEarlyCftLsa<kNumTopk, kRows, kLsaCftRecordBatch>(
            args, hdrs, rowIdx, active, rowLane, laneId, srcRank, images, cntWord, counts.tag, n,
            cnt, prevTarget, bytesPerMsg, cntTarget, cntPending, consumed);
    }
    return n;
}

// Participants: the counter owner of a compact Lamport source. The rest of the
// byte counter wait recordCompactRowsLamportEarlyCftLsa left pending, then the
// advance of the owner's byte target.
// No Fabric-to-Generic acquire follows the wait: this kernel does not read the
// payload (a later kernel does, and the kernel boundary orders it), and each
// header word is checked against the sentinel on its own.
template <typename WeightT>
__forceinline__ __device__ void awaitCounterLamportCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const uint64_t* cnt, uint64_t* cumulTarget, uint64_t cntTarget,
    bool cntPending, int srcRank) {
    if (cntPending) {
        const auto startTime = clock64();
        while (true) {
            const unsigned long long got = ld_relaxed_sys_global</*memory=*/false>(cnt);
            if ((got - static_cast<unsigned long long>(cntTarget)) <= (~0ull >> 1)) {
                break;
            }
            if (static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
                cftReportRecvFailure(args.asyncErrorFlag, args.currRank, srcRank, 0, "dispatch receive (lamport)");
                break;
            }
        }
    }
    *cumulTarget = cntTarget;
}

// Participants: the complete warp that owns a compact Lamport source (lane 0 holds cnt and cumulTarget). The
// count outputs, the stale fill and the target copy need the count only: the warp does them while the byte
// counter is still pending and finishes that wait last.
template <int kNumTopk, bool kScalarIdTail, typename WeightT>
__forceinline__ __device__ void finishSourceLamportCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft, int srcRank, int n,
    int numLocalExperts, int laneId, const uint64_t* cnt, uint64_t* cumulTarget, uint64_t cntTarget,
    bool cntPending) {
    if (laneId == 0) {
        args.outSrcInfo[srcRank] = n;
        if (args.outRecvRankCounter != nullptr) {
            args.outRecvRankCounter[srcRank] = n;
        }
    }
    const size_t staleRows = args.handleMaxTokens > n
        ? static_cast<size_t>(args.handleMaxTokens - n)
        : 0;
    int32_t* const staleBase = args.outRecvTopkIdx +
        (static_cast<size_t>(srcRank) * args.handleMaxTokens + n) * kNumTopk;
    lsaCftFillStaleRows<kNumTopk, kScalarIdTail>(staleBase, staleRows, laneId);
    // Another handle of the group may run the general kernel, which keeps one byte target per
    // receive lane of a source. Copy the target lane 0 of this warp advances to the other
    // lanes, so that kernel starts from the source's true counted total.
    uint64_t* const targets = cft.cumulByteExpect + static_cast<size_t>(srcRank) * numLocalExperts;
    const uint64_t ownTarget = laneId == 0 ? cntTarget : 0ull;
    const uint64_t target =
        (static_cast<uint64_t>(__shfl_sync(0xffffffffu, static_cast<unsigned>(ownTarget >> 32), 0)) << 32) |
        __shfl_sync(0xffffffffu, static_cast<unsigned>(ownTarget), 0);
#pragma unroll 1
    for (int lane = 1 + laneId; lane < numLocalExperts; lane += 32) {
        targets[lane] = target;
    }
    if (cnt != nullptr) {
        awaitCounterLamportCftLsa(args, cnt, cumulTarget, cntTarget, cntPending, srcRank);
    }
}

// Participants: the complete counter warp of a remote Lamport source. Lane 0 polls the source's packed count word
// alone until it is final; returns the count to every lane (0 after a reported timeout).
template <typename WeightT>
__forceinline__ __device__ int awaitCountWordLamportCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const LsaCftCounts& counts, int srcRank, int laneId) {
    int nLane = 0;
    if (laneId == 0) {
        const LlSignalWord* const cntWord = counts.bank + srcRank;
        const auto startTime = clock64();
        while (true) {
            const unsigned w =
                static_cast<unsigned>(ll_signal_value(ld_relaxed_sys_global</*memory=*/false>(cntWord), counts.tag));
            if (((w >> kLsaCftCtaShift) & kLsaCftArrivalMask) == 1u) {
                nLane = static_cast<int>(w & kLsaCftTokenMask);
                break;
            }
            if (static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
                cftReportRecvFailure(args.asyncErrorFlag, args.currRank, srcRank, -1, "dispatch count (packed word)");
                break;
            }
        }
    }
    return __shfl_sync(0xffffffffu, nLane, 0);
}

// Compact layout: the complete row count of source `rank` from its packed count word, or -1 once `budgetCycles`
// have passed since `startTime` (the first wait of awaitSourceCountCftLsa; nothing is acquired, only the count
// is used). The word is written once per dispatch, so every reader that sees it complete sees the same count.
template <typename WeightT>
__forceinline__ __device__ int awaitCountWordCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const LsaCftCounts& cnt, int rank, int numSms, long long startTime,
    uint64_t budgetCycles) {
    while (true) {
        const unsigned w = lsaCftLoadCount(cnt, rank);
        const unsigned want =
            ll_lsa_cft_expected_arrivals(rank == args.currRank, (w & kLsaCftCountedFlag) != 0u, numSms);
        if (((w >> kLsaCftCtaShift) & kLsaCftArrivalMask) == want) {
            return static_cast<int>(w & kLsaCftTokenMask);
        }
        if (static_cast<uint64_t>(clock64() - startTime) > budgetCycles) {
            return -1;
        }
    }
}

// Participants: complete warps of active receive groups after readiness.
// Each warp owns disjoint output slots. Count decoding and fabric/split-buffer
// addressing stay here; the shared metadata helper sees only an interpreted
// header and output slot. Zero-copy skips payload copying; self always reads
// its split-layout headers, while staged remote headers precede their payloads.
template <int kNumTopk, bool kZeroCopy, bool kForwardScales,
          bool kCompactCountedHeader,
          bool kDirectSelfMetadata,
          int kNumRanks, int kNumWarpsPerGroup, int kRecvLanesPerRank,
          int kRecvRowsPerWarp,
          ncclEpExpertIdKind_t kRecvTopkIdxKind, LlFlatPlacement kFlat, bool kScalarIdTail,
          int kTailFillCtas, bool kMixedSources, bool kLamportHdr, typename WeightT>
__forceinline__ __device__ void recordRecvTokensCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    const LsaCftCounts& cnt, const void* recvBuf, size_t numBytesPerMsg,
    size_t dispatch_hdr_sz, size_t hiddenInt4, size_t scaleInt4, int laneId, int numLocalExperts,
    int subWarpId, int responsibleRecvGroup, int numSms, int generation, long long recvStartTime,
    int recvSlice, int recvSlices) {
    if (responsibleRecvGroup >= kNumRanks * kRecvLanesPerRank) {
        return;
    }
    (void)recvSlice;
    (void)recvSlices;
    static_assert(kRecvRowsPerWarp == 1 || kRecvRowsPerWarp == 2 ||
                      kRecvRowsPerWarp == 4 || kRecvRowsPerWarp == 8,
                  "receive metadata supports one, two, four, or eight rows per warp");
    static_assert(kNumTopk <= 2 * (32 / kRecvRowsPerWarp),
                  "each receive metadata lane handles at most two top-k entries");
    static_assert(kRecvRowsPerWarp == 1 || (kZeroCopy && kCompactCountedHeader),
                  "multi-row receive warps require compact counted zero-copy");
    static_assert(!kDirectSelfMetadata || (kZeroCopy && kRecvLanesPerRank == 1),
                  "direct self metadata requires direct payload output and one receive lane per source");
    static_assert(!kMixedSources || (kZeroCopy && ll_lsa_cft_inline_counted_shape(kNumTopk)),
                  "a compact counted peer requires direct output windows and a compact header shape");
    static_assert(!kMixedSources || !kCompactCountedHeader || kDirectSelfMetadata,
                  "a compact counted kernel never reads its own headers in the receive phase");
    constexpr int kLanesPerRow = 32 / kRecvRowsPerWarp;
    const int rowGroup = laneId / kLanesPerRow;
    const int rowLane = laneId % kLanesPerRow;
    const int srcRank = responsibleRecvGroup / kRecvLanesPerRank;
    const int rankLaneIdx = responsibleRecvGroup % kRecvLanesPerRank;
    int numRecvTokens;
    if constexpr (kLamportHdr) {
        // Every rank of a Lamport dispatch runs this kernel (call_dispatch), so no source has the other form.
        static_assert(kCompactCountedHeader && kZeroCopy && kTailFillCtas == 0 && kDirectSelfMetadata &&
                          !kMixedSources,
                      "early Lamport receive: compact counted zero-copy, no tail-fill CTAs, direct self metadata, "
                      "no mixed sources");
        if (srcRank == args.currRank && recvSlice > 0) {
            // Self is served by slice 0 alone (direct self metadata).
            return;
        }
        if (srcRank != args.currRank) {
            // The count is not awaited (awaitSourceCountCftLsa): the warps poll
            // the headers right away and learn the count on the way. The row
            // warps of a source, slice by slice, take its rows in turn. With two
            // or more warps per receive group the last warp of slice 0 is the
            // source's counter warp instead: it takes no rows and polls nothing
            // but the count word and then the byte counter, so header words
            // and row stores never sit between two reads of the counter. It
            // exists while the other warps still take a full batch of the
            // handle's token bound in one round; otherwise, and in a group of
            // one warp, the first warp of slice 0 keeps the counter with its rows.
            constexpr int kSliceWarps = kNumWarpsPerGroup * kRecvLanesPerRank;
            const uint8_t* const base = cftRecvRegion(cft, srcRank);
            const int warpOfSource = recvSlice * kSliceWarps + rankLaneIdx * kNumWarpsPerGroup + subWarpId;
            const bool hasCounterWarp = kNumWarpsPerGroup >= 2 && kRecvLanesPerRank == 1 &&
                (kSliceWarps * recvSlices - 1) * kRecvRowsPerWarp * kLsaCftRecordBatch >= args.handleMaxTokens;
            const bool counterWarp = hasCounterWarp && warpOfSource == kNumWarpsPerGroup - 1;
            bool ownsCounter = recvSlice == 0 && subWarpId == 0;
            if (hasCounterWarp) {
                ownsCounter = counterWarp;
            }
            const LsaCftCounts& counts = cnt;  // `cnt` names the byte counter below
            const uint64_t* cnt = nullptr;
            uint64_t* cumulTarget = nullptr;
            if (ownsCounter && laneId == 0) {
                const CftRecvChannel ch = cftRecvChannel(cft, srcRank, rankLaneIdx, numLocalExperts);
                cnt = ch.byteCounter;
                cumulTarget = ch.cumulTarget;
            }
            const uint64_t prevTarget = cnt != nullptr ? *cumulTarget : 0ull;
            uint64_t cntTarget = prevTarget;
            bool cntPending = false;
            int n = 0;
            if (counterWarp) {
                n = awaitCountWordLamportCftLsa(args, counts, srcRank, laneId);
                cntTarget = prevTarget + static_cast<uint64_t>(n) * static_cast<uint64_t>(numBytesPerMsg);
                cntPending = true;
            } else {
                int rowWarp = warpOfSource;
                int rowWarps = kSliceWarps * recvSlices;
                if (hasCounterWarp) {
                    rowWarps -= 1;
                    if (warpOfSource >= kNumWarpsPerGroup) {
                        rowWarp -= 1;
                    }
                }
                n = recordCompactRowsLamportEarlyCftLsa<kNumTopk, kNumRanks, kRecvTopkIdxKind, kRecvRowsPerWarp>(
                    args, base, counts, srcRank, rowWarp * kRecvRowsPerWarp, rowWarps * kRecvRowsPerWarp,
                    numLocalExperts, laneId, cnt, prevTarget, static_cast<uint64_t>(numBytesPerMsg), cntTarget,
                    cntPending);
            }
            if (ownsCounter && rankLaneIdx == 0) {
                finishSourceLamportCftLsa<kNumTopk, kScalarIdTail>(
                    args, cft, srcRank, n, numLocalExperts, laneId, cnt, cumulTarget, cntTarget, cntPending);
            }
            return;
        }
    }
    if constexpr (kCompactCountedHeader) {
        // Admission for the compact counted path already requires a null rank
        // mask.  Burn that invariant in so every receive group avoids loading
        // and testing the unused mask pointer.
        numRecvTokens = lsaCftDecodeCount(cnt, srcRank);
    } else {
        numRecvTokens = isRankMasked(args.rankMask, srcRank)
            ? 0
            : lsaCftDecodeCount(cnt, srcRank);
    }
    int firstSlot = srcRank * args.handleMaxTokens;
    if constexpr (kFlat != LlFlatPlacement::kNone) {
        // Self tokens are placed at send time, so self owns the first block; kRankOrder stages them instead.
        // A warp reads a source's count word itself during the first half of the timeout: had the lead group of
        // the source timed out on it, this warp would be past that half (see recordRecvTokensLsa). After that it
        // takes the lead's published count.
        const auto localCount = [&](int rank) {
            return awaitCountWordCftLsa(args, cnt, rank, numSms, recvStartTime, args.timeoutCycles / 2);
        };
        int firstRank = args.currRank;
        if constexpr (kFlat == LlFlatPlacement::kRankOrder) {
            firstRank = -1;
        }
        firstSlot = agreeFlatBlock<kFlat>(
            flatOutputOf(args), generation, srcRank, kNumRanks, kNumRanks * args.handleMaxTokens, firstRank,
            laneId, rankLaneIdx == 0 && subWarpId == 0, localCount, numRecvTokens);
    }
    if (rankLaneIdx == 0 && subWarpId == 0) {
        if (laneId == 0) {
            args.outSrcInfo[srcRank] = numRecvTokens;
            if (args.outRecvRankCounter != nullptr) {
                args.outRecvRankCounter[srcRank] = numRecvTokens;
            }
        }
        // Every live row is overwritten below; the rows beyond the count must
        // hold -1. The general kernel wrote -1 over every ID row in its send
        // phase (preprocessRoutingCftLsa), and its receive groups start only
        // after every local CTA has marked that pass complete
        // (awaitSourceCountCftLsa), so it stores live rows only. The compact
        // counted kernel has no such pass. Caller-owned ID storage can be
        // reused across groups or reinitialized between calls, including
        // captured replays, so no cached count proves that its unused rows
        // still hold -1: it clears every non-live row through the output
        // extent, here or, with tail-fill CTAs in the launch grid, in those
        // CTAs (requested when the count arrived, awaitSourceCountCftLsa).
        if constexpr (kCompactCountedHeader && kTailFillCtas == 0) {
            const size_t staleRows = args.handleMaxTokens > numRecvTokens
                ? static_cast<size_t>(args.handleMaxTokens - numRecvTokens)
                : 0;
            int32_t* const staleBase = args.outRecvTopkIdx +
                (static_cast<size_t>(srcRank) * args.handleMaxTokens + numRecvTokens) * kNumTopk;
            lsaCftFillStaleRows<kNumTopk, kScalarIdTail>(staleBase, staleRows, laneId);
        }
    }
    const bool remoteSrc = srcRank != args.currRank;
    if constexpr (kDirectSelfMetadata) {
        // Warp 1 of each token CTA writes its live self row directly to the
        // final metadata tensors (sendPreparedCountedTokenCftLsa), possibly
        // after this point; the caller reads them after the kernel.  Count
        // publication and stale-tail maintenance above remain receiver-owned;
        // no internal self header or payload work remains for this source group.
        if (!remoteSrc) {
            return;
        }
    }
    const uint8_t* srcRankRecvBase = nullptr;
    if (remoteSrc) {
        srcRankRecvBase = cftRecvRegion(cft, srcRank);
    } else {
        srcRankRecvBase = reinterpret_cast<const uint8_t*>(recvBuf) +
            static_cast<size_t>(relativeRankSlot(srcRank, args.currRank, kNumRanks)) *
                args.groupTokenCapacity * numBytesPerMsg;
    }
    // Header form of this source. Each kernel writes its own form; when a peer
    // may run the other kernel (kMixedSources), the counted flag in its packed
    // count says which one it used. Self headers always have the local form.
    (void)rowGroup; (void)rowLane; (void)dispatch_hdr_sz; (void)hiddenInt4; (void)scaleInt4; (void)numSms;
    (void)generation; (void)recvStartTime;
    bool srcCompactHeader = kCompactCountedHeader;
    (void)srcCompactHeader;
    if constexpr (kMixedSources) {
        srcCompactHeader = remoteSrc &&
            (lsaCftCountWord(cnt, srcRank) & kLsaCftCountedFlag) != 0u;
    }
    if constexpr (kCompactCountedHeader || kMixedSources) {
        if (srcCompactHeader) {
            if constexpr (kMixedSources && kCompactCountedHeader) {
                // The general kernel keeps one running byte target per receive
                // lane of a source and this kernel uses lane zero only. Copy
                // the target this group just advanced to the other lanes, so
                // a later general-kernel dispatch on this rank starts from the
                // source's true counted total.
                if (rankLaneIdx == 0 && subWarpId == 0) {
                    uint64_t* const targets =
                        cft.cumulByteExpect + static_cast<size_t>(srcRank) * numLocalExperts;
                    const uint64_t target = targets[0];
#pragma unroll 1
                    for (int lane = 1 + laneId; lane < numLocalExperts; lane += 32) {
                        targets[lane] = target;
                    }
                }
            }
            if constexpr (kTailFillCtas > 0) {
                // The tail-fill CTAs record a source this group is too small
                // for (requested by awaitSourceCountCftLsa).
                if (ll_lsa_cft_wide_recv(numRecvTokens, kNumWarpsPerGroup * kRecvRowsPerWarp)) {
                    return;
                }
            }
            if constexpr (kRecvRowsPerWarp < ll_lsa_cft_max_recv_rows_per_warp(kNumTopk)) {
                // The rows per warp follow the local token count (one row
                // below 32 tokens, the maximum from 64). A source that is
                // itself at or above that threshold gets the maximum (eight
                // rows per warp up to top-8) whatever this rank's own count
                // is; a uniform batch never takes this branch.
                if (numRecvTokens >= kLlCftRecvRowsMinTokensDefault) {
                    constexpr int kWideRows = ll_lsa_cft_max_recv_rows_per_warp(kNumTopk);
                    recordCompactRowsCftLsa<kNumTopk, kNumRanks, kRecvTopkIdxKind, kWideRows>(
                        args, srcRankRecvBase, srcRank, numRecvTokens,
                        (rankLaneIdx * kNumWarpsPerGroup + subWarpId) * kWideRows,
                        kNumWarpsPerGroup * kRecvLanesPerRank * kWideRows, numLocalExperts, laneId);
                    return;
                }
            }
            recordCompactRowsCftLsa<kNumTopk, kNumRanks, kRecvTopkIdxKind, kRecvRowsPerWarp>(
                args, srcRankRecvBase, srcRank, numRecvTokens,
                (rankLaneIdx * kNumWarpsPerGroup + subWarpId) * kRecvRowsPerWarp,
                kNumWarpsPerGroup * kRecvLanesPerRank * kRecvRowsPerWarp, numLocalExperts, laneId);
            return;
        }
    }
    if constexpr (kCompactCountedHeader && kMixedSources) {
        // A general-kernel source in the compact counted kernel. With
        // tail-fill CTAs in the grid they record its rows (requested by
        // awaitSourceCountCftLsa); otherwise this group does, four rows per
        // warp (two above top-8).
        if constexpr (kTailFillCtas == 0) {
            constexpr size_t kOrdinaryHdrBytes = get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(kNumTopk);
            constexpr int kLsaCftOrdinaryRowsPerWarp = ll_lsa_cft_ordinary_rows_per_warp(kNumTopk);
#pragma unroll 1
            for (int row = (rankLaneIdx * kNumWarpsPerGroup + subWarpId) * kLsaCftOrdinaryRowsPerWarp;
                 row < numRecvTokens;
                 row += kNumWarpsPerGroup * kRecvLanesPerRank * kLsaCftOrdinaryRowsPerWarp) {
                recordOrdinaryRowsCftLsa<kNumTopk, kNumRanks, kRecvTopkIdxKind>(
                    args, srcRankRecvBase, kOrdinaryHdrBytes, srcRank, row, numRecvTokens,
                    numLocalExperts, laneId);
            }
        }
    } else if constexpr (!kCompactCountedHeader) {
        // Ordinary headers in the general kernel use complete receive warps.
        // Staged remote messages are interleaved; self and zero-copy use the split layout.
        const bool interleaved = remoteSrc && !kZeroCopy;
        // A sender puts its own tokens straight into the output; kRankOrder stages them.
        constexpr bool kSelfPlaced = kFlat != LlFlatPlacement::kRankOrder;
        const bool payloadAlreadyPlaced = kZeroCopy || (!remoteSrc && kSelfPlaced);
        constexpr ncclEpDispQuant_t kRecvRecipe = kForwardScales ? NCCL_EP_DISP_QUANT_FWD : NCCL_EP_DISP_QUANT_NONE;
        DispatchRecvSource src;
        src.srcRank = srcRank;
        src.numTokens = numRecvTokens;
        src.firstItem = rankLaneIdx * kNumWarpsPerGroup + subWarpId;
        src.itemStride = kNumWarpsPerGroup * kRecvLanesPerRank;
        src.firstSlot = firstSlot;
        src.base = srcRankRecvBase;
        src.split = !interleaved;
        src.copyData = args.recvDataWindow == ncclWindow_t{} && !payloadAlreadyPlaced;
        src.copyScales = kForwardScales && !payloadAlreadyPlaced;
        const DispatchRecvGeometry geom{
            kNumTopk, numLocalExperts, kNumRanks, args.currRank, /*numAttnRanks=*/0, args.groupTokenCapacity, args.handleMaxTokens,
            static_cast<int>(hiddenInt4), static_cast<int>(hiddenInt4 * sizeof(int4)),
            static_cast<int>(scaleInt4 * sizeof(int4)), dispatch_hdr_sz, numBytesPerMsg};
        const DispatchRecvOutputs<WeightT> out{
            args.outSrcInfo, args.outRecvTopkIdx, args.outRecvTopkWeights, args.outDataBuf, args.outScalesBuf,
            kRecvTopkIdxKind};
        recvRankMajorTokens<kRecvRecipe, uint8_t, RecvFlavor::kCftLsa, kFlat != LlFlatPlacement::kNone>(
            src, geom, out, laneId);
    }
}

// Rank-major CFT entry point. Initialization and all phase helpers are CTA
// cooperative; SEND returns the elected last sender for the shared epoch rule.
// Split RECV chooses/advances its pending epoch in selectLowLatencyEpoch.
// The launch geometry (warps, ranks, local experts, receive groups, phases)
// and the receive ID numbering are compile-time constants of the variant.
// kRecipe NONE or FWD. FWD scale rows are opaque bytes: kScaleBytes is the
// caller's scale row (scales per token times the scale element size).
// kCftPdl: launched as a programmatic dependent of the kernel before it on
// the stream; otherwise the launch is cooperative.
template <typename WeightT, int kHidden, int kNumTopk, typename TopkIdxT, ncclDataType_t kTokenDtype,
          bool kCftZeroCopy, bool kCftCountedPayload, int kCftMaskWords,
          int kCftNumWarps, int kCftNumRanks, int kCftNumLocalExperts,
          int kCftNumWarpsPerGroup, int kCftRecvLanesPerRank, int kCftTinyNumSms,
          int kCftPhases, ncclEpExpertIdKind_t kCftRecvTopkIdxKind,
          int kCftRecvRowsPerWarp, LlFlatPlacement kFlat, bool kCftEmptyCounted = false,
          bool kCftScalarIdTail = false, int kCftTailFillCtas = 0, bool kCftMixedSources = false,
          bool kCftCountCta = false, int kCftDestSplit = 1,
          ncclEpDispQuant_t kRecipe = NCCL_EP_DISP_QUANT_NONE, int kScaleBytes = 0,
          int kCftRecvOnlyCtas = 0, bool kCftPdl = false, bool kCftLamportHdr = false>
__device__ __forceinline__ void dispatch_kernel_impl_cft_rm_lsa(const dispatch_kernel_args_t<WeightT>& args) {
    EP_STATIC_ASSERT(kFlat == LlFlatPlacement::kNone || (!kCftZeroCopy && !kCftCountedPayload),
                     "the compact layout is staged and uncounted, without output windows");
    EP_STATIC_ASSERT(kNumTopk > 0 && kNumTopk <= combine_smem::kWarpSize - kLlDispatchControlWarps,
                     "LL dispatch top-k must leave one control warp");
    constexpr bool kForwardScales = kRecipe == NCCL_EP_DISP_QUANT_FWD;
    EP_STATIC_ASSERT(
        (kRecipe == NCCL_EP_DISP_QUANT_NONE && size_u8<kTokenDtype>() == kCftElementBytes && kScaleBytes == 0) ||
        (kForwardScales && kScaleBytes > 0 && kScaleBytes % 16 == 0),
        "LSA-CFT dispatch requires two-byte NONE tokens or a forwarded scale row of a multiple of 16 bytes");
    EP_STATIC_ASSERT(kCftNumWarps > 0 && kCftNumRanks > 0 && kCftNumLocalExperts > 0 &&
                     kCftNumWarpsPerGroup > 0 && kCftRecvLanesPerRank > 0 &&
                     kCftNumWarps % kCftNumWarpsPerGroup == 0 &&
                     kCftRecvLanesPerRank <= kCftNumLocalExperts &&
                     (kCftTinyNumSms == 0 ||
                      (kCftCountedPayload && kCftTinyNumSms >= 1 && kCftTinyNumSms <= 4)) &&
                     kCftPhases > 0 &&
                     kCftPhases <= (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE) &&
                     (kCftRecvTopkIdxKind == NCCL_EP_EXPERT_ID_LOCAL ||
                      kCftRecvTopkIdxKind == NCCL_EP_EXPERT_ID_GLOBAL) &&
                     (kCftRecvRowsPerWarp == 1 || kCftRecvRowsPerWarp == 2 ||
                      kCftRecvRowsPerWarp == 4 || kCftRecvRowsPerWarp == 8) &&
                     kNumTopk <= 2 * (32 / kCftRecvRowsPerWarp) &&
                     (kCftRecvRowsPerWarp == 1 ||
                      (kCftCountedPayload && kCftZeroCopy &&
                       kCftRecvRowsPerWarp <= ll_lsa_cft_max_recv_rows_per_warp(kNumTopk))),
                     "invalid compile-time LSA-CFT geometry");
#if defined(__CUDA_ARCH__)
    EP_STATIC_ASSERT(NCCL_EP_CFT_DEVICE_SUPPORTED, "CFT dispatch requires device CFT support");
#endif
    // The launch grid is the count CTA (block 0, when the launch has one),
    // the token CTAs, kCftRecvOnlyCtas receive-only CTAs and kCftTailFillCtas
    // fill-only CTAs, in that order. smId is the index of a token CTA: -1 in
    // the count CTA, numSms and up in the receive-only and then the fill-only
    // CTAs. Every protocol constant below counts token CTAs only.
    constexpr int kCftControlCtas = kCftCountCta ? 1 : 0;
    const int smId = static_cast<int>(blockIdx.x) - kCftControlCtas;
    const int threadId = static_cast<int>(threadIdx.x);
    const int warpId = threadId / 32, laneId = get_lane_id();
    EP_STATIC_ASSERT(kCftTailFillCtas >= 0 && kCftTailFillCtas <= kLlCftTailFillMaxCtas &&
                         (kCftTailFillCtas == 0 ||
                          (kCftCountedPayload && kCftZeroCopy &&
                           kCftPhases == (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE))),
                     "tail-fill CTAs require the full-phase compact counted zero-copy kernel");
    EP_STATIC_ASSERT(!kCftCountCta ||
                         (kCftCountedPayload && kCftZeroCopy && !kCftEmptyCounted &&
                          kCftPhases == (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE)),
                     "the count CTA belongs to the full-phase compact counted kernel");
    EP_STATIC_ASSERT(!kCftLamportHdr || (kCftCountedPayload && kCftZeroCopy && kCftTailFillCtas == 0 && !kCftEmptyCounted),
                     "Lamport headers belong to the compact counted zero-copy kernel without tail-fill CTAs");
    EP_STATIC_ASSERT(kCftDestSplit >= 1 &&
                         (kCftDestSplit == 1 || (kCftCountCta && kCftTinyNumSms == 0)),
                     "a destination split needs the count CTA and no exact tiny grid");
    // Receive-only CTAs send nothing: they read the epoch, report to the
    // count CTA (which holds the epoch until then) and run the receive loop.
    EP_STATIC_ASSERT(kCftRecvOnlyCtas >= 0 && kCftRecvOnlyCtas <= kLlCftRecvOnlyMaxCtas &&
                         (kCftRecvOnlyCtas == 0 || (kCftCountCta && kCftRecvLanesPerRank == 1)),
                     "receive-only CTAs belong to a compact counted launch with a count CTA");
    // Lamport headers: the receive groups run in dedicated CTAs behind the
    // count CTA (one warp group per receive group), so header polling starts
    // at kernel entry instead of after a token CTA's own puts complete.
    EP_STATIC_ASSERT(!kCftLamportHdr || kCftRecvOnlyCtas == 0,
                     "Lamport headers bring their own receive CTAs");
    // The token CTAs of the grid. With Lamport headers the grid is sized for the handle's token bound
    // (launch_dispatch), so a thread finds its role from that bound alone and the receive CTAs are the rest of
    // the grid: nothing on a token CTA's way to its first put depends on the receive geometry.
    int gridSms = static_cast<int>(gridDim.x) - kCftRecvOnlyCtas - kCftTailFillCtas - kCftControlCtas;
    if constexpr (kCftLamportHdr) {
        gridSms = args.handleMaxTokens * kCftDestSplit;
    }
    const int numSms = kCftTinyNumSms != 0 ? kCftTinyNumSms : gridSms;
    const int kCftRecvCtas = kCftLamportHdr ? static_cast<int>(gridDim.x) - kCftControlCtas - numSms : 0;
    if constexpr (kCftTinyNumSms != 0) {
        if (threadId == 0) {
            EP_DEVICE_ASSERT(static_cast<int>(gridDim.x) ==
                             kCftTinyNumSms + kCftRecvOnlyCtas + kCftTailFillCtas + kCftControlCtas + kCftRecvCtas);
        }
    }
    // smId counts from the first token CTA (the count CTA is smId -1): the receive CTAs come last.
    const int recvCtaBase = numSms + kCftRecvOnlyCtas + kCftTailFillCtas;
    const bool recvCta = kCftLamportHdr && smId >= recvCtaBase;
    // Token CTAs that send. With Lamport headers the grid is sized for the handle's token bound, the same on
    // every rank and in every call, and the token CTAs beyond this call's tokens are idle.
    const int liveSms = kCftLamportHdr ? args.numTokens * kCftDestSplit : numSms;
    if constexpr (kCftLamportHdr) {
        // Without a count CTA the first token CTA publishes the zero counts of a source without tokens.
        const bool emptyPublisher = !kCftCountCta && args.numTokens == 0 && smId == 0;
        if (smId >= liveSms && !recvCta && !emptyPublisher) {
            return;
        }
    }
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    if constexpr (kCftTailFillCtas > 0 && !kCftCountCta) {
        // Without a count CTA every fill is requested, and these CTAs read
        // no epoch. With one they watch the count words: see below.
        if (smId >= numSms + kCftRecvOnlyCtas) {
            grid_dependency_wait_and_launch<kCftPdl>();
            lsaCftTailFillCta<kNumTopk, kCftNumRanks, kCftNumWarps, kCftTailFillCtas, kCftScalarIdTail,
                              kCftNumLocalExperts, kCftRecvTopkIdxKind, kCftMixedSources>(
                args, LsaCftCounts{nullptr, 0, 0u}, smId - numSms - kCftRecvOnlyCtas, warpId, laneId);
            return;
        }
    }
#endif
    // The tail-fill CTAs (behind the receive-only CTAs) and the count CTA
    // (smId -1) return before this flag is used.
    const bool recvOnlyCta = kCftRecvOnlyCtas > 0 && smId >= numSms && smId < numSms + kCftRecvOnlyCtas;
    // CTAs that receive, and this CTA's index among them: the receive-only
    // CTAs first, so the token CTAs, whose first two warps send, get the
    // receive groups that are left.
    const int recvSms = numSms + kCftRecvOnlyCtas;
    const int recvSmId = kCftRecvOnlyCtas == 0
        ? smId
        : (recvOnlyCta ? smId - numSms : smId + kCftRecvOnlyCtas);
    constexpr int numWarps = kCftNumWarps;
    constexpr int numLocalExperts = kCftNumLocalExperts;
    constexpr int numWarpGroups = kCftNumWarps / kCftNumWarpsPerGroup;
    const int warpGroupId = warpId / kCftNumWarpsPerGroup;
    const int subWarpId = warpId % kCftNumWarpsPerGroup;
    constexpr int recvLanesPerRank = kCftRecvLanesPerRank;
    constexpr int numRecvGroups = kCftNumRanks * recvLanesPerRank;
    // A large launch may pad the receive grid up to the requested SM budget.
    // Distribute the receive groups column-major in that case so
    // every CTA owns at least one receive group; the tail of the second column
    // is intentionally inactive. Exact receive grids keep their adjacent-group
    // mapping, which is better for small rounds waiting on the same source.
    const bool paddedRecvGrid = recvSms * numWarpGroups > numRecvGroups;
    const int distributedRecvGroup = paddedRecvGrid
        ? warpGroupId * recvSms + recvSmId
        : recvSmId * numWarpGroups + warpGroupId;
    const int nTokMax = ll_lsa_cft_tokens_per_cta(args.numTokens, numSms);
    const int nTok = smId < args.numTokens ? ::nccl_ep::ceil_div(args.numTokens - smId, numSms) : 0;
    // kHidden is the physical width of the caller's token tensor (packed FP4
    // rows are already halved); the recipe gives the token row in bytes.
    constexpr size_t hiddenBytes =
        DispatchRecipeDeviceTypes<kRecipe, uint8_t>::template token_payload_bytes<kTokenDtype>(kHidden);
    EP_STATIC_ASSERT(hiddenBytes % 16 == 0, "LSA-CFT token rows must be a multiple of 16 bytes");
    constexpr size_t scaleBytes = static_cast<size_t>(kScaleBytes);
    constexpr size_t payloadBytes = hiddenBytes + scaleBytes;
    constexpr bool kCompactCountedHeader = kCftCountedPayload &&
        ll_lsa_cft_inline_counted_shape(kNumTopk);
    constexpr size_t hdrBytes = lsaCftWireHeaderBytes<kNumTopk, kCompactCountedHeader>();
    constexpr size_t msgBytes = hdrBytes + payloadBytes;
    // kCftMixedSources: ranks of this group choose the compact counted or the
    // general kernel from their own token count, so a peer of this operation
    // may run the other one. Both receive paths then decode the form of each
    // source from its packed count. A counted source is always compact here.
    EP_STATIC_ASSERT(!kCftMixedSources ||
                         (kCftZeroCopy && ll_lsa_cft_inline_counted_shape(kNumTopk)),
                     "mixed LSA-CFT sources require the compact counted shape and direct output windows");
    constexpr size_t countedMsgBytes =
        lsaCftWireHeaderBytes<kNumTopk, kCompactCountedHeader || kCftMixedSources>() + payloadBytes;
    EP_STATIC_ASSERT(msgBytes % sizeof(int4) == 0,
                     "counted CFT message must be int4 aligned");
    if constexpr (kForwardScales && !kCftEmptyCounted) {
        if (threadId == 0) {
            // A generic zero-length local input may have null storage. This
            // rank still receives peer rows, so retain output/stride checks.
            // Counted nonempty sources retain their original pointer check.
            EP_DEVICE_ASSERT((((!kCftCountedPayload || kCftLamportHdr) && args.numTokens == 0) ||
                              args.inScalesBuf != nullptr) &&
                             args.outScalesBuf != nullptr && args.scaleBytesPerToken == kScaleBytes);
        }
    }
    bool isLastCta = false;
    // Routing row of this CTA's token, loaded by the compact counted preamble.
    int preExpert = -1;
    float preWeight = 0.0f;
    constexpr bool kCftPreStaged = kCftCountedPayload && !kCftEmptyCounted &&
        (kCftPhases & LOW_LATENCY_SEND_PHASE) != 0;
    // kCftPdl: the wait for the kernel before this one, ahead of every access to memory that kernel may use.
    // Warp 0 of a pre-staged token CTA waits in issueCountedTokenLoadsCftLsa instead.
    const bool tokenPreamble = kCftPreStaged && smId >= 0 && smId < liveSms && warpId == 0;
    if (!tokenPreamble) {
        grid_dependency_wait_and_launch<kCftPdl>();
    }

#if NCCL_EP_CFT_DEVICE_SUPPORTED
    using Geometry = CftTileGeometry<kHidden, kNumTopk, NCCL_EP_LAYOUT_RANK_MAJOR,
                                     kCftZeroCopy, static_cast<int>(hiddenBytes), kScaleBytes,
                                     kCftCountedPayload ? 1 : 2>;
    const CftMessageLayout msg{hdrBytes, hiddenBytes, payloadBytes, msgBytes, args.handleMaxTokens};
    if constexpr (kCftPreStaged) {
        // Before the epoch is read: nothing a token CTA issues here depends
        // on the buffer bank.
        if (tokenPreamble) {
            issueCountedTokenLoadsCftLsa<kNumTopk, kCftNumRanks, TopkIdxT, Geometry, kCftPdl>(
                args, msg, smId / kCftDestSplit, laneId, preExpert, preWeight);
        }
    }
#endif
    (void)preExpert; (void)preWeight;
    // On an empty source with a count CTA, token CTA 0 has exited. The first receive CTA
    // takes its entry duties before reporting its epoch read. Work IDs stay unchanged.
    const bool emptyControl = kCftLamportHdr && kCftCountCta && liveSms == 0 && smId == recvCtaBase;
    const unsigned int epoch = selectLowLatencyEpoch(args.epochState, kCftPhases, emptyControl ? 0 : smId, threadId);
    if constexpr (kCftLamportHdr) {
        // The receive CTAs report their epoch read; token CTAs are covered by the advance site. With a count CTA
        // the report goes to it (rankDone) and it holds the epoch until every receive CTA has reported, as for
        // receive-only CTAs; without one see lsaCftEpochReadDone.
        if (recvCta && (kCftPhases & (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE)) ==
                           (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE)) {
            __syncthreads();
            if (threadId == 0) {
                if constexpr (kCftCountCta) {
                    red_add_release_global(args.rankDone, 1);
                } else {
                    lsaCftEpochReadDone(args.epochState, kCftPhases, kCftRecvCtas + 1);
                }
            }
        }
    }
    const size_t bank = static_cast<size_t>(epoch & 1U);
    const size_t recvOff = args.recvOff + bank * args.payloadSlotStride;
    const size_t recvCntOff = args.recvCntOff + bank * args.signalSlotStride;
    char* const rdmaBase = static_cast<char*>(args.rdmaBuf);
    void* const recvBuf = rdmaBase + recvOff;
    const LsaCftCounts cnt{reinterpret_cast<LlSignalWord*>(rdmaBase + recvCntOff), recvCntOff, ll_signal_tag(epoch)};
    // The parity copy of this dispatch (receive region, byte counters, byte
    // targets, row cache) is the bank of the epoch just read, like the count
    // words: a captured dispatch selects it again in each replay, and every
    // rank of the dispatch selects the same copy. No thread uses a parity
    // address before this point; the tail-fill CTAs that returned above get
    // the copy with their record request (lsaCftTailFillCta).
    const cft_dispatch_args_t cft = cftDispatchArgsOfBank(args.cft, bank, kCftNumRanks, kCftNumLocalExperts);
#if NCCL_EP_CFT_DEVICE_SUPPORTED
    if constexpr (kCftCountCta) {
        if (smId < 0) {
            extern __shared__ __align__(16) uint8_t cft_counted_dyn_smem_[];
            lsaCftCountCta<kNumTopk, kCftNumRanks, kCftNumLocalExperts, kCftNumWarps, kCftTailFillCtas,
                           kCftPhases, kCftDestSplit, kCftRecvOnlyCtas, kCftLamportHdr, TopkIdxT>(
                args, cnt,
                reinterpret_cast<int*>(cft_counted_dyn_smem_), liveSms, kCftRecvCtas + 1, threadId, warpId, laneId,
                cft.expectedReturnRows);
            return;
        }
        // Token, receive-only or tail-fill CTA. The count CTA advances the
        // epoch once every token CTA has reported its slot reservations and
        // every receive-only and tail-fill CTA has reported, and a report
        // comes from one thread that does not join the other warps of its
        // CTA. Join them here, where every thread has just loaded the epoch:
        // otherwise a warp that had not loaded it yet could read the next
        // epoch and poll the wrong signal bank until the timeout. Warp 0 of a
        // token CTA has only issued its loads before this point.
        __syncthreads();
        if constexpr (kCftTailFillCtas > 0) {
            if (smId >= numSms + kCftRecvOnlyCtas) {
                // The tail-fill CTAs watch the count words of this epoch's
                // signal bank; the count CTA holds the epoch until each has
                // reported here.
                if (threadId == 0) {
                    red_add_release_global(args.rankDone, 1);
                }
                lsaCftTailFillCta<kNumTopk, kCftNumRanks, kCftNumWarps, kCftTailFillCtas, kCftScalarIdTail,
                                  kCftNumLocalExperts, kCftRecvTopkIdxKind, kCftMixedSources,
                                  true, kCftNumWarpsPerGroup * kCftRecvRowsPerWarp>(
                    args, cnt, smId - numSms - kCftRecvOnlyCtas, warpId, laneId);
                return;
            }
        }
    }
    if constexpr (kCftEmptyCounted) {
        EP_STATIC_ASSERT(kCftCountedPayload && kCftZeroCopy && kCftRecvLanesPerRank == 1,
                         "empty source must retain the compact counted receive protocol");
        if (threadId == 0) {
            EP_DEVICE_ASSERT(args.numTokens == 0 && numSms == 1 && kCftRecvOnlyCtas == 0 &&
                             gridDim.x == 1 + kCftTailFillCtas && args.rankMask == nullptr);
        }
        if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) != 0) {
            publishEmptySourceCftLsa<kCftNumWarps, kCftNumRanks>(
                args, cnt, kCftPhases, /*numEpochReaders=*/0, threadId, warpId, laneId, cft.expectedReturnRows);
            isLastCta = true;
        }
    } else if constexpr (kCftCountedPayload) {
        EP_STATIC_ASSERT(kCftZeroCopy, "compact counted CFT requires direct output windows");
        if (recvOnlyCta) {
            // Every thread of this CTA has read the epoch (the barrier
            // above), so the count CTA may count this CTA as ready.
            if (threadId == 0) {
                red_add_release_global(args.rankDone, 1);
            }
        } else if (kCftLamportHdr && !recvCta && liveSms == 0) {
            // Lamport headers, no count CTA, a source without tokens: this is token CTA 0 (the others returned).
            // Without Lamport headers the test folds away and the kernel keeps the code of the parent.
            if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) != 0) {
                publishEmptySourceCftLsa<kCftNumWarps, kCftNumRanks>(
                    args, cnt, kCftPhases, kCftRecvCtas + 1, threadId, warpId, laneId, cft.expectedReturnRows);
                isLastCta = true;
            }
        } else if (!recvCta) {
            CftSendContext<Geometry> sender;
            CftSelfDestination self{};
            initCountedDispatchCftLsa<kNumTopk, kCftNumRanks, kCftPreStaged>(
                args, cft, msg, recvBuf, sender, self,
                threadId, warpId, laneId, liveSms);
            if constexpr (kForwardScales) {
                self.scaleBase = static_cast<uint8_t*>(args.outScalesBuf) +
                    static_cast<size_t>(args.currRank) * args.handleMaxTokens * scaleBytes;
            }
            if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) != 0) {
                isLastCta = dispatchCountedSendPhaseCftLsa<
                    kNumTopk, kCftNumRanks, kCftNumLocalExperts, kCftNumWarps,
                    kCftTinyNumSms, kCftPhases,
                    kCftRecvTopkIdxKind, kCftCountCta, kCftDestSplit, kCftLamportHdr,
                    TopkIdxT>(
                    args, cft, sender, self, msg,
                    cnt,
                    smId, warpId, laneId, liveSms, kCftRecvCtas + 1, preExpert, preWeight);
            }
        }
    } else {
        __shared__ LsaCftSmem<kCftMaskWords, kCftNumRanks> routing;
        CftSendContext<Geometry> sender;
        CftSelfDestination self{};
        int* list = nullptr;
        int* nd = nullptr;
        uint8_t* hdrBatch = nullptr;
        initDispatchCftLsa<kNumTopk>(
            args, cft, msg, recvBuf, sender, self, routing, list, nd, hdrBatch,
            threadId, warpId, laneId, numSms, numWarps, nTokMax);
        // Staged output still needs an internal receive region for remote peers,
        // but self traffic already has its final slot. Place its token (and the
        // forwarded scale plane, when present) there directly.
        // Compact layout: self owns the first block, see recordRecvTokensCftLsa.
        // kRankOrder self traffic stays in the receive region like a peer's.
        if constexpr (kFlat != LlFlatPlacement::kRankOrder) {
            const size_t selfFirstSlot =
                kFlat == LlFlatPlacement::kNone ? static_cast<size_t>(args.currRank) * args.handleMaxTokens : 0;
            if constexpr (!kCftZeroCopy) {
                self.payloadBase = static_cast<uint8_t*>(args.outDataBuf) + selfFirstSlot * hiddenBytes;
            }
            if constexpr (kForwardScales) {
                self.scaleBase = static_cast<uint8_t*>(args.outScalesBuf) + selfFirstSlot * scaleBytes;
            }
        }
        if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) != 0) {
            if constexpr (kFlat == LlFlatPlacement::kAtomic) {
                // Ordered before the receivers by this CTA's self count (awaitSourceCountCftLsa).
                if (smId == 0 && threadId == 0) {
                    *flatCursor(args.flatState) = 0;
                }
            }
            isLastCta = dispatchSendPhaseCftLsa<kNumTopk, TopkIdxT>(
                args, cft, sender, self, msg, routing, list, nd, hdrBatch,
                cnt,
                smId, warpId, laneId, numSms, numWarps, numLocalExperts, nTok);
        }
    }
#endif
    if constexpr ((kCftPhases & LOW_LATENCY_RECV_PHASE) == 0) {
        return;
    }
    // The elected last SEND CTA advances a full invocation exactly once here,
    // before receive readiness. This helper does not wait for RECV completion.
    // Split RECV already advanced through selectLowLatencyEpoch; its phase mask
    // makes completeFullLowLatencyEpoch a no-op, preserving the shared lifecycle.
    if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) == 0) {
        isLastCta = (smId == 0);
    }
    if constexpr (!kCftCountedPayload) {
        completeFullLowLatencyEpoch(args.epochState, kCftPhases, isLastCta, threadId);
    }
    // GPU-scope barrier in the thread that issued this token CTA's puts: part
    // of what the kernel pays at its end for them then overlaps the receive.
    // PDL compact counted kernel only. A performance hint: it orders nothing the
    // protocol relies on. The Lamport receive CTAs issue no puts.
    if constexpr (kCftPdl && (kCftPhases & LOW_LATENCY_SEND_PHASE) != 0 &&
                  kCftCountedPayload && !kCftEmptyCounted) {
        if (threadId == 0 && !recvOnlyCta && !recvCta) {
            memory_fence_seq_cst_gpu();
        }
    }
    constexpr int recvNumWarpGroups = numWarpGroups;
    constexpr int recvNumWarpsPerGroup = kCftNumWarpsPerGroup;
    const int recvWarpGroupId = warpGroupId;
    const int recvSubWarpId = subWarpId;
    // With dedicated receive CTAs (Lamport headers) the token CTAs are done.
    if (kCftLamportHdr && !recvCta) {
        return;
    }
    // The receive CTAs take the groups in order, one warp group each, slice s
    // of group g at linear index s * numRecvGroups + g. A source's rows may be
    // sliced over recvSlices receive CTAs (interleaved rows), so that a large
    // batch is polled by many CTAs at once.
    const int recvSlices = kCftLamportHdr && args.cft.recvSlices > 0 ? args.cft.recvSlices : 1;
    const int recvGroupStride = kCftLamportHdr ? kCftRecvCtas * numWarpGroups : recvSms * numWarpGroups;
    const int recvLinear = kCftLamportHdr ? (smId - recvCtaBase) * numWarpGroups + warpGroupId : 0;
    const int recvSlice = kCftLamportHdr ? recvLinear / numRecvGroups : 0;
    int firstRecvGroup = distributedRecvGroup;
    if (kCftLamportHdr) {
        // A receive CTA beyond the last slice owns no group.
        firstRecvGroup = numRecvGroups;
        if (recvSlice < recvSlices) {
            firstRecvGroup = recvLinear % numRecvGroups;
        }
    }
    // A one-CTA decode launch can expose fewer receive warp groups than source
    // ranks (EP=64 has 64 sources but only eight CTA warps). Reuse each group
    // for successive source ranks. This changes neither grid nor block size and
    // remains a single iteration for the established EP=8 geometry. A warp
    // group without a receive group still makes one pass: the helpers ignore
    // an out-of-range group, but with more than 14 warp groups the readiness
    // handoff is a CTA-wide barrier that every warp must join.
    long long recvStartTime = 0;
    if constexpr (kFlat != LlFlatPlacement::kNone) {
        recvStartTime = clock64();
    }
    for (int responsibleRecvGroup = firstRecvGroup;;
         responsibleRecvGroup += recvGroupStride) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
        // Compact counted sources carry their routing header on CFT. Wait for
        // and acquire the complete message before materializing metadata.
        // Remote Lamport sources skip this wait: recordRecvTokensCftLsa polls their headers.
        syncAndRecvCountsCftLsa<
            kCftCountedPayload, kCftMixedSources,
            kCftNumRanks, recvNumWarpGroups, recvNumWarpsPerGroup,
            kCftRecvLanesPerRank, kCftTailFillCtas, kCftRecvRowsPerWarp, kCftCountCta, kCftLamportHdr>(
            args, cft, bank, cnt, countedMsgBytes,
            laneId, numSms, numLocalExperts,
            recvWarpGroupId, recvSubWarpId, responsibleRecvGroup);
#endif
        recordRecvTokensCftLsa<kNumTopk, kCftZeroCopy, kForwardScales,
                               kCompactCountedHeader,
                               kCftCountedPayload,
                               kCftNumRanks, recvNumWarpsPerGroup, kCftRecvLanesPerRank,
                               kCftRecvRowsPerWarp,
                               kCftRecvTopkIdxKind, kFlat, kCftScalarIdTail, kCftTailFillCtas,
                               kCftMixedSources, kCftLamportHdr>(
            args, cft, cnt, recvBuf, msgBytes, hdrBytes,
            hiddenBytes / sizeof(int4), scaleBytes / sizeof(int4),
            laneId, numLocalExperts, recvSubWarpId, responsibleRecvGroup, numSms, flatGenerationOf(epoch),
            recvStartTime, recvSlice, recvSlices);
        // Lamport headers: the counter owner (awaitCounterLamportCftLsa) waited for the byte counter of a
        // compact source; no acquire follows, the payload is consumed after the kernel.
        if (responsibleRecvGroup + recvGroupStride >= numRecvGroups) {
            break;
        }
    }
}

}  // namespace ll
}  // namespace nccl_ep
