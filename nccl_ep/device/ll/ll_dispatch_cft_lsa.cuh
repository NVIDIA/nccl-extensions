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
#include "../ll_ep_adapter.cuh"
#include "ll_common.cuh"
#include "ll_dispatch_recipe.cuh"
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
constexpr int kLsaCftSendPairBarrier = 1;            // counted warp 0 / clearing warps (/ one-token publisher) handoff
constexpr int kLsaCftGroupBarrierBase = 2;            // named barrier id of receive group g = base + g
constexpr int kLsaCftSelfRemoteBarrier = 10;          // counted warp 0/1 payload issue handoff
static_assert(kLsaCftMaxTokWords * 64 == kLlLsaCftMaxTokensPerCta, "token mask words");

// Static shared state of the LSA-CFT send phase, sized by the JIT rank
// template so EP8 pays 160/608 B and EP512 10240/38912 B (one/eight mask words);
// the host adds ll_lsa_cft_routing_smem_bytes to its feasibility check.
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
static_assert(sizeof(nccl_ep::cft::Smem) == 16, "compact counted transport state");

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
// reservations and one publisher owns each remote word. The current bank was
// prepared by the preceding operation; idle warps in this kernel prepare the
// opposite bank concurrently for the following operation.
// Uncounted sources must also acquire completed sends before publishing.
template <bool kUnitCountMask = false>
__forceinline__ __device__ void lsaCftPublishCounts(
    const int* rankSentCnt, int numSms, int numRanks, int currRank, int* recvCntBuf, size_t recvCntOff,
    const ncclWindow_t* windows, ncclDevComm* devComm, int* asyncErrorFlag, int laneId, bool countedPayload,
    unsigned unitCountMask) {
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
        if (r == currRank) {
            continue;
        }
        // Counted CFT is admitted only inside one LSA domain. Resolve the
        // already-validated peer directly instead of reconstructing and
        // testing team membership for every store.
        const auto p2p = r == currRank
            ? reinterpret_cast<uint64_t>(recvCntBuf + currRank)
            : reinterpret_cast<uint64_t>(ncclGetPeerPointer(
                  windows[0], recvCntOff + static_cast<size_t>(currRank) * sizeof(int), r));
        if (p2p == 0) {
            cftReportSendFailure(asyncErrorFlag, currRank, r, "count publish (no p2p mapping)");
        } else {
            // One publisher owns this remote word. The preceding operation's
            // next-bank clear established bank-reuse ordering before this
            // kernel launched; counted payload visibility is independently
            // gated by CFT.
            if (countedPayload) {
                st_relaxed_sys_global(reinterpret_cast<int*>(p2p), static_cast<int>(head | total));
            } else {
                st_release_sys_global(reinterpret_cast<int*>(p2p), static_cast<int>(head | total));
            }
        }
    }
    __syncwarp();
    if (laneId == 0) {
        if (countedPayload) {
            // Routing completion already joins every CTA's direct self-header
            // stores.  The caller-visible payload is zero-copy and is not read
            // by this kernel; each issuing CTA still drains its local TMA read,
            // and kernel completion protects the consumer. Publish the final
            // self word once instead of synthesizing the legacy 2*numSms
            // arrival value. Besides matching the single-publisher protocol,
            // this removes the packed arrival field as a counted-grid limit.
            const unsigned selfWord = kLsaCftCountedFlag |
                (1u << kLsaCftCtaShift) |
                (kUnitCountMask
                    ? ((unitCountMask >> currRank) & 1u)
                    : static_cast<unsigned>(rankSentCnt[currRank]));
            st_release_gpu_global(recvCntBuf + currRank, static_cast<int>(selfWord));
        } else {
            // Uncounted self payloads are consumed in-kernel and retain the
            // per-CTA completion protocol.
            atomic_add_release_global(recvCntBuf + currRank, numSms << kLsaCftCtaShift);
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
    nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release, nccl_ep::cft::ProxyType::Generic,
                           nccl_ep::cft::ProxyType::Fabric, nccl_ep::cft::FenceScope::Cta);
    const uint64_t regionOff = cft.parityOff + static_cast<uint64_t>(currRank) * cft.srcRankRegionBytes;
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

// Participants: entire CTA after barrier B. Thread 0 releases its self partial
// count before entering; the last warp independently joins the source census.
// The winner acquires completed sends/clears, publishes the counts and
// resets reservations. The final CTA barrier joins both warp roles and shares
// the election; the self receiver separately waits for every partial count.
__forceinline__ __device__ bool lsaCftFinishAndPublish(
    int warpId, int numWarps, int laneId, int* ctaDone, int numSms, int numRanks, int* rankSentCnt,
    int currRank, int* recvCntBuf, size_t recvCntOff, const ncclWindow_t* windows, ncclDevComm* devComm,
    int* asyncErrorFlag) {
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
            lsaCftPublishCounts(rankSentCnt, numSms, numRanks, currRank, recvCntBuf, recvCntOff,
                                windows, devComm, asyncErrorFlag, laneId, /*countedPayload=*/false, 0u);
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

// Counted compact counterpart. Warp 0 owns all current-bank routing work, so
// it can enter the cross-CTA release sequence directly; helper warps do not
// contribute to this election. The call happens before payload issue (the
// counted byte targets protect payload reads). The elected warp advances the
// epoch itself, avoiding a CTA barrier solely to hand the election result to
// thread 0. A later launch
// on the same stream cannot observe the increment until this kernel completes.
__forceinline__ __device__ bool lsaCftFinishAndPublishCountedWarp(
    int laneId, int* ctaDone, int numSms, int numRanks,
    int* rankSentCnt, int currRank, int* recvCntBuf, size_t recvCntOff,
    const ncclWindow_t* windows, ncclDevComm* devComm, int* asyncErrorFlag,
    LowLatencyEpochState* epochState, int phases) {
    int prevDone = 0;
    if (laneId == 0) {
        // The elected CTA acquires the preceding CTAs' release sequence. Each
        // warp 0 joined its CTA's clearing warps before this release, so the
        // publication below covers every direct routing header and the
        // complete next-bank reset.
        prevDone = atomic_add_acqrel_global(ctaDone, 1);
    }
    prevDone = __shfl_sync(0xffffffffu, prevDone, 0);
    const bool isLastCta = prevDone + 1 == numSms;
    if (isLastCta) {
        // Hand lane 0's acquire to the publishing lanes. The clearing warps of
        // every CTA released their share of the next-bank reset at system
        // scope before their warp 0 entered this election, so the relaxed
        // count stores below follow the complete reset. This warp issues no
        // fence of its own: its payload load is outstanding and a fence would
        // wait for it. Counted payload arrival remains protected by the byte
        // counters.
        __syncwarp();
        lsaCftPublishCounts(
            rankSentCnt, numSms, numRanks, currRank, recvCntBuf, recvCntOff,
            windows, devComm, asyncErrorFlag, laneId, /*countedPayload=*/true, 0u);
#pragma unroll 1
        for (int r = laneId; r < numRanks; r += 32) {
            rankSentCnt[r] = 0;
        }
        if (laneId == 0) {
            *ctaDone = 0;
            completeFullLowLatencyEpochImpl(epochState, phases, /*shouldUpdate=*/true);
        }
    }
    return isLastCta;
}

// Participants: any lane after receive readiness; reads the acquired source word.
__forceinline__ __device__ int lsaCftDecodeCount(const int* recvCntBuf, int srcRank) {
    return static_cast<int>(static_cast<unsigned>(recvCntBuf[srcRank]) & kLsaCftTokenMask);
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
                     args.numTokens >= 0 && args.numTokens <= args.maxTokensPerRank &&
                     2 * numSms < (1 << kLsaCftArrivalBits) &&
                     args.maxTokensPerRank < (1 << kLsaCftCtaShift));
    extern __shared__ __align__(128) uint8_t cft_dyn_smem_[];
    __shared__ nccl_ep::cft::Smem cft_data_smem;
    __shared__ __align__(8) uint64_t cft_tma_mbars[Geometry::kRingDepth];
    sender = cftCarveSendContext<Geometry>(cft_dyn_smem_, &cft_data_smem, cft_tma_mbars, args.numRanks);
    const size_t leMirrorBytes = ::nccl_ep::align<size_t>(static_cast<size_t>(args.numRanks) * sizeof(uint32_t), 16);
    list = reinterpret_cast<int*>(cft_dyn_smem_ + Geometry::kTilesBytes + leMirrorBytes + kCftDestScratchBytes);
    nd = list + nTokMax * kNumTopk;
    hdrBatch = reinterpret_cast<uint8_t*>(
        ::nccl_ep::align<uintptr_t>(reinterpret_cast<uintptr_t>(nd + nTokMax), 16));
    self = cftSelfDestination<Geometry::kZeroCopy>(
        recvBuf, args.outDataBuf, args.currRank, args.numRanks,
        static_cast<size_t>(args.maxTokensPerRank) * msg.msgBytes,
        args.maxTokensPerRank, msg.hdrBytes, msg.hiddenBytes);
    for (int i = threadId; i < kRanks * kMaskWords; i += numWarps * 32) {
        (&cs.tokMask[0][0])[i] = 0ull;
    }
    if (warpId == 0) {
        cftInitSender(sender, cft.peerLeIds, args.numRanks, laneId);
    }
    __syncthreads();
}

template <int kNumTopk, int kNumRanks, class Geometry, typename WeightT>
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
        kTransportOffset + sizeof(nccl_ep::cft::Smem);
    static_assert(sizeof(LsaCftCountedWireHeader<kNumTopk>) == kTransportOffset,
                  "compact counted header must end at the transport slot");
    // These are CTA-uniform launch invariants already validated by host
    // admission.  One diagnostic owner is sufficient; making all 256 threads
    // reload and test them only lengthens the latency-critical counted kernel.
    if (threadId == 0) {
        EP_DEVICE_ASSERT(cft.peerLeIds != nullptr && cft.recvByteCounters != nullptr &&
                         args.rankMask == nullptr && args.recvDataWindow != ncclWindow_t{} &&
                         kNumRanks <= kLsaCftMaxRanks &&
                         args.maxTokensPerRank < (1 << kLsaCftCtaShift));
    }
    extern __shared__ __align__(16) uint8_t cft_counted_dyn_smem_[];
    static_assert(
        kDestScratchOffset + kNumTopk * sizeof(int) + 2 * sizeof(int) <=
            Geometry::kPayloadOffset,
        "counted transport, route scratch, and controls must fit tile-header padding");
    static_assert(kTransportOffset % alignof(nccl_ep::cft::Smem) == 0,
                  "compact counted transport alignment");
    auto* const transport = reinterpret_cast<nccl_ep::cft::Smem*>(
        cft_counted_dyn_smem_ + kTransportOffset);
    sender = cftCarveSendContext<Geometry>(
        cft_counted_dyn_smem_, transport, &transport->bar, kNumRanks);
    sender.destScratch = reinterpret_cast<int*>(
        cft_counted_dyn_smem_ + kDestScratchOffset);
    self = cftSelfDestination<Geometry::kZeroCopy>(
        recvBuf, args.outDataBuf, args.currRank, kNumRanks,
        static_cast<size_t>(args.maxTokensPerRank) * msg.msgBytes,
        args.maxTokensPerRank, msg.hdrBytes, msg.hiddenBytes);
    if (warpId == 0) {
        if (laneId == 0) {
            // The same slot is reinitialized for fabric reports only after
            // cftAwaitStagedPayload has consumed this TMA phase.
            nccl_ep::cft::cft_tma_mbar_init(&transport->bar);
            sender.leMirror = cft.peerLeIds;
        }
    }
}

// Participants: complete helper warps (all warps except warp 0). Each warp
// owns strided token lists; masks are atomic ORs. Sentinel rows are disjoint
// across all helper threads/CTAs. CTA 0 also clears the next count bank.
// The caller's barrier A joins these writes with warp 0 before reservation.
template <int kNumTopk, typename TopkIdxT, int kMaskWords, int kRanks, typename WeightT>
__forceinline__ __device__ void preprocessRoutingCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, int smId, int warpId, int laneId,
    int numSms, int numWarps, int numLocalExperts, int nTok, int* list, int* nd,
    int* nextRecvCntBuf, LsaCftSmem<kMaskWords, kRanks>& cs) {
    lsaCftPreprocess<kNumTopk>(
        static_cast<const TopkIdxT*>(args.inTopkIdx), args.numTokens, numSms, smId, nTok,
        numLocalExperts, warpId - 1, numWarps - 1, laneId, list, nd, cs);
    const size_t totalTopkEntries = static_cast<size_t>(args.numRanks) * args.maxTokensPerRank * kNumTopk;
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
    if (smId == 0) {
        cleanNextRecvCntBufStrided(
            nextRecvCntBuf, args.lsaSignalingCleanCount, helperThread, helperThreads);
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

// Warp 0 directly reserves one counted token and prepares its routing header.
// This removes the general multi-token path's rank masks and per-destination prefix
// scan. The compact dynamic scratch is exactly top-k (rank, slot) pairs.
// Payload issue is deliberately separate: every CTA first completes routing,
// then the elected CTA publishes counts while TMA/fabric payload work proceeds.
template <int kNumTopk, int kNumRanks, int kNumLocalExperts, int kTinyNumSms,
          ncclEpExpertIdKind_t kOutputKind,
          typename TopkIdxT, class Geometry, typename WeightT>
__forceinline__ __device__ unsigned prepareCountedTokenCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, CftSendContext<Geometry>& sender,
    const CftMessageLayout& msg, int smId, int numSms, int laneId) {
    static_assert(Geometry::kRingDepth == 1, "compact counted routing requires one stage");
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
        EP_DEVICE_ASSERT(args.numTokens > 0 && numSms == args.numTokens);
        if constexpr (kTinyNumSms != 0) {
            EP_DEVICE_ASSERT(numSms == kTinyNumSms);
        }
    }
    uint8_t* const tile = sender.tile(0);
    int* const dscratch = sender.destScratch;
    int* const control = reinterpret_cast<int*>(
        tile + Geometry::kPayloadOffset - 2 * sizeof(int));

    if (laneId == 0) {
        const uint8_t* scales = Geometry::kForwardScales
            ? static_cast<const uint8_t*>(args.inScalesBuf) + static_cast<size_t>(smId) * Geometry::kScaleBytes
            : nullptr;
        cftStagePayload(sender, 0,
                        static_cast<const int4*>(args.inData) +
                            static_cast<size_t>(smId) * (msg.hiddenBytes / sizeof(int4)),
                        msg, scales);
    }
    // Idle receive warps clear the opposite signaling bank concurrently in
    // dispatchCountedSendPhaseCftLsa. Warp 0 stays entirely on token staging,
    // routing, and header construction.
    int expert = -1;
    int dstRank = -1;
    if (laneId < kNumTopk) {
        expert = static_cast<int>(ld_read_only_global(
            static_cast<const TopkIdxT*>(args.inTopkIdx) +
            static_cast<size_t>(smId) * kNumTopk + laneId));
        if (expert >= 0) {
            dstRank = getExpertRankIdx(expert, kNumLocalExperts);
        }
    }
    const unsigned same = __match_any_sync(0xffffffffu, dstRank);
    const bool win = dstRank >= 0 && laneId == (__ffs(same) - 1);
    const unsigned winMask = __ballot_sync(0xffffffffu, win);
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
        if (smId == kTinyNumSms - 1 && laneId < kNumRanks) {
            args.rankSentCnt[laneId] = totalForLaneRank;
        }
    } else if (win) {
        if constexpr (kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit) {
            // The exact one-token specialization carries its complete 0/1
            // destination table in shared control state; no global counter
            // update is needed.
            mySlot = 0;
        } else if (numSms == 1) {
            // This warp is the sole producer for the round. Every destination
            // has exactly one packed message, so avoid an uncontended global
            // RMW and publish the count with a plain store.
            mySlot = 0;
            args.rankSentCnt[dstRank] = 1;
        } else {
            mySlot = atomic_add_relaxed_global(args.rankSentCnt + dstRank, 1);
        }
    }
    if (win) {
        const int pos = __popc(winMask & ((1u << laneId) - 1u));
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

    float topkWeight = 0.0f;
    if (laneId < kNumTopk) {
        topkWeight = static_cast<float>(ld_read_only_global(
            args.inTopkWeights + static_cast<size_t>(smId) * kNumTopk + laneId));
    }
    // Self does not need to round-trip the compact routing header through the
    // internal receive region.  The routing warp already owns every value
    // needed by the caller-visible metadata, and selfSlot is final for this
    // token.  Materialize it once here; the receive warp still publishes the
    // source count and clears the full unused logical tail, but skips this live-row
    // decode.  The cross-CTA routing election orders these stores before the
    // self-count release, while kernel completion protects the next consumer.
    int selfOutputExpert = -1;
    if (laneId < kNumTopk && dstRank == args.currRank) {
        selfOutputExpert = lsaCftPackedOutputExpert(
            expert, args.currRank, kNumLocalExperts, kOutputKind);
    }
    const unsigned selfExpertMask =
        __ballot_sync(0xffffffffu, selfOutputExpert >= 0);
    if (selfSlot >= 0 && laneId < kNumTopk) {
        st_na_global(
            args.outRecvTopkIdx +
                (static_cast<size_t>(args.currRank) * args.maxTokensPerRank + selfSlot) *
                    kNumTopk + laneId,
            selfOutputExpert);
        lsaCftStoreWeight(
            args.outRecvTopkWeights +
                (static_cast<size_t>(args.currRank) * args.maxTokensPerRank + selfSlot) *
                    kNumTopk + laneId,
            topkWeight);
    }
    if (selfSlot >= 0 && laneId == 0) {
        const int slot = args.currRank * args.maxTokensPerRank + selfSlot;
        int* const recvSrcInfo =
            args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1);
        recvSrcInfo[0] = smId;
        recvSrcInfo[1] = slot;
        if constexpr (kNumTopk > 1) {
            recvSrcInfo[2] = selfExpertMask != 0u ? __ffs(selfExpertMask) - 1 : -1;
        }
    }
    auto* const hdr = reinterpret_cast<LsaCftCountedWireHeader<kNumTopk>*>(tile);
    if (laneId == 0) {
        hdr->tokenId = smId;
    }
    if (laneId < kNumTopk) {
        hdr->expertIds[laneId] = static_cast<uint16_t>(expert);
        hdr->topkWeights[laneId] = topkWeight;
    }
    __syncwarp();
    if (laneId == 0) {
        // The compact header is now immutable. Release its generic shared
        // stores to the Fabric proxy while the much larger payload TMA load is
        // still in flight; the later issue path can avoid serializing this
        // fence after cftAwaitStagedPayload(). The next operation is always a
        // complete-warp election or a named-barrier handoff, so no second warp
        // barrier is needed after lane 0 completes the release.
        nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release,
                               nccl_ep::cft::ProxyType::Generic,
                               nccl_ep::cft::ProxyType::Fabric,
                               nccl_ep::cft::FenceScope::Cta);
    }
    // Remote destinations consume the common, unsanitized routing header
    // from this shared tile through the counted CFT channel.  Self metadata
    // was materialized directly above, so no generic header copy is needed.
    return winMask;
}

// Warps 0 and 1 consume the route prepared above. Warp 0 waits for the staged
// payload and issues remote counted puts; warp 1 concurrently issues and
// drains the self TMA store. The routing-election winner publishes the complete
// self count once (single-publisher structure). Counted destination
// descriptors are packed into one word, reducing shared memory
// without changing the CTA/grid, wire bytes, or caller-visible layout.
template <class Geometry, typename WeightT>
__forceinline__ __device__ void sendPreparedCountedTokenCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    CftSendContext<Geometry>& sender, const CftSelfDestination& self,
    const CftMessageLayout& msg,
    int smId, int warpId, int laneId, unsigned winMask) {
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
                // completed TMA barrier. No other thread uses that barrier
                // after the warp-pair handoff above.
                mbarrier_inval(&sender.fabric.smem->bar);
                sender.fabric.init(ncclCoopThread{});
                cftPutToken<Geometry, false, true, true>(
                    sender, cft, self, msg, dscratch, tile, winMask,
                    byteCntrOff, args.currRank,
                    /*skipHdr=*/false, /*uncountedPayload=*/false);
                cftReleaseCountedTileTerminal(
                    sender, args.timeoutCycles, args.asyncErrorFlag, args.currRank);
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
}

template <int kNumTopk, int kNumRanks, int kNumLocalExperts, int kNumWarps,
          int kTinyNumSms, int kPhases,
          ncclEpExpertIdKind_t kOutputKind,
          typename TopkIdxT, class Geometry, typename WeightT>
__forceinline__ __device__ bool dispatchCountedSendPhaseCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    CftSendContext<Geometry>& sender, const CftSelfDestination& self,
    const CftMessageLayout& msg,
    int* recvCntBuf, int* nextRecvCntBuf, size_t recvCntOff,
    int smId, int warpId, int laneId, int numSms) {
    int* const control = reinterpret_cast<int*>(
        sender.tile(0) + Geometry::kPayloadOffset - 2 * sizeof(int));
    // Preserve the shared dispatch/combine bank lifecycle without a serialized
    // prepare launch. Warps not used by the two send issuers clear the complete
    // next-bank signal + read-done span while warp 0 stages/routes this token.
    // At B1 the final warp is reserved for early count publication; all other
    // shapes can use every non-sender warp. Global striding gives each word one
    // writer across the existing one-CTA-per-token grid.
    const int clearWarpEnd = numSms == 1 ? kNumWarps - 1 : kNumWarps;
    const int clearWarpsPerCta = clearWarpEnd - 2;
    EP_DEVICE_ASSERT(clearWarpsPerCta > 0);
    if (warpId >= 2 && warpId < clearWarpEnd) {
        const int clearThread =
            smId * clearWarpsPerCta * 32 + (warpId - 2) * 32 + laneId;
        const int clearThreads = numSms * clearWarpsPerCta * 32;
        cleanNextRecvCntBufStrided(
            nextRecvCntBuf, args.lsaSignalingCleanCount, clearThread, clearThreads);
        if (numSms > 1) {
            // Several tokens: release this warp's share of the reset at system
            // scope here. The elected publisher has its payload load outstanding
            // and a fence there would wait for it; this warp has nothing pending.
            __syncwarp();
            if (laneId == 0) {
                memory_fence_release_sys();
            }
        }
    }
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
            kOutputKind, TopkIdxT>(
            args, sender, msg, smId, numSms, laneId);
    }
    if (numSms == 1) {
        // Hand warp 0's prepared headers/counts to the last warp using a
        // two-warp named barrier. The last warp then publishes counts while
        // warp 0 concurrently issues the payload. This preserves
        // count/payload overlap without a CTA-wide barrier or an uncontended
        // source-wide election.
        EP_DEVICE_ASSERT(kNumWarps > 1);
        // The clearing warps (2 .. kNumWarps - 2) join too, so the publishing
        // warp's release below covers the next-bank reset.
        if (warpId != 1) {
            syncSmGroup(kLsaCftSendPairBarrier, (kNumWarps - 1) * 32);
        }
        if (warpId == kNumWarps - 1) {
            if (laneId == 0) {
                memory_fence_release_sys();  // next-bank reset before the count words, system scope
            }
            __syncwarp();
            if constexpr (kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit) {
                const unsigned unitCountMask = ll_lsa_cft_unit_count_destination_mask(
                    static_cast<unsigned>(control[0]));
                lsaCftPublishCounts<true>(
                    args.rankSentCnt, numSms, kNumRanks, args.currRank,
                    recvCntBuf, recvCntOff, args.windows, args.devComm,
                    args.asyncErrorFlag, laneId, /*countedPayload=*/true,
                    unitCountMask);
            } else {
                lsaCftPublishCounts(
                    args.rankSentCnt, numSms, kNumRanks, args.currRank,
                    recvCntBuf, recvCntOff, args.windows, args.devComm,
                    args.asyncErrorFlag, laneId, /*countedPayload=*/true, 0u);
            }
#pragma unroll 1
            if constexpr (!(kTinyNumSms == 1 && kNumRanks <= kLlCftUnitCountRankLimit)) {
                for (int r = laneId; r < kNumRanks; r += 32) {
                    args.rankSentCnt[r] = 0;
                }
            }
        }
        if (warpId == 0 || warpId == 1) {
            sendPreparedCountedTokenCftLsa(
                args, cft, sender, self, msg,
                smId, warpId, laneId, winMask);
            if (warpId == 0 && laneId == 0) {
                completeFullLowLatencyEpochImpl(
                    args.epochState, kPhases, /*shouldUpdate=*/true);
            }
        }
        return true;
    }

    // Elect and publish as soon as every CTA has completed routing, while
    // counted byte targets independently protect remote payload reads: count
    // propagation overlaps TMA/fabric issue. The election controls publication
    // and epoch advancement only, not receive ownership.
    // Warp 0 first joins the clearing warps of its CTA (2 .. kNumWarps - 1),
    // which have released their share of the next-bank reset at system scope;
    // the election then orders every CTA's release before the count words.
    if (warpId != 1) {
        syncSmGroup(kLsaCftSendPairBarrier, (kNumWarps - 1) * 32);
    }
    if (warpId == 0) {
        const bool receiveOwner = lsaCftFinishAndPublishCountedWarp(
            laneId, args.rankDone, numSms, kNumRanks, args.rankSentCnt,
            args.currRank, recvCntBuf, recvCntOff, args.windows, args.devComm,
            args.asyncErrorFlag, args.epochState, kPhases);
        (void)receiveOwner;
    }
    if (warpId == 0 || warpId == 1) {
        sendPreparedCountedTokenCftLsa(
            args, cft, sender, self, msg,
            smId, warpId, laneId, winMask);
    }
    // Do not converge the CTA here.  The elected count publication orders
    // every self routing header, and each remote counted-byte target gates
    // both its header and payload.  The caller consumes direct payloads
    // only after kernel completion.  Receive-group barriers below still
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
    int* recvCntBuf, int* nextRecvCntBuf, size_t recvCntOff,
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
            args, smId, warpId, laneId, numSms, numWarps, numLocalExperts, nTok, list, nd, nextRecvCntBuf, cs);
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
            nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_release,
                                   nccl_ep::cft::ProxyType::Fabric, nccl_ep::cft::ProxyType::Generic,
                                   nccl_ep::cft::FenceScope::Sys);
        }
    }
    __syncthreads();  // barrier B
    if (threadIdx.x == 0) {
        // One partial arrival and this CTA's self tokens. The publisher adds
        // numSms sentinel-clear arrivals, making self complete at 2*numSms.
        atomic_add_release_global(recvCntBuf + args.currRank,
                                  static_cast<int>((1u << kLsaCftCtaShift) | static_cast<unsigned>(cs.cnt[args.currRank])));
    }
    return lsaCftFinishAndPublish(
        warpId, numWarps, laneId, args.rankDone, numSms, args.numRanks, args.rankSentCnt,
        args.currRank, recvCntBuf, recvCntOff, args.windows, args.devComm, args.asyncErrorFlag);
}

// Participants: the first lane of an active receive group. Owns its byte
// target.
//   kLocalCounted: this kernel is the compact counted kernel. Every rank of
//                  the group then runs it (the selection is group-wide), so
//                  every remote source is counted and flag decoding and every
//                  ordinary-put branch compile out.
// countedMsgBytes is the message size of a counted source.
template <bool kLocalCounted, typename WeightT>
__forceinline__ __device__ void awaitSourceCountCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    int* recvCntBuf, size_t countedMsgBytes, int numSms, int numLocalExperts,
    int srcRank, int rankLaneIdx) {
    constexpr bool kAllSourcesCounted = kLocalCounted;
    const bool selfSrc = srcRank == args.currRank;
    const auto startTime = clock64();
    unsigned w;
    while (true) {
        w = ld_relaxed_sys_global(reinterpret_cast<const uint32_t*>(recvCntBuf + srcRank));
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
    const bool srcCounted = !selfSrc &&
        (kAllSourcesCounted || (w & kLsaCftCountedFlag) != 0u);
    if constexpr (!kLocalCounted) {
        if (!selfSrc) {
            // The general kernel writes -1 over every ID row in its send phase.
            // Wait until every local CTA has marked that pass complete before
            // this group stores live rows, for a counted source as well: its
            // byte target orders its own header and payload, not this rank's
            // sentinel pass. Uncounted rounds also use that publication to join
            // every local self partial before generic receive-buffer reads.
            while (((ld_relaxed_sys_global(reinterpret_cast<const uint32_t*>(recvCntBuf + args.currRank)) >>
                     kLsaCftCtaShift) & kLsaCftArrivalMask) < static_cast<unsigned>(numSms)) {
                if (static_cast<uint64_t>(clock64() - startTime) > args.timeoutCycles) {
                    cftReportRecvFailure(args.asyncErrorFlag, args.currRank, args.currRank, -1,
                                         "dispatch count (own sentinel mark)");
                    break;
                }
            }
            (void)ld_acquire_global(recvCntBuf + args.currRank);
        }
    }
    if (selfSrc) {
        (void)ld_acquire_global(recvCntBuf + srcRank);
    } else if constexpr (!kAllSourcesCounted) {
        if (!srcCounted) {
            // An ordinary message is made visible by the source's release count.
            // A counted source carries its header through fabric instead; the CFT
            // byte-counter acquire below is its sole data-visibility edge, so a
            // system acquire on the size-only count is redundant.
            (void)ld_acquire_sys_global(recvCntBuf + srcRank);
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
                nccl_ep::cft::memFence(ncclCoopThread{}, cuda::memory_order_acquire,
                                       nccl_ep::cft::ProxyType::Fabric,
                                       nccl_ep::cft::ProxyType::Generic,
                                       nccl_ep::cft::FenceScope::Sys);
            }
        }
    }
}

// Participants: entire CTA, even when a receive group has no assigned rank lane.
// Each active group's first lane polls its source count. Sources choose
// completion independently via their packed flag.
// Named barriers release only that group's warps; with >14 groups the final
// CTA-wide barrier MUST include inactive groups. Compiler fences keep generic
// header loads after the acquire and the group/CTA handoff.
template <bool kLocalCounted,
          int kNumRanks, int kNumWarpGroups,
          int kNumWarpsPerGroup, int kRecvLanesPerRank, typename WeightT>
__forceinline__ __device__ void syncAndRecvCountsCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    int* recvCntBuf, size_t countedMsgBytes, int laneId, int numSms, int numLocalExperts,
    int warpGroupId, int subWarpId, int responsibleRecvGroup) {
    constexpr bool kPerGroupRelease = kNumWarpGroups + kLsaCftGroupBarrierBase <= 16;
    if (responsibleRecvGroup < kNumRanks * kRecvLanesPerRank) {
        const int srcRank = responsibleRecvGroup / kRecvLanesPerRank;
        const int rankLaneIdx = responsibleRecvGroup % kRecvLanesPerRank;
        if (subWarpId == 0 && laneId == 0) {
            awaitSourceCountCftLsa<kLocalCounted>(
                args, cft, recvCntBuf, countedMsgBytes,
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

// Materialize the 48/64-byte counted wire header. This preserves the ordinary
// rank-major output contract while avoiding the ordinary header's per-entry
// padding on the fabric wire.
template <int kNumTopk, ncclEpExpertIdKind_t kOutputKind, int kRowsPerWarp, typename WeightT>
__forceinline__ __device__ void recordCompactCountedMetadataCftLsa(
    const LsaCftCountedWireHeader<kNumTopk>* hdr, int slot, int laneId, int rowLane,
    bool rowActive, int* recvSrcInfo,
    int32_t* outRecvTopkIdx, WeightT* outRecvTopkWeights,
    int numLocalExperts, int currRank) {
    static_assert(kRowsPerWarp == 1 || kRowsPerWarp == 2 ||
                      kRowsPerWarp == 4 || kRowsPerWarp == 8,
                  "counted metadata supports one, two, four, or eight rows per warp");
    static_assert(kOutputKind == NCCL_EP_EXPERT_ID_LOCAL ||
                      kOutputKind == NCCL_EP_EXPERT_ID_GLOBAL,
                  "compact counted output expert IDs must be local or global");
    constexpr int kLanesPerRow = 32 / kRowsPerWarp;
    constexpr int kEntriesPerLane = (kNumTopk + kLanesPerRow - 1) / kLanesPerRow;
    static_assert(kEntriesPerLane <= 2,
                  "a counted metadata lane handles at most two top-k entries");
    const int rowGroup = laneId / kLanesPerRow;
    unsigned currRankMask = 0u;
#pragma unroll
    for (int entry = 0; entry < kEntriesPerLane; ++entry) {
        const int topkLane = rowLane + entry * kLanesPerRow;
        int globalExpert = -1;
        if (rowActive && topkLane < kNumTopk) {
            const unsigned packedExperts = static_cast<unsigned>(ld_nc_global(
                reinterpret_cast<const int*>(hdr->expertIds) + topkLane / 2));
            globalExpert = static_cast<int>((packedExperts >> (16 * (topkLane & 1))) & 0xffffu);
        }
        const int outputExpert = rowActive && topkLane < kNumTopk
            ? lsaCftPackedOutputExpert(globalExpert, currRank, numLocalExperts, kOutputKind)
            : -1;
        // Every lane executes every ballot. For the eight-row specialization,
        // the first ballot covers top-k entries 0..3 and the second 4..7.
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
                ld_nc_global(hdr->topkWeights + topkLane));
        }
    }
    if (rowActive && rowLane == 0) {
        recvSrcInfo[0] = ld_nc_global(&hdr->tokenId);
        recvSrcInfo[1] = slot;
        if constexpr (kNumTopk > 1) {
            recvSrcInfo[2] = currRankMask != 0u ? __ffs(currRankMask) - 1 : -1;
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
          ncclEpExpertIdKind_t kRecvTopkIdxKind, bool kScalarIdTail = false, typename WeightT>
__forceinline__ __device__ void recordRecvTokensCftLsa(
    const dispatch_kernel_args_t<WeightT>& args, const cft_dispatch_args_t& cft,
    const int* recvCntBuf, const void* recvBuf, size_t numBytesPerMsg,
    size_t dispatch_hdr_sz, size_t hiddenInt4, size_t scaleInt4, int laneId, int numLocalExperts,
    int subWarpId, int responsibleRecvGroup) {
    if (responsibleRecvGroup >= kNumRanks * kRecvLanesPerRank) {
        return;
    }
    static_assert(kRecvRowsPerWarp == 1 || kRecvRowsPerWarp == 2 ||
                      kRecvRowsPerWarp == 4 || kRecvRowsPerWarp == 8,
                  "receive metadata supports one, two, four, or eight rows per warp");
    static_assert(kNumTopk <= 2 * (32 / kRecvRowsPerWarp),
                  "each receive metadata lane handles at most two top-k entries");
    static_assert(kRecvRowsPerWarp == 1 || (kZeroCopy && kCompactCountedHeader),
                  "multi-row receive warps require compact counted zero-copy");
    static_assert(!kDirectSelfMetadata || (kZeroCopy && kRecvLanesPerRank == 1),
                  "direct self metadata requires direct payload output and one receive lane per source");
    constexpr int kLanesPerRow = 32 / kRecvRowsPerWarp;
    const int rowGroup = laneId / kLanesPerRow;
    const int rowLane = laneId % kLanesPerRow;
    const int srcRank = responsibleRecvGroup / kRecvLanesPerRank;
    const int rankLaneIdx = responsibleRecvGroup % kRecvLanesPerRank;
    int numRecvTokens;
    if constexpr (kCompactCountedHeader) {
        // Admission for the compact counted path already requires a null rank
        // mask.  Burn that invariant in so every receive group avoids loading
        // and testing the unused mask pointer.
        numRecvTokens = lsaCftDecodeCount(recvCntBuf, srcRank);
    } else {
        numRecvTokens = isRankMasked(args.rankMask, srcRank)
            ? 0
            : lsaCftDecodeCount(recvCntBuf, srcRank);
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
        // extent here.
        if constexpr (kCompactCountedHeader) {
            const size_t staleRows = args.maxTokensPerRank > numRecvTokens
                ? static_cast<size_t>(args.maxTokensPerRank - numRecvTokens)
                : 0;
            int32_t* const staleBase = args.outRecvTopkIdx +
                (static_cast<size_t>(srcRank) * args.maxTokensPerRank + numRecvTokens) * kNumTopk;
            lsaCftFillStaleRows<kNumTopk, kScalarIdTail>(staleBase, staleRows, laneId);
        }
    }
    const bool remoteSrc = srcRank != args.currRank;
    if constexpr (kDirectSelfMetadata) {
        // The counted routing warp already wrote every live self row directly
        // to its final metadata tensors.  Count publication and stale-tail
        // maintenance above remain receiver-owned; no internal self header or
        // payload work remains for this source group.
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
                args.maxTokensPerRank * numBytesPerMsg;
    }
    // Header form of this source: every source of a compact counted kernel
    // is compact, every source of the general kernel is ordinary.
    (void)rowGroup; (void)rowLane; (void)dispatch_hdr_sz; (void)hiddenInt4; (void)scaleInt4;
    if constexpr (kCompactCountedHeader) {
        constexpr size_t kCompactHdrBytes = sizeof(LsaCftCountedWireHeader<kNumTopk>);
        for (int rowBase =
                 (rankLaneIdx * kNumWarpsPerGroup + subWarpId) * kRecvRowsPerWarp;
             rowBase < numRecvTokens;
             rowBase += kNumWarpsPerGroup * kRecvLanesPerRank * kRecvRowsPerWarp) {
            const int i = rowBase + rowGroup;
            const bool rowActive = i < numRecvTokens;
            // Inactive tail groups still participate in the full-warp
            // ballots in the compact metadata helper. Point them at row
            // zero, but guard every load/store with rowActive.
            const int safeI = rowActive ? i : 0;
            const int slot = srcRank * args.maxTokensPerRank + safeI;
            int* recvSrcInfo = args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1);
            recordCompactCountedMetadataCftLsa<
                kNumTopk, kRecvTopkIdxKind, kRecvRowsPerWarp>(
                reinterpret_cast<const LsaCftCountedWireHeader<kNumTopk>*>(
                    srcRankRecvBase + static_cast<size_t>(safeI) * kCompactHdrBytes),
                slot, laneId, rowLane, rowActive, recvSrcInfo,
                args.outRecvTopkIdx, args.outRecvTopkWeights,
                numLocalExperts, args.currRank);
        }
    } else {
        // Ordinary headers in the general kernel use complete receive warps.
        const size_t ordinaryHdrBytes = dispatch_hdr_sz;
        const size_t ordinaryMsgBytes = numBytesPerMsg;
        const size_t hdrStride = remoteSrc && !kZeroCopy ? ordinaryMsgBytes : ordinaryHdrBytes;
        for (int i = rankLaneIdx * kNumWarpsPerGroup + subWarpId;
             i < numRecvTokens;
             i += kNumWarpsPerGroup * kRecvLanesPerRank) {
            const int slot = srcRank * args.maxTokensPerRank + i;
            const auto* hdr = reinterpret_cast<const DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(
                srcRankRecvBase + static_cast<size_t>(i) * hdrStride);
            int* recvSrcInfo = args.outSrcInfo + kNumRanks + static_cast<size_t>(slot) * (kNumTopk + 1);
            recordRankMajorRecvTokenMetadata(
                hdr, slot, kNumTopk, numLocalExperts, args.currRank, laneId,
                recvSrcInfo, args.outRecvTopkIdx, args.outRecvTopkWeights, kRecvTopkIdxKind);
            const size_t payloadBytes = ordinaryMsgBytes - ordinaryHdrBytes;
            const uint8_t* payloadSrc;
            if (remoteSrc && !kZeroCopy) {
                payloadSrc = srcRankRecvBase + static_cast<size_t>(i) * ordinaryMsgBytes + ordinaryHdrBytes;
            } else {
                payloadSrc = srcRankRecvBase + static_cast<size_t>(args.maxTokensPerRank) * ordinaryHdrBytes +
                    static_cast<size_t>(i) * payloadBytes;
            }
            const bool payloadAlreadyPlaced = kZeroCopy || !remoteSrc;
            if (args.recvDataWindow == ncclWindow_t{} && !payloadAlreadyPlaced) {
                const int4* src = reinterpret_cast<const int4*>(payloadSrc);
                int4* dst = static_cast<int4*>(args.outDataBuf) + static_cast<size_t>(slot) * hiddenInt4;
                UNROLLED_WARP_COPY(7, laneId, static_cast<int>(hiddenInt4), dst, src, ld_nc_global, st_na_global);
            }
            if constexpr (kForwardScales) {
                if (!payloadAlreadyPlaced) {
                    const int4* src = reinterpret_cast<const int4*>(payloadSrc) + hiddenInt4;
                    int4* dst = static_cast<int4*>(args.outScalesBuf) + static_cast<size_t>(slot) * scaleInt4;
                    UNROLLED_WARP_COPY(2, laneId, static_cast<int>(scaleInt4), dst, src, ld_nc_global, st_na_global);
                }
            }
        }
    }
}

// Rank-major CFT entry point. Initialization and all phase helpers are CTA
// cooperative; SEND returns the elected last sender for the shared epoch rule.
// Split RECV chooses/advances its pending epoch in selectLowLatencyEpoch.
// The launch geometry (warps, ranks, local experts, receive groups, phases)
// and the receive ID numbering are compile-time constants of the variant.
// kRecipe NONE or FWD. FWD scale rows are opaque bytes: kScaleBytes is the
// caller's scale row (scales per token times the scale element size).
template <typename WeightT, int kHidden, int kNumTopk, typename TopkIdxT, ncclDataType_t kTokenDtype,
          bool kCftZeroCopy, bool kCftCountedPayload, int kCftMaskWords,
          int kCftNumWarps, int kCftNumRanks, int kCftNumLocalExperts,
          int kCftNumWarpsPerGroup, int kCftRecvLanesPerRank, int kCftTinyNumSms,
          int kCftPhases, ncclEpExpertIdKind_t kCftRecvTopkIdxKind,
          int kCftRecvRowsPerWarp, bool kCftEmptyCounted = false, bool kCftScalarIdTail = false,
          ncclEpDispQuant_t kRecipe = NCCL_EP_DISP_QUANT_NONE, int kScaleBytes = 0>
__device__ __forceinline__ void dispatch_kernel_impl_cft_rm_lsa(const dispatch_kernel_args_t<WeightT>& args) {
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
    const int smId = static_cast<int>(blockIdx.x);
    const int threadId = static_cast<int>(threadIdx.x);
    const int warpId = threadId / 32, laneId = get_lane_id();
    const int numSms = kCftTinyNumSms != 0 ? kCftTinyNumSms : static_cast<int>(gridDim.x);
    if constexpr (kCftTinyNumSms != 0) {
        if (threadId == 0) {
            EP_DEVICE_ASSERT(static_cast<int>(gridDim.x) == kCftTinyNumSms);
        }
    }
    constexpr int numWarps = kCftNumWarps;
    constexpr int numLocalExperts = kCftNumLocalExperts;
    constexpr int numWarpGroups = kCftNumWarps / kCftNumWarpsPerGroup;
    const int warpGroupId = warpId / kCftNumWarpsPerGroup;
    const int subWarpId = warpId % kCftNumWarpsPerGroup;
    const cft_dispatch_args_t cft = args.cft;
    constexpr int recvLanesPerRank = kCftRecvLanesPerRank;
    constexpr int numRecvGroups = kCftNumRanks * recvLanesPerRank;
    // A large launch may pad the receive grid up to the requested SM budget.
    // Distribute the receive groups column-major in that case so
    // every CTA owns at least one receive group; the tail of the second column
    // is intentionally inactive. Exact receive grids keep their adjacent-group
    // mapping, which is better for small rounds waiting on the same source.
    const bool paddedRecvGrid = numSms * numWarpGroups > numRecvGroups;
    const int distributedRecvGroup = paddedRecvGrid
        ? warpGroupId * numSms + smId
        : smId * numWarpGroups + warpGroupId;
    const unsigned int epoch = selectLowLatencyEpoch(args.epochState, kCftPhases, smId, threadId);
    const size_t bank = static_cast<size_t>(epoch & 1U);
    const size_t bankNext = bank ^ 1U;
    const size_t recvOff = args.recvOff + bank * args.payloadSlotStride;
    const size_t recvCntOff = args.recvCntOff + bank * args.signalSlotStride;
    char* const rdmaBase = static_cast<char*>(args.rdmaBuf);
    void* const recvBuf = rdmaBase + recvOff;
    int* const recvCntBuf = reinterpret_cast<int*>(rdmaBase + recvCntOff);
    int* const nextRecvCntBuf = reinterpret_cast<int*>(rdmaBase + args.recvCntOff + bankNext * args.signalSlotStride);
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
    constexpr size_t countedMsgBytes = msgBytes;
    EP_STATIC_ASSERT(msgBytes % sizeof(int4) == 0,
                     "counted CFT message must be int4 aligned");
    if constexpr (kForwardScales && !kCftEmptyCounted) {
        if (threadId == 0) {
            // A generic zero-length local input may have null storage. This
            // rank still receives peer rows, so retain output/stride checks.
            // Counted nonempty sources retain their original pointer check.
            EP_DEVICE_ASSERT(((!kCftCountedPayload && args.numTokens == 0) ||
                              args.inScalesBuf != nullptr) &&
                             args.outScalesBuf != nullptr && args.scaleBytesPerToken == kScaleBytes);
        }
    }
    bool isLastCta = false;

#if NCCL_EP_CFT_DEVICE_SUPPORTED
    using Geometry = CftTileGeometry<kHidden, kNumTopk, NCCL_EP_LAYOUT_RANK_MAJOR,
                                     kCftZeroCopy, static_cast<int>(hiddenBytes), kScaleBytes,
                                     kCftCountedPayload ? 1 : 2>;
    const CftMessageLayout msg{hdrBytes, hiddenBytes, payloadBytes, msgBytes, args.maxTokensPerRank};
    if constexpr (kCftEmptyCounted) {
        EP_STATIC_ASSERT(kCftCountedPayload && kCftZeroCopy && kCftRecvLanesPerRank == 1,
                         "empty source must retain the compact counted receive protocol");
        if (threadId == 0) {
            EP_DEVICE_ASSERT(args.numTokens == 0 && numSms == 1 &&
                             gridDim.x == 1 && args.rankMask == nullptr);
        }
        if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) != 0) {
            // No input, route, scale, weight or payload access. Reuse the normal
            // count publisher with a zero census and preserve next-bank cleanup.
            cleanNextRecvCntBufStrided(nextRecvCntBuf, args.lsaSignalingCleanCount,
                                      threadId, kCftNumWarps * 32);
            for (int r = threadId; r < kCftNumRanks; r += kCftNumWarps * 32) args.rankSentCnt[r] = 0;
            __syncthreads();
            if (warpId == 0) {
                if (laneId == 0) {
                    // System-scope release of the next-bank reset before the
                    // relaxed count stores (the CTA barrier joined the clear).
                    memory_fence_release_sys();
                }
                __syncwarp();
                lsaCftPublishCounts(args.rankSentCnt, 1, kCftNumRanks, args.currRank,
                    recvCntBuf, recvCntOff, args.windows, args.devComm, args.asyncErrorFlag,
                    laneId, /*countedPayload=*/true, 0u);
                if (laneId == 0) completeFullLowLatencyEpochImpl(args.epochState, kCftPhases, true);
            }
            isLastCta = true;
        }
    } else if constexpr (kCftCountedPayload) {
        EP_STATIC_ASSERT(kCftZeroCopy, "compact counted CFT requires direct output windows");
        CftSendContext<Geometry> sender;
        CftSelfDestination self{};
        initCountedDispatchCftLsa<kNumTopk, kCftNumRanks>(
            args, cft, msg, recvBuf, sender, self,
            threadId, warpId, laneId, numSms);
        if constexpr (kForwardScales) {
            self.scaleBase = static_cast<uint8_t*>(args.outScalesBuf) +
                static_cast<size_t>(args.currRank) * args.maxTokensPerRank * scaleBytes;
        }
        if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) != 0) {
            isLastCta = dispatchCountedSendPhaseCftLsa<
                kNumTopk, kCftNumRanks, kCftNumLocalExperts, kCftNumWarps,
                kCftTinyNumSms, kCftPhases,
                kCftRecvTopkIdxKind,
                TopkIdxT>(
                args, cft, sender, self, msg,
                recvCntBuf, nextRecvCntBuf, recvCntOff,
                smId, warpId, laneId, numSms);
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
        if constexpr (!kCftZeroCopy) {
            self.payloadBase = static_cast<uint8_t*>(args.outDataBuf) +
                static_cast<size_t>(args.currRank) * args.maxTokensPerRank * hiddenBytes;
        }
        if constexpr (kForwardScales) {
            self.scaleBase = static_cast<uint8_t*>(args.outScalesBuf) +
                static_cast<size_t>(args.currRank) * args.maxTokensPerRank * scaleBytes;
        }
        if constexpr ((kCftPhases & LOW_LATENCY_SEND_PHASE) != 0) {
            isLastCta = dispatchSendPhaseCftLsa<kNumTopk, TopkIdxT>(
                args, cft, sender, self, msg, routing, list, nd, hdrBatch,
                recvCntBuf, nextRecvCntBuf, recvCntOff,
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
    constexpr int recvNumWarpGroups = numWarpGroups;
    constexpr int recvNumWarpsPerGroup = kCftNumWarpsPerGroup;
    const int recvWarpGroupId = warpGroupId;
    const int recvSubWarpId = subWarpId;
    const int recvGroupStride = numSms * numWarpGroups;
    // A one-CTA decode launch can expose fewer receive warp groups than source
    // ranks (EP=64 has 64 sources but only eight CTA warps). Reuse each group
    // for successive source ranks. This changes neither grid nor block size and
    // remains a single iteration for the established EP=8 geometry. A warp
    // group without a receive group still makes one pass: the helpers ignore
    // an out-of-range group, but with more than 14 warp groups the readiness
    // handoff is a CTA-wide barrier that every warp must join.
    for (int responsibleRecvGroup = distributedRecvGroup;;
         responsibleRecvGroup += recvGroupStride) {
#if NCCL_EP_CFT_DEVICE_SUPPORTED
        // Compact counted sources carry their routing header on CFT. Wait for
        // and acquire the complete message before materializing metadata.
        syncAndRecvCountsCftLsa<
            kCftCountedPayload,
            kCftNumRanks, recvNumWarpGroups, recvNumWarpsPerGroup,
            kCftRecvLanesPerRank>(
            args, cft, recvCntBuf, countedMsgBytes,
            laneId, numSms, numLocalExperts,
            recvWarpGroupId, recvSubWarpId, responsibleRecvGroup);
#endif
        recordRecvTokensCftLsa<kNumTopk, kCftZeroCopy, kForwardScales,
                               kCompactCountedHeader,
                               kCftCountedPayload,
                               kCftNumRanks, recvNumWarpsPerGroup, kCftRecvLanesPerRank,
                               kCftRecvRowsPerWarp,
                               kCftRecvTopkIdxKind, kCftScalarIdTail>(
            args, cft, recvCntBuf, recvBuf, msgBytes, hdrBytes,
            hiddenBytes / sizeof(int4), scaleBytes / sizeof(int4),
            laneId, numLocalExperts, recvSubWarpId, responsibleRecvGroup);
        if (responsibleRecvGroup + recvGroupStride >= numRecvGroups) {
            break;
        }
    }
}

}  // namespace ll
}  // namespace nccl_ep
