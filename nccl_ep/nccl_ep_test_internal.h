/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Internal test-only helpers — NOT part of the installed public API.
// Include this header only from unit test sources (C++ only), never from library code.
#pragma once
#include "nccl_ep.h"
#include <stdint.h>

// Returns the device pointer to the unified sparse-to-dense map for a HT handle.
// Rank-major layout: int32_t[nNodes * max_tokens_per_rank][n_ranks_per_node]
//   s2d[token][dest] = recv slot at dest, or -1.
// Expert-major layout: int32_t[nNodes * max_tokens_per_rank][num_topk]
//   s2d[token][k] = packed(rank_id<<24 | slot), or -1.
const int32_t* ncclEpHandle_test_getSparseToDenseMap(ncclEpHandle_t handle);

// FWD inline weights + IDs: selected payload width in words, or zero on fallback.
int ncclEpHandle_test_getCompactProbWireFloats(ncclEpHandle_t handle);

enum ncclEpTestMetadataMode {
    NCCL_EP_TEST_META_SCAN = 0,
    NCCL_EP_TEST_META_UNFUSED = 1,
    NCCL_EP_TEST_META_FUSED = 2
};

// Resolved metadata mode after UpdateHandle, including handle-specific fallbacks.
int ncclEpHandle_test_getMetadataMode(ncclEpHandle_t handle);

// Returns the HT scan-only workspace pointers wired into a handle. These buffers
// are group-owned and may be reused after ncclEpUpdateHandle completes.
void ncclEpHandle_test_getScanScratch(
    ncclEpHandle_t handle,
    const void** token_rank_mask,
    const void** preprocessing_scan_tmp,
    const int32_t** token_to_recv_slot);

// Returns num_topk stored in the handle.
int ncclEpHandle_test_getNumTopk(ncclEpHandle_t handle);

// Number of rows in the S2D: config.max_tokens_per_rank
int ncclEpHandle_test_getMaxTokensPerRank(ncclEpHandle_t handle);

// Number of ranks per NVLink node (== nRanks for single-node)
int ncclEpHandle_test_getNRanksPerNode(ncclEpHandle_t handle);

// Number of local experts per rank (num_experts / nRanks)
int ncclEpHandle_test_getExpertsPerRank(ncclEpHandle_t handle);

// HT only: total number of received tokens across all local experts.
// Reads handle->ht.num_tokens_for_experts via cudaMemcpy.
// Returns ncclInvalidUsage for non-HT algorithms.
ncclResult_t ncclEpHandle_test_getNumRecvTokens(ncclEpHandle_t handle, unsigned int* num_recv_tokens);

// Clear the handle's cached topk_idx pointer so the next ncclEpDispatch runs in
// scatter (backward, no-routing) mode.  HT only.
void ncclEpHandle_test_clearTopkIdx(ncclEpHandle_t handle);

// Returns the HT dispatch_tokens_per_chunk selected for this handle.
int ncclEpHandle_test_getDispatchTokensPerChunk(ncclEpHandle_t handle);

// Override the cached dynamic shared-memory limit for an internally-created
// test group. This is test-only and lets unit tests exercise launch fitting on
// devices whose physical limit is larger than the target budget.
ncclResult_t ncclEpGroup_test_setMaxDynamicSmem(ncclEpGroup_t group, int max_dynamic_smem);

// Returns the last LL combine launch's resolved warps-per-group, or zero when
// that group has not launched LL combine.
int ncclEpGroup_test_getLastLlCombineWarpsPerGroup(ncclEpGroup_t group);
// Returns the last HT push combine launch's chunk width (int4, after tile rounding), the device
// architecture it was resolved for, its load-ring depth and whether it stored chunks directly, or zeros
// when the group has not launched one.
void ncclEpGroup_test_getLastCombinePushLaunch(
    ncclEpGroup_t group, int* chunk_int4, unsigned int* device_sm, int* ring, bool* direct_store);
// Use the HT push combine load ring on any device where it fits, not only where
// ht_combine_push_ring_enabled selects it, so tests can run the ring off Rubin.
ncclResult_t ncclEpGroup_test_forceCombinePushRing(ncclEpGroup_t group, bool force);
// The HT push combine store mode, a nccl_ep::CombinePushStore (device/ht_ep_configs.cuh), of the group's later
// launches, resolved at group creation from NCCL_EP_HT_COMBINE_PUSH_STORE and the device (ht_combine_push_store).
// The getter returns -1 for a null group.
ncclResult_t ncclEpGroup_test_setCombinePushStore(ncclEpGroup_t group, int store);
int ncclEpGroup_test_getCombinePushStore(ncclEpGroup_t group);
// Whether the last HT push combine launch of the group was a PDL dependent of the kernel before it.
bool ncclEpGroup_test_getLastCombinePushUsedPdl(ncclEpGroup_t group);
// Whether the group's last HT pull dispatch was a PDL dependent.
bool ncclEpGroup_test_getLastDispatchPullUsedPdl(ncclEpGroup_t group);

// The nccl_ep::ll::LlCombineKernel (device/ll_ep_adapter.cuh) that the last LL combine of the group resolved to, or -1
// when none ran. Recorded on the host at call time, so it is valid right after ncclEpCombine returns.
int ncclEpGroup_test_getLastLlCombineKernel(ncclEpGroup_t group);
// The nccl_ep::ll::jit::LlDispatchAlgo (device/jit/ll_dispatch_jit.cuh) that the last LL dispatch of the group
// selected, or -1 when none did (the hierarchical kernel is not recorded). Recorded on the host when
// launch_ll_dispatch selects the kernel, so a call its later checks reject records it too; a call rejected
// earlier (a flat output that is not staged included) keeps the previous value.
int ncclEpGroup_test_getLastLlDispatchAlgo(ncclEpGroup_t group);
// The nccl_ep::ll::LlFlatPlacement (device/ll_ep_adapter.cuh) that dispatch compiled in, recorded with the kernel.
int ncclEpGroup_test_getLastLlDispatchFlatPlacement(ncclEpGroup_t group);

// The LSA-CFT dispatch kernel that the last LL dispatch of the group launched on this rank: compact is 1 for the
// compact counted kernel, 0 for the general kernel and -1 when no LSA-CFT dispatch ran; tail_fill_ctas is the number
// of fill-only CTAs appended to its grid; mixed_sources is 1 when it was built to receive from sources of either
// kernel; num_blocks is the launched grid; count_cta is 1 when the grid starts with the count CTA; dest_split is the
// number of token CTAs per token; compact_not_resident is 1 when the call chose the compact kernel, its grid was
// larger than the device holds at once and the general kernel was launched instead; recv_only_ctas is the number
// of receive-only CTAs behind the token CTAs. Recorded on the host at call time (at capture for a captured
// dispatch). Null outputs are skipped.
void ncclEpGroup_test_getLastLlCftDispatchLaunch(
    ncclEpGroup_t group, int* compact, int* tail_fill_ctas, int* mixed_sources, int* num_blocks,
    int* count_cta, int* dest_split, int* compact_not_resident, int* recv_only_ctas);

// The LSA-CFT dispatch settings a group created in the current environment would use: the NCCL_EP_LL_CFT_* tuning
// variables as the environment module parses and checks them (it warns about an invalid value and ignores it), with
// their defaults. lsa and count_cta are 0 or 1; mixed_sources is 1 for on, 0 for off or -1 for automatic;
// counted_max_tokens is the compact kernel's token threshold, 0 for off; tail_fill_ctas is -1 for automatic, 0 for
// off or the forced number; dest_split is -1 for automatic, 1 for off, or the upper bound 2 or 4;
// counted_max_bytes is the send-volume bound in bytes, -1 for the bound of the rank count and 0 for none; min_ctas
// is the floor of CTAs that receive, 0 for off. Host only: needs no group, communicator or GPU. Null outputs are
// skipped.
void ncclEp_test_getLlCftDispatchSettings(
    int* lsa, int* counted_max_tokens, int* tail_fill_ctas, int* count_cta, int* dest_split, int* mixed_sources,
    long long* counted_max_bytes, int* min_ctas);

// Copies the counted-byte state of LL CFT dispatch to the host, for parity 0 then 1 and each source rank:
// counters[parity * ranks + source] is the hardware counter of the bytes that source delivered with counted writes,
// and targets[(parity * ranks + source) * lanes + lane] is the byte target of receive lane `lane` of that source.
// Once a dispatch has completed on every rank, each lane target of a source equals its counter. Null arrays are
// skipped, so a first call can ask for ranks and lanes only. ncclInvalidUsage when the group has no CFT buffers.
ncclResult_t ncclEpGroup_test_copyLlCftByteState(
    ncclEpGroup_t group, int* ranks, int* lanes, uint64_t* counters, uint64_t* targets);
// Last LL dispatch kernel and transport selected for this group.
void ncclEpGroup_test_getLastLlDispatch(ncclEpGroup_t group, int* algo, bool* cft);
// Row cache device addresses and this handle's identity, for cache invalidation regressions. The cache has one
// copy per LL epoch bank and a dispatch publishes in the copy of its bank: rows and state are those of the copy
// this handle owns, copy 0 when it owns neither. ncclInternalError when both copies name the handle, which a dispatch
// rules out by retiring its handle's entry in the other copy. Waits for the kernels launched so far; not for use
// under capture.
ncclResult_t ncclEpHandle_test_getCftReturnRows(
    ncclEpHandle_t handle, int** rows, void** state, uint64_t* owner);
// Read between collectives after all peers have completed the same LL operation.
ncclResult_t ncclEpGroup_test_copyLlCftEntries(ncclEpGroup_t group, uint64_t* epoch, uint64_t* entries, int ranks);
// Local LL control storage for mixed-protocol retirement regressions; stride is in bytes.
ncclResult_t ncclEpHandle_test_getLlControlBanks(
    ncclEpHandle_t handle, const int** bank0, size_t* stride, int* count);

// 1 when the last LSA-CFT dispatch call of the group launched a kernel with Lamport headers, else 0.
int ncclEpGroup_test_getLastLlCftDispatchLamportHdr(ncclEpGroup_t group);

// Device wait timeout (GPU clock cycles) that later launches of the group use, for fault-injection tests; per process.
ncclResult_t ncclEpGroup_test_setTimeoutCycles(ncclEpGroup_t group, unsigned long long cycles);
unsigned long long ncclEpGroup_test_getTimeoutCycles(ncclEpGroup_t group);

// Lamport combine: this rank's landing segment 0, the distance to segment 1 and the size of one receive slot, so a
// test can inspect what peers have stored. ncclInvalidUsage when the group has no Lamport region yet.
ncclResult_t ncclEpGroup_test_getLamportSegments(
    ncclEpGroup_t group, const void** segment0, size_t* segment_stride, size_t* slot_bytes);

// Actual CFT combine payload row capacity allocated by public group creation;
// zero for a null group or an inactive CFT transport.
uint64_t ncclEpGroup_test_getCftCombineSlotCapacity(ncclEpGroup_t group);

// Return the group budgets of one pass (expert-major for HT); use the handle accessor for flat.
void ncclEpGroup_test_getSmBudgets(
    ncclEpGroup_t group, ncclEpPassDir_t pass_direction, unsigned int* dispatch_num_sms,
    unsigned int* combine_num_sms);

// Return the resolved HT flow for testing AUTO selection and explicit overrides.
ncclEpHtFlow_t ncclEpGroup_test_getHtFlow(ncclEpGroup_t group);

// Effective HT handle budgets of one pass, including the layout-specific default.
void ncclEpHandle_test_getSmBudgets(
    ncclEpHandle_t handle, ncclEpPassDir_t pass_direction, unsigned int* dispatch_num_sms,
    unsigned int* combine_num_sms);
int ncclEpHandle_test_getCombineTokensPerChunk(ncclEpHandle_t handle);
// The signaled combine's done and call words (combine_push_done): the unsplit pair, then a split's head pair.
ncclResult_t ncclEpGroup_test_getCombinePushDone(ncclEpGroup_t group, uint32_t words[4]);
