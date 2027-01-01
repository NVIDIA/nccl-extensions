/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#ifndef NCCL_EP_ENV_H_
#define NCCL_EP_ENV_H_

// ============================================================================
// Per-group NCCL EP environment configuration.
//
// All std::getenv() parsing for the NCCL EP runtime lives in nccl_ep_env.cc.
// Each knob is a ncclEpEnvVar that carries its own environment-variable name,
// so callers never hardcode the name: they read <field>.set / <field>.value and
// (for diagnostics) <field>.name. A configuration struct is populated once per
// EP group by nccl_ep_env_init() at group creation; handles then read their
// group's copy (handle->group->env) directly.
//
// nccl_ep_env_print() dumps every variable (name + provided value, or "unset")
// when NCCL_EP_ENV_VERBOSE is truthy, so the user can inspect exactly what was
// provided. The struct only reads and types the environment — range checking,
// defaulting, and clamping are the caller's responsibility.
// ============================================================================

// The kind of value an environment variable carries; selects which union
// member of ncclEpEnvVar::value is active and how it is dumped.
enum class ncclEpEnvType {
    flag,   // boolean toggle stored in value.flag
    ulong,  // unsigned long integer stored in value.ul
    choice, // index into the variable's choices stored in value.ul
};

// A single environment variable bound to its name and type (both set at
// construction). `is_set` indicates that the parser supplied a value. Most
// invalid settings are warned about and left unset; numeric knobs may preserve
// an invalid value for the consumer to reject. `value` holds the parsed result
// in the union member selected by `type`; callers must
// check `is_set` before reading it. The union lets more representations
// (double, string, ...) be added later without churn.
struct ncclEpEnvVar {
    const char* name;
    ncclEpEnvType type;
    const char* const* choices = nullptr; // Null-terminated names for choice variables.
    bool is_set = false;
    bool valid = true;
    union {
        unsigned long ul = 0;
        bool flag;
    } value;
};

struct ncclEpEnvConfig {
    int rank = 0;
    ncclEpEnvVar verbose{"NCCL_EP_ENV_VERBOSE", ncclEpEnvType::flag};
    ncclEpEnvVar debug{"NCCL_EP_DEBUG", ncclEpEnvType::flag};
    // Outputs that depend on scheduling are deterministic. Off (unset) by default, letting the library pick a
    // faster order where one exists. See nccl_ep_env_deterministic.
    ncclEpEnvVar deterministic{"NCCL_EP_DETERMINISTIC", ncclEpEnvType::flag};
    ncclEpEnvVar ht_em_local_dup{"NCCL_EP_HT_EM_LOCAL_DUP", ncclEpEnvType::flag};
    ncclEpEnvVar ht_em_nvlink_dup{"NCCL_EP_HT_EM_NVLINK_DUP", ncclEpEnvType::flag};
    ncclEpEnvVar ht_pull_push{"NCCL_EP_HT_PULL_PUSH", ncclEpEnvType::flag};
    ncclEpEnvVar nucs{"NCCL_EP_ENABLE_NUCS", ncclEpEnvType::flag};
    // Launch the intra-LSA head and tail sync as separate kernels instead of
    // fusing them into the dispatch/combine kernels. Pull-push only.
    ncclEpEnvVar ht_unfused_sync{"NCCL_EP_HT_UNFUSED_SYNC", ncclEpEnvType::flag};
    // Pull-push + unfused sync: replace the push-combine head barrier with per-peer
    // staging-free flags published after each combine reduce (default off).
    ncclEpEnvVar ht_combine_peer_gate{"NCCL_EP_HT_COMBINE_PEER_GATE", ncclEpEnvType::flag};
    // Peer gate: trap after waiting this many ms for one peer (globaltimer). Unset or 0 waits without
    // limit, like the head barrier the gate replaces.
    ncclEpEnvVar ht_combine_peer_gate_timeout_ms{"NCCL_EP_HT_COMBINE_PEER_GATE_TIMEOUT_MS", ncclEpEnvType::ulong};
    // Pull-push combine_push claims rows dynamically only when the handle's tokens per rank >= this
    // value; smaller batches use static per-warp ranges. 0 always claims. Unset defaults to 512 at
    // the read site (nccl_ep.cc), not here.
    ncclEpEnvVar ht_combine_dynamic_claim_min_tokens{
        "NCCL_EP_HT_COMBINE_DYNAMIC_CLAIM_MIN_TOKENS", ncclEpEnvType::ulong};
    // Pull-push dispatch claims MAP chunks dynamically only when the handle's tokens per rank >= this
    // value; smaller batches use the static chunk assignment. 0 always claims. Unset defaults to
    // 2048 at the read site (nccl_ep.cc), not here.
    ncclEpEnvVar ht_dispatch_dynamic_claim_min_tokens{
        "NCCL_EP_HT_DISPATCH_DYNAMIC_CLAIM_MIN_TOKENS", ncclEpEnvType::ulong};
    // SMs of the push and of the reduce of the last chunk in a split signaled combine. The push one turns the split
    // on; unset, the combine does not split. The reduce one, unset: the SMs of the other chunks' reduce.
    ncclEpEnvVar ht_combine_push_last_chunk_sms{"NCCL_EP_HT_COMBINE_PUSH_LAST_CHUNK_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar ht_combine_reduce_last_chunk_sms{"NCCL_EP_HT_COMBINE_REDUCE_LAST_CHUNK_SMS", ncclEpEnvType::ulong};
    // How the expert-major push combine stores a row of several chunks (nccl_ep::CombinePushStore): "AUTO" (unset)
    // lets the library choose, "TMA" keeps the buffered TMA store, "DIRECT" stores each chunk without the buffer. A
    // launch where an explicit mode does not apply uses the TMA store; see combine_push_direct_store.
    static constexpr const char* ht_combine_push_stores[] = {"AUTO", "TMA", "DIRECT", nullptr};
    ncclEpEnvVar ht_combine_push_store{"NCCL_EP_HT_COMBINE_PUSH_STORE", ncclEpEnvType::choice, ht_combine_push_stores};
    // Count exchange is the default HT path for EM local-permute and Flat handles; set to fall
    // back to the routing-map AllGather + scan path instead. Honored only under
    // meta_exchange_policy AUTO; see
    // meta_exchange_force_scan.
    ncclEpEnvVar ht_ag_scan_mode{"NCCL_EP_HT_AG_SCAN_MODE", ncclEpEnvType::flag};
    // Count mode fuses the recv layout into dispatch by default; set to force the unfused
    // AllGather + compute_layout_info path (used to compare fused vs. unfused performance).
    // Applies to EM local-permute and Flat handles alike. Honored only under
    // meta_exchange_policy AUTO; see meta_exchange_force_unfused.
    ncclEpEnvVar ht_count_unfused{"NCCL_EP_HT_COUNT_UNFUSED", ncclEpEnvType::flag};
    // Compact receive-row order: source-compact (default) keeps source top-k order
    // without gaps; expert-ascend sorts by ascending expert ID, also without gaps.
    static constexpr const char* ht_recv_topk_orders[] = {"source-compact", "expert-ascend", nullptr};
    ncclEpEnvVar ht_recv_topk_order{"NCCL_EP_HT_RECV_TOPK_ORDER", ncclEpEnvType::choice, ht_recv_topk_orders};
    static constexpr const char* dispatch_copy_modes[] = {"CE", "SIMT", "TMA", nullptr};
    ncclEpEnvVar dispatch_copy_mode{"NCCL_EP_DISPATCH_COPY_MODE", ncclEpEnvType::choice, dispatch_copy_modes};
    // Selects the HT EP kernel type by the GIN network protocol: ORDERED or
    // UNORDERED. Default is ORDERED.
    static constexpr const char* ht_gin_protocols[] = {"ORDERED", "UNORDERED", nullptr};
    ncclEpEnvVar ht_gin_protocol{"NCCL_EP_HT_GIN_PROTOCOL", ncclEpEnvType::choice, ht_gin_protocols};
    // UNORDERED kernel: dispatch and combine share one GIN data-signal id pool, one cross-round rail guard
    // and one round counter. On unless set to 0; off when the guard is disabled (NCCL_EP_DISABLE_GUARD),
    // since the shared guard is what keeps one phase off the other's ids.
    // Requires that dispatch and combine of one group never run at the same time.
    ncclEpEnvVar ht_gin_unordered_share_dispatch_combine_signals{
        "NCCL_EP_HT_GIN_UNORDERED_SHARE_DISPATCH_COMBINE_SIGNALS", ncclEpEnvType::flag};
    // UNORDERED kernel: the puts of one batch from every sending LSA team add to one GIN signal id, so the
    // ids a rank reserves do not grow with the number of LSA teams. It costs performance: the receiver starts
    // a batch only once the last team's put for it lands. Off unless set to 1. Off when the guard is
    // disabled (NCCL_EP_DISABLE_GUARD): the guard keeps a peer's puts for the next round off an id this rank
    // is counting for the current round.
    ncclEpEnvVar ht_gin_unordered_share_signals_across_lsa_teams{
        "NCCL_EP_HT_GIN_UNORDERED_SHARE_SIGNALS_ACROSS_LSA_TEAMS", ncclEpEnvType::flag};
    // UNORDERED kernel: when set to 1, the unset NCCL_EP_UNORDERED_{DISPATCH,COMBINE}_TOKENS_PER_BATCH keep their
    // defaults on multi-node instead of being raised to fit kHtUnorderedGinResourceBudget. For GIN backends whose
    // contexts fit the defaults. Off unless set to 1.
    ncclEpEnvVar ht_gin_unordered_relax_resource_budget{
        "NCCL_EP_HT_GIN_UNORDERED_RELAX_RESOURCE_BUDGET", ncclEpEnvType::flag};
    // Pull-push only: overlay dispatch staging onto combine staging in the intra-LSA buffer.
    ncclEpEnvVar ht_pull_push_share_staging{"NCCL_EP_HT_PULL_PUSH_SHARE_STAGING", ncclEpEnvType::flag};
    ncclEpEnvVar disable_guard{"NCCL_EP_DISABLE_GUARD", ncclEpEnvType::flag};
    ncclEpEnvVar timeout_ms{"NCCL_EP_TIMEOUT_MS", ncclEpEnvType::ulong};
    ncclEpEnvVar comm_num_sms{"NCCL_EP_COMM_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar dispatch_num_sms{"NCCL_EP_DISPATCH_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar combine_num_sms{"NCCL_EP_COMBINE_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar dispatch_bwd_num_sms{"NCCL_EP_DISPATCH_BWD_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar combine_bwd_num_sms{"NCCL_EP_COMBINE_BWD_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar shuffle_sms{"NCCL_EP_SHUFFLE_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar preprocess_num_sms{"NCCL_EP_PREPROCESS_NUM_SMS", ncclEpEnvType::ulong};
    ncclEpEnvVar tokens_per_chunk{"NCCL_EP_TOKENS_PER_CHUNK", ncclEpEnvType::ulong};
    ncclEpEnvVar dispatch_tokens_per_chunk{"NCCL_EP_DISPATCH_TOKENS_PER_CHUNK", ncclEpEnvType::ulong};
    ncclEpEnvVar unordered_dispatch_tokens_per_batch{"NCCL_EP_UNORDERED_DISPATCH_TOKENS_PER_BATCH", ncclEpEnvType::ulong};
    ncclEpEnvVar unordered_combine_tokens_per_batch{"NCCL_EP_UNORDERED_COMBINE_TOKENS_PER_BATCH", ncclEpEnvType::ulong};
    ncclEpEnvVar dispatch_num_stages{"NCCL_EP_DISPATCH_NUM_STAGES", ncclEpEnvType::ulong};
    ncclEpEnvVar dispatch_num_pipelines{"NCCL_EP_DISPATCH_NUM_PIPELINES", ncclEpEnvType::ulong};
    ncclEpEnvVar combine_num_stages_g2s{"NCCL_EP_COMBINE_NUM_STAGES_G2S", ncclEpEnvType::ulong};
    ncclEpEnvVar combine_num_stages_s2g{"NCCL_EP_COMBINE_NUM_STAGES_S2G", ncclEpEnvType::ulong};
    ncclEpEnvVar combine_num_pipelines{"NCCL_EP_COMBINE_NUM_PIPELINES", ncclEpEnvType::ulong};
    // Opt-in counted fabric transport for LL dispatch payloads within one
    // NVLink domain. Requires Blackwell+, CUDA 13.3+ (build, runtime and JIT),
    // driver 610.43.02+ (API 13030), fabric endpoints and Fabric Manager.
    // All ranks must agree; any platform/setup failure rejects the group
    // collectively with ncclInvalidUsage. Unset to use the store path.
    ncclEpEnvVar ll_cft{"NCCL_EP_LL_CFT", ncclEpEnvType::flag};
    // Debug-only driver API floor override for testing platform rejection.
    ncclEpEnvVar ll_cft_debug_min_driver{"NCCL_EP_LL_CFT_DEBUG_MIN_DRIVER", ncclEpEnvType::ulong};
    // LSA-CFT dispatch tuning, only read with NCCL_EP_LL_CFT. A malformed or out-of-range value is warned about
    // and left unset, so the default applies; 0 switches the feature off in each of them. The defaults are
    // resolved at the read site (resolve_ll_cft_dispatch_settings in nccl_ep.cc). All ranks must use the same
    // values; group creation rejects a difference in LSA (and in NCCL_EP_DISPATCH_LSA=universal, which has the
    // same effect), COUNTED_MAX_TOKENS, COUNTED_MAX_MB or LAMPORT_HDR.
    // See docs/plc/ll-cft-compact-dispatch.
    //   LSA:                0 forces the general CFT dispatch kernel with staged output and, unless
    //                       NCCL_EP_COMBINE_LSA selects a CFT combine, the general combine; CFT zero-copy
    //                       needs the LSA-CFT kernel. Unset: on.
    //   COUNTED_MAX_TOKENS: largest per-rank token count that uses the compact counted kernel. 0: never.
    //                       Unset: 64.
    //   MIXED_SOURCES:      1 lets ranks on both sides of COUNTED_MAX_TOKENS share a dispatch: both kernels are
    //                       built to receive from either form. 0: every rank of a dispatch has to be on the
    //                       same side, and a source of the other form ends the dispatch with an error.
    //                       Unset: 1, unless the capacity of the group keeps every rank on the compact kernel.
    //                       Not used by a dispatch with Lamport headers.
    //   TAIL_FILL_CTAS:     diagnostic. Fill-only CTAs of a compact launch. 0: none, n: n (at most 64 are
    //                       launched). Unset: from the unused output rows. Not used by a dispatch with Lamport
    //                       headers.
    //   COUNT_CTA:          diagnostic. 0: no count CTA, the token CTAs elect the publisher. Unset: on.
    //   STALE_FILL:         0 leaves unused compact Device API expert IDs unspecified. Unset: fill with -1.
    //   DEST_SPLIT:         diagnostic. Token CTAs per token. 0 or 1: one, 2 or 4: at most that many.
    //                       Unset: automatic (up to 4).
    //   COUNTED_MAX_MB:     send-volume bound of the compact counted kernel in MiB (at most 1048576). 0: no
    //                       bound. Unset: 1 MiB per rank, 16 MiB up to 16 ranks.
    //   MIN_CTAS:           floor of CTAs that receive in a compact launch with the count CTA: receive-only
    //                       CTAs are added up to it (at most the rank count and an explicitly set dispatch SM
    //                       budget). Unset or 0: none. Not used by a dispatch with Lamport headers.
    //   LAMPORT_HDR:        Experimental. With 1, a zero-copy dispatch of a handle updated with max_num_tokens within
    //                       COUNTED_MAX_TOKENS runs the compact counted kernel on every rank, sized for that
    //                       bound, and receives each row's header by Lamport sentinel (the host poisons the
    //                       header words at group creation, the receivers poll and re-arm them, expert ids travel
    //                       as id + 1) in dedicated receive CTAs, without receive-only and fill-only CTAs. Only
    //                       while that grid has at most one block per SM of the device; see
    //                       ll_lsa_cft_lamport_off_reason in device/ll_ep_adapter.cuh for what else it needs.
    //                       Unset or 0 disables Lamport headers for both host and compact Device API dispatch.
    ncclEpEnvVar ll_cft_lsa{"NCCL_EP_LL_CFT_LSA", ncclEpEnvType::flag};
    ncclEpEnvVar ll_cft_counted_max_tokens{"NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", ncclEpEnvType::ulong};
    ncclEpEnvVar ll_cft_mixed_sources{"NCCL_EP_LL_CFT_MIXED_SOURCES", ncclEpEnvType::flag};
    ncclEpEnvVar ll_cft_tail_fill_ctas{"NCCL_EP_LL_CFT_TAIL_FILL_CTAS", ncclEpEnvType::ulong};
    ncclEpEnvVar ll_cft_count_cta{"NCCL_EP_LL_CFT_COUNT_CTA", ncclEpEnvType::flag};
    ncclEpEnvVar ll_cft_stale_fill{"NCCL_EP_LL_CFT_STALE_FILL", ncclEpEnvType::flag};
    ncclEpEnvVar ll_cft_lamport_hdr{"NCCL_EP_LL_CFT_LAMPORT_HDR", ncclEpEnvType::flag};
    ncclEpEnvVar ll_cft_dest_split{"NCCL_EP_LL_CFT_DEST_SPLIT", ncclEpEnvType::ulong};
    ncclEpEnvVar ll_cft_counted_max_mb{"NCCL_EP_LL_CFT_COUNTED_MAX_MB", ncclEpEnvType::ulong};
    ncclEpEnvVar ll_cft_min_ctas{"NCCL_EP_LL_CFT_MIN_CTAS", ncclEpEnvType::ulong};
    // Programmatic dependent launch of the LSA-CFT dispatch kernels and the Lamport combine kernel: each waits for
    // the kernel before it on the stream before it touches any buffer, and lets the next launch in. Unset: off.
    ncclEpEnvVar ll_pdl{"NCCL_EP_LL_PDL", ncclEpEnvType::flag};
    // Unset: model-based AUTO. 0: baseline. 1: force Hierarchical (Direct/relay protocol).
    ncclEpEnvVar ll_hier_dispatch{"NCCL_EP_LL_HIER_DISPATCH", ncclEpEnvType::flag};
    ncclEpEnvVar ll_hier_full_gin{"NCCL_EP_LL_HIER_FULL_GIN", ncclEpEnvType::flag};
    // Selects which LL dispatch kernel family an otherwise LSA-eligible call uses: "simt" =
    // dispatch_kernel_impl_2sided_lsa_simt, "tma" (default when unset) = dispatch_kernel_impl_2sided_lsa_tma
    // (or the "simt" kernel when one token row and its wire header do not fit the shared memory of a block),
    // "universal" = the general dispatch_kernel_impl in ll_ep.cuh regardless of LSA eligibility. The LSA kernels
    // are LSA-only and come with limits, and forcing one only takes effect where it can run: the call must be
    // rank-major or expert-major, in an NVLink-only group, without an attention-FFN split, with a quantization
    // recipe of NONE, FWD or DS_FP8E3M4, and a hidden size that is a multiple of the warp tile (with CFT:
    // rank-major, recipe NONE or FWD and NCCL_EP_LL_CFT_LSA enabled). Any other call uses the general kernel,
    // without an error. See NcclEpDispatchLsaMode's doc comment in device/ll_ep_adapter.cuh.
    // Every rank must use the same value: for expert-major it selects the dispatch wire header. A mismatch is
    // not detected.
    static constexpr const char* dispatch_lsa_modes[] = {"simt", "tma", "universal", nullptr};
    ncclEpEnvVar dispatch_lsa{"NCCL_EP_DISPATCH_LSA", ncclEpEnvType::choice, dispatch_lsa_modes};
    // How an LL dispatch with NCCL_EP_LAYOUT_FLAT finds the block of each source rank in the output: "prefix"
    // sums the counts of the preceding sources, so the blocks are in rank order (on the LSA-CFT kernel behind
    // the rank's own block, which is first); "atomic" reserves each block
    // with an atomic add as the source's count arrives, so they are in arrival order. Unset: "atomic" on the
    // general kernel, "prefix" on the LSA kernels (store, TMA, LSA-CFT). A group with a rank mask uses "prefix"
    // on the LSA store and TMA kernels. NCCL_EP_DETERMINISTIC selects "prefix" on every kernel and overrides
    // "atomic" with a warning: the block order is then reproducible; the rows inside a block keep their arrival
    // order. Not read for a compact rank-major handle, which is always in rank order. See LlFlatPlacement in
    // device/ll_ep_adapter.cuh.
    static constexpr const char* ll_flat_placements[] = {"prefix", "atomic", nullptr};
    ncclEpEnvVar ll_flat_placement{"NCCL_EP_LL_FLAT_PLACEMENT", ncclEpEnvType::choice, ll_flat_placements};
    // Quantization workers in addition to the TMA/control warp, LL DSFP8 on the TMA kernel only.
    // Default is two workers. Invalid settings are rejected when launching
    // DSFP8 TMA dispatch rather than silently restoring the default.
    ncclEpEnvVar ll_tma_quant_warps{"NCCL_EP_LL_TMA_QUANT_WARPS", ncclEpEnvType::ulong};
    // Selects the LL combine protocol. Every kernel but "universal" is LSA-only and comes with limits, and
    // forcing one only takes effect where it can run: a call that is not LSA-eligible uses the general kDefault
    // kernel, without an error (NCCL_EP_DEBUG prints a line once). LSA-eligible means a rank-major or
    // expert-major handle, an NVLink-only group, unquantized tokens (no recipe, no LogFMT), no attention-FFN
    // split, a hidden size that is a multiple of the receive tile, and a dispatch other than the general CFT kernel
    // (which every expert-major CFT dispatch runs; the pairing is kept for selection stability).
    //   "2sided":    combine_kernel_impl_2sided_lsa for LSA-eligible calls.
    //   "1sided":    combine_kernel_impl_1sided_lsa, rank-major only; in addition BF16 tokens, STORE
    //                transport (no CFT), a zero-copy group with a windowed input, and a dispatch that did not
    //                disqualify it. An LSA-eligible rank-major call that cannot meet these fails with
    //                ncclInvalidArgument; an expert-major call uses the general kernel.
    //   "lamport":   opt-in barrier-free receive, see docs/plc/401-ll-combine-lamport, for LSA-eligible
    //                calls; it also makes handle creation collective, for either layout.
    //   "universal": the general kernel regardless of LSA eligibility, mirroring dispatch_lsa's "universal".
    //   "cft_counted":    experimental CFT rank-major combine with counted payload arrival.
    //   "cft_rank_ready": experimental CFT rank-major combine with rank-ready publication.
    //   "cft_auto":       experimental; runs cft_counted when the call's step bound (max_num_tokens of the
    //                     current handle update, or the group capacity with NCCL_EP_AUTO) is at most
    //                     NCCL_EP_COMBINE_LSA_CFT_READY_THRESH, and cft_rank_ready above it.
    //                All CFT choices require NCCL_EP_LL_CFT=1; only they reserve the combine inbox
    //                and enable a CFT combine kernel. The earlier value "cft" is now "cft_counted";
    //                "cft" is ignored with a warning, like any unknown value.
    // The setting (unset included) must be the same on every rank: it selects the combine wire protocol, so
    // ncclEpCreateGroup rejects a mismatch.
    // UNSET (default) is "auto" -- the pick is made by dispatch (not combine), on-device, from whether any
    // active peer's published count exceeds combine_lsa_threshold below, and consumed as-is by combine at
    // kernel entry. Expert-major has no 1-sided kernel: unset is the 2-sided kernel for it. See combine_lsa handling in nccl_ep.cc and LlCombineKernel in jit/ll_combine_jit.cuh.
    static constexpr const char* combine_lsa_modes[] = {
        "2sided", "1sided", "universal", "lamport", "cft_counted", "cft_rank_ready", "cft_auto", nullptr};
    ncclEpEnvVar combine_lsa{"NCCL_EP_COMBINE_LSA", ncclEpEnvType::choice, combine_lsa_modes};
    // Threshold above which combine_lsa's auto mode picks 1-sided over 2-sided -- read and applied
    // by dispatch (dispatch_kernel_args_t::combineLsaThreshold), not combine. Unset defaults to 512
    // at the read site (nccl_ep.cc), not here.
    ncclEpEnvVar combine_lsa_threshold{"NCCL_EP_COMBINE_LSA_1SIDED_THRESH", ncclEpEnvType::ulong};
    // cft_auto only: the step bound above which cft_auto picks rank-ready over counted arrival. It selects the
    // combine wire protocol, so ncclEpCreateGroup rejects a mismatch. Unset defaults to 256 at the read site
    // (nccl_ep.cc), not here. Other policies ignore it, and LL group creation warns once per process that they do.
    ncclEpEnvVar combine_cft_ready_threshold{"NCCL_EP_COMBINE_LSA_CFT_READY_THRESH", ncclEpEnvType::ulong};
    // Lamport combine only, launch shape tuning (see lamport_combine_shape in device/ll_ep_adapter.cuh). The grid is
    // sized from the combine SM budget, the ranks and the batch, not from the experts.
    //   CTA_WARPS:   warps per CTA, 1 to 32. 0: one 32-warp CTA per SM. Unset: picked from the batch.
    //   CTAS_PER_SM: cap on the resident CTAs per SM. Unset or 0: the built-in cap.
    ncclEpEnvVar combine_lamport_cta_warps{"NCCL_EP_COMBINE_LAMPORT_CTA_WARPS", ncclEpEnvType::ulong};
    ncclEpEnvVar combine_lamport_ctas_per_sm{"NCCL_EP_COMBINE_LAMPORT_CTAS_PER_SM", ncclEpEnvType::ulong};
};

// True iff a flag variable was explicitly set to an "on" value (1/on/true).
// Unset, invalid, or explicitly-off all yield false.
inline bool nccl_ep_env_flag_on(const ncclEpEnvVar& var) {
    return var.is_set && var.value.flag;
}

// True unless a flag variable was explicitly set to an "off" value (0/off/false): for flags that default to on.
// Unset and invalid both yield true.
inline bool nccl_ep_env_flag_not_off(const ncclEpEnvVar& var) {
    return !var.is_set || var.value.flag;
}

// True iff NCCL_EP_DETERMINISTIC was explicitly set to an "on" value (1/on/true).
inline bool nccl_ep_env_deterministic(const ncclEpEnvConfig& cfg) {
    return nccl_ep_env_flag_on(cfg.deterministic);
}

// Verbose diagnostics was requested by the user
inline bool nccl_ep_env_verbose(const ncclEpEnvConfig& cfg) {
    return nccl_ep_env_flag_on(cfg.verbose) && cfg.rank == 0;
}

// Stamp this process's rank into *cfg.
inline void nccl_ep_env_set_rank(ncclEpEnvConfig* cfg, int rank) {
    if (cfg != nullptr) cfg->rank = rank;
}

// Read every NCCL EP environment variable into *cfg (resetting it first).
// Called once per group at creation time. No printing happens here.
void nccl_ep_env_init(ncclEpEnvConfig* cfg);

// Dump every environment variable (name + provided value, or "unset") to
// stderr. Always prints — the caller decides when (e.g. gated on verbose at
// group init, or unconditionally when reporting a misconfiguration).
void nccl_ep_env_print(const ncclEpEnvConfig& cfg);

#endif  // NCCL_EP_ENV_H_
