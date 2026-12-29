/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include "nccl_ep_env.h"

#include <cerrno>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <strings.h>  // strcasecmp

namespace {

// Parse a boolean flag environment variable into var (is_set + value.flag).
// Accepts only "1"/"on"/"true" (=> true) or "0"/"off"/"false" (=> false),
// case-insensitive. Unset/empty leaves it not-set; any other value is warned
// about and also left not-set.
void parse_flag(ncclEpEnvVar& var) {
    const char* v = std::getenv(var.name);
    if (v == nullptr || v[0] == '\0') return;  // unset -> is_set stays false
    if (strcasecmp(v, "1") == 0 || strcasecmp(v, "on") == 0 || strcasecmp(v, "true") == 0) {
        var.is_set = true;
        var.value.flag = true;
    } else if (strcasecmp(v, "0") == 0 || strcasecmp(v, "off") == 0 || strcasecmp(v, "false") == 0) {
        var.is_set = true;
        var.value.flag = false;
    } else {
        var.valid = false;
        std::fprintf(stderr, "[nccl_ep] %s=%s ignored (expected 1/on/true or 0/off/false)\n", var.name, v);
    }
}

// Parse an unsigned-long setting. Strict consumers receive zero for malformed
// input and reject it during range validation; legacy consumers retain strtoul
// semantics. Unset/empty leaves the setting unset in either mode.
void parse_ulong(ncclEpEnvVar& var, bool strict = false) {
    const char* v = std::getenv(var.name);
    if (v == nullptr || v[0] == '\0') return;
    var.is_set = true;
    const char* number = v;
    while (std::isspace(static_cast<unsigned char>(*number))) ++number;
    char* end = nullptr;
    errno = 0;
    const unsigned long parsed = std::strtoul(number, &end, 10);
    const bool valid = *number != '-' && end != number && *end == '\0' && errno != ERANGE;
    var.value.ul = !strict || valid ? parsed : 0;
}

// Parse an unsigned-long setting that has no meaning for a malformed value:
// anything but a decimal integer of at most `max` is warned about (naming
// `expected`) and left unset, so the consumer's default applies. Unset/empty
// leaves the setting unset without a warning.
void parse_ulong_checked(ncclEpEnvVar& var, unsigned long max, const char* expected) {
    const char* v = std::getenv(var.name);
    if (v == nullptr || v[0] == '\0') return;  // unset/empty -> not set
    const char* number = v;
    while (std::isspace(static_cast<unsigned char>(*number))) ++number;
    char* end = nullptr;
    errno = 0;
    const unsigned long parsed = std::strtoul(number, &end, 10);
    if (*number == '-' || end == number || *end != '\0' || errno == ERANGE || parsed > max) {
        var.valid = false;
        std::fprintf(stderr, "[nccl_ep] %s=%s ignored (expected %s)\n", var.name, v, expected);
        return;
    }
    var.is_set = true;
    var.value.ul = parsed;
}

// As parse_ulong_checked, for a setting that takes a few values only.
void parse_ulong_one_of(ncclEpEnvVar& var, std::initializer_list<unsigned long> allowed, const char* expected) {
    parse_ulong_checked(var, ULONG_MAX, expected);
    if (!var.is_set) return;
    for (const unsigned long value : allowed) {
        if (var.value.ul == value) return;
    }
    var.is_set = false;
    var.valid = false;
    std::fprintf(stderr, "[nccl_ep] %s=%s ignored (expected %s)\n", var.name, std::getenv(var.name), expected);
}

// Reject invalid timeout settings instead of turning negative or overflowing
// values into huge unsigned timeout budgets.
void parse_timeout_ms(ncclEpEnvVar& var) {
    parse_ulong_checked(var, ULONG_MAX, "an unsigned long integer");
}

void parse_choice(ncclEpEnvVar& var) {
    const char* v = std::getenv(var.name);
    if (v == nullptr || v[0] == '\0') return;
    for (unsigned long index = 0; var.choices[index] != nullptr; ++index) {
        if (strcasecmp(v, var.choices[index]) == 0) {
            var.is_set = true;
            var.value.ul = index;
            return;
        }
    }
    std::fprintf(stderr, "[nccl_ep] %s=%s ignored (expected", var.name, v);
    for (const char* const* name = var.choices; *name != nullptr; ++name)
        std::fprintf(stderr, "%s%s", name == var.choices ? " " : ", ", *name);
    std::fprintf(stderr, "); using default\n");
}

}  // namespace

void nccl_ep_env_init(ncclEpEnvConfig* cfg) {
    if (cfg == nullptr) return;
    *cfg = ncclEpEnvConfig{};  // reset to defaults (re-binds the names) before reading

    // Boolean flags: is_set means present-and-valid, value.flag holds the bool.
    parse_flag(cfg->verbose);
    parse_flag(cfg->debug);
    parse_flag(cfg->deterministic);
    parse_flag(cfg->ht_em_local_dup);
    parse_flag(cfg->ht_em_nvlink_dup);
    parse_flag(cfg->ht_pull_push);
    parse_flag(cfg->nucs);
    parse_flag(cfg->ht_unfused_sync);
    parse_flag(cfg->ht_combine_peer_gate);
    parse_flag(cfg->ht_ag_scan_mode);
    parse_flag(cfg->ht_count_unfused);
    parse_flag(cfg->ht_pull_push_share_staging);
    parse_flag(cfg->disable_guard);
    parse_flag(cfg->ht_gin_unordered_share_dispatch_combine_signals);
    parse_flag(cfg->ht_gin_unordered_share_signals_across_lsa_teams);
    parse_flag(cfg->ht_gin_unordered_relax_resource_budget);
    parse_flag(cfg->ll_cft);
    parse_flag(cfg->ll_cft_lsa);
    parse_flag(cfg->ll_cft_mixed_sources);
    parse_flag(cfg->ll_cft_count_cta);
    parse_flag(cfg->ll_pdl);
    parse_flag(cfg->ll_cft_stale_fill);
    parse_flag(cfg->ll_cft_lamport_hdr);
    parse_flag(cfg->ll_hier_dispatch);
    parse_flag(cfg->ll_hier_full_gin);

    parse_timeout_ms(cfg->timeout_ms);
    parse_timeout_ms(cfg->ht_combine_peer_gate_timeout_ms);
    // LSA-CFT dispatch tuning: token and CTA counts fit an int.
    parse_ulong_checked(cfg->ll_cft_counted_max_tokens, INT_MAX, "a token count, 0 for off");
    parse_ulong_checked(cfg->ll_cft_tail_fill_ctas, INT_MAX, "a number of CTAs, 0 for off");
    parse_ulong_one_of(cfg->ll_cft_dest_split, {0, 1, 2, 4}, "0 or 1 for off, 2 or 4");
    // 2^20 MiB keeps the bound in bytes far inside 64 bits.
    parse_ulong_checked(cfg->ll_cft_counted_max_mb, 1ul << 20, "a size in MiB up to 1048576, 0 for no bound");
    parse_ulong_checked(cfg->ll_cft_min_ctas, INT_MAX, "a number of CTAs, 0 for off");
    // cft_auto compares it with an int step bound.
    parse_ulong_checked(cfg->combine_cft_ready_threshold, INT_MAX, "a token count");
    parse_choice(cfg->ht_recv_topk_order);
    parse_choice(cfg->dispatch_copy_mode);
    parse_choice(cfg->ht_gin_protocol);
    parse_choice(cfg->dispatch_lsa);
    parse_choice(cfg->ll_flat_placement);
    parse_ulong(cfg->ll_tma_quant_warps, true);
    parse_choice(cfg->combine_lsa);
    parse_choice(cfg->ht_combine_push_store);

    // Numeric (ulong) vars: is_set means present, value.ul holds the raw integer
    // (no range checks here — consumers in nccl_ep.cc validate per their needs).
    parse_ulong(cfg->comm_num_sms);
    parse_ulong(cfg->dispatch_num_sms);
    parse_ulong(cfg->combine_num_sms);
    parse_ulong(cfg->dispatch_bwd_num_sms);
    parse_ulong(cfg->combine_bwd_num_sms);
    parse_ulong(cfg->shuffle_sms);
    parse_ulong(cfg->preprocess_num_sms);
    parse_ulong(cfg->tokens_per_chunk);
    parse_ulong(cfg->dispatch_tokens_per_chunk);
    parse_ulong(cfg->unordered_dispatch_tokens_per_batch);
    parse_ulong(cfg->unordered_combine_tokens_per_batch);
    parse_ulong(cfg->dispatch_num_stages);
    parse_ulong(cfg->dispatch_num_pipelines);
    parse_ulong(cfg->combine_num_stages_g2s);
    parse_ulong(cfg->combine_num_stages_s2g);
    parse_ulong(cfg->combine_num_pipelines);
    parse_ulong(cfg->ll_cft_debug_min_driver);
    parse_ulong(cfg->combine_lsa_threshold);
    parse_ulong(cfg->ht_combine_dynamic_claim_min_tokens);
    parse_ulong(cfg->ht_dispatch_dynamic_claim_min_tokens);
    parse_ulong(cfg->ht_combine_push_last_chunk_sms, true);
    parse_ulong(cfg->ht_combine_reduce_last_chunk_sms, true);
    parse_ulong(cfg->combine_lamport_cta_warps);
    parse_ulong(cfg->combine_lamport_ctas_per_sm);
}

void nccl_ep_env_print(const ncclEpEnvConfig& cfg) {
    // Every variable, so the user can see exactly what was provided. Adding a
    // field to ncclEpEnvConfig only requires adding it to this list.
    const ncclEpEnvVar* vars[] = {
        &cfg.verbose,
        &cfg.debug,
        &cfg.deterministic,
        &cfg.ht_em_local_dup,
        &cfg.ht_em_nvlink_dup,
        &cfg.ht_pull_push,
        &cfg.nucs,
        &cfg.ht_unfused_sync,
        &cfg.ht_combine_peer_gate,
        &cfg.ht_combine_peer_gate_timeout_ms,
        &cfg.ht_ag_scan_mode,
        &cfg.ht_count_unfused,
        &cfg.ht_recv_topk_order,
        &cfg.dispatch_copy_mode,
        &cfg.ht_gin_protocol,
        &cfg.ht_gin_unordered_share_dispatch_combine_signals,
        &cfg.ht_gin_unordered_share_signals_across_lsa_teams,
        &cfg.ht_gin_unordered_relax_resource_budget,
        &cfg.ht_pull_push_share_staging,
        &cfg.disable_guard,
        &cfg.ll_cft,
        &cfg.ll_cft_lsa,
        &cfg.ll_cft_counted_max_tokens,
        &cfg.ll_cft_mixed_sources,
        &cfg.ll_cft_tail_fill_ctas,
        &cfg.ll_cft_count_cta,
        &cfg.ll_cft_stale_fill,
        &cfg.ll_cft_lamport_hdr,
        &cfg.ll_cft_dest_split,
        &cfg.ll_cft_counted_max_mb,
        &cfg.ll_cft_min_ctas,
        &cfg.ll_pdl,
        &cfg.ll_hier_dispatch,
        &cfg.ll_hier_full_gin,
        &cfg.timeout_ms,
        &cfg.comm_num_sms,
        &cfg.dispatch_num_sms,
        &cfg.combine_num_sms,
        &cfg.dispatch_bwd_num_sms,
        &cfg.combine_bwd_num_sms,
        &cfg.shuffle_sms,
        &cfg.preprocess_num_sms,
        &cfg.tokens_per_chunk,
        &cfg.dispatch_tokens_per_chunk,
        &cfg.unordered_dispatch_tokens_per_batch,
        &cfg.unordered_combine_tokens_per_batch,
        &cfg.dispatch_num_stages,
        &cfg.dispatch_num_pipelines,
        &cfg.combine_num_stages_g2s,
        &cfg.combine_num_stages_s2g,
        &cfg.combine_num_pipelines,
        &cfg.ll_cft_debug_min_driver,
        &cfg.dispatch_lsa,
        &cfg.ll_flat_placement,
        &cfg.ll_tma_quant_warps,
        &cfg.combine_lsa,
        &cfg.combine_lsa_threshold,
        &cfg.combine_cft_ready_threshold,
        &cfg.ht_combine_dynamic_claim_min_tokens,
        &cfg.ht_dispatch_dynamic_claim_min_tokens,
        &cfg.ht_combine_push_last_chunk_sms,
        &cfg.ht_combine_reduce_last_chunk_sms,
        &cfg.ht_combine_push_store,
        &cfg.combine_lamport_cta_warps,
        &cfg.combine_lamport_ctas_per_sm,
    };

    std::fprintf(stderr, "[nccl_ep][env] NCCL EP environment configuration:\n");
    for (const ncclEpEnvVar* v : vars) {
        if (!v->is_set) {
            std::fprintf(stderr, "[nccl_ep][env]   %-28s = unset\n", v->name);
            continue;
        }
        switch (v->type) {
        case ncclEpEnvType::flag:
            std::fprintf(stderr, "[nccl_ep][env]   %-28s = %s\n", v->name, v->value.flag ? "enabled" : "disabled");
            break;
        case ncclEpEnvType::ulong:
            std::fprintf(stderr, "[nccl_ep][env]   %-28s = %lu\n", v->name, v->value.ul);
            break;
        case ncclEpEnvType::choice:
            std::fprintf(stderr, "[nccl_ep][env]   %-28s = %s\n", v->name, v->choices[v->value.ul]);
            break;
        }
    }
}
