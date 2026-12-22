#!/usr/bin/env bash
# Run ncclEp unit tests across multiple GPUs.
#
# Spawns one bash process per rank in the background. Each test binary picks
# the GPU via cudaSetDevice(rank % device_count). NCCL bootstrap uses a
# shared UID file: rank 0 writes, all other ranks poll for it (implemented
# in test_common.h::exchange_uid). No MPI runtime required.
#
# Usage:
#   NCCL_HOME=/path/to/nccl/build NCCL_EP_BUILDDIR=/path/to/build bash run_tests.sh [num_gpus]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
NCCL_HOME="${NCCL_HOME:-${REPO_ROOT}/third_party/nccl/build}"
NCCL_EP_BUILDDIR="${NCCL_EP_BUILDDIR:-${REPO_ROOT}/build}"

export LD_LIBRARY_PATH="${NCCL_EP_BUILDDIR}/lib:${NCCL_HOME}/lib:${LD_LIBRARY_PATH:-}"

GTEST_ARGS=()
[[ -n "${GTEST_FILTER:-}" ]] && GTEST_ARGS=(--gtest_filter="${GTEST_FILTER}")
TEST_SUITE="${TEST_SUITE:-}"
OVERALL_FAIL=0
HT_EM_RERUN=0

# Keep the baseline and duplication reruns on push-pull. Explicit pull reruns
# also cover legacy fixtures that leave the group top-k unspecified; targeted
# AUTO tests independently clear this override and declare their top-k.
export NCCL_EP_HT_PULL_PUSH=0

# Dispatch policy and benchmark capacity arithmetic need no GPU ranks.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ll_dispatch_policy" ]]; then
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_ll_dispatch_policy" || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_ll_dispatch_policy" ]]; then
    exit "${OVERALL_FAIL}"
fi

if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ep_bench_recv_budget" ]]; then
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_ep_bench_recv_budget" || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_ep_bench_recv_budget" ]]; then
    exit "${OVERALL_FAIL}"
fi

# Chunk and SM selection are header-only host policies.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_chunk_config" ]]; then
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_ht_chunk_config" ${GTEST_ARGS[@]+"${GTEST_ARGS[@]}"} || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_ht_chunk_config" ]]; then
    exit "${OVERALL_FAIL}"
fi

# Push-combine variant selection is a header-only host policy.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_combine_push_pv" ]]; then
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_ht_combine_push_pv" ${GTEST_ARGS[@]+"${GTEST_ARGS[@]}"} || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_ht_combine_push_pv" ]]; then
    exit "${OVERALL_FAIL}"
fi

# The chunk -> channel -> GIN context mapping is host-checkable and needs no GPU ranks.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_gin_signal_layout" ]]; then
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_ht_gin_signal_layout" ${GTEST_ARGS[@]+"${GTEST_ARGS[@]}"} || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_ht_gin_signal_layout" ]]; then
    exit "${OVERALL_FAIL}"
fi

# The unordered GIN resource budget and the tokens per batch that fit it are host-checkable.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_gin_resource_budget" ]]; then
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_ht_gin_resource_budget" ${GTEST_ARGS[@]+"${GTEST_ARGS[@]}"} || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_ht_gin_resource_budget" ]]; then
    exit "${OVERALL_FAIL}"
fi

# Driver compatibility checks use mocked CUDA queries and need no GPU ranks.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_cft_driver_api" ]]; then
    if ! CFT_UNDEFINED_SYMBOLS=$(nm -D --undefined-only "${NCCL_EP_BUILDDIR}/lib/libnccl_ep.so"); then
        echo "ERROR: could not inspect libnccl_ep.so driver imports"
        OVERALL_FAIL=1
    elif grep -q '[[:space:]]cuLogicalEndpoint' <<<"${CFT_UNDEFINED_SYMBOLS}"; then
        echo "ERROR: logical endpoint APIs must be loaded optionally, not imported by libnccl_ep.so"
        grep '[[:space:]]cuLogicalEndpoint' <<<"${CFT_UNDEFINED_SYMBOLS}"
        OVERALL_FAIL=1
    fi
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_cft_driver_api" "${GTEST_ARGS[@]}" || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_cft_driver_api" ]]; then
    exit "${OVERALL_FAIL}"
fi

# Host-pass compile of the generated HT JIT sources; needs nvcc, no GPU ranks.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_jit_compile" ]]; then
    "${NCCL_EP_BUILDDIR}/test/nccl_ep/test_ht_jit_compile" "${GTEST_ARGS[@]}" || OVERALL_FAIL=1
fi
if [[ "${TEST_SUITE}" == "test_ht_jit_compile" ]]; then
    exit "${OVERALL_FAIL}"
fi

NUM_GPUS="${1:-$(nvidia-smi -L 2>/dev/null | wc -l)}"

run_suite() {
    local BINARY="$1"
    local SUITE_NAME="$2"
    local MIN_GPUS="${3:-4}"
    local FILTER="${4:-}"
    # DSFP8 tests create LL groups, so HT-EM mode changes add no coverage.
    # Keep them in the baseline pass, including when a user supplies a filter.
    if [[ "${BINARY}" == test_quantization_recipe && "${HT_EM_RERUN}" == 1 ]]; then
        FILTER="${FILTER:-${GTEST_FILTER:-*}}"
        if [[ "${FILTER}" == *-* ]]; then
            FILTER+=":QuantizationRecipeTest.DsFp8*"
        else
            FILTER+="-QuantizationRecipeTest.DsFp8*"
        fi
    fi
    local RUN_GTEST_ARGS=()
    if [[ -n "${FILTER}" ]]; then
        RUN_GTEST_ARGS=(--gtest_filter="${FILTER}")
    else
        RUN_GTEST_ARGS=("${GTEST_ARGS[@]}")
    fi
    local TEST_BIN="${NCCL_EP_BUILDDIR}/test/nccl_ep/${BINARY}"

    if [[ ! -x "${TEST_BIN}" ]]; then
        echo "ERROR: binary not found: ${TEST_BIN}"
        echo "Build first:  make -C ${SCRIPT_DIR} NCCL_HOME=${NCCL_HOME} BUILDDIR=${NCCL_EP_BUILDDIR}"
        return 1
    fi

    if (( NUM_GPUS < MIN_GPUS )); then
        echo "${SUITE_NAME}: requires at least ${MIN_GPUS} GPUs, found ${NUM_GPUS}. Skipping."
        return 0
    fi

    local TMPDIR_L="${TMPDIR:-/tmp}"
    local UID_FILE="${TMPDIR_L}/te_ep_uid_${BINARY}_$$"
    rm -f "${UID_FILE}"
    trap "rm -f '${UID_FILE}'" EXIT INT TERM

    local LOG_DIR
    LOG_DIR=$(mktemp -d)
    local FAIL=0

    echo "=== ${SUITE_NAME} ==="
    echo "  GPUs: ${NUM_GPUS}   Binary: ${TEST_BIN}"
    echo

    # Spawn one process per rank. GPU binding is handled inside the test
    # binary via cudaSetDevice(rank % device_count).
    local PIDS=()
    for i in $(seq 0 $((NUM_GPUS - 1))); do
        "${TEST_BIN}" \
            --rank="${i}" \
            --nranks="${NUM_GPUS}" \
            --uid-file="${UID_FILE}" \
            "${RUN_GTEST_ARGS[@]}" \
            > "${LOG_DIR}/rank_${i}.log" 2>&1 &
        PIDS+=($!)
    done
    for i in $(seq 0 $((NUM_GPUS - 1))); do
        wait "${PIDS[$i]}" || FAIL=1
    done

    echo "--- Rank 0 output ---"
    cat "${LOG_DIR}/rank_0.log"

    if (( FAIL )); then
        for i in $(seq 1 $((NUM_GPUS - 1))); do
            echo "--- Rank ${i} output ---"
            cat "${LOG_DIR}/rank_${i}.log"
        done
        echo "=== ${SUITE_NAME}: FAILED ==="
        OVERALL_FAIL=1
    else
        echo "=== ${SUITE_NAME}: ALL PASSED ==="
    fi

    rm -rf "${LOG_DIR}"
}

# Explicit selection enables this CFT-only suite; full runs opt in with NCCL_EP_LL_CFT=1.
if [[ "${TEST_SUITE}" == "test_cft_combine_storage" ||
      ( -z "${TEST_SUITE}" && "${NCCL_EP_LL_CFT:-0}" == "1" ) ]]; then
    NCCL_EP_LL_CFT=1 run_suite "test_cft_combine_storage" "CFT Combine Storage Tests" 4
    if [[ "${TEST_SUITE}" == "test_cft_combine_storage" ]]; then
        exit "${OVERALL_FAIL}"
    fi
fi

# Suite list: bin|description|em_affected.
# em_affected suites are re-run under every HT-EM mode.
SUITES=(
    "test_ht_dispatch_async|EP HT Async Dispatch Tests|0"
    "test_ht_chunk_handle|EP HT Chunk Handle Tests|0"
    "test_output_layout|EP Output Layout Tests|1"
    "test_handle_maps|EP Handle Maps Tests|1"
    "test_lifecycle|EP Lifecycle Tests|1"
    "test_ll_kernel_selection|LL Kernel Selection Tests|0"
    "test_public_struct_abi|EP Public Struct ABI Tests|0"
    "test_ht_bwd|EP HT Backward Tests|1"
    "test_ht_stale_routing_map|EP HT Stale Routing Map Tests|1"
    "test_ht_combine_pp_interleave|EP HT Combine PP Interleave Tests|1"
    "test_ht_dispatch_pp_interleave|EP HT Dispatch PP Interleave Tests|1"
    "test_ht_overflow_drop|EP HT Overflow Drop Tests|0"
    "test_ht_pull_chunk_ring|EP HT Pull Chunk Ring Tests|0"
    "test_tensor_create|EP Tensor Create Tests|0"
    "test_quantization_recipe|EP Quantization Recipe Tests|1"
    "test_zero_copy|EP Zero-Copy forced|0"
    "test_recv_topk_idx_flags|EP Recv Topk Idx Flags Tests|0"
    "test_ll_gin_context_budget|EP LL GIN Context Budget Tests|0"
    "test_ll_afd_selection|EP LL AFD Kernel Selection Tests|0"
    "test_elastic_buffer|EP Elastic Buffer Tests|0"
    "test_mxfp8_combine|EP MXFP8 Combine Tests|0"
    "test_mxfp8_combine_conversion|EP MXFP8 Conversion Coverage Tests|0"
    "test_ht_compact_prob|EP HT Compact Prob Tests|1"
)

for entry in "${SUITES[@]}"; do
    IFS='|' read -r bin desc _ <<<"${entry}"
    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
    run_suite "${bin}" "${desc}"
done

# LL epoch-ring regression suites. These need an exact world size rather than
# one rank per GPU, so they are invoked here instead of from SUITES above:
#
#   test_ll_epoch_protocol  single process, no NCCL; checks the epoch state
#                           machine (bank parity, staged send/recv, rollover).
#                           Its LlZeroCopyWindowOverlap cases are host-only checks
#                           of the byte-range test behind ncclEpCombine's LL
#                           zero-copy window warning.
#   test_lamport_state      single process, no NCCL; landing-region layout, double-buffering
#                           state, sentinel encoding and arrival test of the Lamport combine.
#   test_ll_lamport_combine Lamport combine (NCCL_EP_COMBINE_LSA=lamport) on rank-major and
#                           expert-major LL handles: back-to-back combines, sentinel payload words,
#                           ncclEpMaskClean, and the fallback for an ineligible call.
#   test_ll_group_epoch     two LL handles on one group; self-skips unless the
#                           world size is exactly 4. A skip exits 0, so running
#                           it at NUM_GPUS != 4 would report a pass without
#                           testing anything -- pin the rank count instead.
#
# Both are LL-only, so they are not re-run under the HT-EM modes below.
run_fixed_rank_suite() {
    local BINARY="$1"
    local SUITE_NAME="$2"
    local RANKS="$3"

    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${BINARY}" ]] || return 0
    if (( NUM_GPUS < RANKS )); then
        echo "${SUITE_NAME}: requires exactly ${RANKS} ranks, only ${NUM_GPUS} GPUs available. Skipping."
        return 0
    fi

    # run_suite spawns one rank per NUM_GPUS; scope the override to this call.
    local SAVED_NUM_GPUS="${NUM_GPUS}"
    NUM_GPUS="${RANKS}"
    run_suite "${BINARY}" "${SUITE_NAME} (${RANKS} ranks)" "${RANKS}"
    NUM_GPUS="${SAVED_NUM_GPUS}"
}

run_fixed_rank_suite test_ll_epoch_protocol "EP LL Epoch Protocol Tests" 1
# The LL flat and compact rank-major CFT cases on the general CFT kernel, which only NCCL_EP_LL_CFT_LSA=0 selects
# for these handles (read once per process). The tests assert the kernel; they skip on a platform without CFT.
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_output_layout" ]]; then
    NCCL_EP_LL_CFT_LSA=0 run_suite "test_output_layout" "EP Output Layout Tests (LL compact layouts, general CFT)" 4 \
        "CftKernels/*"
fi

run_fixed_rank_suite test_lamport_state     "EP Lamport Building Blocks Tests" 1
# Its handles are expert-major: one run per dispatch kernel that places that layout. The first one names the
# default so that a caller's NCCL_EP_DISPATCH_LSA does not replace it.
NCCL_EP_DISPATCH_LSA=tma run_fixed_rank_suite test_ll_group_epoch "EP LL Group Epoch Tests" 4
for lsa in simt universal; do
    NCCL_EP_DISPATCH_LSA="${lsa}" run_fixed_rank_suite test_ll_group_epoch "EP LL Group Epoch Tests (${lsa} dispatch)" 4
done
run_fixed_rank_suite test_ll_lamport_combine "EP LL Lamport Combine Tests"   4
run_fixed_rank_suite test_ll_group_props_query "EP LL Group Properties Read Failure Tests" 4

HT_EM_RERUN=1
for mode in LOCAL_DUP NVLINK_DUP; do
    label="$( [[ ${mode} == LOCAL_DUP ]] && echo 'Local Fanout' || echo 'NVLink Dup' )"
    export "NCCL_EP_HT_EM_${mode}=1"
    for entry in "${SUITES[@]}"; do
        IFS='|' read -r bin desc em <<<"${entry}"
        [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
        [[ ${em} == 1 ]] || continue
        run_suite "${bin}" "${desc} (${label})"
    done
    unset "NCCL_EP_HT_EM_${mode}"
done

# Scan mode (routing-map AllGather): re-run the EM output-layout suites here for
# count-vs-scan layout coverage.
export NCCL_EP_HT_AG_SCAN_MODE=1
for entry in "${SUITES[@]}"; do
    IFS='|' read -r bin desc em <<<"${entry}"
    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
    [[ ${em} == 1 ]] || continue
    run_suite "${bin}" "${desc} (Scan)"
done
# DispatchCombineCrossBoundary only runs its body under scan/nvlink-dup/local-dup/pull-push, but
# it's not em_affected (those two dup modes need a bigger recv budget than it configures), so
# give it its own scan-only rerun for coverage.
[[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_elastic_buffer" ]] && run_suite "test_elastic_buffer" "EP Elastic Buffer Tests (Scan)"
# test_ht_overflow_drop is also not em_affected, so give it the same scan-only rerun: it's the
# default (count-mode) pass's only DROP coverage, and scan mode's overflow/drop clamp otherwise
# goes untested.
[[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_overflow_drop" ]] && run_suite "test_ht_overflow_drop" "EP HT Overflow Drop Tests (Scan)"
unset NCCL_EP_HT_AG_SCAN_MODE

# Unfused count mode: publishes the EM recv-count tables at UpdateHandle time like scan,
# so gets the same em_affected rerun plus test_elastic_buffer's explicit one.
export NCCL_EP_HT_COUNT_UNFUSED=1
for entry in "${SUITES[@]}"; do
    IFS='|' read -r bin desc em <<<"${entry}"
    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
    [[ ${em} == 1 ]] || continue
    run_suite "${bin}" "${desc} (Unfused Count)"
done
[[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_elastic_buffer" ]] && run_suite "test_elastic_buffer" "EP Elastic Buffer Tests (Unfused Count)"
unset NCCL_EP_HT_COUNT_UNFUSED

# Pull-dispatch / push-combine for EM and FLAT within one NVLink LSA team.
# Reuse the existing layout, backward, quantization, and handle-interleaving suites.
# Pull-count (receiver-pull map build, no AllGather/scan) is the default fused path here, same
# NCCL_EP_HT_AG_SCAN_MODE fallback gate as EM local-permute. Also exercises the DROP/
# phantom-row overflow path via the local-permute tests, plus the flat prefix-DROP case.
# Other overflow tests exercise specific transports or early layout-query contracts and
# are excluded from this focused rerun.
PULL_PUSH_SUITES="test_output_layout test_ht_bwd test_quantization_recipe test_ht_combine_pp_interleave test_ht_dispatch_pp_interleave test_ht_compact_prob test_ht_pull_chunk_ring"
export NCCL_EP_HT_PULL_PUSH=1
export NCCL_LSA_TEAM_SIZE="${NUM_GPUS}"
for entry in "${SUITES[@]}"; do
    IFS='|' read -r bin desc _ <<<"${entry}"
    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
    [[ " ${PULL_PUSH_SUITES} " == *" ${bin} "* ]] || continue
    run_suite "${bin}" "${desc} (Pull-Push)"
done
OVERFLOW_DROP_PULL_COUNT_FILTER="HtOverflowDropTest.DispatchCombineContinueOnOverflow:HtOverflowDropTest.FlatFusedDropRecount:HtOverflowDropTest.EmLocalPermuteAlignedDropNoOob:HtOverflowDropTest.EmLocalPermuteDeepFlatOverflowPhantomRowsZeroed"
[[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_lifecycle" ]] && \
    run_suite "test_lifecycle" "EP HT Imported Handles (Pull-Count)" 4 \
        "LifecycleTest.ImportsRelocatedPreparedHandleMem:LifecycleTest.ImportedHandleSelectsDispatchChunkFromNumTokens"
[[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_overflow_drop" ]] && \
    run_suite "test_ht_overflow_drop" "EP HT Overflow Drop Tests (Pull-Count)" 4 "${OVERFLOW_DROP_PULL_COUNT_FILTER}"
# The signal tests skip outside fused pull-push sync, so they run only here and in the scan rerun, plus their
# multiple-LSA-team rejection with two teams (needs a GIN backend).
if [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_signal" ]]; then
    run_suite "test_ht_signal" "EP HT Signal Tests (Pull-Push)"
    NCCL_EP_HT_PULL_PUSH=0 NCCL_LSA_TEAM_SIZE=2 \
        run_suite "test_ht_signal" "EP HT Signal Tests (Two LSA Teams)" 4 "SignalLsaTeamTest.*"
fi
export NCCL_EP_HT_PULL_PUSH=0
unset NCCL_LSA_TEAM_SIZE

# Pull-push scan rerun: same NCCL_EP_HT_AG_SCAN_MODE fallback that forces EM local-permute
# back to scan, applied here to confirm pull-push's scan path still matches.
export NCCL_EP_HT_PULL_PUSH=1
export NCCL_EP_HT_AG_SCAN_MODE=1
export NCCL_LSA_TEAM_SIZE="${NUM_GPUS}"
for entry in "${SUITES[@]}"; do
    IFS='|' read -r bin desc _ <<<"${entry}"
    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
    [[ " ${PULL_PUSH_SUITES} " == *" ${bin} "* ]] || continue
    run_suite "${bin}" "${desc} (Pull-Push, Scan)"
done
[[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_overflow_drop" ]] && \
    run_suite "test_ht_overflow_drop" "EP HT Flat Overflow Drop (Pull-Push, Scan)" 4 \
        "HtOverflowDropTest.DispatchCombineContinueOnOverflow"
# The combine-only signal cases do not depend on scan mode. The other combines split here.
[[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "test_ht_signal" ]] && \
    NCCL_EP_HT_COMBINE_PUSH_LAST_CHUNK_SMS=1 run_suite "test_ht_signal" "EP HT Signal Tests (Pull-Push, Scan)" 4 \
        "-*SignalLastChunkSmsTest.*:SignalTest.HugeTileColsIsOneChunk"
export NCCL_EP_HT_PULL_PUSH=0
unset NCCL_EP_HT_AG_SCAN_MODE
unset NCCL_LSA_TEAM_SIZE

# Pull-push unfused-sync rerun: same suites, pull-count default (no AG_SCAN_MODE), with the
# head/tail LSA sync split into standalone kernels instead of fused into dispatch/combine.
export NCCL_EP_HT_PULL_PUSH=1
export NCCL_EP_HT_UNFUSED_SYNC=1
export NCCL_LSA_TEAM_SIZE="${NUM_GPUS}"
for entry in "${SUITES[@]}"; do
    IFS='|' read -r bin desc _ <<<"${entry}"
    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
    [[ " ${PULL_PUSH_SUITES} " == *" ${bin} "* ]] || continue
    run_suite "${bin}" "${desc} (Pull-Push, Unfused Sync)"
done

# Same suites with the push-combine peer gate replacing the expert-major head barrier
# (BF16 and MXFP8, forward and backward, flat and expert-major layouts).
export NCCL_EP_HT_COMBINE_PEER_GATE=1
for entry in "${SUITES[@]}"; do
    IFS='|' read -r bin desc _ <<<"${entry}"
    [[ -z "${TEST_SUITE}" || "${TEST_SUITE}" == "${bin}" ]] || continue
    [[ " ${PULL_PUSH_SUITES} " == *" ${bin} "* ]] || continue
    run_suite "${bin}" "${desc} (Pull-Push, Unfused Sync, Peer Gate)"
done
unset NCCL_EP_HT_COMBINE_PEER_GATE
export NCCL_EP_HT_PULL_PUSH=0
unset NCCL_EP_HT_UNFUSED_SYNC
unset NCCL_LSA_TEAM_SIZE

exit "${OVERALL_FAIL}"
