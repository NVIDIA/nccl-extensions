/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <mpi.h>

#include "examples/device_api_round_trip.cuh"
#include <nccl_ep/device/ll_ep_adapter.cuh>

namespace {

#define BENCH_CHECK(call) ep_device_example::check((call), #call)

#define MPICHECK(cmd) \
    do { \
        int e = cmd; \
        if (e != MPI_SUCCESS) { \
            printf("Failed: MPI error %s:%d '%d'\n", __FILE__, __LINE__, e); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

static int deviceBenchGpu() {
    MPI_Comm local;
    MPICHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local));
    int local_rank = 0;
    int local_size = 0;
    MPICHECK(MPI_Comm_rank(local, &local_rank));
    MPICHECK(MPI_Comm_size(local, &local_size));
    MPICHECK(MPI_Comm_free(&local));
    if constexpr (ep_device_example::kHierarchicalDispatch) {
        ep_device_example::require(local_size == 1, "Hierarchical Dispatch requires one rank on each of two nodes");
    } else {
        ep_device_example::require(local_size == ep_device_example::kRanks, "ep_device_bench requires two ranks on one node");
    }
    int devices = 0;
    BENCH_CHECK(cudaGetDeviceCount(&devices));
    ep_device_example::require(devices > 0, "ep_device_bench needs a visible GPU on each rank");
    return devices == 1 ? 0 : local_rank;
}

// Give AUTO headroom to test both sides of the threshold at a fixed batch.
// At capacity <= threshold both planners can rule out pull during preparation.
using DeviceBenchRoundTrip = ep_device_example::RoundTrip<7168, 8, 256,
    ep_device_example::kAutoCombine ? 2 * ep_device_example::kTokens : ep_device_example::kTokens>;
using DeviceBenchRelease = nccl_ep::warp_group<0, 1, 15>;

constexpr int kDeviceBenchThreads = 128;

// At this capacity each expert has at most one row per source stripe.
// Ordinary LSA CFT assigns a sender and a helper warp to each group.
struct DeviceBenchCftGeometry {
    static constexpr int kExperts = DeviceBenchRoundTrip::kExperts;
    static constexpr int kWidth = nccl_ep::ll::combine_smem::kWarpSize;
    static_assert(DeviceBenchRoundTrip::kCapacity <= kExperts / ep_device_example::kRanks);
    static constexpr int kGroupWarps = 2;
    // Largest grid where the Host counted reduction also selects two warps per group.
    static constexpr int kMinGroups = kWidth / (kGroupWarps + 1) + 1;
    static constexpr int kBudget = nccl_ep::ceil_div(kExperts, kMinGroups);
    static constexpr int kThreads = nccl_ep::ceil_div(kExperts, kBudget) * kGroupWarps * kWidth;
    static constexpr int kCompactThreads = nccl_ep::ll::kLlCftCompactRecvWarps * kWidth;
};

__device__ __forceinline__ bool lastSuccessfulWorker(int* first_error, unsigned workers) {
    // Lamport polls vectors independently and has no channel handoff.
    // Return-only workers do not participate in the Combine handoff.
    // Checked builds also require all workers to finish before release.
    // Only the arriving thread records errors for workers with uniform status.
    constexpr bool kJoined = ep_device_example::kOrderedLamport || ep_device_example::kHierarchicalDispatch;
    if constexpr (!kJoined) {
        __syncthreads();
    }
    if (threadIdx.x < warpSize) {
        bool retire = false;
        if (threadIdx.x == 0) {
            cuda::atomic_ref<int, cuda::thread_scope_device> arrived(first_error[ep_device_example::kReleaseArrivals]);
            constexpr auto order = kJoined ? cuda::memory_order_release : cuda::memory_order_acq_rel;
            if (arrived.fetch_add(1, order) == static_cast<int>(workers) - 1) {
                if constexpr (kJoined) {
                    // Pair with every producer in the release sequence before
                    // observing its status or releasing the wave.
                    nccl_ep::memory_fence_acquire_gpu();
                }
                arrived.store(0, cuda::memory_order_relaxed);
                retire = ep_device_example::kOrderedLamport || first_error[1] == ncclSuccess;
            }
        }
        return __shfl_sync(0xffffffff, static_cast<int>(retire), 0) != 0;
    }
    return false;
}

enum class BenchPhase { Dispatch, Combine, RoundTrip };

// Matched runs launch Dispatch and Combine separately. The one-launch
// comparison uses the same calls with disjoint CTA ranges.
template <BenchPhase Phase, int Threads, int MinCtas>
__global__ __launch_bounds__(Threads, MinCtas) void runDeviceBenchPhase(
    const __grid_constant__ ncclEpDevHandle_t handle, int* first_error,
    unsigned dispatch_ctas, unsigned recv_ctas, unsigned return_ctas, unsigned combine_ctas) {
    using namespace ep_device_example;
    constexpr int kHidden = DeviceBenchRoundTrip::kHidden;
    constexpr int kTopK = DeviceBenchRoundTrip::kTopK;

    if constexpr (Phase != BenchPhase::Combine) {
        const ncclEpDevWorker_t worker{static_cast<int>(blockIdx.x)};
        ncclResult_t sent = ncclSuccess;
        if (blockIdx.x < dispatch_ctas) {
            sent = ncclEpDevDispatch<kHidden, kTopK, int32_t, !kHierarchicalDispatch>(&handle, nullptr, nullptr, worker);
            recordDeviceError<NCCL_EP_DEV_DISPATCH>(first_error, sent);
        }
        if constexpr (kDispatchAlgo == NCCL_EP_DEV_DISPATCH_ALGO_GENERAL || kGeneralCftDispatch) {
            cooperative_groups::this_grid().sync();
        }
        // Failed hierarchical prefixes cannot authorize writes to receive rows.
        if (blockIdx.x < recv_ctas && (!kHierarchicalDispatch || sent == ncclSuccess)) {
            const auto received = ncclEpDevRecv<kHidden, kTopK, int32_t, !kHierarchicalDispatch>(&handle, nullptr, worker);
            recordDeviceError<NCCL_EP_DEV_RECV>(first_error, received);
        }
    }

    if constexpr (Phase != BenchPhase::Dispatch) {
        unsigned index = blockIdx.x;
        if constexpr (Phase == BenchPhase::RoundTrip) {
            cooperative_groups::this_grid().sync();
            const unsigned first_combine_cta = max(dispatch_ctas, recv_ctas);
            if (index < first_combine_cta) {
                return;
            }
            index -= first_combine_cta;
        }
        if (first_error[0] != ncclSuccess) {
            return;
        }
        const ncclEpDevWorker_t worker{static_cast<int>(index)};
        ncclResult_t returned = ncclSuccess;
        ncclResult_t combined = ncclSuccess;
        if (index < return_ctas) {
            returned = ncclEpDevReturn<kHidden, kTopK, int32_t>(&handle, nullptr, worker);
            recordDeviceError<NCCL_EP_DEV_RETURN>(first_error, returned);
        }
        if (index < combine_ctas) {
            combined = ncclEpDevCombine<kHidden, kTopK, int32_t>(&handle, nullptr, worker);
            recordDeviceError<NCCL_EP_DEV_COMBINE>(first_error, combined);
        }
        if constexpr (kOrderedLamport) {
            // Only successful CTAs arrive. The host checks failures before replay.
            if (returned != ncclSuccess || combined != ncclSuccess) {
                return;
            }
        }
        const auto release = [&] {
            const auto result = ncclEpDevReleaseMetadata<DeviceBenchRelease>(&handle);
            if (result != ncclSuccess && threadIdx.x == 0) {
                atomicCAS(first_error + 1, static_cast<int>(ncclSuccess), static_cast<int>(result));
            }
        };
#ifndef NCCL_EP_DEVICE_API_DEBUG
        // The channel handoff covers every sender when all Return workers enter Combine.
        if (kOrderedCalls && !kLamportCombine && return_ctas <= combine_ctas) {
            if (index == combine_ctas - 1 && combined == ncclSuccess && threadIdx.x < warpSize) {
                release();
            }
            return;
        }
#endif
        if (lastSuccessfulWorker(first_error, max(return_ctas, combine_ctas))) {
            release();
        }
    }
}

static void launchDeviceBenchKernel(const void* kernel, unsigned ctas, unsigned threads,
                                    void** args, size_t shared, cudaStream_t stream, unsigned cluster_ctas) {
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeCooperative;
    attrs[0].val.cooperative = 1;
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = cluster_ctas;
    attrs[1].val.clusterDim.y = 1;
    attrs[1].val.clusterDim.z = 1;
    cudaLaunchConfig_t launch{dim3(ctas), dim3(threads), shared, stream, attrs, cluster_ctas > 1 ? 2u : 1u};
    BENCH_CHECK(cudaLaunchKernelExC(&launch, kernel, args));
}

struct DeviceBenchLaunch {
    const void* kernel;
    unsigned threads;
    unsigned cluster_ctas;
    size_t shared;
};

template <bool DispatchPhase>
static DeviceBenchLaunch prepareDeviceBenchPhase(
    unsigned ctas, unsigned threads, unsigned cluster_ctas, size_t shared, int min_ctas) {
    using namespace nccl_ep::ll;
    constexpr auto phase = DispatchPhase ? BenchPhase::Dispatch : BenchPhase::Combine;
    const void* kernel = nullptr;
    if constexpr (DispatchPhase && ep_device_example::kHierarchicalDispatch) {
        if (threads == kHierDirectThreads && min_ctas == 2) {
            kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::Dispatch, kHierDirectThreads, 2>);
        } else if (threads == kHierThreads && min_ctas == kHierMinCtasPerSm) {
            kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::Dispatch, kHierThreads, kHierMinCtasPerSm>);
        } else if (threads == kHierDirectThreads && min_ctas == 1) {
            kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::Dispatch, kHierDirectThreads, 1>);
        } else if (threads == kHierThreads && min_ctas == 1) {
            kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::Dispatch, kHierThreads, 1>);
        }
        ep_device_example::require(kernel != nullptr, "Unsupported hierarchical launch bounds");
    } else if constexpr (ep_device_example::kLsaCftDispatch && ep_device_example::kCftCombine) {
        constexpr int width = DeviceBenchCftGeometry::kThreads;
        ep_device_example::require(threads == width, "No matching counted CFT launch bound");
        kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<phase, width, 1>);
    } else if constexpr (ep_device_example::kDirectCft) {
        constexpr int width = DeviceBenchCftGeometry::kCompactThreads;
        ep_device_example::require(threads == width || threads == kDeviceBenchThreads,
                                   "No matching LSA CFT launch bound");
        kernel = threads == width ? reinterpret_cast<const void*>(runDeviceBenchPhase<phase, width, 1>) :
                                    reinterpret_cast<const void*>(runDeviceBenchPhase<phase, kDeviceBenchThreads, 1>);
    } else if (threads <= kDeviceBenchThreads) {
        kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<phase, kDeviceBenchThreads, 1>);
    } else if (threads <= 512) {
        kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<phase, 512, 1>);
    } else {
        kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<phase, 1024, 1>);
    }
    ep_device_example::prepareCooperativeKernel(kernel, ctas, threads, shared, cluster_ctas);
    return {kernel, threads, cluster_ctas, shared};
}

template <int Threads>
static void configureDeviceBenchWave(DeviceBenchRoundTrip& round, size_t shared) {
    const auto& plan = round.info;
    const auto dispatch_ctas = std::max(plan.dispatch_ctas, plan.recv_ctas);
    const auto combine_ctas = std::max(plan.return_ctas, plan.combine_ctas);
    round.prepareSeparateLaunches();
    ep_device_example::prepareCooperativeKernel(reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, Threads, 1>),
        dispatch_ctas + combine_ctas, plan.threads_per_cta, shared, 1);
}

template <bool DispatchPhase>
static size_t deviceBenchPhaseShared(const DeviceBenchRoundTrip& round) {
    if constexpr (DispatchPhase) {
        return std::max(round.geometry[NCCL_EP_DEV_DISPATCH].shared_memory_bytes,
                        round.geometry[NCCL_EP_DEV_RECV].shared_memory_bytes);
    }
    return std::max({round.geometry[NCCL_EP_DEV_RETURN].shared_memory_bytes,
                     round.geometry[NCCL_EP_DEV_COMBINE].shared_memory_bytes,
                     round.geometry[NCCL_EP_DEV_RELEASE].shared_memory_bytes});
}

template <bool DispatchPhase>
static void launchDeviceBenchPhase(DeviceBenchRoundTrip& round, ncclEpDevHandle_t& handle,
                                   const DeviceBenchLaunch& launch) {
    unsigned send_ctas = DispatchPhase ? round.info.dispatch_ctas : round.info.return_ctas;
    unsigned receive_ctas = DispatchPhase ? round.info.recv_ctas : round.info.combine_ctas;
    auto& info = round.info;
    void* args[] = {&handle, &round.first_error, &info.dispatch_ctas, &info.recv_ctas,
                    &info.return_ctas, &info.combine_ctas};
    // Receivers can wait on other CTAs in this launch.
    launchDeviceBenchKernel(launch.kernel, std::max(send_ctas, receive_ctas), launch.threads,
                            args, launch.shared, round.stream, launch.cluster_ctas);
}

static void launchDeviceBenchWave(DeviceBenchRoundTrip& round, ncclEpDevHandle_t& handle, size_t shared) {
    auto& info = round.info;
    void* args[] = {&handle, &round.first_error, &info.dispatch_ctas, &info.recv_ctas,
                    &info.return_ctas, &info.combine_ctas};
    const unsigned ctas = std::max(info.dispatch_ctas, info.recv_ctas) +
                          std::max(info.return_ctas, info.combine_ctas);
    const auto threads = round.info.threads_per_cta;
    const void* kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, 1024, 1>);
    if (threads <= kDeviceBenchThreads) {
        kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, kDeviceBenchThreads, 1>);
    } else if (threads <= 512) {
        kernel = reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, 512, 1>);
    }
    launchDeviceBenchKernel(kernel, ctas, threads, args, shared, round.stream, 1);
}

static double measureDeviceApiCase(
    DeviceBenchRoundTrip& round, const std::function<void()>& dispatch, const std::function<void()>& combine,
    bool device_path, std::array<double, 2>* phase_us) {
    constexpr float kIdentitySum = ep_device_example::kRanks;
    constexpr size_t kBytes = DeviceBenchRoundTrip::kBytes;
    constexpr int kWarmup = 10;
    constexpr int kIterations = 50;
    // Capture before the first exchange. A cold Host JIT cache can hold
    // one rank in compilation while another is already polling for GIN
    // arrivals. Join ranks after instantiation and warm up the same graph
    // that will be timed.
    cudaEvent_t start, stop;
    cudaEvent_t dispatch_done = nullptr;
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    BENCH_CHECK(cudaEventCreate(&start));
    BENCH_CHECK(cudaEventCreate(&stop));
    if (phase_us != nullptr) {
        BENCH_CHECK(cudaEventCreate(&dispatch_done));
    }
    BENCH_CHECK(cudaStreamBeginCapture(round.stream, cudaStreamCaptureModeRelaxed));
    BENCH_CHECK(cudaEventRecordWithFlags(start, round.stream, cudaEventRecordExternal));
    dispatch();
    if (dispatch_done != nullptr) {
        BENCH_CHECK(cudaEventRecordWithFlags(dispatch_done, round.stream, cudaEventRecordExternal));
    }
    if (combine) {
        combine();
    }
    BENCH_CHECK(cudaEventRecordWithFlags(stop, round.stream, cudaEventRecordExternal));
    BENCH_CHECK(cudaStreamEndCapture(round.stream, &graph));
    BENCH_CHECK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
    // A failed call can leave an unreleased wave. Check before the
    // next replay, outside both graph capture and the timed events.
    const auto finish = [&] {
        BENCH_CHECK(cudaStreamSynchronize(round.stream));
        if (device_path) {
            round.checkDeviceStatus();
        }
    };
    // Poison every BF16 element with NaN before checking each alternating bank.
    // Keep these writes and validation outside the measured graph replays.
    const auto check_replay = [&] {
        BENCH_CHECK(cudaMemsetAsync(round.output.data, 0xff, kBytes, round.stream));
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
        BENCH_CHECK(cudaGraphLaunch(replay, round.stream));
        finish();
        round.validate(kIdentitySum);
    };
    check_replay();
    check_replay();

    for (int i = 0; i < kWarmup; ++i) {
        BENCH_CHECK(cudaGraphLaunch(replay, round.stream));
        finish();
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    double elapsed_ms = 0;
    std::array<double, 2> elapsed_phases{};
    for (int i = 0; i <= kIterations; ++i) {
        BENCH_CHECK(cudaGraphLaunch(replay, round.stream));
        finish();
        if (i != 0) {
            float sample_ms = 0;
            BENCH_CHECK(cudaEventElapsedTime(&sample_ms, start, stop));
            elapsed_ms += sample_ms;
            if (dispatch_done != nullptr) {
                BENCH_CHECK(cudaEventElapsedTime(&sample_ms, start, dispatch_done));
                elapsed_phases[0] += sample_ms;
                BENCH_CHECK(cudaEventElapsedTime(&sample_ms, dispatch_done, stop));
                elapsed_phases[1] += sample_ms;
            }
        }
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }
    BENCH_CHECK(cudaGraphExecDestroy(replay));
    BENCH_CHECK(cudaGraphDestroy(graph));
    BENCH_CHECK(cudaEventDestroy(stop));
    BENCH_CHECK(cudaEventDestroy(start));
    if (dispatch_done != nullptr) {
        BENCH_CHECK(cudaEventDestroy(dispatch_done));
        for (auto& phase : elapsed_phases) {
            phase *= 1000.0 / kIterations;
        }
        MPICHECK(MPI_Allreduce(elapsed_phases.data(), phase_us->data(), 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
    }
    round.validate(kIdentitySum);
    const double local_us = 1000.0 * elapsed_ms / kIterations;
    double max_rank_us = 0.0;
    MPICHECK(MPI_Allreduce(&local_us, &max_rank_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD));
    return max_rank_us;
}

// One active prefix per rank, with identical window sizes and row strides.
static int deviceBenchLocalTokens(int rank) {
    using namespace ep_device_example;
    const char* counts = std::getenv("NCCL_EP_BENCH_TOKENS_PER_RANK");
    if (counts == nullptr) {
        return kTokens;
    }
    int local = 0;
    for (int peer = 0; peer < kRanks; ++peer) {
        char* end = nullptr;
        const long tokens = std::strtol(counts, &end, 10);
        require(end != counts && tokens > 0 && tokens <= kTokens &&
                    *end == (peer + 1 == kRanks ? '\0' : ','),
                "NCCL_EP_BENCH_TOKENS_PER_RANK expects two counts in [1,32], e.g. 16,32");
        if (peer == rank) {
            local = static_cast<int>(tokens);
        }
        counts = end + 1;
    }
    return local;
}

static void runDeviceApiBench(int rank, int ranks, bool matched) {
    using namespace ep_device_example;
    require(ranks == kRanks, "ep_device_bench requires exactly two MPI ranks");
    require(!kHierarchicalDispatch || matched, "Use --device-api-matched for hierarchical Dispatch");
    const int gpu = deviceBenchGpu();
    BENCH_CHECK(cudaSetDevice(gpu));
    ncclEpDevHandleConfig_t device_config = NCCL_EP_DEV_HANDLE_CONFIG_INIT;
    size_t host_combine_shared = 0;
    unsigned combine_threads = 0;
    int dispatch_min_ctas = 1;
    unsigned cluster_ctas = 1;
    const int tokens = matched && kDirectCft ? deviceBenchLocalTokens(rank) : kTokens;
    bool compact = false;
    if (matched) {
        // Reuse the Host LL launch calculation for each phase.
        int sms = 0;
        int max_smem = 0;
        BENCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu));
        BENCH_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, gpu));
        constexpr int experts = DeviceBenchRoundTrip::kExperts;
        constexpr int warp_size = nccl_ep::ll::combine_smem::kWarpSize;
        if constexpr (kLsaCftDispatch && kCftCombine) {
            sms = std::min(sms, DeviceBenchCftGeometry::kBudget);
        }
        const unsigned ctas = nccl_ep::ll::llGeneralGridCtas(experts, sms);
        const int groups = nccl_ep::ceil_div(experts, static_cast<int>(ctas));
        const int warps_per_group = warp_size / groups;
        const int dispatch_warps = kLsaCftDispatch ?
            nccl_ep::ll::ll_lsa_cft_choose_warps_per_group(warps_per_group, kTokens, experts / ranks) :
            warps_per_group;
        int warps = groups * dispatch_warps;
        if constexpr (kDirectCft) {
            namespace ll = nccl_ep::ll;
            int limit = ll::kLlLsaCftCountedMaxTokensDefault;
            if (const char* text = std::getenv("NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS")) {
                char* end = nullptr;
                const long value = std::strtol(text, &end, 10);
                require(end != text && *end == '\0' && value >= 0 && value <= std::numeric_limits<int>::max(),
                        "Invalid NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS");
                limit = static_cast<int>(value);
            }
            // At this shape even a full batch is below the smallest positive
            // volume bound (one MiB). The token threshold selects the sender.
            constexpr int topk = DeviceBenchRoundTrip::kTopK;
            constexpr int bytes = DeviceBenchRoundTrip::kHidden * sizeof(__nv_bfloat16);
            compact = ll::ll_lsa_cft_use_compact_kernel(true, tokens, topk, ranks, limit, bytes, -1);
            if (compact) {
                warps = ll::ll_lsa_cft_compact_launch(
                    tokens, topk, ranks, DeviceBenchRoundTrip::kCapacity, true, true, -1, -1, false, 0, ctas).numWarps;
            }
        }
        if constexpr (kLamportCombine) {
            const auto shape = nccl_ep::ll::lamport_combine_shape(
                ctas, ranks, tokens, DeviceBenchRoundTrip::kHidden, ncclBfloat16, warps, 1, max_smem);
            require(shape.feasible && shape.num_warps == warps && shape.num_ctas == static_cast<int>(ctas),
                    "Host Lamport and Dispatch cannot share this launch geometry");
            const auto width = std::to_string(warps);
            require(setenv("NCCL_EP_COMBINE_LAMPORT_CTA_WARPS", width.c_str(), 1) == 0 &&
                        setenv("NCCL_EP_COMBINE_LAMPORT_CTAS_PER_SM", "1", 1) == 0,
                    "Cannot match Host Lamport CTA geometry");
            host_combine_shared = shape.dynamic_smem_bytes;
        } else {
            int available_smem = max_smem;
            if constexpr (kCftCombine) {
                available_smem -= nccl_ep::ll::combine_smem::kCftStaticSmemBytes;
            } else if constexpr (kTwoSidedCombine || kPullCapable) {
                available_smem -= nccl_ep::ll::combine_smem::kLsaStaticSmemBytes;
            }
            const auto shape = nccl_ep::ll::choose_combine_smem_config(
                DeviceBenchRoundTrip::kHidden, ncclBfloat16, NCCL_EP_COMB_QUANT_NONE,
                groups, warps_per_group, kTwoSidedCombine || kPullCapable || kCftCombine, available_smem);
            require(shape.feasible && shape.num_warps == warps,
                    "Host Dispatch and Combine require different CTA widths on this GPU");
            host_combine_shared = shape.dynamic_smem_bytes;
        }
        cluster_ctas = ctas % 2 == 0 ? 2 : 1;
        unsigned dispatch_sms = ctas;
        if constexpr (kHierarchicalDispatch) {
            if (const char* text = std::getenv("NCCL_EP_DISPATCH_SMS")) {
                char* end = nullptr;
                const long value = std::strtol(text, &end, 10);
                require(end != text && *end == '\0' && value > 0 && value <= sms,
                        "Invalid NCCL_EP_DISPATCH_SMS for the hierarchical grid");
                dispatch_sms = static_cast<unsigned>(value);
            }
        }
        const auto budget = std::to_string(ctas);
        const auto dispatch_budget = std::to_string(dispatch_sms);
        const char* dispatch_mode = kDispatchName;
        if constexpr (kLsaCftDispatch) {
            dispatch_mode = "tma";
        } else if constexpr (kGeneralCftDispatch || kHierarchicalDispatch) {
            dispatch_mode = "universal";
        }
        require(setenv("NCCL_EP_DISPATCH_SMS", dispatch_budget.c_str(), 1) == 0 &&
                    setenv("NCCL_EP_COMBINE_SMS", budget.c_str(), 1) == 0 &&
                    setenv("NCCL_EP_DISPATCH_LSA", dispatch_mode, 1) == 0 &&
                    (kAutoCombine ? unsetenv("NCCL_EP_COMBINE_LSA") :
                                    setenv("NCCL_EP_COMBINE_LSA", kCombineName, 1)) == 0 &&
                    (!kPullCapable || setenv("NCCL_EP_COMBINE_LSA_1SIDED_THRESH", "0", 0) == 0) &&
                    setenv("NCCL_EP_LL_CFT", kCftDispatch ? "1" : "0", 1) == 0 &&
                    (!kLsaCftDispatch || setenv("NCCL_EP_LL_CFT_LSA", "1", 1) == 0) &&
                    setenv("NCCL_EP_LL_HIER_DISPATCH", kHierarchicalDispatch ? "1" : "0", 1) == 0 &&
                    (!kHierarchicalDispatch || setenv("NCCL_EP_LL_HIER_FULL_GIN", "1", 1) == 0),
                "Cannot select the requested LL kernels with matched SM budgets");
        device_config.threads_per_cta = warps * warp_size;
        // Compact preparation sizes token, count and receive workers from
        // this rank's batch and the same launch policy as the Host kernel.
        device_config.dispatch_ctas = compact ? 0 : ctas;
        device_config.recv_ctas = compact ? 0 : ctas;
        device_config.return_ctas = ctas;
        device_config.combine_ctas = ctas;
        if constexpr (kHierarchicalDispatch) {
            const int logical = nccl_ep::ll::hierLogicalCtas(dispatch_sms, sms);
            const auto dispatch = nccl_ep::ll::selectHierGeometry(logical, DeviceBenchRoundTrip::kCapacity);
            dispatch_min_ctas = dispatch.minCtasPerSm;
            combine_threads = device_config.threads_per_cta;
            device_config.threads_per_cta = dispatch.threads;
            device_config.dispatch_ctas = dispatch.blocks;
            device_config.recv_ctas = dispatch.blocks;
        }
    }

    ncclUniqueId id;
    if (rank == 0) {
        BENCH_CHECK(ncclGetUniqueId(&id));
    }
    MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    ncclComm_t comm;
    BENCH_CHECK(ncclCommInitRank(&comm, ranks, id, rank));

    const auto selector = [](const char* name) -> std::string {
        const char* value = std::getenv(name);
        return value == nullptr ? "default" : value;
    };
    const auto dispatch_selection = selector("NCCL_EP_DISPATCH_LSA");
    const auto combine_selection = selector("NCCL_EP_COMBINE_LSA");
    // Each group owns one LL protocol. Use the same shape and launch budget.
    DeviceBenchRoundTrip host{comm, rank};
    host.route_shape[0] = tokens;
    host.token_shape[0] = tokens;
    host.setup(matched ? device_config.combine_ctas : NCCL_EP_AUTO);
    const bool override_selection = !matched && kDispatchAlgo == NCCL_EP_DEV_DISPATCH_ALGO_GENERAL &&
        kCombineAlgo == NCCL_EP_DEV_COMBINE_ALGO_GENERAL &&
        (dispatch_selection != kDispatchName || combine_selection != kCombineName);
    if (override_selection) {
        require(setenv("NCCL_EP_DISPATCH_LSA", kDispatchName, 1) == 0 &&
                    setenv("NCCL_EP_COMBINE_LSA", kCombineName, 1) == 0,
                "Cannot select Universal STORE for the Device launch comparison");
    }
    DeviceBenchRoundTrip round{comm, rank};
    round.route_shape[0] = tokens;
    round.token_shape[0] = tokens;
    round.setup(matched ? device_config.combine_ctas : NCCL_EP_AUTO);
    round.prepareDevice(device_config);
    const size_t dispatch_shared = deviceBenchPhaseShared<true>(round);
    if constexpr (kHierarchicalDispatch) {
        // Query the full Host Combine CTA, independently of Dispatch.
        // This lets Return synchronize each channel on its own barrier.
        for (auto op : {NCCL_EP_DEV_RETURN, NCCL_EP_DEV_COMBINE}) {
            auto& placed = round.geometry[op];
            placed = {};
            placed.num_warps = combine_threads / nccl_ep::ll::combine_smem::kWarpSize;
            placed.threads_per_cta = combine_threads;
            BENCH_CHECK(ncclEpQueryDevGeometry(round.parent, round.device, op, &placed));
        }
    } else {
        combine_threads = round.info.threads_per_cta;
    }
    ncclEpDevWarpGroupConfig_t release{};
    release.first_warp = DeviceBenchRelease::first_warp;
    release.num_warps = DeviceBenchRelease::num_warps;
    release.barrier_base = DeviceBenchRelease::barrier_base;
    release.threads_per_cta = combine_threads;
    BENCH_CHECK(ncclEpQueryDevGeometry(round.parent, round.device, NCCL_EP_DEV_RELEASE, &release));
    size_t combine_shared = std::max(deviceBenchPhaseShared<false>(round), release.shared_memory_bytes);
    if (matched) {
        require(round.info.threads_per_cta == device_config.threads_per_cta &&
                    (round.info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT) == compact &&
                    (compact || (round.info.dispatch_ctas == device_config.dispatch_ctas &&
                                 round.info.recv_ctas == device_config.recv_ctas)) &&
                    round.info.return_ctas == device_config.return_ctas &&
                    round.info.combine_ctas == device_config.combine_ctas,
                "Prepared LL geometry differs from the matched Host launch");
        require((kTmaDispatch || kCftDispatch || kHierarchicalDispatch || dispatch_shared == 0) && combine_shared <= host_combine_shared,
                "Device shared memory exceeds the matched Host launch budget");
        combine_shared = host_combine_shared;
    }
    const size_t max_shared = std::max(dispatch_shared, combine_shared);
    const auto dispatch_launch = prepareDeviceBenchPhase<true>(
        std::max(round.info.dispatch_ctas, round.info.recv_ctas), round.info.threads_per_cta,
        (kHierarchicalDispatch || kLsaCftDispatch) ? 1 : cluster_ctas, dispatch_shared, dispatch_min_ctas);
    const auto combine_launch = prepareDeviceBenchPhase<false>(
        std::max(round.info.return_ctas, round.info.combine_ctas), combine_threads, cluster_ctas, combine_shared, 1);
    if (!matched) {
        if (round.info.threads_per_cta <= kDeviceBenchThreads) {
            configureDeviceBenchWave<kDeviceBenchThreads>(round, max_shared);
        } else if (round.info.threads_per_cta <= 512) {
            configureDeviceBenchWave<512>(round, max_shared);
        } else {
            configureDeviceBenchWave<1024>(round, max_shared);
        }
    }

    ncclEpDispatchInputs_t input = NCCL_EP_DISPATCH_INPUTS_INIT;
    input.tokens = &host.input_tokens;
    input.topk_weights = &host.routing_weights;
    ncclEpDispatchOutputs_t received = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    received.tokens = &host.recv_tokens;
    received.topk_idx = &host.recv_idx;
    received.topk_weights = &host.recv_weight;
    ncclEpCombineInputs_t returned = NCCL_EP_COMBINE_INPUTS_INIT;
    returned.tokens = &host.recv_tokens;
    ncclEpCombineOutputs_t output = NCCL_EP_COMBINE_OUTPUTS_INIT;
    output.tokens = &host.output_tokens;
    const ncclEpDispatchConfig_t dispatch_config = NCCL_EP_DISPATCH_CONFIG_INIT;
    const ncclEpCombineConfig_t combine_config = NCCL_EP_COMBINE_CONFIG_INIT;
    const auto host_dispatch = [&] {
        BENCH_CHECK(ncclEpDispatch(host.parent, &input, &received, nullptr, &dispatch_config, host.stream));
        BENCH_CHECK(ncclEpComplete(host.parent, nullptr, host.stream));
    };
    const auto host_combine = [&] {
        BENCH_CHECK(ncclEpCombine(host.parent, &returned, &output, &combine_config, host.stream));
        BENCH_CHECK(ncclEpComplete(host.parent, nullptr, host.stream));
    };
    ncclEpDevHandle_t descriptor{};
    BENCH_CHECK(cudaMemcpy(&descriptor, round.device, sizeof(descriptor), cudaMemcpyDeviceToHost));
    const auto device_dispatch_phase = [&] {
        launchDeviceBenchPhase<true>(round, descriptor, dispatch_launch);
    };
    const auto device_combine_phase = [&] {
        launchDeviceBenchPhase<false>(round, descriptor, combine_launch);
    };
    if (matched && kDirectCft) {
        std::printf("  Rank %d: %s direct LSA CFT, %d tokens, capacity %u, %u Dispatch / %u Recv CTAs, "
                    "%u Return / %u Combine CTAs, %u threads, split %u, Lamport header %u\n",
                    rank, compact ? "compact" : "ordinary", tokens, round.info.max_tokens_per_rank,
                    round.info.dispatch_ctas, round.info.recv_ctas, round.info.return_ctas, round.info.combine_ctas,
                    round.info.threads_per_cta, round.info.dispatch_dest_split, round.info.dispatch_lamport_header);
    }
    const double host_us = measureDeviceApiCase(host, host_dispatch, host_combine, false, nullptr);
    double split_us = 0;
    if (!matched) {
        split_us = measureDeviceApiCase(
            round, [&] { round.dispatchDevice(); }, [&] { round.combineDevice(); }, true, nullptr);
    }
    const double folded_us = measureDeviceApiCase(round, device_dispatch_phase, device_combine_phase, true, nullptr);
    double single_us = 0;
    if (!matched) {
        single_us = measureDeviceApiCase(
            round, [&] { launchDeviceBenchWave(round, descriptor, max_shared); }, {}, true, nullptr);
    }
    // Separate replays record the phase boundary without adding an event to either total.
    std::array<double, 2> host_phases{}, folded_phases{};
    measureDeviceApiCase(host, host_dispatch, host_combine, false, &host_phases);
    measureDeviceApiCase(round, device_dispatch_phase, device_combine_phase, true, &folded_phases);
    if (rank == 0) {
        if (matched) {
            std::printf("LL Dispatch=%s Combine=%s, two launches\n", kDispatchName, kCombineName);
            std::printf("  Dispatch/Recv %u blocks x %u threads, %u blocks per cluster\n",
                        std::max(round.info.dispatch_ctas, round.info.recv_ctas),
                        dispatch_launch.threads, dispatch_launch.cluster_ctas);
            std::printf("  Return/Combine %u blocks x %u threads, %u blocks per cluster\n",
                        std::max(round.info.return_ctas, round.info.combine_ctas),
                        combine_launch.threads, combine_launch.cluster_ctas);
            if constexpr (kAutoCombine) {
                std::printf("  AUTO uses %d tokens per rank, capacity %d and threshold %s\n",
                            kTokens, 2 * kTokens, std::getenv("NCCL_EP_COMBINE_LSA_1SIDED_THRESH"));
            }
            std::printf("  Dynamic shared memory per block: %zu bytes Dispatch/Recv, %zu bytes Return/Combine\n",
                        dispatch_shared, combine_shared);
            std::printf("  Host API   %.2f us total, %.2f us Dispatch, %.2f us Combine\n",
                        host_us, host_phases[0], host_phases[1]);
            std::printf("  Device API %.2f us total, %.2f us Dispatch/Recv, %.2f us Return/Combine/Release\n",
                        folded_us, folded_phases[0], folded_phases[1]);
        } else {
            std::printf("DeepSeek-V3 MoE shape, LL rank-major, %d BF16 tokens/rank, hidden %d, top-%d, "
                        "%d routed experts, %d NVLink ranks\n", kTokens, DeviceBenchRoundTrip::kHidden,
                        DeviceBenchRoundTrip::kTopK, DeviceBenchRoundTrip::kExperts, kRanks);
            std::printf("Dispatch + combine, CUDA Graph replay (slowest rank's mean)\n");
            std::printf("  Host API   %.2f us (Dispatch selection: %s, Combine selection: %s)\n", host_us,
                        dispatch_selection.c_str(), combine_selection.c_str());
            std::printf("  Device Dispatch=%s Combine=%s, including wave release\n", kDispatchName, kCombineName);
            std::printf("  Device API %.2f us (one launch)\n", single_us);
            std::printf("  Device API %.2f us (two launches)\n", folded_us);
            std::printf("  Device API %.2f us (separate role launches)\n", split_us);
            std::printf("  Host phases   %.2f us Dispatch, %.2f us Combine\n", host_phases[0], host_phases[1]);
            std::printf("  Device phases %.2f us Dispatch/Recv, %.2f us Return/Combine/Release\n",
                        folded_phases[0], folded_phases[1]);
            std::printf("  Device geometry %u threads, %u Dispatch, %u Recv, %u Return, %u Combine CTAs\n",
                        round.info.threads_per_cta, round.info.dispatch_ctas, round.info.recv_ctas,
                        round.info.return_ctas, round.info.combine_ctas);
        }
    }

    round.release();
    host.release();
    BENCH_CHECK(ncclCommDestroy(comm));
}

} // namespace

int main(int argc, char* argv[]) {
    MPICHECK(MPI_Init(&argc, &argv));
    int rank = 0;
    int ranks = 0;
    MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &ranks));

    const bool matched = argc == 1 || (argc == 2 && std::strcmp(argv[1], "--device-api-matched") == 0);
    const bool ablation = argc == 2 && std::strcmp(argv[1], "--device-api") == 0;
    if (!matched && !ablation) {
        const bool help = argc == 2 && std::strcmp(argv[1], "--help") == 0;
        if (rank == 0) {
            std::fprintf(help ? stdout : stderr,
                         "Usage: %s [--device-api-matched | --device-api]\n"
                         "  --device-api-matched  Compare Host and Device at matched geometry (default).\n"
                         "  --device-api          Compare single, two-phase and separate role launches.\n",
                         argv[0]);
        }
        MPICHECK(MPI_Finalize());
        return help ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    runDeviceApiBench(rank, ranks, matched);
    MPICHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
