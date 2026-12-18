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
    ep_device_example::require(local_size == ep_device_example::kRanks, "ep_device_bench requires two ranks on one node");
    int devices = 0;
    BENCH_CHECK(cudaGetDeviceCount(&devices));
    ep_device_example::require(devices > 0, "ep_device_bench needs a visible GPU on each rank");
    return devices == 1 ? 0 : local_rank;
}

using DeviceBenchRoundTrip = ep_device_example::RoundTrip<7168, 8, 256>;
using DeviceBenchRelease = nccl_ep::warp_group<0, 1, 15>;

constexpr int kDeviceBenchThreads = 128;

__device__ __forceinline__ bool lastSuccessfulWorker(int* first_error, unsigned workers) {
    __syncthreads();
    if (threadIdx.x < warpSize) {
        bool retire = false;
        if (threadIdx.x == 0) {
            cuda::atomic_ref<int, cuda::thread_scope_device> arrived(first_error[ep_device_example::kReleaseArrivals]);
            if (arrived.fetch_add(1, cuda::memory_order_acq_rel) == static_cast<int>(workers) - 1) {
                arrived.store(0, cuda::memory_order_relaxed);
                retire = first_error[1] == ncclSuccess;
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
            sent = ncclEpDevDispatch<kHidden, kTopK, int32_t, true>(&handle, nullptr, nullptr, worker);
            recordDeviceError<NCCL_EP_DEV_DISPATCH>(first_error, sent);
        }
        cooperative_groups::this_grid().sync();
        if (blockIdx.x < recv_ctas) {
            const auto received = ncclEpDevRecv<kHidden, kTopK, int32_t, true>(&handle, nullptr, worker);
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
        const auto release = [&] {
            const auto result = ncclEpDevReleaseMetadata<DeviceBenchRelease>(&handle);
            if (result != ncclSuccess && threadIdx.x == 0) {
                atomicCAS(first_error + 1, static_cast<int>(ncclSuccess), static_cast<int>(result));
            }
        };
#ifndef NCCL_EP_DEVICE_API_DEBUG
        // The channel handoff covers every sender when all Return workers enter Combine.
        if (return_ctas <= combine_ctas) {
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

static void launchDeviceBenchKernel(const void* regular, const void* medium, const void* large,
                                    unsigned ctas, unsigned threads,
                                    void** args, size_t shared, cudaStream_t stream, unsigned cluster_ctas) {
    const void* kernel = large;
    if (threads <= kDeviceBenchThreads) {
        kernel = regular;
    } else if (threads <= 512) {
        kernel = medium;
    }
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

template <int Threads>
static void configureDeviceBenchKernels(DeviceBenchRoundTrip& round, size_t dispatch_shared,
                                        size_t combine_shared, unsigned cluster_ctas, bool matched) {
    const auto& plan = round.info;
    const auto dispatch_ctas = std::max(plan.dispatch_ctas, plan.recv_ctas);
    const auto combine_ctas = std::max(plan.return_ctas, plan.combine_ctas);
    using ep_device_example::prepareCooperativeKernel;
    prepareCooperativeKernel(reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::Dispatch, Threads, 1>),
                             dispatch_ctas, plan.threads_per_cta, dispatch_shared, cluster_ctas);
    prepareCooperativeKernel(reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::Combine, Threads, 1>),
                             combine_ctas, plan.threads_per_cta, combine_shared, cluster_ctas);
    if (!matched) {
        round.prepareSeparateLaunches();
        prepareCooperativeKernel(reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, Threads, 1>),
                                 dispatch_ctas + combine_ctas, plan.threads_per_cta,
                                 std::max(dispatch_shared, combine_shared), 1);
    }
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
                                   unsigned cluster_ctas, size_t shared) {
    unsigned send_ctas = DispatchPhase ? round.info.dispatch_ctas : round.info.return_ctas;
    unsigned receive_ctas = DispatchPhase ? round.info.recv_ctas : round.info.combine_ctas;
    constexpr auto phase = DispatchPhase ? BenchPhase::Dispatch : BenchPhase::Combine;
    auto& info = round.info;
    void* args[] = {&handle, &round.first_error, &info.dispatch_ctas, &info.recv_ctas,
                    &info.return_ctas, &info.combine_ctas};
    // Receivers can wait on other CTAs in this launch.
    launchDeviceBenchKernel(
        reinterpret_cast<const void*>(runDeviceBenchPhase<phase, kDeviceBenchThreads, 1>),
        reinterpret_cast<const void*>(runDeviceBenchPhase<phase, 512, 1>),
        reinterpret_cast<const void*>(runDeviceBenchPhase<phase, 1024, 1>),
        std::max(send_ctas, receive_ctas), round.info.threads_per_cta, args, shared, round.stream, cluster_ctas);
}

static void launchDeviceBenchWave(DeviceBenchRoundTrip& round, ncclEpDevHandle_t& handle, size_t shared) {
    auto& info = round.info;
    void* args[] = {&handle, &round.first_error, &info.dispatch_ctas, &info.recv_ctas,
                    &info.return_ctas, &info.combine_ctas};
    const unsigned ctas = std::max(info.dispatch_ctas, info.recv_ctas) +
                          std::max(info.return_ctas, info.combine_ctas);
    launchDeviceBenchKernel(
        reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, kDeviceBenchThreads, 1>),
        reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, 512, 1>),
        reinterpret_cast<const void*>(runDeviceBenchPhase<BenchPhase::RoundTrip, 1024, 1>),
        ctas, round.info.threads_per_cta, args, shared, round.stream, 1);
}

static double measureDeviceApiCase(
    DeviceBenchRoundTrip& round, const std::function<void()>& dispatch, const std::function<void()>& combine,
    bool device_path, std::array<double, 2>* phase_us) {
    constexpr float kIdentitySum = ep_device_example::kRanks;
    constexpr size_t kBytes = DeviceBenchRoundTrip::kBytes;
    constexpr int kWarmup = 10;
    constexpr int kIterations = 50;
    // Capture before the first exchange. A cold Host JIT cache can hold
    // one rank in compilation while another is polling for arrivals.
    // Join ranks after instantiation and warm up the same graph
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

static void runDeviceApiBench(int rank, int ranks, bool matched) {
    using namespace ep_device_example;
    require(ranks == kRanks, "ep_device_bench requires exactly two MPI ranks");
    const int gpu = deviceBenchGpu();
    BENCH_CHECK(cudaSetDevice(gpu));
    ncclEpDevHandleConfig_t device_config = NCCL_EP_DEV_HANDLE_CONFIG_INIT;
    size_t host_combine_shared = 0;
    unsigned cluster_ctas = 1;
    if (matched) {
        // Reuse the Host LL launch calculation. Dispatch and Combine must
        // agree on the CTA width because the Device handle shares it.
        int sms = 0;
        int max_smem = 0;
        BENCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu));
        BENCH_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, gpu));
        constexpr int experts = DeviceBenchRoundTrip::kExperts;
        constexpr int warp_size = nccl_ep::ll::combine_smem::kWarpSize;
        const unsigned ctas = nccl_ep::ll::llGeneralGridCtas(experts, sms);
        const int groups = nccl_ep::ceil_div(experts, static_cast<int>(ctas));
        const int warps_per_group = warp_size / groups;
        const auto shape = nccl_ep::ll::choose_combine_smem_config(
            DeviceBenchRoundTrip::kHidden, ncclBfloat16, NCCL_EP_COMB_QUANT_NONE,
            groups, warps_per_group, false, max_smem);
        require(shape.feasible && shape.num_warps == groups * warps_per_group,
                "Host Dispatch and Combine require different CTA widths on this GPU");
        host_combine_shared = shape.dynamic_smem_bytes;
        cluster_ctas = ctas % 2 == 0 ? 2 : 1;
        const auto budget = std::to_string(ctas);
        require(setenv("NCCL_EP_DISPATCH_SMS", budget.c_str(), 1) == 0 &&
                    setenv("NCCL_EP_COMBINE_SMS", budget.c_str(), 1) == 0 &&
                    setenv("NCCL_EP_DISPATCH_LSA", "universal", 1) == 0 &&
                    setenv("NCCL_EP_COMBINE_LSA", "universal", 1) == 0 &&
                    setenv("NCCL_EP_LL_CFT", "0", 1) == 0 &&
                    setenv("NCCL_EP_LL_HIER_DISPATCH", "0", 1) == 0,
                "Cannot select Universal STORE with matched SM budgets");
        device_config.threads_per_cta = shape.num_warps * warp_size;
        device_config.dispatch_ctas = ctas;
        device_config.recv_ctas = ctas;
        device_config.return_ctas = ctas;
        device_config.combine_ctas = ctas;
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
    host.setup(matched ? device_config.dispatch_ctas : NCCL_EP_AUTO);
    const bool override_selection = !matched && (dispatch_selection != "universal" || combine_selection != "universal");
    if (override_selection) {
        require(setenv("NCCL_EP_DISPATCH_LSA", "universal", 1) == 0 &&
                    setenv("NCCL_EP_COMBINE_LSA", "universal", 1) == 0,
                "Cannot select Universal STORE for the Device launch comparison");
    }
    DeviceBenchRoundTrip round{comm, rank};
    round.setup(matched ? device_config.dispatch_ctas : NCCL_EP_AUTO);
    round.prepareDevice(device_config);
    const size_t dispatch_shared = deviceBenchPhaseShared<true>(round);
    ncclEpDevWarpGroupConfig_t release{};
    release.first_warp = DeviceBenchRelease::first_warp;
    release.num_warps = DeviceBenchRelease::num_warps;
    release.barrier_base = DeviceBenchRelease::barrier_base;
    release.threads_per_cta = round.info.threads_per_cta;
    BENCH_CHECK(ncclEpQueryDevGeometry(round.parent, round.device, NCCL_EP_DEV_RELEASE, &release));
    size_t combine_shared = std::max(deviceBenchPhaseShared<false>(round), release.shared_memory_bytes);
    if (matched) {
        require(round.info.threads_per_cta == device_config.threads_per_cta &&
                    round.info.dispatch_ctas == device_config.dispatch_ctas &&
                    round.info.recv_ctas == device_config.recv_ctas &&
                    round.info.return_ctas == device_config.return_ctas &&
                    round.info.combine_ctas == device_config.combine_ctas,
                "Universal STORE did not honor the matched Device geometry");
        require(dispatch_shared == 0 && combine_shared <= host_combine_shared,
                "Universal STORE Device shared memory exceeds the matched Host launch budget");
        combine_shared = host_combine_shared;
    }
    const size_t max_shared = std::max(dispatch_shared, combine_shared);
    if (round.info.threads_per_cta <= kDeviceBenchThreads) {
        configureDeviceBenchKernels<kDeviceBenchThreads>(round, dispatch_shared, combine_shared, cluster_ctas, matched);
    } else if (round.info.threads_per_cta <= 512) {
        configureDeviceBenchKernels<512>(round, dispatch_shared, combine_shared, cluster_ctas, matched);
    } else {
        configureDeviceBenchKernels<1024>(round, dispatch_shared, combine_shared, cluster_ctas, matched);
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
        launchDeviceBenchPhase<true>(round, descriptor, cluster_ctas, dispatch_shared);
    };
    const auto device_combine_phase = [&] {
        launchDeviceBenchPhase<false>(round, descriptor, cluster_ctas, combine_shared);
    };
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
            std::printf("Universal STORE, two launches, %u blocks x %u threads, %u blocks per cluster\n",
                        round.info.dispatch_ctas, round.info.threads_per_cta, cluster_ctas);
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
            std::printf("  Device API %.2f us (general STORE, one launch including wave release)\n", single_us);
            std::printf("  Device API %.2f us (general STORE, two launches including wave release)\n", folded_us);
            std::printf("  Device API %.2f us (general STORE, separate role launches including wave release)\n", split_us);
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
