/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

// This example and the matched benchmark use whole-wave Return without tiles.
#define NCCL_EP_DEV_RECV_OUTPUTS 0
#define NCCL_EP_DEV_STREAMING (1ull << NCCL_EP_DEV_STREAMING_OFF)
#ifndef NCCL_EP_CUTE_LL_DISPATCH_ALGOS
#define NCCL_EP_CUTE_LL_DISPATCH_ALGOS (1ull << NCCL_EP_DEV_DISPATCH_ALGO_GENERAL)
#endif
#ifndef NCCL_EP_DEV_COMBINE_ALGOS
#define NCCL_EP_DEV_COMBINE_ALGOS (1ull << NCCL_EP_DEV_COMBINE_ALGO_GENERAL)
#endif
#define NCCL_EP_CUTE_STORE_LAYOUTS (1ull << NCCL_EP_LAYOUT_RANK_MAJOR)
#define NCCL_EP_CUTE_STORE_DISPATCH_TYPES (1ull << NCCL_EP_DEV_ROW_BF16)
#define NCCL_EP_CUTE_STORE_RETURN_TYPES (1ull << NCCL_EP_DEV_ROW_BF16)
#define NCCL_EP_CUTE_STORE_DISPATCH_RECIPES (1ull << NCCL_EP_DISP_QUANT_NONE)
#define NCCL_EP_CUTE_STORE_COMBINE_RECIPES (1ull << NCCL_EP_COMB_QUANT_NONE)
#define NCCL_EP_CUTE_STORE_WEIGHT_TYPES (1ull << NCCL_EP_DEV_ROW_FP32)
#include <nccl_ep_device.cuh>

namespace ep_device_example {

constexpr bool kTwoSidedCombine =
    NCCL_EP_DEV_COMBINE_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED);
constexpr bool kOneSidedCombine =
    NCCL_EP_DEV_COMBINE_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED);
constexpr bool kAutoCombine =
    NCCL_EP_DEV_COMBINE_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO);
constexpr bool kPullCapable = kOneSidedCombine || kAutoCombine;
constexpr bool kLamportCombine =
    NCCL_EP_DEV_COMBINE_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT);
constexpr bool kCftCombine =
    NCCL_EP_DEV_COMBINE_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_COMBINE_ALGO_CFT_RM);
constexpr auto kCombineAlgo = [] {
    if (kAutoCombine) {
        return NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO;
    }
    if (kOneSidedCombine) {
        return NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED;
    }
    if (kCftCombine) {
        return NCCL_EP_DEV_COMBINE_ALGO_CFT_RM;
    }
    if (kLamportCombine) {
        return NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT;
    }
    return kTwoSidedCombine ? NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED : NCCL_EP_DEV_COMBINE_ALGO_GENERAL;
}();
static_assert(NCCL_EP_DEV_COMBINE_ALGOS == NCCL_EP_DEV_BIT(kCombineAlgo));
constexpr const char* kCombineName = [] {
    switch (kCombineAlgo) {
        case NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO: return "auto";
        case NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED: return "1sided";
        case NCCL_EP_DEV_COMBINE_ALGO_CFT_RM: return "cft_counted";
        case NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT: return "lamport";
        case NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED: return "2sided";
        default: return "universal";
    }
}();
constexpr bool kSimtDispatch =
    NCCL_EP_CUTE_LL_DISPATCH_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT);
constexpr bool kTmaDispatch =
    NCCL_EP_CUTE_LL_DISPATCH_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA);
static_assert(!kPullCapable || kSimtDispatch || kTmaDispatch, "Pull requires SIMT or TMA Dispatch");
constexpr bool kGeneralCftDispatch =
    NCCL_EP_CUTE_LL_DISPATCH_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT);
// A direct-output CFT group may select a different sender on each rank.
constexpr auto kDirectCftAlgos = NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA) |
                                  NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT);
constexpr bool kDirectCft = NCCL_EP_CUTE_LL_DISPATCH_ALGOS == kDirectCftAlgos;
constexpr bool kHierarchicalDispatch =
    NCCL_EP_CUTE_LL_DISPATCH_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL);
static_assert(!kHierarchicalDispatch || kCombineAlgo == NCCL_EP_DEV_COMBINE_ALGO_GENERAL,
              "Hierarchical Dispatch uses Universal Combine across GIN peers");
#ifdef NCCL_EP_DEVICE_API_DEBUG
constexpr bool kOrderedCalls = false;
#else
constexpr bool kOrderedCalls =
    !kDirectCft || kLamportCombine || kCftCombine;
#endif
constexpr bool kOrderedLamport = kOrderedCalls && kLamportCombine;
constexpr bool kDirectOutput = kPullCapable || kDirectCft;
constexpr bool kLsaCftDispatch =
    kDirectCft || NCCL_EP_CUTE_LL_DISPATCH_ALGOS == NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA);
constexpr bool kCftDispatch = kGeneralCftDispatch || kLsaCftDispatch;
constexpr auto kDispatchAlgo = [] {
    if (kHierarchicalDispatch) {
        return NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL;
    }
    if (kLsaCftDispatch) {
        return NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA;
    }
    if (kGeneralCftDispatch) {
        return NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT;
    }
    if (kTmaDispatch) {
        return NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA;
    }
    return kSimtDispatch ? NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT : NCCL_EP_DEV_DISPATCH_ALGO_GENERAL;
}();
static_assert(kDirectCft || NCCL_EP_CUTE_LL_DISPATCH_ALGOS == NCCL_EP_DEV_BIT(kDispatchAlgo));
constexpr const char* kDispatchName = [] {
    if (kHierarchicalDispatch) {
        return "hierarchical";
    }
    if (kCftDispatch) {
        return kLsaCftDispatch ? "lsa-cft" : "general-cft";
    }
    if (kTmaDispatch) {
        return "tma";
    }
    return kSimtDispatch ? "simt" : "universal";
}();
constexpr int kRanks = 2;
constexpr int kTokens = 32;
constexpr int kReleaseArrivals = 2;

inline void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", what);
        std::exit(EXIT_FAILURE);
    }
}

inline void check(cudaError_t result, const char* what) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

inline void check(ncclResult_t result, const char* what) {
    if (result != ncclSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, ncclGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

// Check the final kernel, including register use and dynamic shared memory,
// before any cooperative launch or graph capture.
inline void prepareCooperativeKernel(const void* kernel, unsigned ctas, unsigned threads, size_t shared,
                                     unsigned cluster_ctas) {
    require(ctas && threads && cluster_ctas && ctas % cluster_ctas == 0, "Invalid cooperative grid geometry");
    if (shared > 48 * 1024) {
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)),
              "set cooperative kernel shared-memory limit");
    }
    if (cluster_ctas > 1) {
        cudaLaunchAttribute cluster{};
        cluster.id = cudaLaunchAttributeClusterDimension;
        cluster.val.clusterDim.x = cluster_ctas;
        cluster.val.clusterDim.y = 1;
        cluster.val.clusterDim.z = 1;
        cudaLaunchConfig_t launch{dim3(ctas), dim3(threads), shared, nullptr, &cluster, 1};
        int clusters = 0;
        check(cudaOccupancyMaxActiveClusters(&clusters, kernel, &launch), "query active clusters");
        require(ctas / cluster_ctas <= static_cast<unsigned>(clusters), "Cooperative grid exceeds cluster capacity");
    } else {
        int gpu, sms, blocks;
        check(cudaGetDevice(&gpu), "get CUDA device");
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu), "query SM count");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared), "query active CTAs");
        require(ctas <= static_cast<unsigned>(blocks * sms), "Cooperative grid exceeds resident CTA capacity");
    }
}

struct Window {
    void* data = nullptr;
    ncclWindow_t handle = nullptr;

    void allocate(ncclComm_t comm, size_t bytes, int extra_flags) {
        check(ncclMemAlloc(&data, bytes), "allocate EP window");
        check(ncclCommWindowRegister(comm, data, bytes, &handle, NCCL_WIN_COLL_SYMMETRIC | extra_flags),
              "register EP window");
    }

    void release(ncclComm_t comm) {
        check(ncclCommWindowDeregister(comm, handle), "deregister EP window");
        check(ncclMemFree(data), "free EP window");
    }
};

template <size_t N>
ncclEpTensor_t tensor(void* data, ncclDataType_t type, size_t (&shape)[N]) {
    ncclEpTensor_t result = NCCL_EP_TENSOR_INIT;
    result.ndim = N;
    result.datatype = type;
    result.data = data;
    result.sizes = shape;
    return result;
}

// Choose a launch bound without changing the prepared CTA width.
template <typename Kernel>
inline const void* kernelForThreads(unsigned threads, Kernel kernel128, Kernel kernel512, Kernel kernel1024) {
    if (threads <= 128) {
        return reinterpret_cast<const void*>(kernel128);
    }
    if (threads <= 512) {
        return reinterpret_cast<const void*>(kernel512);
    }
    return reinterpret_cast<const void*>(kernel1024);
}

template <ncclEpDevOperation_t Operation>
__device__ __forceinline__ void recordDeviceError(int* first_error, ncclResult_t result) {
    constexpr bool kProducer = Operation == NCCL_EP_DEV_DISPATCH || Operation == NCCL_EP_DEV_RECV;
    // Ordered Lamport and checked hierarchical workers join before
    // returning a uniform status. The same leader counts this CTA.
    constexpr bool kLeaderReports = (kOrderedLamport || kHierarchicalDispatch) &&
        (Operation == NCCL_EP_DEV_RETURN || Operation == NCCL_EP_DEV_COMBINE);
    if (result != ncclSuccess && (!kLeaderReports || threadIdx.x == 0)) {
        atomicCAS(first_error + (kProducer ? 0 : 1), static_cast<int>(ncclSuccess), static_cast<int>(result));
    }
}

// The benchmark also measures one cooperative launch per operation.
template <ncclEpDevOperation_t Operation, int Hidden, int TopK, int Threads>
__global__ __launch_bounds__(Threads, 1) void runBenchmarkOperation(
    const ncclEpDevHandle_t* handle, int* first_error) {
    if constexpr (Operation != NCCL_EP_DEV_DISPATCH && Operation != NCCL_EP_DEV_RECV) {
        if (first_error[0] != ncclSuccess) {
            return;
        }
        if constexpr (Operation == NCCL_EP_DEV_RELEASE) {
            if (first_error[1] != ncclSuccess) {
                return;
            }
        }
    }
    const ncclEpDevWorker_t worker{static_cast<int>(blockIdx.x)};
    ncclResult_t result;
    if constexpr (Operation == NCCL_EP_DEV_DISPATCH) {
        result = ncclEpDevDispatch<Hidden, TopK, int32_t, !kHierarchicalDispatch>(handle, nullptr, nullptr, worker);
    } else if constexpr (Operation == NCCL_EP_DEV_RECV) {
        result = ncclEpDevRecv<Hidden, TopK, int32_t, !kHierarchicalDispatch>(handle, nullptr, worker);
    } else if constexpr (Operation == NCCL_EP_DEV_RETURN) {
        result = ncclEpDevReturn<Hidden, TopK, int32_t>(handle, nullptr, worker);
    } else if constexpr (Operation == NCCL_EP_DEV_COMBINE) {
        result = ncclEpDevCombine<Hidden, TopK, int32_t>(handle, nullptr, worker);
    } else {
        result = ncclEpDevReleaseMetadata(handle);
    }
    recordDeviceError<Operation>(first_error, result);
}

template <int Hidden, int TopK, int Experts, int Capacity = kTokens>
struct RoundTrip {
    static_assert(Capacity >= kTokens);
    static_assert(Experts % kRanks == 0 && TopK > 0 && TopK <= Experts);
    static constexpr int kHidden = Hidden;
    static constexpr int kTopK = TopK;
    static constexpr int kExperts = Experts;
    static constexpr int kCapacity = Capacity;
    static constexpr size_t kElements = kTokens * Hidden;
    static constexpr size_t kBytes = kElements * sizeof(__nv_bfloat16);
    static constexpr size_t kRouteEntries = kTokens * TopK;
    static constexpr size_t kWindowBytes = Capacity * Hidden * sizeof(__nv_bfloat16);
    static constexpr size_t kWeightEntries = Capacity * TopK;

    ncclComm_t comm;
    int rank;
    cudaStream_t stream = nullptr;
    ncclEpGroup_t group = nullptr;
    ncclEpHandle_t parent = nullptr;
    const ncclEpDevHandle_t* device = nullptr;
    ncclEpDevHandleInfo_t info = NCCL_EP_DEV_HANDLE_INFO_INIT;
    ncclEpDevWarpGroupConfig_t geometry[NCCL_EP_DEV_RELEASE + 1]{};
    Window input, received, output;
    int32_t* routes = nullptr;
    float* weights = nullptr;
    int32_t* recv_indices = nullptr;
    float* recv_weights = nullptr;
    int* first_error = nullptr;
    size_t token_shape[2]{kTokens, kHidden};
    size_t recv_shape[3]{kRanks, Capacity, kHidden};
    size_t route_shape[2]{kTokens, kTopK};
    size_t weight_shape[2]{Capacity, kTopK};
    size_t recv_route_shape[3]{kRanks, Capacity, kTopK};
    ncclEpTensor_t routing, input_tokens, recv_tokens, output_tokens, routing_weights, recv_idx, recv_weight;

    template <ncclEpDevOperation_t Operation>
    const void* roleKernel() const {
        return kernelForThreads(geometry[Operation].threads_per_cta,
                                runBenchmarkOperation<Operation, Hidden, TopK, 128>,
                                runBenchmarkOperation<Operation, Hidden, TopK, 512>,
                                runBenchmarkOperation<Operation, Hidden, TopK, 1024>);
    }

    void setup(unsigned max_sms = NCCL_EP_AUTO) {
        setup(max_sms, NCCL_EP_AUTO);
    }

    void setup(unsigned max_sms, size_t rdma_buffer_size) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream");
        ncclEpGroupConfig_t group_config = NCCL_EP_GROUP_CONFIG_INIT;
        group_config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
        group_config.max_num_sms = max_sms;
        group_config.rdma_buffer_size = rdma_buffer_size;
        group_config.num_experts = Experts;
        group_config.num_topk = kTopK;
        group_config.max_dispatch_tokens_per_rank = Capacity;
        group_config.max_token_bytes = kHidden * sizeof(__nv_bfloat16);
        group_config.zero_copy = kDirectOutput ? NCCL_EP_ZERO_COPY_ON : NCCL_EP_ZERO_COPY_OFF;
        check(ncclEpCreateGroup(&group, comm, &group_config), "create LL group");

        input.allocate(comm, kWindowBytes, 0);
        int receive_flags = 0;
#if CUDA_VERSION >= 13030 && defined(NCCL_WIN_CFT_COUNTED)
        if constexpr (kDirectCft) {
            receive_flags = NCCL_WIN_CFT_COUNTED;
        }
#else
        static_assert(!kDirectCft, "Direct CFT requires CUDA 13.3+ and NCCL headers with NCCL_WIN_CFT_COUNTED");
#endif
        received.allocate(comm, kRanks * kWindowBytes, receive_flags);
        output.allocate(comm, kWindowBytes, 0);
        check(cudaMalloc(&routes, kRouteEntries * sizeof(*routes)), "allocate routing indices");
        check(cudaMalloc(&weights, kWeightEntries * sizeof(*weights)), "allocate routing weights");
        check(cudaMalloc(&recv_indices, kRanks * kWeightEntries * sizeof(*recv_indices)), "allocate received indices");
        check(cudaMalloc(&recv_weights, kRanks * kWeightEntries * sizeof(*recv_weights)), "allocate received weights");
        check(cudaMalloc(&first_error, (kReleaseArrivals + 1) * sizeof(*first_error)), "allocate device status");
        routing = tensor(routes, ncclInt32, route_shape);
        routing_weights = tensor(weights, ncclFloat32, route_shape);
        input_tokens = tensor(input.data, ncclBfloat16, token_shape);
        recv_tokens = tensor(received.data, ncclBfloat16, recv_shape);
        if constexpr (kDirectOutput) {
            // Both paths dispatch directly into the registered receive rows.
            recv_tokens.data = nullptr;
            recv_tokens.win_hdl = received.handle;
        }
        output_tokens = tensor(output.data, ncclBfloat16, token_shape);
        recv_idx = tensor(recv_indices, ncclInt32, recv_route_shape);
        recv_weight = tensor(recv_weights, ncclFloat32, recv_route_shape);

        initializeInputs();
        check(ncclEpCreateHandle(&parent, group, NCCL_EP_LAYOUT_RANK_MAJOR, &routing, nullptr, nullptr, stream),
              "create routing handle");
    }

    void initializeInputs() {
        constexpr int kExpertsPerRank = Experts / kRanks;
        std::vector<int32_t> host_routes(kRouteEntries);
        for (int token = 0; token < kTokens; ++token) {
            for (int route = 0; route < TopK; ++route) {
                const int dst_rank = (rank + 1 + route) % kRanks;
                const int local_expert = (token * TopK + route / kRanks) % kExpertsPerRank;
                host_routes[token * TopK + route] = dst_rank * kExpertsPerRank + local_expert;
            }
        }
        std::vector<float> host_weights(kRouteEntries, 1.f);
        std::vector<__nv_bfloat16> host_tokens(kElements);
        for (size_t i = 0; i < host_tokens.size(); ++i) {
            host_tokens[i] = __float2bfloat16(inputValue(rank, i));
        }
        check(cudaMemcpyAsync(routes, host_routes.data(), kRouteEntries * sizeof(*routes), cudaMemcpyHostToDevice,
                              stream), "copy routing indices");
        check(cudaMemcpyAsync(weights, host_weights.data(), kRouteEntries * sizeof(*weights), cudaMemcpyHostToDevice,
                              stream), "copy routing weights");
        check(cudaMemcpyAsync(input.data, host_tokens.data(), kBytes, cudaMemcpyHostToDevice, stream), "copy tokens");
        check(cudaMemsetAsync(first_error, 0, (kReleaseArrivals + 1) * sizeof(*first_error), stream),
              "clear device status");
        check(cudaStreamSynchronize(stream), "finish input setup");
    }

    static float inputValue(int rank, size_t element) {
        return 1.f + 16.f * rank + (element / Hidden) % 13 + (element % 8) * 0.125f;
    }

    void prepareDevice(ncclEpDevHandleConfig_t config = NCCL_EP_DEV_HANDLE_CONFIG_INIT) {
        config.hidden = kHidden;
        config.dispatch_in_window = input.handle;
        config.dispatch_in_window_bytes = kWindowBytes;
        config.recv_out_window = received.handle;
        config.recv_out_window_bytes = kRanks * kWindowBytes;
        // One wave can return the expert output in place.
        config.return_in_window = received.handle;
        config.return_in_window_bytes = kRanks * kWindowBytes;
        config.combine_out_window = output.handle;
        config.combine_out_window_bytes = kWindowBytes;
        // Preparation describes the full capacity. Host Dispatch uses the
        // active prefix of the same weights with the routing tensor's shape.
        auto device_weights = tensor(weights, ncclFloat32, weight_shape);
        config.topk_weights = &device_weights;
        config.recv_topk_idx = &recv_idx;
        config.recv_topk_weights = &recv_weight;
        check(ncclEpPrepareDevHandle(&device, parent, &config, stream), "prepare device handle");
        check(ncclEpGetDevHandleInfo(parent, device, &info), "get device handle info");
        require((info.has_fabric_peers != 0) == kHierarchicalDispatch,
                "Prepared transport differs from the compiled Dispatch topology");
        const bool compact = kDirectCft && info.dispatch_algo == NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT;
        require((compact || info.dispatch_algo == kDispatchAlgo) &&
                    info.num_tokens == token_shape[0] && info.max_tokens_per_rank == Capacity &&
                    info.combine_algo == kCombineAlgo &&
                    info.hidden == Hidden && info.topk == TopK && info.routing_index_bytes == sizeof(int32_t) &&
                    info.layout == NCCL_EP_LAYOUT_RANK_MAJOR && info.rank_role == NCCL_EP_DEV_RANK_ROLE_EP &&
                    info.dispatch_quant == NCCL_EP_DISP_QUANT_NONE && info.combine_quant == NCCL_EP_COMB_QUANT_NONE &&
                    info.dispatch_in_datatype == ncclBfloat16 && info.return_in_datatype == ncclBfloat16 &&
                    info.combine_out_datatype == ncclBfloat16 && info.dispatch_zero_copy == kDirectOutput &&
                    info.dispatch_records_dst == kPullCapable &&
                    info.streaming == NCCL_EP_DEV_STREAMING_OFF && info.recv_tile_tokens == 0 &&
                    info.recv_out_policy == NCCL_EP_DEV_RECV_OUT_CONTIGUOUS && info.waves_in_flight == 1,
                "Prepared handle does not match the compiled single-wave rank-major configuration");
        for (int op = NCCL_EP_DEV_DISPATCH; op <= NCCL_EP_DEV_RELEASE; ++op) {
            check(ncclEpQueryDevGeometry(parent, device, static_cast<ncclEpDevOperation_t>(op), &geometry[op]),
                  "query device role geometry");
        }
    }

    template <ncclEpDevOperation_t Operation>
    void configureRole(unsigned workers) {
        const auto& role = geometry[Operation];
        prepareCooperativeKernel(roleKernel<Operation>(), workers, role.threads_per_cta, role.shared_memory_bytes, 1);
    }

    void prepareSeparateLaunches() {
        configureRole<NCCL_EP_DEV_DISPATCH>(info.dispatch_ctas);
        configureRole<NCCL_EP_DEV_RECV>(info.recv_ctas);
        configureRole<NCCL_EP_DEV_RETURN>(info.return_ctas);
        configureRole<NCCL_EP_DEV_COMBINE>(info.combine_ctas);
        configureRole<NCCL_EP_DEV_RELEASE>(1);
    }

    template <ncclEpDevOperation_t Operation>
    void launch(unsigned workers) {
        const auto& launch_geometry = geometry[Operation];
        void* arguments[]{&device, &first_error};
        check(cudaLaunchCooperativeKernel(roleKernel<Operation>(), workers, launch_geometry.threads_per_cta,
                                          arguments, launch_geometry.shared_memory_bytes, stream),
              "launch device EP role");
    }

    void dispatchDevice() {
        launch<NCCL_EP_DEV_DISPATCH>(info.dispatch_ctas);
        launch<NCCL_EP_DEV_RECV>(info.recv_ctas);
    }

    void combineDevice() {
        launch<NCCL_EP_DEV_RETURN>(info.return_ctas);
        launch<NCCL_EP_DEV_COMBINE>(info.combine_ctas);
        launch<NCCL_EP_DEV_RELEASE>(1);
    }

    void checkDeviceStatus() {
        int status[2]{};
        check(cudaMemcpy(status, first_error, sizeof(status), cudaMemcpyDeviceToHost), "read device status");
        check(static_cast<ncclResult_t>(status[0]), "device Dispatch/Recv");
        check(static_cast<ncclResult_t>(status[1]), "device Return/Combine");
        checkDeviceAsyncError();
    }

    void checkDeviceAsyncError() {
        int status = 0;
        check(ncclEpGetAsyncError(group, &status), "poll device EP error");
        require(status == 0, "Device EP reported an asynchronous error");
    }

    void validate(float scale) {
        std::vector<__nv_bfloat16> result(kElements);
        check(cudaMemcpy(result.data(), output.data, kBytes, cudaMemcpyDeviceToHost), "read combined tokens");
        for (size_t i = 0; i < token_shape[0] * kHidden; ++i) {
            const float expected = scale * inputValue(rank, i);
            const float actual = __bfloat162float(result[i]);
            if (actual != expected) {
                std::fprintf(stderr, "Rank %d output element %zu: expected %g, got %g\n", rank, i, expected, actual);
                std::exit(EXIT_FAILURE);
            }
        }
    }

    void release() {
        check(ncclEpHandleDestroy(parent), "destroy EP handle");
        check(ncclEpGroupDestroy(group), "destroy EP group");
        output.release(comm);
        received.release(comm);
        input.release(comm);
        check(cudaFree(first_error), "free device status");
        check(cudaFree(recv_weights), "free received weights");
        check(cudaFree(recv_indices), "free received indices");
        check(cudaFree(weights), "free routing weights");
        check(cudaFree(routes), "free routing indices");
        check(cudaStreamDestroy(stream), "destroy CUDA stream");
    }
};

} // namespace ep_device_example
