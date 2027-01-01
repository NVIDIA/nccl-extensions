/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

// Included by the four-rank public LL lifecycle test after its bootstrap.
#include <cuda_fp16.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <tuple>
#include <type_traits>
#include <vector>
#include "../device/jit/ll_dispatch_jit.cuh"

// NCCL headers before 2.32 lack the counted-window flag. These tests only run with NCCL_EP_LL_CFT=1, which such a
// build rejects, so let them compile with no flag.
#ifndef NCCL_WIN_CFT_COUNTED
#define NCCL_WIN_CFT_COUNTED 0
#endif

namespace cft_rm_combine {

constexpr int kCftExperts = 32;
constexpr int kCftLocalExperts = kCftExperts / kRequiredRanks;
constexpr int kCftTopK = 4;
constexpr int kCftReuseRounds = 4;
constexpr int kCftHistoryDepth = 6 * kRequiredRanks; // Saved outputs per layer.
constexpr int kCftReuseDepth = 16; // Combines per eager loop and per captured graph, without redispatch.
constexpr int kCftReuseReplays = 3;
constexpr int kCftPairRounds = 4; // D(A), D(B), C(A), C(B) rounds.
static_assert(kCftReuseDepth <= kCftHistoryDepth && kCftPairRounds + 1 <= kCftHistoryDepth,
              "every output a reuse check reads must fit in the layer history");

template <typename T> __host__ __device__ T cftCast(float value) {
    if constexpr (std::is_same_v<T, float>) return value;
    else if constexpr (std::is_same_v<T, __half>) return __float2half_rn(value);
    else return __float2bfloat16_rn(value);
}

template <typename T> __host__ __device__ float cftFloat(T value) {
    if constexpr (std::is_same_v<T, float>) return value;
    else if constexpr (std::is_same_v<T, __half>) return __half2float(value);
    else return __bfloat162float(value);
}

__host__ __device__ inline float cftInputValue(int home, int token, int hidden) {
    return (home * 17 + token * 3 + hidden % 13) * .25f;
}

__host__ __device__ inline float cftExpertValue(float input, int expert, int iteration) {
    return input + .5f * (expert + 1) + .25f * (iteration + 1);
}

__global__ void cftDelay(unsigned long long cycles) {
    const auto start = clock64();
    while (clock64() - start < cycles) {}
}

template <typename T, int kHidden> __global__ void cftFillInput(T* input, int tokens, int home) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tokens * kHidden; i += gridDim.x * blockDim.x)
        input[i] = cftCast<T>(cftInputValue(home, i / kHidden, i % kHidden));
}

// Replay round of a captured graph: a device word that the kernels of the graph read and its last kernel
// advances, so every replay sends its own values and saves its own result without a host call in between.
// Every token of a round holds the same row, cftInputValue with the round in the place of the token.
template <typename T, int kHidden> __global__ void cftFillRoundInput(T* input, int tokens, int home, const int* round) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tokens * kHidden; i += gridDim.x * blockDim.x)
        input[i] = cftCast<T>(cftInputValue(home, *round, i % kHidden));
}

template <typename T> __global__ void cftSaveRound(const T* values, T* history, int elements, const int* round) {
    T* const saved = history + static_cast<size_t>(*round) * elements;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x)
        saved[i] = values[i];
}

__global__ void cftNextRound(int* round) { ++*round; }

template <typename T, int kHidden, typename InputT> __global__ void cftRankMajorOutputs(
    const InputT* input, T* output, const int32_t* counts, const int32_t* experts,
    const float* weights, int top_k, int capacity, int iteration) {
    const int home = blockIdx.x;
    for (int slot = 0; slot < counts[home]; ++slot) {
        const size_t row = static_cast<size_t>(home) * capacity + slot;
        for (int h = threadIdx.x; h < kHidden; h += blockDim.x) {
            float sum = 0.f;
            for (int j = 0; j < top_k; ++j) {
                const int expert = experts[row * top_k + j];
                if (expert < 0) continue;
                // Match the expert-output dtype before the caller's local RM reduction.
                const T value = cftCast<T>(cftExpertValue(cftFloat(input[row * kHidden + h]), expert, iteration));
                sum += weights[row * top_k + j] * cftFloat(value);
            }
            output[row * kHidden + h] = cftCast<T>(sum);
        }
    }
}

struct CftWindow {
    void* base = nullptr;
    ncclWindow_t handle{};
    ~CftWindow() {
        if (handle != ncclWindow_t{}) EXPECT_EQ(ncclCommWindowDeregister(g_comm, handle), ncclSuccess);
        if (base != nullptr) EXPECT_EQ(ncclMemFree(base), ncclSuccess);
    }
};

struct CftLayer {
    LayerState base;
    ncclEpGroup_t group = nullptr;
    int tokens = 0;
    int capacity = 0;
    // max_num_tokens of the routing updates. NCCL_EP_AUTO: the step bound is the group capacity, which the
    // tests make the layer's capacity. An explicit bound is the layer's capacity: it is the receive pitch.
    int bound = NCCL_EP_AUTO;
    int route_mode = 0;
    void* expert_output = nullptr;
    ncclEpTensor_t* expert_tensor = nullptr;
    int32_t* recv_experts = nullptr;
    float* recv_weights = nullptr;
    ncclEpTensor_t* recv_expert_tensor = nullptr;
    ncclEpTensor_t* recv_weight_tensor = nullptr;
    void* history = nullptr;

    ~CftLayer() {
        destroy_layer(base);
        if (expert_tensor) ncclEpTensorDestroy(expert_tensor);
        if (recv_expert_tensor) ncclEpTensorDestroy(recv_expert_tensor);
        if (recv_weight_tensor) ncclEpTensorDestroy(recv_weight_tensor);
        if (expert_output) cudaFree(expert_output);
        if (recv_experts) cudaFree(recv_experts);
        if (recv_weights) cudaFree(recv_weights);
        if (history) cudaFree(history);
    }
};

struct CftGroup {
    ncclEpGroup_t value = nullptr;
    ~CftGroup() { if (value) ncclEpGroupDestroy(value); }
};

__host__ __device__ int cftRoute(int token, int j, int mode) {
    if (mode == 2) {
        // Rank 3 first appears at j=7, so its return uses the final top-k slot.
        return j == 7 ? 3 * kCftLocalExperts + token % kCftLocalExperts : kCftLocalExperts + j;
    }
    if (mode == 1 || mode == 3) {
        return mode * kCftLocalExperts + j; // Four expert rows per home token, all on rank `mode`.
    }
    constexpr int spread[] = {kCftLocalExperts, kCftLocalExperts + 1, 2 * kCftLocalExperts, 0};
    return j == 1 && token % 2 ? -1 : spread[j];
}

float cftWeight(int j) {
    if (j >= kCftTopK) {
        return .125f;
    }
    constexpr float weights[] = {.5f, -.25f, .125f, .625f};
    return weights[j];
}

__global__ void cftFillRoutes(int64_t* routes, int tokens, int top_k, int mode) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < tokens * top_k; i += gridDim.x * blockDim.x) {
        routes[i] = cftRoute(i / top_k, i % top_k, mode);
    }
}

// Reroute in stream order, with no host sync, so that it can run inside a skewed sequence.
void cftUpdateRoutesOnStream(CftLayer& layer, int mode) {
    layer.route_mode = mode;
    if (layer.tokens != 0) {
        cftFillRoutes<<<1, 128, 0, g_stream>>>(layer.base.d_topk, layer.tokens, layer.base.top_k, mode);
        CUDA_ASSERT(cudaGetLastError());
    }
    ncclEpHandleUpdateConfig_t update = NCCL_EP_HANDLE_UPDATE_CONFIG_INIT;
    update.max_num_tokens = layer.bound;
    NCCL_ASSERT(ncclEpUpdateHandleEx(layer.base.handle, layer.base.topk, nullptr, &update, g_stream));
}

// Rebind the layer's routes with step bound `bound`. The bound, or the group capacity under NCCL_EP_AUTO, becomes
// the receive pitch of the dispatch outputs and the combine input, so the layer's buffers must hold the group
// capacity. Unlike cftUpdateRoutes it copies no routes: an LL update does no stream work, so nothing waits here.
ncclResult_t cftSetStepBound(CftLayer& layer, int bound) {
    layer.bound = bound;
    layer.capacity = bound != NCCL_EP_AUTO ? bound : ncclEpHandle_test_getMaxTokensPerRank(layer.base.handle);
    for (auto* tensor :
         {layer.base.dispatched, layer.expert_tensor, layer.recv_expert_tensor, layer.recv_weight_tensor}) {
        tensor->sizes[1] = layer.capacity;
    }
    ncclEpHandleUpdateConfig_t update = NCCL_EP_HANDLE_UPDATE_CONFIG_INIT;
    update.max_num_tokens = bound;
    return ncclEpUpdateHandleEx(layer.base.handle, layer.base.topk, nullptr, &update, g_stream);
}

void cftUpdateRoutes(CftLayer& layer, int mode) {
    cftUpdateRoutesOnStream(layer, mode);
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
}

// Fill the layer's input on the stream with the rows cftInputValue gives `home`.
template <typename T, int kHidden> void cftFillLayerInput(CftLayer& layer, int home) {
    if (layer.tokens != 0) {
        cftFillInput<T, kHidden><<<8, 128, 0, g_stream>>>(reinterpret_cast<T*>(layer.base.d_input), layer.tokens, home);
        CUDA_ASSERT(cudaGetLastError());
    }
}

template <typename T, int kHidden> void cftInitLayerWithLocalTokens(
    CftLayer& layer, ncclEpGroup_t group, int capacity, int local_tokens, const CftWindow* dispatch_window = nullptr) {
    const int top_k = layer.base.top_k == 0 ? kCftTopK : layer.base.top_k;
    layer.tokens = local_tokens;
    layer.capacity = capacity;
    layer.group = group;
    layer.base.top_k = top_k;
    const auto dtype = std::is_same_v<T, float> ? ncclFloat32 :
        std::is_same_v<T, __half> ? ncclFloat16 : ncclBfloat16;
    const size_t input_elems = static_cast<size_t>(layer.tokens) * kHidden;
    const size_t routes = static_cast<size_t>(layer.tokens) * top_k;
    const int rows = kRequiredRanks;
    const int slots = capacity;
    const size_t expert_elems = static_cast<size_t>(rows) * slots * kHidden;
    CUDA_ASSERT(cudaMalloc(&layer.base.d_topk, std::max<size_t>(1, routes) * sizeof(int64_t)));
    CUDA_ASSERT(cudaMalloc(&layer.base.d_weights, std::max<size_t>(1, routes) * sizeof(float)));
    CUDA_ASSERT(cudaMalloc(&layer.base.d_input, std::max<size_t>(1, input_elems) * sizeof(T)));
    CUDA_ASSERT(cudaMalloc(&layer.base.d_combined, std::max<size_t>(1, input_elems) * sizeof(T)));
    if (dispatch_window == nullptr) {
        CUDA_ASSERT(cudaMalloc(&layer.base.d_dispatched, expert_elems * sizeof(T)));
    }
    CUDA_ASSERT(cudaMalloc(&layer.expert_output, expert_elems * sizeof(T)));
    CUDA_ASSERT(cudaMalloc(&layer.base.d_expert_counts, rows * sizeof(int32_t)));
    CUDA_ASSERT(cudaMalloc(&layer.history, std::max<size_t>(1, input_elems) * sizeof(T) * kCftHistoryDepth));
    NCCL_ASSERT(epTensorCreate(&layer.base.topk, 2, ncclInt64, layer.base.d_topk, layer.tokens, top_k));
    NCCL_ASSERT(epTensorCreate(&layer.base.weights, 2, ncclFloat32, layer.base.d_weights, layer.tokens, top_k));
    NCCL_ASSERT(epTensorCreate(&layer.base.input, 2, dtype, layer.base.d_input, layer.tokens, kHidden));
    NCCL_ASSERT(epTensorCreate(&layer.base.combined, 2, dtype, layer.base.d_combined, layer.tokens, kHidden));
    void* dispatch_data = dispatch_window != nullptr ? dispatch_window->base : layer.base.d_dispatched;
    NCCL_ASSERT(epTensorCreate(&layer.base.dispatched, 3, dtype, dispatch_data, rows, slots, kHidden));
    if (dispatch_window != nullptr) layer.base.dispatched->win_hdl = dispatch_window->handle;
    NCCL_ASSERT(epTensorCreate(&layer.expert_tensor, 3, dtype, layer.expert_output, rows, slots, kHidden));
    NCCL_ASSERT(epTensorCreate(&layer.base.expert_counts, 1, ncclInt32, layer.base.d_expert_counts, rows));
    {
        const size_t receive_routes = static_cast<size_t>(kRequiredRanks) * capacity * top_k;
        CUDA_ASSERT(cudaMalloc(&layer.recv_experts, receive_routes * sizeof(int32_t)));
        CUDA_ASSERT(cudaMalloc(&layer.recv_weights, receive_routes * sizeof(float)));
        NCCL_ASSERT(epTensorCreate(&layer.recv_expert_tensor, 3, ncclInt32, layer.recv_experts, kRequiredRanks, capacity, top_k));
        NCCL_ASSERT(epTensorCreate(&layer.recv_weight_tensor, 3, ncclFloat32, layer.recv_weights, kRequiredRanks, capacity, top_k));
    }
    std::vector<float> weights(routes);
    std::vector<int64_t> indices(routes);
    for (int t = 0; t < layer.tokens; ++t) {
        for (int j = 0; j < top_k; ++j) {
            weights[t * top_k + j] = cftWeight(j);
            indices[t * top_k + j] = cftRoute(t, j, layer.route_mode);
        }
    }
    if (routes) {
        CUDA_ASSERT(cudaMemcpy(layer.base.d_weights, weights.data(), routes * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_ASSERT(cudaMemcpy(layer.base.d_topk, indices.data(), routes * sizeof(int64_t), cudaMemcpyHostToDevice));
    }
    cftFillLayerInput<T, kHidden>(layer, g_rank);
    NCCL_ASSERT(ncclEpCreateHandle(&layer.base.handle, group, NCCL_EP_LAYOUT_RANK_MAJOR, layer.base.topk, nullptr, nullptr, g_stream));
    // Creation binds the routing with the group capacity; an explicit step bound replaces it.
    if (layer.bound != NCCL_EP_AUTO) cftUpdateRoutes(layer, layer.route_mode);
}

template <typename T, int kHidden> void cftInitLayer(
    CftLayer& layer, ncclEpGroup_t group, int capacity, bool empty = false, int live_tokens = 4) {
    const int local_tokens = !empty && g_rank == 0 ? std::min(capacity, live_tokens) : 0;
    cftInitLayerWithLocalTokens<T, kHidden>(layer, group, capacity, local_tokens);
}

ncclEpGroupConfig_t cftGroupConfig(int capacity, size_t rowBytes) {
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.num_experts = kCftExperts;
    config.max_dispatch_tokens_per_rank = capacity;
    config.max_token_bytes = rowBytes;
    return config;
}

// receive_hold: a split dispatch waits that many GPU clock cycles between its send and its receive launch.
ncclResult_t cftDispatch(CftLayer& layer, bool split = false, unsigned long long receive_hold = 0) {
    ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    ncclEpLayoutInfo_t info = NCCL_EP_LAYOUT_INFO_INIT;
    ncclEpDispatchConfig_t config = NCCL_EP_DISPATCH_CONFIG_INIT;
    config.send_only = split;
    inputs.tokens = layer.base.input;
    inputs.topk_weights = layer.base.weights;
    outputs.tokens = layer.base.dispatched;
    outputs.topk_idx = layer.recv_expert_tensor;
    outputs.topk_weights = layer.recv_weight_tensor;
    info.src_rank_counters = layer.base.expert_counts;
    info.recv_topk_idx_kind = NCCL_EP_EXPERT_ID_GLOBAL;
    const auto result = ncclEpDispatch(layer.base.handle, &inputs, &outputs, &info, &config, g_stream);
    if (result != ncclSuccess || !split) return result;
    if (receive_hold != 0) cftDelay<<<1, 1, 0, g_stream>>>(receive_hold);
    return ncclEpComplete(layer.base.handle, nullptr, g_stream);
}

bool cftLsaEnabled() {
    int lsa = 0;
    ncclEp_test_getLlCftDispatchSettings(&lsa, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return lsa != 0;
}

void expectDispatch(const CftLayer& layer, bool counted) {
    int algo = -1;
    bool cft = false;
    ncclEpGroup_test_getLastLlDispatch(layer.group, &algo, &cft);
    using nccl_ep::ll::jit::LlDispatchAlgo;
    const auto cftAlgo = cftLsaEnabled() ? LlDispatchAlgo::kCftRmLsa : LlDispatchAlgo::kDefault;
    EXPECT_EQ(algo, static_cast<int>(counted ? cftAlgo : LlDispatchAlgo::k2SidedLsaTma));
    EXPECT_EQ(cft, counted);
}

// The CFT arrival policy under test: NCCL_EP_COMBINE_LSA compared without case, as nccl_ep_env.cc::parse_choice
// compares it, or cft_counted when it is unset or empty. The library runs no CFT combine for any other value (it
// ignores an unknown one with a warning), so such a value fails the test, which then runs cft_counted.
const char* cftCombinePolicy() {
    const char* policy = std::getenv("NCCL_EP_COMBINE_LSA");
    if (policy == nullptr || policy[0] == '\0' || strcasecmp(policy, "cft_counted") == 0) {
        return "cft_counted";
    }
    if (strcasecmp(policy, "cft_rank_ready") == 0) {
        return "cft_rank_ready";
    }
    if (strcasecmp(policy, "cft_auto") == 0) {
        return "cft_auto";
    }
    ADD_FAILURE() << "NCCL_EP_COMBINE_LSA=" << policy << " selects no CFT combine (expected cft_counted, "
                  << "cft_rank_ready or cft_auto, case-insensitive, or unset)";
    return "cft_counted";
}

// The CFT kernel the policy under test resolves for the layer. cft_auto picks rank-ready when the step bound is
// above NCCL_EP_COMBINE_LSA_CFT_READY_THRESH (the library default when unset), counted otherwise.
nccl_ep::ll::LlCombineKernel cftExpectedKernel(const CftLayer& layer) {
    using Kernel = nccl_ep::ll::LlCombineKernel;
    const std::string policy = cftCombinePolicy();
    if (policy != "cft_auto") {
        return policy == "cft_rank_ready" ? Kernel::kCftRmReady : Kernel::kCftRm;
    }
    // Resolve the threshold as the library does: a decimal count up to INT_MAX, else the default.
    long ready_above = nccl_ep::ll::kLlCftAutoReadyThresholdDefault;
    const char* threshold = std::getenv("NCCL_EP_COMBINE_LSA_CFT_READY_THRESH");
    if (threshold != nullptr && threshold[0] != '\0') {
        const char* number = threshold;
        while (std::isspace(static_cast<unsigned char>(*number))) ++number;
        char* end = nullptr;
        errno = 0;
        const unsigned long parsed = std::strtoul(number, &end, 10);
        if (*number != '-' && end != number && *end == '\0' && errno != ERANGE && parsed <= INT_MAX) {
            ready_above = static_cast<long>(parsed);
        }
    }
    const int bound = layer.bound != NCCL_EP_AUTO ? layer.bound : layer.capacity;
    return bound > ready_above ? Kernel::kCftRmReady : Kernel::kCftRm;
}

ncclResult_t cftCombineWithKernel(CftLayer& layer, bool split, nccl_ep::ll::LlCombineKernel expected) {
    ncclEpCombineInputs_t inputs = NCCL_EP_COMBINE_INPUTS_INIT;
    ncclEpCombineOutputs_t outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    ncclEpCombineConfig_t config = NCCL_EP_COMBINE_CONFIG_INIT;
    inputs.tokens = layer.expert_tensor;
    outputs.tokens = layer.base.combined;
    config.send_only = split;
    const auto result = ncclEpCombine(layer.base.handle, &inputs, &outputs, &config, g_stream);
    if (result != ncclSuccess) {
        return result;
    }
    EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(layer.group),
              static_cast<int>(expected));
    if (!split) {
        return ncclSuccess;
    }
    // The receive continuation resolves the kernel again, from the parameters of the send.
    const auto completed = ncclEpComplete(layer.base.handle, nullptr, g_stream);
    if (completed == ncclSuccess) {
        EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(layer.group), static_cast<int>(expected));
    }
    return completed;
}

ncclResult_t cftCombine(CftLayer& layer, bool split = false) {
    return cftCombineWithKernel(layer, split, cftExpectedKernel(layer));
}

template <typename T, int kHidden> void cftCompute(CftLayer& layer, int iteration) {
    cftRankMajorOutputs<T, kHidden><<<kRequiredRanks, 256, 0, g_stream>>>(
        static_cast<const T*>(layer.base.dispatched->data), static_cast<T*>(layer.expert_output),
        layer.base.d_expert_counts, layer.recv_experts, layer.recv_weights, layer.base.top_k, layer.capacity, iteration);
    CUDA_ASSERT(cudaGetLastError());
}

template <typename T, int kHidden> void cftSave(CftLayer& layer, int position) {
    const size_t elements = static_cast<size_t>(layer.tokens) * kHidden;
    if (elements) CUDA_ASSERT(cudaMemcpyAsync(static_cast<T*>(layer.history) + position * elements,
        layer.base.d_combined, elements * sizeof(T), cudaMemcpyDeviceToDevice, g_stream));
}

template <typename T, int kHidden> void cftCheck(CftLayer& layer, int count, int first_iteration) {
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    const size_t elements = static_cast<size_t>(layer.tokens) * kHidden;
    if (!elements) return;
    std::vector<T> history(elements * count);
    CUDA_ASSERT(cudaMemcpy(history.data(), layer.history, history.size() * sizeof(T), cudaMemcpyDeviceToHost));
    for (int it = 0; it < count; ++it) for (int t = 0; t < layer.tokens; ++t) for (int h = 0; h < kHidden; ++h) {
        float partial[kRequiredRanks] = {};
        for (int j = 0; j < layer.base.top_k; ++j) {
            const int expert = cftRoute(t, j, layer.route_mode);
            if (expert < 0) continue;
            const T value = cftCast<T>(cftExpertValue(cftFloat(cftCast<T>(cftInputValue(g_rank, t, h))), expert, first_iteration + it));
            partial[expert / kCftLocalExperts] += cftWeight(j) * cftFloat(value);
        }
        float expected = 0.f;
        for (float value : partial)
            expected += cftFloat(cftCast<T>(value));
        const float actual = cftFloat(history[it * elements + t * kHidden + h]);
        const float reference = cftFloat(cftCast<T>(expected));
        if (actual != reference) {
            ADD_FAILURE() << "capacity=" << layer.capacity
                          << " iteration=" << first_iteration + it << " token=" << t << " hidden=" << h
                          << " actual=" << actual << " expected=" << reference;
            return;
        }
    }
}

// Rows each rank returns to this one: the tokens with at least one expert on that rank, self included, as the row
// cache stores them.
std::vector<int> cftExpectedReturnRows(const CftLayer& layer) {
    std::vector<int> rows(kRequiredRanks);
    for (int t = 0; t < layer.tokens; ++t) {
        bool hit[kRequiredRanks] = {};
        for (int j = 0; j < layer.base.top_k; ++j) {
            const int expert = cftRoute(t, j, layer.route_mode);
            if (expert >= 0) hit[expert / kCftLocalExperts] = true;
        }
        for (int rank = 0; rank < kRequiredRanks; ++rank) rows[rank] += hit[rank];
    }
    return rows;
}

struct CftRowsSnapshot {
    nccl_ep::ll::cft_return_rows_state_t state;
    int rows[kRequiredRanks];
};

// Row-cache banks copied on the stream during a lifecycle and checked at its end.
struct CftRowsProbe {
    static constexpr int kSlots = 16;
    CftRowsSnapshot* device = nullptr; // kSlots snapshots, allocated by the lifecycle.
    int count = 0;
    const void* bank[kSlots] = {};
    uint64_t owner[kSlots] = {};
    int tokens[kSlots] = {};
    bool expect_valid[kSlots] = {};
    std::vector<int> rows[kSlots];

    ~CftRowsProbe() {
        if (device != nullptr) cudaFree(device);
    }
};

// Copy, on the stream, the row-cache copy the layer's handle owns. Finding that copy waits for the device, so a
// probe lines the ranks up again: keep probes out of a skewed sequence.
void cftProbeRows(CftRowsProbe& probe, const CftLayer& layer, bool expect_valid) {
    ASSERT_LT(probe.count, CftRowsProbe::kSlots);
    int* rows = nullptr;
    void* state = nullptr;
    uint64_t owner = 0;
    NCCL_ASSERT(ncclEpHandle_test_getCftReturnRows(layer.base.handle, &rows, &state, &owner));
    CftRowsSnapshot* slot = probe.device + probe.count;
    CUDA_ASSERT(cudaMemcpyAsync(&slot->state, state, sizeof(slot->state), cudaMemcpyDeviceToDevice, g_stream));
    CUDA_ASSERT(cudaMemcpyAsync(slot->rows, rows, sizeof(slot->rows), cudaMemcpyDeviceToDevice, g_stream));
    probe.bank[probe.count] = state;
    probe.owner[probe.count] = owner;
    probe.tokens[probe.count] = layer.tokens;
    probe.expect_valid[probe.count] = expect_valid;
    probe.rows[probe.count] = cftExpectedReturnRows(layer);
    ++probe.count;
}

void cftCheckProbes(const CftRowsProbe& probe) {
    std::vector<CftRowsSnapshot> host(probe.count);
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    CUDA_ASSERT(cudaMemcpy(host.data(), probe.device, host.size() * sizeof(CftRowsSnapshot), cudaMemcpyDeviceToHost));
    for (int i = 0; i < probe.count; ++i) {
        SCOPED_TRACE(::testing::Message() << "row-cache probe " << i);
        EXPECT_EQ(nccl_ep::ll::cft_return_rows_valid(&host[i].state, probe.owner[i], probe.tokens[i]),
                  probe.expect_valid[i]);
        if (probe.expect_valid[i]) {
            EXPECT_EQ(std::vector<int>(host[i].rows, host[i].rows + kRequiredRanks), probe.rows[i]);
        }
    }
}

template <typename T, int kHidden> void cftRunPublicLifecycle(int capacity) {
    CftGroup group;
    auto config = cftGroupConfig(capacity, kHidden * sizeof(T));
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    ASSERT_GT(ncclEpGroup_test_getCftCombineSlotCapacity(group.value), 0u);
    CftLayer first, second, empty;
    cftInitLayer<T, kHidden>(first, group.value, capacity);
    cftInitLayer<T, kHidden>(second, group.value, capacity);
    cftInitLayer<T, kHidden>(empty, group.value, capacity, true);
    cftUpdateRoutes(second, 1);
    CftRowsProbe probe;
    CUDA_ASSERT(cudaMalloc(&probe.device, CftRowsProbe::kSlots * sizeof(CftRowsSnapshot)));
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    {
        SCOPED_TRACE("warm-up");
        // Warm the public variants before graph capture, including an all-empty full combine.
        for (auto* layer : {&first, &second, &empty}) {
            NCCL_ASSERT(cftDispatch(*layer));
            if (layer != &empty) expectDispatch(*layer, /*counted=*/true);
            cftCompute<T, kHidden>(*layer, 0);
            NCCL_ASSERT(cftCombine(*layer));
        }
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    }

    for (auto* layer : {&first, &second}) {
        SCOPED_TRACE(layer == &first ? "reuse of first" : "reuse of second");
        NCCL_ASSERT(cftDispatch(*layer));
        cftProbeRows(probe, *layer, /*expect_valid=*/true);
        // Rank 0 alone owns original tokens. Delay its reader while producers
        // reuse the same inbox in repeated combine calls without redispatch,
        // eagerly and in a captured graph, with no host barrier in either loop.
        for (int it = 0; it < kCftReuseDepth; ++it) {
            cftCompute<T, kHidden>(*layer, it);
            if (g_rank == 0) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
            NCCL_ASSERT(cftCombine(*layer, it % 2));
            cftSave<T, kHidden>(*layer, it);
        }
        cftCheck<T, kHidden>(*layer, kCftReuseDepth, 0);

        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
        for (int it = 0; it < kCftReuseDepth; ++it) {
            cftCompute<T, kHidden>(*layer, kCftReuseDepth + it);
            if (g_rank == 0) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
            NCCL_ASSERT(cftCombine(*layer, it % 2));
            cftSave<T, kHidden>(*layer, it);
        }
        CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
        CUDA_ASSERT(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < kCftReuseReplays; ++replay) {
            CUDA_ASSERT(cudaGraphLaunch(executable, g_stream));
            cftCheck<T, kHidden>(*layer, kCftReuseDepth, kCftReuseDepth);
        }
        CUDA_ASSERT(cudaGraphExecDestroy(executable));
        CUDA_ASSERT(cudaGraphDestroy(graph));
    }

    {
        SCOPED_TRACE("micro-batch");
        // Two live dispatches before their combines, D(A), D(B), C(A), C(B), in full and SEND/Complete
        // phases with rank 0 late. A and B take opposite dispatch parities, so B's dispatch must keep
        // A's row-cache bank valid. Never interleave two SEND-only phases (one staged call per group),
        // and never add a host sync or AllReduce between a round's delay and its last combine. The row
        // probes wait for the device, so they come last; combines leave the row cache unchanged.
        for (int it = 0; it < kCftPairRounds; ++it) {
            const bool split = it % 2;
            if (g_rank == 0) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
            NCCL_ASSERT(cftDispatch(first, split));
            NCCL_ASSERT(cftDispatch(second, split));
            cftCompute<T, kHidden>(first, 32 + it);
            NCCL_ASSERT(cftCombine(first, split));
            cftSave<T, kHidden>(first, it);
            cftCompute<T, kHidden>(second, 32 + it);
            NCCL_ASSERT(cftCombine(second, split));
            cftSave<T, kHidden>(second, it);
            if (it == 1) {
                // LL operation n uses bank n & 1. One more operation makes rounds 2 and 3 swap the payload
                // banks of A and B and the parity copies, row caches included, of their dispatches.
                cftCompute<T, kHidden>(second, 32 + kCftPairRounds);
                NCCL_ASSERT(cftCombine(second));
                cftSave<T, kHidden>(second, kCftPairRounds);
            }
            cftProbeRows(probe, first, /*expect_valid=*/true);
            cftProbeRows(probe, second, /*expect_valid=*/true);
        }
        cftCheck<T, kHidden>(first, kCftPairRounds, 32);
        cftCheck<T, kHidden>(second, kCftPairRounds + 1, 32);
    }

    {
        SCOPED_TRACE("captured micro-batch");
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
        if (g_rank == 0) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
        NCCL_ASSERT(cftDispatch(first));
        NCCL_ASSERT(cftDispatch(second));
        cftCompute<T, kHidden>(first, 37);
        NCCL_ASSERT(cftCombine(first));
        cftSave<T, kHidden>(first, 0);
        cftCompute<T, kHidden>(second, 38);
        NCCL_ASSERT(cftCombine(second));
        cftSave<T, kHidden>(second, 0);
        CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
        CUDA_ASSERT(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < kCftReuseReplays; ++replay) {
            CUDA_ASSERT(cudaGraphLaunch(executable, g_stream));
            cftCheck<T, kHidden>(first, 1, 37);
            cftCheck<T, kHidden>(second, 1, 38);
        }
        CUDA_ASSERT(cudaGraphExecDestroy(executable));
        CUDA_ASSERT(cudaGraphDestroy(graph));
        // Each replayed dispatch invalidates its bank and republishes its owner on the device.
        cftProbeRows(probe, first, /*expect_valid=*/true);
        cftProbeRows(probe, second, /*expect_valid=*/true);
    }

    {
        SCOPED_TRACE("eviction");
        // Dispatch and combine second twice before reusing first. Each dispatch follows a combine, so it
        // runs in the parity copy of first's dispatch, whose row cache then holds second's owner: first's
        // repeated combine scans routing; its expert outputs and routing remain.
        NCCL_ASSERT(cftDispatch(first));
        cftCompute<T, kHidden>(first, 40);
        NCCL_ASSERT(cftCombine(first));
        for (int it = 0; it < 2; ++it) {
            NCCL_ASSERT(cftDispatch(second, it % 2));
            cftCompute<T, kHidden>(second, 41 + it);
            NCCL_ASSERT(cftCombine(second, it % 2));
            cftSave<T, kHidden>(second, it);
        }
        cftProbeRows(probe, first, /*expect_valid=*/false);
        NCCL_ASSERT(cftCombine(first, true));
        cftSave<T, kHidden>(first, 0);
        cftCheck<T, kHidden>(second, 2, 41);
        cftCheck<T, kHidden>(first, 1, 40);
    }

    {
        SCOPED_TRACE("all-empty rounds");
        for (int it = 0; it < 3; ++it) {
            NCCL_ASSERT(cftDispatch(empty, it % 2));
            NCCL_ASSERT(cftCombine(empty, it % 2));
        }
    }

    {
        SCOPED_TRACE("reroute");
        cftUpdateRoutes(first, 1);
        NCCL_ASSERT(cftDispatch(first));
        cftProbeRows(probe, first, /*expect_valid=*/true);
        cftCompute<T, kHidden>(first, 48);
        NCCL_ASSERT(cftCombine(first));
        cftSave<T, kHidden>(first, 0);
        cftCheck<T, kHidden>(first, 1, 48);
    }

    cftCheckProbes(probe);
    // Probes 2-11 pair the A and B dispatches of each micro-batch, eager and captured: A and B own different banks.
    for (int i = 2; i <= 10; i += 2) EXPECT_NE(probe.bank[i], probe.bank[i + 1]) << "probe " << i;
}

struct CftReuseCase {
    int capacity;
    ncclDataType_t dtype;
    int hidden;
    const char* name;
};

// Capacities 1, 256 and 257 at H1024, 4 at H7168, and 257 at H16384, which receives with unroll 4.
const CftReuseCase kCftReuseCases[] = {
    {1, ncclBfloat16, 1024, "Bf16H1024C1"},
    {256, ncclBfloat16, 1024, "Bf16H1024C256"},
    {257, ncclBfloat16, 1024, "Bf16H1024C257"},
    {1, ncclFloat16, 1024, "Fp16H1024C1"},
    {256, ncclFloat16, 1024, "Fp16H1024C256"},
    {257, ncclFloat16, 1024, "Fp16H1024C257"},
    {4, ncclBfloat16, 7168, "Bf16H7168C4"},
    {4, ncclFloat16, 7168, "Fp16H7168C4"},
    {257, ncclBfloat16, 16384, "Bf16H16384C257"},
    {257, ncclFloat16, 16384, "Fp16H16384C257"},
};

template <typename T> void cftRunReuseCase(int capacity, int hidden) {
    switch (hidden) {
    case 1024: cftRunPublicLifecycle<T, 1024>(capacity); break;
    case 7168: cftRunPublicLifecycle<T, 7168>(capacity); break;
    case 16384: cftRunPublicLifecycle<T, 16384>(capacity); break;
    default: FAIL() << "unsupported hidden " << hidden;
    }
}

class LlCftRmReuseTest : public ::testing::TestWithParam<CftReuseCase> {};

TEST_P(LlCftRmReuseTest, SkewedReaderLifetime) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    const CftReuseCase& param = GetParam();
    if (param.dtype == ncclFloat16) cftRunReuseCase<__half>(param.capacity, param.hidden);
    else cftRunReuseCase<nv_bfloat16>(param.capacity, param.hidden);
}

INSTANTIATE_TEST_SUITE_P(
    CapacityDtypeAndHidden, LlCftRmReuseTest, ::testing::ValuesIn(kCftReuseCases),
    [](const ::testing::TestParamInfo<CftReuseCase>& info) { return std::string(info.param.name); });

TEST(LlCftRmFullCapacityTest, Full257Tokens) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    // Exercise the final token and, with a declared bound, the final top-k slot.
    for (int top_k : {4, 8}) {
        SCOPED_TRACE(top_k);
        CftGroup group;
        auto config = cftGroupConfig(257, 1024 * sizeof(nv_bfloat16));
        config.num_topk = top_k == 8 ? 8 : 0;
        NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
        CftLayer layer;
        layer.base.top_k = top_k;
        layer.route_mode = top_k == 8 ? 2 : 0;
        cftInitLayer<nv_bfloat16, 1024>(layer, group.value, 257, false, 257);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        NCCL_ASSERT(cftDispatch(layer));
        expectDispatch(layer, /*counted=*/true);
        for (int it = 0; it < kCftReuseRounds; ++it) {
            cftCompute<nv_bfloat16, 1024>(layer, it);
            NCCL_ASSERT(cftCombine(layer, it % 2));
            cftSave<nv_bfloat16, 1024>(layer, it);
        }
        cftCheck<nv_bfloat16, 1024>(layer, kCftReuseRounds, 0);
    }
}

// Rows that counted payload splits into 3 KiB send stages: two whole stages (H3072), three stages and a 1 KiB tail
// (H5120), four whole stages (H6144) and, at capacity 257, where a send warp carries a second row on the same stage
// barrier, four stages and a 2 KiB tail (H7168) and ten stages and a 2 KiB tail (H16384). Rank-ready sends the same
// rows in 2 KiB tiles. Rank 0 fills the capacity and also returns rows to itself; the late rank rotates and odd
// combines are split.
template <typename T, int kHidden> void cftRunStagingShape(int capacity) {
    CftGroup group;
    auto config = cftGroupConfig(capacity, kHidden * sizeof(T));
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    CftLayer layer;
    cftInitLayer<T, kHidden>(layer, group.value, capacity, false, capacity);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    NCCL_ASSERT(cftDispatch(layer));
    expectDispatch(layer, /*counted=*/true);
    for (int it = 0; it < kCftReuseRounds; ++it) {
        cftCompute<T, kHidden>(layer, it);
        if (g_rank == it % kRequiredRanks) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
        NCCL_ASSERT(cftCombine(layer, it % 2));
        cftSave<T, kHidden>(layer, it);
    }
    cftCheck<T, kHidden>(layer, kCftReuseRounds, 0);
}

template <typename T> void cftRunStagingCase(int capacity, int hidden) {
    switch (hidden) {
    case 3072: cftRunStagingShape<T, 3072>(capacity); break;
    case 5120: cftRunStagingShape<T, 5120>(capacity); break;
    case 6144: cftRunStagingShape<T, 6144>(capacity); break;
    case 7168: cftRunStagingShape<T, 7168>(capacity); break;
    case 16384: cftRunStagingShape<T, 16384>(capacity); break;
    default: FAIL() << "unsupported hidden " << hidden;
    }
}

// Capacity, row dtype and hidden size.
class LlCftRmStagingTest : public ::testing::TestWithParam<std::tuple<int, ncclDataType_t, int>> {};

TEST_P(LlCftRmStagingTest, ChunkedRowsCombineExactly) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    const auto [capacity, dtype, hidden] = GetParam();
    if (dtype == ncclFloat16) cftRunStagingCase<__half>(capacity, hidden);
    else cftRunStagingCase<nv_bfloat16>(capacity, hidden);
}

INSTANTIATE_TEST_SUITE_P(
    CapacityDtypeAndHidden, LlCftRmStagingTest,
    ::testing::Values(std::make_tuple(4, ncclBfloat16, 3072), std::make_tuple(4, ncclBfloat16, 5120),
                      std::make_tuple(4, ncclBfloat16, 6144), std::make_tuple(257, ncclBfloat16, 7168),
                      std::make_tuple(257, ncclBfloat16, 16384), std::make_tuple(257, ncclFloat16, 16384)),
    [](const ::testing::TestParamInfo<LlCftRmStagingTest::ParamType>& info) {
        return std::string(std::get<1>(info.param) == ncclFloat16 ? "Fp16" : "Bf16") + "H" +
               std::to_string(std::get<2>(info.param)) + "C" + std::to_string(std::get<0>(info.param));
    });

// NVCC_EXTRA_FLAGS split as the JIT splits it (split_env_flags in device/jit/jit_utils.cc): whitespace separates
// words, single or double quotes group them, a backslash keeps the next character and a trailing one stays.
std::vector<std::string> cftSplitJitFlags(const char* flags) {
    std::vector<std::string> out;
    std::string current;
    char quote = '\0';
    bool escape = false;
    for (const char* p = flags != nullptr ? flags : ""; *p != '\0'; ++p) {
        const char c = *p;
        if (escape) {
            current.push_back(c);
            escape = false;
        } else if (c == '\\') {
            escape = true;
        } else if (quote != '\0') {
            if (c == quote) quote = '\0';
            else current.push_back(c);
        } else if (c == '\'' || c == '"') {
            quote = c;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!current.empty()) out.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    if (escape) current.push_back('\\');
    if (!current.empty()) out.push_back(current);
    return out;
}

// Whether NVCC_EXTRA_FLAGS, which the JIT passes to nvcc last, carries `define` and no other word naming
// NCCL_EP_CFT_COMBINE_SETTLE_UNITS: another -D or -U of it, in any spelling, could change what nvcc compiles.
bool cftFlagsSettleOnlyWith(const std::string& define) {
    bool found = false;
    for (const std::string& word : cftSplitJitFlags(std::getenv("NVCC_EXTRA_FLAGS"))) {
        if (word.find("NCCL_EP_CFT_COMBINE_SETTLE_UNITS") == std::string::npos) continue;
        if (word != define) return false;
        found = true;
    }
    return found;
}

// The drain CI cases lower the mid-stream drain through NVCC_EXTRA_FLAGS and select one of these tests by name; the
// *LlCftRm* filters never match them. A test runs only when the JIT will apply its define and otherwise skips,
// which fails a drain case (its runner allows no skips). It sets its own combine policy and checks the resolved
// kernel and exact outputs of each capacity-257 staging shape, where one send warp carries two rows. With the
// runner's compile check, a drain case thus fails if the define misses a compile or another kernel runs. Built
// with the define, the combine sender also traps when a put reaches the threshold without draining.
void cftRunDrainOverride(const char* policy, unsigned units) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    const std::string define = "-DNCCL_EP_CFT_COMBINE_SETTLE_UNITS=" + std::to_string(units);
    if (!cftFlagsSettleOnlyWith(define)) {
        GTEST_SKIP() << "Runs in the drain CI case only: NVCC_EXTRA_FLAGS does not set "
                     << "NCCL_EP_CFT_COMBINE_SETTLE_UNITS by " << define << " alone";
    }
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", policy);
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    cftRunStagingShape<nv_bfloat16, 7168>(257);
    cftRunStagingShape<nv_bfloat16, 16384>(257);
    cftRunStagingShape<__half, 16384>(257);
}

TEST(CftDrainOverrideTest, CountedDrainsAfterEveryPut) {
    cftRunDrainOverride("cft_counted", 1);
}

TEST(CftDrainOverrideTest, RankReadyDrainsInsideRows) {
    cftRunDrainOverride("cft_rank_ready", 500);
}

void cftSyncFlag(CftLayer& layer, int local, int* total) {
    // The control-bank diagnostic can reuse the history buffer for its flag.
    CUDA_ASSERT(cudaMemcpyAsync(layer.history, &local, sizeof(local), cudaMemcpyHostToDevice, g_stream));
    NCCL_ASSERT(ncclAllReduce(layer.history, layer.history, 1, ncclInt, ncclSum, g_comm, g_stream));
    CUDA_ASSERT(cudaMemcpyAsync(total, layer.history, sizeof(*total), cudaMemcpyDeviceToHost, g_stream));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
}

TEST(LlCftRmMixedDispatchTest, ControlBanksRetired) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    CftGroup group;
    auto config = cftGroupConfig(4, 1024 * sizeof(float));
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    CftLayer counted, store;
    cftInitLayer<nv_bfloat16, 1024>(counted, group.value, 4);
    cftInitLayer<float, 1024>(store, group.value, 4, false, 1);
    const int* control = nullptr;
    size_t stride = 0;
    int words = 0;
    NCCL_ASSERT(ncclEpHandle_test_getLlControlBanks(counted.base.handle, &control, &stride, &words));
    std::vector<int> flags(words);
    for (int round = 0; round < 2; ++round) {
        const bool split = round % 2;
        // B(STORE), A(CFT), combine(A), combine(A): both protocols share the group epoch.
        NCCL_ASSERT(cftDispatch(store, split));
        expectDispatch(store, /*counted=*/false);
        NCCL_ASSERT(cftDispatch(counted, split));
        expectDispatch(counted, /*counted=*/true);
        cftCompute<nv_bfloat16, 1024>(counted, round);
        for (int it = 0; it < 2; ++it) {
            NCCL_ASSERT(cftCombine(counted, split));
        }
        // Bracket the diagnostic so a faster peer cannot publish a legitimate
        // next-round count while this rank is inspecting the retired storage.
        int dirty = 0, any_dirty = 0;
        cftSyncFlag(counted, 0, &any_dirty);
        // Fail before the next dispatch can accept a stale count and hang. STORE publishes
        // a nonzero encoded count for every peer, including -1 for zero rows.
        for (int bank = 0; bank < 2; ++bank) {
            const auto* ptr = reinterpret_cast<const char*>(control) + bank * stride;
            CUDA_ASSERT(cudaMemcpy(flags.data(), ptr, words * sizeof(int), cudaMemcpyDeviceToHost));
            for (int word = 0; word < words; ++word) {
                if (flags[word] != 0) {
                    ADD_FAILURE() << "stale LL control: bank=" << bank << " word=" << word
                                  << " value=" << flags[word];
                    dirty = 1;
                    break;
                }
            }
        }
        cftSyncFlag(counted, dirty, &any_dirty);
        if (any_dirty != 0) return; // All ranks leave together after reporting the failure.
    }
}

TEST(LlCftRmMixedDispatchTest, SkewedSuccessorWithoutHostSync) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    CftGroup group;
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.num_experts = kCftExperts;
    config.max_dispatch_tokens_per_rank = 4;
    config.max_token_bytes = 7168 * sizeof(nv_bfloat16);
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    CftLayer counted, store, wide, fallback;
    cftInitLayer<nv_bfloat16, 1024>(counted, group.value, 4);
    cftInitLayer<float, 1024>(store, group.value, 4, false, 1);
    cftInitLayer<nv_bfloat16, 7168>(wide, group.value, 4, false, 1);
    cftInitLayer<nv_bfloat16, 512>(fallback, group.value, 4, false, 1);
    const auto fallbackKernel = nccl_ep::ll::LlCombineKernel::kDefault;
    // Warm every JIT family before testing asynchronous rank skew.
    NCCL_ASSERT(cftDispatch(store));
    NCCL_ASSERT(cftDispatch(counted));
    cftCompute<nv_bfloat16, 1024>(counted, 0);
    NCCL_ASSERT(cftCombine(counted, false));
    NCCL_ASSERT(cftDispatch(wide));
    cftCompute<nv_bfloat16, 7168>(wide, 0);
    NCCL_ASSERT(cftCombine(wide, false));
    NCCL_ASSERT(cftDispatch(fallback));
    cftCompute<nv_bfloat16, 512>(fallback, 0);
    NCCL_ASSERT(cftCombineWithKernel(fallback, false, fallbackKernel));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));

    for (int round = 0; round < 2 * kRequiredRanks; ++round) {
        const bool split = round >= kRequiredRanks;
        NCCL_ASSERT(cftDispatch(store, split));
        NCCL_ASSERT(cftDispatch(counted, split));
        cftCompute<nv_bfloat16, 1024>(counted, round * 3);
        NCCL_ASSERT(cftCombine(counted, split));
        cftSave<nv_bfloat16, 1024>(counted, round * 3);
        cftCompute<nv_bfloat16, 1024>(counted, round * 3 + 1);
        // Rotate the late peer through every rank in both full and split mode.
        if (g_rank == round % kRequiredRanks) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
        NCCL_ASSERT(cftCombine(counted, split));
        cftSave<nv_bfloat16, 1024>(counted, round * 3 + 1);
        // No bank dump, host readback, AllReduce or stream sync between the
        // delayed combine and the next dispatch (or between rounds).
        NCCL_ASSERT(cftDispatch(counted, split));
        cftCompute<nv_bfloat16, 1024>(counted, round * 3 + 2);
        NCCL_ASSERT(cftCombine(counted, split));
        cftSave<nv_bfloat16, 1024>(counted, round * 3 + 2);
        // A fallback combine advances the common LL epoch without using a
        // CFT inbox bank. Reuse its warm dispatch and verify its output too.
        cftCompute<nv_bfloat16, 512>(fallback, round);
        NCCL_ASSERT(cftCombineWithKernel(fallback, split, fallbackKernel));
        cftSave<nv_bfloat16, 512>(fallback, round);
        // Reuse the group with another CFT row width before the next round.
        NCCL_ASSERT(cftDispatch(wide, split));
        cftCompute<nv_bfloat16, 7168>(wide, round);
        NCCL_ASSERT(cftCombine(wide, split));
        cftSave<nv_bfloat16, 7168>(wide, round);
    }
    cftCheck<nv_bfloat16, 1024>(counted, 24, 0);
    cftCheck<nv_bfloat16, 7168>(wide, 8, 0);
    cftCheck<nv_bfloat16, 512>(fallback, 8, 0);
}

TEST(LlCftRmPolicyTest, CombineRequiresExplicitOptIn) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    using Kernel = nccl_ep::ll::LlCombineKernel;
    for (const char* policy : {static_cast<const char*>(nullptr), "2sided", "1sided", "lamport", "universal",
             "cft_counted", "cft_rank_ready", "cft_auto"}) {
        SCOPED_TRACE(policy == nullptr ? "unset" : policy);
        ScopedEnvVar mode("NCCL_EP_COMBINE_LSA", policy);
        CftGroup group;
        auto config = cftGroupConfig(4, 1024 * sizeof(nv_bfloat16));
        config.num_topk = kCftTopK;
        config.zero_copy = NCCL_EP_ZERO_COPY_OFF;
        NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
        const bool cft = policy != nullptr && (std::string(policy) == "cft_counted" ||
            std::string(policy) == "cft_rank_ready" || std::string(policy) == "cft_auto");
        EXPECT_EQ(ncclEpGroup_test_getCftCombineSlotCapacity(group.value), cft ? 4u * kCftTopK : 0u);
        if (policy != nullptr && (std::string(policy) == "1sided" || std::string(policy) == "lamport")) {
            continue;
        }
        CftLayer layer;
        cftInitLayer<nv_bfloat16, 1024>(layer, group.value, 4);
        NCCL_ASSERT(cftDispatch(layer));
        expectDispatch(layer, /*counted=*/true);
        ncclEpCombineInputs_t inputs = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
        const size_t original_width = layer.expert_tensor->sizes[2];
        layer.expert_tensor->sizes[2] += size_t{1} << 32;
        inputs.tokens = layer.expert_tensor;
        outputs.tokens = layer.base.combined;
        EXPECT_EQ(ncclEpCombine(layer.base.handle, &inputs, &outputs, nullptr, g_stream), ncclInvalidArgument)
            << "Width must be checked before narrowing";
        layer.expert_tensor->sizes[2] = original_width;
        auto expected = Kernel::kDefault;
        if (cft) {
            // cft_auto resolves counted here: a capacity of 4 is within the default threshold.
            expected = cftExpectedKernel(layer);
        } else if ((policy == nullptr || std::string(policy) == "2sided") && cftLsaEnabled()) {
            expected = Kernel::k2SidedLsa;
        }
        for (int it = 0; it < 2; ++it) {
            cftCompute<nv_bfloat16, 1024>(layer, it);
            NCCL_ASSERT(cftCombineWithKernel(layer, it != 0, expected));
            cftSave<nv_bfloat16, 1024>(layer, it);
        }
        cftCheck<nv_bfloat16, 1024>(layer, 2, 0);
    }
}

TEST(LlCftRmPolicyTest, FallbackHonorsRowBudget) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) {
        GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    }
    ScopedEnvVar mode("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    constexpr int hidden = 1024;
    constexpr int capacity = 4;
    for (size_t budget : {hidden * sizeof(nv_bfloat16), hidden * sizeof(float)}) {
        SCOPED_TRACE(budget);
        CftGroup group;
        auto config = cftGroupConfig(capacity, budget);
        config.num_topk = kCftTopK;
        config.zero_copy = NCCL_EP_ZERO_COPY_OFF;
        NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
        CftLayer dispatch, combine;
        cftInitLayer<nv_bfloat16, hidden>(dispatch, group.value, capacity);
        cftInitLayer<float, hidden>(combine, group.value, capacity);
        NCCL_ASSERT(cftDispatch(dispatch));
        expectDispatch(dispatch, /*counted=*/true);
        cftRankMajorOutputs<float, hidden><<<kRequiredRanks, 256, 0, g_stream>>>(
            static_cast<const nv_bfloat16*>(dispatch.base.d_dispatched), static_cast<float*>(combine.expert_output),
            dispatch.base.d_expert_counts, dispatch.recv_experts, dispatch.recv_weights, dispatch.base.top_k, capacity, 0);
        CUDA_ASSERT(cudaGetLastError());
        ncclEpCombineInputs_t inputs = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
        inputs.tokens = combine.expert_tensor;
        outputs.tokens = combine.base.combined;
        const auto result = ncclEpCombine(dispatch.base.handle, &inputs, &outputs, nullptr, g_stream);
        if (budget < hidden * sizeof(float)) {
            EXPECT_EQ(result, ncclInvalidArgument);
            EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(group.value), -1);
            CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        } else {
            NCCL_ASSERT(result);
            EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(group.value),
                      static_cast<int>(nccl_ep::ll::LlCombineKernel::kDefault));
            cftSave<float, hidden>(combine, 0);
            cftCheck<float, hidden>(combine, 1, 0);
        }
    }
}

TEST(LlCftSplitCombineTest, WindowInputWithMultipleTokenOwners) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    constexpr int hidden = 1024;
    constexpr int capacity = kRequiredRanks;
    constexpr size_t row_bytes = hidden * sizeof(nv_bfloat16);
    constexpr size_t payload_bytes = kRequiredRanks * capacity * row_bytes;
    constexpr size_t window_offset = row_bytes;

    CftGroup group;
    auto config = cftGroupConfig(capacity, row_bytes);
    config.num_topk = kCftTopK;
    config.zero_copy = NCCL_EP_ZERO_COPY_OFF;
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    CftLayer layer;
    cftInitLayerWithLocalTokens<nv_bfloat16, hidden>(layer, group.value, capacity, g_rank + 1);

    CftWindow window;
    NCCL_ASSERT(ncclMemAlloc(&window.base, window_offset + payload_bytes));
    NCCL_ASSERT(ncclCommWindowRegister(g_comm, window.base, window_offset + payload_bytes,
        &window.handle, NCCL_WIN_COLL_SYMMETRIC));

    ncclEpTensor_t window_tokens = NCCL_EP_TENSOR_INIT;
    window_tokens.ndim = layer.expert_tensor->ndim;
    window_tokens.datatype = layer.expert_tensor->datatype;
    window_tokens.sizes = layer.expert_tensor->sizes;
    window_tokens.win_hdl = window.handle;
    window_tokens.win_offset = window_offset;
    const auto cft_kernel = static_cast<int>(cftExpectedKernel(layer));

    NCCL_ASSERT(cftDispatch(layer));
    expectDispatch(layer, /*counted=*/true);
    for (int iteration = 0; iteration < 2; ++iteration) {
        cftCompute<nv_bfloat16, hidden>(layer, iteration);
        CUDA_ASSERT(cudaMemcpyAsync(static_cast<char*>(window.base) + window_offset, layer.expert_output,
            payload_bytes, cudaMemcpyDeviceToDevice, g_stream));

        ncclEpCombineInputs_t inputs = NCCL_EP_COMBINE_INPUTS_INIT;
        ncclEpCombineOutputs_t outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
        ncclEpCombineConfig_t combine_config = NCCL_EP_COMBINE_CONFIG_INIT;
        inputs.tokens = &window_tokens;
        outputs.tokens = layer.base.combined;
        combine_config.send_only = 1;
        NCCL_ASSERT(ncclEpCombine(layer.base.handle, &inputs, &outputs, &combine_config, g_stream));
        EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(group.value), cft_kernel);
        EXPECT_EQ(window_tokens.data, nullptr);
        NCCL_ASSERT(ncclEpComplete(layer.base.handle, nullptr, g_stream));
        EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(group.value), cft_kernel);
        cftSave<nv_bfloat16, hidden>(layer, iteration);
    }
    cftCheck<nv_bfloat16, hidden>(layer, 2, 0);
}

TEST(LlCftRmAllocationTest, SmallRowsDoNotReserveCombineSlots) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar mode("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    CftGroup group;
    auto config = cftGroupConfig(4, 512 * sizeof(nv_bfloat16));
    config.zero_copy = NCCL_EP_ZERO_COPY_OFF;
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    EXPECT_EQ(ncclEpGroup_test_getCftCombineSlotCapacity(group.value), 0u);
}

void cftCheckMixedGraphs(CftLayer& layer) {
    cftUpdateRoutes(layer, 0);
    NCCL_ASSERT(cftDispatch(layer));
    cftCompute<nv_bfloat16, 1024>(layer, 0);
    NCCL_ASSERT(cftCombine(layer, false));
    int* rows = nullptr;
    void* capturedState = nullptr;
    uint64_t owner = 0;
    NCCL_ASSERT(ncclEpHandle_test_getCftReturnRows(layer.base.handle, &rows, &capturedState, &owner));

    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
    cftCompute<nv_bfloat16, 1024>(layer, 3);
    NCCL_ASSERT(cftCombine(layer, false));
    cftSave<nv_bfloat16, 1024>(layer, 0);
    CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
    CUDA_ASSERT(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int mode : {1, 0, 1, 0}) {
        cftUpdateRoutes(layer, mode);
        NCCL_ASSERT(cftDispatch(layer));
        // The row cache copy this dispatch published: that of its LL epoch bank. When it is not the captured
        // one, the captured copy must no longer name this handle, or the combine could take its rows. The hook
        // fails when both copies name the handle.
        void* currentState = nullptr;
        NCCL_ASSERT(ncclEpHandle_test_getCftReturnRows(layer.base.handle, &rows, &currentState, &owner));
        nccl_ep::ll::cft_return_rows_state_t state{};
        CUDA_ASSERT(cudaMemcpyAsync(&state, capturedState, sizeof(state), cudaMemcpyDeviceToHost, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        const bool stale = currentState != capturedState &&
            nccl_ep::ll::cft_return_rows_valid(&state, owner, layer.tokens);
        int staleRanks = 0;
        cftSyncFlag(layer, stale ? 1 : 0, &staleRanks);
        if (staleRanks != 0) {
            CUDA_ASSERT(cudaGraphExecDestroy(executable));
            CUDA_ASSERT(cudaGraphDestroy(graph));
            FAIL() << "Stale same-handle row cache accepted on " << staleRanks << " ranks";
        }
        // The combine finds the rows in either copy. Two combines behind a mode 1 dispatch leave an odd number
        // of LL operations before the next dispatch, which then publishes in the other copy.
        for (int launch = 0; launch <= mode; ++launch) {
            CUDA_ASSERT(cudaGraphLaunch(executable, g_stream));
            cftCheck<nv_bfloat16, 1024>(layer, 1, 3);
        }
    }
    CUDA_ASSERT(cudaGraphExecDestroy(executable));
    CUDA_ASSERT(cudaGraphDestroy(graph));

    // Captured dispatches select their parity copy at each launch, so the two graphs are interchangeable.
    cudaGraph_t dispatchGraphs[2];
    cudaGraphExec_t dispatchExecs[2];
    for (int index = 0; index < 2; ++index) {
        CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
        NCCL_ASSERT(cftDispatch(layer));
        CUDA_ASSERT(cudaStreamEndCapture(g_stream, &dispatchGraphs[index]));
        CUDA_ASSERT(cudaGraphInstantiate(&dispatchExecs[index], dispatchGraphs[index], nullptr, nullptr, 0));
    }
    for (int mode : {1, 0, 1, 0}) {
        cftUpdateRoutes(layer, mode);
        CUDA_ASSERT(cudaGraphLaunch(dispatchExecs[mode], g_stream));
        cftCompute<nv_bfloat16, 1024>(layer, 4);
        NCCL_ASSERT(cftCombine(layer, false));
        cftSave<nv_bfloat16, 1024>(layer, 0);
        cftCheck<nv_bfloat16, 1024>(layer, 1, 4);
    }
    for (int index = 0; index < 2; ++index) {
        CUDA_ASSERT(cudaGraphExecDestroy(dispatchExecs[index]));
        CUDA_ASSERT(cudaGraphDestroy(dispatchGraphs[index]));
    }
}

TEST(LlCftRmRowCacheTest, OwnershipInvalidationAndFallback) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    CftGroup group;
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.num_experts = kCftExperts;
    config.max_dispatch_tokens_per_rank = 4;
    config.max_token_bytes = 2048;
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    CftLayer first, second, third;
    cftInitLayer<nv_bfloat16, 1024>(first, group.value, 4);
    cftInitLayer<nv_bfloat16, 1024>(second, group.value, 4);
    cftInitLayer<nv_bfloat16, 1024>(third, group.value, 4);
    cftUpdateRoutes(third, 1);
    NCCL_ASSERT(cftDispatch(first));
    expectDispatch(first, /*counted=*/true);
    cftCompute<nv_bfloat16, 1024>(first, 0);
    int* rows = nullptr;
    void* stateDevice = nullptr;
    uint64_t owner = 0;
    NCCL_ASSERT(ncclEpHandle_test_getCftReturnRows(first.base.handle, &rows, &stateDevice, &owner));
    nccl_ep::ll::cft_return_rows_state_t state{};
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    CUDA_ASSERT(cudaMemcpy(&state, stateDevice, sizeof(state), cudaMemcpyDeviceToHost));
    EXPECT_EQ(state.owner, owner);
    {
        EXPECT_EQ(state.numTokens, first.tokens);
        std::vector<int> cached(kRequiredRanks);
        CUDA_ASSERT(cudaMemcpy(cached.data(), rows, cached.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int rank = 0; rank < kRequiredRanks; ++rank) {
            int expected = 0;
            for (int token = 0; token < first.tokens; ++token) {
                bool found = false;
                for (int j = 0; j < kCftTopK; ++j) {
                    const int expert = cftRoute(token, j, 0);
                    found |= expert >= 0 && expert / kCftLocalExperts == rank;
                }
                expected += found;
            }
            EXPECT_EQ(cached[rank], expected);
        }
    }
    NCCL_ASSERT(cftCombine(first, false));
    NCCL_ASSERT(cftDispatch(second));
    cftCompute<nv_bfloat16, 1024>(second, 0);
    NCCL_ASSERT(cftCombine(second, false));
    // Every dispatch here follows a combine of the dispatch before it, so all three publish in the same row
    // cache copy: a different owner and routes replace first's entry.
    NCCL_ASSERT(cftDispatch(third));
    cftCompute<nv_bfloat16, 1024>(third, 0);
    NCCL_ASSERT(cftCombine(third, false));
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    CUDA_ASSERT(cudaMemcpy(&state, stateDevice, sizeof(state), cudaMemcpyDeviceToHost));
    EXPECT_NE(state.owner, owner);
    for (auto* layer : {&first, &second, &third}) {
        NCCL_ASSERT(cftCombine(*layer, true));
        cftSave<nv_bfloat16, 1024>(*layer, 0);
        cftCheck<nv_bfloat16, 1024>(*layer, 1, 0);
    }
    // Invalid identity and token count must each fall back, even with poisoned rows.
    for (bool wrongOwner : {true, false}) {
        NCCL_ASSERT(cftDispatch(first));
        cftCompute<nv_bfloat16, 1024>(first, 1);
        NCCL_ASSERT(ncclEpHandle_test_getCftReturnRows(first.base.handle, &rows, &stateDevice, &owner));
        state = {wrongOwner ? 0 : owner, wrongOwner ? first.tokens : first.tokens + 1, 0};
        CUDA_ASSERT(cudaMemcpyAsync(stateDevice, &state, sizeof(state), cudaMemcpyHostToDevice, g_stream));
        CUDA_ASSERT(cudaMemsetAsync(rows, 0xff, kRequiredRanks * sizeof(int), g_stream));
        NCCL_ASSERT(cftCombine(first, false));
        cftSave<nv_bfloat16, 1024>(first, 0);
        cftCheck<nv_bfloat16, 1024>(first, 1, 1);
    }
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
    NCCL_ASSERT(cftDispatch(first));
    cftCompute<nv_bfloat16, 1024>(first, 2);
    NCCL_ASSERT(cftCombine(first, false));
    cftSave<nv_bfloat16, 1024>(first, 0);
    CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
    CUDA_ASSERT(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int mode : {0, 1, 0}) {
        cftUpdateRoutes(first, mode);
        CUDA_ASSERT(cudaGraphLaunch(executable, g_stream));
        cftCheck<nv_bfloat16, 1024>(first, 1, 2);
    }
    CUDA_ASSERT(cudaGraphExecDestroy(executable));
    CUDA_ASSERT(cudaGraphDestroy(graph));
    cftCheckMixedGraphs(first);
}

void cftCheckZeroCopyRowCache(ncclEpGroup_t group, const CftWindow& window, int capacity, int tokens) {
    constexpr int hidden = 1024;
    SCOPED_TRACE(::testing::Message() << "capacity=" << capacity << " tokens=" << tokens);
    CftLayer layer;
    cftInitLayerWithLocalTokens<nv_bfloat16, hidden>(layer, group, capacity, tokens, &window);
    void* first_state = nullptr;
    for (int iteration = 0; iteration < 3; ++iteration) {
        SCOPED_TRACE(::testing::Message() << "dispatch=" << iteration);
        // Split dispatches use the existing publisher. Seed both banks with
        // different routing from the full dispatch that reuses the first bank.
        // A dispatch publishes in the row cache copy of its LL epoch bank and
        // every combine advances the epoch: a seed iteration combines twice,
        // which puts the next dispatch in the other copy.
        const bool seed = iteration < 2;
        cftUpdateRoutes(layer, seed ? 0 : 1);
        NCCL_ASSERT(cftDispatch(layer, /*split=*/seed));
        expectDispatch(layer, /*counted=*/true);
        int count_cta = -1;
        ncclEpGroup_test_getLastLlCftDispatchLaunch(group, nullptr, nullptr, nullptr, nullptr,
                                                  &count_cta, nullptr, nullptr, nullptr);
        EXPECT_EQ(count_cta, !seed && tokens <= 64);

        int* rows = nullptr;
        void* state_device = nullptr;
        uint64_t owner = 0;
        NCCL_ASSERT(ncclEpHandle_test_getCftReturnRows(layer.base.handle, &rows, &state_device, &owner));
        if (iteration == 0) first_state = state_device;
        else if (iteration == 1) EXPECT_NE(state_device, first_state);
        else EXPECT_EQ(state_device, first_state);

        std::vector<int> expected(kRequiredRanks), cached(kRequiredRanks);
        for (int token = 0; token < tokens; ++token) {
            bool destinations[kRequiredRanks] = {};
            for (int j = 0; j < kCftTopK; ++j) {
                const int expert = cftRoute(token, j, layer.route_mode);
                if (expert >= 0) destinations[expert / kCftLocalExperts] = true;
            }
            for (int rank = 0; rank < kRequiredRanks; ++rank) expected[rank] += destinations[rank];
        }
        nccl_ep::ll::cft_return_rows_state_t state{};
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        CUDA_ASSERT(cudaMemcpy(&state, state_device, sizeof(state), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(cached.data(), rows, cached.size() * sizeof(int), cudaMemcpyDeviceToHost));
        const bool valid = nccl_ep::ll::cft_return_rows_valid(&state, owner, tokens);
        EXPECT_TRUE(valid);
        EXPECT_EQ(cached, expected);
        int bad_ranks = 0;
        cftSyncFlag(layer, !valid || cached != expected, &bad_ranks);
        // Keep all ranks out of combine if a stale count would make them wait.
        if (bad_ranks != 0) return;

        cftCompute<nv_bfloat16, hidden>(layer, iteration);
        for (int combine = 0; combine < (seed ? 2 : 1); ++combine) {
            NCCL_ASSERT(cftCombine(layer));
            cftSave<nv_bfloat16, hidden>(layer, 0);
            cftCheck<nv_bfloat16, hidden>(layer, 1, iteration);
        }
    }
}

void cftCheckEmptySourceEntries(ncclEpGroup_t group, const CftWindow& window, int capacity) {
    // Start at epoch zero. First only rank 0 sends, then every source is empty.
    for (uint64_t expected = 1; expected <= 2; ++expected) {
        SCOPED_TRACE(::testing::Message() << "expected epoch=" << expected);
        CftLayer layer;
        layer.route_mode = 1;
        const int tokens = expected == 1 && g_rank == 0 ? 1 : 0;
        cftInitLayerWithLocalTokens<nv_bfloat16, 1024>(layer, group, capacity, tokens, &window);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        NCCL_ASSERT(cftSetStepBound(layer, 1));
        NCCL_ASSERT(cftDispatch(layer));
        int compact = -1;
        int count_cta = -1;
        ncclEpGroup_test_getLastLlCftDispatchLaunch(group, &compact, nullptr, nullptr, nullptr,
                                                    &count_cta, nullptr, nullptr, nullptr);
        EXPECT_EQ(compact, 1);
        EXPECT_EQ(count_cta, 1);
        EXPECT_EQ(ncclEpGroup_test_getLastLlCftDispatchLamportHdr(group), 1);

        // Finish every dispatch and keep the next LL operation from overwriting the snapshot.
        int synced = 0;
        ASSERT_NO_FATAL_FAILURE(cftSyncFlag(layer, 0, &synced));
        uint64_t epoch = 0;
        uint64_t entries[kRequiredRanks] = {};
        EXPECT_EQ(ncclEpGroup_test_copyLlCftEntries(group, &epoch, entries, kRequiredRanks), ncclSuccess);
        ASSERT_NO_FATAL_FAILURE(cftSyncFlag(layer, 0, &synced));
        EXPECT_EQ(epoch, expected);
        for (int peer = 0; peer < kRequiredRanks; ++peer) {
            EXPECT_EQ(entries[peer], expected) << "peer " << peer;
        }
    }
}

TEST(LlCftRmRowCacheTest, ZeroCopyCountCtaPublishesReturnRows) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    ScopedEnvVar cft_lsa("NCCL_EP_LL_CFT_LSA", "1");
    ScopedEnvVar count_cta("NCCL_EP_LL_CFT_COUNT_CTA", "1");
    ScopedEnvVar counted_max_tokens("NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", nullptr);
    ScopedEnvVar headers("NCCL_EP_LL_CFT_LAMPORT_HDR", "1");
    constexpr size_t row_bytes = 1024 * sizeof(nv_bfloat16);
    for (int capacity : {64, 257}) {
        CftGroup group;
        auto config = cftGroupConfig(capacity, row_bytes);
        config.num_topk = kCftTopK;
        config.zero_copy = NCCL_EP_ZERO_COPY_ON;
        NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
        CftWindow window;
        const size_t bytes = kRequiredRanks * capacity * row_bytes;
        NCCL_ASSERT(ncclMemAlloc(&window.base, bytes));
        NCCL_ASSERT(ncclCommWindowRegister(g_comm, window.base, bytes, &window.handle,
            NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_CFT_COUNTED));
        if (capacity == 64) {
            ASSERT_NO_FATAL_FAILURE(cftCheckEmptySourceEntries(group.value, window, capacity));
        }
        for (int tokens : {1, 4, 64, 65}) {
            if (tokens <= capacity) cftCheckZeroCopyRowCache(group.value, window, capacity, tokens);
        }
    }
}

// With the threshold at 2, cft_auto resolves the bound-2 handle to counted and the bound-4 handles to
// rank-ready, so consecutive calls on one group switch protocols on both banks without a reset: counted
// counters and targets advance only on counted calls, and ready words are epoch-tagged. It also runs
// CFT dispatch and combine with a step bound below the group capacity.
TEST(LlCftRmAutoPolicyTest, SwitchesProtocolPerStepBound) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", "cft_auto");
    ScopedEnvVar ready_threshold("NCCL_EP_COMBINE_LSA_CFT_READY_THRESH", "2");
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    using Kernel = nccl_ep::ll::LlCombineKernel;
    constexpr int hidden = 1024;
    constexpr int capacity = 4;
    CftGroup group;
    auto config = cftGroupConfig(capacity, hidden * sizeof(nv_bfloat16));
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    // Rank 0 owns every token. Two handles pass max_num_tokens; auto_step keeps the group capacity.
    CftLayer small_step, large_step, auto_step;
    small_step.bound = 2;
    large_step.bound = capacity;
    cftInitLayerWithLocalTokens<nv_bfloat16, hidden>(small_step, group.value, small_step.bound, g_rank == 0 ? 2 : 0);
    cftInitLayerWithLocalTokens<nv_bfloat16, hidden>(large_step, group.value, large_step.bound,
                                                     g_rank == 0 ? capacity : 0);
    cftInitLayer<nv_bfloat16, hidden>(auto_step, group.value, capacity);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    ASSERT_EQ(cftExpectedKernel(small_step), Kernel::kCftRm);
    ASSERT_EQ(cftExpectedKernel(large_step), Kernel::kCftRmReady);
    ASSERT_EQ(cftExpectedKernel(auto_step), Kernel::kCftRmReady);

    // Build both arrival programs before the skewed rounds and the graph capture.
    for (auto* layer : {&small_step, &large_step, &auto_step}) {
        NCCL_ASSERT(cftDispatch(*layer));
        expectDispatch(*layer, /*counted=*/true);
        cftCompute<nv_bfloat16, hidden>(*layer, 0);
        NCCL_ASSERT(cftCombine(*layer));
        cftSave<nv_bfloat16, hidden>(*layer, 0);
    }
    for (auto* layer : {&small_step, &large_step, &auto_step}) {
        cftCheck<nv_bfloat16, hidden>(*layer, 1, 0);
    }

    for (int round = 0; round < 2 * kRequiredRanks; ++round) {
        const bool split = round >= kRequiredRanks;
        // Rotate the late peer through every rank in both full and split mode.
        const bool late = g_rank == round % kRequiredRanks;
        NCCL_ASSERT(cftDispatch(small_step, split));
        cftCompute<nv_bfloat16, hidden>(small_step, 2 * round);
        NCCL_ASSERT(cftCombine(small_step, split));
        cftSave<nv_bfloat16, hidden>(small_step, 2 * round);
        NCCL_ASSERT(cftDispatch(large_step, split));
        cftCompute<nv_bfloat16, hidden>(large_step, round);
        if (late) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
        NCCL_ASSERT(cftCombine(large_step, split));
        cftSave<nv_bfloat16, hidden>(large_step, round);
        // Counted again without redispatch, right after the rank-ready call. No host sync,
        // readback or AllReduce separates the calls or the rounds.
        cftCompute<nv_bfloat16, hidden>(small_step, 2 * round + 1);
        if (late) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
        NCCL_ASSERT(cftCombine(small_step, split));
        cftSave<nv_bfloat16, hidden>(small_step, 2 * round + 1);
    }
    cftCheck<nv_bfloat16, hidden>(small_step, 4 * kRequiredRanks, 0);
    cftCheck<nv_bfloat16, hidden>(large_step, 2 * kRequiredRanks, 0);

    // One graph holds both protocols in three LL operations, so each replay runs them on new epochs and on the other
    // payload banks: the counted call reuses the bank of the previous replay's rank-ready call. The graph reads the
    // expert outputs by address, and each replay first computes them for iterations no earlier call used. Rank 1,
    // which returns a row of every token, sends late: a call that reduced rows an earlier call left in its bank fails.
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
    for (auto* layer : {&small_step, &large_step, &auto_step}) {
        if (g_rank == 1) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
        NCCL_ASSERT(cftCombine(*layer, /*split=*/layer == &large_step));
        cftSave<nv_bfloat16, hidden>(*layer, 0);
    }
    CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
    CUDA_ASSERT(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
        const int iteration = 4 * kRequiredRanks + 3 * replay;
        cftCompute<nv_bfloat16, hidden>(small_step, iteration);
        cftCompute<nv_bfloat16, hidden>(large_step, iteration + 1);
        cftCompute<nv_bfloat16, hidden>(auto_step, iteration + 2);
        CUDA_ASSERT(cudaGraphLaunch(executable, g_stream));
        cftCheck<nv_bfloat16, hidden>(small_step, 1, iteration);
        cftCheck<nv_bfloat16, hidden>(large_step, 1, iteration + 1);
        cftCheck<nv_bfloat16, hidden>(auto_step, 1, iteration + 2);
    }
    CUDA_ASSERT(cudaGraphExecDestroy(executable));
    CUDA_ASSERT(cudaGraphDestroy(graph));
}

// cft_auto resolves each call from the step bound of the handle's current routing update, so ncclEpUpdateHandleEx
// alone switches the protocol of one handle. With the threshold at 2 and a group capacity of 8, bound 2 runs
// counted, and 4 and NCCL_EP_AUTO (the capacity) run rank-ready. A protocol cached per handle would still combine
// exactly, as every rank would cache the same one; cftCombine's check of each call's resolved kernel catches it.
// Each bound is also the receive pitch, and every rank owns tokens, so the rows from ranks 1 to 3 move with it.
TEST(LlCftRmAutoPolicyTest, SwitchesProtocolOnOneHandle) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", "cft_auto");
    ScopedEnvVar ready_threshold("NCCL_EP_COMBINE_LSA_CFT_READY_THRESH", "2");
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    using Kernel = nccl_ep::ll::LlCombineKernel;
    constexpr int hidden = 1024;
    constexpr int capacity = 8;
    constexpr int steps = 3; // Updates per round: bound 2, then 4 or NCCL_EP_AUTO, then 2 again.
    static_assert(2 * kRequiredRanks * steps <= kCftHistoryDepth, "every saved output must fit in the layer history");
    CftGroup group;
    auto config = cftGroupConfig(capacity, hidden * sizeof(nv_bfloat16));
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    // Two tokens on every rank fit every bound; the buffers hold the group capacity.
    CftLayer layer;
    cftInitLayerWithLocalTokens<nv_bfloat16, hidden>(layer, group.value, capacity, 2);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    // Build both arrival programs before the skewed rounds.
    const int warm_bounds[steps] = {2, 4, NCCL_EP_AUTO};
    for (int i = 0; i < steps; ++i) {
        NCCL_ASSERT(cftSetStepBound(layer, warm_bounds[i]));
        ASSERT_EQ(cftExpectedKernel(layer), i == 0 ? Kernel::kCftRm : Kernel::kCftRmReady);
        NCCL_ASSERT(cftDispatch(layer));
        expectDispatch(layer, /*counted=*/true);
        cftCompute<nv_bfloat16, hidden>(layer, i);
        NCCL_ASSERT(cftCombine(layer));
        cftSave<nv_bfloat16, hidden>(layer, i);
    }
    cftCheck<nv_bfloat16, hidden>(layer, steps, 0);

    // Each call follows an update of the same handle: to 2 (counted), to 4 on even rounds or NCCL_EP_AUTO on odd
    // ones (rank-ready), then to 2 again (counted). No host sync, readback or AllReduce separates the calls or the
    // rounds.
    for (int round = 0; round < 2 * kRequiredRanks; ++round) {
        const bool split = round >= kRequiredRanks;
        // Rotate the late peer through every rank in both full and split mode.
        const bool late = g_rank == round % kRequiredRanks;
        const int bounds[steps] = {2, round % 2 ? NCCL_EP_AUTO : 4, 2};
        for (int step = 0; step < steps; ++step) {
            const int position = steps * round + step;
            NCCL_ASSERT(cftSetStepBound(layer, bounds[step]));
            NCCL_ASSERT(cftDispatch(layer, split));
            cftCompute<nv_bfloat16, hidden>(layer, steps + position);
            if (late) cftDelay<<<1, 1, 0, g_stream>>>(2000000);
            NCCL_ASSERT(cftCombine(layer, split));
            cftSave<nv_bfloat16, hidden>(layer, position);
        }
    }
    cftCheck<nv_bfloat16, hidden>(layer, 2 * kRequiredRanks * steps, steps);
}

TEST(LlCftRmArrivalTest, GroupRejectsMixedProtocols) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) {
        GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    }
    auto config = cftGroupConfig(4, 2048);
    config.num_topk = kCftTopK;
    struct Setting {
        const char* rank0;
        const char* others;
        ncclResult_t result;
        // NCCL_EP_COMBINE_LSA_CFT_READY_THRESH; nullptr leaves it unset.
        const char* rank0_threshold = nullptr;
        const char* others_threshold = nullptr;
    };
    // An unset threshold resolves to the library default, so it agrees only with that value.
    const std::string default_threshold = std::to_string(nccl_ep::ll::kLlCftAutoReadyThresholdDefault);
    const std::string other_threshold = std::to_string(nccl_ep::ll::kLlCftAutoReadyThresholdDefault / 2);
    const Setting settings[] = {
        {"cft_counted", "cft_counted", ncclSuccess},
        {"cft_rank_ready", "cft_rank_ready", ncclSuccess},
        {"cft_counted", "cft_rank_ready", ncclInvalidUsage},
        {"cft_rank_ready", "cft_counted", ncclInvalidUsage},
        {"cft_auto", "cft_auto", ncclSuccess},
        {"cft_auto", "cft_counted", ncclInvalidUsage},
        {"cft_rank_ready", "cft_auto", ncclInvalidUsage},
        // The threshold picks each call's protocol, so ranks must agree on its value.
        {"cft_auto", "cft_auto", ncclInvalidUsage, "64", "128"},
        {"cft_auto", "cft_auto", ncclSuccess, nullptr, default_threshold.c_str()},
        {"cft_auto", "cft_auto", ncclInvalidUsage, nullptr, other_threshold.c_str()},
        // Other policies ignore the threshold (with a warning), so its value need not agree.
        {"cft_counted", "cft_counted", ncclSuccess, "64", nullptr},
    };
    for (const auto& setting : settings) {
        ScopedEnvVar mode("NCCL_EP_COMBINE_LSA", g_rank == 0 ? setting.rank0 : setting.others);
        ScopedEnvVar threshold("NCCL_EP_COMBINE_LSA_CFT_READY_THRESH",
                               g_rank == 0 ? setting.rank0_threshold : setting.others_threshold);
        CftGroup group;
        const auto result = ncclEpCreateGroup(&group.value, g_comm, &config);
        EXPECT_EQ(result, setting.result);
        if (result == ncclSuccess) {
            EXPECT_NE(group.value, nullptr);
        } else {
            EXPECT_EQ(group.value, nullptr);
        }
    }
}

struct CftDeviceMemory {
    void* data = nullptr;
    ~CftDeviceMemory() { if (data) cudaFree(data); }
};

constexpr int kCftReplayRounds = 5;
// About 10 ms at a GPU clock of 2 GHz: far longer than a dispatch or a combine of four tokens.
constexpr unsigned long long kCftReplayHoldCycles = 20000000;

// A captured dispatch replayed back to back, with no host call between the replays, against a slow receiver.
// Rank 0 sends every token to rank 1 and receives nothing: it finishes a dispatch as soon as it holds every count
// and starts the next replay at once. Rank 1 is held. With `split` the hold is between the send and the receive
// launch of its dispatch: its count is published and its rows are not read yet, so rank 0 completes its next send
// during the hold. Without `split` the hold is ahead of the dispatch and rank 0's next send meets rank 1 while it
// copies. Consecutive dispatches have to use different parity copies of the receive region, which is what the LL
// epoch bank gives each replay: in one copy the rows of the next round would land on rows rank 1 has not read,
// and with `split` rank 1 would then save the values of the round after its own.
template <typename T, int kHidden> void cftRunReplayOverlap(bool split) {
    constexpr int capacity = 4;
    CftGroup group;
    auto config = cftGroupConfig(capacity, kHidden * sizeof(T));
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    CftLayer layer;
    layer.route_mode = 1;  // every token of rank 0 goes to rank 1
    cftInitLayer<T, kHidden>(layer, group.value, capacity);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    // Saved per round: the rows this rank received from rank 0, the head of its rank-major output.
    const int elements = capacity * kHidden;
    CftDeviceMemory round, history;
    CUDA_ASSERT(cudaMalloc(&round.data, sizeof(int)));
    CUDA_ASSERT(cudaMemset(round.data, 0, sizeof(int)));
    CUDA_ASSERT(cudaMalloc(&history.data, static_cast<size_t>(kCftReplayRounds) * elements * sizeof(T)));
    auto* const roundWord = static_cast<int*>(round.data);
    const unsigned long long hold = g_rank == 1 ? kCftReplayHoldCycles : 0;

    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA_ASSERT(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
    if (layer.tokens != 0) {
        cftFillRoundInput<T, kHidden><<<8, 128, 0, g_stream>>>(
            reinterpret_cast<T*>(layer.base.d_input), layer.tokens, g_rank, roundWord);
    }
    if (!split && hold != 0) cftDelay<<<1, 1, 0, g_stream>>>(hold);
    NCCL_ASSERT(cftDispatch(layer, split, hold));
    cftSaveRound<T><<<8, 128, 0, g_stream>>>(
        reinterpret_cast<const T*>(layer.base.d_dispatched), static_cast<T*>(history.data), elements, roundWord);
    cftNextRound<<<1, 1, 0, g_stream>>>(roundWord);
    CUDA_ASSERT(cudaStreamEndCapture(g_stream, &graph));
    CUDA_ASSERT(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    expectDispatch(layer, /*counted=*/true);
    for (int replay = 0; replay < kCftReplayRounds; ++replay) {
        CUDA_ASSERT(cudaGraphLaunch(executable, g_stream));
    }
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    CUDA_ASSERT(cudaGraphExecDestroy(executable));
    CUDA_ASSERT(cudaGraphDestroy(graph));
    if (g_rank != 1) return;

    int32_t rows_from_rank0 = -1;  // of the last replay
    CUDA_ASSERT(cudaMemcpy(&rows_from_rank0, layer.base.d_expert_counts, sizeof(rows_from_rank0),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(rows_from_rank0, capacity);
    std::vector<T> saved(static_cast<size_t>(kCftReplayRounds) * elements);
    CUDA_ASSERT(cudaMemcpy(saved.data(), history.data, saved.size() * sizeof(T), cudaMemcpyDeviceToHost));
    for (int replay = 0; replay < kCftReplayRounds; ++replay) for (int slot = 0; slot < capacity; ++slot) {
        for (int h = 0; h < kHidden; ++h) {
            const float actual = cftFloat(saved[(static_cast<size_t>(replay) * capacity + slot) * kHidden + h]);
            const float expected = cftFloat(cftCast<T>(cftInputValue(0, replay, h)));
            if (actual != expected) {
                ADD_FAILURE() << "replay=" << replay << " slot=" << slot << " hidden=" << h
                              << " actual=" << actual << " expected=" << expected;
                return;
            }
        }
    }
}

TEST(LlCftRmReplayTest, BackToBackReplaysKeepSlowReceiverRows) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    for (bool split : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "split=" << split);
        cftRunReplayOverlap<nv_bfloat16, 1024>(split);
        if (::testing::Test::HasFatalFailure()) return;
    }
}

// Check the rows this rank received from `source` in the layer's last dispatch: one for each of the source's
// `source_tokens` tokens with an expert here under the layer's routes, holding the token's row of `home`, in any
// slot order.
template <typename T, int kHidden> void cftCheckReceivedRows(
    const CftLayer& layer, int source, int source_tokens, int home) {
    std::vector<int> pending;
    for (int t = 0; t < source_tokens; ++t) {
        for (int j = 0; j < layer.base.top_k; ++j) {
            const int expert = cftRoute(t, j, layer.route_mode);
            if (expert >= 0 && expert / kCftLocalExperts == g_rank) {
                pending.push_back(t);
                break;
            }
        }
    }
    CUDA_ASSERT(cudaStreamSynchronize(g_stream));
    int32_t count = -1;
    CUDA_ASSERT(cudaMemcpy(&count, layer.base.d_expert_counts + source, sizeof(count), cudaMemcpyDeviceToHost));
    ASSERT_EQ(count, static_cast<int32_t>(pending.size())) << "rows from rank " << source;
    if (pending.empty()) {
        return;
    }
    std::vector<T> rows(pending.size() * kHidden);
    const T* received = static_cast<const T*>(layer.base.dispatched->data) +
        static_cast<size_t>(source) * layer.capacity * kHidden;
    CUDA_ASSERT(cudaMemcpy(rows.data(), received, rows.size() * sizeof(T), cudaMemcpyDeviceToHost));
    for (int slot = 0; slot < count; ++slot) {
        // Slot order is not token order: find the token whose row this slot holds.
        const auto match = std::find_if(pending.begin(), pending.end(), [&](int t) {
            for (int h = 0; h < kHidden; ++h) {
                const float expected = cftFloat(cftCast<T>(cftInputValue(home, t, h)));
                if (cftFloat(rows[static_cast<size_t>(slot) * kHidden + h]) != expected) {
                    return false;
                }
            }
            return true;
        });
        if (match == pending.end()) {
            ADD_FAILURE() << "slot " << slot << " from rank " << source << " holds none of its rows";
            return;
        }
        pending.erase(match);
    }
}

// D(e), C(e+1), D(e+2) on one handle; rank 0 owns every token. D(e) routes them to ranks 0-2, so rank 3 owes rank 0
// no combine rows, and D(e+2) routes all of them to rank 3. Only rank 0's C(e+1), which waits for every entry credit,
// keeps its D(e+2) counts and rows from reaching rank 3 too early. Split mode holds rank 3 between its D(e) send and
// receive launch. Rank 3 receives no D(e) rows, but an early D(e+2) count would replace rank 0's unread D(e) count in
// the LL control bank both dispatches use, and rank 3 would take D(e+2)'s rows in the reused dispatch copy as D(e)'s,
// so these rounds test copy reuse as well as the late cleanup of rank 3's LL control banks in C(e+1). Full mode holds
// rank 3 after its D(e), which it has then received, so these rounds test the late cleanup only (held before D(e),
// rank 3 would also hold rank 0, whose D(e) receive needs its count).
TEST(LlCftRmEntryCreditTest, DispatchCombineDispatchWithLateZeroRowPeer) {
    if (!env_flag_active("NCCL_EP_LL_CFT")) {
        GTEST_SKIP() << "Requires NCCL_EP_LL_CFT=1";
    }
    ScopedEnvVar combine_policy("NCCL_EP_COMBINE_LSA", cftCombinePolicy());
    ScopedEnvVar default_dispatch("NCCL_EP_DISPATCH_LSA", nullptr);
    constexpr int hidden = 1024;
    constexpr int capacity = 4;
    constexpr int tokens = capacity;  // all on rank 0
    constexpr int late = 3;  // cftRoute mode 3 sends every row here
    constexpr int rounds = 4;  // two per mode, so that D(e) runs at both epoch parities
    CftGroup group;
    auto config = cftGroupConfig(capacity, hidden * sizeof(nv_bfloat16));
    NCCL_ASSERT(ncclEpCreateGroup(&group.value, g_comm, &config));
    CftLayer layer;
    cftInitLayer<nv_bfloat16, hidden>(layer, group.value, capacity, false, tokens);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    // Run the kernels of the rounds once first, full and split, the route fill and the hold included, so that no round
    // waits for a JIT compile or a module load.
    cftUpdateRoutesOnStream(layer, 0);
    cftDelay<<<1, 1, 0, g_stream>>>(0);
    for (int it = 0; it < 2; ++it) {
        NCCL_ASSERT(cftDispatch(layer, it == 1, 0));
        expectDispatch(layer, /*counted=*/true);
        cftCompute<nv_bfloat16, hidden>(layer, it);
        NCCL_ASSERT(cftCombine(layer, it == 1));
        cftSave<nv_bfloat16, hidden>(layer, it);
    }
    cftCheck<nv_bfloat16, hidden>(layer, 2, 0);

    const unsigned long long hold = g_rank == late ? kCftReplayHoldCycles : 0;
    for (int round = 0; round < rounds; ++round) {
        const bool split = round < rounds / 2;
        SCOPED_TRACE(::testing::Message() << "round=" << round << " split=" << split);
        NCCL_ASSERT(cftDispatch(layer, split, split ? hold : 0));
        if (!split && hold != 0) {
            cftDelay<<<1, 1, 0, g_stream>>>(hold);
        }
        cftCompute<nv_bfloat16, hidden>(layer, 2 + round);
        NCCL_ASSERT(cftCombine(layer, split));
        cftSave<nv_bfloat16, hidden>(layer, round);
        // No host sync or AllReduce from the hold to D(e+2). D(e+2) sends the rows of a home no rank has, a new one
        // each round, so that a row left from an earlier round fails the check.
        const int home = kRequiredRanks + round;
        cftUpdateRoutesOnStream(layer, 3);
        cftFillLayerInput<nv_bfloat16, hidden>(layer, home);
        NCCL_ASSERT(cftDispatch(layer, split, 0));
        cftCheckReceivedRows<nv_bfloat16, hidden>(layer, 0, tokens, home);
        cftUpdateRoutesOnStream(layer, 0);
        cftFillLayerInput<nv_bfloat16, hidden>(layer, g_rank);
    }
    cftCheck<nv_bfloat16, hidden>(layer, rounds, 2);
}

} // namespace cft_rm_combine
