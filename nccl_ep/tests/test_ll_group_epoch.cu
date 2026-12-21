/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Regression test for the group-owned low-latency communication epoch ring.
 *
 * Two expert-major handles share one LL group.  Handle A uses top-k 1.
 * Handle B uses top-k 2, routing each token to its base expert and the next
 * expert with weights 0.5/0.5.  This makes B's LL payload slot stride larger
 * than A's while identity combine still recovers each original token.
 *
 * The test first executes the sequential lifecycle
 *
 *     dispatch(A), combine(A), dispatch(B), combine(B)
 *
 * which catches implementations that advance dispatch and combine on
 * independent operation-kind epochs.  It then executes the phase-batched
 * lifecycle with the larger-stride handle first:
 *
 *     dispatch(A), dispatch(B), combine(A), combine(B)
 *
 * This catches old handle-local parity and missing mixed-stride rebasing:
 * without rebasing, A's slot 1 begins inside B's larger slot 0.  Finally, it
 * executes a split dispatch for each handle:
 *
 *     dispatch(A, send_only), complete(A), combine(A)
 *     dispatch(B, send_only), complete(B), combine(B)
 *
 * and a split combine for each handle:
 *
 *     dispatch(A), combine(A, send_only), complete(A)
 *     dispatch(B), combine(B, send_only), complete(B)
 *
 * These verify that a send-only operation stages one group epoch and its
 * matching completion consumes it.  The LL RDMA buffers are group resources,
 * so a group-owned epoch must advance once for every operation, independent of
 * which handle issued it.  Each ordering is repeated and validates both
 * dispatch buffers and both identity-combine round trips on exactly four ranks.
 */

#include "test_common.h"
#include "common.hpp"
#include "device/jit/ll_dispatch_jit.cuh"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

namespace {

constexpr int kRequiredRanks = 4;
constexpr int kLlHidden = 512;
constexpr int kLlLocalExperts = kNumExperts / kRequiredRanks;
constexpr int kLlSlotsPerExpert = kRequiredRanks * kNumTokens;
constexpr int kIterations = 8;
constexpr std::array<int, 2> kLayerTopK{1, 2};

ncclEpGroup_t g_ll_group = nullptr;

// The combine kernel of the suite's expert-major handles outside CFT (kLlHidden is a whole combine tile): the
// 2-sided LSA kernel unless NCCL_EP_COMBINE_LSA asks for another one; "1sided" is rank-major only.
nccl_ep::ll::LlCombineKernel expected_expert_major_combine_kernel() {
    const char* request = getenv("NCCL_EP_COMBINE_LSA");
    if (request == nullptr || strcmp(request, "2sided") == 0) {
        return nccl_ep::ll::LlCombineKernel::k2SidedLsa;
    }
    if (strcmp(request, "lamport") == 0) {
        return nccl_ep::ll::LlCombineKernel::k2SidedLamportLsa;
    }
    return nccl_ep::ll::LlCombineKernel::kDefault;
}

struct LayerState {
    int top_k = 0;
    ncclEpHandle_t handle = nullptr;

    int64_t* d_topk = nullptr;
    nv_bfloat16* d_input = nullptr;
    nv_bfloat16* d_dispatched = nullptr;
    nv_bfloat16* d_combined = nullptr;
    float* d_weights = nullptr;
    int32_t* d_expert_counts = nullptr;

    ncclEpTensor_t* topk = nullptr;
    ncclEpTensor_t* input = nullptr;
    ncclEpTensor_t* dispatched = nullptr;
    ncclEpTensor_t* combined = nullptr;
    ncclEpTensor_t* weights = nullptr;
    ncclEpTensor_t* expert_counts = nullptr;
};

float token_value(int layer, int iteration, int source_rank, int token) {
    // All values stay in [1, 256], where integer values are exactly representable
    // as BF16.  The disjoint A/B ranges make cross-handle corruption obvious.
    return static_cast<float>(1 + iteration * 32 + layer * 16 + source_rank * kNumTokens + token);
}

// The LL group the suite's tests share.
ncclResult_t create_suite_group() {
    ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
    config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    config.num_experts = kNumExperts;
    config.max_dispatch_tokens_per_rank = kNumTokens;
    config.max_token_bytes = kLlHidden * sizeof(nv_bfloat16);
    config.rdma_buffer_size = NCCL_EP_AUTO;
    config.num_qp_per_rank = NCCL_EP_AUTO;
    config.num_channels = NCCL_EP_AUTO;
    return ncclEpCreateGroup(&g_ll_group, g_comm, &config);
}

enum class BootstrapStatus {
    kReady,
    kSkip,
    kError,
};

bool exchange_uid_checked(ncclUniqueId* uid) {
    const size_t size = sizeof(*uid);
    if (g_rank == 0) {
        const ncclResult_t ret = ncclGetUniqueId(uid);
        if (ret != ncclSuccess) {
            fprintf(stderr, "Rank 0: ncclGetUniqueId failed (err=%d)\n", ret);
            return false;
        }

        FILE* file = fopen(g_uid_file.c_str(), "wb");
        if (!file) {
            fprintf(stderr, "Rank 0: failed to open UID file %s for writing\n", g_uid_file.c_str());
            return false;
        }
        const size_t written = fwrite(uid, 1, size, file);
        const int close_ret = fclose(file);
        if (written != size || close_ret != 0) {
            fprintf(stderr, "Rank 0: failed to write UID file %s\n", g_uid_file.c_str());
            return false;
        }
        return true;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (std::chrono::steady_clock::now() < deadline) {
        FILE* file = fopen(g_uid_file.c_str(), "rb");
        if (file) {
            if (fseek(file, 0, SEEK_END) != 0) {
                fclose(file);
                fprintf(stderr, "Rank %d: failed to seek UID file %s\n", g_rank, g_uid_file.c_str());
                return false;
            }
            const long file_size = ftell(file);
            if (file_size < 0) {
                fclose(file);
                fprintf(stderr, "Rank %d: failed to size UID file %s\n", g_rank, g_uid_file.c_str());
                return false;
            }
            if (static_cast<size_t>(file_size) >= size) {
                rewind(file);
                const size_t read = fread(uid, 1, size, file);
                const int close_ret = fclose(file);
                if (read != size || close_ret != 0) {
                    fprintf(stderr, "Rank %d: failed to read UID file %s\n", g_rank, g_uid_file.c_str());
                    return false;
                }
                return true;
            }
            fclose(file);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    fprintf(stderr, "Rank %d: timed out waiting for UID file %s\n", g_rank, g_uid_file.c_str());
    return false;
}

BootstrapStatus ll_bootstrap(int argc, char* argv[]) {
    ep_parse_args(argc, argv, "nccl_ep_test_ll_group_epoch_uid");
    ::testing::InitGoogleTest(&argc, argv);

    if (g_rank >= g_nranks) {
        fprintf(stderr, "Invalid rank %d for %d ranks\n", g_rank, g_nranks);
        return BootstrapStatus::kError;
    }
    // A wrong world size is a harness misconfiguration, not an environment
    // limitation: this regression only reproduces the group-owned epoch race
    // with two handles across exactly kRequiredRanks ranks. Skipping here would
    // exit 0 and report a pass while testing nothing, which is how this suite
    // stayed invisible in the first place. Fail loudly instead.
    if (g_nranks != kRequiredRanks) {
        fprintf(
            stderr,
            "FATAL: LL group epoch regression requires exactly %d ranks (got %d). "
            "Launch it with --nranks=%d; do not scale it to the GPU count.\n",
            kRequiredRanks,
            g_nranks,
            kRequiredRanks);
        return BootstrapStatus::kError;
    }

    int device_count = 0;
    cudaError_t cuda_ret = cudaGetDeviceCount(&device_count);
    if (cuda_ret != cudaSuccess || device_count == 0) {
        fprintf(
            stderr,
            "Rank %d: cudaGetDeviceCount failed or found no devices (err=%s, count=%d)\n",
            g_rank,
            cudaGetErrorString(cuda_ret),
            device_count);
        return BootstrapStatus::kError;
    }

    cuda_ret = cudaSetDevice(g_rank % device_count);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "Rank %d: cudaSetDevice failed: %s\n", g_rank, cudaGetErrorString(cuda_ret));
        return BootstrapStatus::kError;
    }

    int device = 0;
    int major = 0;
    cuda_ret = cudaGetDevice(&device);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "Rank %d: cudaGetDevice failed: %s\n", g_rank, cudaGetErrorString(cuda_ret));
        return BootstrapStatus::kError;
    }
    cuda_ret = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "Rank %d: cudaDeviceGetAttribute failed: %s\n", g_rank, cudaGetErrorString(cuda_ret));
        return BootstrapStatus::kError;
    }
    if (major < 9) {
        if (g_rank == 0) printf("SKIP: SM_90+ required (this device is SM_%d0)\n", major);
        return BootstrapStatus::kSkip;
    }

    ncclUniqueId uid{};
    if (!exchange_uid_checked(&uid)) return BootstrapStatus::kError;

    ncclResult_t ret = ncclCommInitRank(&g_comm, g_nranks, uid, g_rank);
    if (ret != ncclSuccess) {
        fprintf(stderr, "Rank %d: ncclCommInitRank failed (err=%d)\n", g_rank, ret);
        return BootstrapStatus::kError;
    }

    cuda_ret = cudaStreamCreate(&g_stream);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "Rank %d: cudaStreamCreate failed: %s\n", g_rank, cudaGetErrorString(cuda_ret));
        return BootstrapStatus::kError;
    }

    ret = create_suite_group();
    if (ret != ncclSuccess) {
        fprintf(stderr, "Rank %d: ncclEpCreateGroup(LL) failed (err=%d)\n", g_rank, ret);
        return BootstrapStatus::kError;
    }

    cuda_ret = cudaStreamSynchronize(g_stream);
    if (cuda_ret != cudaSuccess) {
        fprintf(stderr, "Rank %d: initial stream synchronization failed: %s\n", g_rank, cudaGetErrorString(cuda_ret));
        return BootstrapStatus::kError;
    }
    return BootstrapStatus::kReady;
}

void ll_teardown() {
    if (g_ll_group) ncclEpGroupDestroy(g_ll_group);
    if (g_stream) cudaStreamDestroy(g_stream);
    if (g_comm) ncclCommDestroy(g_comm);
    if (g_rank == 0) remove(g_uid_file.c_str());
}

void destroy_layer(LayerState& layer) {
    if (layer.handle) ncclEpHandleDestroy(layer.handle);
    if (layer.topk) ncclEpTensorDestroy(layer.topk);
    if (layer.input) ncclEpTensorDestroy(layer.input);
    if (layer.dispatched) ncclEpTensorDestroy(layer.dispatched);
    if (layer.combined) ncclEpTensorDestroy(layer.combined);
    if (layer.weights) ncclEpTensorDestroy(layer.weights);
    if (layer.expert_counts) ncclEpTensorDestroy(layer.expert_counts);

    if (layer.d_topk) cudaFree(layer.d_topk);
    if (layer.d_input) cudaFree(layer.d_input);
    if (layer.d_dispatched) cudaFree(layer.d_dispatched);
    if (layer.d_combined) cudaFree(layer.d_combined);
    if (layer.d_weights) cudaFree(layer.d_weights);
    if (layer.d_expert_counts) cudaFree(layer.d_expert_counts);
}

class LayerArrayGuard {
public:
    LayerArrayGuard() = default;
    ~LayerArrayGuard() {
        for (LayerState& layer : layers) destroy_layer(layer);
    }

    LayerArrayGuard(const LayerArrayGuard&) = delete;
    LayerArrayGuard& operator=(const LayerArrayGuard&) = delete;

    std::array<LayerState, 2> layers{};
};

// NCCL_EP_DISPATCH_LSA as the library resolves it (run_tests.sh repeats the suite with simt and universal).
nccl_ep::ll::NcclEpDispatchLsaMode group_dispatch_lsa_mode() {
    const char* mode = getenv("NCCL_EP_DISPATCH_LSA");
    if (mode != nullptr && strcasecmp(mode, "simt") == 0) {
        return nccl_ep::ll::NcclEpDispatchLsaMode::kSimt;
    }
    if (mode != nullptr && strcasecmp(mode, "universal") == 0) {
        return nccl_ep::ll::NcclEpDispatchLsaMode::kUniversal;
    }
    return nccl_ep::ll::NcclEpDispatchLsaMode::kTma;
}

}  // namespace

TEST(LlGroupEpochTest, TwoHandlesFullAndStagedLifecycles) {
    LayerArrayGuard layer_guard;
    auto& layers = layer_guard.layers;
    const size_t input_elems = static_cast<size_t>(kNumTokens) * kLlHidden;
    const size_t dispatched_elems =
        static_cast<size_t>(kLlLocalExperts) * kLlSlotsPerExpert * kLlHidden;

    for (int layer_idx = 0; layer_idx < static_cast<int>(layers.size()); ++layer_idx) {
        LayerState& layer = layers[layer_idx];
        layer.top_k = kLayerTopK[layer_idx];
        const size_t routing_elems = static_cast<size_t>(kNumTokens) * layer.top_k;

        CUDA_ASSERT(cudaMalloc(&layer.d_topk, routing_elems * sizeof(int64_t)));
        CUDA_ASSERT(cudaMalloc(&layer.d_input, input_elems * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&layer.d_dispatched, dispatched_elems * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&layer.d_combined, input_elems * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&layer.d_weights, routing_elems * sizeof(float)));
        CUDA_ASSERT(cudaMalloc(&layer.d_expert_counts, kLlLocalExperts * sizeof(int32_t)));

        std::vector<int64_t> topk(routing_elems);
        std::vector<float> weights(routing_elems);
        for (int token = 0; token < kNumTokens; ++token) {
            const int base_expert = (g_rank * kNumTokens + token) % kNumExperts;
            for (int route = 0; route < layer.top_k; ++route) {
                const size_t idx = static_cast<size_t>(token) * layer.top_k + route;
                topk[idx] = (base_expert + route) % kNumExperts;
                weights[idx] = 1.0f / static_cast<float>(layer.top_k);
            }
        }
        CUDA_ASSERT(cudaMemcpy(
            layer.d_topk, topk.data(), routing_elems * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_ASSERT(cudaMemcpy(
            layer.d_weights, weights.data(), routing_elems * sizeof(float), cudaMemcpyHostToDevice));

        NCCL_ASSERT(epTensorCreate(&layer.topk, 2, ncclInt64, layer.d_topk, kNumTokens, layer.top_k));
        NCCL_ASSERT(epTensorCreate(&layer.input, 2, ncclBfloat16, layer.d_input, kNumTokens, kLlHidden));
        NCCL_ASSERT(epTensorCreate(
            &layer.dispatched,
            3,
            ncclBfloat16,
            layer.d_dispatched,
            kLlLocalExperts,
            kLlSlotsPerExpert,
            kLlHidden));
        NCCL_ASSERT(epTensorCreate(&layer.combined, 2, ncclBfloat16, layer.d_combined, kNumTokens, kLlHidden));
        NCCL_ASSERT(epTensorCreate(
            &layer.weights, 2, ncclFloat32, layer.d_weights, kNumTokens, layer.top_k));
        NCCL_ASSERT(epTensorCreate(
            &layer.expert_counts, 1, ncclInt32, layer.d_expert_counts, kLlLocalExperts));

        NCCL_ASSERT(ncclEpCreateHandle(
            &layer.handle,
            g_ll_group,
            NCCL_EP_LAYOUT_EXPERT_MAJOR,
            layer.topk,
            nullptr,
            nullptr,
            g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        ASSERT_NE(layer.handle, nullptr);
    }

    for (int ordering_idx = 0; ordering_idx < 4; ++ordering_idx) {
        const bool phase_batched = ordering_idx == 1;
        const bool split_dispatch = ordering_idx == 2;
        const bool split_combine = ordering_idx == 3;
        for (int iteration = 0; iteration < kIterations; ++iteration) {
            SCOPED_TRACE(::testing::Message() << "ordering="
                         << (phase_batched ? "D(A),D(B),C(A),C(B)"
                                           : split_dispatch ? "D_send(A),Complete(A),C(A),D_send(B),Complete(B),C(B)"
                                           : split_combine ? "D(A),C_send(A),Complete(A),D(B),C_send(B),Complete(B)"
                                                           : "D(A),C(A),D(B),C(B)"));
            std::array<std::vector<nv_bfloat16>, 2> host_inputs;
            for (int layer_idx = 0; layer_idx < static_cast<int>(layers.size()); ++layer_idx) {
                LayerState& layer = layers[layer_idx];
                host_inputs[layer_idx].resize(input_elems);
                for (int token = 0; token < kNumTokens; ++token) {
                    nv_bfloat16 value = __float2bfloat16(token_value(layer_idx, iteration, g_rank, token));
                    std::fill_n(host_inputs[layer_idx].begin() + token * kLlHidden, kLlHidden, value);
                }
                CUDA_ASSERT(cudaMemcpy(
                    layer.d_input,
                    host_inputs[layer_idx].data(),
                    input_elems * sizeof(nv_bfloat16),
                    cudaMemcpyHostToDevice));
                CUDA_ASSERT(cudaMemset(layer.d_dispatched, 0, dispatched_elems * sizeof(nv_bfloat16)));
                CUDA_ASSERT(cudaMemset(layer.d_combined, 0, input_elems * sizeof(nv_bfloat16)));
                // Not zero: the kernel, not the caller, resets every expert's count.
                CUDA_ASSERT(cudaMemset(layer.d_expert_counts, 0x7f, kLlLocalExperts * sizeof(int32_t)));
            }

            auto dispatch = [](LayerState& layer, bool send_only = false) {
                ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
                ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
                ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
                ncclEpDispatchConfig_t config = NCCL_EP_DISPATCH_CONFIG_INIT;
                config.send_only = send_only;
                inputs.tokens = layer.input;
                outputs.tokens = layer.dispatched;
                layout_info.expert_counters = layer.expert_counts;
                return ncclEpDispatch(layer.handle, &inputs, &outputs, &layout_info, &config, g_stream);
            };

            auto combine = [](LayerState& layer, bool send_only = false) {
                ncclEpCombineInputs_t inputs = NCCL_EP_COMBINE_INPUTS_INIT;
                ncclEpCombineOutputs_t outputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
                ncclEpCombineConfig_t config = NCCL_EP_COMBINE_CONFIG_INIT;
                config.send_only = send_only;
                inputs.tokens = layer.dispatched;
                outputs.tokens = layer.combined;
                outputs.topk_weights = layer.weights;
                return ncclEpCombine(layer.handle, &inputs, &outputs, &config, g_stream);
            };

            auto complete = [](LayerState& layer) {
                return ncclEpComplete(layer.handle, nullptr, g_stream);
            };

            if (phase_batched) {
                NCCL_ASSERT(dispatch(layers[0]));
                NCCL_ASSERT(dispatch(layers[1]));
                NCCL_ASSERT(combine(layers[0]));
                NCCL_ASSERT(combine(layers[1]));
            } else if (split_dispatch) {
                NCCL_ASSERT(dispatch(layers[0], true));
                NCCL_ASSERT(complete(layers[0]));
                NCCL_ASSERT(combine(layers[0]));
                NCCL_ASSERT(dispatch(layers[1], true));
                NCCL_ASSERT(complete(layers[1]));
                NCCL_ASSERT(combine(layers[1]));
            } else if (split_combine) {
                NCCL_ASSERT(dispatch(layers[0]));
                NCCL_ASSERT(combine(layers[0], true));
                NCCL_ASSERT(complete(layers[0]));
                NCCL_ASSERT(dispatch(layers[1]));
                NCCL_ASSERT(combine(layers[1], true));
                NCCL_ASSERT(complete(layers[1]));
            } else {
                NCCL_ASSERT(dispatch(layers[0]));
                NCCL_ASSERT(combine(layers[0]));
                NCCL_ASSERT(dispatch(layers[1]));
                NCCL_ASSERT(combine(layers[1]));
            }
            if (!env_flag_active("NCCL_EP_LL_CFT")) {
                EXPECT_EQ(ncclEpGroup_test_getLastLlCombineKernel(g_ll_group),
                          static_cast<int>(expected_expert_major_combine_kernel()));
            }
            CUDA_ASSERT(cudaStreamSynchronize(g_stream));

            for (int layer_idx = 0; layer_idx < static_cast<int>(layers.size()); ++layer_idx) {
                LayerState& layer = layers[layer_idx];
                std::array<int32_t, kLlLocalExperts> counts{};
                std::vector<nv_bfloat16> dispatched(dispatched_elems);
                std::vector<nv_bfloat16> combined(input_elems);
                CUDA_ASSERT(cudaMemcpy(
                    counts.data(),
                    layer.d_expert_counts,
                    sizeof(counts),
                    cudaMemcpyDeviceToHost));
                CUDA_ASSERT(cudaMemcpy(
                    dispatched.data(),
                    layer.d_dispatched,
                    dispatched_elems * sizeof(nv_bfloat16),
                    cudaMemcpyDeviceToHost));
                CUDA_ASSERT(cudaMemcpy(
                    combined.data(),
                    layer.d_combined,
                    input_elems * sizeof(nv_bfloat16),
                    cudaMemcpyDeviceToHost));

                for (int local_expert = 0; local_expert < kLlLocalExperts; ++local_expert) {
                    const int global_expert = g_rank * kLlLocalExperts + local_expert;
                    std::multiset<float> expected;
                    for (int source_rank = 0; source_rank < kRequiredRanks; ++source_rank) {
                        for (int token = 0; token < kNumTokens; ++token) {
                            const int base_expert =
                                (source_rank * kNumTokens + token) % kNumExperts;
                            for (int route = 0; route < layer.top_k; ++route) {
                                if ((base_expert + route) % kNumExperts == global_expert) {
                                    expected.insert(
                                        token_value(layer_idx, iteration, source_rank, token));
                                }
                            }
                        }
                    }

                    EXPECT_EQ(counts[local_expert], static_cast<int32_t>(expected.size()))
                        << "rank=" << g_rank << " layer=" << layer_idx << " iteration=" << iteration
                        << " local_expert=" << local_expert;

                    std::multiset<float> actual;

                    const int valid_slots =
                        std::max(0, std::min(counts[local_expert], kLlSlotsPerExpert));
                    for (int slot = 0; slot < valid_slots; ++slot) {
                        const size_t base =
                            (static_cast<size_t>(local_expert) * kLlSlotsPerExpert + slot) * kLlHidden;
                        const float value = __bfloat162float(dispatched[base]);
                        actual.insert(value);
                        for (int hidden = 1; hidden < kLlHidden; ++hidden) {
                            EXPECT_EQ(__bfloat162float(dispatched[base + hidden]), value)
                                << "rank=" << g_rank << " layer=" << layer_idx << " iteration=" << iteration
                                << " expert=" << local_expert << " slot=" << slot << " hidden=" << hidden;
                        }
                    }
                    EXPECT_EQ(actual, expected)
                        << "rank=" << g_rank << " layer=" << layer_idx << " iteration=" << iteration
                        << " local_expert=" << local_expert;
                }

                for (int token = 0; token < kNumTokens; ++token) {
                    const float expected = token_value(layer_idx, iteration, g_rank, token);
                    for (int hidden = 0; hidden < kLlHidden; ++hidden) {
                        EXPECT_EQ(__bfloat162float(combined[token * kLlHidden + hidden]), expected)
                            << "rank=" << g_rank << " layer=" << layer_idx << " iteration=" << iteration
                            << " token=" << token << " hidden=" << hidden;
                    }
                }
            }
        }
    }

}

namespace {

// An LL group of one local expert per rank, created by a test in place of the suite's group and destroyed with it;
// the suite's group is then created again, so the tests do not depend on their order.
struct OwnGroup {
    ncclEpGroup_t group = nullptr;

    ~OwnGroup() {
        if (group) {
            EXPECT_EQ(ncclEpGroupDestroy(group), ncclSuccess);
        }
        if (g_ll_group == nullptr) {
            EXPECT_EQ(create_suite_group(), ncclSuccess);
        }
    }

    void create(size_t token_bytes, size_t rdma_buffer_size) {
        // One LL group at a time on the communicator.
        if (g_ll_group != nullptr) {
            NCCL_ASSERT(ncclEpGroupDestroy(g_ll_group));
            g_ll_group = nullptr;
        }
        ncclEpGroupConfig_t config = NCCL_EP_GROUP_CONFIG_INIT;
        config.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
        config.num_experts = kRequiredRanks;
        config.max_dispatch_tokens_per_rank = kNumTokens;
        config.max_token_bytes = token_bytes;
        config.rdma_buffer_size = rdma_buffer_size;
        config.num_qp_per_rank = NCCL_EP_AUTO;
        config.num_channels = NCCL_EP_AUTO;
        NCCL_ASSERT(ncclEpCreateGroup(&group, g_comm, &config));
    }
};

// Device buffers, tensors and the handle of one expert-major dispatch on an OwnGroup.
struct ExpertMajorDispatch {
    int64_t* d_topk = nullptr;
    nv_bfloat16* d_input = nullptr;
    nv_bfloat16* d_output = nullptr;
    int32_t* d_counts = nullptr;
    ncclEpTensor_t* t_topk = nullptr;
    ncclEpTensor_t* t_input = nullptr;
    ncclEpTensor_t* t_output = nullptr;
    ncclEpTensor_t* t_counts = nullptr;
    ncclEpHandle_t handle = nullptr;

    ~ExpertMajorDispatch() {
        if (handle) {
            ncclEpHandleDestroy(handle);
        }
        for (ncclEpTensor_t* tensor : {t_topk, t_input, t_output, t_counts}) {
            if (tensor) {
                ncclEpTensorDestroy(tensor);
            }
        }
        for (void* buffer : {static_cast<void*>(d_topk), static_cast<void*>(d_input), static_cast<void*>(d_output),
                             static_cast<void*>(d_counts)}) {
            if (buffer) {
                cudaFree(buffer);
            }
        }
    }

    static float value(int source_rank, int token) {
        return static_cast<float>(1 + source_rank * kNumTokens + token);
    }

    // Token `token` of rank r goes to experts (r * kNumTokens + token + route) % kRequiredRanks.
    void create_tensors(int hidden, int top_k) {
        const size_t routing_elems = static_cast<size_t>(kNumTokens) * top_k;
        const size_t input_elems = static_cast<size_t>(kNumTokens) * hidden;
        const size_t output_elems = static_cast<size_t>(kLlSlotsPerExpert) * hidden;
        CUDA_ASSERT(cudaMalloc(&d_topk, routing_elems * sizeof(int64_t)));
        CUDA_ASSERT(cudaMalloc(&d_input, input_elems * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_output, output_elems * sizeof(nv_bfloat16)));
        CUDA_ASSERT(cudaMalloc(&d_counts, sizeof(int32_t)));
        std::vector<int64_t> topk(routing_elems);
        std::vector<nv_bfloat16> input(input_elems);
        for (int token = 0; token < kNumTokens; ++token) {
            for (int route = 0; route < top_k; ++route) {
                topk[static_cast<size_t>(token) * top_k + route] =
                    (g_rank * kNumTokens + token + route) % kRequiredRanks;
            }
            std::fill_n(input.begin() + token * hidden, hidden, __float2bfloat16(value(g_rank, token)));
        }
        CUDA_ASSERT(cudaMemcpy(d_topk, topk.data(), routing_elems * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_ASSERT(cudaMemcpy(d_input, input.data(), input_elems * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
        NCCL_ASSERT(epTensorCreate(&t_topk, 2, ncclInt64, d_topk, kNumTokens, top_k));
        NCCL_ASSERT(epTensorCreate(&t_input, 2, ncclBfloat16, d_input, kNumTokens, hidden));
        NCCL_ASSERT(epTensorCreate(&t_output, 3, ncclBfloat16, d_output, 1, kLlSlotsPerExpert, hidden));
        NCCL_ASSERT(epTensorCreate(&t_counts, 1, ncclInt32, d_counts, 1));
    }

    void create_handle(ncclEpGroup_t group, int hidden, int top_k) {
        create_tensors(hidden, top_k);
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
        NCCL_ASSERT(ncclEpCreateHandle(&handle, group, NCCL_EP_LAYOUT_EXPERT_MAJOR, t_topk, nullptr, nullptr, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));
        ASSERT_NE(handle, nullptr);
    }

    // One dispatch; every token routed to this rank's expert (expert g_rank) must arrive, whole.
    void dispatch_and_check(int hidden, int top_k) {
        const size_t output_elems = static_cast<size_t>(kLlSlotsPerExpert) * hidden;
        CUDA_ASSERT(cudaMemset(d_output, 0, output_elems * sizeof(nv_bfloat16)));
        // Not zero: the kernel, not the caller, resets the count.
        CUDA_ASSERT(cudaMemset(d_counts, 0x7f, sizeof(int32_t)));
        ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
        ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
        ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
        ncclEpDispatchConfig_t dispatch_config = NCCL_EP_DISPATCH_CONFIG_INIT;
        inputs.tokens = t_input;
        outputs.tokens = t_output;
        layout_info.expert_counters = t_counts;
        NCCL_ASSERT(ncclEpDispatch(handle, &inputs, &outputs, &layout_info, &dispatch_config, g_stream));
        CUDA_ASSERT(cudaStreamSynchronize(g_stream));

        int32_t count = 0;
        std::vector<nv_bfloat16> output(output_elems);
        CUDA_ASSERT(cudaMemcpy(&count, d_counts, sizeof(count), cudaMemcpyDeviceToHost));
        CUDA_ASSERT(cudaMemcpy(output.data(), d_output, output_elems * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
        std::multiset<float> expected;
        for (int source_rank = 0; source_rank < kRequiredRanks; ++source_rank) {
            for (int token = 0; token < kNumTokens; ++token) {
                for (int route = 0; route < top_k; ++route) {
                    if ((source_rank * kNumTokens + token + route) % kRequiredRanks == g_rank) {
                        expected.insert(value(source_rank, token));
                    }
                }
            }
        }
        EXPECT_EQ(count, static_cast<int32_t>(expected.size())) << "rank=" << g_rank;
        std::multiset<float> actual;
        for (int slot = 0; slot < std::max(0, std::min(count, kLlSlotsPerExpert)); ++slot) {
            const float first = __bfloat162float(output[static_cast<size_t>(slot) * hidden]);
            actual.insert(first);
            for (int element = 1; element < hidden; ++element) {
                EXPECT_EQ(__bfloat162float(output[static_cast<size_t>(slot) * hidden + element]), first)
                    << "rank=" << g_rank << " slot=" << slot << " element=" << element;
            }
        }
        EXPECT_EQ(actual, expected) << "rank=" << g_rank;
    }
};

}  // namespace

// The STORE dispatch kernel NCCL_EP_DISPATCH_LSA selects for a full warp tile (TMA when unset).
static nccl_ep::ll::jit::LlDispatchAlgo expected_store_dispatch_algo() {
    switch (group_dispatch_lsa_mode()) {
        case nccl_ep::ll::NcclEpDispatchLsaMode::kSimt:
            return nccl_ep::ll::jit::LlDispatchAlgo::k2SidedLsaSimt;
        case nccl_ep::ll::NcclEpDispatchLsaMode::kUniversal:
            return nccl_ep::ll::jit::LlDispatchAlgo::kDefault;
        default:
            return nccl_ep::ll::jit::LlDispatchAlgo::k2SidedLsaTma;
    }
}

// An expert-major handle is sized for the dispatch header of the LSA kernels (the rank-major one). One local expert
// per rank and a 32-byte token row make dispatch, not combine, set the slot size, so the handle's own, smaller header
// would give a smaller layout: a user-specified rdma_buffer_size of that size is rejected at handle creation.
// In a CFT group the handle runs the general kernels only and keeps its own header: the same size holds it,
// and its dispatch places every token.
TEST(LlGroupEpochTest, UserBufferSizedForExpertMajorHeader) {
    constexpr int kTopK = 2;
    constexpr int kHiddenSmall = 16;
    const size_t tokenBytes = kHiddenSmall * sizeof(nv_bfloat16);
    const size_t ownBytes = nccl_ep::LowLatencyLayout(
        kNumTokens, tokenBytes, kRequiredRanks, kRequiredRanks, kTopK, NCCL_EP_LAYOUT_EXPERT_MAJOR, 0,
        NCCL_EP_LAYOUT_EXPERT_MAJOR).total_bytes;
    const size_t lsaBytes = nccl_ep::LowLatencyLayout(
        kNumTokens, tokenBytes, kRequiredRanks, kRequiredRanks, kTopK, NCCL_EP_LAYOUT_EXPERT_MAJOR, 0,
        NCCL_EP_LAYOUT_RANK_MAJOR).total_bytes;
    ASSERT_LT(ownBytes, lsaBytes);

    OwnGroup own;
    own.create(tokenBytes, ownBytes);
    if (HasFatalFailure()) {
        return;
    }
    ExpertMajorDispatch dispatch;
    if (env_flag_active("NCCL_EP_LL_CFT")) {
        dispatch.create_handle(own.group, kHiddenSmall, kTopK);
        if (HasFatalFailure()) {
            return;
        }
        dispatch.dispatch_and_check(kHiddenSmall, kTopK);
        EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchAlgo(own.group),
                  static_cast<int>(nccl_ep::ll::jit::LlDispatchAlgo::kDefault));
        return;
    }
    dispatch.create_tensors(kHiddenSmall, kTopK);
    if (HasFatalFailure()) {
        return;
    }
    EXPECT_EQ(
        ncclEpCreateHandle(
            &dispatch.handle, own.group, NCCL_EP_LAYOUT_EXPERT_MAJOR, dispatch.t_topk, nullptr, nullptr, g_stream),
        ncclInvalidUsage);
    EXPECT_EQ(dispatch.handle, nullptr);
}

// A buffer of exactly the layout with the header of the LSA kernels holds the handle; its dispatch (a full warp
// tile) runs the kernel NCCL_EP_DISPATCH_LSA selects.
TEST(LlGroupEpochTest, UserBufferSizedForLsaHeaderRunsTheSelectedKernel) {
    constexpr int kTopK = 2;
    const size_t tokenBytes = kLlHidden * sizeof(nv_bfloat16);
    const size_t lsaBytes = nccl_ep::LowLatencyLayout(
        kNumTokens, tokenBytes, kRequiredRanks, kRequiredRanks, kTopK, NCCL_EP_LAYOUT_EXPERT_MAJOR, 0,
        NCCL_EP_LAYOUT_RANK_MAJOR).total_bytes;
    OwnGroup own;
    {
        // lsaBytes has no Lamport landing region. The group reads the variable once, at creation.
        ScopedEnvVar twoSided{"NCCL_EP_COMBINE_LSA", "2sided"};
        own.create(tokenBytes, lsaBytes);
    }
    if (HasFatalFailure()) {
        return;
    }
    ExpertMajorDispatch dispatch;
    dispatch.create_handle(own.group, kLlHidden, kTopK);
    if (HasFatalFailure()) {
        return;
    }
    dispatch.dispatch_and_check(kLlHidden, kTopK);
    if (env_flag_active("NCCL_EP_LL_CFT")) {
        return;
    }
    EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchAlgo(own.group), static_cast<int>(expected_store_dispatch_algo()));
}

// A full warp tile on the device's own budget: the dispatch kernel follows NCCL_EP_DISPATCH_LSA (TMA when unset) and
// resets the expert count itself.
TEST(LlGroupEpochTest, ExpertMajorDispatchRunsTheSelectedKernel) {
    constexpr int kTopK = 2;
    OwnGroup own;
    own.create(kLlHidden * sizeof(nv_bfloat16), NCCL_EP_AUTO);
    if (HasFatalFailure()) {
        return;
    }
    ExpertMajorDispatch dispatch;
    dispatch.create_handle(own.group, kLlHidden, kTopK);
    if (HasFatalFailure()) {
        return;
    }
    for (int iteration = 0; iteration < 3; ++iteration) {
        dispatch.dispatch_and_check(kLlHidden, kTopK);
        if (HasFatalFailure()) {
            return;
        }
    }
    if (env_flag_active("NCCL_EP_LL_CFT")) {
        return;
    }
    EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchAlgo(own.group), static_cast<int>(expected_store_dispatch_algo()));
}

// A group whose TMA stage ring cannot fit: dispatch takes the SIMT LSA kernel and places every token (rank-major:
// DsFp8RankMajorWithoutRoomForTmaStagesRunsSimt in test_quantization_recipe.cu).
TEST(LlGroupEpochTest, ExpertMajorWithoutRoomForTmaStagesRunsSimt) {
    constexpr int kTopK = 2;
    OwnGroup own;
    // The store path, whatever NCCL_EP_LL_CFT the suite runs with: the budget below is under what a CFT kernel
    // needs. Declared after `own`, so the suite's group is recreated with the caller's setting.
    ScopedEnvVar storePath{"NCCL_EP_LL_CFT", "0"};
    own.create(kLlHidden * sizeof(nv_bfloat16), NCCL_EP_AUTO);
    if (HasFatalFailure()) {
        return;
    }
    // Below one stage (token row, header, barrier) plus the static reserve.
    NCCL_ASSERT(ncclEpGroup_test_setMaxDynamicSmem(own.group, 2048));
    ExpertMajorDispatch dispatch;
    dispatch.create_handle(own.group, kLlHidden, kTopK);
    if (HasFatalFailure()) {
        return;
    }
    for (int iteration = 0; iteration < 3; ++iteration) {
        dispatch.dispatch_and_check(kLlHidden, kTopK);
        if (HasFatalFailure()) {
            return;
        }
    }
    const auto expected = group_dispatch_lsa_mode() == nccl_ep::ll::NcclEpDispatchLsaMode::kUniversal
        ? nccl_ep::ll::jit::LlDispatchAlgo::kDefault
        : nccl_ep::ll::jit::LlDispatchAlgo::k2SidedLsaSimt;
    EXPECT_EQ(ncclEpGroup_test_getLastLlDispatchAlgo(own.group), static_cast<int>(expected));
}

#include "test_ll_cft_rm_combine.cuh"

int main(int argc, char* argv[]) {
    const BootstrapStatus bootstrap = ll_bootstrap(argc, argv);
    if (bootstrap == BootstrapStatus::kSkip) return EXIT_SUCCESS;
    if (bootstrap == BootstrapStatus::kError) {
        ll_teardown();
        return EXIT_FAILURE;
    }

    const int result = RUN_ALL_TESTS();
    ll_teardown();
    return result;
}
