/* SPDX-License-Identifier: Apache-2.0 */
// MPI regression for the unused-row contract of LL rank-major CFT zero-copy dispatch: with a
// group capacity of R rows per source, every ID row at or beyond a source's live count must be
// -1 after each dispatch, across routing updates and captured graph replays.
// The token and scale outputs alternate between two registered window sets, and every graph is
// captured on the other set before the step's eager dispatches.
// Build: make -C nccl_ep MPI=1 ll_cft_recv_tail
// Run on one supported CFT NVLink team:
//   mpirun -n 8 test_ll_cft_recv_tail [R=16, up to 4096] [topk=8] [replays=3] [hidden=7168] [uniform=0] [form] [experts] [weights=fp32]
// Per step the sources carry the counts R, 1, 0, R-1, 2, R. By default they are rotated by source,
// so one dispatch mixes them. With NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS at or above R every rank runs
// the compact counted kernel, otherwise the general kernel. uniform=1 gives every source the same
// count per step.
// LL_CFT_RECV_TAIL_TIMING=1 prints each rank's wall time per graph replay (informational).
// hidden is the token row in bytes. form selects the payload: fp8 = forwarded FP8 with FP32 scales
// per 128 (DeepSeek-V3 at hidden 7168, the default), mxfp8 = FP8 with uint8 scales per 32 (V4-Pro at
// hidden 7168, V4-Flash at 5120; the default at topk=6), nvfp4 = packed fp4x2 rows with one uint8
// scale per 16 values (hidden 8192 is a 16384-value row), bf16 = unquantized BF16 tokens without
// scales. topk is 1 to 16; experts defaults to 384 at topk=6, 512 at topk=16 and 256 otherwise.
// weights selects the routing weight tensors: fp32 or bf16.
#include <mpi.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include <nccl_ep.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_OK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s\n", #expr, cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 2); } } while (0)
#define NCCL_OK(expr) do { ncclResult_t e = (expr); if (e != ncclSuccess) { \
    fprintf(stderr, "NCCL %s: %s\n", #expr, ncclGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD, 3); } } while (0)

constexpr int kMaxCapacity = 4096;
constexpr int kMaxHidden = 16384;
constexpr int kDefaultHidden = 7168;
static int gHidden = kDefaultHidden;  // token row bytes, argv[4]
enum class Form { kFp8, kMxfp8, kNvfp4, kBf16 };
static Form gForm = Form::kFp8;
constexpr size_t kGuardBytes = 4096;
constexpr unsigned char kCanary = 0xa5;

template <typename... Dims>
ncclEpTensor_t* tensor(ncclDataType_t dtype, void* data, Dims... dims) {
    const size_t sizes[] = {static_cast<size_t>(dims)...};
    ncclEpTensor_t* result = nullptr;
    NCCL_OK(ncclEpTensorAlloc(&result, sizeof...(dims), dtype, sizes, nullptr));
    result->data = data;
    return result;
}

struct OutputBuffer {
    unsigned char* data = nullptr;
    size_t logicalBytes = 0;
    size_t allocatedBytes = 0;
    ncclWindow_t window{};

    void allocate(ncclComm_t comm, size_t rows, size_t rowBytes, bool registered) {
        logicalBytes = rows * rowBytes;
        allocatedBytes = logicalBytes + kGuardBytes;
        if (registered) {
            NCCL_OK(ncclMemAlloc(reinterpret_cast<void**>(&data), allocatedBytes));
            NCCL_OK(ncclCommWindowRegister(
                comm, data, allocatedBytes, &window, NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_CFT_COUNTED));
        } else {
            CUDA_OK(cudaMalloc(&data, allocatedBytes));
        }
        CUDA_OK(cudaMemset(data, kCanary, allocatedBytes));
    }

    void attach(ncclEpTensor_t* descriptor) {
        descriptor->win_hdl = window;
        descriptor->win_offset = 0;
    }

    void release(ncclComm_t comm) {
        if (window != ncclWindow_t{}) {
            NCCL_OK(ncclCommWindowDeregister(comm, window));
            NCCL_OK(ncclMemFree(data));
        } else {
            CUDA_OK(cudaFree(data));
        }
    }
};

__global__ void checkSuffix(const unsigned char* data, size_t begin, size_t end,
                            unsigned long long* errors) {
    unsigned long long bad = 0;
    for (size_t i = begin + blockIdx.x * blockDim.x + threadIdx.x;
         i < end; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        bad += data[i] != kCanary;
    }
    if (bad != 0) atomicAdd(errors, bad);
}

static int expert(int source, int token, int k, int step, int experts) {
    return (source * 17 + token * 7 + k * 13 + step * 19) % experts;
}

static unsigned char tokenByte(int source, int token, int byte, int step) {
    if (byte < 4) return static_cast<unsigned char>(static_cast<unsigned>(token) >> (byte * 8));
    return static_cast<unsigned char>(source * 29 + token * 11 + byte * 3 + step * 23);
}

static float weight(int source, int token, int k, int step) {
    return static_cast<float>(1 + (source * 3 + token * 5 + k + step) % 31) / 32.0f;
}

// The weights above are multiples of 1/32, so their BF16 form is exact: the
// upper half of the FP32 bits.
static uint16_t bf16Bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}
static float bf16Value(uint16_t half) {
    const uint32_t bits = static_cast<uint32_t>(half) << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// Scale elements per token row; BF16 rows carry none.
static int scaleCount() {
    switch (gForm) {
        case Form::kFp8: return gHidden / 128;
        case Form::kMxfp8: return gHidden / 32;
        case Form::kNvfp4: return gHidden / 8;  // one per 16 values, two values per byte
        default: return 0;
    }
}

static void scaleRow(unsigned char* dst, int source, int token, int step) {
    if (gForm == Form::kFp8) {
        for (int i = 0; i < scaleCount(); ++i) {
            const float value = static_cast<float>(1 + (source + token + step + i) % 23) / 8.0f;
            memcpy(dst + i * sizeof(float), &value, sizeof(value));
        }
    } else {
        for (int i = 0; i < scaleCount(); ++i) {
            dst[i] = static_cast<unsigned char>(100 + (source + token + step + i) % 27);
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    // The receive extent of every source is the group's dispatch capacity.
    const int extent = argc > 1 ? atoi(argv[1]) : 16;
    const int topk = argc > 2 ? atoi(argv[2]) : 8;
    const int replays = argc > 3 ? atoi(argv[3]) : 3;
    gHidden = argc > 4 ? atoi(argv[4]) : kDefaultHidden;
    const bool uniform = argc > 5 && atoi(argv[5]) != 0;
    const char* const formName = argc > 6 ? argv[6] : (topk == 6 ? "mxfp8" : "fp8");
    bool formOk = true;
    if (strcmp(formName, "fp8") == 0) gForm = Form::kFp8;
    else if (strcmp(formName, "mxfp8") == 0) gForm = Form::kMxfp8;
    else if (strcmp(formName, "nvfp4") == 0) gForm = Form::kNvfp4;
    else if (strcmp(formName, "bf16") == 0) gForm = Form::kBf16;
    else formOk = false;
    const int experts = argc > 7 ? atoi(argv[7]) : (topk == 6 ? 384 : topk == 16 ? 512 : 256);
    const char* const weightName = argc > 8 ? argv[8] : "fp32";
    const bool bf16Weights = strcmp(weightName, "bf16") == 0;
    if (!bf16Weights && strcmp(weightName, "fp32") != 0) formOk = false;
    const ncclDataType_t weightType = bf16Weights ? ncclBfloat16 : ncclFloat32;
    const size_t weightBytes = bf16Weights ? sizeof(uint16_t) : sizeof(float);
    // A small batch on a large capacity is the case served by the tail-fill
    // CTAs of the compact counted kernel.
    if (extent < 2 || extent > kMaxCapacity || topk < 1 || topk > 16 || replays < 1 || !formOk ||
        gHidden < 512 || gHidden > kMaxHidden || gHidden % 512 != 0 ||
        ranks < 2 || experts <= 0 || experts % ranks != 0 || experts < 13 * topk) {
        if (rank == 0) fprintf(stderr, "usage: test_ll_cft_recv_tail R[2..%d] topk[1..16] replays[>=1] hidden[512..%d, multiple of 512] uniform[0|1] form[fp8|mxfp8|nvfp4|bf16] experts[multiple of the rank count, at least 13 * topk] weights[fp32|bf16]\n",
                               kMaxCapacity, kMaxHidden);
        MPI_Abort(MPI_COMM_WORLD, 4);
    }
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int localRank = 0, devices = 0;
    MPI_Comm_rank(local, &localRank);
    CUDA_OK(cudaGetDeviceCount(&devices));
    if (devices == 0) MPI_Abort(MPI_COMM_WORLD, 4);
    CUDA_OK(cudaSetDevice(localRank % devices));
    // Select the supported transport explicitly; external policy may still tune it.
    setenv("NCCL_EP_LL_CFT", "1", 1);
    setenv("NCCL_EP_LL_CFT_LSA", "1", 1);
    ncclUniqueId uid{};
    if (rank == 0) NCCL_OK(ncclGetUniqueId(&uid));
    MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm{};
    NCCL_OK(ncclCommInitRank(&comm, ranks, uid, rank));
    cudaStream_t stream{};
    CUDA_OK(cudaStreamCreate(&stream));
    ncclEpGroupConfig_t groupConfig = NCCL_EP_GROUP_CONFIG_INIT;
    groupConfig.algorithm = NCCL_EP_ALGO_LOW_LATENCY;
    groupConfig.num_experts = experts;
    groupConfig.num_topk = topk;
    groupConfig.max_dispatch_tokens_per_rank = extent;
    groupConfig.max_recv_tokens_per_rank = NCCL_EP_AUTO;
    groupConfig.max_token_bytes = gHidden * 2;
    groupConfig.rdma_buffer_size = NCCL_EP_AUTO;
    groupConfig.num_qp_per_rank = NCCL_EP_AUTO;
    groupConfig.num_channels = NCCL_EP_AUTO;
    groupConfig.zero_copy = NCCL_EP_ZERO_COPY_ON;
    ncclEpGroup_t group{};
    NCCL_OK(ncclEpCreateGroup(&group, comm, &groupConfig));
    printf("LL_CFT_RECV_TAIL_TOPOLOGY rank=%d ranks=%d lsa_team_size=%d lsa_rank=%d\n",
           rank, ranks, ncclTeamLsa(comm).nRanks, ncclTeamLsa(comm).rank);
    if (ncclTeamLsa(comm).nRanks != ranks) MPI_Abort(MPI_COMM_WORLD, 7);
    ncclEpHandle_t handle{};
    NCCL_OK(ncclEpInitHandle(&handle, group, NCCL_EP_LAYOUT_RANK_MAJOR, nullptr, topk, nullptr));

    const bool forwarded = gForm != Form::kBf16;
    // BF16 rows have no scales; keep a small unused plane so the buffers and canaries stay uniform.
    const int scaleElements = forwarded ? scaleCount() : 16;
    const ncclDataType_t scaleType = gForm == Form::kFp8 ? ncclFloat32 : ncclUint8;
    const size_t scaleBytes = gForm == Form::kFp8 ? scaleElements * sizeof(float) : scaleElements;
    const ncclDataType_t tokenType = gForm == Form::kBf16 ? ncclBfloat16 :
        gForm == Form::kNvfp4 ? ncclFloat4x2 : ncclFloat8e4m3;
    const int tokenElements = gForm == Form::kBf16 ? gHidden / 2 : gHidden;
    const size_t rows = static_cast<size_t>(ranks) * extent;
    // Two sets of registered token and scale outputs. A dispatch may use any
    // registered window, so the steps alternate between the sets, and each
    // step captures its graph on the other set before eager dispatch:
    // set 1 is first used inside a capture.
    OutputBuffer outputSets[2], scaleSets[2], weights, ids;
    int cur = 0;
    for (int set = 0; set < 2; ++set) {
        outputSets[set].allocate(comm, rows, gHidden, true);
        scaleSets[set].allocate(comm, rows, scaleBytes, true);
    }
    weights.allocate(comm, rows, topk * weightBytes, false);
    ids.allocate(comm, rows, topk * sizeof(int32_t), false);
    unsigned char *inputData = nullptr, *inputScales = nullptr, *inputWeights = nullptr;
    int32_t *routing = nullptr, *invalidRouting = nullptr, *counters = nullptr;
    unsigned long long* deviceErrors = nullptr;
    CUDA_OK(cudaMalloc(&inputData, static_cast<size_t>(extent + 1) * gHidden));
    CUDA_OK(cudaMalloc(&inputScales, static_cast<size_t>(extent + 1) * scaleBytes));
    CUDA_OK(cudaMalloc(&inputWeights, static_cast<size_t>(extent + 1) * topk * weightBytes));
    CUDA_OK(cudaMalloc(&routing, static_cast<size_t>(extent + 1) * topk * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&invalidRouting, static_cast<size_t>(extent + 1) * topk * sizeof(int32_t)));
    CUDA_OK(cudaMemset(invalidRouting, 0xff, static_cast<size_t>(extent + 1) * topk * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&counters, ranks * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&deviceErrors, sizeof(unsigned long long)));
    auto* in = tensor(tokenType, inputData, extent, tokenElements);
    auto* inScale = tensor(scaleType, inputScales, extent, scaleElements);
    auto* inWeight = tensor(weightType, inputWeights, extent, topk);
    auto* route = tensor(ncclInt32, routing, extent, topk);
    auto* badRoute = tensor(ncclInt32, invalidRouting, extent + 1, topk);
    auto* out = tensor(tokenType, outputSets[cur].data, ranks, extent, tokenElements);
    auto* outScale = tensor(scaleType, scaleSets[cur].data, ranks, extent, scaleElements);
    auto* outWeight = tensor(weightType, weights.data, ranks, extent, topk);
    auto* outId = tensor(ncclInt32, ids.data, ranks, extent, topk);
    auto* outCount = tensor(ncclInt32, counters, ranks);
    auto selectOutputs = [&](int set) {
        cur = set;
        out->data = outputSets[cur].data;
        outScale->data = scaleSets[cur].data;
        outputSets[cur].attach(out);
        scaleSets[cur].attach(outScale);
    };
    selectOutputs(0);
    ncclEpDispatchInputs_t inputs = NCCL_EP_DISPATCH_INPUTS_INIT;
    inputs.tokens = in; inputs.scales = forwarded ? inScale : nullptr; inputs.topk_weights = inWeight;
    ncclEpDispatchOutputs_t outputs = NCCL_EP_DISPATCH_OUTPUTS_INIT;
    outputs.tokens = out; outputs.scales = forwarded ? outScale : nullptr;
    outputs.topk_weights = outWeight; outputs.topk_idx = outId;
    ncclEpDispatchConfig_t dispatchConfig = NCCL_EP_DISPATCH_CONFIG_INIT;
    dispatchConfig.quant_recipe = forwarded ? NCCL_EP_DISP_QUANT_FWD : NCCL_EP_DISP_QUANT_NONE;
    ncclEpLayoutInfo_t layout = NCCL_EP_LAYOUT_INFO_INIT;
    layout.src_rank_counters = outCount;
    layout.recv_topk_idx_kind = NCCL_EP_EXPERT_ID_LOCAL;

    std::vector<unsigned char> hostInput(static_cast<size_t>(extent + 1) * gHidden);
    std::vector<unsigned char> hostScales(static_cast<size_t>(extent + 1) * scaleBytes);
    std::vector<float> hostWeights(static_cast<size_t>(extent + 1) * topk);
    std::vector<int32_t> hostRouting(static_cast<size_t>(extent + 1) * topk);
    std::vector<unsigned char> received(outputSets[cur].logicalBytes), receivedScales(scaleSets[cur].logicalBytes);
    std::vector<float> receivedWeights(rows * topk);
    std::vector<uint16_t> hostWeightBits(bf16Weights ? hostWeights.size() : 0);
    std::vector<uint16_t> receivedWeightBits(bf16Weights ? receivedWeights.size() : 0);
    std::vector<int32_t> receivedIds(rows * topk), receivedCounts(ranks), counts(ranks);
    std::vector<unsigned char> expectedScales(scaleBytes);
    const int sequence[] = {extent, 1, 0, extent - 1, 2, extent};
    unsigned long long checks = 0, rejectedUpdates = 0;
    const bool timing = getenv("LL_CFT_RECV_TAIL_TIMING") != nullptr;
    fprintf(stderr, "LL_CFT_RECV_TAIL_POISON_ORDER rank=%d remote_poison_barrier=1 local_graph_poison=1\n", rank);

    auto prepareRemoteOutputs = [&]() {
        // Peer puts can begin before this rank enters dispatch. Finish every
        // rank's writes to the remote-visible token and scale outputs (and
        // the local weight poison) before any sender starts. This preparation
        // stays outside capture and runs before every replay.
        CUDA_OK(cudaMemsetAsync(outputSets[cur].data, 0x3c, outputSets[cur].logicalBytes, stream));
        CUDA_OK(cudaMemsetAsync(scaleSets[cur].data, 0x3c, scaleSets[cur].logicalBytes, stream));
        CUDA_OK(cudaMemsetAsync(weights.data, 0x3c, weights.logicalBytes, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);
    };

    auto dispatch = [&]() {
        // IDs and counters are receiver-local. Poison them in every captured
        // replay so pointer reuse cannot justify skipping unused logical IDs.
        CUDA_OK(cudaMemsetAsync(ids.data, 0x5a, ids.logicalBytes, stream));
        CUDA_OK(cudaMemsetAsync(counters, 0x5a, ranks * sizeof(int32_t), stream));
        NCCL_OK(ncclEpDispatch(handle, &inputs, &outputs, &layout, &dispatchConfig, stream));
        NCCL_OK(ncclEpComplete(handle, nullptr, stream));
    };

    auto validate = [&](int step, const char* mode) {
        CUDA_OK(cudaMemsetAsync(deviceErrors, 0, sizeof(unsigned long long), stream));
        for (const OutputBuffer* buffer : {&outputSets[cur], &scaleSets[cur], &weights, &ids}) {
            checkSuffix<<<256, 256, 0, stream>>>(buffer->data, buffer->logicalBytes, buffer->allocatedBytes, deviceErrors);
        }
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaStreamSynchronize(stream));
        unsigned long long errors = 0;
        CUDA_OK(cudaMemcpy(&errors, deviceErrors, sizeof(errors), cudaMemcpyDeviceToHost));
        const unsigned long long canaryErrors = errors;
        CUDA_OK(cudaMemcpy(received.data(), outputSets[cur].data, outputSets[cur].logicalBytes, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(receivedScales.data(), scaleSets[cur].data, scaleSets[cur].logicalBytes, cudaMemcpyDeviceToHost));
        if (bf16Weights) {
            CUDA_OK(cudaMemcpy(receivedWeightBits.data(), weights.data, weights.logicalBytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < receivedWeights.size(); ++i) receivedWeights[i] = bf16Value(receivedWeightBits[i]);
        } else {
            CUDA_OK(cudaMemcpy(receivedWeights.data(), weights.data, weights.logicalBytes, cudaMemcpyDeviceToHost));
        }
        CUDA_OK(cudaMemcpy(receivedIds.data(), ids.data, ids.logicalBytes, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(receivedCounts.data(), counters, ranks * sizeof(int32_t), cudaMemcpyDeviceToHost));
        const int localExperts = experts / ranks;
        for (int source = 0; source < ranks; ++source) {
            unsigned long long countErrors = 0, invalidTokens = 0, duplicates = 0;
            unsigned long long payloadErrors = 0, scaleErrors = 0, idErrors = 0;
            unsigned long long weightErrors = 0, tailErrors = 0, unrouted = 0;
            int firstBadRow = -1;
            unsigned firstBadToken = 0;
            auto record = [&](unsigned long long& field, unsigned long long count) {
                field += count;
                errors += count;
            };
            std::vector<int> seen(counts[source], 0);
            int expectedCount = 0;
            for (int token = 0; token < counts[source]; ++token) {
                bool routed = false;
                for (int k = 0; k < topk; ++k) routed |= expert(source, token, k, step, experts) / localExperts == rank;
                expectedCount += routed;
            }
            record(countErrors, receivedCounts[source] != expectedCount);
            for (int row = 0; row < extent; ++row) {
                const unsigned long long beforeRow = errors;
                const size_t slot = static_cast<size_t>(source) * extent + row;
                if (row >= expectedCount) {
                    for (int k = 0; k < topk; ++k) record(tailErrors, receivedIds[slot * topk + k] != -1);
                    if (errors != beforeRow && firstBadRow < 0) {
                        firstBadRow = row;
                        for (int byte = 0; byte < 4; ++byte)
                            firstBadToken |= unsigned(received[slot * gHidden + byte]) << (8 * byte);
                    }
                    continue;
                }
                unsigned token = 0;
                for (int byte = 0; byte < 4; ++byte) token |= unsigned(received[slot * gHidden + byte]) << (8 * byte);
                if (token >= static_cast<unsigned>(counts[source])) {
                    record(invalidTokens, 1);
                    if (firstBadRow < 0) { firstBadRow = row; firstBadToken = token; }
                    continue;
                }
                record(duplicates, seen[token]++ != 0);
                bool routed = false;
                for (int byte = 0; byte < gHidden; ++byte)
                    record(payloadErrors, received[slot * gHidden + byte] != tokenByte(source, token, byte, step));
                if (forwarded) {
                    scaleRow(expectedScales.data(), source, token, step);
                    record(scaleErrors, memcmp(receivedScales.data() + slot * scaleBytes, expectedScales.data(), scaleBytes) != 0);
                }
                for (int k = 0; k < topk; ++k) {
                    const int e = expert(source, token, k, step, experts);
                    const int expectedId = e / localExperts == rank ? e % localExperts : -1;
                    routed |= expectedId >= 0;
                    record(idErrors, receivedIds[slot * topk + k] != expectedId);
                    record(weightErrors, receivedWeights[slot * topk + k] != weight(source, token, k, step));
                }
                record(unrouted, !routed);
                if (errors != beforeRow && firstBadRow < 0) { firstBadRow = row; firstBadToken = token; }
            }
            if (countErrors || invalidTokens || duplicates || payloadErrors || scaleErrors ||
                idErrors || weightErrors || tailErrors || unrouted) {
                fprintf(stderr, "LL_CFT_RECV_TAIL_SOURCE_ERRORS rank=%d step=%d mode=%s source=%d "
                        "expected_count=%d received_count=%d counts=%llu invalidtoken=%llu duplicates=%llu "
                        "payload=%llu scales=%llu IDs=%llu weights=%llu tail=%llu unrouted=%llu "
                        "first_row=%d first_token_header=0x%08x\n",
                        rank, step, mode, source, expectedCount, receivedCounts[source], countErrors,
                        invalidTokens, duplicates, payloadErrors, scaleErrors, idErrors, weightErrors,
                        tailErrors, unrouted, firstBadRow, firstBadToken);
            }
        }
        if (canaryErrors != 0) {
            // Diagnose the affected plane only on failure; the successful
            // validation path retains the original combined suffix scan.
            const OutputBuffer* buffers[] = {&outputSets[cur], &scaleSets[cur], &weights, &ids};
            const char* names[] = {"payload", "scales", "weights", "IDs"};
            for (int plane = 0; plane < 4; ++plane) {
                const auto* buffer = buffers[plane];
                CUDA_OK(cudaMemsetAsync(deviceErrors, 0, sizeof(unsigned long long), stream));
                checkSuffix<<<256, 256, 0, stream>>>(buffer->data, buffer->logicalBytes, buffer->allocatedBytes, deviceErrors);
                CUDA_OK(cudaGetLastError());
                CUDA_OK(cudaStreamSynchronize(stream));
                unsigned long long bad = 0;
                CUDA_OK(cudaMemcpy(&bad, deviceErrors, sizeof(bad), cudaMemcpyDeviceToHost));
                if (bad != 0) fprintf(stderr, "LL_CFT_RECV_TAIL_CANARY_ERRORS rank=%d step=%d mode=%s field=%s canary=%llu\n",
                                      rank, step, mode, names[plane], bad);
            }
        }
        unsigned long long total = 0;
        MPI_Allreduce(&errors, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (total != 0) {
            fprintf(stderr, "LL_CFT_RECV_TAIL_FAILED rank=%d step=%d mode=%s local_errors=%llu total_errors=%llu\n",
                    rank, step, mode, errors, total);
            MPI_Abort(MPI_COMM_WORLD, 5);
        }
        ++checks;
    };

    for (int step = 0; step < 6; ++step) {
        for (int source = 0; source < ranks; ++source) counts[source] = sequence[(uniform ? step : step + source) % 6];
        const int own = counts[rank];
        for (int token = 0; token <= extent; ++token) {
            for (int byte = 0; byte < gHidden; ++byte)
                hostInput[static_cast<size_t>(token) * gHidden + byte] = tokenByte(rank, token, byte, step);
            if (forwarded) scaleRow(hostScales.data() + static_cast<size_t>(token) * scaleBytes, rank, token, step);
            for (int k = 0; k < topk; ++k) {
                hostRouting[token * topk + k] = expert(rank, token, k, step, experts);
                hostWeights[token * topk + k] = weight(rank, token, k, step);
            }
        }
        CUDA_OK(cudaMemcpy(inputData, hostInput.data(), hostInput.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(inputScales, hostScales.data(), hostScales.size(), cudaMemcpyHostToDevice));
        if (bf16Weights) {
            for (size_t i = 0; i < hostWeights.size(); ++i) hostWeightBits[i] = bf16Bits(hostWeights[i]);
            CUDA_OK(cudaMemcpy(inputWeights, hostWeightBits.data(), hostWeightBits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        } else {
            CUDA_OK(cudaMemcpy(inputWeights, hostWeights.data(), hostWeights.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_OK(cudaMemcpy(routing, hostRouting.data(), hostRouting.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        in->sizes[0] = inScale->sizes[0] = inWeight->sizes[0] = route->sizes[0] = own;
        NCCL_OK(ncclEpUpdateHandle(handle, route, nullptr, stream));
        // Capture and replay on the fresh group before its first eager dispatch.
        cudaGraph_t graph{};
        cudaGraphExec_t executable{};
        selectOutputs(1 - (step & 1));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        dispatch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&executable, graph, 0));
        for (int replay = 0; replay < replays; ++replay) {
            prepareRemoteOutputs();
            const double start = MPI_Wtime();
            CUDA_OK(cudaGraphLaunch(executable, stream));
            if (timing) {
                // Informational: wall time of one replay on this rank, which
                // includes waiting for the slowest source of the dispatch.
                CUDA_OK(cudaStreamSynchronize(stream));
                fprintf(stderr, "LL_CFT_RECV_TAIL_TIMING rank=%d step=%d count=%d replay=%d wall_us=%.1f\n",
                        rank, step, own, replay, (MPI_Wtime() - start) * 1e6);
            }
            validate(step, "graph_replay");
        }
        CUDA_OK(cudaGraphExecDestroy(executable));
        CUDA_OK(cudaGraphDestroy(graph));

        selectOutputs(step & 1);
        if (step == 0) {
            auto checkOutputBounds = [&](ncclEpTensor_t* descriptor) {
                // Row zero still fits at this aligned offset, but the full
                // plane ends 16 bytes past the registered range. Capture the
                // call so a regression cannot launch an out-of-bounds put.
                constexpr size_t offset = kGuardBytes + 16;
                auto* data = static_cast<unsigned char*>(descriptor->data);
                descriptor->data = data + offset;
                descriptor->win_offset = offset;
                cudaGraph_t rejectedGraph{};
                CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                const ncclResult_t result =
                    ncclEpDispatch(handle, &inputs, &outputs, &layout, &dispatchConfig, stream);
                if (result != ncclInvalidUsage) {
                    fprintf(stderr, "LL_CFT_RECV_TAIL expected ncclInvalidUsage for short output, got %s\n",
                            ncclGetErrorString(result));
                    MPI_Abort(MPI_COMM_WORLD, 7);
                }
                CUDA_OK(cudaStreamEndCapture(stream, &rejectedGraph));
                CUDA_OK(cudaGraphDestroy(rejectedGraph));
                descriptor->data = data;
                descriptor->win_offset = 0;
            };
            checkOutputBounds(out);
            if (forwarded) checkOutputBounds(outScale);
        }
        prepareRemoteOutputs();
        dispatch();
        validate(step, "eager");

        // Only one rank attempts an invalid local update. Coordinate the
        // result before the next collective, then exercise its previous state.
        const int rejectingRank = step % ranks;
        int rejected = 0;
        if (rank == rejectingRank) rejected = ncclEpUpdateHandle(handle, badRoute, nullptr, stream) == ncclInvalidArgument;
        int rejectedTotal = 0;
        MPI_Allreduce(&rejected, &rejectedTotal, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (rejectedTotal != 1) MPI_Abort(MPI_COMM_WORLD, 6);
        ++rejectedUpdates;
        prepareRemoteOutputs();
        dispatch();
        validate(step, "after_rejected_update");
    }
    if (rank == 0) printf("LL_CFT_RECV_TAIL_PASSED ranks=%d capacity=%d topk=%d hidden=%d uniform=%d form=%s experts=%d weights=%s steps=6 checks=%llu rejected_updates=%llu graph_replays_per_step=%d poisoned_ids=1 suffix_canaries=1 remote_poison_barrier=1 local_graph_poison=1\n",
                          ranks, extent, topk, gHidden, uniform ? 1 : 0, formName, experts, weightName, checks, rejectedUpdates, replays);
    NCCL_OK(ncclEpHandleDestroy(handle));
    NCCL_OK(ncclEpGroupDestroy(group));
    for (auto* descriptor : {in, inScale, inWeight, route, badRoute, out, outScale, outWeight, outId, outCount})
        NCCL_OK(ncclEpTensorDestroy(descriptor));
    for (OutputBuffer* buffer : {&outputSets[0], &scaleSets[0], &outputSets[1], &scaleSets[1], &weights, &ids})
        buffer->release(comm);
    for (void* ptr : std::vector<void*>{inputData, inputScales, inputWeights, routing, invalidRouting, counters, deviceErrors})
        CUDA_OK(cudaFree(ptr));
    CUDA_OK(cudaStreamDestroy(stream));
    NCCL_OK(ncclCommDestroy(comm));
    MPI_Comm_free(&local);
    MPI_Finalize();
    return 0;
}
