/* SPDX-License-Identifier: Apache-2.0 */
// MPI regression for the unused-row contract of LL rank-major CFT zero-copy dispatch: with a
// group capacity of R rows per source, every ID row at or beyond a source's live count must be
// -1 after each dispatch, across routing updates and captured graph replays.
// The token and scale outputs alternate between two registered window sets, and every graph is
// captured on the other set before the step's eager dispatches.
// Build: make -C nccl_ep MPI=1 ll_cft_recv_tail
// Run on one supported CFT NVLink team:
//   mpirun -n 8 test_ll_cft_recv_tail [R=1024, up to 4096] [topk=8] [replays=3] [hidden=7168] [uniform=0] [form] [experts] [weights=fp32] [threshold=default] [fill=auto] [mixed=1] [countcta=default] [split=auto] [grid=fits] [floor=default]
// Per step the sources carry the counts R, 1, 0, R-1, 2, R. By default they are rotated by source,
// so one dispatch mixes them: with the compact threshold below R, compact counted and
// general-kernel ranks then send to each other in the same dispatch, and each rank changes
// kernel from step to step. uniform=1 gives every source the same count per step, which switches
// all ranks between the two kernels together.
// threshold sets NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS (0 = general kernel only), fill sets
// NCCL_EP_LL_CFT_TAIL_FILL_CTAS (0 = off, n = forced), countcta sets NCCL_EP_LL_CFT_COUNT_CTA
// (0 = the token CTAs elect the publisher) and split sets NCCL_EP_LL_CFT_DEST_SPLIT (1 = one CTA
// per token, 2 or 4 = at most that many); "default" and "auto" leave the environment as it is.
// floor sets NCCL_EP_LL_CFT_MIN_CTAS (the floor of CTAs that receive in a compact launch with the
// count CTA; receive-only CTAs are added up to it, 0 or unset = none).
// mixed sets NCCL_EP_LL_CFT_MIXED_SOURCES: 1 (this test's default) builds both kernels for
// sources of either form, which the rotated counts need. mixed=0 builds kernels for sources of
// their own form only, so it needs uniform=1 or a threshold that keeps every rank of a dispatch
// on one side; otherwise the dispatch ends with the library's error. mixed=auto leaves the
// variable unset: the library then builds single-form kernels only when the capacity R keeps
// every rank on the compact kernel, which the test restates.
// The test sets them before it creates the group, which is when the library reads them.
// After every dispatch call the test compares the kernel the library launched on this rank with
// the documented selection (docs/plc/ll-cft-compact-dispatch): compact or general from the
// threshold and the send-volume bound, count CTA, destination split, receive-only CTAs,
// fill-only CTAs, the grid, and whether it was built for sources of both kernels. The pass line reports how many launches
// of each kind ran. With the default arguments on five or more ranks every dispatch runs both
// kernels, the count CTA, a destination split and fill-only CTAs.
// grid=exceeds states that some compact grid of the run is larger than the device holds at once
// (R, R-1 tokens with a raised threshold and small rows): the library then has to launch the
// general kernel for those calls and report it, and the test fails when no call did. With
// grid=fits such a report is an error.
// The token bytes, scales and weights differ in every dispatch, graph replays included, so a
// receiver that completes before the data has arrived reads values that do not match. After each
// eager dispatch the test also runs a combine: every rank returns one row per received token, and
// each source checks the sums. That covers the routing information the dispatch recorded for the
// combine. The captured graph holds the dispatch only.
// After every dispatch the byte target of each receive lane of a source must equal the hardware
// counter of that source's counted bytes: a lane that falls behind would stop waiting for the
// payload of later counted sources.
// The receive region and its byte counters exist in two parity copies, and a dispatch uses the
// copy of its LL epoch bank. Each graph replay is one dispatch with no other LL operation in
// between, so across consecutive replays the counted bytes of a source must land in alternating
// copies of the byte counters, and all counted sources of one replay in the same copy. A captured
// dispatch that kept the copy of its capture would add to one copy in every replay. The pass line
// reports the number of such comparisons (replay_parity_checks); it is 0 when no source counts
// (threshold=0) or with a single replay.
// lamport (argument 16, behind floor; default 0): 1 gives the handle the explicit token bound R, so every rank
// launches the kernel with Lamport headers (docs/plc/435-ll-cft-lamport-headers). It needs R within the compact
// threshold and mixed=0. Check the same block count across ranks and steps and the byte target of every receive lane.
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
#include "../nccl_ep_test_internal.h"  // ncclEpGroup_test_getLastLlCftDispatchLaunch, ..._copyLlCftByteState
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>  // strcasecmp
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
constexpr unsigned char kCombinePoison = 0x7f;  // 0x7f7f is a finite BF16 value no expected sum reaches
constexpr uint16_t kBf16Nan = 0x7fc0;
constexpr int kExpertValues = 15;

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

    // cftCounted: a window that LL CFT dispatch writes (token and scale outputs).
    void allocate(ncclComm_t comm, size_t rows, size_t rowBytes, bool registered, bool cftCounted = true) {
        logicalBytes = rows * rowBytes;
        allocatedBytes = logicalBytes + kGuardBytes;
        if (registered) {
            NCCL_OK(ncclMemAlloc(reinterpret_cast<void**>(&data), allocatedBytes));
            NCCL_OK(ncclCommWindowRegister(
                comm, data, allocatedBytes, &window,
                NCCL_WIN_COLL_SYMMETRIC | (cftCounted ? NCCL_WIN_CFT_COUNTED : 0)));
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

// salt numbers the dispatches of the run: payload, scales and weights differ in every one.
static unsigned char tokenByte(int source, int token, int byte, int step, int salt) {
    if (byte < 4) return static_cast<unsigned char>(static_cast<unsigned>(token) >> (byte * 8));
    return static_cast<unsigned char>(source * 29 + token * 11 + byte * 3 + step * 23 + salt * 37);
}

static float weight(int source, int token, int k, int step, int salt) {
    return static_cast<float>(1 + (source * 3 + token * 5 + k + step + salt * 7) % 31) / 32.0f;
}

// Expert output of `rank` for a received token: integers from 1 to 15, so the sum over the ranks
// that host one of the token's experts (at most 16) is exact in BF16.
__host__ __device__ inline int expertValue(int rank, int source, int token, int element, int salt) {
    return 1 + (rank * 5 + source * 3 + token * 7 + salt + element) % kExpertValues;
}

// One block per receive slot: writes the expert output row of a live slot from the token index
// in the dispatched row, and a NaN row for an unused slot.
__global__ void fillExpertRows(const unsigned char* tokens, size_t tokenRowBytes, const int32_t* counts,
                               uint16_t* expertRows, int elements, int extent, int rank, int salt) {
    const int slot = blockIdx.x;
    const int source = slot / extent;
    const bool live = slot % extent < counts[source];
    int token = 0;
    if (live) {
        for (int byte = 0; byte < 4; ++byte)
            token |= static_cast<int>(tokens[static_cast<size_t>(slot) * tokenRowBytes + byte]) << (8 * byte);
    }
    uint16_t* const row = expertRows + static_cast<size_t>(slot) * elements;
    for (int element = threadIdx.x; element < elements; element += blockDim.x) {
        const float value = static_cast<float>(expertValue(rank, source, token, element, salt));
        row[element] = live ? static_cast<uint16_t>(__float_as_uint(value) >> 16) : kBf16Nan;
    }
}

// The launch the design note (docs/plc/ll-cft-compact-dispatch) gives a dispatch call of this
// rank, restated here without the library's helpers.
struct ExpectedLaunch {
    int compact = 0;    // compact counted kernel (1) or general kernel (0)
    int countCta = 0;   // the grid starts with the count CTA
    int split = 1;      // token CTAs per token
    int tokenCtas = 0;
    int recvOnlyCtas = 0;
    int fillCtas = 0;
    int blocks = 0;     // compact launches only
};

// Send-volume bound: the remote bytes of the rank under uniform routing, tokens * message bytes *
// (ranks - 1) * (1 - (1 - 1/ranks)^topk), are at most 1 MiB per rank and 16 MiB up to 16 ranks.
// maxBytes (NCCL_EP_LL_CFT_COUNTED_MAX_MB): negative for that rule, 0 for no bound, else the bound.
static bool volumeWithinBound(int tokens, int topk, int ranks, long long messageBytes, long long maxBytes) {
    if (tokens <= 0 || ranks <= 1 || maxBytes == 0) return true;
    double miss = 1.0;
    for (int k = 0; k < topk; ++k) miss *= 1.0 - 1.0 / ranks;
    const double remoteRanks = (ranks - 1) * (1.0 - miss);
    const long long bound = maxBytes > 0 ? maxBytes : 1024LL * 1024 * std::max(ranks, 16);
    return static_cast<long long>(tokens * remoteRanks * static_cast<double>(messageBytes)) <= bound;
}

// Fill-only CTAs: none below 64 KiB of unused ID rows, then one per 16 KiB, at most 64, and none
// beyond a grid of 320 blocks with the count CTA, the token CTAs and the receive-only CTAs
// (otherCtas).
// request: -1 automatic, 0 off, n forced.
static int expectedFillCtas(int ranks, int extent, int own, int topk, int otherCtas, int request) {
    if (request == 0 || own >= extent) return 0;
    const long long bytes = 1LL * ranks * (extent - own) * topk * static_cast<long long>(sizeof(int32_t));
    if (request < 0 && bytes < 64 * 1024) return 0;
    long long want = request > 0 ? request : (bytes + 16 * 1024 - 1) / (16 * 1024);
    want = std::min<long long>(want, 64);
    want = std::min<long long>(want, 320 - otherCtas);
    return want > 0 ? static_cast<int>(want) : 0;
}

// messageBytes: token row plus forwarded scale row. countCta: NCCL_EP_LL_CFT_COUNT_CTA.
// splitLimit: 4 automatic, else the largest split NCCL_EP_LL_CFT_DEST_SPLIT allows.
// minCtas: NCCL_EP_LL_CFT_MIN_CTAS, 0 for off. smBudget: an explicitly set dispatch SM budget, or 0.
// maxBytes: see volumeWithinBound.
static ExpectedLaunch expectedLaunch(int ranks, int extent, int own, int topk, long long messageBytes,
                                     int threshold, bool countCta, int splitLimit, int fillRequest,
                                     int minCtas, int smBudget, long long maxBytes) {
    ExpectedLaunch e;
    // Compact kernel: own tokens within the threshold and the send volume within the bound.
    e.compact = threshold > 0 && own <= threshold &&
        volumeWithinBound(own, topk, ranks, messageBytes, maxBytes) ? 1 : 0;
    if (!e.compact) return e;
    // Count CTA: every launch with tokens to send, whatever the size of the team. Split: the
    // largest of 4, 2, 1 with at most 64 token CTAs and two destinations per CTA; it needs the
    // count CTA.
    if (own >= 1 && countCta) {
        const int destinations = std::min(topk, ranks - 1);
        e.countCta = 1;
        for (int split : {4, 2}) {
            if (split <= splitLimit && own * split <= 64 && destinations >= 2 * split) {
                e.split = split;
                break;
            }
        }
    }
    e.tokenCtas = std::max(own, 1) * e.split;
    // Receive-only CTAs: up to the floor, which is at most the rank count and an explicitly set
    // dispatch SM budget; at most 32, and only with the count CTA.
    if (e.countCta && minCtas > 0) {
        int floor = std::min(minCtas, ranks);
        if (smBudget > 0) floor = std::min(floor, smBudget);
        e.recvOnlyCtas = std::min(32, std::max(0, floor - e.tokenCtas));
    }
    e.fillCtas = expectedFillCtas(ranks, extent, own, topk, e.countCta + e.tokenCtas + e.recvOnlyCtas, fillRequest);
    e.blocks = e.countCta + e.tokenCtas + e.recvOnlyCtas + e.fillCtas;
    return e;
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

// A count from the environment: the value of a plain decimal integer, `fallback` when the
// variable is unset or not one (the library ignores such a value with a warning).
static int envCount(const char* name, int fallback) {
    const char* const value = getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    long long count = 0;
    for (const char* c = value; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9') return fallback;
        count = count * 10 + (*c - '0');
        if (count > INT_MAX) return fallback;  // not a value the library accepts either
    }
    return static_cast<int>(count);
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

static void scaleRow(unsigned char* dst, int source, int token, int step, int salt) {
    if (gForm == Form::kFp8) {
        for (int i = 0; i < scaleCount(); ++i) {
            const float value = static_cast<float>(1 + (source + token + step + salt * 5 + i) % 23) / 8.0f;
            memcpy(dst + i * sizeof(float), &value, sizeof(value));
        }
    } else {
        for (int i = 0; i < scaleCount(); ++i) {
            dst[i] = static_cast<unsigned char>(100 + (source + token + step + salt * 5 + i) % 27);
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    // The receive extent of every source is the group's dispatch capacity.
    const int extent = argc > 1 ? atoi(argv[1]) : 1024;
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
    const char* const thresholdName = argc > 9 ? argv[9] : "default";
    const char* const fillName = argc > 10 ? argv[10] : "auto";
    const char* const mixedName = argc > 11 ? argv[11] : "1";
    const char* const countCtaName = argc > 12 ? argv[12] : "default";
    const char* const splitName = argc > 13 ? argv[13] : "auto";
    const char* const gridName = argc > 14 ? argv[14] : "fits";
    const char* const floorName = argc > 15 ? argv[15] : "default";
    const bool lamport = argc > 16 && atoi(argv[16]) != 0;
    const bool thresholdGiven = strcmp(thresholdName, "default") != 0;
    const bool fillGiven = strcmp(fillName, "auto") != 0;
    const bool mixedAuto = strcmp(mixedName, "auto") == 0;
    bool mixed = strcmp(mixedName, "1") == 0;  // for auto: set below, once the bound is known
    if (!mixed && !mixedAuto && strcmp(mixedName, "0") != 0) formOk = false;
    const bool countCtaGiven = strcmp(countCtaName, "default") != 0;
    const bool splitGiven = strcmp(splitName, "auto") != 0;
    const bool gridExceeds = strcmp(gridName, "exceeds") == 0;
    const bool floorGiven = strcmp(floorName, "default") != 0;
    if ((floorGiven && (floorName[0] < '0' || floorName[0] > '9')) ||
        (thresholdGiven && (thresholdName[0] < '0' || thresholdName[0] > '9')) ||
        (fillGiven && (fillName[0] < '0' || fillName[0] > '9')) ||
        (countCtaGiven && strcmp(countCtaName, "0") != 0 && strcmp(countCtaName, "1") != 0) ||
        (splitGiven && strcmp(splitName, "1") != 0 && strcmp(splitName, "2") != 0 && strcmp(splitName, "4") != 0) ||
        (!gridExceeds && strcmp(gridName, "fits") != 0)) formOk = false;
    const size_t weightBytes = bf16Weights ? sizeof(uint16_t) : sizeof(float);
    // A small batch on a large capacity is the case served by the tail-fill
    // CTAs of the compact counted kernel.
    if (extent < 2 || extent > kMaxCapacity || topk < 1 || topk > 16 || replays < 1 || !formOk ||
        gHidden < 512 || gHidden > kMaxHidden || gHidden % 512 != 0 ||
        ranks < 2 || experts <= 0 || experts % ranks != 0 || experts < 13 * topk) {
        if (rank == 0) fprintf(stderr, "usage: test_ll_cft_recv_tail R[2..%d] topk[1..16] replays[>=1] hidden[512..%d, multiple of 512] uniform[0|1] form[fp8|mxfp8|nvfp4|bf16] experts[multiple of the rank count, at least 13 * topk] weights[fp32|bf16] threshold[default|tokens >= 0] fill[auto|CTAs >= 0] mixed[1|0] countcta[default|0|1] split[auto|1|2|4] grid[fits|exceeds] floor[default|CTAs >= 0]\n",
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
    // Without lamport=1 this test covers each rank's kernel choice from its own token count and the launches
    // without Lamport headers (expectedLaunch).
    setenv("NCCL_EP_LL_CFT_LAMPORT_HDR", lamport ? "1" : "0", 1);
    // The library reads these variables when the group is created.
    if (mixedAuto) {
        unsetenv("NCCL_EP_LL_CFT_MIXED_SOURCES");
    } else {
        setenv("NCCL_EP_LL_CFT_MIXED_SOURCES", mixed ? "1" : "0", 1);
    }
    if (thresholdGiven) setenv("NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", thresholdName, 1);
    if (fillGiven) setenv("NCCL_EP_LL_CFT_TAIL_FILL_CTAS", fillName, 1);
    if (countCtaGiven) setenv("NCCL_EP_LL_CFT_COUNT_CTA", countCtaName, 1);
    if (splitGiven) setenv("NCCL_EP_LL_CFT_DEST_SPLIT", splitName, 1);
    if (floorGiven) setenv("NCCL_EP_LL_CFT_MIN_CTAS", floorName, 1);
    // Documented meaning: an unset or invalid value keeps the default (compact kernel up to 64
    // tokens per rank, fill-only CTAs automatic, count CTA on, destination split automatic, up to
    // 4, no receive-only CTAs, the send-volume bound of the rank count), and 0 switches each of
    // them off.
    const int threshold = envCount("NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS", 64);
    const int fillRequest = envCount("NCCL_EP_LL_CFT_TAIL_FILL_CTAS", -1);
    const char* const countCtaEnv = getenv("NCCL_EP_LL_CFT_COUNT_CTA");
    const bool countCtaRequest = countCtaEnv == nullptr ||
        (strcasecmp(countCtaEnv, "0") != 0 && strcasecmp(countCtaEnv, "off") != 0 && strcasecmp(countCtaEnv, "false") != 0);
    const int splitValue = envCount("NCCL_EP_LL_CFT_DEST_SPLIT", 4);
    const int splitLimit = splitValue == 0 || splitValue == 1 ? 1 : splitValue == 2 ? 2 : 4;
    const int minCtas = envCount("NCCL_EP_LL_CFT_MIN_CTAS", 0);
    const int maxMb = envCount("NCCL_EP_LL_CFT_COUNTED_MAX_MB", -1);
    const long long maxBytes = maxMb < 0 ? -1 : 1024LL * 1024 * maxMb;
    // This test leaves the SM budgets of the group configuration automatic, so only the
    // environment can set the dispatch budget that bounds the floor. As in the library, an
    // override counts only from 1 to the SM count of the device, and the dispatch one comes before
    // the shared one: an out-of-range NCCL_EP_DISPATCH_SMS leaves a valid NCCL_EP_COMM_SMS in force.
    int device = 0, deviceSms = 0;
    CUDA_OK(cudaGetDevice(&device));
    CUDA_OK(cudaDeviceGetAttribute(&deviceSms, cudaDevAttrMultiProcessorCount, device));
    auto validSms = [deviceSms](const char* name) {
        const int value = envCount(name, 0);
        return value >= 1 && value <= deviceSms ? value : 0;
    };
    const int dispatchSms = validSms("NCCL_EP_DISPATCH_SMS");
    const int smBudget = dispatchSms > 0 ? dispatchSms : validSms("NCCL_EP_COMM_SMS");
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
    OutputBuffer outputSets[2], scaleSets[2], weights, ids, expertRows, combined;
    int cur = 0;
    for (int set = 0; set < 2; ++set) {
        outputSets[set].allocate(comm, rows, gHidden, true);
        scaleSets[set].allocate(comm, rows, scaleBytes, true);
    }
    // Combine rows are BF16: the forwarded forms return one value per dispatched byte.
    const int combineElements = forwarded ? gHidden : gHidden / 2;
    const size_t combineRowBytes = static_cast<size_t>(combineElements) * sizeof(uint16_t);
    expertRows.allocate(comm, rows, combineRowBytes, true, false);
    combined.allocate(comm, extent, combineRowBytes, true, false);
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
    auto* expertOut = tensor(ncclBfloat16, expertRows.data, ranks, extent, combineElements);
    auto* combinedOut = tensor(ncclBfloat16, combined.data, extent, combineElements);
    auto selectOutputs = [&](int set) {
        cur = set;
        out->data = outputSets[cur].data;
        outScale->data = scaleSets[cur].data;
        outputSets[cur].attach(out);
        scaleSets[cur].attach(outScale);
    };
    selectOutputs(0);
    expertRows.attach(expertOut);
    combined.attach(combinedOut);
    ncclEpCombineInputs_t combineInputs = NCCL_EP_COMBINE_INPUTS_INIT;
    combineInputs.tokens = expertOut;
    ncclEpCombineOutputs_t combineOutputs = NCCL_EP_COMBINE_OUTPUTS_INIT;
    combineOutputs.tokens = combinedOut;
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
    std::vector<uint16_t> combinedHost(static_cast<size_t>(extent) * combineElements);
    const int sequence[] = {extent, 1, 0, extent - 1, 2, extent};
    unsigned long long checks = 0, rejectedUpdates = 0, roundTrips = 0, byteStateChecks = 0;
    int stateRanks = 0, stateLanes = 0;
    NCCL_OK(ncclEpGroup_test_copyLlCftByteState(group, &stateRanks, &stateLanes, nullptr, nullptr));
    if (stateRanks != ranks || stateLanes < 1) MPI_Abort(MPI_COMM_WORLD, 9);
    std::vector<uint64_t> byteCounters(2 * static_cast<size_t>(ranks));
    std::vector<uint64_t> byteTargets(2 * static_cast<size_t>(ranks) * stateLanes);
    // Graph replays: the byte counters before a replay, and per source the parity copy its counted
    // bytes went to in the replay before (-1: none).
    std::vector<uint64_t> replayCounters(2 * static_cast<size_t>(ranks));
    std::vector<int> replayParity(ranks, -1);
    unsigned long long parityChecks = 0;
    // Launches on this rank and dispatches of the group, by the kernel the library reported.
    unsigned long long compactLaunches = 0, generalLaunches = 0, fillLaunches = 0, mixedDispatches = 0;
    // countCtaLaunches, split 2, split 4, election (compact with tokens and no count CTA), general
    // because of the volume bound, general because the compact grid exceeds the device.
    unsigned long long kinds[7] = {0, 0, 0, 0, 0, 0, 0};
    int maxFillCtas = 0, maxBlocks = 0, maxRecvOnlyCtas = 0;
    int lamportBlocks = 0;
    // Token row plus forwarded scale row, as the send-volume bound and the count CTA see it.
    const long long messageBytes = gHidden + (forwarded ? static_cast<long long>(scaleBytes) : 0);
    // mixed=auto: the library's rule. Single-form kernels only when the capacity keeps every rank
    // on the compact kernel: a full batch within the threshold and the send-volume bound, and the
    // largest grid of any rank within 129 blocks. With automatic fill-only CTAs that is a capacity
    // of 64 tokens, 32 with a receive floor. Forced ones (fill=n) come on top of the token CTAs,
    // of which a rank with fewer tokens can have 64 through the destination split.
    if (mixedAuto) {
        const int receiveOnly = minCtas > 0 ? 32 : 0;
        const bool gridFits = fillRequest > 0
            ? std::max(extent, std::min(4 * extent, 64)) + std::min(fillRequest, 64) + 1 + receiveOnly <= 129
            : extent <= 64 - receiveOnly;
        mixed = !(threshold > 0 && extent <= threshold && gridFits &&
                  volumeWithinBound(extent, topk, ranks, messageBytes, maxBytes));
    }
    int salt = 0;  // advanced before every dispatch, the same on every rank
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
                    record(payloadErrors, received[slot * gHidden + byte] != tokenByte(source, token, byte, step, salt));
                if (forwarded) {
                    scaleRow(expectedScales.data(), source, token, step, salt);
                    record(scaleErrors, memcmp(receivedScales.data() + slot * scaleBytes, expectedScales.data(), scaleBytes) != 0);
                }
                for (int k = 0; k < topk; ++k) {
                    const int e = expert(source, token, k, step, experts);
                    const int expectedId = e / localExperts == rank ? e % localExperts : -1;
                    routed |= expectedId >= 0;
                    record(idErrors, receivedIds[slot * topk + k] != expectedId);
                    record(weightErrors, receivedWeights[slot * topk + k] != weight(source, token, k, step, salt));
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

    auto loadInputs = [&](int step) {
        // New payload, scales and weights for the next dispatch; the routing of the step stays.
        ++salt;
        for (int token = 0; token <= extent; ++token) {
            for (int byte = 0; byte < gHidden; ++byte)
                hostInput[static_cast<size_t>(token) * gHidden + byte] = tokenByte(rank, token, byte, step, salt);
            if (forwarded) scaleRow(hostScales.data() + static_cast<size_t>(token) * scaleBytes, rank, token, step, salt);
            for (int k = 0; k < topk; ++k) hostWeights[token * topk + k] = weight(rank, token, k, step, salt);
        }
        CUDA_OK(cudaMemcpy(inputData, hostInput.data(), hostInput.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(inputScales, hostScales.data(), hostScales.size(), cudaMemcpyHostToDevice));
        if (bf16Weights) {
            for (size_t i = 0; i < hostWeights.size(); ++i) hostWeightBits[i] = bf16Bits(hostWeights[i]);
            CUDA_OK(cudaMemcpy(inputWeights, hostWeightBits.data(), hostWeightBits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        } else {
            CUDA_OK(cudaMemcpy(inputWeights, hostWeights.data(), hostWeights.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    };

    // The kernel the library launched for the dispatch call just made on this rank, against the
    // documented selection (expectedLaunch): the compact counted kernel up to `threshold` tokens
    // of this rank within the send-volume bound and the general kernel otherwise, both built for
    // sources of either kernel when mixed sources are requested and the threshold is above 0; on
    // compact launches the count CTA, the destination split, the receive-only CTAs, the
    // fill-only CTAs and the grid.
    // Every shape this test admits is a compact shape (top-k up to 16, experts divisible by the
    // rank count, zero-copy output).
    auto checkLaunch = [&](int step, const char* mode) {
        int compact = -1, fillCtas = 0, mixedSources = 0, blocks = 0, countCta = 0, split = 1, notResident = 0;
        int recvOnlyCtas = 0;
        ncclEpGroup_test_getLastLlCftDispatchLaunch(
            group, &compact, &fillCtas, &mixedSources, &blocks, &countCta, &split, &notResident, &recvOnlyCtas);
        const int own = counts[rank];
        ExpectedLaunch want = expectedLaunch(
            ranks, extent, lamport ? extent : own, topk, messageBytes, threshold, countCtaRequest, splitLimit,
            fillRequest, lamport ? 0 : minCtas, smBudget, maxBytes);
        const int wantMixed = mixed && threshold > 0 ? 1 : 0;
        // A compact grid the device does not hold at once is replaced by the general kernel; the
        // library reports that, and only a run that declares grid=exceeds may see it.
        const bool fallback = notResident != 0;
        const bool fallbackOk = !fallback || (gridExceeds && want.compact == 1);
        if (fallback) want = ExpectedLaunch{};
        const int lamportHdr = ncclEpGroup_test_getLastLlCftDispatchLamportHdr(group);
        const bool gridOk = fillCtas == want.fillCtas && mixedSources == wantMixed && countCta == want.countCta &&
            split == want.split && recvOnlyCtas == want.recvOnlyCtas && (!want.compact || blocks == want.blocks);
        bool ok = fallbackOk && compact == want.compact && lamportHdr == 0 && gridOk;
        if (lamport) {
            // Rank 0 starts at the handle bound. Every rank must keep that grid even with zero tokens.
            if (lamportBlocks == 0) {
                lamportBlocks = blocks;
                MPI_Bcast(&lamportBlocks, 1, MPI_INT, 0, MPI_COMM_WORLD);
            }
            want.blocks = lamportBlocks;
            ok = compact == 1 && lamportHdr == 1 && blocks > 0 && blocks == want.blocks;
        }
        if (!ok) {
            fprintf(stderr, "LL_CFT_RECV_TAIL_LAUNCH_ERRORS rank=%d step=%d mode=%s tokens=%d threshold=%d fill_request=%d "
                    "count_cta_request=%d split_limit=%d min_ctas=%d sm_budget=%d message_bytes=%lld "
                    "launched: compact=%d count_cta=%d split=%d recv_only_ctas=%d fill_ctas=%d mixed_sources=%d blocks=%d grid_exceeds_device=%d "
                    "expected: compact=%d count_cta=%d split=%d recv_only_ctas=%d fill_ctas=%d mixed_sources=%d blocks=%d grid=%s "
                    "lamport_headers=%d (argument %d)\n",
                    rank, step, mode, own, threshold, fillRequest, countCtaRequest ? 1 : 0, splitLimit, minCtas, smBudget,
                    messageBytes, compact, countCta, split, recvOnlyCtas, fillCtas, mixedSources, blocks, notResident,
                    want.compact, want.countCta, want.split, want.recvOnlyCtas, want.fillCtas, wantMixed, want.blocks,
                    gridName, lamportHdr, lamport ? 1 : 0);
        }
        int local[3] = {ok ? 0 : 1, compact == 1, compact == 0}, total[3] = {0, 0, 0};
        MPI_Allreduce(local, total, 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (total[0] != 0) {
            fprintf(stderr, "LL_CFT_RECV_TAIL_FAILED rank=%d step=%d mode=%s launch_errors=%d\n", rank, step, mode, total[0]);
            MPI_Abort(MPI_COMM_WORLD, 8);
        }
        compactLaunches += compact == 1;
        generalLaunches += compact == 0;
        fillLaunches += fillCtas > 0;
        maxFillCtas = std::max(maxFillCtas, fillCtas);
        if (compact == 1) maxBlocks = std::max(maxBlocks, blocks);
        mixedDispatches += total[1] > 0 && total[2] > 0;
        kinds[0] += countCta == 1;
        kinds[1] += split == 2;
        kinds[2] += split == 4;
        kinds[3] += compact == 1 && own >= 1 && countCta == 0;
        kinds[4] += compact == 0 && !fallback && threshold > 0 && own <= threshold;
        kinds[5] += fallback;
        kinds[6] += recvOnlyCtas > 0;
        maxRecvOnlyCtas = std::max(maxRecvOnlyCtas, recvOnlyCtas);
    };

    // Counted-byte state after a dispatch that has completed on every rank (validate ends with a
    // collective): the general kernel waits for a counted source on every receive lane and the
    // compact kernel on lane zero only, so with mixed sources the compact kernel has to bring the
    // other lanes along. Without them no general kernel ever meets a counted source, and only
    // lane zero is used. With Lamport headers the kernel also brings every lane along (another
    // handle of the group may run the general kernel), so every lane is checked.
    auto checkByteState = [&](int step, const char* mode) {
        NCCL_OK(ncclEpGroup_test_copyLlCftByteState(group, nullptr, nullptr, byteCounters.data(), byteTargets.data()));
        unsigned long long errors = 0, total = 0;
        for (int slot = 0; slot < 2 * ranks; ++slot) {
            const uint64_t* const lanes = byteTargets.data() + static_cast<size_t>(slot) * stateLanes;
            int behind = 0, firstLane = -1;
            for (int lane = 0; lane < ((mixed || lamport) ? stateLanes : 1); ++lane) {
                if (lanes[lane] != byteCounters[slot]) {
                    if (firstLane < 0) firstLane = lane;
                    ++behind;
                }
            }
            if (behind != 0) {
                errors += behind;
                fprintf(stderr, "LL_CFT_RECV_TAIL_BYTE_STATE_ERRORS rank=%d step=%d mode=%s parity=%d source=%d "
                        "counter=%llu lanes_off=%d of %d first_lane=%d target=%llu\n",
                        rank, step, mode, slot / ranks, slot % ranks, static_cast<unsigned long long>(byteCounters[slot]),
                        behind, stateLanes, firstLane, static_cast<unsigned long long>(lanes[firstLane]));
            }
        }
        MPI_Allreduce(&errors, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (total != 0) {
            fprintf(stderr, "LL_CFT_RECV_TAIL_FAILED rank=%d step=%d mode=%s byte_state local_errors=%llu total_errors=%llu\n",
                    rank, step, mode, errors, total);
            MPI_Abort(MPI_COMM_WORLD, 9);
        }
        ++byteStateChecks;
    };

    // Parity copy of a graph replay, from the byte counters checkByteState has just read
    // (byteCounters) and their state before the replay (replayCounters): the copy whose counter of
    // a source grew. A source without counted bytes for this rank grows neither. The dispatch of a
    // replay runs in the copy of the LL epoch bank of that launch and nothing else advances the
    // epoch between two replays, so a source alternates between the copies, and the sources of one
    // replay agree.
    auto checkReplayParity = [&](int step, int replay) {
        unsigned long long errors = 0, total = 0;
        int dispatchParity = -1;
        for (int source = 0; source < ranks; ++source) {
            const bool grew[2] = {byteCounters[source] != replayCounters[source],
                                  byteCounters[ranks + source] != replayCounters[ranks + source]};
            const int parity = grew[0] ? 0 : grew[1] ? 1 : -1;
            const bool both = grew[0] && grew[1];
            const bool disagrees = parity >= 0 && dispatchParity >= 0 && parity != dispatchParity;
            const bool repeated = parity >= 0 && parity == replayParity[source];
            if (parity >= 0 && dispatchParity < 0) dispatchParity = parity;
            if (parity >= 0 && replayParity[source] >= 0) ++parityChecks;
            if (both || disagrees || repeated) {
                ++errors;
                fprintf(stderr, "LL_CFT_RECV_TAIL_REPLAY_PARITY_ERRORS rank=%d step=%d replay=%d source=%d parity=%d "
                        "previous_replay=%d other_sources=%d both_copies=%d counters=%llu,%llu "
                        "before=%llu,%llu\n",
                        rank, step, replay, source, parity, replayParity[source], dispatchParity, both ? 1 : 0,
                        static_cast<unsigned long long>(byteCounters[source]),
                        static_cast<unsigned long long>(byteCounters[ranks + source]),
                        static_cast<unsigned long long>(replayCounters[source]),
                        static_cast<unsigned long long>(replayCounters[ranks + source]));
            }
            replayParity[source] = parity;
        }
        replayCounters = byteCounters;
        MPI_Allreduce(&errors, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (total != 0) {
            fprintf(stderr, "LL_CFT_RECV_TAIL_FAILED rank=%d step=%d replay=%d replay_parity local_errors=%llu "
                    "total_errors=%llu\n", rank, step, replay, errors, total);
            MPI_Abort(MPI_COMM_WORLD, 9);
        }
    };

    // Combine after a validated dispatch: every rank returns one BF16 row per received token and
    // each source receives, per token, the sum over the ranks that host one of its experts. A row
    // sent to the wrong token or source, a missing row and a row from an unused slot all change
    // a sum.
    auto roundTrip = [&](int step, const char* mode) {
        // Peer rows can land before this rank enters combine. Finish every rank's expert rows and
        // the poison of its combined output before any rank starts.
        fillExpertRows<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            outputSets[cur].data, gHidden, counters, reinterpret_cast<uint16_t*>(expertRows.data), combineElements,
            extent, rank, salt);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemsetAsync(combined.data, kCombinePoison, combined.logicalBytes, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);
        NCCL_OK(ncclEpCombine(handle, &combineInputs, &combineOutputs, nullptr, stream));
        NCCL_OK(ncclEpComplete(handle, nullptr, stream));
        CUDA_OK(cudaMemsetAsync(deviceErrors, 0, sizeof(unsigned long long), stream));
        for (const OutputBuffer* buffer : {&expertRows, &combined}) {
            checkSuffix<<<256, 256, 0, stream>>>(buffer->data, buffer->logicalBytes, buffer->allocatedBytes, deviceErrors);
        }
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaStreamSynchronize(stream));
        unsigned long long canaryErrors = 0;
        CUDA_OK(cudaMemcpy(&canaryErrors, deviceErrors, sizeof(canaryErrors), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(combinedHost.data(), combined.data, combined.logicalBytes, cudaMemcpyDeviceToHost));
        const int localExperts = experts / ranks;
        const int own = counts[rank];
        const uint16_t poison = static_cast<uint16_t>(kCombinePoison) << 8 | kCombinePoison;
        unsigned long long sumErrors = 0, unusedErrors = 0;
        int firstBadToken = -1;
        std::vector<int> hosts;
        for (int token = 0; token < extent; ++token) {
            const uint16_t* const row = combinedHost.data() + static_cast<size_t>(token) * combineElements;
            unsigned long long bad = 0;
            if (token >= own) {
                // Rows beyond this rank's token count are not part of the output.
                for (int element = 0; element < combineElements; ++element) bad += row[element] != poison;
                unusedErrors += bad;
            } else {
                hosts.clear();
                for (int k = 0; k < topk; ++k) {
                    const int host = expert(rank, token, k, step, experts) / localExperts;
                    if (std::find(hosts.begin(), hosts.end(), host) == hosts.end()) hosts.push_back(host);
                }
                // expertValue repeats every kExpertValues elements.
                float sums[kExpertValues];
                for (int phase = 0; phase < kExpertValues; ++phase) {
                    int sum = 0;
                    for (int host : hosts) sum += expertValue(host, rank, token, phase, salt);
                    sums[phase] = static_cast<float>(sum);
                }
                for (int element = 0; element < combineElements; ++element)
                    bad += bf16Value(row[element]) != sums[element % kExpertValues];
                sumErrors += bad;
            }
            if (bad != 0 && firstBadToken < 0) firstBadToken = token;
        }
        unsigned long long errors = sumErrors + unusedErrors + canaryErrors, total = 0;
        if (errors != 0) {
            fprintf(stderr, "LL_CFT_RECV_TAIL_COMBINE_ERRORS rank=%d step=%d mode=%s tokens=%d sums=%llu unused_rows=%llu "
                    "canary=%llu first_token=%d\n",
                    rank, step, mode, own, sumErrors, unusedErrors, canaryErrors, firstBadToken);
        }
        MPI_Allreduce(&errors, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (total != 0) {
            fprintf(stderr, "LL_CFT_RECV_TAIL_FAILED rank=%d step=%d mode=%s combine local_errors=%llu total_errors=%llu\n",
                    rank, step, mode, errors, total);
            MPI_Abort(MPI_COMM_WORLD, 5);
        }
        ++roundTrips;
    };

    for (int step = 0; step < 6; ++step) {
        for (int source = 0; source < ranks; ++source) counts[source] = sequence[(uniform ? step : step + source) % 6];
        const int own = counts[rank];
        for (int token = 0; token <= extent; ++token) {
            for (int k = 0; k < topk; ++k) hostRouting[token * topk + k] = expert(rank, token, k, step, experts);
        }
        CUDA_OK(cudaMemcpy(routing, hostRouting.data(), hostRouting.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        in->sizes[0] = inScale->sizes[0] = inWeight->sizes[0] = route->sizes[0] = combinedOut->sizes[0] = own;
        if (lamport) {
            ncclEpHandleUpdateConfig_t update = NCCL_EP_HANDLE_UPDATE_CONFIG_INIT;
            update.max_num_tokens = extent;
            NCCL_OK(ncclEpUpdateHandleEx(handle, route, nullptr, &update, stream));
        } else {
            NCCL_OK(ncclEpUpdateHandle(handle, route, nullptr, stream));
        }
        // Capture and replay on the fresh group before its first eager dispatch.
        cudaGraph_t graph{};
        cudaGraphExec_t executable{};
        selectOutputs(1 - (step & 1));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        dispatch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&executable, graph, 0));
        checkLaunch(step, "capture");
        // Every dispatch before this point has completed on every rank: the counters are at rest.
        NCCL_OK(ncclEpGroup_test_copyLlCftByteState(group, nullptr, nullptr, replayCounters.data(), nullptr));
        std::fill(replayParity.begin(), replayParity.end(), -1);
        for (int replay = 0; replay < replays; ++replay) {
            loadInputs(step);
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
            checkByteState(step, "graph_replay");
            checkReplayParity(step, replay);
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
        loadInputs(step);
        prepareRemoteOutputs();
        dispatch();
        checkLaunch(step, "eager");
        validate(step, "eager");
        checkByteState(step, "eager");
        roundTrip(step, "eager");

        // Only one rank attempts an invalid local update. Coordinate the
        // result before the next collective, then exercise its previous state.
        const int rejectingRank = step % ranks;
        int rejected = 0;
        if (rank == rejectingRank) rejected = ncclEpUpdateHandle(handle, badRoute, nullptr, stream) == ncclInvalidArgument;
        int rejectedTotal = 0;
        MPI_Allreduce(&rejected, &rejectedTotal, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (rejectedTotal != 1) MPI_Abort(MPI_COMM_WORLD, 6);
        ++rejectedUpdates;
        loadInputs(step);
        prepareRemoteOutputs();
        dispatch();
        checkLaunch(step, "after_rejected_update");
        validate(step, "after_rejected_update");
        checkByteState(step, "after_rejected_update");
        roundTrip(step, "after_rejected_update");
    }
    unsigned long long launches[10] = {compactLaunches, generalLaunches, fillLaunches, kinds[0], kinds[1], kinds[2],
                                       kinds[3], kinds[4], kinds[5], kinds[6]};
    unsigned long long launchTotals[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int maxima[3] = {maxFillCtas, maxBlocks, maxRecvOnlyCtas}, maximaTotal[3] = {0, 0, 0};
    MPI_Reduce(launches, launchTotals, 10, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(maxima, maximaTotal, 3, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    unsigned long long fallbacks = kinds[5], fallbacksTotal = 0;
    MPI_Allreduce(&fallbacks, &fallbacksTotal, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (gridExceeds && fallbacksTotal == 0) {
        if (rank == 0) fprintf(stderr, "LL_CFT_RECV_TAIL_FAILED grid=exceeds, but every compact grid of the run fit the device\n");
        MPI_Abort(MPI_COMM_WORLD, 8);
    }
    unsigned long long parityChecksTotal = 0;
    MPI_Reduce(&parityChecks, &parityChecksTotal, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("LL_CFT_RECV_TAIL_PASSED ranks=%d capacity=%d topk=%d hidden=%d uniform=%d form=%s experts=%d weights=%s steps=6 checks=%llu rejected_updates=%llu graph_replays_per_step=%d poisoned_ids=1 suffix_canaries=1 remote_poison_barrier=1 local_graph_poison=1 "
                          "threshold=%d fill_request=%d mixed_sources=%d count_cta_request=%d split_limit=%d min_ctas=%d compact_launches=%llu general_launches=%llu fill_cta_launches=%llu max_fill_ctas=%d "
                          "count_cta_launches=%llu split2_launches=%llu split4_launches=%llu election_launches=%llu volume_bound_general_launches=%llu grid_exceeds_device_launches=%llu max_compact_blocks=%d "
                          "recv_only_launches=%llu max_recv_only_ctas=%d "
                          "dispatches_with_both_kernels=%llu combine_round_trips=%llu byte_state_checks=%llu replay_parity_checks=%llu\n",
                          ranks, extent, topk, gHidden, uniform ? 1 : 0, formName, experts, weightName, checks, rejectedUpdates, replays,
                          threshold, fillRequest, mixed ? 1 : 0, countCtaRequest ? 1 : 0, splitLimit, minCtas, launchTotals[0], launchTotals[1], launchTotals[2], maximaTotal[0],
                          launchTotals[3], launchTotals[4], launchTotals[5], launchTotals[6], launchTotals[7], launchTotals[8], maximaTotal[1],
                          launchTotals[9], maximaTotal[2],
                          mixedDispatches, roundTrips, byteStateChecks, parityChecksTotal);
    NCCL_OK(ncclEpHandleDestroy(handle));
    NCCL_OK(ncclEpGroupDestroy(group));
    for (auto* descriptor : {in, inScale, inWeight, route, badRoute, out, outScale, outWeight, outId, outCount,
                             expertOut, combinedOut})
        NCCL_OK(ncclEpTensorDestroy(descriptor));
    for (OutputBuffer* buffer : {&outputSets[0], &scaleSets[0], &outputSets[1], &scaleSets[1], &weights, &ids,
                                 &expertRows, &combined})
        buffer->release(comm);
    for (void* ptr : std::vector<void*>{inputData, inputScales, inputWeights, routing, invalidRouting, counters, deviceErrors})
        CUDA_OK(cudaFree(ptr));
    CUDA_OK(cudaStreamDestroy(stream));
    NCCL_OK(ncclCommDestroy(comm));
    MPI_Comm_free(&local);
    MPI_Finalize();
    return 0;
}
