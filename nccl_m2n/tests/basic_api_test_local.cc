/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * basic_api_test_local — gtest-parametrized single-process driver for the
 * basic_api matrix. Each TestCase is one gtest parameter; the fixture still
 * runs one pthread per rank over ncclCommInitAll.
 *
 * Useful for dev workstations: no MPI install, no mpirun, no scheduler.
 * Cases requiring more ranks than available GPUs report as SKIP/no-op.
 ************************************************************************/

#include <gtest/gtest.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>

#include <cuda_runtime.h>
#include <nccl.h>

#include "nccl_m2n.h"
#include "basic_api_test_core.h"
#include "m2n_log.h"
#include "reshard_internal.h"
#include "m2n_timeout.h"
#include "reshard_call_setup.h"

namespace {

/* ======================================================================
 * Bootstrap-specific shared context.
 * ====================================================================*/

struct LocalCtx {
  pthread_barrier_t barrier;
  std::vector<int> aggBuf; /* size == worldSize */
  pthread_mutex_t printMu; /* serializes optional verbose prints */
};

/* ======================================================================
 * TestEnv hooks.
 * ====================================================================*/

static void localBarrier(TestEnv* env) {
  LocalCtx* c = (LocalCtx*)env->ctx;
  pthread_barrier_wait(&c->barrier);
}

static int localAllreduceMinInt(TestEnv* env, int local) {
  LocalCtx* c = (LocalCtx*)env->ctx;
  c->aggBuf[env->rank] = local;
  pthread_barrier_wait(&c->barrier);
  int m = c->aggBuf[0];
  for (int i = 1; i < env->worldSize; ++i)
    if (c->aggBuf[i] < m) m = c->aggBuf[i];
  pthread_barrier_wait(&c->barrier); /* ensure all read aggBuf before next overwrite */
  return m;
}

static bool localIsRank0Printer(TestEnv* env) {
  return env->rank == 0;
}

/* ======================================================================
 * gtest parameter registry state.
 * ====================================================================*/

struct LocalParam {
  TestCase tc;
  ApiKind api = ApiKind::Window;
};

[[maybe_unused]] static void printTo(const LocalParam& param, std::ostream* os) {
  *os << (param.api == ApiKind::Default ? "default" : "window") << ":" << param.tc.name;
}

static BasicApiCliArgs gCli;
static const char* gResolvedCopyAlgorithm = "PACK";
static std::vector<TestCase> gCases;
static int gWorldSize = 0;
static int gNumDevices = 0;
static size_t gBufferBytes = 4096;
static std::vector<ncclComm_t> gComms;
static std::vector<ncclM2nHandle_t> gM2nHandles;

#ifdef NCCL_M2N_TESTING
/* The completion-fence failure paths decide whether an epoch is quarantined,
 * and nothing exercised them. Injection and quarantine are both process-global,
 * so every case here restores them through a guard rather than on the happy
 * path only. */
class DevCommFailureStateGuard {
public:
  DevCommFailureStateGuard()
    : quarantineWasRequired_(reshardResourcesNeedQuarantine()), logLevel_(reshardGetLogLevel()) {}

  /* Runs on every exit path, including an assertion failure part-way through a
   * case. cacheFinalize disarms any injection the case never reached, so there
   * is no bookkeeping here about how far it got. */
  ~DevCommFailureStateGuard() {
    cacheFinalize();
    if (quarantineWasRequired_) {
      reshardRequireResourceQuarantine();
    } else {
      reshardClearResourceQuarantine();
    }
    reshardSetLogLevel(logLevel_);
  }

  void failNextCompletionRecord(bool failStreamSynchronize) {
    reshardFailNextCompletionEventRecordForTest(failStreamSynchronize);
  }

  void failNextCacheEventSynchronize() { reshardFailNextCacheEventSynchronizeForTest(); }

  void enableWarningLogs() { reshardSetLogLevel(RESHARD_LOG_WARN); }

private:
  bool quarantineWasRequired_;
  ReshardLogLevel logLevel_;
};

/* A CUDA stream and event owned for the duration of one case. */
struct FenceProbeResources {
  cudaStream_t stream = nullptr;
  cudaEvent_t event = nullptr;

  ~FenceProbeResources() {
    if (event != nullptr) {
      (void)cudaEventDestroy(event);
    }
    if (stream != nullptr) {
      (void)cudaStreamSynchronize(stream);
      (void)cudaStreamDestroy(stream);
    }
  }

  cudaError_t create() {
    cudaError_t result = cudaSetDevice(0);
    if (result == cudaSuccess) {
      result = cudaStreamCreate(&stream);
    }
    if (result == cudaSuccess) {
      result = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    }
    return result;
  }
};

static bool fenceTestSelected() {
  return gCli.filter != nullptr && strcmp(gCli.filter, "devcomm_fence_failures") == 0;
}
#endif /* NCCL_M2N_TESTING */

static void* callInvalidReshard(void* resultPtr) {
  ncclResult_t* result = static_cast<ncclResult_t*>(resultPtr);
  *result = ncclReshard(nullptr, nullptr, nullptr, nullptr, nullptr);
  return nullptr;
}

TEST(ReshardMeshValidationTest, RequiresDisjointIntervalsForMultiRankCommunicators) {
  int multiRankDims[2] = {2, 1};
  ncclMesh_t src = NCCL_M2N_MESH_INITIALIZER;
  src.ndims = 2;
  src.dims = multiRankDims;
  src.startRank = 0;
  ncclMesh_t overlappingDst = src;
  overlappingDst.startRank = 1;
  ncclMesh_t disjointDst = src;
  disjointDst.startRank = 2;

  EXPECT_EQ(ncclInvalidArgument, validateReshardMeshBounds(&src, &overlappingDst, 4, 0));
  EXPECT_EQ(ncclSuccess, validateReshardMeshBounds(&src, &disjointDst, 4, 0));

  int selfDims[2] = {1, 1};
  ncclMesh_t self = NCCL_M2N_MESH_INITIALIZER;
  self.ndims = 2;
  self.dims = selfDims;
  EXPECT_EQ(ncclSuccess, validateReshardMeshBounds(&self, &self, 1, 0));
}

TEST(M2nGroupTest, DeeplyNestedGroupDefersSubmissionToOutermostEnd) {
  EXPECT_EQ(ncclSuccess, ncclM2nGroupStart());
  EXPECT_EQ(ncclSuccess, ncclReshard(nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(ncclSuccess, ncclM2nGroupStart());
  EXPECT_EQ(ncclSuccess, ncclReshard(nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(ncclSuccess, ncclM2nGroupStart());
  EXPECT_EQ(ncclSuccess, ncclReshard(nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(ncclSuccess, ncclM2nGroupEnd());
  EXPECT_EQ(ncclSuccess, ncclM2nGroupEnd());
  EXPECT_EQ(ncclInvalidArgument, ncclM2nGroupEnd());
  EXPECT_NE(std::string::npos, std::string(ncclM2nGetLastError()).find("entry 0 of 3 failed"));
}

TEST(M2nGroupTest, DeferredValidationReportsOriginalEntryIndex) {
  EXPECT_EQ(ncclSuccess, ncclM2nGroupStart());
  EXPECT_EQ(ncclSuccess, ncclReshard(nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(ncclInvalidArgument, ncclM2nGroupEnd());
  EXPECT_NE(std::string::npos, std::string(ncclM2nGetLastError()).find("entry 0 of 1 failed"));
  EXPECT_NE(std::string::npos, std::string(ncclM2nGetLastError()).find("comm must be non-null"));
}

TEST(M2nGroupTest, MixedContextsCanBeRecordedAndAborted) {
  int meshDims[1] = {1};
  size_t localShape[1] = {1};
  int placements[1] = {NCCL_RESHARD_REPLICATE};
  ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
  mesh.ndims = 1;
  mesh.dims = meshDims;
  ncclDistTensor_t src = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  ncclDistTensor_t dst = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  src.localShape = localShape;
  dst.localShape = localShape;
  src.ndims = 1;
  dst.ndims = 1;
  src.dtype = ncclUint8;
  dst.dtype = ncclUint8;
  src.placements = placements;
  dst.placements = placements;
  src.mesh = &mesh;
  dst.mesh = &mesh;

  EXPECT_EQ(ncclSuccess, ncclM2nGroupStart());
  EXPECT_EQ(ncclSuccess,
            ncclReshard(nullptr, reinterpret_cast<ncclComm_t>(1), &src, &dst, nullptr));
  EXPECT_EQ(ncclSuccess,
            ncclReshard(nullptr, reinterpret_cast<ncclComm_t>(2), &src, &dst, cudaStreamPerThread));
  EXPECT_EQ(ncclSuccess,
            ncclReshardWithWindow(reinterpret_cast<ncclM2nHandle_t>(3),
                                  reinterpret_cast<ncclComm_t>(1),
                                  reinterpret_cast<ncclWindow_t>(4), &src, &dst,
                                  cudaStreamLegacy));
  EXPECT_EQ(ncclSuccess, ncclM2nGroupAbort());
}

TEST(NcclReshardStackTest, RejectsInvalidCallOnTwoMiBThread) {
  pthread_attr_t attr;
  ASSERT_EQ(0, pthread_attr_init(&attr));
  ASSERT_EQ(0, pthread_attr_setstacksize(&attr, 2 * 1024 * 1024));

  ncclResult_t result = ncclSuccess;
  pthread_t thread;
  ASSERT_EQ(0, pthread_create(&thread, &attr, callInvalidReshard, &result));
  ASSERT_EQ(0, pthread_attr_destroy(&attr));

  ASSERT_EQ(0, pthread_join(thread, nullptr));
  EXPECT_EQ(ncclInvalidArgument, result);
}

static std::vector<LocalParam> selectedLocalParams() {
  std::vector<LocalParam> params;
  std::vector<TestCase> cases = basicApiSelectCases(gCases, gCli);
  std::vector<ApiKind> apis;
  if (basicApiRunAllApis(gCli)) {
    apis = {ApiKind::Window, ApiKind::Default};
  } else {
    apis = {basicApiRequestedApi(gCli)};
  }
  for (ApiKind api : apis) {
    for (const TestCase& tc : cases) {
      if (tc.group == "graph_capture") {
        continue;
      }
      /* window_null asserts that ncclReshardWithWindow tolerates a NULL
       * window. The default API takes no window at all, so the case is
       * meaningless there and would only inflate default-API case counts. */
      if (tc.group == "window_null" && api != ApiKind::Window) {
        continue;
      }
      params.push_back(LocalParam{tc, api});
    }
  }
  return params;
}

static std::string gtestCaseName(const ::testing::TestParamInfo<LocalParam>& info) {
  std::string prefix = (info.param.api == ApiKind::Default) ? "default" : "window";
  return basicApiGtestCaseName(info.param.tc.name, info.index, prefix.c_str());
}

/* ======================================================================
 * Per-thread payload.
 * ====================================================================*/

struct ThreadArg {
  int rank;
  int worldSize;
  int device;
  ncclComm_t comm;
  ncclM2nHandle_t m2nHandle;
  LocalCtx* ctx;
  const TestCase* tc;
  ApiKind api;
  bool verbose;

  CaseStatus status;
  char skipReason[192];
  char failReason[192];
};

static void* threadMain(void* p) {
  ThreadArg* a = (ThreadArg*)p;

  TEST_CUDACHECK(cudaSetDevice(a->device));

  cudaStream_t stream;
  TEST_CUDACHECK(cudaStreamCreate(&stream));

  cudaStream_t alternateStream = nullptr;
  if (a->tc->bAsyncOrdering) {
    TEST_CUDACHECK(cudaStreamCreateWithFlags(&alternateStream, cudaStreamNonBlocking));
  }

  void* buffer = nullptr;
  TEST_NCCLCHECK(ncclMemAlloc(&buffer, gBufferBytes));

  void* copyBuffer = nullptr;
  if (a->api == ApiKind::Default) {
    TEST_CUDACHECK(cudaMalloc(&copyBuffer, gBufferBytes));
  }

  TestEnv env{};
  env.rank = a->rank;
  env.worldSize = a->worldSize;
  env.device = a->device;
  env.comm = a->comm;
  env.stream = stream;
  env.alternateStream = alternateStream;
  env.m2nHandle = a->m2nHandle;
  env.buffer = buffer;
  env.bufferBytes = gBufferBytes;
  env.copyBuffer = copyBuffer;
  env.copyBufferBytes = (copyBuffer != nullptr) ? gBufferBytes : 0;
  env.apiKind = a->api;
  env.expectPack = strcmp(gResolvedCopyAlgorithm, "PACK") == 0;
  env.verbose = a->verbose;
  env.barrier = localBarrier;
  env.allreduceMinInt = localAllreduceMinInt;
  env.isRank0Printer = localIsRank0Printer;
  env.ctx = a->ctx;

  CaseResult res = runOneCase(*a->tc, &env);
  a->status = res.status;
  if (res.skipReason != nullptr) snprintf(a->skipReason, sizeof(a->skipReason), "%s", res.skipReason);
  if (res.failReason != nullptr) snprintf(a->failReason, sizeof(a->failReason), "%s", res.failReason);

  TEST_CUDACHECK(cudaStreamSynchronize(stream));
  if (alternateStream != nullptr) {
    TEST_CUDACHECK(cudaStreamSynchronize(alternateStream));
  }

  /* Keep rank-local buffers alive until every thread has left runOneCase. */
  pthread_barrier_wait(&a->ctx->barrier);

  if (copyBuffer != nullptr) {
    TEST_CUDACHECK(cudaFree(copyBuffer));
  }
  TEST_NCCLCHECK(ncclMemFree(buffer));
  if (alternateStream != nullptr) {
    TEST_CUDACHECK(cudaStreamDestroy(alternateStream));
  }
  TEST_CUDACHECK(cudaStreamDestroy(stream));
  return nullptr;
}

struct LocalCaseResult {
  CaseStatus status;
  std::string reason;
};

static LocalCaseResult runLocalCase(const TestCase& tc, ApiKind api) {
  LocalCtx ctx{};
  ctx.aggBuf.assign(gWorldSize, 0);
  pthread_mutex_init(&ctx.printMu, nullptr);
  pthread_barrier_init(&ctx.barrier, nullptr, gWorldSize);

  std::vector<pthread_t> tids(gWorldSize);
  std::vector<ThreadArg> args(gWorldSize);
  for (int r = 0; r < gWorldSize; ++r) {
    args[r].rank = r;
    args[r].worldSize = gWorldSize;
    args[r].device = r;
    args[r].comm = gComms[r];
    args[r].m2nHandle = gM2nHandles[r];
    args[r].ctx = &ctx;
    args[r].tc = &tc;
    args[r].api = api;
    args[r].verbose = gCli.verbose;
    args[r].status = CASE_FAIL;
    args[r].skipReason[0] = '\0';
    args[r].failReason[0] = '\0';
    int rc = pthread_create(&tids[r], nullptr, threadMain, &args[r]);
    if (rc != 0) {
      fprintf(stderr, "pthread_create rank=%d failed: %d\n", r, rc);
      _Exit(1);
    }
  }
  for (int r = 0; r < gWorldSize; ++r) pthread_join(tids[r], nullptr);

  pthread_barrier_destroy(&ctx.barrier);
  pthread_mutex_destroy(&ctx.printMu);

  for (const ThreadArg& arg : args) {
    if (arg.status == CASE_FAIL) {
      return LocalCaseResult{
        CASE_FAIL,
        (arg.failReason[0] != '\0') ? arg.failReason : "rank reported failure",
      };
    }
  }
  for (const ThreadArg& arg : args) {
    if (arg.status == CASE_SKIP) {
      return LocalCaseResult{
        CASE_SKIP,
        (arg.skipReason[0] != '\0') ? arg.skipReason : "rank reported skip",
      };
    }
  }
  return LocalCaseResult{CASE_PASS, ""};
}

class BasicApiLocalTest : public ::testing::TestWithParam<LocalParam> {};

/* Exercises cross-rank agreement on the split decision: the two ranks supply
 * deliberately different local values and must receive the same reduced
 * result. The helper it drives is test-only instrumentation, so the whole
 * case compiles away in a build without it. */
#ifdef NCCL_M2N_TESTING
TEST(LocalRankProgressTest, CollectiveSectionsAdmitPeerRanks) {
  if (gCli.filter == nullptr || strcmp(gCli.filter, "local_collective_progress") != 0) {
    GTEST_SKIP() << "run with --filter local_collective_progress";
  }
  if (gWorldSize != 2) {
    GTEST_SKIP() << "requires exactly two local ranks";
  }

  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  ncclResult_t results[2] = {};
  int reduced[2] = {};
  cudaError_t cudaResults[2] = {};
  std::thread threads[2];
  for (int rank = 0; rank < 2; rank++) {
    threads[rank] = std::thread([&, rank] {
      cudaResults[rank] = cudaSetDevice(rank);
      cudaStream_t stream = nullptr;
      if (cudaResults[rank] == cudaSuccess) {
        cudaResults[rank] = cudaStreamCreate(&stream);
      }
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if (cudaResults[rank] == cudaSuccess) {
        M2nApiLock apiLock;
        results[rank] = reshardTestBroadcastMaxInt(gComms[rank], stream, rank, &reduced[rank]);
        cudaResults[rank] = cudaStreamDestroy(stream);
      }
    });
  }
  while (ready.load(std::memory_order_acquire) != 2) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(ncclSuccess, results[0]);
  EXPECT_EQ(ncclSuccess, results[1]);
  EXPECT_EQ(1, reduced[0]);
  EXPECT_EQ(1, reduced[1]);
  EXPECT_EQ(cudaSuccess, cudaResults[0]);
  EXPECT_EQ(cudaSuccess, cudaResults[1]);
}

/* A failed record leaves work possibly already enqueued, so the stream is
 * synchronized instead. That still fences the resource, so the call reports the
 * failure without condemning the epoch. */
TEST(DevCommFenceFailureTest, RecordFailureFencedByStreamSyncDoesNotQuarantine) {
  if (!fenceTestSelected()) {
    GTEST_SKIP() << "run with --filter devcomm_fence_failures";
  }
  DevCommFailureStateGuard stateGuard;
  reshardClearResourceQuarantine();
  FenceProbeResources probe;
  ASSERT_EQ(cudaSuccess, probe.create());

  stateGuard.failNextCompletionRecord(/*failStreamSynchronize=*/false);
  EXPECT_EQ(ncclSystemError, reshardRecordCompletionEvent(probe.event, probe.stream, "DevComm"));
  EXPECT_FALSE(reshardResourcesNeedQuarantine());
}

/* Neither the event nor its stream can fence the work, so there is no way left
 * to prove the GPU is done and the epoch has to be quarantined. */
TEST(DevCommFenceFailureTest, RecordAndStreamSyncFailureQuarantinesEpoch) {
  if (!fenceTestSelected()) {
    GTEST_SKIP() << "run with --filter devcomm_fence_failures";
  }
  DevCommFailureStateGuard stateGuard;
  reshardClearResourceQuarantine();
  FenceProbeResources probe;
  ASSERT_EQ(cudaSuccess, probe.create());

  stateGuard.failNextCompletionRecord(/*failStreamSynchronize=*/true);
  EXPECT_EQ(ncclSystemError, reshardRecordCompletionEvent(probe.event, probe.stream, "DevComm"));
  EXPECT_TRUE(reshardResourcesNeedQuarantine());
}

/* The poisoned flag is what stops a DevComm whose last use could not be fenced
 * from being handed straight back out. bSerializeUses is set explicitly because
 * it normally tracks NCCL_RESHARD_USE_INTERNAL_STREAMS, and the refusal must
 * hold regardless of how the process was configured. */
TEST(DevCommFenceFailureTest, PoisonedUseStateIsRefusedOnNextAcquisition) {
  if (!fenceTestSelected()) {
    GTEST_SKIP() << "run with --filter devcomm_fence_failures";
  }
  DevCommFailureStateGuard stateGuard;
  reshardClearResourceQuarantine();
  FenceProbeResources probe;
  ASSERT_EQ(cudaSuccess, probe.create());

  std::shared_ptr<ReshardDevCommUseState> useState = std::make_shared<ReshardDevCommUseState>();
  useState->bSerializeUses = true;

  ReshardDevCommUse firstUse;
  ASSERT_EQ(ncclSuccess, reshardPrepareDevCommUse(probe.event, useState, probe.stream, &firstUse));
  stateGuard.failNextCompletionRecord(/*failStreamSynchronize=*/true);
  EXPECT_EQ(ncclSystemError, reshardRecordDevCommUse(&firstUse, probe.stream));
  EXPECT_TRUE(useState->bPoisoned);

  /* The reservation must have been released even though recording failed, or
   * this second prepare would deadlock rather than return. */
  ReshardDevCommUse secondUse;
  EXPECT_EQ(ncclSystemError, reshardPrepareDevCommUse(probe.event, useState, probe.stream, &secondUse));
}

/* Retirement is where the fence actually protects something: if the completion
 * event cannot be synchronized, the DevComm must be retained rather than
 * destroyed under a running kernel. Needs a genuinely cached DevComm, so this
 * case creates one collectively across both local ranks. */
TEST(DevCommFenceFailureTest, RetirementRetainsDevCommWhenCompletionCannotBeProven) {
  if (!fenceTestSelected()) {
    GTEST_SKIP() << "run with --filter devcomm_fence_failures";
  }
  if (gWorldSize != 2) {
    GTEST_SKIP() << "requires exactly two local ranks";
  }

  DevCommFailureStateGuard stateGuard;
  stateGuard.enableWarningLogs();
  reshardClearResourceQuarantine();

  /* ncclDevCommCreate is collective, so both ranks must reach it. */
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  ncclResult_t results[2] = {};
  cudaError_t cudaResults[2] = {};
  std::thread threads[2];
  for (int rank = 0; rank < 2; rank++) {
    threads[rank] = std::thread([&, rank] {
      cudaResults[rank] = cudaSetDevice(rank);
      cudaStream_t stream = nullptr;
      if (cudaResults[rank] == cudaSuccess) {
        cudaResults[rank] = cudaStreamCreate(&stream);
      }
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if (cudaResults[rank] == cudaSuccess) {
        M2nApiLock apiLock;
        ncclDevComm devComm{};
        ReshardDevCommUse use;
        results[rank] = reshardGetOrCreateDevComm(gComms[rank], /*numCtas=*/1, /*ginSignalCount=*/1,
                                                  /*ginCounterCount=*/0, RESHARD_DEVCOMM_BARRIER_WORLD,
                                                  reshardGetGinContextCount(), stream, &devComm, &use);
        if (results[rank] == ncclSuccess) {
          results[rank] = reshardRecordDevCommUse(&use, stream);
        }
        cudaResults[rank] = cudaStreamDestroy(stream);
      }
    });
  }
  while (ready.load(std::memory_order_acquire) != 2) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto& thread : threads) {
    thread.join();
  }
  ASSERT_EQ(cudaSuccess, cudaResults[0]);
  ASSERT_EQ(cudaSuccess, cudaResults[1]);
  ASSERT_EQ(ncclSuccess, results[0]);
  ASSERT_EQ(ncclSuccess, results[1]);

  /* Finalize is the deterministic retirement path; filling all 64 cache
   * identities would be testing eviction policy instead. */
  stateGuard.failNextCacheEventSynchronize();
  testing::internal::CaptureStdout();
  cacheFinalize();
  const std::string warnings = testing::internal::GetCapturedStdout();

  EXPECT_TRUE(reshardResourcesNeedQuarantine());
  EXPECT_NE(std::string::npos, warnings.find("Retaining DevComm after its completion event"));
}

TEST(M2nTimeoutTest, HandleTimeoutOverridesEnvironmentDefault) {
  const int savedTimeoutMs = gM2nTimeoutMs;
  ncclM2nConfig_t config = NCCL_M2N_CONFIG_INITIALIZER;
  gM2nTimeoutMs = 0;
  EXPECT_EQ(0, m2nResolveTimeoutMs(config));
  gM2nTimeoutMs = 750;
  EXPECT_EQ(750, m2nResolveTimeoutMs(config));
  config.timeoutMs = 0;
  EXPECT_EQ(0, m2nResolveTimeoutMs(config));
  config.timeoutMs = 25;
  EXPECT_EQ(25, m2nResolveTimeoutMs(config));
  gM2nTimeoutMs = savedTimeoutMs;
}

TEST(M2nTimeoutTest, ParsesTimeoutEnvironment) {
  const int savedTimeoutMs = gM2nTimeoutMs;
  const char* savedEnv = getenv("NCCL_M2N_TIMEOUT_MS");
  const std::string savedValue = savedEnv != nullptr ? savedEnv : "";

  ASSERT_EQ(0, setenv("NCCL_M2N_TIMEOUT_MS", "1500", 1));
  gM2nTimeoutMs = 0;
  applyM2nTimeoutEnv();
  EXPECT_EQ(1500, gM2nTimeoutMs);
  for (const char* bad : {"-5", "abc", "12x", ""}) {
    ASSERT_EQ(0, setenv("NCCL_M2N_TIMEOUT_MS", bad, 1));
    gM2nTimeoutMs = 0;
    testing::internal::CaptureStdout();
    applyM2nTimeoutEnv();
    (void)testing::internal::GetCapturedStdout();
    EXPECT_EQ(0, gM2nTimeoutMs) << "value \"" << bad << "\"";
  }
  unsetenv("NCCL_M2N_TIMEOUT_MS");
  gM2nTimeoutMs = 7;
  applyM2nTimeoutEnv();
  EXPECT_EQ(7, gM2nTimeoutMs);

  if (savedEnv != nullptr) setenv("NCCL_M2N_TIMEOUT_MS", savedValue.c_str(), 1);
  gM2nTimeoutMs = savedTimeoutMs;
}

TEST(M2nTimeoutTest, InitRejectsNegativeTimeout) {
  ncclM2nConfig_t config = NCCL_M2N_CONFIG_INITIALIZER;
  config.timeoutMs = -1;
  ncclM2nHandle_t handle = nullptr;
  EXPECT_EQ(ncclInvalidArgument, ncclM2nInit(&handle, &config));
  EXPECT_EQ(nullptr, handle);
}

TEST(M2nTimeoutTest, Version2ConfigIgnoresFormerPadding) {
  struct RestoreTimeout {
    int saved = gM2nTimeoutMs;
    ~RestoreTimeout() { gM2nTimeoutMs = saved; }
  } restore;
  gM2nTimeoutMs = 0;
  // Before version 3, timeoutMs was padding: whatever bytes it holds must not arm a timeout.
  for (int padding : {7, -5}) {
    ncclM2nConfig_t config = NCCL_M2N_CONFIG_INITIALIZER;
    config.version = 2;
    config.timeoutMs = padding;
    ncclM2nHandle_t handle = nullptr;
    testing::internal::CaptureStdout();  // the version mismatch warning
    const ncclResult_t init = ncclM2nInit(&handle, &config);
    (void)testing::internal::GetCapturedStdout();
    ASSERT_EQ(ncclSuccess, init) << "padding " << padding;
    std::shared_ptr<ncclM2nHandleState> state;
    EXPECT_EQ(ncclSuccess, acquireM2nHandle(handle, &state));
    if (state) EXPECT_EQ(0, m2nResolveTimeoutMs(state->config)) << "padding " << padding;
    state.reset();
    EXPECT_EQ(ncclSuccess, ncclM2nFinalize(handle));
  }
}

TEST(M2nTimeoutTest, AcceptsVersion2Descriptors) {
  // Version 3 changed only the config, so tensors and meshes built against version 2 still work,
  // in both the direct call validation and the grouped record validation.
  int meshDims[1] = {1};
  size_t localShape[1] = {1};
  int placements[1] = {NCCL_RESHARD_REPLICATE};
  ncclMesh_t mesh = NCCL_M2N_MESH_INITIALIZER;
  mesh.ndims = 1;
  mesh.dims = meshDims;
  ncclDistTensor_t tensor = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  tensor.localShape = localShape;
  tensor.ndims = 1;
  tensor.dtype = ncclUint8;
  tensor.placements = placements;
  tensor.mesh = &mesh;

  for (unsigned int version : {1u, 2u, NCCL_M2N_API_VERSION, NCCL_M2N_API_VERSION + 1}) {
    const ncclResult_t expected =
      (version >= 2 && version <= NCCL_M2N_API_VERSION) ? ncclSuccess : ncclInvalidArgument;
    tensor.version = version;
    mesh.version = version;
    testing::internal::CaptureStdout();  // rejected versions warn
    ReshardTensorSetup setup;
    const ncclResult_t direct = reshardPrepareTensorSetup("test", &tensor, &tensor, &setup);
    ncclResult_t grouped = ncclM2nGroupStart();
    if (grouped == ncclSuccess) {
      grouped = ncclReshard(nullptr, reinterpret_cast<ncclComm_t>(1), &tensor, &tensor, nullptr);
      EXPECT_EQ(ncclSuccess, ncclM2nGroupAbort());
    }
    (void)testing::internal::GetCapturedStdout();
    EXPECT_EQ(expected, direct) << "version " << version;
    EXPECT_EQ(expected, grouped) << "version " << version;
  }
}

struct TimeoutTestScope {
  ~TimeoutTestScope() {
    m2nTerminalResetForTest();
    reshardClearResourceQuarantine();
  }
};

/* Runs one expired wait under a call deadline, which makes M2N terminal. */
ncclResult_t expireOneWait(int timeoutMs, const char* waitingFor) {
  M2nCallDeadline deadline;
  deadline.start(timeoutMs, "test call");
  std::this_thread::sleep_for(std::chrono::milliseconds(timeoutMs + 5));
  return m2nCheckDeadline(waitingFor);
}

TEST(M2nTimeoutTest, DeadlineIsInertWithoutTimeout) {
  TimeoutTestScope scope;
  const unsigned long long before = m2nCallDeadlineCountForTest();
  {
    M2nCallDeadline deadline;
    deadline.start(0, "test call");
    EXPECT_FALSE(m2nIsDeadlineActive());
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_EQ(ncclSuccess, m2nCheckDeadline("the test wait"));
  }
  EXPECT_FALSE(m2nIsDeadlineActive());
  EXPECT_EQ(ncclSuccess, m2nCheckDeadline("the test wait"));
  EXPECT_EQ(before, m2nCallDeadlineCountForTest());
  EXPECT_EQ(ncclSuccess, m2nGetRuntimeStatus());
}

TEST(M2nTimeoutTest, InertDeadlineKeepsTheOuterOne) {
  TimeoutTestScope scope;
  M2nCallDeadline outer;
  outer.start(1, "outer call");
  {
    // A nested call without a timeout, such as a group entry on another handle.
    M2nCallDeadline inner;
    inner.start(0, "inner call");
    EXPECT_TRUE(m2nIsDeadlineActive());
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_EQ(ncclTimeout, m2nCheckDeadline("the test wait"));
  }
  EXPECT_NE(nullptr, strstr(ncclM2nGetLastError(), "outer call")) << ncclM2nGetLastError();
}

TEST(M2nTimeoutTest, NonblockingRequirementWarnsOncePerProcess) {
  TimeoutTestScope scope;
  m2nTerminalResetForTest();  // re-arms the once-per-process warning
  testing::internal::CaptureStdout();
  m2nWarnTimeoutNeedsNonblockingComm(0);
  EXPECT_EQ("", testing::internal::GetCapturedStdout());
  testing::internal::CaptureStdout();
  m2nWarnTimeoutNeedsNonblockingComm(100);
  const std::string first = testing::internal::GetCapturedStdout();
  if (reshardGetLogLevel() >= RESHARD_LOG_WARN) {
    EXPECT_NE(std::string::npos, first.find("ncclConfig_t.blocking = 0")) << first;
  }
  testing::internal::CaptureStdout();
  m2nWarnTimeoutNeedsNonblockingComm(100);
  EXPECT_EQ("", testing::internal::GetCapturedStdout());
}

TEST(M2nTimeoutTest, ExpiredWaitPublishesHangRecord) {
  TimeoutTestScope scope;
  {
    M2nCallDeadline deadline;
    deadline.start(20, "test call");
    deadline.setRank(3);
    EXPECT_TRUE(m2nIsDeadlineActive());
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_TRUE(m2nDeadlinePassed());
    testing::internal::CaptureStderr();
    EXPECT_EQ(ncclTimeout, m2nCheckDeadline("the test wait"));
    const std::string report = testing::internal::GetCapturedStderr();
    EXPECT_NE(std::string::npos, report.find("[Rank 3] NCCL M2N timeout: test call")) << report;
    // Only the first expiry reports.
    testing::internal::CaptureStderr();
    EXPECT_EQ(ncclTimeout, m2nCheckDeadline("the test wait"));
    EXPECT_EQ("", testing::internal::GetCapturedStderr());
  }
  EXPECT_TRUE(reshardResourcesNeedQuarantine());
  EXPECT_EQ(ncclTimeout, m2nGetRuntimeStatus());
  {
    // The timed-out call explains itself through the thread's last error.
    const char* detail = ncclM2nGetLastError();
    EXPECT_NE(nullptr, strstr(detail, "test call")) << detail;
    EXPECT_NE(nullptr, strstr(detail, "within its 20 ms timeout")) << detail;
    EXPECT_NE(nullptr, strstr(detail, "waiting for the test wait")) << detail;
  }
  // Any thread and any later wait sees the terminal status, deadline or not.
  EXPECT_EQ(ncclTimeout, m2nCheckDeadline("another wait"));
  ncclResult_t otherThread = ncclSuccess;
  std::thread([&otherThread] { otherThread = m2nCheckDeadline("another wait"); }).join();
  EXPECT_EQ(ncclTimeout, otherThread);
  ncclM2nHandle_t initHandle = nullptr;
  EXPECT_EQ(ncclTimeout, ncclM2nInit(&initHandle, nullptr));
  EXPECT_EQ(nullptr, initHandle);
  // A rejected call reports the timeout code; the record stays with the call that timed out.
  EXPECT_NE(nullptr, strstr(ncclM2nGetLastError(), ncclGetErrorString(ncclTimeout))) << ncclM2nGetLastError();
  m2nTerminalResetForTest();
  EXPECT_EQ(ncclSuccess, m2nGetRuntimeStatus());
}

TEST(M2nTimeoutTest, DeadlineBelongsToItsThreadAndScope) {
  TimeoutTestScope scope;
  M2nCallDeadline outer;
  outer.start(60000, "outer call");
  {
    M2nCallDeadline inner;
    inner.start(1, "inner call");
    // Another thread runs no call: the expired inner deadline is not its own.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ncclResult_t otherThread = ncclInternalError;
    std::thread([&otherThread] { otherThread = m2nCheckDeadline("the test wait"); }).join();
    EXPECT_EQ(ncclSuccess, otherThread);
  }
  // The outer deadline is restored and has not passed.
  EXPECT_TRUE(m2nIsDeadlineActive());
  EXPECT_EQ(ncclSuccess, m2nCheckDeadline("the test wait"));
  EXPECT_EQ(ncclSuccess, m2nGetRuntimeStatus());
}

TEST(M2nTimeoutTest, CommReadyWaitEndsAtTheDeadline) {
  constexpr int kTimeoutMs = 50;
  TimeoutTestScope scope;
  // A two-rank non-blocking communicator that only one rank joins stays in progress.
  ncclUniqueId id;
  ASSERT_EQ(ncclSuccess, ncclGetUniqueId(&id));
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 0;
  ncclComm_t pending = nullptr;
  ASSERT_EQ(ncclInProgress, ncclCommInitRankConfig(&pending, 2, id, 0, &config));
  {
    // Sample before the deadline starts, so the deadline can never expire before start + kTimeoutMs.
    const auto start = std::chrono::steady_clock::now();
    M2nCallDeadline deadline;
    deadline.start(kTimeoutMs, "test call");
    EXPECT_EQ(ncclTimeout, m2nWaitCommReady(pending));
    EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(kTimeoutMs));
  }
  EXPECT_EQ(ncclTimeout, m2nGetRuntimeStatus());
  EXPECT_NE(nullptr, strstr(ncclM2nGetLastError(), "communicator to become ready")) << ncclM2nGetLastError();
  EXPECT_EQ(ncclSuccess, ncclCommAbort(pending));
}

TEST(M2nTimeoutTest, AbandonedNcclOutputOutlivesTheCall) {
  if (gWorldSize < 1) {
    GTEST_SKIP() << "requires a communicator";
  }
  TimeoutTestScope scope;
  // Completed: the output is copied back.
  int out = 1;
  EXPECT_EQ(ncclSuccess, m2nNcclCallWithOutput(gComms[0], &out, [](int* slot) {
              *slot = 2;
              return ncclSuccess;
            }));
  EXPECT_EQ(2, out);

  // Abandoned at the deadline: the output stays untouched, and the slot NCCL
  // still holds stays valid for a late write.
  ncclUniqueId id;
  ASSERT_EQ(ncclSuccess, ncclGetUniqueId(&id));
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 0;
  ncclComm_t pending = nullptr;
  ASSERT_EQ(ncclInProgress, ncclCommInitRankConfig(&pending, 2, id, 0, &config));
  int* held = nullptr;
  {
    M2nCallDeadline deadline;
    deadline.start(20, "test call");
    EXPECT_EQ(ncclTimeout, m2nNcclCallWithOutput(pending, &out, [&held](int* slot) {
                held = slot;
                return ncclInProgress;
              }));
  }
  EXPECT_EQ(2, out);
  ASSERT_NE(nullptr, held);
  *held = 3;  // the late write NCCL could make
  EXPECT_EQ(2, out);
  EXPECT_EQ(ncclSuccess, ncclCommAbort(pending));
}

TEST(M2nTimeoutTest, ReadyCommIsNotAHang) {
  if (gWorldSize < 1) {
    GTEST_SKIP() << "requires a communicator";
  }
  TimeoutTestScope scope;
  {
    // A wait that is already done does not check the deadline, even a passed one.
    M2nCallDeadline deadline;
    deadline.start(1, "test call");
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_EQ(ncclSuccess, m2nWaitCommReady(gComms[0]));
  }
  EXPECT_EQ(ncclSuccess, m2nGetRuntimeStatus());
  // Once M2N is terminal, the wait reports it.
  EXPECT_EQ(ncclTimeout, expireOneWait(1, "the test wait"));
  EXPECT_EQ(ncclTimeout, m2nWaitCommReady(gComms[0]));
}

TEST(M2nTimeoutTest, PublicEntriesFailAfterTimeout) {
  if (gWorldSize < 2) {
    GTEST_SKIP() << "requires two local ranks";
  }
  FenceProbeResources probe;
  ASSERT_EQ(cudaSuccess, probe.create());
  TimeoutTestScope scope;
  ncclComm_t comm = gComms[0];
  ncclM2nHandle_t handle = gM2nHandles[0];

  ASSERT_EQ(ncclSuccess, ncclM2nGroupStart());
  ASSERT_EQ(ncclTimeout, expireOneWait(1, "the test wait"));

  EXPECT_EQ(ncclTimeout, ncclReshard(handle, comm, nullptr, nullptr, probe.stream));
  EXPECT_EQ(ncclTimeout, ncclM2nGroupEnd());
  EXPECT_EQ(ncclTimeout, ncclM2nGroupStart());
  EXPECT_EQ(ncclTimeout, ncclM2nGroupEnd());
  EXPECT_EQ(ncclTimeout, ncclReshard(handle, comm, nullptr, nullptr, probe.stream));
  EXPECT_EQ(ncclTimeout, ncclReshardWithWindow(handle, comm, nullptr, nullptr, nullptr, probe.stream));
  EXPECT_EQ(ncclTimeout, ncclReshard(gM2nHandles[1], gComms[1], nullptr, nullptr, probe.stream));
  ncclM2nHandle_t newHandle = nullptr;
  EXPECT_EQ(ncclTimeout, ncclM2nInit(&newHandle, nullptr));
  EXPECT_EQ(ncclTimeout, m2nWaitCommReady(comm));

  // Connector and persistent-request entries fail before they look at their
  // arguments; the destroy entries stay usable so teardown can run.
  ncclM2nConnector_t connector = reinterpret_cast<ncclM2nConnector_t>(1);
  EXPECT_EQ(ncclTimeout, ncclM2nGetConnectorFromComm(handle, comm, &connector));
  EXPECT_EQ(nullptr, connector);
  ncclM2nReshardRequest_t request = reinterpret_cast<ncclM2nReshardRequest_t>(1);
  EXPECT_EQ(ncclTimeout, ncclM2nReshardInit(nullptr, nullptr, static_cast<ncclM2nRole_t>(0), &request));
  EXPECT_EQ(nullptr, request);
  EXPECT_EQ(ncclTimeout, ncclM2nConnectorSync(nullptr));
  EXPECT_EQ(ncclTimeout, ncclM2nReshardStart(nullptr, probe.stream));
  EXPECT_EQ(ncclTimeout, ncclM2nReshardWait(nullptr));
  EXPECT_NE(ncclTimeout, ncclM2nReshardDestroy(nullptr));
  EXPECT_NE(ncclTimeout, ncclM2nConnectorDestroy(nullptr));
}

TEST(M2nTimeoutTest, PublicEntriesFailWhileApiLockIsHeld) {
  FenceProbeResources probe;
  ASSERT_EQ(cudaSuccess, probe.create());
  TimeoutTestScope scope;
  ncclComm_t comm = gComms[0];
  ncclM2nHandle_t handle = gM2nHandles[0];

  /* A stuck call holds the API lock; a wait on another thread has no deadline. */
  std::unique_lock<std::mutex> held(getM2nApiMutex());
  std::atomic<bool> waiting{false};
  std::atomic<bool> stopWaiter{false};
  std::atomic<int> waitResult{-1};
  std::thread waiter([&] {
    waiting.store(true);
    ncclResult_t r = ncclSuccess;
    while (!stopWaiter.load() && (r = m2nCheckDeadline("the other wait")) == ncclSuccess) std::this_thread::yield();
    waitResult.store(static_cast<int>(r));
  });
  while (!waiting.load()) std::this_thread::yield();
  if (expireOneWait(1, "the test wait") != ncclTimeout) {
    stopWaiter.store(true);
    waiter.join();
    FAIL() << "the expired wait did not make M2N terminal";
  }

  /* Every lock-taking entry must fail at its first check, not wait for the lock. */
  std::atomic<bool> done{false};
  std::vector<ncclResult_t> results;
  std::thread caller([&] {
    ncclM2nHandle_t newHandle = nullptr;
    results.push_back(ncclM2nInit(&newHandle, nullptr));
    results.push_back(ncclM2nGroupStart());
    results.push_back(ncclM2nGroupEnd());
    results.push_back(ncclReshard(handle, comm, nullptr, nullptr, probe.stream));
    results.push_back(ncclReshardWithWindow(handle, comm, nullptr, nullptr, nullptr, probe.stream));
    // The connector and persistent request entries check before the lock too.
    ncclM2nConnector_t connector = nullptr;
    results.push_back(ncclM2nGetConnectorFromComm(handle, comm, &connector));
    ncclM2nReshardRequest_t request = nullptr;
    results.push_back(ncclM2nReshardInit(nullptr, nullptr, NCCL_M2N_ROLE_SOURCE, &request));
    results.push_back(ncclM2nConnectorSync(nullptr));
    results.push_back(ncclM2nReshardStart(nullptr, probe.stream));
    results.push_back(ncclM2nReshardWait(nullptr));
    done.store(true);
  });
  const auto start = std::chrono::steady_clock::now();
  while ((!done.load() || waitResult.load() < 0) &&
         std::chrono::steady_clock::now() - start < std::chrono::seconds(10)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const bool finishedWhileHeld = done.load();
  const bool waiterEnded = waitResult.load() >= 0;
  stopWaiter.store(true);
  held.unlock();
  caller.join();
  waiter.join();
  EXPECT_TRUE(finishedWhileHeld) << "a public entry waited for the held API lock";
  EXPECT_TRUE(waiterEnded) << "a wait on another thread did not end once M2N was terminal";
  for (size_t i = 0; i < results.size(); i++) {
    EXPECT_EQ(ncclTimeout, results[i]) << "entry " << i;
  }
  EXPECT_EQ(static_cast<int>(ncclTimeout), waitResult.load());
}

TEST(M2nTimeoutTest, QueuedCallChecksAfterTakingTheLock) {
  FenceProbeResources probe;
  ASSERT_EQ(cudaSuccess, probe.create());
  TimeoutTestScope scope;
  ncclComm_t comm = gComms[0];
  ncclM2nHandle_t handle = gM2nHandles[0];

  /* The caller passes the check before the lock while M2N is healthy, then
   * queues on the held lock; the timeout comes while it waits. */
  std::unique_lock<std::mutex> held(getM2nApiMutex());
  std::atomic<int> result{-1};
  std::thread caller([&] {
    // NULL descriptors: an entry that validates before its check returns ncclInvalidArgument.
    result.store(static_cast<int>(ncclReshard(handle, comm, nullptr, nullptr, probe.stream)));
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));  // let it reach the lock
  const ncclResult_t expired = expireOneWait(1, "the test wait");
  held.unlock();
  caller.join();
  ASSERT_EQ(ncclTimeout, expired);
  EXPECT_EQ(static_cast<int>(ncclTimeout), result.load());
}

#endif  /* NCCL_M2N_TESTING */

TEST_P(BasicApiLocalTest, Reshard) {
  const LocalParam& param = GetParam();
  SCOPED_TRACE(param.tc.name);

  LocalCaseResult res = runLocalCase(param.tc, param.api);
  if (res.status == CASE_SKIP) {
    GTEST_SKIP() << res.reason;
    return;
  }

  EXPECT_EQ(CASE_PASS, res.status) << res.reason;
}

INSTANTIATE_TEST_SUITE_P(Matrix, BasicApiLocalTest, ::testing::ValuesIn(selectedLocalParams()), gtestCaseName);

static int initLocalRuntime() {
  TEST_CUDACHECK(cudaGetDeviceCount(&gNumDevices));
  if (gNumDevices <= 0) {
    fprintf(stderr, "No CUDA devices visible.\n");
    return 2;
  }

  gWorldSize = gCli.requestedRanks > 0 ? gCli.requestedRanks : gNumDevices;
  if (gWorldSize > gNumDevices) {
    fprintf(stderr,
            "Requested %d ranks but only %d CUDA device(s) visible -- "
            "clamping.\n",
            gWorldSize, gNumDevices);
    gWorldSize = gNumDevices;
  }

  gResolvedCopyAlgorithm = basicApiConfigureReshardEnv(gCli, basicApiRequestedAlgorithmEnv(gCli, true));

  std::vector<int> devlist(gWorldSize);
  gComms.assign(gWorldSize, nullptr);
  gM2nHandles.assign(gWorldSize, nullptr);
  for (int i = 0; i < gWorldSize; ++i) devlist[i] = i;

  TEST_NCCLCHECK(ncclCommInitAll(gComms.data(), gWorldSize, devlist.data()));
  testWaitComms(gComms);
  for (int i = 0; i < gWorldSize; ++i) {
    TEST_NCCLCHECK(ncclM2nInit(&gM2nHandles[i], NULL));
  }

  std::vector<TestCase> cases = basicApiSelectCases(gCases, gCli);
  gBufferBytes = computeMaxBufferBytes(cases, gWorldSize);

  std::vector<LocalParam> localParams = selectedLocalParams();
  basicApiPrintRuntimeSummary("basic_api_test_local (gtest, no MPI)", gWorldSize, gNumDevices, gCli,
                              gResolvedCopyAlgorithm, gBufferBytes, "num_tests", localParams.size(), true);
  return 0;
}

static void shutdownLocalRuntime() {
  for (ncclM2nHandle_t m2nHandle : gM2nHandles) {
    if (m2nHandle != nullptr) {
      TEST_NCCLCHECK(ncclM2nFinalize(m2nHandle));
    }
  }
  gM2nHandles.clear();
  testWaitComms(gComms);
  for (ncclComm_t comm : gComms) {
    TEST_NCCLCHECK(ncclCommDestroy(comm));
  }
  gComms.clear();
}

} // namespace

int main(int argc, char** argv) {
  gCli = basicApiParseCli(argc, argv, "%s [options] [--gtest_* flags]", true, false);
  gCases = buildAllTestCases();

  if (gCli.listOnly) {
    basicApiPrintCaseList(gCases, gCli, true);
    return 0;
  }

  ::testing::InitGoogleTest(&argc, argv);
  if (::testing::GTEST_FLAG(list_tests)) return RUN_ALL_TESTS();

  int initRc = initLocalRuntime();
  if (initRc != 0) return initRc;

  int rc = RUN_ALL_TESTS();
  shutdownLocalRuntime();
  return rc;
}
