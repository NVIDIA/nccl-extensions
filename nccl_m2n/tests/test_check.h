/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#ifndef NCCL_M2N_TEST_CHECK_H_
#define NCCL_M2N_TEST_CHECK_H_

// Checks for the standalone test programs. A failed check ends the process.
// An MPI program must include <mpi.h> before this header, so that a failure also aborts the job.

#include "nccl_m2n.h"
#include <cstdio>
#include <cstdlib>
#include <thread>

// The rank that a failure message prints. Thread-local, because the local tests run one thread per rank.
inline thread_local int testRank = -1;

[[noreturn]] inline void testFail(const char* check, const char* file, int line, const char* result = "none") {
  std::fprintf(stderr,
               "TEST_FAIL %s:%d rank=%d check=%s result=%s m2n=%s\n",
               file,
               line,
               testRank,
               check,
               result,
               ncclM2nGetLastError());
#ifdef MPI_VERSION
  MPI_Abort(MPI_COMM_WORLD, 1);
#endif
  std::abort();
}

// Waits until the last call on a non-blocking communicator completes and returns its result.
inline ncclResult_t commWaitReady(ncclComm_t comm) {
  while (true) {
    ncclResult_t state = ncclSuccess;
    const ncclResult_t query = ncclCommGetAsyncError(comm, &state);
    if (query != ncclSuccess) {
      return query;
    }
    if (state != ncclInProgress) {
      return state;
    }
    std::this_thread::yield();
  }
}

#define TEST_FAIL(what) testFail(what, __FILE__, __LINE__)

#define REQUIRE(condition) \
  do { \
    if (!(condition)) { \
      TEST_FAIL(#condition); \
    } \
  } while (0)

#define CUDA_CHECK(call) REQUIRE((call) == cudaSuccess)
#define MPI_CHECK(call) REQUIRE((call) == MPI_SUCCESS)

// The call was accepted. On a non-blocking communicator it can still be in progress.
#define NCCL_CHECK(call) \
  do { \
    const ncclResult_t testResult = (call); \
    if (testResult != ncclSuccess && testResult != ncclInProgress) { \
      testFail(#call, __FILE__, __LINE__, ncclGetErrorString(testResult)); \
    } \
  } while (0)

// The call was accepted and has completed on comm. comm is read after the call, so the call can create it.
#define NCCL_CHECK_READY(comm, call) \
  do { \
    NCCL_CHECK(call); \
    const ncclResult_t testState = commWaitReady(comm); \
    if (testState != ncclSuccess) { \
      testFail(#call, __FILE__, __LINE__, ncclGetErrorString(testState)); \
    } \
  } while (0)

#endif  // NCCL_M2N_TEST_CHECK_H_
