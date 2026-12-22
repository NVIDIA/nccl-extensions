/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

#ifndef NCCL_M2N_CHECKS_H_
#define NCCL_M2N_CHECKS_H_

#include <sched.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "cuda_runtime.h"
#include "m2n_log.h"
#include "nccl_m2n.h"

void m2nClearLastError();
void m2nSetLastError(const char* message);
/* ncclSuccess while the runtime is healthy, else the terminal error code. No side effects. */
ncclResult_t m2nGetRuntimeStatus();
/* For a host wait that is not done yet (m2n_timeout.cc). Returns the terminal
 * status once M2N is terminal, else ncclTimeout if this thread's call deadline
 * has passed (and makes M2N terminal), else ncclSuccess. `waitingFor` names the
 * wait in the record. Host-only: no lock, no CUDA call. */
ncclResult_t m2nCheckDeadline(const char* waitingFor);
/* True while this thread runs a call with a timeout. */
bool m2nIsDeadlineActive();
/* True if this thread's call deadline has passed. No side effect: only
 * m2nCheckDeadline reports the timeout. */
bool m2nDeadlinePassed();

// API generation 3 adds descriptors without changing the legacy layouts.
inline bool m2nSupportsLegacyDescriptorVersion(unsigned int version) {
  return version == 2u || version == NCCL_M2N_API_VERSION;
}

/* Called after observing ncclInProgress from NCCL. Silent in a timed call: its
 * printf could block a wait that must stay bounded, and a timed call needs the
 * non-blocking communicator anyway. */
inline void m2nWarnNonblockingComm() {
  static std::atomic<bool> warned{false};
  if (warned.load(std::memory_order_relaxed) || reshardGetLogLevel() < RESHARD_LOG_WARN || m2nIsDeadlineActive()) {
    return;
  }
  if (warned.exchange(true, std::memory_order_relaxed)) return;
  RESHARD_WARN(-1, "NCCL non-blocking operations may add host submission overhead for M2N. "
                   "Consider a blocking communicator if your application permits it.");
}

// Keep this large enough for actionable details after ncclM2nGroupEnd adds its indexed prefix.
// Grouped errors may truncate the underlying detail to fit.
constexpr size_t M2N_LAST_ERROR_BYTES = 640;

static inline bool m2nSameMesh(const ncclMesh_t& a, const ncclMesh_t& b) {
  if (a.startRank != b.startRank || a.ndims != b.ndims || a.dims == nullptr || b.dims == nullptr) {
    return false;
  }
  for (int d = 0; d < a.ndims; d++) {
    if (a.dims[d] != b.dims[d]) {
      return false;
    }
  }
  return true;
}

static inline bool m2nSameTensorTopology(const ncclDistTensor_t& a, const ncclDistTensor_t& b) {
  if (a.mesh == nullptr || b.mesh == nullptr || a.placements == nullptr || b.placements == nullptr ||
      !m2nSameMesh(*a.mesh, *b.mesh)) {
    return false;
  }
  for (int d = 0; d < a.mesh->ndims; d++) {
    if (a.placements[d] != b.placements[d]) {
      return false;
    }
  }
  return true;
}

#define NCCL_M2N_CONCAT_INNER(a, b) a##b
#define NCCL_M2N_CONCAT(a, b) NCCL_M2N_CONCAT_INNER(a, b)
#define NCCL_M2N_UNIQUE(name) NCCL_M2N_CONCAT(name, __COUNTER__)

#define NCCL_M2N_SET_ERROR_IMPL(detailVar, ...)            \
  do {                                                     \
    char detailVar[M2N_LAST_ERROR_BYTES];                  \
    (void)snprintf(detailVar, sizeof(detailVar), __VA_ARGS__); \
    m2nSetLastError(detailVar);                            \
  } while (0)

#define NCCL_M2N_SET_ERROR(...) NCCL_M2N_SET_ERROR_IMPL(NCCL_M2N_UNIQUE(m2nErrorDetail_), __VA_ARGS__)

#define NCCL_M2N_FAIL(result, rank, ...)           \
  do {                                             \
    NCCL_M2N_SET_ERROR(__VA_ARGS__);               \
    RESHARD_WARN((rank), "%s", ncclM2nGetLastError()); \
    return result;                                 \
  } while (0)

/*
 * Library-safe macros: return an error code instead of calling exit().
 * Treat ncclInProgress as non-terminal; callers must establish readiness
 * before consuming asynchronous outputs. Use these in functions that return
 * ncclResult_t.
 */
#define NCCL_M2N_CHECK_IMPL(cmd, resultVar)                                                         \
  do {                                                                                              \
    ncclResult_t resultVar = (cmd);                                                                 \
    if ((resultVar) != ncclSuccess && (resultVar) != ncclInProgress) {                            \
      if (ncclM2nGetLastError()[0] == '\0') {                                                      \
        NCCL_M2N_SET_ERROR("NCCL operation %s failed: %s", #cmd, ncclGetErrorString(resultVar));  \
        RESHARD_WARN(-1, "%s", ncclM2nGetLastError());                                            \
      }                                                                                             \
      return resultVar;                                                                             \
    }                                                                                               \
  } while (0)

#define NCCL_M2N_CHECK(cmd) NCCL_M2N_CHECK_IMPL(cmd, NCCL_M2N_UNIQUE(m2nCheckResult_))

#define NCCL_M2N_CUDACHECK_IMPL(cmd, errorVar)                                                      \
  do {                                                                                             \
    cudaError_t errorVar = (cmd);                                                                  \
    if ((errorVar) != cudaSuccess) {                                                               \
      NCCL_M2N_SET_ERROR("CUDA operation %s failed: %s", #cmd, cudaGetErrorString(errorVar));     \
      RESHARD_WARN(-1, "%s", ncclM2nGetLastError());                                             \
      (void)cudaGetLastError();                                                                    \
      return ncclUnhandledCudaError;                                                               \
    }                                                                                              \
  } while (0)

#define NCCL_M2N_CUDACHECK(cmd) NCCL_M2N_CUDACHECK_IMPL(cmd, NCCL_M2N_UNIQUE(m2nCudaError_))

#define NCCL_M2N_CHECK_ARG(cond, rank, ...) \
  do {                                          \
    if (!(cond)) {                              \
      NCCL_M2N_FAIL(ncclInvalidArgument, (rank), __VA_ARGS__); \
    }                                           \
  } while (0)

/*
 * Warn-and-continue variants: log the error code/message but do NOT
 * return.  Use in teardown paths where we must keep iterating to free
 * other resources.
 */
#define NCCL_M2N_CHECK_WARN_IMPL(cmd, resultVar)                                                     \
  do {                                                                                              \
    ncclResult_t resultVar = (cmd);                                                                 \
    if ((resultVar) != ncclSuccess) {                                                               \
      RESHARD_WARN(-1, "NCCL operation %s failed: %s (continuing)", #cmd, ncclGetErrorString(resultVar)); \
    }                                                                                               \
  } while (0)

#define NCCL_M2N_CHECK_WARN(cmd) NCCL_M2N_CHECK_WARN_IMPL(cmd, NCCL_M2N_UNIQUE(m2nCheckWarnResult_))

#define NCCL_M2N_CUDACHECK_WARN_IMPL(cmd, errorVar)                                                    \
  do {                                                                                                \
    cudaError_t errorVar = (cmd);                                                                     \
    if ((errorVar) != cudaSuccess) {                                                                  \
      RESHARD_WARN(-1, "CUDA operation %s failed: %s (continuing)", #cmd, cudaGetErrorString(errorVar)); \
    }                                                                                                 \
  } while (0)

#define NCCL_M2N_CUDACHECK_WARN(cmd) \
  NCCL_M2N_CUDACHECK_WARN_IMPL(cmd, NCCL_M2N_UNIQUE(m2nCudaWarnError_))

/* A non-blocking communicator can publish operation outputs after returning.
 * Callers unlock the M2N API gate before waiting. The wait ends with
 * ncclTimeout once the call's deadline passes. The caller's M2nApiUnlock then
 * takes the API lock back before the call returns: the unwinding code relies on
 * it. That re-take is bounded only when the call holding the lock is bounded
 * too, that is, when every handle in the process uses a timeout. */
inline ncclResult_t m2nWaitCommReady(ncclComm_t comm) {
  ncclResult_t state = ncclSuccess;
  do {
    if (state == ncclInProgress) {
      m2nWarnNonblockingComm();
      sched_yield();
    }
    /* Read the deadline and the runtime state before the query: the wait ends
     * at its deadline, or once M2N is terminal (any thread), only if a query
     * made after that still finds it in progress, so work that finished while
     * this thread was descheduled never counts as a timeout. */
    const bool expired = m2nGetRuntimeStatus() != ncclSuccess || m2nDeadlinePassed();
    const ncclResult_t queryResult = ncclCommGetAsyncError(comm, &state);
    if (queryResult != ncclSuccess) return queryResult;
    if (state == ncclInProgress && expired) {
      NCCL_M2N_CHECK(m2nCheckDeadline("the communicator to become ready"));
    }
  } while (state == ncclInProgress);
  if (state != ncclSuccess) return state;
  return m2nGetRuntimeStatus();
}

/* Runs an NCCL host call that publishes *out from NCCL's background job
 * (ncclCommSplit, ncclDevCommCreate, ncclCommWindowRegister on a non-blocking
 * communicator), then waits for `comm` to be ready. NCCL keeps the output
 * pointer until its job ends, which can be after the wait gave up at the call
 * deadline. So the call writes into heap storage: copied to *out and freed
 * when the wait succeeds, leaked on purpose when it fails (a timeout, or a
 * query or communicator error that leaves the job's state unknown).
 * Callers unlock the M2N API gate around it. */
template <typename T, typename Call>
inline ncclResult_t m2nNcclCallWithOutput(ncclComm_t comm, T* out, Call call) {
  T* slot = new (std::nothrow) T(*out);
  if (slot == nullptr) {
    NCCL_M2N_FAIL(ncclSystemError, -1, "Failed to allocate the output of an NCCL host call");
  }
  ncclResult_t result = call(slot);
  if (result == ncclSuccess || result == ncclInProgress) {
    result = m2nWaitCommReady(comm);
    if (result != ncclSuccess) {
      return result;  // Leak the slot: NCCL may still write it.
    }
  }
  *out = *slot;
  delete slot;
  return result;
}

#endif /* NCCL_M2N_CHECKS_H_ */
