/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

#include <poll.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>

#include "m2n_checks.h"
#include "m2n_log.h"
#include "reshard_internal.h"
#include "m2n_timeout.h"

namespace {

constexpr int kNoTerminal = 0, kWritingTerminal = 1, kTerminalPublished = 2;
/* The first timeout of the process; every later one keeps it. kWritingTerminal
 * is set before the quarantine, so a status check never sees a quarantine
 * without the terminal status. The message is plain data: no allocation, no
 * lock, nothing that can fail. */
std::atomic<int> gTerminalState{kNoTerminal};
char gTerminalMessage[384];

std::atomic<unsigned long long> gCallSeq{0};

std::atomic<bool> gNonblockingRequirementWarned{false};

thread_local M2nCallDeadline* tCurrentDeadline = nullptr;
#ifdef NCCL_M2N_TESTING
/* Per thread: local test ranks run on threads of one process. */
thread_local unsigned long long tDeadlinesStartedForTest = 0;
#endif

} // namespace

M2nCallDeadline::M2nCallDeadline() : outer_(nullptr) {}

M2nCallDeadline::~M2nCallDeadline() {
  if (linked_) tCurrentDeadline = outer_;
}

void M2nCallDeadline::start(int timeoutMs, const char* what) {
  /* Only a started deadline becomes this thread's deadline: an inert one (no
   * timeout) must not hide an outer one, for example a group's. */
  if (timeoutMs <= 0 || linked_) {
    return;
  }
  outer_ = tCurrentDeadline;
  tCurrentDeadline = this;
  linked_ = true;
  seq_ = gCallSeq.fetch_add(1, std::memory_order_relaxed) + 1;
#ifdef NCCL_M2N_TESTING
  tDeadlinesStartedForTest++;
#endif
  what_ = what;
  timeoutMs_ = timeoutMs;
  startedAt_ = std::chrono::steady_clock::now();
  expiresAt_ = startedAt_ + std::chrono::milliseconds(timeoutMs);
}

bool m2nIsDeadlineActive() {
  return tCurrentDeadline != nullptr && tCurrentDeadline->active();
}

void m2nSetDeadlineRank(int rank) {
  if (tCurrentDeadline != nullptr) tCurrentDeadline->setRank(rank);
}

bool m2nDeadlinePassed() {
  const M2nCallDeadline* d = tCurrentDeadline;
  return d != nullptr && d->timeoutMs_ > 0 && std::chrono::steady_clock::now() >= d->expiresAt_;
}

void m2nWarnTimeoutNeedsNonblockingComm(int timeoutMs) {
  if (timeoutMs <= 0 || gNonblockingRequirementWarned.exchange(true, std::memory_order_relaxed)) {
    return;
  }
  RESHARD_WARN(-1, "NCCL M2N call timeout is %d ms. It bounds only calls on communicators created with "
                   "ncclConfig_t.blocking = 0: on a blocking communicator a call stuck in an NCCL host call "
                   "does not return.",
               timeoutMs);
}

ncclResult_t m2nGetRuntimeStatus() {
  return gTerminalState.load(std::memory_order_acquire) == kNoTerminal ? ncclSuccess : ncclTimeout;
}

ncclResult_t m2nCheckDeadline(const char* waitingFor) {
  const ncclResult_t status = m2nGetRuntimeStatus();
  if (status != ncclSuccess) {
    return status;
  }
  const M2nCallDeadline* d = tCurrentDeadline;
  if (d == nullptr || d->timeoutMs_ <= 0) {
    return ncclSuccess;
  }
  const auto now = std::chrono::steady_clock::now();
  if (now < d->expiresAt_) {
    return ncclSuccess;
  }
  const long long elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - d->startedAt_).count();
  /* Publish the detail first. No RESHARD_WARN: it takes the stdout lock,
   * which a stuck thread may hold. */
  char detail[M2N_LAST_ERROR_BYTES];
  (void)snprintf(detail, sizeof(detail), "NCCL M2N: %s %llu did not complete within its %d ms timeout (waiting for %s)",
                 d->what_, d->seq_, d->timeoutMs_, waitingFor);
  m2nSetLastError(detail);
  /* Once the state leaves kNoTerminal, reshardResourcesNeedQuarantine() is true
   * and teardown skips the waits that would hang. */
  int none = kNoTerminal;
  if (gTerminalState.compare_exchange_strong(none, kWritingTerminal, std::memory_order_acq_rel)) {
    const char* algo = reshardCopyAlgorithmName(reshardGetCopyAlgorithm());
    const int n = snprintf(gTerminalMessage, sizeof(gTerminalMessage),
                           "%s %llu (%s) did not complete within %d ms (elapsed %lld ms, waiting for %s)", d->what_,
                           d->seq_, algo, d->timeoutMs_, elapsedMs, waitingFor);
    /* ncclGetLastError only returns NCCL's process-wide last-warning buffer: no lock, no CUDA
     * call. Another thread may be rewriting it, so read at most 160 bytes. */
    const char* ncclLast = ncclGetLastError(nullptr);
    if (ncclLast != nullptr && ncclLast[0] != '\0' && n > 0 && static_cast<size_t>(n) < sizeof(gTerminalMessage)) {
      (void)snprintf(gTerminalMessage + n, sizeof(gTerminalMessage) - n, "; last NCCL warning: %.160s", ncclLast);
    }
    gTerminalState.store(kTerminalPublished, std::memory_order_release);
    /* dprintf writes straight to fd 2, regardless of the log level: a timeout must not stay
     * silent, and it must not wait on a stdio lock another stuck thread holds. Best effort:
     * write only if fd 2 can take the line now. A pipe that polls writable has room for
     * PIPE_BUF bytes, more than this line, so a full pipe never blocks the call, and a pipe
     * with no reader (POLLERR) is skipped instead of raising SIGPIPE. The record stays in
     * ncclM2nGetLastError either way. */
    struct pollfd out = {STDERR_FILENO, POLLOUT, 0};
    if (poll(&out, 1, 0) == 1 && (out.revents & POLLOUT) != 0 &&
        (out.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0) {
      (void)dprintf(STDERR_FILENO,
                    "[RESHARD][ERROR][Rank %d] NCCL M2N timeout: %s. The stalled peers cannot be named from the "
                    "host. Later M2N calls return ncclTimeout. Stop submitting work and restart the process.\n",
                    d->rank_, gTerminalMessage);
    }
  }
  return ncclTimeout;
}

#ifdef NCCL_M2N_TESTING
unsigned long long m2nCallDeadlineCountForTest() {
  return tDeadlinesStartedForTest;
}

void m2nTerminalResetForTest() {
  gTerminalState.store(kNoTerminal, std::memory_order_release);
  gNonblockingRequirementWarned.store(false, std::memory_order_relaxed);
}
#endif
