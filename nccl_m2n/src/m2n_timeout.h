/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

#ifndef NCCL_M2N_TIMEOUT_H_
#define NCCL_M2N_TIMEOUT_H_

#include <chrono>

#include "m2n_checks.h"
#include "nccl_m2n.h"

inline int gM2nTimeoutMs = 0;
void applyM2nTimeoutEnv();
inline int m2nResolveTimeoutMs(const ncclM2nConfig_t& config) {
  return config.timeoutMs == NCCL_M2N_CONFIG_UNDEF_INT ? gM2nTimeoutMs : config.timeoutMs;
}
/* Logs once per process, at the first handle with a timeout, that the timeout
 * needs non-blocking communicators. NCCL does not report a communicator's
 * blocking mode, so M2N cannot check it per call. */
void m2nWarnTimeoutNeedsNonblockingComm(int timeoutMs);

/* ======================================================================
 * m2n_timeout.cc: call deadline and process health
 *
 * A public entry that can wait on the host starts an M2nCallDeadline at
 * admission, after the handle resolves. The deadline belongs to the calling
 * thread. Every host wait inside the call polls and calls m2nCheckDeadline
 * while it is not done. Once the deadline passes, that check makes M2N terminal
 * for the process: it sets the resource quarantine, publishes one error record,
 * reports it on stderr, and returns ncclTimeout. Every later entry fails with
 * that error (m2nGetRuntimeStatus).
 *
 * The check runs only in a wait that has not finished. A call that is slow but
 * never waits is not declared hung, and work that the call enqueued is not
 * watched after the call returns: a later wait on that work reports it.
 * There is no thread and no device-side state.
 * ====================================================================*/

/* RAII deadline of the public call on this thread. Inert until start(); a
 * timeout <= 0 leaves it inert, and an inert deadline leaves an outer one in
 * force. A started deadline is this thread's until it goes out of scope, which
 * restores the outer one. */
class M2nCallDeadline {
 public:
  M2nCallDeadline();
  ~M2nCallDeadline();
  M2nCallDeadline(const M2nCallDeadline&) = delete;
  M2nCallDeadline& operator=(const M2nCallDeadline&) = delete;

  /* `what` names the call in the record, for example "reshard call". It must
   * be a string literal: the record reads it only if the call times out. */
  void start(int timeoutMs, const char* what);
  void setRank(int rank) { rank_ = rank; }
  bool active() const { return timeoutMs_ > 0; }

 private:
  friend ncclResult_t m2nCheckDeadline(const char* waitingFor);
  friend bool m2nDeadlinePassed();
  M2nCallDeadline* outer_;
  bool linked_ = false;  // pushed as this thread's deadline by start()
  std::chrono::steady_clock::time_point startedAt_;
  std::chrono::steady_clock::time_point expiresAt_;
  int timeoutMs_ = 0;
  int rank_ = -1;
  unsigned long long seq_ = 0;
  const char* what_ = "";
};

/* m2nCheckDeadline and m2nIsDeadlineActive are declared in m2n_checks.h, where the
 * host waits use them. */

/* Names the rank in the timeout record of this thread's current deadline, for
 * code that runs under a deadline started by its caller. No-op without one. */
void m2nSetDeadlineRank(int rank);

#ifdef NCCL_M2N_TESTING
/* Deadlines started with a timeout on the calling thread. */
unsigned long long m2nCallDeadlineCountForTest();
void m2nTerminalResetForTest();
#endif

#endif /* NCCL_M2N_TIMEOUT_H_ */
