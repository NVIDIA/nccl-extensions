/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

// CFT (Counted Fabric Transport) for the LL kernels: NCCL's device CFT API,
// the two things the LL protocol adds to it, and local TMA helpers.
//
// The fabric operations are NCCL's (nccl_device/cft.h, through nccl_device.h).
// ncclCft<Coop> issues put, putCounted, submit and flushSmem; ncclMemFence
// orders the memory proxies; ncclCftSmem is the tracking barrier. The kernels
// use NCCL's types and ncclMemFence by name. Defined here:
//   - Cft<Coop>: an ncclCft<Coop> that the owning thread constructs with
//     init(), plus pendingTxCount and a flush bounded by a timeout. NCCL's
//     flush waits without a bound.
//   - waitCounted(): the counter wait for receivers, which own no ncclCft
//     (NCCL's waitCounted is a member of it).
//   - TMA staging and bulk-store helpers. Fabric puts need a shared-memory
//     source, and self-rank sends bypass the fabric.
//
// Fabric and TMA-load waits return a timeout status that callers must treat
// as fatal (see ll_ep_cft.cuh). Local TMA-store waits have no bounded form.
// Fabric PTX requires Blackwell and CUDA 13.3, and the counted puts require
// NCCL 2.32 or newer headers; call sites must use the
// NCCL_EP_CFT_DEVICE_SUPPORTED gate.

#pragma once

#include <cstdint>
#include <new>              // placement new (Cft::init)
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda/atomic>      // cuda::memory_order
#include "nccl_device.h"    // ncclCft, ncclCftSmem, ncclCftLeId, ncclMemFence, ncclCoopThread

// Gate for the LL CFT kernels. It has two parts:
//  - Blackwell (sm_100+) and CUDA 13.3+, for the fabric PTX. This part repeats
//    the condition of NCCL_CFT_ENABLE (nccl_device/impl/cft__funcs.h), which
//    NCCL undefines at the end of its header: on every other target NCCL's
//    fabric operations compile to an assertion. Keep the two identical.
//  - NCCL headers that declare counted CFT windows (NCCL_WIN_CFT_COUNTED in
//    nccl.h, which nccl_device.h includes; NCCL 2.32 or newer). The same
//    headers add ncclCft::putCounted, which the kernels need. With NCCL 2.31.x
//    headers the kernels compile out as on a target without fabric PTX, in
//    ahead-of-time and JIT compiles alike.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && (CUDART_VERSION >= 13030) && \
    defined(NCCL_WIN_CFT_COUNTED)
#define NCCL_EP_CFT_DEVICE_SUPPORTED 1
#else
#define NCCL_EP_CFT_DEVICE_SUPPORTED 0
#endif

#if NCCL_EP_CFT_DEVICE_SUPPORTED
// NCCL declares this helper only where its own gate is on. Naming it makes a
// disagreement between the two gates a compile error: otherwise NCCL's fabric
// operations would compile to assertions and a CFT kernel would issue no puts.
static_assert(sizeof(static_cast<uint32_t (*)(ncclCftSmem&)>(&nccl::cft::internal::smemAddr)) != 0,
              "NCCL_EP_CFT_DEVICE_SUPPORTED is set where NCCL's device CFT API is compiled out");
#endif

namespace nccl_ep {
namespace cft {

// Wait budgets use the caller's clock64() timeout, derived from the group's
// timeout_ns or NCCL_EP_TIMEOUT_MS. Nonzero compile-time overrides support
// timeout testing; zero selects the caller's budget.
#ifndef NCCL_EP_CFT_PUT_WAIT_CYCLES
#define NCCL_EP_CFT_PUT_WAIT_CYCLES 0ull   /* 0 = use the caller's timeoutCycles */
#endif
#ifndef NCCL_EP_CFT_TMA_WAIT_CYCLES
#define NCCL_EP_CFT_TMA_WAIT_CYCLES 0ull   /* 0 = use the caller's timeoutCycles */
#endif
__device__ __forceinline__ unsigned long long cft_put_wait_cycles(unsigned long long callerCycles) {
    return (NCCL_EP_CFT_PUT_WAIT_CYCLES != 0ull) ? (unsigned long long)NCCL_EP_CFT_PUT_WAIT_CYCLES : callerCycles;
}
__device__ __forceinline__ unsigned long long cft_tma_wait_cycles(unsigned long long callerCycles) {
    return (NCCL_EP_CFT_TMA_WAIT_CYCLES != 0ull) ? (unsigned long long)NCCL_EP_CFT_TMA_WAIT_CYCLES : callerCycles;
}

// A zero caller budget still bounds failed polls; it does not mean unlimited.
// ncclEpCreateGroup clamps positive timeouts to at least one GPU clock cycle.

// Generic->shared 32-bit address.
__device__ __forceinline__ unsigned cft_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

#if NCCL_EP_CFT_DEVICE_SUPPORTED

namespace internal {

// Wait for an mbarrier phase, returning 1 on completion or 0 on timeout.
// The timeout starts after the first unsuccessful poll. Fabric tracking uses
// the conditional phase; TMA uses the plain form.
// TODO: reconcile conditional-phase waiting with NCCL's primary-phase wait
// and fabric report handling (see the LL CFT design document).
template <bool kConditional>
__device__ __forceinline__ unsigned tryWaitParityBounded(unsigned mb, unsigned par, unsigned long long budget) {
    long long start = 0;
    bool started = false;
    int done = 0;
    for (;;) {
        if constexpr (kConditional) {
            asm volatile(
                "{ .reg .pred p; mbarrier.try_wait.parity.phase_type::conditional.shared::cta.b64 p, [%1], %2; "
                "selp.u32 %0, 1, 0, p; }"
                : "=r"(done)
                : "r"(mb), "r"(par)
                : "memory");
        } else {
            asm volatile(
                "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                : "=r"(done)
                : "r"(mb), "r"(par)
                : "memory");
        }
        if (done) break;
        if (!started) { start = clock64(); started = true; continue; }
        if ((unsigned long long)(clock64() - start) > budget) break;
    }
    return (unsigned)done;
}

}  // namespace internal

// NCCL's fabric transport with deferred completion tracking, for the thread
// that issues the puts (the LL kernels use ncclCoopThread). put, putCounted,
// submit and flushSmem are NCCL's: each put adds 16 B units to NCCL's
// txCount and submit() arms the barrier with them. Added here:
//   - pendingTxCount: the units submitted since the last flush, so callers
//     can drain before a phase exceeds the barrier's transaction limit.
//   - flush(): supplies the phase's single arrival and drains completion
//     reports within a timeout. A report may arrive before expect_tx and
//     temporarily make the transaction count negative, but the phase cannot
//     complete until flush() arrives.
//
// NCCL's constructor initializes the barrier, so init() constructs the
// object: in the one thread that owns the transport, at the point where the
// shared memory becomes the fabric barrier. NCCL's destructor would
// invalidate the barrier. It is not run: a CTA may go on after its final
// flush (dispatch CTAs enter the receive phase), but no kernel reuses the
// barrier's shared memory before it exits, so no invalidation is needed.
// Where a slot does change owner, in the compact dispatch path, the kernel
// invalidates the completed staging barrier explicitly before init()
// constructs the transport on it. A Cft without init() holds no NCCL
// object, only a zero pendingTxCount.
template <typename Coop>
struct Cft {
    uint32_t pendingTxCount = 0;  // 16 B units submitted since the last flush

    __device__ __forceinline__ Cft() {}
    __device__ __forceinline__ ~Cft() {}
    Cft(const Cft&) = delete;
    Cft& operator=(const Cft&) = delete;

    // Initialize once, then reuse the barrier by parity. Reinitializing it
    // between puts could overwrite an in-flight completion report. The fence
    // publishes initialization to the fabric proxy before the first report;
    // NCCL's constructor does not issue it.
    __device__ __forceinline__ void init(Coop coop, ncclCftSmem& smem) {
        ::new (static_cast<void*>(&impl)) ncclCft<Coop>(coop, smem);
        ncclMemFence(coop, cuda::memory_order_release, ncclMemProxyType::Generic, ncclMemProxyType::Fabric,
                     ncclMemFenceScope::Cta);
    }

    // 16 B units queued by puts since the last submit.
    __device__ __forceinline__ uint32_t txCount() const { return impl.txCount; }

    // Uncounted and counted unicast puts. A counted put names the byte
    // counter of the destination endpoint; hardware updates it as bytes
    // arrive. The caller owns the source fence, submit, barrier arrival, and
    // completion wait. NCCL takes the source as void* and only reads it.
    template <typename OpCoop>
    __device__ __forceinline__ void put(OpCoop opCoop, ncclCftLeId leId, size_t leOffset, const void* smemSource,
                                        uint32_t bytes) {
        impl.put(opCoop, leId, leOffset, const_cast<void*>(smemSource), bytes);
    }
    template <typename OpCoop>
    __device__ __forceinline__ void putCounted(OpCoop opCoop, ncclCftLeId leId, size_t leOffset,
                                               size_t leCounterOffset, const void* smemSource, uint32_t bytes) {
        impl.putCounted(opCoop, leId, leOffset, leCounterOffset, const_cast<void*>(smemSource), bytes);
    }

    // Submit queued puts and arm their tracking barrier in 16 B units.
    // pendingTxCount accumulates across submits until flush(): NCCL's submit
    // clears its txCount in the submitting thread, and that amount is added
    // here. Call flushSmem() before reusing a source tile; submit alone is
    // not that API guarantee.
    template <typename OpCoop>
    __device__ __forceinline__ void submit(OpCoop opCoop) {
        const uint32_t queued = impl.txCount;
        impl.submit(opCoop);
        pendingTxCount += queued - impl.txCount;
    }

    // Wait for submitted puts to finish reading shared-memory sources.
    // This is the tile-release point, even where submit subsumes the wait.
    template <typename OpCoop>
    __device__ __forceinline__ void flushSmem(OpCoop opCoop) {
        impl.flushSmem(opCoop);
    }

    // Bounded completion drain on NCCL's barrier and phase parity; the
    // calling thread arrives and waits. Call once per phase, after
    // submitting all puts: a second arrival could complete the phase early.
    // The parity and budget advance even on timeout, which the caller must
    // treat as fatal. Unlike NCCL's flush, this waits on the conditional
    // phase and returns completion status, not a report byte.
    template <typename OpCoop>
    __device__ __forceinline__ bool flush(OpCoop, uint64_t timeoutCycles) {
        static_assert(std::is_same<OpCoop, ncclCoopThread>::value, "the bounded flush is issued by one thread");
        const unsigned mb = cft_smem_u32(&impl.cftSmem.bar);
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(mb) : "memory");
        const unsigned done =
            internal::tryWaitParityBounded<true>(mb, impl.phaseParity & 1u, cft_put_wait_cycles(timeoutCycles));
        impl.phaseParity ^= 1u;
        pendingTxCount = 0;
        return done != 0;
    }

private:
    union {
        ncclCft<Coop> impl;  // NCCL's object, constructed by init(): coop, barrier, txCount, phaseParity
    };
};

// Wait for the hardware byte counter with relaxed loads and a wraparound-safe
// comparison, then fence Fabric -> consumer at system scope. The fence makes
// fabric-written payload visible to generic loads; putting acquire loads in
// the poll would repeatedly invalidate L1. As in ncclCft::waitCounted, the
// fence is issued on timeout too. That member needs an ncclCft, whose
// constructor initializes a tracking barrier, and receivers have none, so
// the poll is a free function here. The timeout starts after the first
// unsuccessful poll. The calling thread polls and returns ncclTimeout on
// expiry.

// Optional iteration limit for timeout testing, in addition to the clock
// budget. Zero disables it. A ready counter succeeds even with a nonzero cap.
#ifndef NCCL_EP_CFT_POLL_MAX_SPINS
#define NCCL_EP_CFT_POLL_MAX_SPINS 0ull   /* 0 = no iteration bound; the clock bounds it */
#endif

template <typename OpCoop>
__device__ __forceinline__ ncclResult_t waitCounted(
    OpCoop opCoop, cuda::memory_order order, ncclMemProxyType consumer, const uint64_t* counter, size_t expected,
    uint64_t timeoutCycles) {
    static_assert(std::is_same<OpCoop, ncclCoopThread>::value, "the counter poll is issued by one thread");
    ncclResult_t ret = ncclSuccess;
    unsigned long long got = 0;
    long long start = 0;
    bool started = false;
#if NCCL_EP_CFT_POLL_MAX_SPINS != 0
    unsigned long long spins = 0;
#endif
    for (;;) {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(got) : "l"(counter) : "memory");
        // A signed-distance comparison tolerates counter wraparound.
        if ((got - static_cast<unsigned long long>(expected)) <= (~0ull >> 1)) break;
#if NCCL_EP_CFT_POLL_MAX_SPINS != 0
        if (++spins >= (unsigned long long)NCCL_EP_CFT_POLL_MAX_SPINS) { ret = ncclTimeout; break; }
#endif
        // Start the timeout after the first unsuccessful poll.
        if (!started) { start = clock64(); started = true; continue; }
        if ((unsigned long long)(clock64() - start) > timeoutCycles) { ret = ncclTimeout; break; }
    }
    ncclMemFence(opCoop, nccl::utility::acquireOrderOf(order), ncclMemProxyType::Fabric, consumer,
                 ncclMemFenceScope::Sys);
    return ret;
}

// Local TMA staging for fabric puts, which require a shared-memory source.
// The TMA barrier is separate from the layout::v1 fabric barrier: its
// transaction count is in bytes, while the fabric barrier counts 16 B units.

// One-time init of a plain (non-fabric) mbarrier used for TMA completion.
__device__ __forceinline__ void cft_tma_mbar_init(uint64_t* mbar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(cft_smem_u32(mbar)) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// Arm the barrier for tx bytes and supply its single arrival. Issue once
// per phase, before the copy; a second arrival could complete the phase early.
__device__ __forceinline__ void cft_tma_expect_tx(uint64_t* mbar, unsigned tx) {
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" ::"r"(cft_smem_u32(mbar)),
                 "r"(tx)
                 : "memory");
}

// Bulk async global->shared copy of `bytes` (multiple of 16, both addresses
// 16 B-aligned), completing into `mbar` as `bytes` transactions.
__device__ __forceinline__ void cft_tma_g2s(void* dst_smem, const void* src_gmem, unsigned bytes, uint64_t* mbar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     cft_smem_u32(dst_smem)),
                 "l"(src_gmem),
                 "r"(bytes),
                 "r"(cft_smem_u32(mbar))
                 : "memory");
}

// Wait for TMA completion and flip the phase. Return 1 on success, 0 on
// timeout. The caller must trap on timeout: the copy cannot be canceled and
// may still be writing the tile when the CTA would otherwise release it.
__device__ __forceinline__ unsigned cft_tma_wait(uint64_t* mbar, unsigned* phase, unsigned long long timeoutCycles) {
    const unsigned done = internal::tryWaitParityBounded<false>(cft_smem_u32(mbar), *phase & 1u,
                                                                cft_tma_wait_cycles(timeoutCycles));
    *phase ^= 1u;
    return done;
}

// Local TMA stores reuse the staged payload for the self-rank destination;
// fabric loopback puts are unsupported. The source uses the async proxy, so
// the same shared-memory release fence covers both puts and local stores.
// Headers use generic stores; the local receive buffer has a split layout.
//
// Bulk-group completion replaces mbarrier accounting here. Read completion
// releases the tile. After the token loop, wait for write completion and
// fence async -> generic before the grid barrier (or kernel boundary)
// publishes the payload to the receiver.
//
// cp.async.bulk.wait_group has no bounded form. These local-store waits are
// the only waits on the CFT path without a timeout.

// Bulk async shared->global copy of `bytes` (multiple of 16, both addresses
// 16 B-aligned) into the current bulk-group. Pair with cft_bulk_commit.
__device__ __forceinline__ void cft_tma_s2g(void* dst_gmem, const void* src_smem, unsigned bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst_gmem),
                 "r"(cft_smem_u32(src_smem)),
                 "r"(bytes)
                 : "memory");
}

// Close the current bulk-group (all cft_tma_s2g since the previous commit).
__device__ __forceinline__ void cft_bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }

// Wait until at most N bulk groups still read their shared-memory sources.
// This releases source tiles but does not imply write completion.
template <int N>
__device__ __forceinline__ void cft_bulk_wait_read() {
    asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
}

// Wait for all bulk-group writes to complete and become visible to this thread.
__device__ __forceinline__ void cft_bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }

// Order completed async global stores before generic operations on this
// thread. Call after cft_bulk_wait_all; this fence has no acquire/release form.
__device__ __forceinline__ void cft_publish_bulk_stores_global() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

#else
template <typename Coop> struct Cft {};
#endif  // NCCL_EP_CFT_DEVICE_SUPPORTED

}  // namespace cft
}  // namespace nccl_ep
