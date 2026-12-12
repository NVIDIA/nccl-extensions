/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */
// Elastic LL EP helpers for ep_test and ep_bench: plans, mask checks, and ElasticMembership, which runs a
// plan's membership changes. MPI rank s holds slot s. A plan is a JSON array of phases, such as
// [[0,1,2,3],[0,1,2,3,4,5,6,7],[0,1,2,3]]; ranks join and leave at the tail, so phase k is slots 0 to n_k - 1.
// Include after MPICHECK, CUDACHECK and NCCLCHECK: nccl_ep/common.hpp defines NCCLCHECK only if not yet defined.

#pragma once

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include "nccl_ep.h"

#if !defined(MPICHECK) || !defined(CUDACHECK) || !defined(NCCLCHECK)
#error "ep_elasticity_test_helper.hpp needs MPICHECK, CUDACHECK and NCCLCHECK that exit on an error"
#endif

#include "nccl_ep/common.hpp"

// How a membership change makes comm B.
enum class ElasticCommMode {
    kGrowShrink,  // ncclCommGrow to add ranks, ncclCommShrink to remove them
    kInitRank,    // ncclCommInitRankConfig on a new unique ID, on every rank of B
};

static bool parseElasticCommMode(const char* text, ElasticCommMode* mode) {
    if (strcmp(text, "grow") == 0) {
        *mode = ElasticCommMode::kGrowShrink;
    } else if (strcmp(text, "init") == 0) {
        *mode = ElasticCommMode::kInitRank;
    } else {
        return false;
    }
    return true;
}

static const char* elasticCommModeName(ElasticCommMode mode) {
    return mode == ElasticCommMode::kInitRank ? "init" : "grow";
}

static void printFlush(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    fflush(stdout);
}

// Aborts the job: once one rank stops following the plan, its peers' next NCCL or MPI call can hang.
static void elasticAbort(int slot, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "Slot %d: elasticity error: ", slot);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
    exit(EXIT_FAILURE);
}

using ElasticClock = std::chrono::steady_clock;

static double elasticMsSince(ElasticClock::time_point start) {
    return std::chrono::duration<double, std::milli>(ElasticClock::now() - start).count();
}

// Slots 0 to n - 1 as "0-3", "0", or "none".
static std::string slotPrefixString(int n) {
    if (n <= 0) return "none";
    if (n == 1) return "0";
    return "0-" + std::to_string(n - 1);
}

// Sizes as "4 -> 8 -> 4".
static std::string planSizesString(const std::vector<int>& sizes) {
    std::string text;
    for (size_t k = 0; k < sizes.size(); k++) {
        if (k > 0) text += " -> ";
        text += std::to_string(sizes[k]);
    }
    return text;
}

// Parses a JSON array of phases, each a non-empty array of slots. Returns an error, or an empty string.
static std::string parsePlan(const std::string& text, std::vector<std::vector<int>>* phases) {
    size_t pos = 0;
    auto skipSpace = [&] {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) pos++;
    };
    auto take = [&](char c) {
        skipSpace();
        if (pos == text.size() || text[pos] != c) return false;
        pos++;
        return true;
    };
    auto expected = [&](const char* what) {
        const size_t line_start = pos == 0 ? std::string::npos : text.rfind('\n', pos - 1);
        const size_t column = line_start == std::string::npos ? pos + 1 : pos - line_start;
        const long line = 1 + std::count(text.begin(), text.begin() + pos, '\n');
        return std::string("expected ") + what + " at line " + std::to_string(line) + ", column " +
               std::to_string(column);
    };
    if (!take('[')) return expected("'['");
    do {
        if (!take('[')) return expected("'[' to start a phase");
        phases->emplace_back();
        do {
            skipSpace();
            int slot = 0, digits = 0;
            for (; pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos])); pos++) {
                if (++digits > 9) return expected("a slot of at most 9 digits");
                slot = slot * 10 + (text[pos] - '0');
            }
            if (digits == 0) return expected("a slot");
            phases->back().push_back(slot);
        } while (take(','));
        if (!take(']')) return expected("',' or ']'");
    } while (take(','));
    if (!take(']')) return expected("',' or ']'");
    skipSpace();
    if (pos != text.size()) return expected("the end of the plan");
    return std::string();
}

// Collective over MPI_COMM_WORLD: rank 0 reads the plan at `path` and broadcasts it. Sets *sizes to the
// slot count of each phase. Returns the same error on every rank, or an empty string.
static std::string loadPlan(
    const std::string& path, int capacity, ElasticCommMode mode, std::vector<int>* sizes) {
    int world_rank = 0;
    MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank));
    std::string text;
    long long size = -1;
    if (world_rank == 0) {
        std::ifstream file(path);
        if (file) {
            std::ostringstream contents;
            contents << file.rdbuf();
            text = contents.str();
            size = static_cast<long long>(text.size());
        }
    }
    MPICHECK(MPI_Bcast(&size, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD));
    if (size < 0) return "cannot read the plan " + path;
    text.resize(size);
    if (size > 0) MPICHECK(MPI_Bcast(&text[0], static_cast<int>(size), MPI_CHAR, 0, MPI_COMM_WORLD));

    std::vector<std::vector<int>> phases;
    const std::string error = parsePlan(text, &phases);
    if (!error.empty()) return "plan " + path + ": " + error;
    sizes->clear();
    for (size_t k = 0; k < phases.size(); k++) {
        std::vector<int>& slots = phases[k];
        std::sort(slots.begin(), slots.end());
        const int n = static_cast<int>(slots.size());
        const std::string phase = "plan " + path + ": phase " + std::to_string(k);
        for (int i = 0; i < n; i++) {
            if (slots[i] != i) {
                return phase + " must be slots 0 to " + std::to_string(n - 1) +
                       ": ranks join and leave at the tail, so a rank's comm rank is its slot";
            }
        }
        if (n > capacity) {
            return phase + " has " + std::to_string(n) + " slots, but there are " + std::to_string(capacity) +
                   " MPI ranks";
        }
        if (k > 0 && n == sizes->back() && mode != ElasticCommMode::kInitRank) {
            return phase + " has as many slots as phase " + std::to_string(k - 1) +
                   "; only --elasticity_comm init rebuilds a membership of the same size";
        }
        sizes->push_back(n);
    }
    return std::string();
}

// An LL RDMA buffer size for `capacity` slots that fits any handle: either layout and the Lamport region,
// at MAX_NUM_TOPK.
static size_t elasticRdmaBufferSize(const ncclEpGroupConfig_t& config, int capacity) {
    auto bytes_for = [&](ncclEpLayout_t layout) {
        return nccl_ep::LowLatencyLayout(
                   config.max_dispatch_tokens_per_rank, config.max_token_bytes, capacity, config.num_experts,
                   MAX_NUM_TOPK, layout, 0, NCCL_EP_LAYOUT_RANK_MAJOR)
            .total_bytes;
    };
    size_t bytes = std::max(bytes_for(NCCL_EP_LAYOUT_EXPERT_MAJOR), bytes_for(NCCL_EP_LAYOUT_RANK_MAJOR));
    bytes += nccl_ep::lamport_region_shape(
                 config.max_dispatch_tokens_per_rank, config.max_token_bytes, capacity, MAX_NUM_TOPK)
                 .reserved_bytes;
    return ((bytes + NUM_BUFFER_ALIGNMENT_BYTES) / NUM_BUFFER_ALIGNMENT_BYTES) * NUM_BUFFER_ALIGNMENT_BYTES;
}

// Sets the elasticity-mode fields of an otherwise filled LL config, for `capacity` slots.
static void applyElasticityConfig(ncclEpGroupConfig_t* config, int capacity) {
    config->elasticity_mode = NCCL_EP_ELASTICITY_ON;
    config->enable_mask = 1;
    config->max_num_ranks = capacity;
    config->num_attn_ranks = 0;
    config->rdma_buffer_size = elasticRdmaBufferSize(*config, capacity);
}

// Checks that slots [first, first + count) of the EP group's mask are active and the others inactive.
static void checkEpMask(
    ncclEpGroup_t group, int capacity, int first, int count, int slot, cudaStream_t stream,
    const std::string& when) {
    std::vector<int> mask(capacity);
    int* mask_d = nullptr;
    CUDACHECK(cudaMalloc(&mask_d, capacity * sizeof(int)));
    NCCLCHECK(ncclEpMaskQuery(group, mask_d, stream));
    CUDACHECK(cudaMemcpyAsync(mask.data(), mask_d, capacity * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDACHECK(cudaStreamSynchronize(stream));
    CUDACHECK(cudaFree(mask_d));
    std::string got, expected;
    for (int s = 0; s < capacity; s++) {
        got += mask[s] ? '1' : '0';
        expected += s >= first && s < first + count ? '1' : '0';
    }
    if (got != expected) {
        elasticAbort(slot, "%s: the EP group's mask is %s, expected %s", when.c_str(), got.c_str(),
                     expected.c_str());
    }
}

// Aborts if an LL wait timed out and masked a peer.
static void checkNoAsyncError(ncclEpGroup_t group, int slot, const std::string& when) {
    int error = 0;
    NCCLCHECK(ncclEpGetAsyncError(group, &error));
    if (error != 0) elasticAbort(slot, "%s: an LL wait timed out and masked a peer", when.c_str());
}

// Wall time of one rank's steps in a membership change, in ms; -1 for a step it does not run.
struct ElasticChangeTimes {
    double stage_comm_ms = -1;     // survivors, background: make comm B
    double prepare_resize_ms = -1; // survivors, background: ncclEpGroupPrepareResize
    double join_comm_ms = -1;      // joiners: make comm B
    double join_ms = -1;           // joiners: ncclEpGroupJoin
    double prepare_ms = -1;        // joiners: prepare hook (tensors, handle, graph capture, warmup)
    int serve_iters = 0;           // ranks of A: serve hook calls until every rank of A and B was ready
    double serve_ms = -1;          // ranks of A: time in those calls
    double finish_resize_ms = -1;  // ranks of B: ncclEpGroupFinishResize
    double recapture_ms = -1;      // survivors, after the commit, on a transport class change: recapture hook
    double barrier_ms = -1;        // ranks of B, with a recapture hook: the MPI barrier after the commits and recapture
    double switch_total_ms = -1;   // survivors: the commit, any recapture and the barrier after it
    double downtime_ms = -1;       // survivors: from the end of the last step on A to the start of the first on B
    double release_ms = -1;        // leaving ranks: ncclEpGroupLeave, release hook, ncclEpGroupDestroy, ncclCommDestroy(A)
    double destroy_old_ms = -1;    // survivors, background, after the first step on B: ncclCommDestroy(A)
};

// What the caller runs during a membership change.
struct ElasticHooks {
    // One completed dispatch and combine on comm A. Every rank of A calls it the same number of times,
    // until every rank of A and B is ready. If empty, A does not serve during the change.
    std::function<void()> serve;
    // A joiner's setup between ncclEpGroupJoin and the commit: tensors, handle, graph capture, and a
    // warmup on its own experts.
    std::function<void()> prepare;
    // A survivor's graph capture for B, when A and B differ in transport class. Runs between the commit
    // and the barrier after it, so it must launch no work that needs a peer.
    std::function<void()> recapture;
    // Frees what the caller made on the group, before the group is destroyed.
    std::function<void()> release;
};

// True if comm is one LSA team. A change of this between A and B is a change of transport class.
static bool singleLsaTeam(ncclComm_t comm) {
    int n_ranks = 0;
    NCCLCHECK(ncclCommCount(comm, &n_ranks));
    return ncclTeamLsa(comm).nRanks == n_ranks;
}

// Runs the membership changes of a plan. In change k, from A (phase k - 1) to B (phase k):
//   - survivors make B and stage it on a background thread (NCCL and CUDA calls only), while serving on A;
//   - joiners make B, join the group, and run the prepare hook;
//   - the ranks of A serve until every survivor has staged and every joiner has prepared;
//   - the ranks of B commit, and leaving ranks leave, then destroy the group and A;
//   - survivors run the recapture hook if needed; with a recapture hook, the ranks of B then meet at an
//     MPI barrier;
//   - survivors destroy A in the background after firstStep; joinOldCommDestroy waits for it.
class ElasticMembership {
public:
    ElasticMembership(
        const std::vector<int>& sizes, int capacity, int slot, ElasticCommMode mode,
        const ncclEpGroupConfig_t& config, cudaStream_t stream)
        : sizes_(sizes), capacity_(capacity), slot_(slot), mode_(mode), config_(config), stream_(stream) {
        for (size_t k = 0; k < sizes_.size(); k++) {
            phase_comms_.push_back(splitWorldPrefix(sizes_[k]));
            change_comms_.push_back(k == 0 ? MPI_COMM_NULL : splitWorldPrefix(std::max(sizes_[k - 1], sizes_[k])));
        }
    }

    ~ElasticMembership() {
        if (destroyer_.joinable()) destroyer_.join();
        for (MPI_Comm& comm : phase_comms_) {
            if (comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
        }
        for (MPI_Comm& comm : change_comms_) {
            if (comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
        }
    }

    ElasticMembership(const ElasticMembership&) = delete;
    ElasticMembership& operator=(const ElasticMembership&) = delete;

    int phases() const { return static_cast<int>(sizes_.size()); }
    int size(int k) const { return sizes_[k]; }
    bool active(int k) const { return slot_ < sizes_[k]; }
    // The MPI ranks of phase k, ordered by slot, or MPI_COMM_NULL on the other ranks.
    MPI_Comm phaseComm(int k) const { return phase_comms_[k]; }
    // The MPI ranks of phase k - 1 and phase k, or MPI_COMM_NULL on the other ranks.
    MPI_Comm changeComm(int k) const { return change_comms_[k]; }
    ncclEpGroup_t group() const { return group_; }
    ncclComm_t comm() const { return comm_; }

    // Phase 0: the founders make the communicator on `id` and the group on it.
    void found(const ncclUniqueId& id) {
        if (!active(0)) return;
        ncclConfig_t comm_config = NCCL_CONFIG_INITIALIZER;
        printFlush("Rank %d: Testing ncclCommInitRankConfig (founding slots %s of %d)\n", slot_,
                   slotPrefixString(sizes_[0]).c_str(), capacity_);
        NCCLCHECK(ncclCommInitRankConfig(&comm_, sizes_[0], id, slot_, &comm_config));
        printFlush("Rank %d: Testing ncclEpCreateGroup (elasticity mode, %d slots, LSA team size %d)\n", slot_,
                   capacity_, ncclTeamLsa(comm_).nRanks);
        NCCLCHECK(ncclEpCreateGroup(&group_, comm_, &config_));
        checkEpMask(group_, capacity_, 0, sizes_[0], slot_, stream_, "after ncclEpCreateGroup");
    }

    // Change k, from phase k - 1 to phase k. Every MPI rank calls it; ranks in neither phase return.
    void change(int k, const ElasticHooks& hooks, ElasticChangeTimes* times) {
        joinOldCommDestroy(nullptr);
        ElasticChangeTimes& t = *times;
        t = ElasticChangeTimes();
        // Without a serve hook, A stops serving when the change starts.
        last_old_step_end_ = ElasticClock::now();
        const int prev = sizes_[k - 1], next = sizes_[k];
        const bool in_prev = slot_ < prev, in_next = slot_ < next;
        if (!in_prev && !in_next) return;
        const bool survivor = in_prev && in_next;
        const bool joiner = in_next && !in_prev;
        const bool leaving = in_prev && !in_next;
        const MPI_Comm change_comm = change_comms_[k];
        const std::string where = "membership change " + std::to_string(k);
        if (slot_ == 0) {
            printFlush("\n=== Membership change %d: slots %s -> %s, comm B by %s ===\n", k,
                       slotPrefixString(prev).c_str(), slotPrefixString(next).c_str(), survivorCommCall(prev, next));
        }

        // Comm B's unique ID: a grow takes it from A on slot 0, init mode makes a new one, and a
        // shrink needs none.
        ncclUniqueId uid = {};
        if (mode_ == ElasticCommMode::kInitRank || next > prev) {
            if (slot_ == 0) {
                if (mode_ == ElasticCommMode::kInitRank) NCCLCHECK(ncclGetUniqueId(&uid));
                else NCCLCHECK(ncclCommGetUniqueId(comm_, &uid));
            }
            MPICHECK(MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, change_comm));
        }

        ncclComm_t next_comm = nullptr;
        std::atomic<bool> staged(false);
        ncclResult_t stage_result = ncclSuccess;
        const char* stage_call = nullptr;
        std::thread stager;
        if (survivor) {
            int device = 0;
            CUDACHECK(cudaGetDevice(&device));
            printFlush("Rank %d: Testing %s and ncclEpGroupPrepareResize (background, while serving on A)\n",
                       slot_, survivorCommCall(prev, next));
            stager = std::thread([&, device] {
                stage_call = "cudaSetDevice";
                stage_result = cudaSetDevice(device) == cudaSuccess ? ncclSuccess : ncclUnhandledCudaError;
                if (stage_result == ncclSuccess) {
                    stage_call = survivorCommCall(prev, next);
                    auto start = ElasticClock::now();
                    stage_result = makeSurvivorComm(prev, next, uid, &next_comm);
                    if (stage_result == ncclSuccess) {
                        t.stage_comm_ms = elasticMsSince(start);
                        stage_call = "ncclEpGroupPrepareResize";
                        start = ElasticClock::now();
                        stage_result = ncclEpGroupPrepareResize(group_, next_comm, nullptr);
                        if (stage_result == ncclSuccess) t.prepare_resize_ms = elasticMsSince(start);
                    }
                }
                staged.store(true, std::memory_order_release);
            });
        }

        if (joiner) {
            ncclConfig_t comm_config = NCCL_CONFIG_INITIALIZER;
            const bool init = mode_ == ElasticCommMode::kInitRank;
            printFlush("Rank %d: Testing %s (joining as slot %d)\n", slot_,
                       init ? "ncclCommInitRankConfig" : "ncclCommGrow", slot_);
            auto start = ElasticClock::now();
            if (init) NCCLCHECK(ncclCommInitRankConfig(&next_comm, next, uid, slot_, &comm_config));
            else NCCLCHECK(ncclCommGrow(nullptr, next, &uid, slot_, &next_comm, &comm_config));
            t.join_comm_ms = elasticMsSince(start);
            printFlush("Rank %d: Testing ncclEpGroupJoin\n", slot_);
            start = ElasticClock::now();
            const ncclResult_t joined = ncclEpGroupJoin(&group_, next_comm, &config_);
            if (joined != ncclSuccess) {
                elasticAbort(slot_, "%s: ncclEpGroupJoin failed: %s", where.c_str(), ncclGetErrorString(joined));
            }
            t.join_ms = elasticMsSince(start);
            comm_ = next_comm;
            checkEpMask(group_, capacity_, slot_, 1, slot_, stream_, where + ", after ncclEpGroupJoin");
            start = ElasticClock::now();
            if (hooks.prepare) hooks.prepare();
            t.prepare_ms = elasticMsSince(start);
        }

        // Every rank of A and B enters a nonblocking barrier once ready: a leaving rank at once, a survivor
        // once staged, a joiner once prepared. The ranks of A serve until it completes; the MIN reduction
        // makes them stop at the same step. A failed stage aborts, since its peers' stages wait for it.
        MPI_Request ready_request = MPI_REQUEST_NULL;
        bool ready_entered = false;
        auto enterReady = [&] {
            MPICHECK(MPI_Ibarrier(change_comm, &ready_request));
            ready_entered = true;
        };
        auto finishStage = [&] {
            stager.join();
            if (stage_result == ncclSuccess) return;
            elasticAbort(slot_, "%s: %s failed: %s", where.c_str(), stage_call, ncclGetErrorString(stage_result));
        };
        if (leaving) enterReady();
        if (joiner) {
            enterReady();
            MPICHECK(MPI_Wait(&ready_request, MPI_STATUS_IGNORE));
        }
        if (in_prev && hooks.serve) {
            t.serve_ms = 0;
            int ready = 0, all_ready = 0;
            do {
                const auto start = ElasticClock::now();
                hooks.serve();
                last_old_step_end_ = ElasticClock::now();
                t.serve_ms += std::chrono::duration<double, std::milli>(last_old_step_end_ - start).count();
                t.serve_iters++;
                if (!ready_entered && staged.load(std::memory_order_acquire)) {
                    finishStage();
                    enterReady();
                }
                if (ready_entered && !ready) MPICHECK(MPI_Test(&ready_request, &ready, MPI_STATUS_IGNORE));
                MPICHECK(MPI_Allreduce(&ready, &all_ready, 1, MPI_INT, MPI_MIN, phase_comms_[k - 1]));
            } while (!all_ready);
            checkNoAsyncError(group_, slot_, where + ", while serving on A");
        } else if (in_prev) {
            if (survivor) {
                finishStage();
                enterReady();
            }
            MPICHECK(MPI_Wait(&ready_request, MPI_STATUS_IGNORE));
        }

        if (leaving) {
            printFlush("Rank %d: Testing ncclEpGroupLeave, ncclEpGroupDestroy and ncclCommDestroy\n", slot_);
            const auto start = ElasticClock::now();
            NCCLCHECK(ncclEpGroupLeave(group_, nullptr, stream_));
            release(hooks);
            t.release_ms = elasticMsSince(start);
            return;
        }

        printFlush("Rank %d: Testing ncclEpGroupFinishResize\n", slot_);
        auto start = ElasticClock::now();
        NCCLCHECK(ncclEpGroupFinishResize(group_, nullptr, stream_));
        t.finish_resize_ms = elasticMsSince(start);
        if (survivor && hooks.recapture && singleLsaTeam(comm_) != singleLsaTeam(next_comm)) {
            printFlush("Rank %d: comm A and comm B differ in transport class; capturing CUDA graphs for comm B\n",
                       slot_);
            start = ElasticClock::now();
            hooks.recapture();
            t.recapture_ms = elasticMsSince(start);
        }
        // No rank serves on B before every rank of B has committed and every survivor has its graphs for B.
        // The device barrier over B in the commits does this, unless survivors may recapture: joiners cannot
        // tell whether they do.
        if (hooks.recapture) {
            start = ElasticClock::now();
            MPICHECK(MPI_Barrier(phase_comms_[k]));
            t.barrier_ms = elasticMsSince(start);
        }
        if (survivor) {
            t.switch_total_ms = t.finish_resize_ms + std::max(t.barrier_ms, 0.0) + std::max(t.recapture_ms, 0.0);
            old_comm_ = comm_;
            comm_ = next_comm;
            first_step_pending_ = true;
        }
    }

    // Runs this rank's first step on B. A survivor records its downtime, then destroys A on a background
    // thread: ncclCommDestroy holds up this thread's CUDA calls, so started earlier it would add to the downtime.
    void firstStep(const std::function<void()>& step, ElasticChangeTimes* times) {
        if (first_step_pending_) times->downtime_ms = elasticMsSince(last_old_step_end_);
        step();
        if (!first_step_pending_) return;
        first_step_pending_ = false;
        int device = 0;
        CUDACHECK(cudaGetDevice(&device));
        destroyer_ = std::thread([this, device] {
            const auto start = ElasticClock::now();
            destroy_result_ = cudaSetDevice(device) == cudaSuccess ? ncclCommDestroy(old_comm_) : ncclUnhandledCudaError;
            destroy_ms_ = elasticMsSince(start);
        });
    }

    // Survivors: waits for the destroy of A that firstStep started, or destroys A here if firstStep did not
    // run, and records its time in times if not null. change() and finish() call it first.
    void joinOldCommDestroy(ElasticChangeTimes* times) {
        if (old_comm_ == nullptr) return;
        if (destroyer_.joinable()) {
            destroyer_.join();
        } else {
            first_step_pending_ = false;
            const auto start = ElasticClock::now();
            destroy_result_ = ncclCommDestroy(old_comm_);
            destroy_ms_ = elasticMsSince(start);
        }
        old_comm_ = nullptr;
        if (destroy_result_ != ncclSuccess) {
            elasticAbort(slot_, "ncclCommDestroy of the old comm failed: %s", ncclGetErrorString(destroy_result_));
        }
        if (times != nullptr) times->destroy_old_ms = destroy_ms_;
    }

    // After the last phase: ncclEpGroupDestroy fences over the group's comm.
    void finish(const ElasticHooks& hooks) {
        joinOldCommDestroy(nullptr);
        if (!active(phases() - 1)) return;
        release(hooks);
    }

private:
    MPI_Comm splitWorldPrefix(int n) const {
        MPI_Comm comm = MPI_COMM_NULL;
        MPICHECK(MPI_Comm_split(MPI_COMM_WORLD, slot_ < n ? 0 : MPI_UNDEFINED, slot_, &comm));
        return comm;
    }

    const char* survivorCommCall(int prev, int next) const {
        if (mode_ == ElasticCommMode::kInitRank) return "ncclCommInitRankConfig";
        return next > prev ? "ncclCommGrow" : "ncclCommShrink";
    }

    // A survivor's comm B. Runs on the background thread, so it makes no MPI call.
    ncclResult_t makeSurvivorComm(int prev, int next, const ncclUniqueId& uid, ncclComm_t* out) const {
        if (mode_ == ElasticCommMode::kInitRank) {
            ncclConfig_t comm_config = NCCL_CONFIG_INITIALIZER;
            return ncclCommInitRankConfig(out, next, uid, slot_, &comm_config);
        }
        if (next > prev) return ncclCommGrow(comm_, next, nullptr, -1, out, nullptr);
        std::vector<int> leaving;
        for (int s = next; s < prev; s++) leaving.push_back(s);
        return ncclCommShrink(comm_, leaving.data(), static_cast<int>(leaving.size()), out, nullptr,
                              NCCL_SHRINK_DEFAULT);
    }

    void release(const ElasticHooks& hooks) {
        if (hooks.release) hooks.release();
        NCCLCHECK(ncclEpGroupDestroy(group_));
        NCCLCHECK(ncclCommDestroy(comm_));
        group_ = nullptr;
        comm_ = nullptr;
    }

    std::vector<int> sizes_;
    int capacity_;
    int slot_;
    ElasticCommMode mode_;
    ncclEpGroupConfig_t config_;
    cudaStream_t stream_;
    std::vector<MPI_Comm> phase_comms_;
    std::vector<MPI_Comm> change_comms_;
    ncclEpGroup_t group_ = nullptr;
    ncclComm_t comm_ = nullptr;
    // Survivors: the end of the last step on A, and A from the commit until its destroy is joined.
    ElasticClock::time_point last_old_step_end_;
    bool first_step_pending_ = false;
    ncclComm_t old_comm_ = nullptr;
    std::thread destroyer_;
    ncclResult_t destroy_result_ = ncclSuccess;
    double destroy_ms_ = -1;
};
