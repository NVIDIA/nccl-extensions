/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "device/ll/ll_dispatch_hier.cuh"
#include "ll_recv.cuh"

namespace nccl_ep::device_api::ll {

template <typename Weight>
struct StoreHierarchyArgs : nccl_ep::ll::dispatch_kernel_args_t<Weight> {
    size_t relay_signal_offset;
};

template <typename Weight>
__device__ __forceinline__ StoreHierarchyArgs<Weight> bindStoreHierarchy(
    const StoreHierarchyBinding& binding, const StoreDispatchTransport& transport) {
    StoreHierarchyArgs<Weight> args{};
    args.hier = binding.resources;
    args.sendOff = binding.send_offset;
    args.payloadSlotStride = binding.payload_stride;
    args.groupTokenCapacity = transport.capacity;
    args.handleMaxTokens = transport.capacity;
    args.numRanks = transport.ranks;
    args.numExperts = transport.ranks * transport.local_experts;
    args.currRank = transport.rank;
    args.devComm = transport.comm;
    args.relay_signal_offset = binding.relay_signal_offset;
    return args;
}

template <typename Weight>
__device__ __forceinline__ size_t storeHierRelaySignal(
    const StoreHierarchyArgs<Weight>& args, size_t bank, int source, int producer) {
    return bank + args.relay_signal_offset +
        static_cast<size_t>(nccl_ep::ll::hierRelayTaskIndex(args, source, producer)) * sizeof(uint64_t);
}

// As in hierSendDirect, an exclusive producer can batch each row with its
// completion. Overlapping waves can also have Return posting on these queues.
template <int kWidth, int kTopK, typename Weight>
__device__ __forceinline__ void sendStoreHierDirect(
    ncclCoopCta cta, const StoreHierarchyArgs<Weight>& args, size_t bank, uint64_t epoch, int producer,
    bool overlap, uint64_t previous) {
    namespace hier = nccl_ep::ll;
    auto warp = ncclCoopCoalesced(cta);
    const auto lsa = ncclTeamLsa(*args.devComm);
    const auto world = ncclTeamWorld(*args.devComm);
    const int remote = args.numRanks - lsa.nRanks;
    const int first = ncclTeamRankToWorld(*args.devComm, lsa, 0);
    const int producers = max(1, min(hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas), args.numTokens));
    const bool parallel = producers * remote <= args.devComm->ginContextCount;
    const auto sharing = !overlap && producers <= args.devComm->ginContextCount
        ? NCCL_GIN_RESOURCE_SHARING_THREAD : NCCL_GIN_RESOURCE_SHARING_GPU;
    const int workers = parallel ? cta.size() / warp.size() : 1;
    auto* history = const_cast<uint64_t*>(hier::hierDirectCounter(args, bank, args.currRank, producer));
    const uint64_t delta = epoch + 1 - previous;
    const int worker = cta.thread_rank() / warp.size();
    if (worker < workers) {
        for (int peer = worker; peer < args.numRanks; peer += workers) {
            if (!ncclTeamRankIsMember(lsa, world, peer)) {
                const int offset = hier::hierRemotePeerOrdinal(peer, first, lsa.nRanks, lsa.stride);
                auto net = parallel ? ncclGin(*args.devComm, producer * remote + offset, sharing)
                                    : hier::hierGin(args, producer, sharing);
                if (warp.thread_rank() == 0) {
                    __threadfence();
                }
                hier::hierSendDirectPeer(warp, net, args, bank, epoch, producer, peer, kWidth, kTopK, delta);
            }
        }
    }
    cta.sync();
    if (cta.thread_rank() == 0) {
        *history = epoch + 1;
    }
}

// Per-handle VA counters replace Host's indexed relay signals. Payload, header
// with strong increment, then one terminal for each remote domain.
template <int kWidth, int kTopK, typename Weight>
__device__ __forceinline__ void sendStoreHierRelay(
    ncclCoopWarp warp, const StoreHierarchyArgs<Weight>& args, size_t bank, int producer, bool overlap) {
    namespace hier = nccl_ep::ll;
    const auto& resources = args.hier;
    const auto world = ncclTeamWorld(*args.devComm);
    const auto lsa = ncclTeamLsa(*args.devComm);
    const auto rail = ncclTeamRail(*args.devComm);
    const int send_ctas = hier::hierNumRdmaSendCtas(resources.numLogicalCtas);
    const size_t stripe_capacity = nccl_ep::ceil_div(args.groupTokenCapacity, send_ctas);
    const size_t payload_bank = hier::hierPayloadBank(args, bank);
    const size_t task = hier::hierRelayTaskIndex(args, args.currRank, producer);
    const size_t signal = storeHierRelaySignal(args, bank, args.currRank, producer);
    constexpr size_t kHeaderBytes =
        hier::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(kTopK) + sizeof(hier::HierDeliveryHeader);
    // The header's strong signal publishes the preceding payload. Only
    // an exclusive queue can defer its payload doorbell until the header.
    auto net = overlap ? hier::hierGin(args, producer, NCCL_GIN_RESOURCE_SHARING_GPU)
                       : hier::hierSendGin(args, producer);
    const uint32_t payload_flags = net.resourceSharingMode == NCCL_GIN_RESOURCE_SHARING_THREAD
        ? ncclGinOptFlagsAggregateRequests : ncclGinOptFlagsDefault;
    const int lane = warp.thread_rank();
    if (lane == 0) {
        __threadfence();
    }
    for (int domain = 0; domain < rail.nRanks; ++domain) {
        if (domain == rail.rank) {
            continue;
        }
        const int peer = hier::hierChooseRelayRank(warp, args, bank, producer, domain, kTopK);
        size_t sent = 0;
        for (int token = producer; token < args.numTokens; token += send_ctas) {
            const size_t src = payload_bank + args.sendOff + static_cast<size_t>(token) * resources.slotBytes;
            const auto* header =
                reinterpret_cast<const hier::DispatchHdr<NCCL_EP_LAYOUT_RANK_MAJOR>*>(resources.buffer + src);
            int rank = -1;
            if (lane < kTopK) {
                rank = hier::getExpertRankIdx(header->rtr[lane].expert_id, args.numExperts / args.numRanks);
            }
            if (!__any_sync(kStoreWarpMask, rank >= 0 && rank < args.numRanks && rank / lsa.nRanks == domain)) {
                continue;
            }
            if (lane == 0) {
                const size_t dst = payload_bank + resources.relayOffset +
                    (task * stripe_capacity + sent) * resources.slotBytes;
                net.put(world, peer, resources.window, dst + resources.headerBytes, resources.window,
                        src + resources.headerBytes, kWidth * sizeof(nv_bfloat16), ncclGin_None{},
                        ncclGin_None{}, ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_device,
                        cuda::thread_scope_device, payload_flags);
                net.put(world, peer, resources.window, dst, resources.window, src, kHeaderBytes,
                        ncclGin_StrongVASignalAdd{resources.window, signal, 1}, ncclGin_None{},
                        ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_device);
            }
            ++sent;
        }
        if (lane == 0) {
            uint64_t terminal = hier::kHierDenseTerminal;
            if (args.numTokens < send_ctas) {
                terminal = static_cast<uint64_t>(args.numTokens) + hier::kHierCountBias;
            }
            net.signal(world, peer, ncclGin_StrongVASignalAdd{resources.window, signal, terminal << hier::kHierCountBits},
                       ncclCoopThread(), ncclGin_None{}, cuda::thread_scope_device);
        }
    }
    warp.sync();
}

template <int kTopK, typename Index, typename Weight, bool kPrecleared = false>
__device__ __forceinline__ void writeStoreHierHeader(
    ncclCoopWarp warp, const StoreDispatchTransport& transport, const StoreDispatchInput& input,
    uint8_t* header, int token, int* expected) {
    int64_t expert = -1;
    float weight = 0;
    int peer = -1;
    unsigned matches = 0;
    const int lane = warp.thread_rank();
    const auto status = routeStoreToken<Index, Weight, NCCL_EP_LAYOUT_RANK_MAJOR, kTopK>(
        transport, input, token, lane, expert, weight, peer, matches, expected != nullptr);
    if (status != StoreDispatchStatus::Success) {
        if (lane == 0) {
            storeDispatchFail(transport, status);
        }
        // Keep all participants on the same CTA barriers until the prefix join.
        expert = kStoreNoExpert;
    } else if (expected != nullptr && peer >= 0 && lane == __ffs(matches) - 1) {
        if (input.token_count == 1) {
            expected[peer] = 1;
        } else {
            atomicAdd(expected + peer, 1);
        }
    }
    writeStoreHeader<NCCL_EP_LAYOUT_RANK_MAJOR, kTopK, kPrecleared>(
        header, token, lane, static_cast<uint16_t>(expert), weight);
}

// Keep the direct and relay posting loops separate as in hierStageAndPost.
// A caller may supply fewer workers than the logical producer count.
template <int kWidth, int kTopK, typename Index, bool kDirect, typename Weight>
__device__ __forceinline__ void stageAndPostStoreHierarchy(
    ncclCoopCta cta, const StoreHierarchyArgs<Weight>& args, const StoreDispatchTransport& transport,
    const StoreDispatchInput& input, StoreDispatchShare share, size_t bank, uint64_t epoch, uint8_t* staging,
    int* expected, bool use_host_header, bool overlap) {
    namespace hier = nccl_ep::ll;
    auto warp = ncclCoopCoalesced(cta);
    const int warp_id = cta.thread_rank() / warp.size();
    const int warps = cta.size() / warp.size();
    const int first_copy = warps > 1 ? 1 : 0;
    const int send_ctas = hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas);
    const int active = max(1, min(send_ctas, args.numTokens));
    for (int producer = share.index; producer < active; producer += share.count) {
        // The local producer alone updates its previous tag. Load it while
        // staging this stripe, before the posting warps need the delta.
        uint64_t previous = 0;
        if constexpr (kDirect) {
            previous = *hier::hierDirectCounter(args, bank, args.currRank, producer);
        }
        for (int token = producer; token < args.numTokens; token += send_ctas) {
            auto* stage = staging + size_t(token) * args.hier.slotBytes;
            const int copy_warp = warp_id - first_copy;
            if (copy_warp >= 0) {
                for (int word = copy_warp * warp.size() + warp.thread_rank();
                     word < args.hier.headerBytes / int(sizeof(uint32_t)); word += (warps - first_copy) * warp.size()) {
                    reinterpret_cast<uint32_t*>(stage)[word] = 0;
                }
            }
            cta.sync();
            if (copy_warp >= 0) {
                if (copy_warp == 0) {
                    // Without a mask or peer census, the wire header is
                    // exactly the one produced by the Host kernel.
                    if (use_host_header) {
                        hier::hierMakeHeader<kTopK, Index>(warp, stage, args, token);
                    } else {
                        writeStoreHierHeader<kTopK, Index, Weight, /*kPrecleared=*/true>(
                            warp, transport, input, stage, token, expected);
                    }
                }
                constexpr int kVectors = kWidth / nccl_ep::kBf16PerInt4;
                const int per_warp = nccl_ep::ceil_div(kVectors, warps - first_copy);
                const int first = min(copy_warp * per_warp, kVectors);
                const int vectors = min(per_warp, kVectors - first);
                auto load = [](const int4* ptr) { return *ptr; };
                auto store = [](int4* ptr, const int4& value) { *ptr = value; };
                UNROLLED_WARP_COPY(4, warp.thread_rank(), vectors,
                    reinterpret_cast<int4*>(stage + args.hier.headerBytes) + first,
                    reinterpret_cast<const int4*>(input.tokens) + size_t(token) * kVectors + first, load, store);
            }
            cta.sync();
            if (warp_id == 0) {
                hier::hierSetDeliveryHeader(warp, args, stage, epoch, kTopK);
            }
        }
        if constexpr (kDirect) {
            // Direct posting can use every warp. Relay posting stays on
            // warp zero, which already stamped the delivery header.
            cta.sync();
            sendStoreHierDirect<kWidth, kTopK>(cta, args, bank, epoch, producer, overlap, previous);
        } else if (warp_id == 0) {
            sendStoreHierRelay<kWidth, kTopK>(warp, args, bank, producer, overlap);
        }
    }
}

template <int kWidth, int kTopK, typename Index, typename Weight, typename Join>
__device__ __forceinline__ StoreDispatchStatus sendStoreHierarchy(
    const StoreHierarchyBinding& binding, const StoreDispatchTransport& transport, const StoreDispatchWave& wave,
    const StoreDispatchInput& input, const StoreReceiveOutput& output, StoreDispatchShare share, uint64_t epoch,
    uint8_t* scratch_base, bool channel_return, bool ordered, bool overlap, Join join) {
    namespace hier = nccl_ep::ll;
    auto args = bindStoreHierarchy<Weight>(binding, transport);
    args.numTokens = input.token_count;
    args.inTopkIdx = input.experts;
    args.inTopkWeights = static_cast<const Weight*>(input.weights);
    auto cta = ncclCoopCta();
    auto warp = ncclCoopCoalesced(cta);
    const int tid = cta.thread_rank();
    const int warp_id = tid / warp.size();
    const int send_ctas = hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas);
    const int local_ctas = min(args.hier.numLogicalCtas, args.groupTokenCapacity);
    const size_t bank = (epoch & 1) * args.hier.controlBankStride;
    auto* staging = args.hier.buffer + hier::hierPayloadBank(args, bank) + args.sendOff;
    constexpr size_t kHeaderBytes = hier::get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(kTopK);
    using Forward = hier::HierForwardScratch<kTopK>;
    static_assert(sizeof(Forward) == storeHierForwardBytes(kTopK));
    static_assert(kHeaderBytes % alignof(Forward) == 0 && kStoreTmaAlignment % alignof(Forward) == 0);
    auto& scratch = *reinterpret_cast<Forward*>(scratch_base + kHeaderBytes);

    if (warp_id == 0) {
        for (int source = share.index * warp.size() + warp.thread_rank(); source < transport.ranks;
             source += share.count * warp.size()) {
            wave.source_info[source] = 0;
            if (output.rank_counts != nullptr) {
                output.rank_counts[source] = 0;
            }
        }
    }

    // Sparse direct messages can use the high end of the worker set for
    // independent local delivery while the low end posts the RDMA puts.
    // Checked waves retain route failure reporting. Ordered channel
    // Return needs no peer census, so an unmasked header matches Host.
    const bool use_host_header = ordered && input.expert_mask == nullptr;
    const bool direct = hier::hierUseDirect(args);
    const bool parallel_local = direct && args.numTokens > 0 && args.numTokens < send_ctas &&
                                args.numTokens <= share.count / 2;
    if (parallel_local && share.index >= share.count - args.numTokens) {
        const int token = share.index - (share.count - args.numTokens);
        if (use_host_header) {
            for (int i = tid; i < kHeaderBytes / sizeof(uint32_t); i += cta.size()) {
                reinterpret_cast<uint32_t*>(scratch_base)[i] = 0;
            }
            cta.sync();
            hier::hierMakeHeader<kTopK, Index>(cta, scratch_base, args, token);
        } else if (warp_id == 0) {
            writeStoreHierHeader<kTopK, Index, Weight>(warp, transport, input, scratch_base, token, nullptr);
        }
        cta.sync();
        hier::hierForward<kWidth, kTopK>(cta, scratch, args, bank, epoch + 1, args.currRank, scratch_base,
                                        input.tokens + size_t(token) * kWidth * sizeof(nv_bfloat16));
        hier::hierPublishDone(cta, args, bank, epoch + 1, args.currRank, token, args.numTokens);
    }
    // Channel Return signals every stripe, including empty ones. Only the
    // peer protocol needs a routing census to know how many signals to await.
    int* expected = channel_return ? nullptr : wave.expected;
    if (direct) {
        stageAndPostStoreHierarchy<kWidth, kTopK, Index, true>(
            cta, args, transport, input, share, bank, epoch, staging, expected, use_host_header, overlap);
    } else {
        stageAndPostStoreHierarchy<kWidth, kTopK, Index, false>(
            cta, args, transport, input, share, bank, epoch, staging, expected, use_host_header, overlap);
    }
    clearStoreReceiveOutput<NCCL_EP_LAYOUT_RANK_MAJOR>(transport, output, kTopK,
        size_t(share.index) * cta.size() + tid, size_t(share.count) * cta.size());
    // Match the Host prefix join. A checked Recv already acquires every
    // Dispatch worker when no cross-worker staging is needed.
    if (!join(parallel_local)) {
        return StoreDispatchStatus::GroupFailed;
    }
    if (!parallel_local) {
        const int count = args.numTokens >= send_ctas ? local_ctas : max(1, min(local_ctas, args.numTokens));
        for (int producer = (share.index + args.numTokens) % share.count; producer < count; producer += share.count) {
            for (int token = producer; token < args.numTokens; token += local_ctas) {
                hier::hierForward<kWidth, kTopK>(cta, scratch, args, bank, epoch + 1, args.currRank,
                    staging + size_t(token) * args.hier.slotBytes,
                    input.tokens + size_t(token) * kWidth * sizeof(nv_bfloat16));
            }
            hier::hierPublishDone(cta, args, bank, epoch + 1, args.currRank, producer, args.numTokens);
        }
    }
    return StoreDispatchStatus::Success;
}

// Poll only from the elected lane. Device calls propagate a timeout through
// the prepared handle so an application can recover without trapping the GPU.
template <typename Ready>
__device__ __forceinline__ bool waitStoreHierReady(const StoreDispatchTransport& transport, Ready ready) {
    const uint64_t start = clock64();
    unsigned misses = 0;
    while (!ready()) {
        if (storeChannelWaitFailed(transport, start, misses)) {
            if (!storeDispatchGroupFailed(transport)) {
                storeDispatchFail(transport, StoreDispatchStatus::Timeout);
            }
            return false;
        }
    }
    return true;
}

template <int kWidth, int kTopK, typename Coop, typename Weight>
__device__ __forceinline__ void forwardStoreHierRelay(
    Coop coop, nccl_ep::ll::HierForwardScratch<kTopK>& scratch, const StoreHierarchyArgs<Weight>& args,
    size_t bank, uint64_t epoch, int source, int producer, int consumed) {
    namespace hier = nccl_ep::ll;
    const int producers = hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas);
    const int capacity = nccl_ep::ceil_div(args.groupTokenCapacity, producers);
    const size_t task = hier::hierRelayTaskIndex(args, source, producer);
    const auto* message = args.hier.buffer + hier::hierPayloadBank(args, bank) + args.hier.relayOffset +
        (task * capacity + consumed) * args.hier.slotBytes;
    hier::hierForward<kWidth, kTopK>(coop, scratch, args, bank, epoch + 1, source, message,
                                    message + args.hier.headerBytes);
}

template <typename Coop, typename Weight>
__device__ __forceinline__ void completeStoreHierRelay(
    Coop coop, const StoreHierarchyArgs<Weight>& args, size_t bank, uint64_t epoch, int source,
    int producer, uint64_t publication) {
    namespace hier = nccl_ep::ll;
    if (coop.thread_rank() == 0) {
        auto net = hier::hierGin(args, producer, NCCL_GIN_RESOURCE_SHARING_GPU);
        net.resetSignal(args.hier.window, storeHierRelaySignal(args, bank, source, producer));
    }
    const uint64_t terminal = publication >> hier::kHierCountBits;
    const int count = terminal == hier::kHierDenseTerminal ? args.groupTokenCapacity :
        static_cast<int>(terminal - hier::kHierCountBias);
    const bool sparse = producer == 0 && count < hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas);
    hier::hierPublishDone(coop, args, bank, sparse ? hier::hierCountDone(epoch, count) : epoch + 1, source, producer);
}

// Visit sources and stripes in ascending order on every LSA rank. A receiver
// can own the relay that another receiver is waiting on, even for zero tokens.
template <int kWidth, int kTopK, typename Weight>
__device__ __forceinline__ StoreDispatchStatus receiveStoreHierRelay(
    ncclCoopCta cta, const StoreDispatchTransport& transport, const StoreHierarchyArgs<Weight>& args,
    nccl_ep::ll::HierForwardScratch<kTopK>& scratch, size_t bank, uint64_t epoch, int worker, int workers) {
    namespace hier = nccl_ep::ll;
    const int producers = hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas);
    const int active = min(producers, args.groupTokenCapacity);
    const auto lsa = ncclTeamLsa(*args.devComm);
    __shared__ hier::HierSourceControl control;
    __shared__ uint64_t shared_publication;
    for (int source = 0; source < args.numRanks; ++source) {
        if (ncclTeamRankIsMember(lsa, ncclTeamWorld(*args.devComm), source)) {
            continue;
        }
        int count = -1;
        int first = worker - source % workers;
        if (first < 0) {
            first += workers;
        }
        for (int producer = first; producer < active; producer += workers) {
            if (count < 0) {
                hier::HierSourceControl snapshot{-1, false};
                if (cta.thread_rank() == 0) {
                    snapshot = hier::hierReadSourceControl(ncclCoopThread(), args, bank, epoch, source);
                }
                const auto discovered = hier::hierBroadcastControl(cta, control, snapshot);
                if (discovered.direct) {
                    break;
                }
                count = discovered.count;
            }
            if (count >= 0 && producer >= max(1, count)) {
                break;
            }
            auto net = hier::hierGin(args, producer, NCCL_GIN_RESOURCE_SHARING_GPU);
            const size_t signal = storeHierRelaySignal(args, bank, source, producer);
            int consumed = 0;
            while (true) {
                uint64_t value = 0;
                if (cta.thread_rank() == 0) {
                    const bool success = waitStoreHierReady(transport, [&] {
                        value = net.readSignal(args.hier.window, signal);
                        if (uint32_t(value) > uint32_t(consumed) || value >> hier::kHierCountBits) {
                            return true;
                        }
                        value = 0;
                        if (hier::hierSendCtaComplete(args, bank, epoch, source, producer)) {
                            return true;
                        }
                        const int incoming = producer == 0 ? -1 :
                            hier::hierReadDoneCount(args, bank, epoch, source, nullptr);
                        return incoming >= 0 && producer >= max(1, incoming);
                    });
                    if (!success) {
                        value = UINT64_MAX;
                    }
                }
                const uint64_t publication = hier::hierBroadcastControl(cta, shared_publication, value);
                if (publication == UINT64_MAX) {
                    return StoreDispatchStatus::GroupFailed;
                }
                if (publication == 0) {
                    break;
                }
                for (; uint32_t(consumed) < uint32_t(publication); ++consumed) {
                    forwardStoreHierRelay<kWidth, kTopK>(cta, scratch, args, bank, epoch, source, producer, consumed);
                }
                if (publication >> hier::kHierCountBits) {
                    completeStoreHierRelay(cta, args, bank, epoch, source, producer, publication);
                    break;
                }
                cta.sync();
            }
        }
    }
    return StoreDispatchStatus::Success;
}

template <int kWidth, int kTopK, typename Weight>
__device__ __forceinline__ StoreDispatchStatus receiveStoreHierFinal(
    ncclCoopCta cta, const StoreDispatchTransport& transport, const StoreHierarchyArgs<Weight>& args,
    size_t bank, uint64_t epoch, int worker, int workers, unsigned rank_reciprocal) {
    namespace hier = nccl_ep::ll;
    auto warp = ncclCoopCoalesced(cta);
    const int warp_id = cta.thread_rank() / warp.size();
    const int warps = cta.size() / warp.size();
    const int local = min(args.hier.numLogicalCtas, args.groupTokenCapacity);
    const int remote = hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas);
    const auto lsa = ncclTeamLsa(*args.devComm);
    const auto rail = ncclTeamRail(*args.devComm);
    const int source_workers = min(workers, args.numRanks);
    // When there are fewer workers than sources, share is zero
    // and the first visit is the worker itself. Otherwise each CTA
    // visits one source and its share selects the producer stripes.
    const int share = storeQuotient(worker, args.numRanks, rank_reciprocal);
    const int first = worker - share * args.numRanks;
    for (int visit = first; visit < args.numRanks; visit += source_workers) {
        int source = visit + rail.rank * lsa.nRanks;
        if (source >= args.numRanks) {
            source -= args.numRanks;
        }
        int count = -1;
        // Only the first CTA of a source can take the cooperative
        // singleton path. Its warps must agree even on a timeout. Further
        // CTAs own just one source and acquire it per warp, as in Host.
        const bool singleton_owner = share == 0;
        if (singleton_owner ? cta.thread_rank() == 0 : warp.thread_rank() == 0) {
            waitStoreHierReady(transport, [&] {
                count = hier::hierReadDoneCount(args, bank, epoch, source, nullptr);
                return count >= 0;
            });
        }
        if (singleton_owner) {
            count = ncclCoopBcast(cta, count, 0);
        } else {
            warp.sync(); // Hand the leader's system acquire to the warp before shuffling.
            count = ncclCoopBcast(warp, count, 0);
        }
        if (count < 0) {
            return StoreDispatchStatus::GroupFailed;
        }
        if (count == 1 && share == 0) {
            hier::hierCopyFinalSingleton<kWidth, kTopK>(cta, args, bank, epoch + 1, source);
        } else if (count > 1) {
            // The rotation visits the local LSA team first.
            const int producers = visit < lsa.nRanks ? local : remote;
            const int shares = workers < args.numRanks ? 1 :
                1 + storeQuotient(workers - 1 - visit, args.numRanks, rank_reciprocal);
            bool success = true;
            for (int producer = share * warps + warp_id; producer < min(producers, count);
                 producer += shares * warps) {
                if (producer != 0 && warp.thread_rank() == 0) {
                    success = waitStoreHierReady(transport, [&] {
                        return hier::hierSendCtaComplete(args, bank, epoch, source, producer);
                    });
                }
                warp.sync();
                if (!__all_sync(kStoreWarpMask, success)) {
                    break;
                }
                hier::hierCopyFinalTokens<kWidth, kTopK>(warp, args, bank, epoch + 1, source, producer, producers, count);
            }
            // Every caller joins the CTA and reports failures before
            // clearing the control bank. Only another visit needs a
            // separate join before reusing CTA broadcast scratch.
            if (visit + source_workers >= args.numRanks) {
                return success ? StoreDispatchStatus::Success : StoreDispatchStatus::GroupFailed;
            }
            if (!__syncthreads_and(success)) {
                return StoreDispatchStatus::GroupFailed;
            }
            continue;
        }
        if (visit + source_workers < args.numRanks) {
            cta.sync();
        }
    }
    return StoreDispatchStatus::Success;
}

// The same task ownership as Host's round-robin receiver. Each lane polls
// one source/stripe. The warp executes the next runnable relay or final copy.
template <int kWidth, int kTopK, typename Weight>
__device__ __forceinline__ StoreDispatchStatus receiveStoreHierRoundRobin(
    ncclCoopCta cta, const StoreDispatchTransport& transport, const StoreHierarchyArgs<Weight>& args,
    uint8_t* scratch_base, size_t bank, uint64_t epoch, StoreDispatchShare share) {
    namespace hier = nccl_ep::ll;
    auto warp = ncclCoopCoalesced(cta);
    const int lane = warp.thread_rank();
    const int warp_id = cta.thread_rank() / warp.size();
    const int warps = cta.size() / warp.size();
    const int work = (share.index + lane * share.count) * warps + warp_id;
    const int source = work / args.hier.numLogicalCtas;
    const int producer = work % args.hier.numLogicalCtas;
    const bool remote = source < args.numRanks &&
        !ncclTeamRankIsMember(ncclTeamLsa(*args.devComm), ncclTeamWorld(*args.devComm), source);
    const int producers = remote ? hier::hierNumRdmaSendCtas(args.hier.numLogicalCtas) :
        min(args.hier.numLogicalCtas, args.groupTokenCapacity);
    const bool valid = source < args.numRanks && producer < min(producers, args.groupTokenCapacity);
    auto& scratch = reinterpret_cast<hier::HierForwardScratch<kTopK>*>(scratch_base)[warp_id];
    auto net = hier::hierGin(args, producer, NCCL_GIN_RESOURCE_SHARING_GPU);
    hier::HierReceiveTask task{source, producer, producers, -1, 0, 0, false, !valid || !remote, !valid};
    int cursor = 0;
    uint64_t start = clock64();
    unsigned misses = 0;
    while (true) {
        bool relay = false;
        bool final_ready = false;
        if (!task.finalDone) {
            if (task.sourceTokens < 0) {
                task.sourceTokens = hier::hierReadDoneCount(args, bank, epoch, source, &task.sourceDirect);
            }
            if (task.sourceTokens >= 0 && producer >= max(1, task.sourceTokens)) {
                task.finalDone = true;
            } else if (hier::hierSendCtaComplete(args, bank, epoch, source, producer)) {
                final_ready = true;
            } else if (!task.relayDone && !task.sourceDirect) {
                task.publication = net.readSignal(args.hier.window, storeHierRelaySignal(args, bank, source, producer));
                relay = uint32_t(task.publication) > uint32_t(task.consumed) || task.publication >> hier::kHierCountBits;
            }
        }
        if (!__any_sync(kStoreWarpMask, !task.finalDone)) {
            return StoreDispatchStatus::Success;
        }
        const unsigned available = __ballot_sync(kStoreWarpMask, relay || final_ready);
        if (available == 0) {
            if (__any_sync(kStoreWarpMask, lane == 0 && storeChannelWaitFailed(transport, start, misses))) {
                return StoreDispatchStatus::Timeout;
            }
            continue;
        }
        const unsigned candidates = available & (kStoreWarpMask << cursor);
        const int owner = __ffs(candidates ? candidates : available) - 1;
        // Carry the selected lane's acquire to every payload reader.
        warp.sync();
        const int src = ncclCoopBcast(warp, source, owner, false);
        const int stripe = ncclCoopBcast(warp, producer, owner, false);
        if (__shfl_sync(kStoreWarpMask, int(final_ready), owner)) {
            const int count = ncclCoopBcast(warp, task.sourceTokens, owner, false);
            const int stride = ncclCoopBcast(warp, producers, owner, false);
            const int limit = count < 0 ? args.groupTokenCapacity : count;
            if (limit == 1) {
                hier::hierCopyFinalSingleton<kWidth, kTopK>(warp, args, bank, epoch + 1, src);
            } else if (limit > 1) {
                hier::hierCopyFinalTokens<kWidth, kTopK>(warp, args, bank, epoch + 1, src, stripe, stride, limit);
            }
            if (lane == owner) {
                task.finalDone = true;
            }
        } else {
            const int consumed = ncclCoopBcast(warp, task.consumed, owner, false);
            const uint64_t publication = ncclCoopBcast(warp, task.publication, owner, false);
            if (uint32_t(consumed) < uint32_t(publication)) {
                forwardStoreHierRelay<kWidth, kTopK>(warp, scratch, args, bank, epoch, src, stripe, consumed);
                if (lane == owner) {
                    ++task.consumed;
                }
            } else {
                completeStoreHierRelay(warp, args, bank, epoch, src, stripe, publication);
                if (lane == owner) {
                    task.relayDone = true;
                }
            }
        }
        cursor = (owner + 1) % warp.size();
        start = clock64();
    }
}

template <int kWidth, int kTopK, typename Weight>
__device__ __forceinline__ StoreDispatchStatus receiveStoreHierarchy(
    const StoreHierarchyBinding& binding, const StoreDispatchTransport& transport, const StoreDispatchWave& wave,
    const StoreReceiveOutput& output, StoreDispatchShare share, uint64_t epoch, uint8_t* scratch_base) {
    namespace hier = nccl_ep::ll;
    auto args = bindStoreHierarchy<Weight>(binding, transport);
    args.outDataBuf = output.data;
    args.outSrcInfo = wave.source_info;
    args.outRecvRankCounter = output.rank_counts;
    args.outRecvTopkIdx = output.experts;
    args.outRecvTopkWeights = static_cast<Weight*>(output.weights);
    args.recvTopkIdxKind = output.expert_id_kind;
    const size_t bank = (epoch & 1) * args.hier.controlBankStride;
    auto cta = ncclCoopCta();
    if constexpr (kWidth == hier::hier_receive_policy::kHidden &&
                  (kTopK == hier::hier_receive_policy::kFirstTopk || kTopK == hier::hier_receive_policy::kSecondTopk)) {
        if (binding.round_robin && args.numRanks * args.hier.numLogicalCtas <= share.count * cta.size()) {
            return receiveStoreHierRoundRobin<kWidth, kTopK>(cta, transport, args, scratch_base, bank, epoch, share);
        }
    }
    // A whole-role call can have only one worker. It drains relay traffic
    // before copying any final slots whose completion depends on that traffic.
    const bool small = transport.capacity <= hier::hierDirectCutoff(args.hier.numLogicalCtas);
    const int relay = max(1, small ? share.count / 2 : hier::hierNumRdmaSendCtas(share.count));
    if (share.index < relay) {
        auto& scratch = *reinterpret_cast<hier::HierForwardScratch<kTopK>*>(scratch_base);
        const auto status = receiveStoreHierRelay<kWidth, kTopK>(
            cta, transport, args, scratch, bank, epoch, share.index, relay);
        if (status != StoreDispatchStatus::Success || share.count > 1) {
            return status;
        }
    }
    const int offset = share.count > 1 ? relay : 0;
    return receiveStoreHierFinal<kWidth, kTopK>(cta, transport, args, bank, epoch,
                                                share.index - offset, share.count - offset, binding.rank_reciprocal);
}

// Producer zero has a truncated generation in the sparse representation.
// The last Recv worker clears it after all local receivers finish, before
// any peer can reuse the bank.
__device__ __forceinline__ void clearStoreHierDone(const StoreHierarchyBinding& binding, uint64_t epoch, int ranks, int lane) {
    const auto& hier = binding.resources;
    const size_t bank = (epoch & 1) * hier.controlBankStride;
    auto* done = reinterpret_cast<uint64_t*>(hier.buffer + bank + hier.doneOffset);
    for (int source = lane; source < ranks; source += kWarpSize) {
        st_relaxed_sys_global(done + size_t(source) * hier.numLogicalCtas, uint64_t{0});
    }
    if (lane < ranks) {
        memory_fence_release_sys();
    }
    __syncwarp();
}

} // namespace nccl_ep::device_api::ll
