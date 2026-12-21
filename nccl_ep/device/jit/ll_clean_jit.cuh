/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include "device/ll_ep_adapter.cuh"
#include "device/jit/jit_runtime.hpp"

#include <cstdio>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>

namespace nccl_ep {
namespace ll {
namespace jit {

constexpr const char* kLlCleanJitEntryName = "nccl_ep_jit_ll_clean_kernel";
constexpr int kLlCleanNumThreads = 256;

inline std::string ll_clean_jit_source() {
    std::ostringstream src;
    src << "#include \"device/ll_ep.cuh\"\n"
        << "#include \"device/ll_ep_adapter.cuh\"\n"
        << "\n"
        << "extern \"C\" __launch_bounds__(" << kLlCleanNumThreads << ", 1)\n"
        << "__global__ void " << kLlCleanJitEntryName << "(\n"
        << "    const __grid_constant__ nccl_ep::ll::clean_low_latency_buffer_kernel_args_t p) {\n"
        << "  nccl_ep::ll::clean_low_latency_buffer_kernel_impl<" << kLlCleanNumThreads << ">(\n"
        << "      p.clean_0, p.num_clean_int_0,\n"
        << "      p.clean_1, p.num_clean_int_1,\n"
        << "      p.rankMask,\n"
        << "      p.syncBuffer, p.syncWindow,\n"
        << "      p.devComm, p.barrierSignalBase, p.timeoutCycles,\n"
        << "      p.lamport);\n"
        << "}\n";
    return src.str();
}

inline ::nccl_ep::jit::JitKernelVariant ll_clean_variant(unsigned int device_sm, bool nucs) {
    static const int variant_identity = 0;

    ::nccl_ep::jit::JitKernelVariant variant;
    variant.kernel_family = "ll_clean";
    variant.entry_name = kLlCleanJitEntryName;
    variant.identity = &variant_identity;
    variant.runtime_key = ::nccl_ep::jit::kRuntimeKeySeed;
    variant.device_sm = static_cast<int>(device_sm);
    variant.propagate_cache_errors = true;
    variant.num_blocks = 1;
    variant.block_dim = kLlCleanNumThreads;
    variant.dynamic_smem_bytes = 0;
    variant.nucs = nucs;
    variant.cooperative = true;
    variant.cluster_dim_x = 1;

    return variant;
}

inline ncclResult_t ll_clean_jit_result(::nccl_ep::jit::JitKernelStatus status, const std::string& error) {
    if (status != ::nccl_ep::jit::JitKernelStatus::kLaunched) {
        std::fprintf(stderr, "[nccl_ep jit] LL clean JIT failure: %s%s%s\n",
                     ::nccl_ep::jit::jit_kernel_status_name(status), error.empty() ? "" : ": ",
                     error.c_str());
        return ncclInternalError;
    }
    return ncclSuccess;
}

inline ncclResult_t preload_ll_clean_low_latency_buffer(unsigned int device_sm, bool nucs) {
    auto variant = ll_clean_variant(device_sm, nucs);
    const std::string source = ll_clean_jit_source();
    variant.variant_name = "ll_clean";
    variant.source = source;
    std::string error;
    const auto status = ::nccl_ep::jit::preload_jit_kernel(variant, &error);
    return ll_clean_jit_result(status, error);
}

inline ncclResult_t launch_ll_clean_low_latency_buffer(
    const clean_low_latency_buffer_kernel_args_t& args,
    unsigned int device_sm,
    cudaStream_t stream,
    bool nucs) {
    auto variant = ll_clean_variant(device_sm, nucs);
    std::string error;
    auto status = ::nccl_ep::jit::launch_jit_kernel_cached(variant,
        const_cast<clean_low_latency_buffer_kernel_args_t*>(&args), 0, stream, &error);
    if (status == ::nccl_ep::jit::JitKernelStatus::kDisabled) {
        const std::string source = ll_clean_jit_source();
        variant.variant_name = "ll_clean";
        variant.source = source;
        status = ::nccl_ep::jit::launch_jit_kernel(variant,
            const_cast<clean_low_latency_buffer_kernel_args_t*>(&args), stream, &error);
    }
    return ll_clean_jit_result(status, error);
}

inline ncclResult_t launch_ll_comm_barrier(const comm_barrier_kernel_args_t& args, cudaStream_t stream) {
    static const int variant_identity = 0;
    static const std::string source =
        "#include \"device/ll_ep.cuh\"\n"
        "#include \"device/ll_ep_adapter.cuh\"\n"
        "extern \"C\" __launch_bounds__(128, 1)\n"
        "__global__ void nccl_ep_jit_ll_comm_barrier_kernel(\n"
        "    const __grid_constant__ nccl_ep::ll::comm_barrier_kernel_args_t p) {\n"
        "  nccl_ep::ll::comm_barrier_kernel_impl(p.devComm, p.useGin, p.timeoutCycles, p.timedOut);\n"
        "}\n";
    ::nccl_ep::jit::JitKernelVariant variant;
    variant.kernel_family = "ll_comm_barrier";
    variant.variant_name = "ll_comm_barrier";
    variant.source = source;
    variant.entry_name = "nccl_ep_jit_ll_comm_barrier_kernel";
    variant.identity = &variant_identity;
    variant.runtime_key = ::nccl_ep::jit::kRuntimeKeySeed;
    variant.num_blocks = 1;
    variant.block_dim = 128;

    std::string error;
    const auto status = ::nccl_ep::jit::launch_jit_kernel(
        variant, const_cast<comm_barrier_kernel_args_t*>(&args), stream, &error);
    if (status != ::nccl_ep::jit::JitKernelStatus::kLaunched) {
        std::fprintf(stderr, "[nccl_ep jit] LL comm barrier JIT launch failure: %s%s%s\n",
                     ::nccl_ep::jit::jit_kernel_status_name(status), error.empty() ? "" : ": ",
                     error.empty() ? "" : error.c_str());
        return ncclInternalError;
    }
    return ncclSuccess;
}

} // namespace jit
} // namespace ll
} // namespace nccl_ep
