/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "device/ll/ll_combine_cft_lsa.cuh"

#if defined(__CUDA_ARCH__) && !NCCL_EP_CFT_DEVICE_SUPPORTED
#error "CFT combine instantiation requires a CFT-supported device target and NCCL 2.32 or newer headers"
#endif

// Compile a representative CFT JIT specialization without launching it.
extern "C" __launch_bounds__(1024, 1)
__global__ void cft_combine_bf16_top4(const __grid_constant__ nccl_ep::ll::combine_kernel_args_t<float> p) {
    nccl_ep::ll::combine_kernel_impl_cft_rm_lsa<1024, 4, 4, int64_t, ncclBfloat16>(p);
}

// The rank-ready arrival program (NCCL_EP_COMBINE_LSA=cft_rank_ready).
extern "C" __launch_bounds__(1024, 1)
__global__ void cft_combine_bf16_top4_rank_ready(
    const __grid_constant__ nccl_ep::ll::combine_kernel_args_t<float> p) {
    nccl_ep::ll::combine_kernel_impl_cft_rm_lsa<1024, 4, 4, int64_t, ncclBfloat16, float, false>(p);
}

// Send staging shapes, each checked by the staging static_asserts. Counted
// payload sends rows of whole 3 KiB stages (H3072, H6144), a 1 KiB tail
// (H5120) and a 2 KiB tail (H7168, H16384); rank-ready sends 2 KiB tiles.
#define CFT_COMBINE_INSTANTIATION(name, hidden, dtype, counted) \
    extern "C" __launch_bounds__(1024, 1) __global__ void name( \
        const __grid_constant__ nccl_ep::ll::combine_kernel_args_t<float> p) { \
        nccl_ep::ll::combine_kernel_impl_cft_rm_lsa<hidden, 8, 4, int64_t, dtype, float, counted>(p); \
    }

CFT_COMBINE_INSTANTIATION(cft_combine_counted_bf16_h3072_top8, 3072, ncclBfloat16, true)
CFT_COMBINE_INSTANTIATION(cft_combine_counted_bf16_h5120_top8, 5120, ncclBfloat16, true)
CFT_COMBINE_INSTANTIATION(cft_combine_counted_bf16_h6144_top8, 6144, ncclBfloat16, true)
CFT_COMBINE_INSTANTIATION(cft_combine_counted_bf16_h7168_top8, 7168, ncclBfloat16, true)
CFT_COMBINE_INSTANTIATION(cft_combine_counted_bf16_h16384_top8, 16384, ncclBfloat16, true)
CFT_COMBINE_INSTANTIATION(cft_combine_counted_fp16_h16384_top8, 16384, ncclFloat16, true)
CFT_COMBINE_INSTANTIATION(cft_combine_ready_bf16_h7168_top8, 7168, ncclBfloat16, false)
CFT_COMBINE_INSTANTIATION(cft_combine_ready_bf16_h16384_top8, 16384, ncclBfloat16, false)

#undef CFT_COMBINE_INSTANTIATION
