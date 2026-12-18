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
