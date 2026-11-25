/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Compile-only regression matrix. Build with the production CFT device flags
// and include paths, targeting a supported architecture (for example sm_100a).
// These entry points intentionally have no launcher: native template compilation
// catches failures that selector/string-generation tests cannot, while public
// API GPU tests separately validate actual launch geometry and output contents.
#include "device/ll/ll_dispatch_cft_lsa.cuh"

using namespace nccl_ep::ll;

#if defined(__CUDA_ARCH__) && !NCCL_EP_CFT_DEVICE_SUPPORTED
#error "CFT dispatch instantiation tests require a CFT-supported device target"
#endif

// Arguments after the shape: zero-copy output, token-mask words, then the
// forwarded scale row in bytes (0 = unquantized). The launch geometry is a compile fixture, not
// a tuning policy: 32 warps in groups of 8, 16 ranks with 32 local experts and
// one receive lane per expert, both phases.
#define CFT_LSA_GEOMETRY(ranks, local_experts) \
    32, ranks, local_experts, 8, LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_LOCAL
#define CFT_LSA_INSTANTIATION(name, weight, hidden, topk, dtype, zero_copy, mask_words) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<weight> p) { \
        dispatch_kernel_impl_cft_rm_lsa<weight, hidden, topk, int32_t, dtype, zero_copy, mask_words, \
                                        CFT_LSA_GEOMETRY(16, 32)>(p); \
    }
#define CFT_FWD_INSTANTIATION(name, weight, hidden, topk, dtype, zero_copy, mask_words, scale_bytes) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<weight> p) { \
        dispatch_kernel_impl_cft_rm_lsa<weight, hidden, topk, int32_t, dtype, zero_copy, mask_words, \
                                        CFT_LSA_GEOMETRY(16, 32), NCCL_EP_DISP_QUANT_FWD, scale_bytes>(p); \
    }

// Unquantized two-byte tokens, as on main.
CFT_LSA_INSTANTIATION(cft_bf16_top8_zc, float, 7168, 8, ncclBfloat16, true, 8)
CFT_LSA_INSTANTIATION(cft_bf16_top8_staged_mask8, float, 7168, 8, ncclBfloat16, false, 8)
// DeepSeek V3: FP8 with 56 FP32 scales (224 B).
CFT_FWD_INSTANTIATION(cft_fp8_v3_zc_mask8, float, 7168, 8, ncclFloat8e4m3, true, 8, 224)
CFT_FWD_INSTANTIATION(cft_fp8_v3_zc_mask1, float, 7168, 8, ncclFloat8e4m3, true, 1, 224)
CFT_FWD_INSTANTIATION(cft_fp8_v3_staged_mask8, float, 7168, 8, ncclFloat8e4m3, false, 8, 224)
CFT_FWD_INSTANTIATION(cft_fp8_v3_zc_mask2, float, 7168, 8, ncclFloat8e4m3, true, 2, 224)
CFT_FWD_INSTANTIATION(cft_fp8_v3_staged_mask4, float, 7168, 8, ncclFloat8e4m3, false, 4, 224)
// MXFP8 (DeepSeek V4): 224 or 160 uint8 scales, top-6.
CFT_FWD_INSTANTIATION(cft_mxfp8_top6_zc_mask8, float, 7168, 6, ncclFloat8e4m3, true, 8, 224)
CFT_FWD_INSTANTIATION(cft_mxfp8_top6_zc_mask1, float, 5120, 6, ncclFloat8e4m3, true, 1, 160)
// Packed NVFP4 (fp4x2) and its BF16 byte view: 1024 or 256 uint8 scales, top-16.
CFT_FWD_INSTANTIATION(cft_nvfp4_top16_zc_mask8, float, 8192, 16, ncclFloat4x2, true, 8, 1024)
CFT_FWD_INSTANTIATION(cft_nvfp4_view_top16_zc_mask1, float, 1024, 16, ncclBfloat16, true, 1, 256)
CFT_FWD_INSTANTIATION(cft_nvfp4_top16_staged_mask8, float, 8192, 16, ncclFloat4x2, false, 8, 1024)
// Any other wire: FP16 tokens with a 16-byte scale row.
CFT_FWD_INSTANTIATION(cft_fp16_top8_zc_mask8, float, 4096, 8, ncclFloat16, true, 8, 16)
// BF16 routing weights.
CFT_FWD_INSTANTIATION(cft_bf16w_fp8_v3_zc_mask8, __nv_bfloat16, 7168, 8, ncclFloat8e4m3, true, 8, 224)
CFT_FWD_INSTANTIATION(cft_bf16w_nvfp4_top16_zc_mask8, __nv_bfloat16, 8192, 16, ncclFloat4x2, true, 8, 1024)
#undef CFT_FWD_INSTANTIATION
#undef CFT_LSA_INSTANTIATION

// Rank teams beyond one NVL72 domain (the routing state follows the rank template).
#define CFT_LSA_RANKS_INSTANTIATION(name, ranks, local_experts, mask_words) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa<float, 7168, 8, int32_t, ncclFloat8e4m3, true, mask_words, \
                                        32, ranks, local_experts, 8, \
                                        LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, NCCL_EP_EXPERT_ID_LOCAL, \
                                        NCCL_EP_DISP_QUANT_FWD, 224>(p); \
    }
CFT_LSA_RANKS_INSTANTIATION(cft_ranks128_fp8, 128, 2, 1)
CFT_LSA_RANKS_INSTANTIATION(cft_ranks512_fp8, 512, 1, 8)
#undef CFT_LSA_RANKS_INSTANTIATION
#undef CFT_LSA_GEOMETRY
