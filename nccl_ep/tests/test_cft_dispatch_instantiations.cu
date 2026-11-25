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

// Unquantized two-byte tokens, exactly as main instantiates them. Arguments
// after the shape: zero-copy output, counted payload, token-mask words.
#define CFT_LSA_INSTANTIATION(name, weight, hidden, topk, dtype, zero_copy, counted, mask_words) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<weight> p) { \
        dispatch_kernel_impl_cft_rm_lsa<weight, hidden, topk, int32_t, dtype, zero_copy, counted, mask_words>(p); \
    }
CFT_LSA_INSTANTIATION(cft_bf16_top8_zc_uncounted, float, 7168, 8, ncclBfloat16, true, false, 8)
CFT_LSA_INSTANTIATION(cft_bf16_top8_staged_counted, float, 7168, 8, ncclBfloat16, false, true, 8)
#undef CFT_LSA_INSTANTIATION

// Forwarded scales: token and scale rows are opaque bytes. The last argument is
// the scale row in bytes (scales per token times the scale element size).
#define CFT_FWD_INSTANTIATION(name, weight, hidden, topk, dtype, zero_copy, counted, mask_words, scale_bytes) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<weight> p) { \
        dispatch_kernel_impl_cft_rm_lsa<weight, hidden, topk, int32_t, dtype, zero_copy, counted, mask_words, \
                                        NCCL_EP_DISP_QUANT_FWD, scale_bytes>(p); \
    }
// DeepSeek V3: FP8 with 56 FP32 scales (224 B).
CFT_FWD_INSTANTIATION(cft_fp8_v3_zc_counted, float, 7168, 8, ncclFloat8e4m3, true, true, 8, 224)
CFT_FWD_INSTANTIATION(cft_fp8_v3_zc_uncounted, float, 7168, 8, ncclFloat8e4m3, true, false, 1, 224)
CFT_FWD_INSTANTIATION(cft_fp8_v3_staged_counted, float, 7168, 8, ncclFloat8e4m3, false, true, 8, 224)
CFT_FWD_INSTANTIATION(cft_fp8_v3_staged_uncounted, float, 7168, 8, ncclFloat8e4m3, false, false, 8, 224)
// MXFP8 (DeepSeek V4): 224 or 160 uint8 scales, top-6.
CFT_FWD_INSTANTIATION(cft_mxfp8_top6_zc_counted, float, 7168, 6, ncclFloat8e4m3, true, true, 8, 224)
CFT_FWD_INSTANTIATION(cft_mxfp8_top6_zc_uncounted, float, 5120, 6, ncclFloat8e4m3, true, false, 1, 160)
// Packed NVFP4 (fp4x2) and its BF16 byte view: 1024 or 256 uint8 scales, top-16.
CFT_FWD_INSTANTIATION(cft_nvfp4_top16_zc_counted, float, 8192, 16, ncclFloat4x2, true, true, 8, 1024)
CFT_FWD_INSTANTIATION(cft_nvfp4_top16_zc_uncounted, float, 8192, 16, ncclFloat4x2, true, false, 8, 1024)
CFT_FWD_INSTANTIATION(cft_nvfp4_view_top16_zc_uncounted, float, 1024, 16, ncclBfloat16, true, false, 1, 256)
CFT_FWD_INSTANTIATION(cft_nvfp4_top16_staged_uncounted, float, 8192, 16, ncclFloat4x2, false, false, 8, 1024)
// Any other wire: FP16 tokens with a 16-byte scale row.
CFT_FWD_INSTANTIATION(cft_fp16_top8_zc_uncounted, float, 4096, 8, ncclFloat16, true, false, 8, 16)
// BF16 routing weights.
CFT_FWD_INSTANTIATION(cft_bf16w_fp8_v3_zc_counted, __nv_bfloat16, 7168, 8, ncclFloat8e4m3, true, true, 8, 224)
CFT_FWD_INSTANTIATION(cft_bf16w_nvfp4_top16_zc_uncounted, __nv_bfloat16, 8192, 16, ncclFloat4x2, true, false, 8, 1024)
#undef CFT_FWD_INSTANTIATION
