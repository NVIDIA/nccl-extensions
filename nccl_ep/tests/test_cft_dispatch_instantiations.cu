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
#include "device/ll/ll_combine_lsa.cuh"

using namespace nccl_ep::ll;

#if defined(__CUDA_ARCH__) && !NCCL_EP_CFT_DEVICE_SUPPORTED
#error "CFT dispatch instantiation tests require a CFT-supported device target and NCCL 2.32 or newer headers"
#endif

static_assert(lsaCftWireHeaderBytes<1, false>() ==
                  get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(1));
static_assert(lsaCftWireHeaderBytes<4, false>() ==
                  get_dispatch_hdr_sz<NCCL_EP_LAYOUT_RANK_MAJOR>(4));
static_assert(lsaCftWireHeaderBytes<16, false>() == 144);
static_assert(lsaCftWireHeaderBytes<31, false>() == 256);
static_assert(lsaCftWireHeaderBytes<6, true>() == 48);
static_assert(lsaCftWireHeaderBytes<7, true>() == 48);
static_assert(lsaCftWireHeaderBytes<8, true>() == 64);
static_assert(lsaCftWireHeaderBytes<16, true>() == 112);
static_assert(lsaCftWireHeaderBytes<1, true>() == 16);

// Scale row in bytes for the fixtures below (the library takes it from the
// call): FP8 with FP32 scales per 128 values or uint8 per 32, NVFP4 with one
// uint8 per 16 values (fp4x2 bytes hold two values, a BF16 view element four).
template <ncclEpDispQuant_t kRecipe, ncclDataType_t kDtype, typename ScaleT>
constexpr int kFixtureScaleBytes(int hidden) {
    if constexpr (kRecipe != NCCL_EP_DISP_QUANT_FWD) {
        return 0;
    } else if constexpr (kDtype == ncclFloat8e4m3) {
        return std::is_same_v<ScaleT, float> ? hidden / 128 * 4 : hidden / 32;
    } else {
        return hidden * (kDtype == ncclBfloat16 ? 4 : 2) / 16;
    }
}
#define CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type) kFixtureScaleBytes<recipe, dtype, scale_type>(hidden)
static_assert(CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, 7168, ncclFloat8e4m3, float) == 224);
static_assert(CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, 5120, ncclFloat8e4m3, uint8_t) == 160);
static_assert(CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, 8192, ncclFloat4x2, uint8_t) == 1024);
static_assert(CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, 1024, ncclBfloat16, uint8_t) == 256);

// Generic CFT uses the ordinary rank-major routing header, including top-k16.
// The 32-warp/8-warp-group template is a compile fixture, not a tuning policy.
#define CFT_GENERIC_VARIANT(name, recipe, hidden, topk, dtype, scale_type, zero_copy, mask_words) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, dtype, \
            zero_copy, false, mask_words, \
            32, 16, 32, 8, 32, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_LOCAL, 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, false, false, 1, recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }
#define CFT_GENERIC_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type) \
    CFT_GENERIC_VARIANT(name, recipe, hidden, topk, dtype, scale_type, true, 1)

// Token masks of two and four words (65 to 256 tokens of a call per CTA).
CFT_GENERIC_VARIANT(cft_generic_fp8_fp32_top8_mask2, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float, true, 2)
CFT_GENERIC_VARIANT(cft_generic_fp8_fp32_top8_staged_mask4, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float, false, 4)
CFT_GENERIC_INSTANTIATION(cft_generic_bf16_top1, NCCL_EP_DISP_QUANT_NONE,
                          4096, 1, ncclBfloat16, uint8_t)
CFT_GENERIC_INSTANTIATION(cft_generic_bf16_top2, NCCL_EP_DISP_QUANT_NONE,
                          4096, 2, ncclBfloat16, uint8_t)
CFT_GENERIC_INSTANTIATION(cft_generic_bf16_top4, NCCL_EP_DISP_QUANT_NONE,
                          4096, 4, ncclBfloat16, uint8_t)
CFT_GENERIC_INSTANTIATION(cft_generic_bf16_top16, NCCL_EP_DISP_QUANT_NONE,
                          4096, 16, ncclBfloat16, uint8_t)
CFT_GENERIC_INSTANTIATION(cft_generic_fp16_top16, NCCL_EP_DISP_QUANT_NONE,
                          4096, 16, ncclFloat16, uint8_t)
CFT_GENERIC_INSTANTIATION(cft_generic_mxfp8_top16, NCCL_EP_DISP_QUANT_FWD,
                          4096, 16, ncclFloat8e4m3, uint8_t)
CFT_GENERIC_INSTANTIATION(cft_generic_fp8_fp32_top16, NCCL_EP_DISP_QUANT_FWD,
                          4096, 16, ncclFloat8e4m3, float)
// Logical hidden4096 is 2048 packed bytes, represented by1024 BF16-view
// elements or2048 fp4x2 elements. Both have256 forwarded uint8 scale bytes.
CFT_GENERIC_INSTANTIATION(cft_generic_nvfp4_bf16_view_top16, NCCL_EP_DISP_QUANT_FWD,
                          1024, 16, ncclBfloat16, uint8_t)
CFT_GENERIC_INSTANTIATION(cft_generic_nvfp4_fp4x2_top16, NCCL_EP_DISP_QUANT_FWD,
                          2048, 16, ncclFloat4x2, uint8_t)
// Staged output (combined header and payload message) with eight mask words.
CFT_GENERIC_VARIANT(cft_generic_staged_bf16_top8, NCCL_EP_DISP_QUANT_NONE,
                    7168, 8, ncclBfloat16, uint8_t, false, 8)
CFT_GENERIC_VARIANT(cft_generic_staged_fp8_fp32_top8, NCCL_EP_DISP_QUANT_FWD,
                    7168, 8, ncclFloat8e4m3, float, false, 8)

#undef CFT_GENERIC_INSTANTIATION
#undef CFT_GENERIC_VARIANT

// Staged BF16 output with the rows of the source ranks back to back (LlFlatPlacement).
#define CFT_FLAT_INSTANTIATION(name, placement) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            7168, 8, int32_t, ncclBfloat16, \
            false, false, 8, \
            32, 16, 32, 8, 32, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_LOCAL, 1, nccl_ep::ll::LlFlatPlacement::placement, false, false, 0, false, false, 1, \
            NCCL_EP_DISP_QUANT_NONE, 0>(p); \
    }

CFT_FLAT_INSTANTIATION(cft_flat_prefix_bf16_top8, kPrefix)
CFT_FLAT_INSTANTIATION(cft_flat_atomic_bf16_top8, kAtomic)
// The compact rank-major output: the rank's own tokens are staged like a peer's.
CFT_FLAT_INSTANTIATION(cft_rank_order_bf16_top8, kRankOrder)

#undef CFT_FLAT_INSTANTIATION

// Keep the existing compact DeepSeek template families in the same compile
// check. Their wire headers remain48/64 bytes and their payloads remain7392.
#define CFT_COMPACT_INSTANTIATION(name, topk, local_experts, scale_type) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            7168, topk, int32_t, ncclFloat8e4m3, \
            true, true, 1, \
            8, 8, local_experts, 1, 1, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_LOCAL, 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, false, false, 1, NCCL_EP_DISP_QUANT_FWD, \
            CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, 7168, ncclFloat8e4m3, scale_type)>(p); \
    }

CFT_COMPACT_INSTANTIATION(cft_compact_v3, 8, 32, float)
CFT_COMPACT_INSTANTIATION(cft_compact_v4_pro, 6, 48, uint8_t)

#undef CFT_COMPACT_INSTANTIATION

// V4-Flash forwards 5120 value bytes plus 160 scale bytes. Exercise the
// generic-sized counted payload, tiny-grid path, eight-row receive warps and
// empty-source specialization with actual CUDA template instantiation.

#define CFT_FLASH_INSTANTIATION(name, group_warps, tiny, rows, empty) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            5120, 6, int32_t, ncclFloat8e4m3, \
            true, true, 1, \
            8, 8, 48, group_warps, 1, tiny, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_LOCAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, empty, false, 0, false, false, 1, NCCL_EP_DISP_QUANT_FWD, 160>(p); \
    }

CFT_FLASH_INSTANTIATION(cft_compact_v4_flash, 1, 0, 1, false)
CFT_FLASH_INSTANTIATION(cft_compact_v4_flash_tiny, 1, 1, 1, false)
CFT_FLASH_INSTANTIATION(cft_compact_v4_flash_rows8, 8, 0, 8, false)
CFT_FLASH_INSTANTIATION(cft_compact_v4_flash_empty, 1, 0, 1, true)

#undef CFT_FLASH_INSTANTIATION

// Mixed operations: ranks choose the compact counted or the general kernel
// from their own token count, so each receive path also decodes the other
// kernel's routing header and completion rule (kCftMixedSources, the last
// template argument). General kernel with a possible compact peer:
#define CFT_MIXED_GENERAL_INSTANTIATION(name, hidden, topk, local_experts, scale_type) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, ncclFloat8e4m3, \
            true, false, 1, \
            32, 8, local_experts, 8, local_experts, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_LOCAL, 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, true, false, 1, NCCL_EP_DISP_QUANT_FWD, \
            CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, hidden, ncclFloat8e4m3, scale_type)>(p); \
    }

CFT_MIXED_GENERAL_INSTANTIATION(cft_mixed_general_v3, 7168, 8, 32, float)
CFT_MIXED_GENERAL_INSTANTIATION(cft_mixed_general_v4_pro, 7168, 6, 48, uint8_t)
CFT_MIXED_GENERAL_INSTANTIATION(cft_mixed_general_v4_flash, 5120, 6, 48, uint8_t)

#undef CFT_MIXED_GENERAL_INSTANTIATION

// Compact counted kernel with a possible general peer: one and eight rows per
// receive warp, tail-fill CTAs, and the empty-source control CTA.
#define CFT_MIXED_COMPACT_INSTANTIATION(name, hidden, topk, local_experts, scale_type, group_warps, rows, empty, fill) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, ncclFloat8e4m3, \
            true, true, 1, \
            8, 8, local_experts, group_warps, 1, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_LOCAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, empty, false, fill, true, false, 1, NCCL_EP_DISP_QUANT_FWD, \
            CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, hidden, ncclFloat8e4m3, scale_type)>(p); \
    }

CFT_MIXED_COMPACT_INSTANTIATION(cft_mixed_compact_v3, 7168, 8, 32, float, 1, 1, false, 0)
CFT_MIXED_COMPACT_INSTANTIATION(cft_mixed_compact_v3_rows8_fill, 7168, 8, 32, float, 8, 8, false, 64)
CFT_MIXED_COMPACT_INSTANTIATION(cft_mixed_compact_v4_pro_rows4, 7168, 6, 48, uint8_t, 4, 4, false, 16)
CFT_MIXED_COMPACT_INSTANTIATION(cft_mixed_compact_v4_flash_empty, 5120, 6, 48, uint8_t, 1, 1, true, 0)
CFT_MIXED_COMPACT_INSTANTIATION(cft_mixed_compact_v4_flash_empty_fill, 5120, 6, 48, uint8_t, 1, 1, true, 64)

#undef CFT_MIXED_COMPACT_INSTANTIATION

// Compact counted kernel for counted sources only, the default (mixed sources
// not requested): with and without tail-fill CTAs, and the empty-source
// control CTA.
#define CFT_SINGLE_COMPACT_INSTANTIATION(name, hidden, topk, local_experts, scale_type, group_warps, rows, empty, fill) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, ncclFloat8e4m3, \
            true, true, 1, \
            8, 8, local_experts, group_warps, 1, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_LOCAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, empty, false, fill, false, false, 1, NCCL_EP_DISP_QUANT_FWD, \
            CFT_SCALE_BYTES(NCCL_EP_DISP_QUANT_FWD, hidden, ncclFloat8e4m3, scale_type)>(p); \
    }

CFT_SINGLE_COMPACT_INSTANTIATION(cft_single_compact_v3, 7168, 8, 32, float, 1, 1, false, 0)
CFT_SINGLE_COMPACT_INSTANTIATION(cft_single_compact_v3_rows8_fill, 7168, 8, 32, float, 8, 8, false, 64)
CFT_SINGLE_COMPACT_INSTANTIATION(cft_single_compact_v4_pro_rows4_fill, 7168, 6, 48, uint8_t, 4, 4, false, 16)
CFT_SINGLE_COMPACT_INSTANTIATION(cft_single_compact_v4_flash_empty_fill, 5120, 6, 48, uint8_t, 1, 1, true, 64)

#undef CFT_SINGLE_COMPACT_INSTANTIATION

// The compact counted kernel is not tied to one model: any top-k up to 16,
// every payload form of the LSA-CFT kernel, any rank count. These are built
// to receive from a general-kernel peer as well (the last template
// argument), as with NCCL_EP_LL_CFT_MIXED_SOURCES=1. Arguments after the
// shape: warps per receive group, exact tiny grid (0 = none), rows per
// receive warp, empty source, scalar unused-row fill, tail-fill CTAs.
#define CFT_COMPACT_SHAPE_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts, \
                                        group_warps, tiny, rows, empty, scalar_tail, fill) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, dtype, \
            true, true, 1, \
            8, ranks, local_experts, group_warps, 1, tiny, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, empty, scalar_tail, fill, true, false, 1, recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }

// 16K-hidden NVFP4 (8192 packed bytes, 1024 scale bytes), top-16, 512 experts on 16 ranks.
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_one, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                16, 32, 1, 1, 1, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_tiny4, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                16, 32, 2, 4, 1, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_rows4_fill, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                16, 32, 8, 0, 4, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_rows4_nofill, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                16, 32, 8, 0, 4, false, false, 0)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_scalar_tail, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                16, 32, 1, 0, 1, false, true, 16)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_empty, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                16, 32, 1, 0, 1, true, false, 64)
// The NVFP4 BF16 byte view of the same rows.
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_view_top16, NCCL_EP_DISP_QUANT_FWD, 4096, 16, ncclBfloat16, uint8_t,
                                16, 32, 8, 0, 4, false, false, 64)
// Unquantized BF16 and FP16 tokens.
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_bf16_top8, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t,
                                8, 32, 8, 0, 8, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_bf16_top8_tiny1, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t,
                                8, 32, 1, 1, 1, false, false, 0)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp16_top16, NCCL_EP_DISP_QUANT_NONE, 4096, 16, ncclFloat16, uint8_t,
                                64, 8, 8, 0, 4, false, false, 16)
// Other top-k values: scalar, 8-byte and 16-byte unused-row fills; one, two, four and eight rows per warp.
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp8_top1, NCCL_EP_DISP_QUANT_FWD, 7168, 1, ncclFloat8e4m3, float,
                                8, 32, 8, 0, 8, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp8_top4, NCCL_EP_DISP_QUANT_FWD, 7168, 4, ncclFloat8e4m3, float,
                                8, 32, 4, 0, 8, false, false, 0)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp8_top5, NCCL_EP_DISP_QUANT_FWD, 7168, 5, ncclFloat8e4m3, uint8_t,
                                8, 32, 2, 2, 1, false, false, 16)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp8_top10, NCCL_EP_DISP_QUANT_FWD, 7168, 10, ncclFloat8e4m3, uint8_t,
                                8, 40, 8, 0, 4, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp8_top12, NCCL_EP_DISP_QUANT_FWD, 7168, 12, ncclFloat8e4m3, float,
                                8, 48, 8, 0, 2, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp8_top15, NCCL_EP_DISP_QUANT_FWD, 7168, 15, ncclFloat8e4m3, float,
                                8, 48, 1, 0, 1, false, false, 0)
// Teams larger than one NVL72 rack: 128 ranks (384 experts) and the 512-rank admission limit.
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_fp8_top6_ranks128, NCCL_EP_DISP_QUANT_FWD, 7168, 6, ncclFloat8e4m3, uint8_t,
                                128, 3, 1, 0, 1, false, false, 0)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_ranks512, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                512, 1, 1, 0, 1, false, false, 0)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_ranks512_rows4, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2,
                                uint8_t, 512, 1, 8, 0, 4, false, false, 64)
CFT_COMPACT_SHAPE_INSTANTIATION(cft_compact_nvfp4_top16_ranks512_empty, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2,
                                uint8_t, 512, 1, 1, 0, 1, true, false, 0)

#undef CFT_COMPACT_SHAPE_INSTANTIATION

// General kernel of those shapes with a possible compact peer.
#define CFT_MIXED_GENERAL_SHAPE_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, dtype, \
            true, false, 1, \
            32, ranks, local_experts, 8, local_experts, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, true, false, 1, recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }

CFT_MIXED_GENERAL_SHAPE_INSTANTIATION(cft_mixed_general_nvfp4_top16, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t, 16, 32)
CFT_MIXED_GENERAL_SHAPE_INSTANTIATION(cft_mixed_general_bf16_top8, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t, 8, 32)
CFT_MIXED_GENERAL_SHAPE_INSTANTIATION(cft_mixed_general_fp8_top5, NCCL_EP_DISP_QUANT_FWD, 7168, 5, ncclFloat8e4m3, uint8_t, 8, 32)
CFT_MIXED_GENERAL_SHAPE_INSTANTIATION(cft_mixed_general_fp8_top12, NCCL_EP_DISP_QUANT_FWD, 7168, 12, ncclFloat8e4m3, float, 8, 48)

#undef CFT_MIXED_GENERAL_SHAPE_INSTANTIATION

// Count CTA (block 0 of the launch publishes the counts) and destination
// split (several CTAs per token): the two template arguments before the recipe.
#define CFT_COUNT_CTA_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts, \
                                    group_warps, tiny, rows, fill, split) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, dtype, \
            true, true, 1, \
            8, ranks, local_experts, group_warps, 1, tiny, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, false, false, fill, true, true, split, \
            recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }

CFT_COUNT_CTA_INSTANTIATION(cft_count_v3_one_token, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                            8, 32, 1, 1, 1, 64, 1)
CFT_COUNT_CTA_INSTANTIATION(cft_count_v3_tiny2, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                            8, 32, 4, 2, 1, 0, 1)
CFT_COUNT_CTA_INSTANTIATION(cft_count_v3_rows8, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                            8, 32, 8, 0, 8, 64, 1)
CFT_COUNT_CTA_INSTANTIATION(cft_count_v3_split2, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                            8, 32, 2, 0, 1, 64, 2)
CFT_COUNT_CTA_INSTANTIATION(cft_count_v4_pro_split2_nofill, NCCL_EP_DISP_QUANT_FWD, 7168, 6, ncclFloat8e4m3, uint8_t,
                            8, 48, 8, 0, 4, 0, 2)
CFT_COUNT_CTA_INSTANTIATION(cft_count_nvfp4_top16_split4, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                            16, 32, 2, 0, 1, 64, 4)
CFT_COUNT_CTA_INSTANTIATION(cft_count_nvfp4_top16_rows4, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                            16, 32, 8, 0, 4, 64, 1)
CFT_COUNT_CTA_INSTANTIATION(cft_count_bf16_top8_split2, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t,
                            8, 32, 4, 0, 1, 16, 2)
CFT_COUNT_CTA_INSTANTIATION(cft_count_fp16_top16_ranks64, NCCL_EP_DISP_QUANT_NONE, 4096, 16, ncclFloat16, uint8_t,
                            64, 8, 8, 0, 4, 16, 4)

#undef CFT_COUNT_CTA_INSTANTIATION

// The same launches for counted sources only, the default (mixed sources not
// requested): count CTA, destination split and fill-only CTAs.
#define CFT_SINGLE_COUNT_CTA_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts, \
                                           group_warps, tiny, rows, fill, split) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, dtype, \
            true, true, 1, \
            8, ranks, local_experts, group_warps, 1, tiny, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, false, false, fill, false, true, split, \
            recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }

CFT_SINGLE_COUNT_CTA_INSTANTIATION(cft_single_count_v3_one_token, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                                   8, 32, 1, 1, 1, 64, 1)
CFT_SINGLE_COUNT_CTA_INSTANTIATION(cft_single_count_v3_tiny2, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                                   8, 32, 4, 2, 1, 0, 1)
CFT_SINGLE_COUNT_CTA_INSTANTIATION(cft_single_count_v3_rows8, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                                   8, 32, 8, 0, 8, 64, 1)
CFT_SINGLE_COUNT_CTA_INSTANTIATION(cft_single_count_v4_pro_split2_nofill, NCCL_EP_DISP_QUANT_FWD, 7168, 6,
                                   ncclFloat8e4m3, uint8_t, 8, 48, 8, 0, 4, 0, 2)
CFT_SINGLE_COUNT_CTA_INSTANTIATION(cft_single_count_nvfp4_top16_split4, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2,
                                   uint8_t, 16, 32, 2, 0, 1, 64, 4)
CFT_SINGLE_COUNT_CTA_INSTANTIATION(cft_single_count_bf16_top8_split2, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16,
                                   uint8_t, 8, 32, 4, 0, 1, 16, 2)

#undef CFT_SINGLE_COUNT_CTA_INSTANTIATION

// Count-CTA launches whose blocks have five, six and seven warps (the warp
// groups do not divide eight), and teams larger than the counting threads of
// the count CTA, where one thread covers several ranks. Arguments
// after the shape: warps per block, warps per receive group, rows per receive
// warp, fill-only CTAs, destination split, mixed sources.
#define CFT_COUNT_CTA_WARPS_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts, \
                                          warps, group_warps, rows, fill, split, mixed) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, dtype, \
            true, true, 1, \
            warps, ranks, local_experts, group_warps, 1, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, false, false, fill, mixed, true, split, \
            recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }

// 144 ranks, 8 tokens, split 4: 32 token CTAs, five receive groups of one warp.
CFT_COUNT_CTA_WARPS_INSTANTIATION(cft_count_warps5_ranks144_split4, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3,
                                  float, 144, 2, 5, 1, 1, 0, 4, false)
// 144 ranks, 7 tokens, split 4: 28 token CTAs, six groups of one warp.
CFT_COUNT_CTA_WARPS_INSTANTIATION(cft_count_warps6_ranks144_split4, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3,
                                  float, 144, 2, 6, 1, 1, 64, 4, false)
// 64 ranks, 24 token CTAs: three groups of two warps.
CFT_COUNT_CTA_WARPS_INSTANTIATION(cft_count_warps6_ranks64_groups3, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16,
                                  uint8_t, 64, 4, 6, 2, 1, 16, 2, true)
// 144 ranks, 24 token CTAs: seven groups of one warp.
CFT_COUNT_CTA_WARPS_INSTANTIATION(cft_count_warps7_ranks144_split2, NCCL_EP_DISP_QUANT_FWD, 7168, 6, ncclFloat8e4m3,
                                  uint8_t, 144, 4, 7, 1, 1, 64, 2, false)
// 256 and 512 ranks: more ranks than threads outside warp 0 of the count CTA.
CFT_COUNT_CTA_WARPS_INSTANTIATION(cft_count_warps8_ranks256, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                                  256, 2, 8, 1, 1, 64, 4, false)
CFT_COUNT_CTA_WARPS_INSTANTIATION(cft_count_warps8_ranks512_top16, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2,
                                  uint8_t, 512, 1, 8, 1, 4, 64, 4, true)
CFT_COUNT_CTA_WARPS_INSTANTIATION(cft_count_warps5_ranks512, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t,
                                  512, 1, 5, 1, 1, 16, 1, false)

#undef CFT_COUNT_CTA_WARPS_INSTANTIATION

// Receive-only CTAs behind the token CTAs of a count-CTA launch (the template
// argument after the scale bytes), with the opt-in floor. Arguments after the
// shape: warps per receive group, exact tiny grid, rows per receive warp,
// fill-only CTAs, destination split, mixed sources, receive-only CTAs.
#define CFT_RECV_ONLY_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts, \
                                    group_warps, tiny, rows, fill, split, mixed, recv_only) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            hidden, topk, int32_t, dtype, \
            true, true, 1, \
            8, ranks, local_experts, group_warps, 1, tiny, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, false, false, fill, mixed, true, split, \
            recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type), recv_only>(p); \
    }

// One token on 8 ranks: one token CTA and seven receive-only CTAs, one receive group each.
CFT_RECV_ONLY_INSTANTIATION(cft_recv_only_v3_one_token, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                            8, 32, 8, 1, 1, 64, 1, false, 7)
// One token split over two CTAs, six receive-only CTAs.
CFT_RECV_ONLY_INSTANTIATION(cft_recv_only_v3_split2, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                            8, 32, 8, 0, 1, 0, 2, false, 6)
// A floor of four on four ranks: one token CTA, three receive-only CTAs.
CFT_RECV_ONLY_INSTANTIATION(cft_recv_only_v3_ranks4, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                            4, 64, 8, 1, 1, 64, 1, false, 3)
CFT_RECV_ONLY_INSTANTIATION(cft_recv_only_nvfp4_top16_split4, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                            16, 32, 4, 0, 1, 64, 4, true, 4)
CFT_RECV_ONLY_INSTANTIATION(cft_recv_only_bf16_top8, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t,
                            8, 32, 8, 2, 1, 16, 1, true, 6)
CFT_RECV_ONLY_INSTANTIATION(cft_recv_only_fp16_top16_ranks64, NCCL_EP_DISP_QUANT_NONE, 4096, 16, ncclFloat16, uint8_t,
                            64, 8, 1, 0, 1, 16, 4, false, 4)

#undef CFT_RECV_ONLY_INSTANTIATION

// BF16 routing weights. Both wire headers carry FP32 weights; the kernel
// converts at the caller's input and output tensors only.
#define CFT_BF16_WEIGHT_GENERAL_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts) \
    extern "C" __global__ __launch_bounds__(1024, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<__nv_bfloat16> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            __nv_bfloat16, \
            hidden, topk, int32_t, dtype, \
            true, false, 1, \
            32, ranks, local_experts, 8, local_experts, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, true, false, 1, recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }

CFT_BF16_WEIGHT_GENERAL_INSTANTIATION(cft_bf16w_general_nvfp4_top16, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t, 16, 32)
CFT_BF16_WEIGHT_GENERAL_INSTANTIATION(cft_bf16w_general_bf16_top8, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t, 8, 32)

#undef CFT_BF16_WEIGHT_GENERAL_INSTANTIATION

// Compact counted kernel: arguments after the shape are warps per receive
// group, exact tiny grid, rows per receive warp, empty source, tail-fill
// CTAs, count CTA and destination split.
#define CFT_BF16_WEIGHT_COMPACT_INSTANTIATION(name, recipe, hidden, topk, dtype, scale_type, ranks, local_experts, \
                                              group_warps, tiny, rows, empty, fill, count_cta, split) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<__nv_bfloat16> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            __nv_bfloat16, \
            hidden, topk, int32_t, dtype, \
            true, true, 1, \
            8, ranks, local_experts, group_warps, 1, tiny, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, rows, nccl_ep::ll::LlFlatPlacement::kNone, empty, false, fill, true, count_cta, split, recipe, CFT_SCALE_BYTES(recipe, hidden, dtype, scale_type)>(p); \
    }

CFT_BF16_WEIGHT_COMPACT_INSTANTIATION(cft_bf16w_count_v3_one_token, NCCL_EP_DISP_QUANT_FWD, 7168, 8, ncclFloat8e4m3, float,
                                      8, 32, 1, 1, 1, false, 64, true, 1)
CFT_BF16_WEIGHT_COMPACT_INSTANTIATION(cft_bf16w_count_nvfp4_top16_split4, NCCL_EP_DISP_QUANT_FWD, 8192, 16, ncclFloat4x2, uint8_t,
                                      16, 32, 2, 0, 1, false, 64, true, 4)
CFT_BF16_WEIGHT_COMPACT_INSTANTIATION(cft_bf16w_compact_bf16_top8_rows8, NCCL_EP_DISP_QUANT_NONE, 7168, 8, ncclBfloat16, uint8_t,
                                      8, 32, 8, 0, 8, false, 64, false, 1)
CFT_BF16_WEIGHT_COMPACT_INSTANTIATION(cft_bf16w_compact_v4_flash_empty, NCCL_EP_DISP_QUANT_FWD, 5120, 6, ncclFloat8e4m3, uint8_t,
                                      8, 48, 1, 0, 1, true, 64, false, 1)

#undef CFT_BF16_WEIGHT_COMPACT_INSTANTIATION

// Programmatic dependent launch (NCCL_EP_LL_PDL): the last template argument. Arguments: counted payload, CTA
// warps, warps per receive group, receive lanes per rank, exact tiny grid, fill-only CTAs, count CTA,
// receive-only CTAs, PDL. Cover both values so the optional fence is compiled in and out.
#define CFT_PDL_INSTANTIATION(name, counted, warps, group_warps, lanes, tiny, fill, count_cta, recv_only, pdl) \
    extern "C" __global__ __launch_bounds__(warps * 32, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            7168, 8, int32_t, ncclBfloat16, \
            true, counted, 1, \
            warps, 8, 32, group_warps, lanes, tiny, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, fill, true, count_cta, 1, \
            NCCL_EP_DISP_QUANT_NONE, 0, recv_only, pdl>(p); \
    }

CFT_PDL_INSTANTIATION(cft_pdl_general_bf16_top8, false, 32, 8, 32, 0, 0, false, 0, true)
CFT_PDL_INSTANTIATION(cft_pdl_count_bf16_top8, true, 8, 8, 1, 2, 16, true, 6, true)
CFT_PDL_INSTANTIATION(cft_pdl_compact_bf16_top8, true, 8, 8, 1, 0, 64, false, 0, true)
CFT_PDL_INSTANTIATION(cft_no_pdl_count_bf16_top8, true, 8, 8, 1, 2, 16, true, 6, false)
CFT_PDL_INSTANTIATION(cft_no_pdl_compact_bf16_top8, true, 8, 8, 1, 0, 64, false, 0, false)

#undef CFT_PDL_INSTANTIATION

// Lamport headers (NCCL_EP_LL_CFT_LAMPORT_HDR): the template argument behind PDL, on the compact counted zero-copy
// kernel without mixed sources and without tail-fill CTAs. Arguments: count CTA, destination split, PDL.
#define CFT_LAMPORT_INSTANTIATION(name, count_cta, split, pdl) \
    extern "C" __global__ __launch_bounds__(256, 1) void name( \
        const __grid_constant__ dispatch_kernel_args_t<float> p) { \
        dispatch_kernel_impl_cft_rm_lsa< \
            float, \
            7168, 8, int32_t, ncclBfloat16, \
            true, true, 1, \
            8, 8, 32, 8, 1, 0, \
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, \
            NCCL_EP_EXPERT_ID_GLOBAL, 1, nccl_ep::ll::LlFlatPlacement::kNone, false, false, 0, false, \
            count_cta, split, NCCL_EP_DISP_QUANT_NONE, 0, 0, pdl, true>(p); \
    }

CFT_LAMPORT_INSTANTIATION(cft_lamport_count_bf16_top8, true, 1, false)
CFT_LAMPORT_INSTANTIATION(cft_lamport_count_split2_pdl_bf16_top8, true, 2, true)
CFT_LAMPORT_INSTANTIATION(cft_lamport_no_count_bf16_top8, false, 1, false)

#undef CFT_LAMPORT_INSTANTIATION

// Lamport combine launched as a programmatic dependent (NCCL_EP_LL_PDL), bound as in ll_combine_jit_source.
extern "C" __global__ __launch_bounds__(512, 1) void lamport_combine_pdl_bf16_top8(
    const __grid_constant__ combine_kernel_args_t<float> p) {
    // 144 CTAs of 16 warps, 8 ranks, 32 experts per rank.
    combine_kernel_impl_2sided_lamport_lsa<
        7168, 8, 4, NCCL_EP_LAYOUT_RANK_MAJOR, int32_t, ncclBfloat16, float, 144, 16, 8, 32, true>(
        p.inData, p.srcInfo, static_cast<const int32_t*>(p.inTopkIdx), p.topkWeights, p.rankMask, p.asyncErrorFlag,
        p.outData, p.rdmaBuf, p.combineSync, p.lamport, p.epochState, p.numCombinedTokens, p.handleMaxTokens,
        p.currRank, p.phases, p.devComm, p.windows, p.timeoutCycles);
}
