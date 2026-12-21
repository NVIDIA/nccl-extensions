/*
 * Portions of this file are adapted from DeepEP (https://github.com/deepseek-ai/DeepEP).
 * Copyright (c) 2025 DeepSeek. Licensed under the MIT License.
 * SPDX-License-Identifier: MIT
 */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 */

#pragma once

#include <climits>

#include "device/ll/ll_dispatch_recipe.cuh"

namespace nccl_ep {
namespace device_api {
namespace ll {

// STORE packet layout shared by Dispatch and Recv.
struct StoreDispatchWire {
    size_t header_bytes;
    size_t input_bytes;
    size_t data_bytes;
    size_t scale_bytes;
    size_t packet_bytes;
    size_t source_region_bytes;
    size_t split_headers_bytes; // header table at the front of each NVLink source region
    bool rank_header = false; // LSA uses rank-major routing entries even for expert-major output

    __host__ __device__ constexpr size_t stagingStride(bool has_fabric) const {
        return has_fabric ? packet_bytes : header_bytes;
    }

    template <typename Byte>
    __host__ __device__ __forceinline__ Byte* header(Byte* source_base, size_t slot, bool split) const {
        return source_base + slot * (split ? header_bytes : packet_bytes);
    }

    template <typename Byte>
    __host__ __device__ __forceinline__ Byte* payload(Byte* source_base, size_t slot, bool split) const {
        if (split) {
            return source_base + split_headers_bytes + slot * (packet_bytes - header_bytes);
        }
        return header(source_base, slot, false) + header_bytes;
    }
};

// Width is the stored tensor width, including packed FP4. FWD scales are opaque bytes.
template <ncclEpLayout_t kLayout, ncclEpDispQuant_t kRecipe, ncclDataType_t kType, int kWidth, int kTopK>
[[nodiscard]] __host__ __device__ constexpr bool makeStoreDispatchWire(
    int capacity, int forwarded_scale_bytes, StoreDispatchWire& wire) {
    using Recipe = nccl_ep::ll::DispatchRecipeDeviceTypes<kRecipe, std::conditional_t<
        kRecipe == NCCL_EP_DISP_QUANT_FWD, uint8_t, float>>;
    static_assert(kLayout == NCCL_EP_LAYOUT_EXPERT_MAJOR || kLayout == NCCL_EP_LAYOUT_RANK_MAJOR);
    static_assert(kWidth > 0 && kTopK > 0 && kTopK <= kWarpSize - nccl_ep::ll::kLlDispatchControlWarps);
    constexpr size_t input = static_cast<size_t>(kWidth) * size_u8<kType>();
    constexpr size_t data = Recipe::template token_payload_bytes<kType>(kWidth);
    static_assert(input != 0 && input % sizeof(int4) == 0);
    static_assert(data % sizeof(int4) == 0);
    if (capacity <= 0 || capacity >= INT_MAX) {
        return false;
    }
    size_t scales = 0;
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
        if (forwarded_scale_bytes <= 0 || forwarded_scale_bytes % sizeof(int4) != 0) {
            return false;
        }
        scales = static_cast<size_t>(forwarded_scale_bytes);
    } else if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        static_assert(kType == ncclBfloat16);
        static_assert(kWidth % nccl_ep::ll::ds_fp8::kElementsPerWarp == 0);
        scales = static_cast<size_t>(kWidth / kDsFp8E3M4ElementsPerScale) * sizeof(float);
    }
    constexpr size_t header = nccl_ep::ll::get_dispatch_hdr_sz<kLayout>(kTopK);
    if (scales > SIZE_MAX - header - data) {
        return false;
    }
    const size_t packet = header + data + scales;
    if (packet % sizeof(int4) != 0 || static_cast<size_t>(capacity) > SIZE_MAX / packet) {
        return false;
    }
    wire = {header, input, data, scales, packet, static_cast<size_t>(capacity) * packet,
            static_cast<size_t>(capacity) * header};
    return true;
}

template <ncclEpLayout_t kLayout, int kTopK, bool kPrecleared = false>
__device__ __forceinline__ void writeStoreHeader(
    uint8_t* address, int token, int lane, uint16_t expert, float weight) {
    auto* header = reinterpret_cast<nccl_ep::ll::DispatchHdr<kLayout>*>(address);
    if (lane == 0) {
        header->token_id = token;
    }
    if (lane < kTopK) {
        // Zero padding so the staged wire image has no bytes from an earlier wave.
        if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR) {
            header->rtr[lane].topk_weight = weight;
        }
        if constexpr (kLayout == NCCL_EP_LAYOUT_RANK_MAJOR && !kPrecleared) {
            auto* entry = reinterpret_cast<uint8_t*>(header->rtr + lane);
            using Router = nccl_ep::ll::DispatchRouter<kLayout>;
            for (size_t byte = offsetof(Router, expert_id) + sizeof(expert); byte < sizeof(Router); ++byte) {
                entry[byte] = 0;
            }
        }
        header->rtr[lane].expert_id = expert;
    }
    constexpr size_t kHeaderUsed =
        offsetof(nccl_ep::ll::DispatchHdr<kLayout>, rtr) + kTopK * sizeof(nccl_ep::ll::DispatchRouter<kLayout>);
    const size_t padding = kHeaderUsed + lane;
    if (!kPrecleared && padding < nccl_ep::ll::get_dispatch_hdr_sz<kLayout>(kTopK)) {
        address[padding] = 0;
    }
}

// Complete warps call together. The same copy routine fills the GIN staging
// packet and STORE's NVLink output, including forwarded or generated scales.
template <ncclEpDispQuant_t kRecipe>
__device__ __forceinline__ void storeDispatchPayload(
    const StoreDispatchWire& wire, const uint8_t* input, const uint8_t* input_scales,
    uint8_t* data, uint8_t* scales, int lane, bool round_scale) {
    const auto* src = reinterpret_cast<const uint4*>(input);
    const int vectors = static_cast<int>(wire.input_bytes / sizeof(int4));
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        constexpr int kVectorsPerScale = nccl_ep::ll::ds_fp8::kLanesPerScale;
        for (int i = lane; i < vectors; i += kWarpSize) {
            const auto bits = ld_volatile_global(src + i);
            int4 value;
            memcpy(&value, &bits, sizeof(value));
            float inverse_scale;
            const int2 packed = nccl_ep::ll::quantizeDsFp8Vector(value, round_scale, inverse_scale);
            reinterpret_cast<int2*>(data)[i] = packed;
            if (i % kVectorsPerScale == 0) {
                reinterpret_cast<float*>(scales)[i / kVectorsPerScale] = inverse_scale;
            }
        }
    } else {
        auto* dst = reinterpret_cast<uint4*>(data);
        UNROLLED_WARP_COPY(7, lane, vectors, dst, src, ld_volatile_global, st_na_global);
        if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
            auto* dst_scales = reinterpret_cast<uint4*>(scales);
            const auto* src_scales = reinterpret_cast<const uint4*>(input_scales);
            const int scale_vectors = static_cast<int>(wire.scale_bytes / sizeof(int4));
            UNROLLED_WARP_COPY(1, lane, scale_vectors, dst_scales, src_scales, ld_volatile_global, st_na_global);
        }
    }
}

template <ncclEpDispQuant_t kRecipe>
__device__ __forceinline__ void copyStoreReceivePayload(
    const StoreDispatchWire& wire, const uint8_t* payload, uint8_t* data_out, uint8_t* scales_out, int lane) {
    if (data_out != nullptr) {
        const auto* src = reinterpret_cast<const uint4*>(payload);
        auto* dst = reinterpret_cast<uint4*>(data_out);
        const int vectors = static_cast<int>(wire.data_bytes / sizeof(int4));
        UNROLLED_WARP_COPY(7, lane, vectors, dst, src, ld_volatile_global, st_na_global);
    }
    if constexpr (kRecipe == NCCL_EP_DISP_QUANT_DS_FP8E3M4) {
        if (scales_out != nullptr) {
            auto* dst = reinterpret_cast<float*>(scales_out);
            const auto* src = reinterpret_cast<const float*>(payload + wire.data_bytes);
            const int count = static_cast<int>(wire.scale_bytes / sizeof(float));
            for (int i = lane; i < count; i += kWarpSize) {
                st_na_global(dst + i, ld_volatile_global(src + i));
            }
        }
    } else if constexpr (kRecipe == NCCL_EP_DISP_QUANT_FWD) {
        if (scales_out != nullptr) {
            auto* dst = reinterpret_cast<uint4*>(scales_out);
            const auto* src = reinterpret_cast<const uint4*>(payload + wire.data_bytes);
            const int count = static_cast<int>(wire.scale_bytes / sizeof(int4));
            for (int i = lane; i < count; i += kWarpSize) {
                st_na_global(dst + i, ld_volatile_global(src + i));
            }
        }
    }
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
