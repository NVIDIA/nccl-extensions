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

#include "nccl_ep.h"
#include "ll_dispatch.cuh"
#include "workspace.hpp"

namespace nccl_ep {
namespace device_api {
namespace ll {

// One scratch object per participating warp, aligned as required by bulk copy.
struct alignas(kStoreTmaAlignment) StoreTmaScratch {
    uint64_t barriers[2];
    uint8_t tile[2][kStoreTmaTileBytes];
};
static_assert(sizeof(StoreTmaScratch) == kStoreTmaBytesPerWarp);
static_assert(kStoreTmaTileBytes == kWarpSize * sizeof(uint4));

__device__ __forceinline__ void initStoreTma(StoreTmaScratch& scratch) {
    mbarrier_init(scratch.barriers, 1);
    mbarrier_init(scratch.barriers + 1, 1);
    fence_view_async_shared();
}

__device__ __forceinline__ void loadStoreTmaTile(
    StoreTmaScratch& scratch, int stage, const uint8_t* data, int bytes) {
    mbarrier_arrive_and_expect_tx(scratch.barriers + stage, bytes);
    tma_load_1d(scratch.tile[stage], data, scratch.barriers + stage, bytes);
}

[[nodiscard]] __device__ __forceinline__ bool waitStoreTmaTile(
    StoreTmaScratch& scratch, int stage, unsigned& phase, const StoreDispatchTransport& transport) {
    const unsigned parity = (phase >> stage) & 1u;
    if (!mbarrier_test_wait_parity(scratch.barriers + stage, parity)) {
        const uint64_t start = clock64();
        do {
            if (clock64() - start >= transport.timeout_cycles) {
                storeDispatchFail(transport, StoreDispatchStatus::DeviceFailure);
                return false;
            }
        } while (!mbarrier_test_wait_parity(scratch.barriers + stage, parity));
    }
    phase ^= 1u << stage;
    return true;
}

// A timed-out local instruction cannot be cancelled. The host observes a
// terminal device error before this drain. It must abort the device workload
// if the engine stalls, and cannot clear the flag to recover the old wave.
__device__ __forceinline__ void drainStoreTmaLoads(
    StoreTmaScratch& scratch, int stage, unsigned& phase, bool has_next) {
    mbarrier_wait<true>(scratch.barriers + stage, phase, stage);
    if (has_next) {
        mbarrier_wait<true>(scratch.barriers + (stage ^ 1), phase, stage ^ 1);
    }
}

// Drain local copy-engine activity before the peer flag or the NIC can read
// the destination. The warp owns these barriers until the final drain.
template <int kBytes>
[[nodiscard]] __device__ __forceinline__ bool copyStoreReturnTma(
    const uint8_t* input, uint8_t* output, StoreTmaScratch& scratch, int lane, const StoreDispatchTransport& transport) {
    static_assert(kBytes > 0 && kBytes % 16 == 0);
    constexpr int kTiles = (kBytes + kStoreTmaTileBytes - 1) / kStoreTmaTileBytes;
    constexpr int kLastBytes = kBytes - (kTiles - 1) * kStoreTmaTileBytes;
    // Expert output may have been produced in the same CUDA kernel.
    fence_proxy_async_global();
    __syncwarp();
    int copied = 1;
    if (lane == 0) {
        initStoreTma(scratch);
        loadStoreTmaTile(scratch, 0, input, kTiles == 1 ? kLastBytes : kStoreTmaTileBytes);
    }
    unsigned phase = 0;
    for (int tile = 0; tile < kTiles; ++tile) {
        const int stage = tile & 1;
        const int bytes = tile + 1 == kTiles ? kLastBytes : kStoreTmaTileBytes;
        if (lane == 0) {
            if (tile + 1 < kTiles) {
                if (tile != 0) {
                    tma_store_wait<0>();
                }
                const int next_bytes = tile + 2 == kTiles ? kLastBytes : kStoreTmaTileBytes;
                loadStoreTmaTile(scratch, stage ^ 1, input + (tile + 1) * kStoreTmaTileBytes, next_bytes);
            }
            if (!waitStoreTmaTile(scratch, stage, phase, transport)) {
                drainStoreTmaLoads(scratch, stage, phase, tile + 1 < kTiles);
                copied = 0;
            } else {
                tma_store_1d(scratch.tile[stage], output + tile * kStoreTmaTileBytes, bytes);
            }
        }
        if (__shfl_sync(0xffffffffu, copied, 0) == 0) {
            break;
        }
    }
    if (lane == 0) {
        // Bulk-store waits cannot be polled. The application owns the deadline
        // for a stalled local engine, as for the intermediate store waits above.
        tma_store_wait_complete<0>();
        fence_proxy_async_global();
        mbarrier_inval(scratch.barriers);
        mbarrier_inval(scratch.barriers + 1);
    }
    __syncwarp();
    return __shfl_sync(0xffffffffu, copied, 0) != 0;
}

template <ncclDataType_t kType, ncclEpCombQuant_t kRecipe, int kWidth>
struct StoreCombineWire {
    static_assert(kType == ncclBfloat16 || kType == ncclFloat16 || kType == ncclFloat32);
    static_assert(kRecipe == NCCL_EP_COMB_QUANT_NONE || kRecipe == NCCL_EP_COMB_QUANT_NVFP4);
    static_assert(kWidth > 0 && kWidth % 16 == 0 && kWidth <= INT32_MAX / 8);
    static_assert(kRecipe != NCCL_EP_COMB_QUANT_NVFP4 || kType == ncclBfloat16);

    static constexpr bool kNvfp4 = kRecipe == NCCL_EP_COMB_QUANT_NVFP4;
    static constexpr int kScaleElements = nccl_ep::ll::combine_wire::kNvfp4ElementsPerScale;
    static constexpr int kPackedBytes = kWidth / nccl_ep::ll::combine_wire::kNvfp4ElementsPerPackedByte;
    static constexpr int kScaleBytes = kWidth / kScaleElements;
    static constexpr int kGlobalScaleOffset = kPackedBytes + kScaleBytes;
    static constexpr int kInputBytes = kWidth * size_u8<kType>();
    static constexpr int kPairs = kWidth / 2;
    static constexpr int kMessageBytes = kNvfp4 ? kGlobalScaleOffset + sizeof(float) : kInputBytes;
    static constexpr int kSlotBytes = kNvfp4 ? nccl_ep::ll::combine_wire::nvfp4_slot_bytes(kWidth)
                                            : nccl_ep::ll::combine_wire::none_slot_bytes(kWidth, size_u8<kType>());
    static_assert(!kNvfp4 || kGlobalScaleOffset % alignof(float) == 0);
};

#if NCCL_EP_HAS_CUDA_FP4_TYPES
template <int kVectors>
[[nodiscard]] __device__ __forceinline__ bool loadStoreNvfp4Vector(
    const uint4* source, int first, int lane, StoreTmaScratch* scratch, unsigned& phase, const StoreDispatchTransport& transport, uint4& bits) {
    const int vec = first + lane;
    if (scratch == nullptr) {
        bits = vec < kVectors ? ld_volatile_global(source + vec) : uint4{};
        return true;
    }

    if (first == 0) {
        fence_proxy_async_global();
        __syncwarp();
    }
    const int stage = (first / kWarpSize) & 1;
    const int next = first + kWarpSize;
    int loaded = 1;
    if (lane == 0) {
        if (first == 0) {
            initStoreTma(*scratch);
            phase = 0;
            constexpr int kFirstVectors = kVectors < kWarpSize ? kVectors : kWarpSize;
            loadStoreTmaTile(*scratch, 0, reinterpret_cast<const uint8_t*>(source),
                             kFirstVectors * sizeof(uint4));
        }
        if (next < kVectors) {
            const int remaining = kVectors - next;
            const int vectors = remaining < kWarpSize ? remaining : kWarpSize;
            loadStoreTmaTile(*scratch, stage ^ 1, reinterpret_cast<const uint8_t*>(source + next),
                             vectors * sizeof(uint4));
        }
        if (!waitStoreTmaTile(*scratch, stage, phase, transport)) {
            drainStoreTmaLoads(*scratch, stage, phase, next < kVectors);
            mbarrier_inval(scratch->barriers);
            mbarrier_inval(scratch->barriers + 1);
            loaded = 0;
        }
    }
    if (__shfl_sync(0xffffffffu, loaded, 0) == 0) {
        return false;
    }
    __syncwarp();
    const auto* staged = reinterpret_cast<const uint4*>(scratch->tile[stage]);
    bits = vec < kVectors ? staged[lane] : uint4{};
    // The next iteration may prefetch into this stage.
    __syncwarp();
    if (next >= kVectors && lane == 0) {
        mbarrier_inval(scratch->barriers);
        mbarrier_inval(scratch->barriers + 1);
    }
    return true;
}

template <typename Wire>
[[nodiscard]] __device__ __forceinline__ bool encodeStoreNvfp4(
    const uint8_t* input, uint8_t* packet, const float* supplied_scale, StoreTmaScratch* scratch, int lane,
    const StoreDispatchTransport& transport) {
    constexpr int kVectorElements = sizeof(uint4) / sizeof(nv_bfloat16);
    constexpr int kVectorsPerScale = Wire::kScaleElements / kVectorElements;
    constexpr int kVectors = Wire::kInputBytes / sizeof(uint4);
    const auto* source = reinterpret_cast<const uint4*>(input);
    unsigned phase = 0;
    float global_scale = 0;
    if (supplied_scale != nullptr) {
        if (lane == 0) {
            global_scale = ld_volatile_global(supplied_scale);
        }
        global_scale = __shfl_sync(0xffffffffu, global_scale, 0);
    } else {
        float amax = 0;
        for (int first = 0; first < kVectors; first += kWarpSize) {
            uint4 bits;
            if (!loadStoreNvfp4Vector<kVectors>(source, first, lane, scratch, phase, transport,
                                                bits)) {
                return false;
            }
            const auto* values = reinterpret_cast<const nv_bfloat16*>(&bits);
#pragma unroll
            for (int i = 0; i < kVectorElements; ++i) {
                amax = fmaxf(amax, fabsf(static_cast<float>(values[i])));
            }
        }
        amax = warp_reduce_max<kWarpSize>(amax);
        // Bound the derived scale for tiny BF16 rows. The per-block E4M3
        // scales still distinguish magnitudes within the row.
        constexpr float kMinAmax = 2688.f * 0x1p-126f;
        global_scale = amax == 0.f ? 0.f : 2688.f / fmaxf(amax, kMinAmax);
    }

    const float rcp_six = reciprocal_approx_ftz(6.f);
    for (int first = 0; first < kVectors; first += kWarpSize) {
        const int vec = first + lane;
        uint4 bits;
        if (!loadStoreNvfp4Vector<kVectors>(source, first, lane, scratch, phase, transport, bits)) {
            return false;
        }
        const auto* values = reinterpret_cast<const nv_bfloat16*>(&bits);
        float amax = 0;
#pragma unroll
        for (int i = 0; i < kVectorElements; ++i) {
            amax = fmaxf(amax, fabsf(static_cast<float>(values[i])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (vec >= kVectors) {
            continue;
        }
        const float scale = (amax * global_scale) * rcp_six;
        const __nv_fp8_e4m3 narrowed(scale);
        const float block_scale = static_cast<float>(narrowed);
        // The reciprocal of a supplied global scale can flush to zero.
        // Normalize the values first. Only invert the nonzero E4M3 scale.
        const float inverse = block_scale != 0.f ? reciprocal_approx_ftz(block_scale) : 0.f;
        uint32_t packed = 0;
#pragma unroll
        for (int pair = 0; pair < kVectorElements / 2; ++pair) {
            const float2 value = make_float2((static_cast<float>(values[2 * pair]) * global_scale) * inverse,
                                             (static_cast<float>(values[2 * pair + 1]) * global_scale) * inverse);
            const auto converted = __nv_cvt_float2_to_fp4x2(value, __NV_E2M1, cudaRoundNearest);
            packed |= static_cast<uint32_t>(converted) << (8 * pair);
        }
        reinterpret_cast<uint32_t*>(packet)[vec] = packed;
        if (vec % kVectorsPerScale == 0) {
            packet[Wire::kPackedBytes + vec / kVectorsPerScale] = narrowed.__x;
        }
    }
    if (lane == 0) {
        *reinterpret_cast<float*>(packet + Wire::kGlobalScaleOffset) = global_scale;
    }
    return true;
}

template <typename Wire>
__device__ __forceinline__ float2 decodeStoreNvfp4Pair(const uint8_t* packet, uint8_t encoded, int pair, float weight) {
    const auto raw = __nv_cvt_fp4x2_to_halfraw2(encoded, __NV_E2M1);
    __half2 packed;
    memcpy(&packed, &raw, sizeof(packed));
    __nv_fp8_e4m3 block_scale;
    block_scale.__x = ld_na_relaxed(packet + Wire::kPackedBytes + 2 * pair / Wire::kScaleElements);
    const float global_scale = ld_volatile_global(reinterpret_cast<const float*>(packet + Wire::kGlobalScaleOffset));
    const float factor = global_scale == 0.f ? 0.f : (static_cast<float>(block_scale) / global_scale) * weight;
    const float2 values = __half22float2(packed);
    return make_float2(values.x * factor, values.y * factor);
}
#endif

template <typename Wire>
[[nodiscard]] __device__ __forceinline__ bool writeStoreReturnPacket(
    const uint8_t* row, uint8_t* packet, const float* global_scale, StoreTmaScratch* scratch, int lane,
    const StoreDispatchTransport& transport, bool peer_output) {
    if constexpr (Wire::kNvfp4) {
#if NCCL_EP_HAS_CUDA_FP4_TYPES
        return encodeStoreNvfp4<Wire>(row, packet, global_scale, scratch, lane, transport);
#else
        static_assert(!Wire::kNvfp4, "STORE NVFP4 requires CUDA FP4 types");
#endif
    } else {
        // Send peer rows directly from registers, without waiting for each local TMA tile.
        if (scratch != nullptr && !peer_output) {
            return copyStoreReturnTma<Wire::kInputBytes>(row, packet, *scratch, lane, transport);
        }
        const auto* src = reinterpret_cast<const uint4*>(row);
        auto* dst = reinterpret_cast<uint4*>(packet);
        constexpr int kVectors = Wire::kInputBytes / sizeof(uint4);
        UNROLLED_WARP_COPY(4, lane, kVectors, dst, src, ld_volatile_global, st_volatile_global);
        return true;
    }
}

} // namespace ll
} // namespace device_api
} // namespace nccl_ep
