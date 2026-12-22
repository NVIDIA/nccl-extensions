/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace nccl_ep {
namespace ll {

// Local bytes [begin, begin + bytes) of a tensor. A null begin or zero bytes is no range.
struct ByteRange {
    const void* begin = nullptr;
    size_t bytes = 0;
};

// True when two half-open byte ranges share a byte; a null or empty range overlaps nothing. It never computes
// begin + bytes, so a range that ends at the top of the address space cannot wrap.
inline bool byteRangesOverlap(const ByteRange& a, const ByteRange& b) {
    if (a.begin == nullptr || b.begin == nullptr || a.bytes == 0 || b.bytes == 0) {
        return false;
    }
    const uintptr_t a_begin = reinterpret_cast<uintptr_t>(a.begin);
    const uintptr_t b_begin = reinterpret_cast<uintptr_t>(b.begin);
    return a_begin >= b_begin ? a_begin - b_begin < b.bytes : b_begin - a_begin < a.bytes;
}

// Output windows that the last LL dispatch of a handle let peers write directly (zero copy): the token output and,
// when selected, the scale output. A range is empty for an output that went through library staging buffers.
struct ZeroCopyWindows {
    ByteRange token;
    ByteRange scale;
};

// The window of `windows` that `output` overlaps, the token window first; nullptr when it overlaps neither.
inline const ByteRange* zeroCopyWindowOverlapping(const ZeroCopyWindows& windows, const ByteRange& output) {
    if (byteRangesOverlap(windows.token, output)) {
        return &windows.token;
    }
    if (byteRangesOverlap(windows.scale, output)) {
        return &windows.scale;
    }
    return nullptr;
}

} // namespace ll
} // namespace nccl_ep
