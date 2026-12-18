# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""dev_make_expert_mask through ncclEpDevMakeExpertMask."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir_helpers.op import dsl_user_op

def _compact_size(value, dtypes, name):
    if not isinstance(value, cute.Tensor):
        raise TypeError(f"{name} must be a CuTe tensor")
    if value.element_type not in dtypes:
        expected = " or ".join(dtype.__name__ for dtype in dtypes)
        raise TypeError(f"{name} must have element type {expected}, not {value.element_type}")
    if cute.rank(value.shape) != 1 or cute.depth(value.shape) > 1:
        raise ValueError(f"{name} must be one-dimensional")
    if isinstance(value.layout, cute.ComposedLayout):
        raise ValueError(f"{name} must not use a composed layout")
    size = cute.size(value.shape)
    # CuTe may use a zero stride for a static singleton. Only element zero is accessed.
    if cute.is_static(size) and size <= 1:
        return size
    stride = value.stride
    if isinstance(stride, tuple):
        stride = stride[0]
    if not cute.is_static(stride) or stride != 1:
        raise ValueError(f"{name} must have a static unit stride")
    return size


def bind_expert_mask(make_expert_mask):
    """Bind dev_make_expert_mask(num_experts, expert_ids, mask), called by one full warp.

    expert_ids is a 1D int32 tensor whose length is the count; mask is a 1D 64-bit integer tensor
    (Uint64, or Int64 as a kernel's tensor of uint64 words reports itself) of at least
    ceil(num_experts / 64) words. All lanes of the warp use the same tensors and expert count.
    Other warps read the mask after a barrier. Invalid ids or a dynamic mask of insufficient
    size return ncclInvalidArgument and leave the mask unchanged.
    """
    @dsl_user_op
    def dev_make_expert_mask(num_experts, expert_ids, mask, *, loc=None, ip=None):
        count = _compact_size(expert_ids, (cutlass.Int32,), "expert_ids")
        words = _compact_size(mask, (cutlass.Uint64, cutlass.Int64), "mask")
        required = cute.ceil_div(num_experts, 64)
        if cute.is_static((words, required)):
            if words < required:
                raise ValueError("mask is too short for num_experts")
        return make_expert_mask(num_experts, count, expert_ids, mask, words, loc=loc, ip=ip)

    return dev_make_expert_mask
