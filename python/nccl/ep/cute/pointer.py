# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pointer arguments of the EP device FFI."""

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass._mlir_helpers.op import dsl_user_op

from .device_handle import DeviceHandle


class LLVMDevicePtr:
    """CuTe FFI type of an opaque device pointer."""

    @staticmethod
    def __get_mlir_types__():
        return [ir.Type.parse("!llvm.ptr")]


@dsl_user_op
def pointer_from_address(address, *, loc=None, ip=None):
    """Accept a CuTe tensor or pointer, a device address, a DeviceHandle, or None (NULL)."""
    pointer_type = ir.Type.parse("!llvm.ptr")
    if address is None:
        return llvm.mlir_zero(pointer_type, loc=loc, ip=ip)
    if isinstance(address, DeviceHandle):
        address = address.value
    if hasattr(address, "iterator"):
        address = address.iterator
    if hasattr(address, "to_llvm_ptr"):
        address = address.to_llvm_ptr(loc=loc, ip=ip)
    if isinstance(address, ir.Value):
        if address.type == pointer_type:
            return address
        if isinstance(address.type, ir.IntegerType):
            return llvm.inttoptr(res=pointer_type, arg=address, loc=loc, ip=ip)
        return llvm.addrspacecast(pointer_type, address, loc=loc, ip=ip)
    if not hasattr(address, "ir_value"):
        address = cutlass.Int64(address)
    return llvm.inttoptr(res=pointer_type, arg=address.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def pointer_to_address(pointer, *, loc=None, ip=None):
    """The device address of an opaque FFI pointer, for CuTe consumers."""
    return cutlass.Int64(llvm.ptrtoint(ir.IntegerType.get_signless(64), pointer, loc=loc, ip=ip))
