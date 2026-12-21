# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installed-wheel ND tests; no GPU allocation or communication.

Group bookkeeping in libnccl_nd.so is host-only, so the group cases run
without a GPU. Multi-GPU coverage is in nd_torchrun.py.
"""
import ctypes as C
import gc
import unittest
import weakref

import numpy as np

import nccl.nd as nd
from nccl._extensions.bindings import nccl_nd as bindings
from nccl.core.typing import NcclDataType

INVALID_USAGE = 5


class TensorABI(C.Structure):
    _fields_ = [("ndim", C.c_uint), ("datatype", C.c_int), ("data", C.c_void_p),
                ("win_hdl", C.c_void_p), ("win_offset", C.c_uint64),
                ("sizes", C.POINTER(C.c_size_t)), ("strides", C.POINTER(C.c_size_t))]


class Buffer:
    def __init__(self, shape=(8, 16), typestr="<f2", strides=None, ptr=0x1000, readonly=False):
        self.__cuda_array_interface__ = dict(version=3, shape=shape, typestr=typestr,
                                             data=(ptr, readonly), strides=strides)


class Window:
    handle = 0x2000


def abi(tensor):
    return TensorABI.from_address(tensor.ptr)


class DescriptorTest(unittest.TestCase):
    def test_struct_layout(self):
        self.assertEqual(C.sizeof(TensorABI), bindings.tensor_dtype.itemsize)

    def test_window_input(self):
        window = Window()
        t = nd.Tensor.from_window(window, (4, 8, 16, 32), "bfloat16", offset=256)
        raw = abi(t)
        self.assertEqual(raw.ndim, 4)
        self.assertEqual(raw.datatype, NcclDataType.BFLOAT16)
        self.assertIsNone(raw.data)
        self.assertEqual(raw.win_hdl, 0x2000)
        self.assertEqual(raw.win_offset, 256)
        self.assertEqual([raw.sizes[i] for i in range(4)], [4, 8, 16, 32])
        self.assertFalse(raw.strides)
        self.assertTrue(t.is_window)
        self.assertEqual(t.shape, (4, 8, 16, 32))

    def test_buffer_output(self):
        t = nd.Tensor.from_buffer(Buffer())
        raw = abi(t)
        self.assertEqual((raw.ndim, raw.datatype, raw.data), (2, NcclDataType.FLOAT16, 0x1000))
        self.assertFalse(raw.win_hdl)
        self.assertFalse(raw.strides)

    def test_raw_pointer_needs_metadata(self):
        with self.assertRaises(ValueError):
            nd.Tensor.from_buffer(0x1000)
        t = nd.Tensor.from_buffer(0x1000, shape=(2, 3), dtype=NcclDataType.FLOAT32)
        self.assertEqual(t.dtype, NcclDataType.FLOAT32)

    def test_dense_strides_dropped_and_others_kept(self):
        dense = nd.Tensor.from_buffer(Buffer(strides=(32, 2)))
        self.assertFalse(abi(dense).strides)
        padded = nd.Tensor.from_buffer(Buffer(strides=(64, 2)))
        self.assertEqual([abi(padded).strides[i] for i in range(2)], [32, 1])
        with self.assertRaises(ValueError):
            nd.Tensor.from_buffer(Buffer(strides=(33, 2)))

    def test_rejects_bad_metadata(self):
        with self.assertRaises(ValueError):
            nd.Tensor.from_window(Window(), (4, 0), "float16")
        with self.assertRaises(ValueError):
            nd.Tensor.from_window(0, (4, 4), "float16")
        with self.assertRaises(ValueError):
            nd.Tensor.from_window(Window(), (4, 4), "float16", offset=-1)
        with self.assertRaises(TypeError):
            nd.Tensor.from_window(Window(), (4, 4), "complex64")
        with self.assertRaises(TypeError):
            nd.Tensor()
        with self.assertRaises(ValueError):
            bindings.Tensor().sizes = ()

    def test_descriptor_keeps_metadata_and_window_alive(self):
        window = Window()
        ref = weakref.ref(window)
        shape = [4, 8]
        t = nd.Tensor.from_window(window, shape, "float32")
        shape[0] = 99
        del window
        gc.collect()
        self.assertIsNotNone(ref())
        self.assertEqual(abi(t).sizes[0], 4)
        del t
        gc.collect()
        self.assertIsNone(ref())

    def test_from_ptr_copy_owns_metadata(self):
        source = bindings.Tensor()
        source.sizes = (2, 3)
        source.strides = (3, 1)
        copy = bindings.Tensor.from_ptr(source.ptr)
        del source
        gc.collect()
        self.assertEqual(copy.sizes, (2, 3))
        self.assertEqual(copy.strides, (3, 1))


    def test_buffer_rejects_readonly_and_overrides(self):
        with self.assertRaises(ValueError):
            nd.Tensor.from_buffer(Buffer(readonly=True))
        with self.assertRaises(ValueError):
            nd.Tensor.from_buffer(Buffer(), shape=(64, 64))
        with self.assertRaises(ValueError):
            nd.Tensor.from_buffer(Buffer(), dtype="float32")

    def test_uint8_is_not_supported(self):
        with self.assertRaises(TypeError):
            nd.Tensor.from_window(Window(), (4, 4), "uint8")
        with self.assertRaises(TypeError):
            nd.Tensor.from_buffer(0x1000, shape=(4, 4), dtype=NcclDataType.UINT8)
        with self.assertRaises(TypeError):
            nd.Tensor.from_buffer(Buffer(typestr="|u1"))

    def test_setitem_checks_size_and_owns_metadata(self):
        target = bindings.Tensor()
        with self.assertRaises(ValueError):
            target[0] = np.zeros(1, dtype=np.uint8)
        with self.assertRaises(ValueError):
            target[0] = np.zeros(bindings.tensor_dtype.itemsize, dtype=np.uint8)
        source = bindings.Tensor()
        source.sizes = (2, 3)
        source.strides = (3, 1)
        record = np.frombuffer(bytes(memoryview(source)), dtype=bindings.tensor_dtype)
        target[0] = record
        del source, record
        gc.collect()
        self.assertEqual(target.sizes, (2, 3))
        self.assertEqual(target.strides, (3, 1))

    def test_rank_change_clears_borrowed_strides(self):
        source = bindings.Tensor()
        source.sizes = (2, 3)
        source.strides = (3, 1)
        borrowed = bindings.Tensor.from_ptr(source.ptr, owner=source)
        borrowed.sizes = (2, 3, 4, 5)
        self.assertIsNone(borrowed.strides)

    def test_binding_from_buffer_keeps_export(self):
        storage = bytearray(bindings.tensor_dtype.itemsize)
        tensor = bindings.Tensor.from_buffer(storage)
        with self.assertRaises(BufferError):
            storage.extend(b"\0")
        del tensor
        gc.collect()
        storage.extend(b"\0")

class ApiTest(unittest.TestCase):
    def test_version(self):
        self.assertEqual(nd.get_version(), 10000 * nd.version()[0] + 100 * nd.version()[1] + nd.version()[2])
        self.assertGreaterEqual(nd.version(), (0, 2, 0))

    def test_stream_is_required(self):
        with self.assertRaises(TypeError):
            nd.api._stream_ptr(None)

    def test_destroy_null_outside_group_is_noop(self):
        bindings.destroy(0)

    def test_group_end_without_start(self):
        with self.assertRaises(nd.NdError) as ctx:
            nd.group_end()
        self.assertEqual(ctx.exception.status, INVALID_USAGE)

    def test_rejected_call_fails_group(self):
        nd.group_start()
        nd.group_start()
        with self.assertRaises(nd.NdError):
            bindings.destroy(0)
        nd.group_end()  # inner end reports nothing
        with self.assertRaises(nd.NdError) as ctx:
            nd.group_end()
        self.assertEqual(ctx.exception.status, INVALID_USAGE)
        with self.assertRaises(nd.NdError):
            nd.group_end()  # the group is closed

    def test_context_manager_aborts_on_exception(self):
        with self.assertRaises(KeyError):
            with nd.group():
                with nd.group():
                    raise KeyError("body")
        with self.assertRaises(nd.NdError):
            nd.group_end()  # both levels were closed

    def test_empty_group(self):
        with nd.group():
            pass

    def test_error_is_nccl_error(self):
        from nccl.bindings.nccl import NCCLError
        self.assertTrue(issubclass(nd.NdError, NCCLError))
        self.assertIn("ncclInvalidUsage", str(nd.NdError(INVALID_USAGE)))


if __name__ == "__main__":
    unittest.main()
