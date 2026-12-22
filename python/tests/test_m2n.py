# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installed-wheel descriptor tests; no GPU allocation or communication."""
import ctypes as C
from contextlib import contextmanager
import mmap
from pathlib import Path
import subprocess
import sys
import gc
import unittest
import weakref
import numpy as np
import nccl.m2n as m2n
from nccl._extensions.bindings import nccl_m2n as bindings

class Buffer:
    def __init__(self, shape=(8, 16)):
        self.__cuda_array_interface__ = dict(version=3, shape=shape,
            typestr="<f4", data=(0x1000, False), strides=None)

class ShardABI(C.Structure):
    _fields_ = [("index", C.c_uint32), ("count", C.c_uint32)]

class LocalABI(C.Structure):
    _fields_ = [("size", C.c_uint), ("magic", C.c_uint),
        ("data", C.c_void_p),
        ("shape", C.POINTER(C.c_size_t)), ("ndims", C.c_int),
        ("dtype", C.c_int)]

class InputsABI(C.Structure):
    _fields_ = [("size", C.c_uint), ("magic", C.c_uint), ("name", C.c_char_p),
                ("tensor", C.POINTER(LocalABI)), ("shards", C.POINTER(ShardABI))]

class MeshABI(C.Structure):
    _fields_ = [("size", C.c_size_t), ("version", C.c_uint),
        ("ndims", C.c_int), ("dims", C.c_void_p), ("startRank", C.c_int)]

class DistTensorABI(C.Structure):
    _fields_ = [("size", C.c_size_t), ("version", C.c_uint),
        ("dataPtr", C.c_void_p), ("localShape", C.c_void_p), ("ndims", C.c_int),
        ("dtype", C.c_int), ("mesh", C.c_void_p), ("placements", C.c_void_p)]

class DescriptorTests(unittest.TestCase):
    def test_legacy_numpy_mesh_schema(self):
        # Define the legacy schema independently of the exported current dtype.
        names = ["size", "version", "ndims", "dims", "startRank"]
        dtype = np.dtype(dict(names=names,
            formats=[np.uint64, np.uint32, np.int32, np.intp, np.int32],
            offsets=[getattr(MeshABI, name).offset for name in names], itemsize=C.sizeof(MeshABI)))
        self.assertEqual(bindings.mesh_dtype, dtype)
        array = np.zeros(1, dtype=dtype)
        mesh = m2n.Mesh([2, 4], start_rank=3).to_binding()
        C.memmove(array.ctypes.data, mesh.ptr, C.sizeof(MeshABI))
        self.assertEqual(array["size"][0], C.sizeof(MeshABI))
        wrapped = bindings.Mesh.from_data(array)
        self.assertEqual(wrapped.dims, (2, 4))
        self.assertEqual(wrapped.startRank, 3)
        self.assertEqual(wrapped.size_, array["size"][0])

    def test_legacy_numpy_dist_tensor_schema(self):
        names = ["size", "version", "dataPtr", "localShape", "ndims", "dtype", "mesh", "placements"]
        dtype = np.dtype(dict(names=names,
            formats=[np.uint64, np.uint32, np.intp, np.intp, np.int32,
                     np.dtype(("V", C.sizeof(C.c_int))), np.intp, np.intp],
            offsets=[getattr(DistTensorABI, name).offset for name in names], itemsize=C.sizeof(DistTensorABI)))
        self.assertEqual(bindings.dist_tensor_dtype, dtype)
        prepared = m2n.DistTensor(Buffer(), mesh=m2n.Mesh([2, 2]),
                                 placements=[m2n.Replicate(), m2n.Shard(0)]).as_binding()
        array = np.zeros(1, dtype=dtype)
        C.memmove(array.ctypes.data, prepared.struct.ptr, C.sizeof(DistTensorABI))
        self.assertEqual(array["size"][0], C.sizeof(DistTensorABI))
        wrapped = bindings.DistTensor.from_data(array)
        self.assertEqual(wrapped.localShape, (8, 16))
        self.assertEqual(wrapped.placements, (-1, 0))
        self.assertEqual(wrapped.size_, array["size"][0])
        # Config already used size_; its field name is deliberately unchanged.
        self.assertIn("size_", bindings.config_dtype.names)

    def test_legacy_mesh_value_equality(self):
        a = m2n.Mesh([2, 4], start_rank=3).to_binding()
        b = m2n.Mesh([2, 4], start_rank=3).to_binding()
        self.assertNotEqual(MeshABI.from_address(a.ptr).dims, MeshABI.from_address(b.ptr).dims)
        self.assertEqual(a, b)
        clone = bindings.Mesh.from_ptr(a.ptr, readonly=True)
        self.assertNotEqual(MeshABI.from_address(a.ptr).dims, MeshABI.from_address(clone.ptr).dims)
        self.assertEqual(a, clone)
        b.dims = (4, 2)
        self.assertNotEqual(a, b)
        b.dims = (2, 4)
        b.startRank = 4
        self.assertNotEqual(a, b)
        b.startRank = 3
        b.version += 1
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, object())

    def test_legacy_dist_tensor_value_equality(self):
        def prepared():
            return m2n.DistTensor(Buffer(), mesh=m2n.Mesh([2, 2]),
                                 placements=[m2n.Replicate(), m2n.Shard(0)]).as_binding()
        a, b = prepared(), prepared()
        # Preserve the legacy mesh-pointer identity rule, not recursive equality.
        self.assertNotEqual(a.struct, b.struct)
        b.struct.mesh = a.struct.mesh
        self.assertNotEqual(DistTensorABI.from_address(a.struct.ptr).localShape,
                            DistTensorABI.from_address(b.struct.ptr).localShape)
        self.assertNotEqual(DistTensorABI.from_address(a.struct.ptr).placements,
                            DistTensorABI.from_address(b.struct.ptr).placements)
        self.assertEqual(a.struct, b.struct)
        b.struct.localShape = (4, 32)
        self.assertNotEqual(a.struct, b.struct)
        b.struct.localShape = (8, 16)
        b.struct.placements = (0, -1)
        self.assertNotEqual(a.struct, b.struct)
        b.struct.placements = (-1, 0)
        b.struct.dataPtr = 0x2000
        self.assertNotEqual(a.struct, b.struct)
        b.struct.dataPtr = a.struct.dataPtr
        self.assertEqual(a.struct, b.struct)

    def test_legacy_mesh_dimensions_are_read_only(self):
        mesh = m2n.Mesh([4]).to_binding()
        for count in (1, 2):
            with self.subTest(count=count), self.assertRaises(AttributeError): mesh.ndims = count
        self.assertEqual(mesh.ndims, 1)  # Never read dims after a faulty setter.
        self.assertEqual(mesh.dims, (4,))
        mesh.dims = (2, 2)
        self.assertEqual(mesh.ndims, 2)

    def test_inputs_shards_follow_tensor_dimensions(self):
        local = bindings.LocalTensor()
        local.localShape = (8, 16)
        inputs = bindings.ReshardTensorInputs()
        with self.assertRaises(ValueError): inputs.shard = ((0, 1),)
        inputs.tensor = local
        inputs.shard = ((1, 2), (0, 1))
        self.assertEqual(inputs.shard, ((1, 2), (0, 1)))
        local.localShape = (16, 16)
        self.assertEqual(inputs.shard, ((1, 2), (0, 1)))
        local.localShape = (4, 8, 16)
        self.assertEqual(inputs.shard, ((1, 2), (0, 1)))
        self.assertEqual(LocalABI.from_address(inputs.tensor).ndims, 2)
        inputs.tensor = local  # Rebinding a changed dimension count clears shards.
        self.assertEqual(inputs.shard, ())
        self.assertFalse(InputsABI.from_address(inputs.ptr).shards)
        inputs.shard = ((0, 1),) * 3
        self.assertEqual(inputs.shard, ((0, 1),) * 3)

    def test_local_ndims_cannot_exceed_owned_arrays(self):
        local = bindings.LocalTensor()
        local.localShape = (8, 16)
        local.ndims = np.int64(2)
        for count in (-1, 0, 1, 3, 4):
            with self.subTest(count=count), self.assertRaises(ValueError): local.ndims = count
        with self.assertRaises(TypeError): local.ndims = 2.0
        with self.assertRaises(ValueError): local.localShape = ((4, 8), (8, 16))
        with self.assertRaises(ValueError): local.localShape = ()
        self.assertEqual(local.localShape, (8, 16))

    def test_local_and_inputs_getters_check_owned_array_lengths(self):
        local = bindings.LocalTensor()
        local.localShape = (8, 16)
        inputs = bindings.ReshardTensorInputs()
        inputs.tensor = local
        inputs.shard = ((1, 2), (0, 1))
        native = LocalABI.from_address(local.ptr)
        native.ndims = 3
        with self.assertRaises(ValueError): _ = local.localShape
        bound = LocalABI.from_address(inputs.tensor)
        bound.ndims = 3
        with self.assertRaises(ValueError): _ = inputs.shard
        native.ndims = bound.ndims = 2
        self.assertEqual(inputs.shard, ((1, 2), (0, 1)))
        clone = bindings.ReshardTensorInputs.from_ptr(inputs.ptr)
        self.assertEqual(clone.shard, inputs.shard)

    def test_shard_validation(self):
        self.assertEqual(m2n.TensorShard(0, 1).count, 1)
        self.assertEqual(m2n.TensorShard(2**32-2, 2**32-1).index, 2**32-2)
        for index, count in ((-1, 2), (2, 2), (0, 0), (0, 2**32)):
            with self.subTest(index=index, count=count), self.assertRaises(ValueError):
                m2n.TensorShard(index, count)
        with self.assertRaises(TypeError): m2n.TensorShard(0.5, 2)
        with self.assertRaises(TypeError): m2n.TensorShard(0, 1, 1)

    def test_contiguous_tensor_and_inputs_validation(self):
        self.assertEqual(C.sizeof(ShardABI), 8)
        local = m2n.LocalTensor(Buffer())
        shards = [m2n.TensorShard(0, 1)] * 2
        self.assertNotIn("shard", bindings.local_tensor_dtype.names)
        self.assertNotIn("layout", bindings.local_tensor_dtype.names)
        self.assertIn("shard", bindings.reshard_tensor_inputs_dtype.names)
        self.assertFalse(hasattr(m2n, "TensorLayout"))
        for name in ("", "bad\0name", None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                m2n.ReshardTensorInputs(name, local, shards)
        with self.assertRaises(TypeError): m2n.ReshardTensorInputs("x", object(), shards)
        with self.assertRaises(TypeError): m2n.ReshardTensorInputs("x", local, shards, scales=local)
        for invalid in (shards[:1], [m2n.Shard(0)]*2):
            with self.assertRaises(ValueError): m2n.ReshardTensorInputs("x", local, invalid)
        inputs = bindings.ReshardTensorInputs()
        with self.assertRaises(TypeError): inputs.tensor = 123
        inputs.tensor = local._as_binding()
        with self.assertRaises(ValueError): inputs.shard = ((0, 1, 0),)*2
        with self.assertRaises(TypeError): inputs.shard = ((0.5, 1),)*2

    def test_input_binding_clone_owns_metadata(self):
        local = m2n.LocalTensor(Buffer())
        prepared = m2n.ReshardTensorInputs("clone.weight", local,
            [m2n.TensorShard(1,2),m2n.TensorShard(0,1)])._as_binding()
        clone = bindings.ReshardTensorInputs.from_ptr(prepared.ptr)
        del prepared, local
        gc.collect()
        native = InputsABI.from_address(clone.ptr)
        self.assertEqual(native.size, C.sizeof(InputsABI))
        self.assertEqual(native.magic, 0x4d325254)
        self.assertEqual(native.name, b"clone.weight")
        self.assertEqual(native.shards[0].index, 1)
        self.assertEqual(native.tensor.contents.shape[0], 8)

    def test_local_metadata_and_retention(self):
        buffer = Buffer()
        owner = weakref.ref(buffer)
        local = m2n.LocalTensor(buffer)
        prepared = m2n.ReshardTensorInputs("layers.α.weight", local,
            [m2n.TensorShard(1, 2), m2n.TensorShard(0, 1)])._as_binding()
        del local, buffer
        gc.collect()
        bundle = InputsABI.from_address(prepared.ptr)
        self.assertEqual(bundle.name.decode(), "layers.α.weight")
        native = bundle.tensor.contents
        self.assertEqual(native.size, C.sizeof(LocalABI))
        self.assertEqual(native.magic, 0x4d32544e)
        self.assertEqual(native.ndims, 2)
        self.assertEqual(tuple(native.shape[i] for i in range(2)), (8, 16))
        self.assertEqual([(bundle.shards[i].index, bundle.shards[i].count) for i in range(2)], [(1, 2), (0, 1)])
        self.assertIsNone(owner())

    def test_tensor_retains_buffer_and_inputs_are_immutable(self):
        buffer = Buffer()
        owner = weakref.ref(buffer)
        local = m2n.LocalTensor(buffer)
        shards = [m2n.TensorShard(0, 1)] * 2
        inputs = m2n.ReshardTensorInputs("x", local, shards)
        shards.clear()
        self.assertEqual(len(inputs.shards), 2)
        del buffer
        gc.collect()
        self.assertIsNotNone(owner())
        with self.assertRaises(AttributeError): local.local_shape = (4, 32)
        with self.assertRaises(AttributeError): inputs.shards = ()
        # The same contiguous local buffer can have independent registrations.
        other = m2n.ReshardTensorInputs("y", local, [m2n.TensorShard(1, 2)]*2)
        self.assertEqual(inputs.shards[0].index, 0)
        self.assertEqual(other.shards[0].index, 1)

    def test_invalid_local_descriptors(self):
        with self.assertRaises(ValueError): m2n.LocalTensor(0, (8, 16), "float32")
        with self.assertRaises(ValueError): m2n.LocalTensor(0x1000)
        with self.assertRaises(ValueError): m2n.LocalTensor(Buffer(), (16, 8))
        with self.assertRaises(ValueError): m2n.LocalTensor(Buffer(), dtype="float16")
        with self.assertRaises(ValueError): m2n.LocalTensor(Buffer((0, 16)))
        buffer = Buffer()
        buffer.__cuda_array_interface__["strides"] = (128, 4)
        with self.assertRaises(ValueError): m2n.LocalTensor(buffer)
        with self.assertRaises(TypeError): m2n.LocalTensor(Buffer(), layout=0)

    def test_mutated_buffer_is_rejected(self):
        buffer = Buffer()
        local = m2n.LocalTensor(buffer)
        buffer.__cuda_array_interface__["data"] = (0x2000, False)
        with self.assertRaises(ValueError): local._check_buffer()

    def test_raw_pointer_and_ndims(self):
        for shape in ((16,), (8,16), (4,8,16)):
            local = m2n.LocalTensor(0x1000, local_shape=shape, dtype="float32")
            prepared = local._as_binding()
            self.assertEqual(LocalABI.from_address(prepared.ptr).ndims, len(shape))

    def test_legacy_binding_names_and_pointer_clones(self):
        for name in ("init", "finalize", "group_start", "group_end", "group_abort", "reshard", "reshard_with_window"):
            self.assertTrue(callable(getattr(bindings, name)))
        mesh = m2n.Mesh([2,2]).to_binding()
        clone = bindings.Mesh.from_ptr(mesh.ptr, readonly=True)
        del mesh
        gc.collect()
        self.assertEqual(clone.dims, (2,2))
        with self.assertRaises(ValueError): clone.dims = (4,)
        descriptor = m2n.DistTensor(Buffer(), mesh=m2n.Mesh([2,2]),
                                    placements=[m2n.Replicate(), m2n.Shard(0)])
        prepared = descriptor.as_binding()
        clone = bindings.DistTensor.from_ptr(prepared.struct.ptr)
        del descriptor, prepared
        gc.collect()
        self.assertEqual(clone.localShape, (8,16))
        self.assertEqual(clone.placements, (-1,0))

    def test_legacy_descriptors(self):
        mesh = m2n.Mesh([2, 2], start_rank=0)
        descriptor = m2n.DistTensor(Buffer(), mesh=mesh,
                                   placements=[m2n.Replicate(), m2n.Shard(0)])
        prepared = descriptor.as_binding()
        gc.collect()
        self.assertEqual(prepared.struct.localShape, (8,16))
        self.assertEqual(prepared.struct.placements, (-1,0))
        self.assertEqual(prepared.mesh.dims, (2,2))
        self.assertEqual(prepared.mesh.version, 2)
        self.assertEqual(prepared.struct.version, 2)
        self.assertEqual(m2n.Shard(1).dim, 1)

    def test_config_timeout_selects_version_3(self):
        # The library reads timeoutMs only from config version 3, so setting it must select 3.
        config = bindings.Config()
        self.assertEqual(config.version, 2)
        config.timeoutMs = 1500
        self.assertEqual((config.version, config.timeoutMs), (3, 1500))


class FutureLocal(C.Structure):
    _fields_ = [("known", LocalABI), ("tail", C.c_uint64)]


class FutureInputs(C.Structure):
    _fields_ = [("known", InputsABI), ("tail", C.c_uint64)]


@contextmanager
def guarded_bytes(data):
    """Place exactly data immediately before an inaccessible page (Linux)."""
    storage = mmap.mmap(-1, 2 * mmap.PAGESIZE)
    base = C.addressof(C.c_char.from_buffer(storage))
    libc = C.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [C.c_void_p, C.c_size_t, C.c_int]
    libc.mprotect.restype = C.c_int
    boundary = base + mmap.PAGESIZE
    if libc.mprotect(boundary, mmap.PAGESIZE, 0):
        storage.close()
        raise OSError(C.get_errno(), "mprotect")
    try:
        C.memmove(boundary - len(data), data, len(data))
        yield boundary - len(data)
    finally:
        if libc.mprotect(boundary, mmap.PAGESIZE, mmap.PROT_READ | mmap.PROT_WRITE):
            raise OSError(C.get_errno(), "mprotect restore")
        storage.close()


def tensor_fixture():
    shape = (C.c_size_t * 2)(8, 16)
    shards = (ShardABI * 2)(ShardABI(1, 2), ShardABI(0, 1))
    native = LocalABI()
    native.size = C.sizeof(native)
    native.magic = 0x4d32544e
    native.data = 0x1000
    native.shape = shape
    native.ndims = 2
    native.dtype = 7  # Metadata only: no GPU memory is accessed here.
    return native, shape, shards


def guarded_copy_case(case):
    local, shape, shards = tensor_fixture()
    if case == "current-local":
        with guarded_bytes(bytes(local)) as ptr:
            clone = bindings.LocalTensor.from_ptr(ptr)
        shape[0] = 99
        assert clone.localShape == (8, 16)
        assert clone.size_ == C.sizeof(LocalABI)
        return
    if case == "nested-current-local":
        name = C.create_string_buffer(b"guarded.weight")
        with guarded_bytes(bytes(local)) as tensor_ptr:
            inputs = InputsABI(C.sizeof(InputsABI), 0x4d325254,
                               C.cast(name, C.c_char_p), C.cast(tensor_ptr, C.POINTER(LocalABI)), shards)
            with guarded_bytes(bytes(inputs)) as ptr:
                clone = bindings.ReshardTensorInputs.from_ptr(ptr)
        name[0], shape[0], shards[0].index = b"X", 99, 0
        del inputs, local, shape, shards, name
        gc.collect()
        native = InputsABI.from_address(clone.ptr)
        assert clone.tensorName == b"guarded.weight"
        assert native.size == C.sizeof(InputsABI)
        assert native.tensor.contents.size == C.sizeof(LocalABI)
        assert native.tensor.contents.shape[0] == 8
        assert native.shards[0].index == 1
        return
    if case == "truncated-local":
        for declared in range(C.sizeof(LocalABI)):
            with guarded_bytes(bytes(C.c_uint(declared))) as ptr:
                try:
                    bindings.LocalTensor.from_ptr(ptr)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"accepted invalid local size {declared}")
        return
    if case == "truncated-inputs":
        for declared in range(C.sizeof(InputsABI)):
            with guarded_bytes(bytes(C.c_uint(declared))) as ptr:
                try:
                    bindings.ReshardTensorInputs.from_ptr(ptr)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"accepted invalid inputs size {declared}")
        return
    raise AssertionError(case)


class PointerRegressionTests(unittest.TestCase):
    def test_retained_placements_ignore_changed_or_null_mesh(self):
        mesh = bindings.Mesh()
        mesh.dims = (2,)
        tensor = bindings.DistTensor()
        tensor.mesh = mesh.ptr
        tensor.placements = (0,)
        mesh.dims = (2, 2)
        self.assertEqual(tensor.placements, (0,))
        tensor.mesh = 0
        self.assertEqual(tensor.placements, (0,))
        # A NULL placements pointer still represents no placements.
        DistTensorABI.from_address(tensor.ptr).placements = None
        self.assertEqual(tensor.placements, ())

    def test_foreign_placements_getter_still_uses_mesh(self):
        placements = (C.c_int * 2)(-1, 0)
        mesh = bindings.Mesh()
        mesh.dims = (2, 2)
        native = DistTensorABI()
        native.mesh = mesh.ptr
        native.placements = C.addressof(placements)
        tensor = bindings.DistTensor.from_ptr(C.addressof(native), owner=native)
        self.assertEqual(tensor.placements, (-1, 0))
        native.mesh = None
        self.assertEqual(tensor.placements, ())

    def test_owned_null_mesh_copy_clears_foreign_placements(self):
        for has_placements in (False, True):
            with self.subTest(has_placements=has_placements):
                placements = (C.c_int * 2)(-1, 0)
                native = DistTensorABI()
                native.size, native.version = C.sizeof(native), 2
                native.placements = C.addressof(placements) if has_placements else None
                clone = bindings.DistTensor.from_ptr(C.addressof(native))
                self.assertIsNone(DistTensorABI.from_address(clone.ptr).placements)
                self.assertEqual(clone.placements, ())
                self.assertEqual(native.placements, C.addressof(placements) if has_placements else None)

    def test_owned_placements_copy_is_independent(self):
        mesh = bindings.Mesh()
        mesh.dims = (2, 2)
        placements = (C.c_int * 2)(-1, 0)
        native = DistTensorABI()
        native.size, native.version = C.sizeof(native), 2
        native.mesh, native.placements = mesh.ptr, C.addressof(placements)
        clone = bindings.DistTensor.from_ptr(C.addressof(native))
        copied = DistTensorABI.from_address(clone.ptr)
        self.assertNotEqual(copied.mesh, native.mesh)
        self.assertNotEqual(copied.placements, native.placements)
        placements[0] = 1
        mesh.dims = (4,)
        del mesh, placements, native
        gc.collect()
        self.assertEqual(clone.placements, (-1, 0))
        self.assertEqual(MeshABI.from_address(copied.mesh).ndims, 2)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux guard-page regression")
    def test_short_copies_and_rejection_do_not_read_past_allocation(self):
        for case in ("current-local", "nested-current-local", "truncated-local", "truncated-inputs"):
            with self.subTest(case=case):
                child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--guard-case", case],
                                       text=True, capture_output=True, timeout=30)
                self.assertEqual(child.returncode, 0, child.stdout + child.stderr)

    def test_complete_and_future_copies_normalize_size_and_own_metadata(self):
        for future in (False, True):
            with self.subTest(future=future):
                local, shape, shards = tensor_fixture()
                tensor = FutureLocal(local, 0xffffffffffffffff) if future else local
                known = tensor.known if future else tensor
                known.size = C.sizeof(tensor)
                inputs = InputsABI(C.sizeof(InputsABI), 0x4d325254, b"future.weight",
                                   C.cast(C.pointer(tensor), C.POINTER(LocalABI)), shards)
                bundle = FutureInputs(inputs, 0xffffffffffffffff) if future else inputs
                (bundle.known if future else bundle).size = C.sizeof(bundle)
                clone = bindings.ReshardTensorInputs.from_ptr(C.addressof(bundle))
                direct = bindings.LocalTensor.from_ptr(C.addressof(tensor))
                shape[0], shards[0].index = 99, 0
                native = InputsABI.from_address(clone.ptr)
                self.assertEqual(native.size, C.sizeof(InputsABI))
                self.assertEqual(native.tensor.contents.size, C.sizeof(LocalABI))
                self.assertEqual(native.tensor.contents.shape[0], 8)
                self.assertEqual(native.shards[0].index, 1)
                self.assertEqual(direct.size_, C.sizeof(LocalABI))
                self.assertEqual(direct.localShape, (8, 16))
                self.assertEqual(clone.shard, ((1, 2), (0, 1)))
                self.assertEqual(direct.dataPtr, 0x1000)

    def test_owned_copies_reject_invalid_magic_including_nested_tensor(self):
        local, shape, shards = tensor_fixture()
        inputs = InputsABI(C.sizeof(InputsABI), 0x4d325254, b"bad.weight", C.pointer(local), shards)
        for bad in (0, 0x4d32544e ^ 1):
            local.magic = bad
            with self.subTest(local_magic=bad):
                with self.assertRaisesRegex(ValueError, "magic"):
                    bindings.LocalTensor.from_ptr(C.addressof(local))
                with self.assertRaisesRegex(ValueError, "magic"):
                    bindings.ReshardTensorInputs.from_ptr(C.addressof(inputs))
        local.magic = 0x4d32544e
        inputs.magic = 0
        with self.assertRaisesRegex(ValueError, "magic"):
            bindings.ReshardTensorInputs.from_ptr(C.addressof(inputs))

    def test_borrowed_pointer_path_and_owned_readonly_flag_are_preserved(self):
        local, shape, shards = tensor_fixture()
        borrowed = bindings.LocalTensor.from_ptr(C.addressof(local), owner=local)
        self.assertEqual(borrowed.ptr, C.addressof(local))
        borrowed.dataPtr = 0x2000
        self.assertEqual(local.data, 0x2000)
        clone = bindings.LocalTensor.from_ptr(C.addressof(local), readonly=True)
        self.assertNotEqual(clone.ptr, C.addressof(local))
        self.assertEqual(clone.localShape, (8, 16))
        with self.assertRaises(ValueError):
            clone.dataPtr = 0x3000


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--guard-case":
        guarded_copy_case(sys.argv[2])
    else:
        unittest.main()
