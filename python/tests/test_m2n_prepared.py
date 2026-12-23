# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU boundary tests with real binding structs and a recording native call."""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from nccl._extensions.bindings import nccl_m2n as bindings
from nccl.core.typing import NcclInvalid
from nccl.m2n import DistTensor, Handle, Mesh, Replicate, Shard


def descriptor(pointer=None, *, shape=(8, 4), dtype="float32", mesh=None, placements=None):
    return DistTensor(
        pointer,
        shape,
        dtype,
        mesh=mesh or Mesh((2,), start_rank=0),
        placements=placements or (Shard(0),),
    )


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def record(handle, comm, src, dst, stream):
        # The native group path owns a copy on enqueue; retain copies here to
        # inspect submissions after later calls have reused the preparation.
        recorded.append((bindings.DistTensor.from_ptr(src), bindings.DistTensor.from_ptr(dst)))

    monkeypatch.setattr(bindings, "reshard", record)
    monkeypatch.setattr(bindings, "finalize", lambda ptr: None)
    return recorded


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_current_pointers_none_and_aliases_match_ordinary(calls, dtype):
    handle = Handle(1)
    prepared = handle.prepare_reshard(descriptor(dtype=dtype), descriptor(dtype=dtype))
    for src, dst in [(123, None), (None, 456), (789, 789), (333, 444), (None, None)]:
        handle.reshard(2, descriptor(src, dtype=dtype), descriptor(dst, dtype=dtype))
        handle.reshard(
            2, descriptor(src, dtype=dtype), descriptor(dst, dtype=dtype), prepared=prepared
        )
        for ordinary, cached in zip(calls[-2], calls[-1], strict=True):
            assert ordinary.dataPtr == cached.dataPtr
            assert ordinary.localShape == cached.localShape
            assert ordinary.dtype == cached.dtype
            assert ordinary.placements == cached.placements
            left = bindings.Mesh.from_ptr(ordinary.mesh)
            right = bindings.Mesh.from_ptr(cached.mesh)
            assert left == right
    assert calls[1][0].dataPtr == 123
    assert calls[1][1].dataPtr == 0


@pytest.mark.parametrize("side", ["src", "dst"])
@pytest.mark.parametrize(
    "change",
    [
        {"shape": (4, 8)},
        {"shape": (8, 4, 1)},
        {"dtype": "bfloat16"},
        {"mesh": Mesh((1,))},
        {"mesh": Mesh((2, 1))},
        {"mesh": Mesh((2,), start_rank=2)},
        {"placements": (Replicate(),)},
    ],
)
def test_every_geometry_change_is_rejected(calls, side, change):
    handle = Handle(1)
    prepared = handle.prepare_reshard(descriptor(), descriptor())
    src, dst = descriptor(123), descriptor(456)
    if side == "src":
        src = descriptor(123, **change)
    else:
        dst = descriptor(456, **change)
    with pytest.raises(NcclInvalid):
        handle.reshard(2, src, dst, prepared=prepared)
    assert not calls


def test_owner_and_destroyed_handle_are_rejected(calls):
    handle = Handle(1)
    prepared = handle.prepare_reshard(descriptor(), descriptor())
    with pytest.raises(NcclInvalid, match="different handle"):
        Handle(1).reshard(2, descriptor(), descriptor(), prepared=prepared)
    handle.destroy()
    with pytest.raises(NcclInvalid, match="destroyed"):
        handle.reshard(2, descriptor(), descriptor(), prepared=prepared)
    with pytest.raises(NcclInvalid, match="destroyed"):
        handle.prepare_reshard(descriptor(), descriptor())
    assert not calls


def test_each_call_has_private_header_and_fixed_backing(monkeypatch):
    handle = Handle(1)
    prepared = handle.prepare_reshard(descriptor(), descriptor())
    headers = []

    def capture(handle, comm, src, dst, stream):
        # Snapshot headers while the high-level call still owns them.
        import numpy as np

        values = []
        for ptr in (src, dst):
            struct = bindings.DistTensor.from_ptr(ptr, owner=prepared)
            values.append(np.frombuffer(struct, dtype=bindings.dist_tensor_dtype).copy())
        headers.append(values)

    monkeypatch.setattr(bindings, "reshard", capture)
    handle.reshard(2, descriptor(123), descriptor(456), prepared=prepared)
    handle.reshard(2, descriptor(789), descriptor(), prepared=prepared)
    assert headers[0][0]["dataPtr"][0] == 123
    assert headers[1][0]["dataPtr"][0] == 789
    assert headers[0][0]["localShape"][0] == headers[1][0]["localShape"][0]
    assert prepared._src.header["dataPtr"][0] == 0
    assert not prepared._src.header.flags.writeable
    a = prepared._src.bind(descriptor(123))
    b = prepared._src.bind(descriptor(456))
    assert a.ptr != b.ptr
    assert a.dataPtr == 123
    assert b.dataPtr == 456


def test_public_binding_mutation_cannot_poison_preparation(calls):
    handle = Handle(1)
    template = descriptor()
    prepared = handle.prepare_reshard(template, template)
    public = template.as_binding()
    public.struct.localShape = (999, 999)
    public.struct.dataPtr = 999
    handle.reshard(2, descriptor(123), descriptor(), prepared=prepared)
    assert calls[0][0].localShape == (8, 4)
    assert calls[0][0].dataPtr == 123


def test_preparation_does_not_retain_template_buffers(calls):
    class Tensor:
        shape = (8, 4)
        dtype = "float32"
        is_cuda = True

        def data_ptr(self):
            return 123

    tensor = Tensor()
    ref = weakref.ref(tensor)
    template = descriptor(tensor)
    handle = Handle(1)
    prepared = handle.prepare_reshard(template, descriptor())
    del template, tensor
    gc.collect()
    assert ref() is None
    handle.reshard(2, descriptor(321), descriptor(), prepared=prepared)
    assert calls[-1][0].dataPtr == 321


def test_native_failure_does_not_mutate_prepared_state(monkeypatch):
    handle = Handle(1)
    prepared = handle.prepare_reshard(descriptor(), descriptor())

    def fail(*args):
        raise RuntimeError("native failed")

    monkeypatch.setattr(bindings, "reshard", fail)
    with pytest.raises(RuntimeError, match="native failed"):
        handle.reshard(2, descriptor(123), descriptor(456), prepared=prepared)
    assert prepared._src.header["dataPtr"][0] == 0
    assert prepared._dst.header["dataPtr"][0] == 0
    # This checks metadata isolation, not whether a failed native group is retryable.


def test_concurrent_calls_capture_their_own_pointers(calls):
    handle = Handle(1)
    prepared = handle.prepare_reshard(descriptor(), descriptor())
    start = threading.Barrier(4)

    def submit(i):
        start.wait(timeout=5)
        handle.reshard(2, descriptor(100 + i), descriptor(200 + i), prepared=prepared)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(submit, range(4)))
    assert sorted((a.dataPtr, b.dataPtr) for a, b in calls) == [
        (100 + i, 200 + i) for i in range(4)
    ]


def test_invalid_descriptor_type_does_not_reach_native(calls):
    handle = Handle(1)
    with pytest.raises(TypeError, match="DistTensor"):
        handle.prepare_reshard(object(), descriptor())
    prepared = handle.prepare_reshard(descriptor(), descriptor())
    with pytest.raises(TypeError, match="DistTensor"):
        handle.reshard(2, object(), descriptor(), prepared=prepared)
    assert not calls
