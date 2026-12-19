# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local descriptors and explicit connector/request lifetimes for the persistent API."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from operator import index
from typing import Sequence

from nccl._extensions.bindings import nccl_m2n as _bindings
from nccl._extensions._runtime import NATIVE_CALL_LOCK
from nccl.core.typing import NcclInvalid
from nccl.m2n.handle import _extract_ptr, _stream_ptr
from nccl.m2n.tensor import _resolve_buffer, _shape_tuple, normalize_dtype


class Role(IntEnum):
    SOURCE = 0
    DESTINATION = 1


@dataclass(frozen=True)
class TensorShard:
    """Logical coordinate and partition count along one tensor dimension."""
    index: int
    count: int

    def __post_init__(self) -> None:
        coordinate, count = index(self.index), index(self.count)
        if not 0 <= coordinate < count <= 0xffffffff:
            raise ValueError("TensorShard requires 0 <= index < count <= UINT32_MAX")
        object.__setattr__(self, "index", coordinate)
        object.__setattr__(self, "count", count)


@dataclass(frozen=True, init=False, eq=False)
class LocalTensor:
    """Immutable local metadata retaining its contiguous GPU buffer.

    Shape/dtype are inferred for tensor objects. Raw device pointers require
    explicit local_shape and dtype; their allocation lifetime is caller-managed.
    Metadata is copied by native Init. The buffer address must remain fixed for
    the entire request lifetime, including between executions.
    """
    buffer: object
    local_shape: tuple[int, ...]
    dtype: object
    data_ptr: int

    def __init__(self, buffer: object, local_shape: Sequence[int] | None = None,
                 dtype: object | None = None):
        ptr, inferred_shape, inferred_dtype = _resolve_buffer(buffer)
        if not ptr:
            raise ValueError("LocalTensor requires a non-null GPU buffer")
        if getattr(getattr(buffer, "device", None), "type", None) == "cpu":
            raise ValueError("LocalTensor requires a GPU buffer")
        if local_shape is None:
            local_shape = inferred_shape
        if dtype is None:
            dtype = inferred_dtype
        if local_shape is None or dtype is None:
            raise ValueError("raw pointers require local_shape and dtype")
        shape, dtype = _shape_tuple(local_shape), normalize_dtype(dtype)
        if any(d <= 0 for d in shape):
            raise ValueError("LocalTensor dimensions must be positive")
        if inferred_shape is not None and shape != inferred_shape:
            raise ValueError("local_shape must match the buffer shape")
        if inferred_dtype is not None and dtype != inferred_dtype:
            raise ValueError("dtype must match the buffer dtype")
        for key, value in dict(buffer=buffer, local_shape=shape,
                               dtype=dtype, data_ptr=ptr).items():
            object.__setattr__(self, key, value)

    def _check_buffer(self) -> None:
        ptr, shape, dtype = _resolve_buffer(self.buffer)
        if ptr != self.data_ptr or (shape is not None and shape != self.local_shape) or (
                dtype is not None and dtype != self.dtype):
            raise ValueError("request buffer pointer, shape or dtype changed after registration")

    def _as_binding(self):
        self._check_buffer()
        local = _bindings.LocalTensor()
        local.dataPtr = self.data_ptr
        local.localShape = self.local_shape
        local.ndims = len(self.local_shape)
        local.dtype = int(self.dtype)
        return local


@dataclass(frozen=True, eq=False)
class ReshardTensorInputs:
    """Matching name, local tensor, and one ownership coordinate per dimension."""
    name: str
    tensor: LocalTensor
    shards: tuple[TensorShard, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or "\0" in self.name:
            raise ValueError("tensor name must be a nonempty string without NUL")
        self.name.encode("utf-8")
        if not isinstance(self.tensor, LocalTensor):
            raise TypeError("tensor must be a LocalTensor")
        shards = tuple(self.shards)
        if len(shards) != len(self.tensor.local_shape) or any(not isinstance(s, TensorShard) for s in shards):
            raise ValueError("shards must contain one TensorShard per tensor dimension")
        object.__setattr__(self, "shards", shards)

    def _as_binding(self):
        inputs = _bindings.ReshardTensorInputs()
        inputs.tensorName = self.name
        inputs.tensor = self.tensor._as_binding()
        inputs.shard = tuple((s.index, s.count) for s in self.shards)
        return inputs


# Native requests keep raw addresses. A Python-only connector/request cycle is
# collectible, so pin live owners until explicit successful collective teardown.
# In-flight/failed resources must never be released by Python GC.
_live_connectors: dict[int, "Connector"] = {}


class Connector:
    """Collective connector owning strong references to its handle and comm.

    Use Handle.get_connector_from_comm to create. Init is local; Sync and
    destroy are collective, including ranks without local registrations.
    There is no collective cleanup from __del__. Operations must be serialized
    according to the native contract. This wrapper does not schedule transfers.
    """
    def __init__(self, ptr: int, handle: object, comm: object):
        self._ptr = int(ptr)
        self._handle = handle
        self._comm = comm
        self._requests: dict[int, Request] = {}

    @classmethod
    def _from_comm(cls, handle, comm):
        with NATIVE_CALL_LOCK:
            handle._check_valid("create connector")
            _bindings.require_persistent_api()
            ptr = _bindings.m2n_get_connector_from_comm(
                handle.ptr, _extract_ptr(comm, attr="ptr", name="comm"))
            connector = cls(ptr, handle, comm)
            _live_connectors[ptr] = connector
            return connector

    @property
    def ptr(self) -> int:
        if not self._ptr:
            raise NcclInvalid("Connector has been destroyed")
        return self._ptr

    def reshard_init(self, inputs: ReshardTensorInputs, role: Role) -> Request:
        if not isinstance(inputs, ReshardTensorInputs):
            raise TypeError("inputs must be ReshardTensorInputs")
        role = Role(role)
        with NATIVE_CALL_LOCK:
            prepared = inputs._as_binding()
            ptr = _bindings.m2n_reshard_init(self.ptr, int(prepared.ptr), int(role))
            request = Request(ptr, self, inputs.tensor)
            # Retain pending registrations even if the caller drops its reference.
            self._requests[ptr] = request
            return request

    def sync(self) -> None:
        """Prepare the pending generation on every connector rank; no transfer."""
        with NATIVE_CALL_LOCK:
            _bindings.m2n_sync(self.ptr)

    def destroy(self) -> None:
        with NATIVE_CALL_LOCK:
            if not self._ptr:
                return
            if self._requests:
                raise NcclInvalid("destroy all connector requests before destroying the connector")
            _bindings.connector_destroy(self._ptr)
            _live_connectors.pop(self._ptr, None)
            self._ptr = 0
            self._comm = self._handle = None


class Request:
    """Reusable request retaining its connector and buffer until destroy.

    Native state is authoritative: failed Sync requests remain destroyable;
    pending or in-flight requests cannot be destroyed. Exceptions preserve
    ownership so a failed operation cannot prematurely release GPU memory.
    """
    def __init__(self, ptr: int, connector: Connector, local: LocalTensor):
        self._ptr = int(ptr)
        self._connector = connector
        self._local = local
        self._stream = None

    @property
    def ptr(self) -> int:
        if not self._ptr:
            raise NcclInvalid("Request has been destroyed")
        return self._ptr

    def start(self, stream=None) -> None:
        """Submit outside groups/capture; None forwards the native null stream."""
        with NATIVE_CALL_LOCK:
            ptr = self.ptr
            self._local._check_buffer()
            stream_ptr = _stream_ptr(stream)
            self._stream = (self._stream, stream)
            _bindings.m2n_reshard_start(ptr, stream_ptr)
            self._stream = stream

    def wait(self) -> None:
        """Block the CPU for this execution. The Cython call releases the GIL."""
        with NATIVE_CALL_LOCK:
            _bindings.m2n_reshard_wait(self.ptr)
            self._stream = None

    def destroy(self) -> None:
        with NATIVE_CALL_LOCK:
            if not self._ptr:
                return
            _bindings.m2n_reshard_destroy(self._ptr)
            del self._connector._requests[self._ptr]
            self._ptr = 0
            self._local = self._connector = self._stream = None


__all__ = ["Connector", "LocalTensor", "Request", "ReshardTensorInputs", "Role",
           "TensorShard"]
