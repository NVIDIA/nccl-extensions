# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""Handles, tensor descriptors and collective entry points for NCCL ND."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from nccl._extensions._runtime import NATIVE_CALL_LOCK
from nccl._extensions.bindings import nccl_nd as _nd
from nccl.core.typing import NcclDataType, NcclInvalid

_TORCH_DTYPES = {
    "float16": NcclDataType.FLOAT16,
    "half": NcclDataType.FLOAT16,
    "bfloat16": NcclDataType.BFLOAT16,
    "float32": NcclDataType.FLOAT32,
    "float": NcclDataType.FLOAT32,
}

_SUPPORTED_DTYPES = frozenset(_TORCH_DTYPES.values())

# numpy typestr from __cuda_array_interface__; bfloat16 has none.
_TYPESTR_DTYPES = {
    "<f2": NcclDataType.FLOAT16,
    "<f4": NcclDataType.FLOAT32,
}


def get_version() -> int:
    """Return the loaded library's ``NCCL_ND_VERSION_CODE`` (major*10000 + minor*100 + patch)."""
    return _nd.get_version()


def version() -> tuple[int, int, int]:
    """Return the loaded library's (major, minor, patch)."""
    code = get_version()
    return code // 10000, code // 100 % 100, code % 100


def _dtype(dtype: object) -> NcclDataType:
    name = str(dtype).removeprefix("torch.")
    try:
        if name in _TORCH_DTYPES:
            result = _TORCH_DTYPES[name]
        elif isinstance(dtype, NcclDataType):
            result = dtype
        else:
            result = NcclDataType(dtype)
    except (TypeError, ValueError, NcclInvalid) as exc:
        raise TypeError(f"unsupported dtype {dtype!r}") from exc
    if result not in _SUPPORTED_DTYPES:
        raise TypeError(f"unsupported dtype {dtype!r}; ND supports float16, bfloat16 and float32")
    return result


def _handle_value(obj: object, attr: str, name: str) -> int:
    if isinstance(obj, int):
        return obj
    value = getattr(obj, attr, None)
    if isinstance(value, int):
        return value
    raise TypeError(f"{name} must be an int or expose .{attr} as an int")


def _stream_ptr(stream: object) -> int:
    if stream is None:
        raise TypeError("stream is required: ND runs only on an explicit nondefault CUDA stream")
    if isinstance(stream, int):
        return stream
    cuda_stream = getattr(stream, "cuda_stream", None)
    if isinstance(cuda_stream, int):
        return cuda_stream
    protocol = getattr(stream, "__cuda_stream__", None)
    if callable(protocol):
        value = protocol()
        return int(value[-1]) if isinstance(value, tuple) else int(value)
    handle = getattr(stream, "handle", None)
    if handle is not None:
        return int(handle)
    raise TypeError("stream must be an int, a torch CUDA stream, or expose __cuda_stream__")


def _shape(shape: Sequence[int]) -> tuple[int, ...]:
    out = tuple(int(dim) for dim in shape)
    if not out:
        raise ValueError("shape must have at least one dimension")
    if any(dim <= 0 for dim in out):
        raise ValueError(f"shape extents must be positive, got {out}")
    return out


def _dense_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides, stride = [], 1
    for dim in reversed(shape):
        strides.append(stride)
        stride *= dim
    return tuple(reversed(strides))


class Tensor:
    """ND tensor descriptor: an ``ncclNdTensor_t`` plus the Python objects it refers to.

    Build an input with :meth:`from_window` and an output with
    :meth:`from_buffer`. The descriptor keeps the window and buffer objects
    alive while it lives, but GPU work outlives the call: keep the storage and
    the window registered until the stream completes, and through every replay
    of a CUDA graph that captured the call.
    """

    __slots__ = ("_desc", "_keep")

    def __init__(self) -> None:
        raise TypeError("use Tensor.from_window() or Tensor.from_buffer()")

    @classmethod
    def _new(cls, shape, dtype, strides, keep) -> Tensor:
        self = object.__new__(cls)
        self._desc = _nd.Tensor()
        self._desc.sizes = _shape(shape)
        self._desc.strides = None if strides is None else tuple(int(s) for s in strides)
        self._desc.datatype = int(_dtype(dtype))
        self._keep = keep
        return self

    @classmethod
    def from_window(
        cls,
        window: object,
        shape: Sequence[int],
        dtype: object,
        offset: int = 0,
        strides: Sequence[int] | None = None,
    ) -> Tensor:
        """Describe an input stored in a symmetric window.

        ``window`` is an NCCL4Py ``RegisteredWindowHandle`` registered with
        ``WindowFlag.COLL_SYMMETRIC`` on the handle's communicator, or a raw
        ``ncclWindow_t`` integer. ``offset`` is in bytes from the window base.
        """
        win = _handle_value(window, "handle", "window")
        if win == 0:
            raise ValueError("window is not registered (null ncclWindow_t)")
        if int(offset) < 0:
            raise ValueError("offset must be non-negative")
        self = cls._new(shape, dtype, strides, window)
        self._desc.win_hdl = win
        self._desc.win_offset = int(offset)
        return self

    @classmethod
    def from_buffer(
        cls,
        buffer: object,
        shape: Sequence[int] | None = None,
        dtype: object | None = None,
        strides: Sequence[int] | None = None,
    ) -> Tensor:
        """Describe output device storage.

        ``buffer`` is a torch tensor or an object with
        ``__cuda_array_interface__``, which supply shape, dtype and strides;
        or a raw device pointer integer with explicit ``shape`` and ``dtype``,
        where the caller guarantees the storage is large enough. ``strides``
        are in elements.
        """
        if isinstance(buffer, int):
            if shape is None or dtype is None:
                raise ValueError("shape and dtype are required for a raw pointer")
            ptr = buffer
        elif shape is not None or dtype is not None or strides is not None:
            raise ValueError(
                "shape, dtype and strides come from the buffer; "
                "pass a raw pointer to describe storage differently"
            )
        elif callable(getattr(buffer, "data_ptr", None)) and hasattr(buffer, "stride"):
            ptr = int(buffer.data_ptr())
            shape = tuple(buffer.shape)
            dtype = buffer.dtype
            if not buffer.is_contiguous():
                strides = tuple(buffer.stride())
        else:
            cai = getattr(buffer, "__cuda_array_interface__", None)
            if cai is None:
                raise TypeError(
                    "buffer must be a torch tensor, a __cuda_array_interface__ object or an int"
                )
            if cai["data"][1]:
                raise ValueError("output storage is read-only")
            ptr = int(cai["data"][0])
            shape = tuple(cai["shape"])
            typestr = cai["typestr"]
            if typestr not in _TYPESTR_DTYPES:
                raise TypeError(f"unsupported typestr {typestr!r}")
            dtype = _TYPESTR_DTYPES[typestr]
            if cai.get("strides") is not None:
                itemsize = int(cai["typestr"][2:])
                if any(s <= 0 or s % itemsize for s in cai["strides"]):
                    raise ValueError("strides must be positive multiples of the element size")
                strides = tuple(s // itemsize for s in cai["strides"])
        if ptr == 0:
            raise ValueError("output storage must not be null")
        if strides is not None and tuple(strides) == _dense_strides(_shape(shape)):
            strides = None
        self = cls._new(shape, dtype, strides, buffer)
        self._desc.data = ptr
        return self

    @property
    def shape(self) -> tuple[int, ...]:
        return self._desc.sizes

    @property
    def dtype(self) -> NcclDataType:
        return NcclDataType(self._desc.datatype)

    @property
    def ptr(self) -> int:
        """Address of the ``ncclNdTensor_t``."""
        return self._desc.ptr

    @property
    def is_window(self) -> bool:
        return self._desc.win_hdl != 0

    def __repr__(self) -> str:
        where = (
            f"window=0x{self._desc.win_hdl:x}+{self._desc.win_offset}"
            if self.is_window
            else f"data=0x{self._desc.data:x}"
        )
        return f"nccl.nd.Tensor(shape={self.shape}, dtype={self.dtype.name}, {where})"


def _as_output(output: object) -> Tensor:
    return output if isinstance(output, Tensor) else Tensor.from_buffer(output)


class Handle:
    """One rank's ND handle on a communicator.

    Creation is collective over ``comm`` and must happen outside CUDA graph
    capture and outside an ND group. The handle borrows ``comm``: keep the
    communicator alive until :meth:`destroy`. Destroy explicitly, after the
    handle's work and every graph replay that uses it have completed; the
    handle is not destroyed by garbage collection.
    """

    __slots__ = ("_ptr", "_comm", "__weakref__")

    def __init__(self, comm: object) -> None:
        comm_ptr = _handle_value(comm, "ptr", "comm")
        if comm_ptr == 0:
            raise ValueError("comm must be an initialized communicator")
        with NATIVE_CALL_LOCK:
            self._ptr = _nd.create(comm_ptr)
        self._comm = comm

    @property
    def ptr(self) -> int:
        """The ``ncclNdHandle_t`` value; 0 after :meth:`destroy`."""
        return self._ptr

    @property
    def comm(self) -> object:
        return self._comm

    def destroy(self) -> None:
        """Destroy the handle. Repeated calls are no-ops.

        Raises :class:`NdError` and keeps the handle when called inside an ND
        group (which that call also invalidates).
        """
        with NATIVE_CALL_LOCK:
            if self._ptr == 0:
                return
            _nd.destroy(self._ptr)
            self._ptr = 0
            self._comm = None

    def all_to_all(
        self,
        input: Tensor,
        output: object,
        scatter_dim: int,
        gather_dim: int,
        *,
        stream: object,
    ) -> None:
        """Enqueue (or, inside a group, record) one redistribution.

        ``Y_d = concat_s(split(X_s, P, scatter_dim)[d], gather_dim)``. For
        2-D [S, H], (scatter_dim, gather_dim) is (1, 0) or (0, 1); for 4-D
        [B, S, H, D], (2, 1) or (1, 2). ``input`` must come from
        :meth:`Tensor.from_window`; ``output`` is a :class:`Tensor` or anything
        :meth:`Tensor.from_buffer` accepts. ``stream`` must be an explicit
        nondefault stream.
        """
        if self._ptr == 0:
            raise NcclInvalid("Cannot all_to_all: Handle has been destroyed")
        if not isinstance(input, Tensor) or not input.is_window:
            raise TypeError("input must be a window-backed nccl.nd.Tensor (Tensor.from_window)")
        out = _as_output(output)
        if out.is_window:
            raise TypeError("output must describe device storage, not a window")
        _nd.all_to_all(
            self._ptr, input.ptr, out.ptr, int(scatter_dim), int(gather_dim), _stream_ptr(stream)
        )

    def __enter__(self) -> Handle:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.destroy()

    def __repr__(self) -> str:
        state = f"0x{self._ptr:x}" if self._ptr else "destroyed"
        return f"nccl.nd.Handle({state})"


def group_start() -> None:
    """Open one ND group level on this host thread."""
    _nd.group_start()


def group_end() -> None:
    """Close one ND group level; the outermost end enqueues the recorded calls."""
    _nd.group_end()


def _abort_group() -> None:
    # The C API has no abort. ncclNdDestroy(NULL) inside a group is documented
    # to fail and invalidate the group, so the end below enqueues nothing.
    try:
        _nd.destroy(0)
    except _nd.NCCLNdError:
        pass
    try:
        _nd.group_end()
    except _nd.NCCLNdError:
        pass


@contextmanager
def group() -> Iterator[None]:
    """Record ``all_to_all`` calls and enqueue them together on exit.

    If the body raises, the group is invalidated and closed so that nothing
    is enqueued on this rank, and the exception propagates. The rejection is
    local: peers that completed their group still wait for this rank.
    """
    group_start()
    try:
        yield
    except BaseException:
        _abort_group()
        raise
    group_end()
