# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.2.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

cimport cpython as _cyb_cpython
cimport cpython.buffer as _cyb_cpython_buffer
from libc.stdint cimport intptr_t
from libc.stdlib cimport (
    calloc as _cyb_calloc,
    free as _cyb_free,
    malloc as _cyb_malloc,
)
from libc.string cimport (
    memcmp as _cyb_memcmp,
    memcpy as _cyb_memcpy,
)

import numpy as _numpy

cdef _cyb___getbuffer(object self, _cyb_cpython.Py_buffer *buffer, void *ptr, int size, bint readonly):
    buffer.buf = <char *>ptr
    buffer.format = 'b'
    buffer.internal = NULL
    buffer.itemsize = 1
    buffer.len = size
    buffer.ndim = 1
    buffer.obj = self
    buffer.readonly = readonly
    buffer.shape = &buffer.len
    buffer.strides = &buffer.itemsize
    buffer.suboffsets = NULL

cdef class _CybBufferOwner:
    cdef _cyb_cpython.Py_buffer view
    cdef bint acquired

    def __cinit__(self, buffer):
        _cyb_cpython.PyObject_GetBuffer(buffer, &self.view, _cyb_cpython_buffer.PyBUF_SIMPLE)
        self.acquired = True

    def __dealloc__(self):
        if self.acquired:
            _cyb_cpython.PyBuffer_Release(&self.view)


cdef _cyb_from_buffer(buffer, size, lowpp_type):
    cdef _CybBufferOwner owner = _CybBufferOwner(buffer)
    if owner.view.itemsize != 1:
        raise ValueError("buffer itemsize must be 1 byte")
    if owner.view.len != size:
        raise ValueError(f"buffer length must be {size} bytes")
    return lowpp_type.from_ptr(<intptr_t><void *>owner.view.buf, owner.view.readonly, owner)

cdef _cyb_from_data(data, dtype_name, expected_dtype, lowpp_type):
    # _numpy.recarray is a subclass of _numpy.ndarray, so implicitly handled here.
    if isinstance(data, lowpp_type):
        return data
    if not isinstance(data, _numpy.ndarray):
        raise TypeError("data argument must be a NumPy ndarray")
    if data.size != 1:
        raise ValueError("data array must have a size of 1")
    if data.dtype != expected_dtype:
        raise ValueError(f"data array must be of dtype {dtype_name}")
    return lowpp_type.from_ptr(data.ctypes.data, not data.flags.writeable, data)


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython  # NOQA
from libcpp.vector cimport vector

from ._internal.utils cimport (nested_resource, nullable_unique_ptr,
                              get_resource_ptr, get_nested_resource_ptr)

_version_span = "with version 0.2.0"
__version__ = _version_span.split()[-1]

# NCCL_VERSION(X,Y,Z) = X*10000 + Y*100 + Z (NCCL >= 2.9).
_version_parts = __version__.split(".")
__version_code__ = (
    int(_version_parts[0]) * 10000 + int(_version_parts[1]) * 100 + int(_version_parts[2])
)


###############################################################################
# POD
###############################################################################

cdef _get_tensor_dtype_offsets():
    cdef ncclNdTensor_t pod
    return _numpy.dtype({
        'names': ['ndim', 'datatype', 'data', 'win_hdl', 'win_offset', 'sizes', 'strides'],
        'formats': [_numpy.uint32, _numpy.dtype(('V', sizeof(ncclDataType_t))), _numpy.intp, _numpy.dtype(('V', sizeof(ncclWindow_t))), _numpy.uint64, _numpy.intp, _numpy.intp],
        'offsets': [
            (<intptr_t>&(pod.ndim)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.datatype)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.data)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.win_hdl)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.win_offset)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.sizes)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.strides)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(ncclNdTensor_t),
    })

tensor_dtype = _get_tensor_dtype_offsets()

cdef class Tensor:
    """Empty-initialize an instance of `ncclNdTensor_t`.


    .. seealso:: `ncclNdTensor_t`
    """
    cdef:
        ncclNdTensor_t *_ptr
        object _owner
        bint _owned
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = <ncclNdTensor_t *>_cyb_calloc(1, sizeof(ncclNdTensor_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Tensor")
        self._owner = None
        self._owned = True
        self._readonly = False
        self._refs = {}

    def __dealloc__(self):
        cdef ncclNdTensor_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            _cyb_free(ptr)

    def __repr__(self):
        return f"<{__name__}.Tensor object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Tensor other_
        if not isinstance(other, Tensor):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(ncclNdTensor_t)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(ncclNdTensor_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        cdef ncclNdTensor_t *ptr
        if key == 0 and isinstance(val, _numpy.ndarray):
            if val.size != 1 or val.dtype != tensor_dtype:
                raise ValueError("descriptor array must hold one element of tensor_dtype")
            val = _numpy.ascontiguousarray(val)
            if self._owned and self._ptr != NULL:
                ptr = self._ptr
            else:
                ptr = <ncclNdTensor_t *>_cyb_malloc(sizeof(ncclNdTensor_t))
                if ptr == NULL:
                    raise MemoryError("Error allocating Tensor")
            _cyb_memcpy(<void*>ptr, <void*><intptr_t>val.ctypes.data, sizeof(ncclNdTensor_t))
            self._ptr = ptr
            self._owner = None
            self._owned = True
            self._readonly = False
            self._refs = {}
            try:
                strides = self.strides
                if self._ptr[0].sizes != NULL:
                    self.sizes = self.sizes
                self.strides = strides
            except BaseException:
                self._ptr[0].sizes = NULL
                self._ptr[0].strides = NULL
                self._refs = {}
                raise
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def ndim(self):
        return self._ptr[0].ndim

    @ndim.setter
    def ndim(self, val):
        if self._readonly:
            raise ValueError("This Tensor instance is read-only")
        raise AttributeError("ndim follows sizes; assign sizes instead")

    @property
    def datatype(self):
        """: """
        return self._ptr[0].datatype

    @datatype.setter
    def datatype(self, val):
        if self._readonly:
            raise ValueError("This Tensor instance is read-only")
        self._ptr[0].datatype = val

    @property
    def data(self):
        """int: """
        return <intptr_t>(self._ptr[0].data)

    @data.setter
    def data(self, val):
        if self._readonly:
            raise ValueError("This Tensor instance is read-only")
        self._ptr[0].data = <void *><intptr_t>val

    @property
    def win_hdl(self):
        return <intptr_t>self._ptr[0].win_hdl

    @win_hdl.setter
    def win_hdl(self, val):
        if self._readonly:
            raise ValueError("This Tensor instance is read-only")
        self._ptr[0].win_hdl = <ncclWindow_t><intptr_t>val

    @property
    def win_offset(self):
        """int: """
        return self._ptr[0].win_offset

    @win_offset.setter
    def win_offset(self, val):
        if self._readonly:
            raise ValueError("This Tensor instance is read-only")
        self._ptr[0].win_offset = val

    @property
    def sizes(self):
        if self._ptr[0].sizes == NULL:
          return ()
        return tuple(self._ptr[0].sizes[d] for d in range(self._ptr[0].ndim))

    @sizes.setter
    def sizes(self, val):
        if self._readonly:
            raise ValueError("This Tensor instance is read-only")
        sizes = _numpy.ascontiguousarray(val, dtype=_numpy.uintp)
        if sizes.ndim != 1 or not 1 <= len(sizes) <= NCCL_ND_MAX_DIMS:
          raise ValueError(f"sizes must have 1..{NCCL_ND_MAX_DIMS} entries")
        if len(sizes) != self._ptr[0].ndim:
          self._refs.pop("strides", None)
          self._ptr[0].strides = NULL
        self._refs["sizes"] = sizes
        self._ptr[0].sizes = <size_t*><intptr_t>sizes.ctypes.data
        self._ptr[0].ndim = len(sizes)

    @property
    def strides(self):
        if self._ptr[0].strides == NULL:
          return None
        return tuple(self._ptr[0].strides[d] for d in range(self._ptr[0].ndim))

    @strides.setter
    def strides(self, val):
        if self._readonly:
            raise ValueError("This Tensor instance is read-only")
        if val is None:
          self._refs.pop("strides", None)
          self._ptr[0].strides = NULL
          return
        strides = _numpy.ascontiguousarray(val, dtype=_numpy.uintp)
        if strides.ndim != 1 or len(strides) != self._ptr[0].ndim:
          raise ValueError("strides must have one entry per dimension; set sizes first")
        self._refs["strides"] = strides
        self._ptr[0].strides = <size_t*><intptr_t>strides.ctypes.data

    @staticmethod
    def from_buffer(buffer):
        """Create an Tensor instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(ncclNdTensor_t), Tensor)

    @staticmethod
    def from_data(data):
        """Create an Tensor instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `tensor_dtype` holding the data.
        """
        return _cyb_from_data(data, "tensor_dtype", tensor_dtype, Tensor)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Tensor instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Tensor obj = Tensor.__new__(Tensor)
        if owner is None:
            obj._ptr = <ncclNdTensor_t *>_cyb_malloc(sizeof(ncclNdTensor_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Tensor")
            _cyb_memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(ncclNdTensor_t))
            obj._owner = None
            obj._owned = True
            obj._readonly = False
            obj._refs = {}
            strides = obj.strides
            if obj._ptr[0].sizes != NULL:
                obj.sizes = obj.sizes
            obj.strides = strides
        else:
            obj._ptr = <ncclNdTensor_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._refs = obj._refs or {}
        obj._readonly = readonly
        return obj


###############################################################################
# Enum
###############################################################################




###############################################################################
# Error handling
###############################################################################

from nccl.bindings.nccl import NCCLError as _NCCLError
from ._internal.utils import FunctionNotFoundError


# Hand-written: derives from nccl4py's NCCLError so callers can catch either.
# ND has no last-error string; its library logs the reason as "NCCL ND WARN".

_RESULT_NAMES = {
    1: "ncclUnhandledCudaError",
    2: "ncclSystemError",
    3: "ncclInternalError",
    4: "ncclInvalidArgument",
    5: "ncclInvalidUsage",
    6: "ncclRemoteError",
    7: "ncclInProgress",
}


class NCCLNdError(_NCCLError):

    def __init__(self, status):
        self.status = int(status)
        name = _RESULT_NAMES.get(self.status, "unknown ncclResult_t")
        Exception.__init__(self, f"NCCL ND error {self.status} ({name})")

    def __reduce__(self):
        return (type(self), (self.status,))


@cython.profile(False)
cpdef inline check_status(int status):
    if status != 0:
        raise NCCLNdError(status)


###############################################################################
# Wrapper functions
###############################################################################

cpdef int get_version() except? -1:
    cdef int version
    with nogil:
        __status__ = ncclNdGetVersion(&version)
    check_status(__status__)
    return version


cpdef intptr_t create(intptr_t comm) except? 0:
    cdef Handle handle
    with nogil:
        __status__ = ncclNdCreate(&handle, <Comm>comm)
    check_status(__status__)
    return <intptr_t>handle


cpdef destroy(intptr_t handle):
    with nogil:
        __status__ = ncclNdDestroy(<Handle>handle)
    check_status(__status__)


cpdef all_to_all(intptr_t handle, intptr_t input, intptr_t output, int scatter_dim, int gather_dim, intptr_t stream):
    with nogil:
        __status__ = ncclNdAllToAll(<Handle>handle, <const ncclNdTensor_t*>input, <ncclNdTensor_t*>output, scatter_dim, gather_dim, <Stream>stream)
    check_status(__status__)


cpdef group_start():
    with nogil:
        __status__ = ncclNdGroupStart()
    check_status(__status__)


cpdef group_end():
    with nogil:
        __status__ = ncclNdGroupEnd()
    check_status(__status__)



# Hand-written: reports the .so the symbols resolved to; not a C entry point.
cpdef object get_library_path():
    from ._internal.nccl_nd import _inspect_loaded_library_path
    return _inspect_loaded_library_path()
