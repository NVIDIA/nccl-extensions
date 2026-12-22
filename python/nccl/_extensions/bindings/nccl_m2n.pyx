# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.3.1. Do not modify it directly.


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

from enum import IntEnum as _cyb_IntEnum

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

cdef _cyb_from_buffer(buffer, size, lowpp_type):
    cdef _cyb_cpython.Py_buffer view
    if _cyb_cpython.PyObject_GetBuffer(buffer, &view, _cyb_cpython_buffer.PyBUF_SIMPLE) != 0:
        raise TypeError("buffer argument does not support the buffer protocol")
    try:
        if view.itemsize != 1:
            raise ValueError("buffer itemsize must be 1 byte")
        if view.len != size:
            raise ValueError(f"buffer length must be {size} bytes")
        return lowpp_type.from_ptr(<intptr_t><void *>view.buf, view.readonly, buffer)
    finally:
        _cyb_cpython.PyBuffer_Release(&view)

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

_version_span = "with version 0.3.1"
__version__ = _version_span.split()[-1]

# NCCL_VERSION(X,Y,Z) = X*10000 + Y*100 + Z (NCCL >= 2.9).
_version_parts = __version__.split(".")
__version_code__ = (
    int(_version_parts[0]) * 10000 + int(_version_parts[1]) * 100 + int(_version_parts[2])
)


###############################################################################
# POD
###############################################################################

cdef _get_mesh_dtype_offsets():
    cdef ncclMesh_t pod
    return _numpy.dtype({
        'names': ['size', 'version', 'ndims', 'dims', 'startRank'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.int32, _numpy.intp, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ndims)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dims)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.startRank)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(ncclMesh_t),
    })

mesh_dtype = _get_mesh_dtype_offsets()

cdef class Mesh:
    """Initialize an instance of `ncclMesh_t` using configured defaults.


    .. seealso:: `ncclMesh_t`
    """
    cdef:
        ncclMesh_t *_ptr
        object _owner
        bint _owned
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = <ncclMesh_t *>_cyb_calloc(1, sizeof(ncclMesh_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Mesh")
        self._owner = None
        self._owned = True
        self._readonly = False
        self._refs = {}

        self._ptr[0].size = sizeof(ncclMesh_t)
        self._ptr[0].version = 2  # Unchanged legacy ABI, including pre-request libraries.

    def __dealloc__(self):
        cdef ncclMesh_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            _cyb_free(ptr)

    def __repr__(self):
        return f"<{__name__}.Mesh object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Mesh other_
        if not isinstance(other, Mesh):
            return False
        other_ = other
        return (
            self._ptr[0].size == other_._ptr[0].size
            and self._ptr[0].version == other_._ptr[0].version
            and self._ptr[0].ndims == other_._ptr[0].ndims
            and self._ptr[0].startRank == other_._ptr[0].startRank
            and self.dims == other_.dims
        )

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(ncclMesh_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <ncclMesh_t *>_cyb_malloc(sizeof(ncclMesh_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating Mesh")
            _cyb_memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(ncclMesh_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This Mesh instance is read-only")
        self._ptr[0].size = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This Mesh instance is read-only")
        self._ptr[0].version = val

    @property
    def ndims(self):
        """int: """
        return self._ptr[0].ndims

    @property
    def dims(self):
        if self._ptr[0].dims == NULL:
          return ()
        if not 1 <= self._ptr[0].ndims <= NCCL_RESHARD_MAX_MESH_DIMS:
          raise ValueError("invalid mesh dimensionality")
        return tuple(self._ptr[0].dims[d] for d in range(self._ptr[0].ndims))

    @dims.setter
    def dims(self, val):
        if self._readonly:
            raise ValueError("This Mesh instance is read-only")
        if not 1 <= len(val) <= NCCL_RESHARD_MAX_MESH_DIMS:
          raise ValueError("dims must have 1..2 entries")
        dims = _numpy.ascontiguousarray(val, dtype=_numpy.int32)
        self._refs["dims"] = dims
        self._ptr[0].dims = <int*><intptr_t>dims.ctypes.data
        self._ptr[0].ndims = len(val)

    @property
    def startRank(self):
        """int: """
        return self._ptr[0].startRank

    @startRank.setter
    def startRank(self, val):
        if self._readonly:
            raise ValueError("This Mesh instance is read-only")
        self._ptr[0].startRank = val

    @staticmethod
    def from_buffer(buffer):
        """Create an Mesh instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(ncclMesh_t), Mesh)

    @staticmethod
    def from_data(data):
        """Create an Mesh instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `mesh_dtype` holding the data.
        """
        return _cyb_from_data(data, "mesh_dtype", mesh_dtype, Mesh)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Mesh instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Mesh obj = Mesh.__new__(Mesh)
        if owner is None:
            obj._ptr = <ncclMesh_t *>_cyb_malloc(sizeof(ncclMesh_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Mesh")
            _cyb_memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(ncclMesh_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <ncclMesh_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        obj._refs = {}
        if owner is None:
            obj._readonly = False
            if obj._ptr[0].dims != NULL:
                obj.dims = obj.dims
            obj._readonly = readonly
        return obj


cdef _get_config_dtype_offsets():
    cdef ncclM2nConfig_t pod
    return _numpy.dtype({
        'names': ['size_', 'magic', 'version', 'maxCta', 'timeoutMs'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.uint32, _numpy.int32, _numpy.int32],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.maxCta)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.timeoutMs)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(ncclM2nConfig_t),
    })

config_dtype = _get_config_dtype_offsets()

cdef class Config:
    """Initialize an instance of `ncclM2nConfig_t` using configured defaults.


    .. seealso:: `ncclM2nConfig_t`
    """
    cdef:
        ncclM2nConfig_t *_ptr
        object _owner
        bint _owned
        bint _readonly

    def __init__(self):
        self._ptr = <ncclM2nConfig_t *>_cyb_calloc(1, sizeof(ncclM2nConfig_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating Config")
        self._owner = None
        self._owned = True
        self._readonly = False

        self._ptr[0].size = sizeof(ncclM2nConfig_t)
        self._ptr[0].magic = NCCL_M2N_API_MAGIC
        self._ptr[0].version = 2  # Unchanged legacy ABI, including pre-request libraries.
        self._ptr[0].maxCta = NCCL_M2N_CONFIG_UNDEF_INT
        self._ptr[0].timeoutMs = NCCL_M2N_CONFIG_UNDEF_INT

    def __dealloc__(self):
        cdef ncclM2nConfig_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            _cyb_free(ptr)

    def __repr__(self):
        return f"<{__name__}.Config object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef Config other_
        if not isinstance(other, Config):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(ncclM2nConfig_t)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(ncclM2nConfig_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <ncclM2nConfig_t *>_cyb_malloc(sizeof(ncclM2nConfig_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating Config")
            _cyb_memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(ncclM2nConfig_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].magic = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].version = val

    @property
    def maxCta(self):
        """int: """
        return self._ptr[0].maxCta

    @maxCta.setter
    def maxCta(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].maxCta = val

    @property
    def timeoutMs(self):
        return self._ptr[0].timeoutMs

    @timeoutMs.setter
    def timeoutMs(self, val):
        if self._readonly:
            raise ValueError("This Config instance is read-only")
        self._ptr[0].timeoutMs = val
        if self._ptr[0].version < 3:
          self._ptr[0].version = 3  # The library ignores timeoutMs in older configs.

    @staticmethod
    def from_buffer(buffer):
        """Create an Config instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(ncclM2nConfig_t), Config)

    @staticmethod
    def from_data(data):
        """Create an Config instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `config_dtype` holding the data.
        """
        return _cyb_from_data(data, "config_dtype", config_dtype, Config)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an Config instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef Config obj = Config.__new__(Config)
        if owner is None:
            obj._ptr = <ncclM2nConfig_t *>_cyb_malloc(sizeof(ncclM2nConfig_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating Config")
            _cyb_memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(ncclM2nConfig_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <ncclM2nConfig_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        return obj


cdef _get_local_tensor_dtype_offsets():
    cdef ncclM2nTensor_t pod
    return _numpy.dtype({
        'names': ['size_', 'magic', 'dataPtr', 'localShape', 'ndims', 'dtype'],
        'formats': [_numpy.uint32, _numpy.uint32, _numpy.intp, _numpy.intp, _numpy.int32, _numpy.dtype(('V', sizeof(ncclDataType_t)))],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dataPtr)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.localShape)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ndims)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dtype)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(ncclM2nTensor_t),
    })

local_tensor_dtype = _get_local_tensor_dtype_offsets()

cdef class LocalTensor:
    """Initialize an instance of `ncclM2nTensor_t` using configured defaults.


    .. seealso:: `ncclM2nTensor_t`
    """
    cdef:
        ncclM2nTensor_t *_ptr
        object _owner
        bint _owned
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = <ncclM2nTensor_t *>_cyb_calloc(1, sizeof(ncclM2nTensor_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating LocalTensor")
        self._owner = None
        self._owned = True
        self._readonly = False
        self._refs = {}

        self._ptr[0].size = sizeof(ncclM2nTensor_t)
        self._ptr[0].magic = NCCL_M2N_TENSOR_MAGIC

    def __dealloc__(self):
        cdef ncclM2nTensor_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            _cyb_free(ptr)

    def __repr__(self):
        return f"<{__name__}.LocalTensor object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef LocalTensor other_
        if not isinstance(other, LocalTensor):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(ncclM2nTensor_t)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(ncclM2nTensor_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <ncclM2nTensor_t *>_cyb_malloc(sizeof(ncclM2nTensor_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating LocalTensor")
            _cyb_memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(ncclM2nTensor_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This LocalTensor instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This LocalTensor instance is read-only")
        self._ptr[0].magic = val

    @property
    def dataPtr(self):
        """int: """
        return <intptr_t>(self._ptr[0].dataPtr)

    @dataPtr.setter
    def dataPtr(self, val):
        if self._readonly:
            raise ValueError("This LocalTensor instance is read-only")
        self._ptr[0].dataPtr = <void *><intptr_t>val

    @property
    def localShape(self):
        if self._ptr[0].localShape == NULL:
          return ()
        if not 1 <= self._ptr[0].ndims <= NCCL_RESHARD_MAX_TENSOR_DIMS:
          raise ValueError("invalid tensor dimensionality")
        shape = self._refs.get("localShape")
        if shape is not None and len(shape) != self._ptr[0].ndims:
          raise ValueError("ndims does not match the owned localShape array")
        return tuple(self._ptr[0].localShape[d] for d in range(self._ptr[0].ndims))

    @localShape.setter
    def localShape(self, val):
        if self._readonly:
            raise ValueError("This LocalTensor instance is read-only")
        if not 1 <= len(val) <= NCCL_RESHARD_MAX_TENSOR_DIMS:
          raise ValueError("localShape must have 1..3 entries")
        shape = _numpy.ascontiguousarray(val, dtype=_numpy.uintp)
        if shape.ndim != 1:
          raise ValueError("localShape must be a one-dimensional sequence")
        self._refs["localShape"] = shape
        self._ptr[0].localShape = <size_t*><intptr_t>shape.ctypes.data
        self._ptr[0].ndims = len(val)

    @property
    def ndims(self):
        return self._ptr[0].ndims

    @ndims.setter
    def ndims(self, val):
        if self._readonly:
            raise ValueError("This LocalTensor instance is read-only")
        from operator import index as integer_index
        ndims = integer_index(val)
        if not 1 <= ndims <= NCCL_RESHARD_MAX_TENSOR_DIMS:
          raise ValueError("ndims must be in 1..3")
        for name in ("localShape",):
          array = self._refs.get(name)
          if array is not None and len(array) != ndims:
            raise ValueError(f"ndims does not match the owned {name} array")
        self._ptr[0].ndims = ndims

    @property
    def dtype(self):
        """: """
        return self._ptr[0].dtype

    @dtype.setter
    def dtype(self, val):
        if self._readonly:
            raise ValueError("This LocalTensor instance is read-only")
        self._ptr[0].dtype = val

    @staticmethod
    def from_buffer(buffer):
        """Create an LocalTensor instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(ncclM2nTensor_t), LocalTensor)

    @staticmethod
    def from_data(data):
        """Create an LocalTensor instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `local_tensor_dtype` holding the data.
        """
        return _cyb_from_data(data, "local_tensor_dtype", local_tensor_dtype, LocalTensor)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an LocalTensor instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef unsigned int supplied_size
        cdef LocalTensor obj = LocalTensor.__new__(LocalTensor)
        if owner is None:
            _cyb_memcpy(<void*>&supplied_size, <void*>ptr, sizeof(supplied_size))
            if supplied_size < sizeof(ncclM2nTensor_t):
                raise ValueError("unsupported LocalTensor size or partial field")
            if (<const ncclM2nTensor_t*>ptr).magic != NCCL_M2N_TENSOR_MAGIC:
                raise ValueError("invalid LocalTensor magic")
            obj._ptr = <ncclM2nTensor_t *>_cyb_calloc(1, sizeof(ncclM2nTensor_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating LocalTensor")
            _cyb_memcpy(<void*>(obj._ptr), <void*>ptr,
                        supplied_size if supplied_size < sizeof(ncclM2nTensor_t) else sizeof(ncclM2nTensor_t))
            obj._ptr[0].size = sizeof(ncclM2nTensor_t)
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <ncclM2nTensor_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        obj._refs = {}
        if owner is None:
            obj._readonly = False
            if obj._ptr[0].localShape != NULL:
                obj.localShape = obj.localShape
            obj._readonly = readonly
        return obj


cdef _get_dist_tensor_dtype_offsets():
    cdef ncclDistTensor_t pod
    return _numpy.dtype({
        'names': ['size', 'version', 'dataPtr', 'localShape', 'ndims', 'dtype', 'mesh', 'placements'],
        'formats': [_numpy.uint64, _numpy.uint32, _numpy.intp, _numpy.intp, _numpy.int32, _numpy.dtype(('V', sizeof(ncclDataType_t))), _numpy.intp, _numpy.intp],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.version)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dataPtr)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.localShape)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.ndims)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.dtype)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.mesh)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.placements)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(ncclDistTensor_t),
    })

dist_tensor_dtype = _get_dist_tensor_dtype_offsets()

cdef class DistTensor:
    """Initialize an instance of `ncclDistTensor_t` using configured defaults.


    .. seealso:: `ncclDistTensor_t`
    """
    cdef:
        ncclDistTensor_t *_ptr
        object _owner
        bint _owned
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = <ncclDistTensor_t *>_cyb_calloc(1, sizeof(ncclDistTensor_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating DistTensor")
        self._owner = None
        self._owned = True
        self._readonly = False
        self._refs = {}

        self._ptr[0].size = sizeof(ncclDistTensor_t)
        self._ptr[0].version = 2  # Unchanged legacy ABI, including pre-request libraries.

    def __dealloc__(self):
        cdef ncclDistTensor_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            _cyb_free(ptr)

    def __repr__(self):
        return f"<{__name__}.DistTensor object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef DistTensor other_
        if not isinstance(other, DistTensor):
            return False
        other_ = other
        return (
            self._ptr[0].size == other_._ptr[0].size
            and self._ptr[0].version == other_._ptr[0].version
            and self.dataPtr == other_.dataPtr
            and self.localShape == other_.localShape
            and self.ndims == other_.ndims
            and self.dtype == other_.dtype
            and self.mesh == other_.mesh
            and self.placements == other_.placements
        )

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(ncclDistTensor_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <ncclDistTensor_t *>_cyb_malloc(sizeof(ncclDistTensor_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating DistTensor")
            _cyb_memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(ncclDistTensor_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].size = val

    @property
    def version(self):
        """int: """
        return self._ptr[0].version

    @version.setter
    def version(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].version = val

    @property
    def dataPtr(self):
        """int: """
        return <intptr_t>(self._ptr[0].dataPtr)

    @dataPtr.setter
    def dataPtr(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].dataPtr = <void *><intptr_t>val

    @property
    def localShape(self):
        if self._ptr[0].localShape == NULL:
          return ()
        if not 1 <= self._ptr[0].ndims <= NCCL_RESHARD_MAX_TENSOR_DIMS:
          raise ValueError("invalid tensor dimensionality")
        return tuple(self._ptr[0].localShape[d] for d in range(self._ptr[0].ndims))

    @localShape.setter
    def localShape(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        if not 1 <= len(val) <= NCCL_RESHARD_MAX_TENSOR_DIMS:
          raise ValueError("localShape must have 1..3 entries")
        shape = _numpy.ascontiguousarray(val, dtype=_numpy.uintp)
        self._refs["localShape"] = shape
        self._ptr[0].localShape = <size_t*><intptr_t>shape.ctypes.data
        self._ptr[0].ndims = len(val)

    @property
    def ndims(self):
        """int: """
        return self._ptr[0].ndims

    @ndims.setter
    def ndims(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].ndims = val

    @property
    def dtype(self):
        """: """
        return self._ptr[0].dtype

    @dtype.setter
    def dtype(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].dtype = val

    @property
    def mesh(self):
        return <intptr_t>(self._ptr[0].mesh)

    @mesh.setter
    def mesh(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        self._ptr[0].mesh = <const ncclMesh_t*><intptr_t>val

    @property
    def placements(self):
        cdef int mesh_ndims
        if self._ptr[0].placements == NULL:
          return ()
        retained = self._refs.get("placements")
        if retained is not None:
          return tuple(int(value) for value in retained)
        if self._ptr[0].mesh == NULL:
          return ()
        mesh_ndims = self._ptr[0].mesh.ndims
        if mesh_ndims < 1 or mesh_ndims > NCCL_RESHARD_MAX_MESH_DIMS:
          raise ValueError(
            f"mesh.ndims must be in [1, {NCCL_RESHARD_MAX_MESH_DIMS}], got {mesh_ndims}"
          )
        return tuple(self._ptr[0].placements[d] for d in range(mesh_ndims))

    @placements.setter
    def placements(self, val):
        if self._readonly:
            raise ValueError("This DistTensor instance is read-only")
        if len(val) < 1 or len(val) > NCCL_RESHARD_MAX_MESH_DIMS:
          raise ValueError(f"placements must have length 1..{NCCL_RESHARD_MAX_MESH_DIMS}")
        placements = _numpy.ascontiguousarray(val, dtype=_numpy.int32)
        self._refs["placements"] = placements
        self._ptr[0].placements = <int*><intptr_t>placements.ctypes.data

    @staticmethod
    def from_buffer(buffer):
        """Create an DistTensor instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(ncclDistTensor_t), DistTensor)

    @staticmethod
    def from_data(data):
        """Create an DistTensor instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `dist_tensor_dtype` holding the data.
        """
        return _cyb_from_data(data, "dist_tensor_dtype", dist_tensor_dtype, DistTensor)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an DistTensor instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef DistTensor obj = DistTensor.__new__(DistTensor)
        if owner is None:
            obj._ptr = <ncclDistTensor_t *>_cyb_malloc(sizeof(ncclDistTensor_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating DistTensor")
            _cyb_memcpy(<void*>(obj._ptr), <void*>ptr, sizeof(ncclDistTensor_t))
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <ncclDistTensor_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        obj._refs = {}
        if owner is None:
            obj._readonly = False
            if obj._ptr[0].localShape != NULL:
                obj.localShape = obj.localShape
            if obj._ptr[0].mesh != NULL:
                mesh = Mesh.from_ptr(<intptr_t>obj._ptr[0].mesh)
                obj._refs['mesh'] = mesh
                obj._ptr[0].mesh = <const ncclMesh_t*><intptr_t>mesh.ptr
            if obj._ptr[0].mesh == NULL:
                obj._ptr[0].placements = NULL
            elif obj._ptr[0].placements != NULL:
                obj.placements = obj.placements
            obj._readonly = readonly
        return obj


cdef _get_reshard_tensor_inputs_dtype_offsets():
    cdef ncclM2nReshardTensorInputs_t pod
    return _numpy.dtype({
        'names': ['size_', 'magic', 'tensorName', 'tensor', 'shard'],
        'formats': [_numpy.uint32, _numpy.uint32, _numpy.intp, _numpy.intp, _numpy.intp],
        'offsets': [
            (<intptr_t>&(pod.size)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.magic)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.tensorName)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.tensor)) - (<intptr_t>&pod),
            (<intptr_t>&(pod.shard)) - (<intptr_t>&pod),
        ],
        'itemsize': sizeof(ncclM2nReshardTensorInputs_t),
    })

reshard_tensor_inputs_dtype = _get_reshard_tensor_inputs_dtype_offsets()

cdef class ReshardTensorInputs:
    """Initialize an instance of `ncclM2nReshardTensorInputs_t` using configured defaults.


    .. seealso:: `ncclM2nReshardTensorInputs_t`
    """
    cdef:
        ncclM2nReshardTensorInputs_t *_ptr
        object _owner
        bint _owned
        bint _readonly
        dict _refs

    def __init__(self):
        self._ptr = <ncclM2nReshardTensorInputs_t *>_cyb_calloc(1, sizeof(ncclM2nReshardTensorInputs_t))
        if self._ptr == NULL:
            raise MemoryError("Error allocating ReshardTensorInputs")
        self._owner = None
        self._owned = True
        self._readonly = False
        self._refs = {}

        self._ptr[0].size = sizeof(ncclM2nReshardTensorInputs_t)
        self._ptr[0].magic = NCCL_M2N_RESHARD_TENSOR_INPUTS_MAGIC

    def __dealloc__(self):
        cdef ncclM2nReshardTensorInputs_t *ptr
        if self._owned and self._ptr != NULL:
            ptr = self._ptr
            self._ptr = NULL
            _cyb_free(ptr)

    def __repr__(self):
        return f"<{__name__}.ReshardTensorInputs object at {hex(id(self))}>"

    @property
    def ptr(self):
        """Get the pointer address to the data as Python :class:`int`."""
        return <intptr_t>(self._ptr)

    cdef intptr_t _get_ptr(self):
        return <intptr_t>(self._ptr)

    def __int__(self):
        return <intptr_t>(self._ptr)

    def __eq__(self, other):
        cdef ReshardTensorInputs other_
        if not isinstance(other, ReshardTensorInputs):
            return False
        other_ = other
        return (_cyb_memcmp(<void *><intptr_t>(self._ptr), <void *><intptr_t>(other_._ptr), sizeof(ncclM2nReshardTensorInputs_t)) == 0)

    def __getbuffer__(self, _cyb_cpython.Py_buffer *buffer, int flags):
        _cyb___getbuffer(self, buffer, <void *>self._ptr, sizeof(ncclM2nReshardTensorInputs_t), self._readonly)

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __setitem__(self, key, val):
        if key == 0 and isinstance(val, _numpy.ndarray):
            self._ptr = <ncclM2nReshardTensorInputs_t *>_cyb_malloc(sizeof(ncclM2nReshardTensorInputs_t))
            if self._ptr == NULL:
                raise MemoryError("Error allocating ReshardTensorInputs")
            _cyb_memcpy(<void*>self._ptr, <void*><intptr_t>val.ctypes.data, sizeof(ncclM2nReshardTensorInputs_t))
            self._owner = None
            self._owned = True
            self._readonly = not val.flags.writeable
        else:
            setattr(self, key, val)

    @property
    def size_(self):
        """int: """
        return self._ptr[0].size

    @size_.setter
    def size_(self, val):
        if self._readonly:
            raise ValueError("This ReshardTensorInputs instance is read-only")
        self._ptr[0].size = val

    @property
    def magic(self):
        """int: """
        return self._ptr[0].magic

    @magic.setter
    def magic(self, val):
        if self._readonly:
            raise ValueError("This ReshardTensorInputs instance is read-only")
        self._ptr[0].magic = val

    @property
    def tensorName(self):
        return <bytes>self._ptr[0].tensorName if self._ptr[0].tensorName != NULL else None

    @tensorName.setter
    def tensorName(self, val):
        if self._readonly:
            raise ValueError("This ReshardTensorInputs instance is read-only")
        name = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        if not name or b"\x00" in name:
          raise ValueError("tensorName must be nonempty and contain no NUL")
        self._refs["tensorName"] = name
        self._ptr[0].tensorName = <const char*>name

    @property
    def tensor(self):
        return <intptr_t>self._ptr[0].tensor

    @tensor.setter
    def tensor(self, val):
        if self._readonly:
            raise ValueError("This ReshardTensorInputs instance is read-only")
        if not isinstance(val, LocalTensor):
          raise TypeError("tensor must be a binding LocalTensor")
        shards = self._refs.get("shard")
        if shards is not None and len(shards) != val.ndims:
          self._ptr[0].shard = NULL
          self._refs.pop("shard", None)
        # Snapshot metadata so later edits to val cannot invalidate this
        # bundle's shard-array length. The GPU allocation stays borrowed.
        tensor = LocalTensor.from_ptr(val.ptr)
        self._refs["tensor"] = tensor
        self._ptr[0].tensor = <const ncclM2nTensor_t*><intptr_t>tensor.ptr

    @property
    def shard(self):
        if self._ptr[0].shard == NULL:
          return ()
        if self._ptr[0].tensor == NULL:
          raise ValueError("set tensor before accessing shards")
        if self._ptr[0].tensor.size < sizeof(ncclM2nTensor_t) or self._ptr[0].tensor.magic != NCCL_M2N_TENSOR_MAGIC:
          raise ValueError("invalid tensor descriptor")
        if not 1 <= self._ptr[0].tensor.ndims <= NCCL_RESHARD_MAX_TENSOR_DIMS:
          raise ValueError("invalid tensor dimensionality")
        shards = self._refs.get("shard")
        if shards is not None and len(shards) != self._ptr[0].tensor.ndims:
          raise ValueError("ndims does not match the owned shard array")
        return tuple((self._ptr[0].shard[d].shardIndex, self._ptr[0].shard[d].shardCount)
                     for d in range(self._ptr[0].tensor.ndims))

    @shard.setter
    def shard(self, val):
        if self._readonly:
            raise ValueError("This ReshardTensorInputs instance is read-only")
        if self._ptr[0].tensor == NULL:
          raise ValueError("set tensor before accessing shards")
        if self._ptr[0].tensor.size < sizeof(ncclM2nTensor_t) or self._ptr[0].tensor.magic != NCCL_M2N_TENSOR_MAGIC:
          raise ValueError("invalid tensor descriptor")
        if not 1 <= self._ptr[0].tensor.ndims <= NCCL_RESHARD_MAX_TENSOR_DIMS:
          raise ValueError("invalid tensor dimensionality")
        if len(val) != self._ptr[0].tensor.ndims:
          raise ValueError("shard must have one coordinate per tensor dimension")
        from operator import index as integer_index
        records = []
        for record in val:
          if len(record) != 2:
            raise ValueError("shard entries require index and count")
          index, count = map(integer_index, record)
          if not 0 <= index < count <= 0xffffffff:
            raise ValueError("shard requires 0 <= index < count <= UINT32_MAX")
          records.append((index, count))
        dtype = _numpy.dtype([("index", _numpy.uint32), ("count", _numpy.uint32)], align=True)
        if dtype.itemsize != sizeof(ncclM2nTensorShard_t):
          raise RuntimeError("NumPy shard layout does not match the native descriptor")
        shards = _numpy.array(records, dtype=dtype, order="C")
        self._refs["shard"] = shards
        self._ptr[0].shard = <const ncclM2nTensorShard_t*><intptr_t>shards.ctypes.data

    @staticmethod
    def from_buffer(buffer):
        """Create an ReshardTensorInputs instance with the memory from the given buffer."""
        return _cyb_from_buffer(buffer, sizeof(ncclM2nReshardTensorInputs_t), ReshardTensorInputs)

    @staticmethod
    def from_data(data):
        """Create an ReshardTensorInputs instance wrapping the given NumPy array.

        Args:
            data (_numpy.ndarray): a single-element array of dtype `reshard_tensor_inputs_dtype` holding the data.
        """
        return _cyb_from_data(data, "reshard_tensor_inputs_dtype", reshard_tensor_inputs_dtype, ReshardTensorInputs)

    @staticmethod
    def from_ptr(intptr_t ptr, bint readonly=False, object owner=None):
        """Create an ReshardTensorInputs instance wrapping the given pointer.

        Args:
            ptr (intptr_t): pointer address as Python :class:`int` to the data.
            owner (object): The Python object that owns the pointer. If not provided, data will be copied.
            readonly (bool): whether the data is read-only (to the user). default is `False`.
        """
        if ptr == 0:
            raise ValueError("ptr must not be null (0)")
        cdef unsigned int supplied_size
        cdef ReshardTensorInputs obj = ReshardTensorInputs.__new__(ReshardTensorInputs)
        if owner is None:
            _cyb_memcpy(<void*>&supplied_size, <void*>ptr, sizeof(supplied_size))
            if supplied_size < sizeof(ncclM2nReshardTensorInputs_t):
                raise ValueError("unsupported ReshardTensorInputs size or partial field")
            if (<const ncclM2nReshardTensorInputs_t*>ptr).magic != NCCL_M2N_RESHARD_TENSOR_INPUTS_MAGIC:
                raise ValueError("invalid ReshardTensorInputs magic")
            obj._ptr = <ncclM2nReshardTensorInputs_t *>_cyb_calloc(1, sizeof(ncclM2nReshardTensorInputs_t))
            if obj._ptr == NULL:
                raise MemoryError("Error allocating ReshardTensorInputs")
            _cyb_memcpy(<void*>(obj._ptr), <void*>ptr,
                        supplied_size if supplied_size < sizeof(ncclM2nReshardTensorInputs_t) else sizeof(ncclM2nReshardTensorInputs_t))
            obj._ptr[0].size = sizeof(ncclM2nReshardTensorInputs_t)
            obj._owner = None
            obj._owned = True
        else:
            obj._ptr = <ncclM2nReshardTensorInputs_t *>ptr
            obj._owner = owner
            obj._owned = False
        obj._readonly = readonly
        obj._refs = {}
        if owner is None:
            obj._readonly = False
            if obj._ptr[0].tensorName != NULL:
                obj.tensorName = obj.tensorName
            if obj._ptr[0].tensor != NULL:
                tensor = LocalTensor.from_ptr(<intptr_t>obj._ptr[0].tensor)
                obj._refs['tensor'] = tensor
                obj._ptr[0].tensor = <const ncclM2nTensor_t*><intptr_t>tensor.ptr
            if obj._ptr[0].shard != NULL:
                obj.shard = obj.shard
            obj._readonly = readonly
        return obj


###############################################################################
# Enum
###############################################################################

class Role(_cyb_IntEnum):
    """
    See `ncclM2nRole_t`.
    """
    SOURCE = NCCL_M2N_ROLE_SOURCE
    DESTINATION = NCCL_M2N_ROLE_DESTINATION


# Hand-written: these are #defines in nccl_m2n.h, so cybind's enum extraction
# cannot see them; cynccl_m2n.pxd re-declares them for the ABI.
MESH_NDIMS = NCCL_RESHARD_MAX_MESH_DIMS
MAX_TENSOR_DIMS = NCCL_RESHARD_MAX_TENSOR_DIMS
REPLICATE = NCCL_RESHARD_REPLICATE


###############################################################################
# Error handling
###############################################################################

from nccl._extensions._runtime import NATIVE_CALL_LOCK as _NATIVE_CALL_LOCK
from nccl.bindings.nccl import NCCLError as _NCCLError
from ._internal.utils import FunctionNotFoundError


# Hand-written: derives from nccl4py's NCCLError and attaches the detail string
# from ncclM2nGetLastError(), which the generated exception defs cannot express.

class NCCLReshardError(_NCCLError):

    def __init__(self, status, detail=None):
        self.status = int(status)
        self.detail = detail
        message = f"NCCL Reshard error code {self.status}"
        if detail:
            message += f": {detail}"
        Exception.__init__(self, message)

    def __reduce__(self):
        return (type(self), (self.status, self.detail))


@cython.profile(False)
cpdef inline check_status(int status):
    cdef const char* detail = NULL
    cdef bytes detail_bytes
    cdef object detail_text = None
    if status != 0:
        detail = ncclM2nGetLastError()
        if detail != NULL:
            detail_bytes = <bytes>detail
            if detail_bytes:
                detail_text = detail_bytes.decode("utf-8", "replace")
        raise NCCLReshardError(status, detail_text)


###############################################################################
# Wrapper functions
###############################################################################

cpdef intptr_t init(intptr_t config) except? 0:
    cdef Handle handle
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nInit(&handle, <const ncclM2nConfig_t*>config)
        check_status(__status__)
        return <intptr_t>handle


cpdef finalize(intptr_t handle):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nFinalize(<Handle>handle)
        check_status(__status__)


cpdef m2n_get_last_error():
    cdef const char* detail
    with _NATIVE_CALL_LOCK:
        with nogil:
            detail = ncclM2nGetLastError()
        return None if detail == NULL else (<bytes>detail).decode("utf-8", "replace")


cpdef group_start():
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nGroupStart()
        check_status(__status__)


cpdef group_end():
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nGroupEnd()
        check_status(__status__)


cpdef group_abort():
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nGroupAbort()
        check_status(__status__)


cpdef reshard_with_window(intptr_t handle, intptr_t comm, intptr_t window, intptr_t src, intptr_t dst, intptr_t stream):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclReshardWithWindow(<Handle>handle, <Comm>comm, <Window>window, <const ncclDistTensor_t*>src, <const ncclDistTensor_t*>dst, <Stream>stream)
        check_status(__status__)


cpdef reshard(intptr_t handle, intptr_t comm, intptr_t src, intptr_t dst, intptr_t stream):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclReshard(<Handle>handle, <Comm>comm, <const ncclDistTensor_t*>src, <const ncclDistTensor_t*>dst, <Stream>stream)
        check_status(__status__)


cpdef intptr_t m2n_get_connector_from_comm(intptr_t handle, intptr_t comm) except? 0:
    cdef Connector connector
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nGetConnectorFromComm(<Handle>handle, <Comm>comm, &connector)
        check_status(__status__)
        return <intptr_t>connector


cpdef intptr_t m2n_reshard_init(intptr_t connector, intptr_t inputs, int role) except? 0:
    cdef ReshardRequest request
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nReshardInit(<Connector>connector, <const ncclM2nReshardTensorInputs_t*>inputs, <_Role>role, &request)
        check_status(__status__)
        return <intptr_t>request


cpdef m2n_sync(intptr_t connector):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nConnectorSync(<Connector>connector)
        check_status(__status__)


cpdef m2n_reshard_start(intptr_t request, intptr_t stream):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nReshardStart(<ReshardRequest>request, <Stream>stream)
        check_status(__status__)


cpdef m2n_reshard_wait(intptr_t request):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nReshardWait(<ReshardRequest>request)
        check_status(__status__)


cpdef m2n_reshard_destroy(intptr_t request):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nReshardDestroy(<ReshardRequest>request)
        check_status(__status__)


cpdef connector_destroy(intptr_t connector):
    with _NATIVE_CALL_LOCK:
        with nogil:
            __status__ = ncclM2nConnectorDestroy(<Connector>connector)
        check_status(__status__)



# Hand-written: reports the .so the symbols resolved to; not a C entry point.
cpdef object get_library_path():
    from ._internal.nccl_m2n import _inspect_loaded_library_path
    return _inspect_loaded_library_path()


def require_persistent_api():
    """Check the complete optional request API before creating a connector."""
    from ._internal.nccl_m2n import _inspect_function_pointers
    functions = ("ncclM2nGetConnectorFromComm", "ncclM2nReshardInit", "ncclM2nConnectorSync",
                 "ncclM2nReshardStart", "ncclM2nReshardWait", "ncclM2nReshardDestroy",
                 "ncclM2nConnectorDestroy")
    pointers = _inspect_function_pointers()
    missing = [name for name in functions if not pointers.get("__" + name)]
    if missing:
        raise FunctionNotFoundError("loaded M2N library does not support persistent request API; missing: " + ", ".join(missing))
del _cyb_IntEnum
