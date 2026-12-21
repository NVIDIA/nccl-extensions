# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.2.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

cdef extern from * nogil:
    """
    #if defined(_MSC_VER) && !defined(__clang__)
        #include <intrin.h>
        static __forceinline int atomic_int_load(int *p) {
            int v = *(int volatile *)p; _ReadBarrier(); return v;
        }
        static __forceinline void atomic_int_store(int *p, int v) {
            _WriteBarrier(); *(int volatile *)p = v;
        }
    #elif defined(__cplusplus)
        /* GCC/Clang __atomic builtins work in any C++ standard without headers */
        static inline int atomic_int_load(int *p) {
            return __atomic_load_n(p, __ATOMIC_ACQUIRE);
        }
        static inline void atomic_int_store(int *p, int v) {
            __atomic_store_n(p, v, __ATOMIC_RELEASE);
        }
    #else
        #include <stdatomic.h>
        static inline int atomic_int_load(int *p) {
            return (int)atomic_load_explicit((atomic_int *)p, memory_order_acquire);
        }
        static inline void atomic_int_store(int *p, int v) {
            atomic_store_explicit((atomic_int *)p, v, memory_order_release);
        }
    #endif

    """
    cdef int _cyb_atomic_int_load "atomic_int_load"(int *p) nogil
    cdef void _cyb_atomic_int_store "atomic_int_store"(int *p, int v) nogil

cdef extern from "<dlfcn.h>":
    void* _cyb_dlsym "dlsym"(void*, const char*) nogil
    const void * _cyb_RTLD_DEFAULT "RTLD_DEFAULT"

from libc.stdint cimport intptr_t

import threading as _cyb_threading

cdef int _cyb___py_nccl_nd_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from .utils import FunctionNotFoundError, NotSupportedError

import os

from nccl._extensions._runtime import bundled_library

cdef extern from "<dlfcn.h>" nogil:
    void* dlopen(const char*, int)
    char* dlerror()

    enum:
        RTLD_NOW
        RTLD_GLOBAL

    ctypedef struct Dl_info:
        const char* dli_fname
        void* dli_fbase
        const char* dli_sname
        void* dli_saddr
    int dladdr(const void*, Dl_info*)


###############################################################################
# Library resolution
###############################################################################

def _candidate_library_paths() -> list[str]:
    explicit = os.environ.get("NCCL_ND_LIBRARY")
    if explicit:
        return [explicit]

    # With no explicit override, prefer the native library bundled with this
    # facade before environment and SONAME fallbacks.
    bundled = bundled_library("nccl_nd")
    candidates = [bundled] if bundled is not None else []

    home = os.environ.get("NCCL_ND_HOME")
    if home:
        candidates.append(os.path.join(home, "lib", "libnccl_nd.so"))

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        for subdir in ("lib", "lib64"):
            candidates.append(os.path.join(conda_prefix, subdir, "libnccl_nd.so"))

    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            for subdir in ("lib", "lib64"):
                candidates.append(os.path.join(root, subdir, "libnccl_nd.so"))

    candidates.append("libnccl_nd.so")
    return candidates


###############################################################################
# Wrapper init
###############################################################################

cdef void* __ncclNdGetVersion = NULL
cdef void* __ncclNdCreate = NULL
cdef void* __ncclNdDestroy = NULL
cdef void* __ncclNdAllToAll = NULL
cdef void* __ncclNdGroupStart = NULL
cdef void* __ncclNdGroupEnd = NULL

cdef int _init_nccl_nd() except -1 nogil:
    global _cyb___py_nccl_nd_init
    cdef void* handle = NULL
    with gil, _cyb_symbol_lock:
        if _cyb___py_nccl_nd_init: return 0

        global __ncclNdGetVersion
        __ncclNdGetVersion = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'ncclNdGetVersion')
        if __ncclNdGetVersion == NULL:
            if handle == NULL:
                handle = load_library()
            __ncclNdGetVersion = _cyb_dlsym(handle, 'ncclNdGetVersion')

        global __ncclNdCreate
        __ncclNdCreate = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'ncclNdCreate')
        if __ncclNdCreate == NULL:
            if handle == NULL:
                handle = load_library()
            __ncclNdCreate = _cyb_dlsym(handle, 'ncclNdCreate')

        global __ncclNdDestroy
        __ncclNdDestroy = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'ncclNdDestroy')
        if __ncclNdDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __ncclNdDestroy = _cyb_dlsym(handle, 'ncclNdDestroy')

        global __ncclNdAllToAll
        __ncclNdAllToAll = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'ncclNdAllToAll')
        if __ncclNdAllToAll == NULL:
            if handle == NULL:
                handle = load_library()
            __ncclNdAllToAll = _cyb_dlsym(handle, 'ncclNdAllToAll')

        global __ncclNdGroupStart
        __ncclNdGroupStart = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'ncclNdGroupStart')
        if __ncclNdGroupStart == NULL:
            if handle == NULL:
                handle = load_library()
            __ncclNdGroupStart = _cyb_dlsym(handle, 'ncclNdGroupStart')

        global __ncclNdGroupEnd
        __ncclNdGroupEnd = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'ncclNdGroupEnd')
        if __ncclNdGroupEnd == NULL:
            if handle == NULL:
                handle = load_library()
            __ncclNdGroupEnd = _cyb_dlsym(handle, 'ncclNdGroupEnd')

        _cyb_atomic_int_store(<int *>&_cyb___py_nccl_nd_init, 1)
        return 0

cdef inline int _check_or_init_nccl_nd() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_nccl_nd_init):
        return 0

    return _init_nccl_nd()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_nccl_nd()
    cdef dict data = {}
    global __ncclNdGetVersion
    data["__ncclNdGetVersion"] = <intptr_t>__ncclNdGetVersion

    global __ncclNdCreate
    data["__ncclNdCreate"] = <intptr_t>__ncclNdCreate

    global __ncclNdDestroy
    data["__ncclNdDestroy"] = <intptr_t>__ncclNdDestroy

    global __ncclNdAllToAll
    data["__ncclNdAllToAll"] = <intptr_t>__ncclNdAllToAll

    global __ncclNdGroupStart
    data["__ncclNdGroupStart"] = <intptr_t>__ncclNdGroupStart

    global __ncclNdGroupEnd
    data["__ncclNdGroupEnd"] = <intptr_t>__ncclNdGroupEnd
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library() except* with gil:
    # libnccl_nd.so has NEEDED libnccl.so.2. Forcing nccl4py's loader to run
    # maps that SONAME RTLD_GLOBAL first, so the NEEDED resolves without a
    # filesystem search and nccl4py stays the one place that locates libnccl.
    from nccl.bindings._internal import nccl as _nccl_loader
    _nccl_loader._inspect_function_pointers()

    cdef void* handle = NULL
    cdef bytes path_bytes
    cdef char* err_msg
    errors = []

    for path in _candidate_library_paths():
        if path != "libnccl_nd.so" and not os.path.exists(path):
            errors.append(f"{path}: not found")
            continue
        path_bytes = path.encode()
        handle = dlopen(path_bytes, RTLD_NOW | RTLD_GLOBAL)
        if handle != NULL:
            return handle
        err_msg = dlerror()
        if err_msg != NULL:
            errors.append(f"{path}: {err_msg.decode()}")
        else:
            errors.append(f"{path}: dlopen failed")

    raise RuntimeError(
        "Failed to dlopen libnccl_nd.so. Set NCCL_ND_LIBRARY to the "
        "shared library path or NCCL_ND_HOME to an install prefix. Tried: "
        + "; ".join(errors)
    )


cdef object __nccl_nd_loaded_so_path = None


cpdef object _inspect_loaded_library_path():
    import os
    # Path of the .so backing the loaded symbols, via dladdr() on a
    # resolved entry point. None if it cannot be determined.
    global __nccl_nd_loaded_so_path
    if __nccl_nd_loaded_so_path is not None:
        return __nccl_nd_loaded_so_path

    cdef dict ptrs = _inspect_function_pointers()
    # Any resolved symbol maps to the same .so.
    cdef intptr_t addr = 0
    for value in ptrs.values():
        if value:
            addr = value
            break

    cdef Dl_info info
    if addr == 0:
        return None
    if dladdr(<void*>addr, &info) == 0 or info.dli_fname == NULL:
        return None
    __nccl_nd_loaded_so_path = os.fsdecode(<bytes>info.dli_fname)
    return __nccl_nd_loaded_so_path


###############################################################################
# Wrapper functions
###############################################################################

cdef ncclResult_t _ncclNdGetVersion(int* version) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclNdGetVersion
    _check_or_init_nccl_nd()
    if __ncclNdGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclNdGetVersion is not found")
    return (<ncclResult_t (*)(int*) noexcept nogil>__ncclNdGetVersion)(
        version)


cdef ncclResult_t _ncclNdCreate(ncclNdHandle_t* handle, ncclComm_t comm) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclNdCreate
    _check_or_init_nccl_nd()
    if __ncclNdCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclNdCreate is not found")
    return (<ncclResult_t (*)(ncclNdHandle_t*, ncclComm_t) noexcept nogil>__ncclNdCreate)(
        handle, comm)


cdef ncclResult_t _ncclNdDestroy(ncclNdHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclNdDestroy
    _check_or_init_nccl_nd()
    if __ncclNdDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclNdDestroy is not found")
    return (<ncclResult_t (*)(ncclNdHandle_t) noexcept nogil>__ncclNdDestroy)(
        handle)


cdef ncclResult_t _ncclNdAllToAll(ncclNdHandle_t handle, const ncclNdTensor_t* input, ncclNdTensor_t* output, int scatter_dim, int gather_dim, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclNdAllToAll
    _check_or_init_nccl_nd()
    if __ncclNdAllToAll == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclNdAllToAll is not found")
    return (<ncclResult_t (*)(ncclNdHandle_t, const ncclNdTensor_t*, ncclNdTensor_t*, int, int, cudaStream_t) noexcept nogil>__ncclNdAllToAll)(
        handle, input, output, scatter_dim, gather_dim, stream)


cdef ncclResult_t _ncclNdGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclNdGroupStart
    _check_or_init_nccl_nd()
    if __ncclNdGroupStart == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclNdGroupStart is not found")
    return (<ncclResult_t (*)() noexcept nogil>__ncclNdGroupStart)(
        )


cdef ncclResult_t _ncclNdGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclNdGroupEnd
    _check_or_init_nccl_nd()
    if __ncclNdGroupEnd == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclNdGroupEnd is not found")
    return (<ncclResult_t (*)() noexcept nogil>__ncclNdGroupEnd)(
        )
