# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.3.1. Do not modify it directly.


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

cdef int _cyb___py_nccl_m2n_init = 0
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
    explicit = os.environ.get("NCCL_M2N_LIBRARY")
    if explicit:
        return [explicit]

    # With no explicit override, prefer the native library bundled with this
    # facade before environment and SONAME fallbacks.
    bundled = bundled_library("nccl_m2n")
    candidates = [bundled] if bundled is not None else []

    home = os.environ.get("NCCL_M2N_HOME")
    if home:
        candidates.append(os.path.join(home, "lib", "libnccl_m2n.so"))

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        for subdir in ("lib", "lib64"):
            candidates.append(os.path.join(conda_prefix, subdir, "libnccl_m2n.so"))

    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            for subdir in ("lib", "lib64"):
                candidates.append(os.path.join(root, subdir, "libnccl_m2n.so"))

    candidates.append("libnccl_m2n.so")
    return candidates


###############################################################################
# Wrapper init
###############################################################################

cdef void* __ncclM2nInit = NULL
cdef void* __ncclM2nFinalize = NULL
cdef void* __ncclM2nGetLastError = NULL
cdef void* __ncclM2nGroupStart = NULL
cdef void* __ncclM2nGroupEnd = NULL
cdef void* __ncclM2nGroupAbort = NULL
cdef void* __ncclReshardWithWindow = NULL
cdef void* __ncclReshard = NULL
cdef void* __ncclM2nGetConnectorFromComm = NULL
cdef void* __ncclM2nReshardInit = NULL
cdef void* __ncclM2nConnectorSync = NULL
cdef void* __ncclM2nReshardStart = NULL
cdef void* __ncclM2nReshardWait = NULL
cdef void* __ncclM2nReshardDestroy = NULL
cdef void* __ncclM2nConnectorDestroy = NULL

cdef int _init_nccl_m2n() except -1 nogil:
    global _cyb___py_nccl_m2n_init
    cdef void* handle = NULL
    with gil, _cyb_symbol_lock:
        if _cyb___py_nccl_m2n_init: return 0

        global __ncclM2nInit
        if handle == NULL:
            handle = load_library()
        __ncclM2nInit = _cyb_dlsym(handle, 'ncclM2nInit')

        global __ncclM2nFinalize
        if handle == NULL:
            handle = load_library()
        __ncclM2nFinalize = _cyb_dlsym(handle, 'ncclM2nFinalize')

        global __ncclM2nGetLastError
        if handle == NULL:
            handle = load_library()
        __ncclM2nGetLastError = _cyb_dlsym(handle, 'ncclM2nGetLastError')

        global __ncclM2nGroupStart
        if handle == NULL:
            handle = load_library()
        __ncclM2nGroupStart = _cyb_dlsym(handle, 'ncclM2nGroupStart')

        global __ncclM2nGroupEnd
        if handle == NULL:
            handle = load_library()
        __ncclM2nGroupEnd = _cyb_dlsym(handle, 'ncclM2nGroupEnd')

        global __ncclM2nGroupAbort
        if handle == NULL:
            handle = load_library()
        __ncclM2nGroupAbort = _cyb_dlsym(handle, 'ncclM2nGroupAbort')

        global __ncclReshardWithWindow
        if handle == NULL:
            handle = load_library()
        __ncclReshardWithWindow = _cyb_dlsym(handle, 'ncclReshardWithWindow')

        global __ncclReshard
        if handle == NULL:
            handle = load_library()
        __ncclReshard = _cyb_dlsym(handle, 'ncclReshard')

        global __ncclM2nGetConnectorFromComm
        if handle == NULL:
            handle = load_library()
        __ncclM2nGetConnectorFromComm = _cyb_dlsym(handle, 'ncclM2nGetConnectorFromComm')

        global __ncclM2nReshardInit
        if handle == NULL:
            handle = load_library()
        __ncclM2nReshardInit = _cyb_dlsym(handle, 'ncclM2nReshardInit')

        global __ncclM2nConnectorSync
        if handle == NULL:
            handle = load_library()
        __ncclM2nConnectorSync = _cyb_dlsym(handle, 'ncclM2nConnectorSync')

        global __ncclM2nReshardStart
        if handle == NULL:
            handle = load_library()
        __ncclM2nReshardStart = _cyb_dlsym(handle, 'ncclM2nReshardStart')

        global __ncclM2nReshardWait
        if handle == NULL:
            handle = load_library()
        __ncclM2nReshardWait = _cyb_dlsym(handle, 'ncclM2nReshardWait')

        global __ncclM2nReshardDestroy
        if handle == NULL:
            handle = load_library()
        __ncclM2nReshardDestroy = _cyb_dlsym(handle, 'ncclM2nReshardDestroy')

        global __ncclM2nConnectorDestroy
        if handle == NULL:
            handle = load_library()
        __ncclM2nConnectorDestroy = _cyb_dlsym(handle, 'ncclM2nConnectorDestroy')

        missing = []
        if __ncclM2nInit == NULL: missing.append("ncclM2nInit")
        if __ncclM2nFinalize == NULL: missing.append("ncclM2nFinalize")
        if __ncclM2nGetLastError == NULL: missing.append("ncclM2nGetLastError")
        if __ncclM2nGroupStart == NULL: missing.append("ncclM2nGroupStart")
        if __ncclM2nGroupEnd == NULL: missing.append("ncclM2nGroupEnd")
        if __ncclM2nGroupAbort == NULL: missing.append("ncclM2nGroupAbort")
        if __ncclReshardWithWindow == NULL: missing.append("ncclReshardWithWindow")
        if __ncclReshard == NULL: missing.append("ncclReshard")
        if missing:
            raise FunctionNotFoundError("libnccl_m2n.so lacks legacy API symbols: " + ", ".join(missing))

        _cyb_atomic_int_store(<int *>&_cyb___py_nccl_m2n_init, 1)
        return 0

cdef inline int _check_or_init_nccl_m2n() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_nccl_m2n_init):
        return 0

    return _init_nccl_m2n()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_nccl_m2n()
    cdef dict data = {}
    global __ncclM2nInit
    data["__ncclM2nInit"] = <intptr_t>__ncclM2nInit

    global __ncclM2nFinalize
    data["__ncclM2nFinalize"] = <intptr_t>__ncclM2nFinalize

    global __ncclM2nGetLastError
    data["__ncclM2nGetLastError"] = <intptr_t>__ncclM2nGetLastError

    global __ncclM2nGroupStart
    data["__ncclM2nGroupStart"] = <intptr_t>__ncclM2nGroupStart

    global __ncclM2nGroupEnd
    data["__ncclM2nGroupEnd"] = <intptr_t>__ncclM2nGroupEnd

    global __ncclM2nGroupAbort
    data["__ncclM2nGroupAbort"] = <intptr_t>__ncclM2nGroupAbort

    global __ncclReshardWithWindow
    data["__ncclReshardWithWindow"] = <intptr_t>__ncclReshardWithWindow

    global __ncclReshard
    data["__ncclReshard"] = <intptr_t>__ncclReshard

    global __ncclM2nGetConnectorFromComm
    data["__ncclM2nGetConnectorFromComm"] = <intptr_t>__ncclM2nGetConnectorFromComm

    global __ncclM2nReshardInit
    data["__ncclM2nReshardInit"] = <intptr_t>__ncclM2nReshardInit

    global __ncclM2nConnectorSync
    data["__ncclM2nConnectorSync"] = <intptr_t>__ncclM2nConnectorSync

    global __ncclM2nReshardStart
    data["__ncclM2nReshardStart"] = <intptr_t>__ncclM2nReshardStart

    global __ncclM2nReshardWait
    data["__ncclM2nReshardWait"] = <intptr_t>__ncclM2nReshardWait

    global __ncclM2nReshardDestroy
    data["__ncclM2nReshardDestroy"] = <intptr_t>__ncclM2nReshardDestroy

    global __ncclM2nConnectorDestroy
    data["__ncclM2nConnectorDestroy"] = <intptr_t>__ncclM2nConnectorDestroy
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library() except* with gil:
    # libnccl_m2n.so has NEEDED libnccl.so.2. Forcing nccl4py's loader to run
    # maps that SONAME RTLD_GLOBAL first, so the NEEDED resolves without a
    # filesystem search and nccl4py stays the one place that locates libnccl.
    from nccl.bindings._internal import nccl as _nccl_loader
    _nccl_loader._inspect_function_pointers()

    cdef void* handle = NULL
    cdef bytes path_bytes
    cdef char* err_msg
    errors = []

    for path in _candidate_library_paths():
        if path != "libnccl_m2n.so" and not os.path.exists(path):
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
        "Failed to dlopen libnccl_m2n.so. Set NCCL_M2N_LIBRARY to the "
        "shared library path or NCCL_M2N_HOME to an install prefix. Tried: "
        + "; ".join(errors)
    )


cdef object __nccl_m2n_loaded_so_path = None


cpdef object _inspect_loaded_library_path():
    import os
    # Path of the .so backing the loaded symbols, via dladdr() on a
    # resolved entry point. None if it cannot be determined.
    global __nccl_m2n_loaded_so_path
    if __nccl_m2n_loaded_so_path is not None:
        return __nccl_m2n_loaded_so_path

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
    __nccl_m2n_loaded_so_path = os.fsdecode(<bytes>info.dli_fname)
    return __nccl_m2n_loaded_so_path


###############################################################################
# Wrapper functions
###############################################################################

cdef ncclResult_t _ncclM2nInit(ncclM2nHandle_t* handle, const ncclM2nConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nInit
    _check_or_init_nccl_m2n()
    if __ncclM2nInit == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nInit is not found")
    return (<ncclResult_t (*)(ncclM2nHandle_t*, const ncclM2nConfig_t*) noexcept nogil>__ncclM2nInit)(
        handle, config)


cdef ncclResult_t _ncclM2nFinalize(ncclM2nHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nFinalize
    _check_or_init_nccl_m2n()
    if __ncclM2nFinalize == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nFinalize is not found")
    return (<ncclResult_t (*)(ncclM2nHandle_t) noexcept nogil>__ncclM2nFinalize)(
        handle)


cdef const char* _ncclM2nGetLastError() noexcept nogil:
    global __ncclM2nGetLastError
    _check_or_init_nccl_m2n()
    if __ncclM2nGetLastError == NULL:
        return NULL
    return (<const char* (*)() noexcept nogil>__ncclM2nGetLastError)(
        )


cdef ncclResult_t _ncclM2nGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nGroupStart
    _check_or_init_nccl_m2n()
    if __ncclM2nGroupStart == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nGroupStart is not found")
    return (<ncclResult_t (*)() noexcept nogil>__ncclM2nGroupStart)(
        )


cdef ncclResult_t _ncclM2nGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nGroupEnd
    _check_or_init_nccl_m2n()
    if __ncclM2nGroupEnd == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nGroupEnd is not found")
    return (<ncclResult_t (*)() noexcept nogil>__ncclM2nGroupEnd)(
        )


cdef ncclResult_t _ncclM2nGroupAbort() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nGroupAbort
    _check_or_init_nccl_m2n()
    if __ncclM2nGroupAbort == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nGroupAbort is not found")
    return (<ncclResult_t (*)() noexcept nogil>__ncclM2nGroupAbort)(
        )


cdef ncclResult_t _ncclReshardWithWindow(ncclM2nHandle_t handle, ncclComm_t comm, ncclWindow_t window, const ncclDistTensor_t* src, const ncclDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclReshardWithWindow
    _check_or_init_nccl_m2n()
    if __ncclReshardWithWindow == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclReshardWithWindow is not found")
    return (<ncclResult_t (*)(ncclM2nHandle_t, ncclComm_t, ncclWindow_t, const ncclDistTensor_t*, const ncclDistTensor_t*, cudaStream_t) noexcept nogil>__ncclReshardWithWindow)(
        handle, comm, window, src, dst, stream)


cdef ncclResult_t _ncclReshard(ncclM2nHandle_t handle, ncclComm_t comm, const ncclDistTensor_t* src, const ncclDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclReshard
    _check_or_init_nccl_m2n()
    if __ncclReshard == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclReshard is not found")
    return (<ncclResult_t (*)(ncclM2nHandle_t, ncclComm_t, const ncclDistTensor_t*, const ncclDistTensor_t*, cudaStream_t) noexcept nogil>__ncclReshard)(
        handle, comm, src, dst, stream)


cdef ncclResult_t _ncclM2nGetConnectorFromComm(ncclM2nHandle_t handle, ncclComm_t comm, ncclM2nConnector_t* connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nGetConnectorFromComm
    _check_or_init_nccl_m2n()
    if __ncclM2nGetConnectorFromComm == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nGetConnectorFromComm is not found")
    return (<ncclResult_t (*)(ncclM2nHandle_t, ncclComm_t, ncclM2nConnector_t*) noexcept nogil>__ncclM2nGetConnectorFromComm)(
        handle, comm, connector)


cdef ncclResult_t _ncclM2nReshardInit(ncclM2nConnector_t connector, const ncclM2nReshardTensorInputs_t* inputs, ncclM2nRole_t role, ncclM2nReshardRequest_t* request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nReshardInit
    _check_or_init_nccl_m2n()
    if __ncclM2nReshardInit == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nReshardInit is not found")
    return (<ncclResult_t (*)(ncclM2nConnector_t, const ncclM2nReshardTensorInputs_t*, ncclM2nRole_t, ncclM2nReshardRequest_t*) noexcept nogil>__ncclM2nReshardInit)(
        connector, inputs, role, request)


cdef ncclResult_t _ncclM2nConnectorSync(ncclM2nConnector_t connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nConnectorSync
    _check_or_init_nccl_m2n()
    if __ncclM2nConnectorSync == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nConnectorSync is not found")
    return (<ncclResult_t (*)(ncclM2nConnector_t) noexcept nogil>__ncclM2nConnectorSync)(
        connector)


cdef ncclResult_t _ncclM2nReshardStart(ncclM2nReshardRequest_t request, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nReshardStart
    _check_or_init_nccl_m2n()
    if __ncclM2nReshardStart == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nReshardStart is not found")
    return (<ncclResult_t (*)(ncclM2nReshardRequest_t, cudaStream_t) noexcept nogil>__ncclM2nReshardStart)(
        request, stream)


cdef ncclResult_t _ncclM2nReshardWait(ncclM2nReshardRequest_t request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nReshardWait
    _check_or_init_nccl_m2n()
    if __ncclM2nReshardWait == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nReshardWait is not found")
    return (<ncclResult_t (*)(ncclM2nReshardRequest_t) noexcept nogil>__ncclM2nReshardWait)(
        request)


cdef ncclResult_t _ncclM2nReshardDestroy(ncclM2nReshardRequest_t request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nReshardDestroy
    _check_or_init_nccl_m2n()
    if __ncclM2nReshardDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nReshardDestroy is not found")
    return (<ncclResult_t (*)(ncclM2nReshardRequest_t) noexcept nogil>__ncclM2nReshardDestroy)(
        request)


cdef ncclResult_t _ncclM2nConnectorDestroy(ncclM2nConnector_t connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    global __ncclM2nConnectorDestroy
    _check_or_init_nccl_m2n()
    if __ncclM2nConnectorDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function ncclM2nConnectorDestroy is not found")
    return (<ncclResult_t (*)(ncclM2nConnector_t) noexcept nogil>__ncclM2nConnectorDestroy)(
        connector)
