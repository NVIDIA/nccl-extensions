# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.2.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport uint64_t


# <<<< END OF PREAMBLE CONTENT >>>>

from nccl.bindings.cynccl cimport ncclResult_t, ncclDataType_t, ncclComm_t, ncclWindow_t, _NCCLRESULT_T_INTERNAL_LOADING_ERROR



###############################################################################
# Types (structs, enums, ...)
###############################################################################

# Binding-side bound on descriptor rank; the C API accepts 2-D and 4-D
# tensors today. Not part of nccl_nd.h.
cdef extern from *:
    """
    enum {
      NCCL_ND_MAX_DIMS = 8
    };
    """
    enum:
        NCCL_ND_MAX_DIMS

# enums



# types
cdef extern from *:
    """
    #include <driver_types.h>
    #include <library_types.h>
    #include <cuComplex.h>
    """
    ctypedef void* cudaStream_t 'cudaStream_t'


ctypedef void* ncclNdHandle_t 'ncclNdHandle_t'

ctypedef struct ncclNdTensor_t 'ncclNdTensor_t':
    unsigned int ndim
    ncclDataType_t datatype
    void* data
    ncclWindow_t win_hdl
    uint64_t win_offset
    size_t* sizes
    size_t* strides


###############################################################################
# Functions
###############################################################################

cdef ncclResult_t ncclNdGetVersion(int* version) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclNdCreate(ncclNdHandle_t* handle, ncclComm_t comm) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclNdDestroy(ncclNdHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclNdAllToAll(ncclNdHandle_t handle, const ncclNdTensor_t* input, ncclNdTensor_t* output, int scatter_dim, int gather_dim, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclNdGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclNdGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
