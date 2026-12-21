# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.2.0. Do not modify it directly.

from ._internal cimport nccl_nd as _nccl_nd


###############################################################################
# Wrapper functions
###############################################################################

cdef ncclResult_t ncclNdGetVersion(int* version) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_nd._ncclNdGetVersion(version)


cdef ncclResult_t ncclNdCreate(ncclNdHandle_t* handle, ncclComm_t comm) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_nd._ncclNdCreate(handle, comm)


cdef ncclResult_t ncclNdDestroy(ncclNdHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_nd._ncclNdDestroy(handle)


cdef ncclResult_t ncclNdAllToAll(ncclNdHandle_t handle, const ncclNdTensor_t* input, ncclNdTensor_t* output, int scatter_dim, int gather_dim, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_nd._ncclNdAllToAll(handle, input, output, scatter_dim, gather_dim, stream)


cdef ncclResult_t ncclNdGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_nd._ncclNdGroupStart()


cdef ncclResult_t ncclNdGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_nd._ncclNdGroupEnd()
