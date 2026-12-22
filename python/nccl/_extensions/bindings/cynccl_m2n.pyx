# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.3.1. Do not modify it directly.

from ._internal cimport nccl_m2n as _nccl_m2n


###############################################################################
# Wrapper functions
###############################################################################

cdef ncclResult_t ncclM2nInit(ncclM2nHandle_t* handle, const ncclM2nConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nInit(handle, config)


cdef ncclResult_t ncclM2nFinalize(ncclM2nHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nFinalize(handle)


cdef const char* ncclM2nGetLastError() noexcept nogil:
    return _nccl_m2n._ncclM2nGetLastError()


cdef ncclResult_t ncclM2nGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nGroupStart()


cdef ncclResult_t ncclM2nGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nGroupEnd()


cdef ncclResult_t ncclM2nGroupAbort() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nGroupAbort()


cdef ncclResult_t ncclReshardWithWindow(ncclM2nHandle_t handle, ncclComm_t comm, ncclWindow_t window, const ncclDistTensor_t* src, const ncclDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclReshardWithWindow(handle, comm, window, src, dst, stream)


cdef ncclResult_t ncclReshard(ncclM2nHandle_t handle, ncclComm_t comm, const ncclDistTensor_t* src, const ncclDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclReshard(handle, comm, src, dst, stream)


cdef ncclResult_t ncclM2nGetConnectorFromComm(ncclM2nHandle_t handle, ncclComm_t comm, ncclM2nConnector_t* connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nGetConnectorFromComm(handle, comm, connector)


cdef ncclResult_t ncclM2nReshardInit(ncclM2nConnector_t connector, const ncclM2nReshardTensorInputs_t* inputs, ncclM2nRole_t role, ncclM2nReshardRequest_t* request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nReshardInit(connector, inputs, role, request)


cdef ncclResult_t ncclM2nConnectorSync(ncclM2nConnector_t connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nConnectorSync(connector)


cdef ncclResult_t ncclM2nReshardStart(ncclM2nReshardRequest_t request, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nReshardStart(request, stream)


cdef ncclResult_t ncclM2nReshardWait(ncclM2nReshardRequest_t request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nReshardWait(request)


cdef ncclResult_t ncclM2nReshardDestroy(ncclM2nReshardRequest_t request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nReshardDestroy(request)


cdef ncclResult_t ncclM2nConnectorDestroy(ncclM2nConnector_t connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil:
    return _nccl_m2n._ncclM2nConnectorDestroy(connector)
