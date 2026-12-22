# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.3.1. Do not modify it directly.



# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport uint32_t


# <<<< END OF PREAMBLE CONTENT >>>>

from nccl.bindings.cynccl cimport ncclResult_t, ncclDataType_t, ncclComm_t, ncclWindow_t, _NCCLRESULT_T_INTERNAL_LOADING_ERROR

from libc.stdint cimport uint64_t

###############################################################################
# Types (structs, enums, ...)
###############################################################################

# The generated declarations encode the M2N ABI, including these public
# constants, so wheel builds do not require nccl_m2n.h at build time.
cdef extern from *:
    """
    #include <limits.h>
    enum {
      NCCL_RESHARD_MESH_NDIMS = 2,
      NCCL_RESHARD_MAX_MESH_DIMS = 2,
      NCCL_RESHARD_MAX_TENSOR_DIMS = 3,
      NCCL_RESHARD_REPLICATE = -1,
      NCCL_M2N_CONFIG_UNDEF_INT = INT_MIN,
      NCCL_M2N_API_MAGIC = 0x4d324e32u,
      NCCL_M2N_TENSOR_MAGIC = 0x4d32544eu,
      NCCL_M2N_RESHARD_TENSOR_INPUTS_MAGIC = 0x4d325254u,
      NCCL_M2N_API_VERSION = 3u
    };
    """
    enum:
        NCCL_RESHARD_MESH_NDIMS
        NCCL_RESHARD_MAX_MESH_DIMS
        NCCL_RESHARD_MAX_TENSOR_DIMS
        NCCL_RESHARD_REPLICATE
        NCCL_M2N_CONFIG_UNDEF_INT
        NCCL_M2N_API_MAGIC
        NCCL_M2N_API_VERSION
        NCCL_M2N_TENSOR_MAGIC
        NCCL_M2N_RESHARD_TENSOR_INPUTS_MAGIC

# enums
ctypedef enum ncclM2nRole_t "ncclM2nRole_t":
    NCCL_M2N_ROLE_SOURCE "NCCL_M2N_ROLE_SOURCE" = 0
    NCCL_M2N_ROLE_DESTINATION "NCCL_M2N_ROLE_DESTINATION" = 1


# types
cdef extern from *:
    """
    #include <driver_types.h>
    #include <library_types.h>
    #include <cuComplex.h>
    """
    ctypedef void* cudaStream_t 'cudaStream_t'
    ctypedef int cudaError_t 'cudaError_t'


ctypedef void* ncclM2nHandle_t 'ncclM2nHandle_t'

ctypedef void* ncclM2nConnector_t 'ncclM2nConnector_t'

ctypedef void* ncclM2nReshardRequest_t 'ncclM2nReshardRequest_t'

ctypedef struct ncclMesh_t 'ncclMesh_t':
    size_t size
    unsigned int version
    int ndims
    int* dims
    int startRank

ctypedef struct ncclM2nConfig_t 'ncclM2nConfig_t':
    size_t size
    unsigned int magic
    unsigned int version
    int maxCta
    int timeoutMs

ctypedef struct ncclM2nTensorShard_t 'ncclM2nTensorShard_t':
    uint32_t shardIndex
    uint32_t shardCount

ctypedef struct ncclM2nTensor_t 'ncclM2nTensor_t':
    unsigned int size
    unsigned int magic
    void* dataPtr
    const size_t* localShape
    int ndims
    ncclDataType_t dtype

ctypedef struct ncclDistTensor_t 'ncclDistTensor_t':
    size_t size
    unsigned int version
    void* dataPtr
    size_t* localShape
    int ndims
    ncclDataType_t dtype
    const ncclMesh_t* mesh
    int* placements

ctypedef struct ncclM2nReshardTensorInputs_t 'ncclM2nReshardTensorInputs_t':
    unsigned int size
    unsigned int magic
    const char* tensorName
    const ncclM2nTensor_t* tensor
    const ncclM2nTensorShard_t* shard


###############################################################################
# Functions
###############################################################################

cdef ncclResult_t ncclM2nInit(ncclM2nHandle_t* handle, const ncclM2nConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nFinalize(ncclM2nHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef const char* ncclM2nGetLastError() noexcept nogil
cdef ncclResult_t ncclM2nGroupStart() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nGroupEnd() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nGroupAbort() except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclReshardWithWindow(ncclM2nHandle_t handle, ncclComm_t comm, ncclWindow_t window, const ncclDistTensor_t* src, const ncclDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclReshard(ncclM2nHandle_t handle, ncclComm_t comm, const ncclDistTensor_t* src, const ncclDistTensor_t* dst, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nGetConnectorFromComm(ncclM2nHandle_t handle, ncclComm_t comm, ncclM2nConnector_t* connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nReshardInit(ncclM2nConnector_t connector, const ncclM2nReshardTensorInputs_t* inputs, ncclM2nRole_t role, ncclM2nReshardRequest_t* request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nConnectorSync(ncclM2nConnector_t connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nReshardStart(ncclM2nReshardRequest_t request, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nReshardWait(ncclM2nReshardRequest_t request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nReshardDestroy(ncclM2nReshardRequest_t request) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclM2nConnectorDestroy(ncclM2nConnector_t connector) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
