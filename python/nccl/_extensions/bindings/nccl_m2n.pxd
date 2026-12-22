# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.4.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t


# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t

from .cynccl_m2n cimport *


###############################################################################
# Types
###############################################################################

ctypedef ncclM2nHandle_t Handle
ctypedef ncclM2nConnector_t Connector
ctypedef ncclM2nReshardRequest_t ReshardRequest
ctypedef ncclM2nTensorShard_t TensorShard

ctypedef ncclComm_t Comm
ctypedef ncclWindow_t Window
ctypedef cudaStream_t Stream


###############################################################################
# Enum
###############################################################################

ctypedef ncclM2nRole_t _Role


###############################################################################
# Functions
###############################################################################

cpdef intptr_t init(intptr_t config) except? 0
cpdef finalize(intptr_t handle)
cpdef m2n_get_last_error()
cpdef group_start()
cpdef group_end()
cpdef group_abort()
cpdef reshard_with_window(intptr_t handle, intptr_t comm, intptr_t window, intptr_t src, intptr_t dst, intptr_t stream)
cpdef reshard(intptr_t handle, intptr_t comm, intptr_t src, intptr_t dst, intptr_t stream)
cpdef intptr_t m2n_get_connector_from_comm(intptr_t handle, intptr_t comm) except? 0
cpdef intptr_t m2n_reshard_init(intptr_t connector, intptr_t inputs, int role) except? 0
cpdef m2n_sync(intptr_t connector)
cpdef m2n_reshard_start(intptr_t request, intptr_t stream)
cpdef m2n_reshard_wait(intptr_t request)
cpdef m2n_reshard_destroy(intptr_t request)
cpdef connector_destroy(intptr_t connector)
cpdef object get_library_path()
