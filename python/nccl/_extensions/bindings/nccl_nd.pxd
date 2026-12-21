# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.2.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t


# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t

from .cynccl_nd cimport *


###############################################################################
# Types
###############################################################################

ctypedef ncclNdHandle_t Handle

ctypedef ncclComm_t Comm
ctypedef cudaStream_t Stream


###############################################################################
# Enum
###############################################################################




###############################################################################
# Functions
###############################################################################

cpdef int get_version() except? -1
cpdef intptr_t create(intptr_t comm) except? 0
cpdef destroy(intptr_t handle)
cpdef all_to_all(intptr_t handle, intptr_t input, intptr_t output, int scatter_dim, int gather_dim, intptr_t stream)
cpdef group_start()
cpdef group_end()
cpdef object get_library_path()
