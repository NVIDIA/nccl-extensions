# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""NCCL M2N: Pythonic wrappers for ``libnccl_m2n.so``.

This module is provided by the ``nccl-extensions`` distribution under the
shared ``nccl`` namespace. It wraps the global NCCL M2N C API from
``nccl_m2n.h`` while reusing NCCL4Py communicator, window, stream, and buffer
conventions.
"""

from nccl._extensions.bindings.nccl_m2n import (
    FunctionNotFoundError,
    NCCLReshardError as NcclReshardError,
)
from nccl.m2n.api import (
    finalize,
    group,
    group_abort,
    group_end,
    group_start,
    init,
    reshard,
    reshard_with_window,
    xdtensor_reshard,
)
from nccl.m2n.config import Config
from nccl.m2n.constants import MAX_TENSOR_DIMS, MESH_NDIMS
from nccl.m2n.handle import Handle, PreparedReshard
from nccl.m2n.mesh import Mesh
from nccl.m2n.placement import Replicate, Shard
from nccl.m2n.tensor import DistTensor
from nccl.m2n.request import (Connector, LocalTensor, Request, ReshardTensorInputs,
                              Role, TensorShard)

__all__ = [
    "Connector", "LocalTensor", "Request", "ReshardTensorInputs", "Role",
    "TensorShard",
    "MAX_TENSOR_DIMS",
    "MESH_NDIMS",
    "Config",
    "DistTensor",
    "FunctionNotFoundError",
    "Handle",
    "Mesh",
    "PreparedReshard",
    "NcclReshardError",
    "Replicate",
    "Shard",
    "finalize",
    "group",
    "group_abort",
    "group_end",
    "group_start",
    "init",
    "reshard",
    "reshard_with_window",
    "xdtensor_reshard",
]
