# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""NCCL ND: Pythonic API for ``libnccl_nd.so``.

The ND APIs are experimental and subject to change.

ND redistributes an N-dimensional tensor across the ranks of a communicator:
each rank splits its input along ``scatter_dim``, and concatenates the pieces
it receives along ``gather_dim`` (the all-to-all used by Ulysses-style
sequence parallelism).

:class:`Handle` binds ND to an NCCL4Py ``Communicator``. :class:`Tensor`
describes an input in a symmetric window or a plain device output.
See ``README.md`` for layouts, grouping and synchronization.
"""

from nccl._extensions.bindings.nccl_nd import FunctionNotFoundError, NCCLNdError as NdError
from nccl.nd.api import (
    Handle,
    Tensor,
    get_version,
    group,
    group_end,
    group_start,
    version,
)

__all__ = [
    "FunctionNotFoundError",
    "Handle",
    "NdError",
    "Tensor",
    "get_version",
    "group",
    "group_end",
    "group_start",
    "version",
]
