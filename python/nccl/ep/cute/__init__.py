# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NCCL EP device calls for CuTe kernels."""

from .device_handle import DeviceHandle
from .recv_view import RecvView
from .status import WHOLE_ROLE, Status
from .variant import DevVariant

_CALLS = ("dev_dispatch", "dev_recv", "dev_try_recv", "dev_wait_recv", "dev_return", "dev_combine",
          "dev_release_metadata", "dev_release_staging", "dev_make_expert_mask")

__all__ = ["DeviceHandle", "DevVariant", "RecvView", "Status", "WHOLE_ROLE", *_CALLS]


def __getattr__(name):
    # The calls import CuTe; the bundle tools (bindings/ir) import this package without it.
    if name in _CALLS:
        from . import handle_operations

        return getattr(handle_operations, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
