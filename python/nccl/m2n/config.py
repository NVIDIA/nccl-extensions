# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""Configuration wrapper for ``ncclM2nConfig_t``."""

from __future__ import annotations

import numbers
from dataclasses import dataclass

from nccl._extensions.bindings import nccl_m2n as _m2n_bindings


@dataclass(frozen=True)
class Config:
    """Pythonic configuration for :meth:`nccl.m2n.Handle.create`.

    The low-level ``nccl._extensions.bindings.nccl_m2n.Config`` class remains the raw
    C ABI wrapper.  This high-level dataclass intentionally exposes Python
    naming and ``None`` defaults while converting to the binding object at the
    call site. ``max_cta=None`` forwards ``NCCL_M2N_CONFIG_UNDEF_INT`` so the
    library default or ``NCCL_RESHARD_NUM_CTAS`` environment override applies.
    ``timeout_ms=None`` inherits ``NCCL_M2N_TIMEOUT_MS``; ``0`` disables the
    timeout for this handle. It bounds the waits for NCCL host calls inside each
    M2N call and needs communicators created with ``blocking = 0``; it does not
    watch GPU work after the call returns. A timeout does not exit the process,
    but it is terminal for M2N in the process: the call raises with
    ``ncclTimeout``, the library logs it, and every later init, group or
    reshard call raises with ``ncclTimeout`` (finalize and group abort still
    run), so stop submitting work and restart the process.
    """

    max_cta: int | None = None
    timeout_ms: int | None = None

    def __post_init__(self) -> None:
        if self.max_cta is not None and self.max_cta <= 0:
            raise ValueError(f"max_cta must be positive or None, got {self.max_cta}")
        if self.timeout_ms is not None and (
            isinstance(self.timeout_ms, bool)
            or not isinstance(self.timeout_ms, numbers.Integral)
            or not 0 <= self.timeout_ms <= 2**31 - 1
        ):
            # int() in to_binding would truncate 0.5 to 0, which disables the timeout;
            # the C field is a 32-bit int.
            raise ValueError(f"timeout_ms must be an int in [0, 2**31 - 1] or None, got {self.timeout_ms!r}")

    def to_binding(self) -> _m2n_bindings.Config:
        config = _m2n_bindings.Config()
        if self.max_cta is not None:
            config.maxCta = int(self.max_cta)
        if self.timeout_ms is not None:
            # timeoutMs exists from config version 3; the library ignores it in a version-2 config.
            config.version = 3
            config.timeoutMs = int(self.timeout_ms)
        return config


__all__ = ["Config"]
