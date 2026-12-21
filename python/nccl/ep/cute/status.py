# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The values the device calls return, and the worker that runs a whole role."""


class Status:
    """The ncclResult_t values a device call returns (nccl.h)."""

    SUCCESS = 0
    INVALID_ARGUMENT = 4
    INVALID_USAGE = 5
    REMOTE_ERROR = 6
    IN_PROGRESS = 7


class _WholeRole:
    def __repr__(self):
        return "WHOLE_ROLE"


# As a call's worker: the calling CTA runs every share of the role.
WHOLE_ROLE = _WholeRole()
