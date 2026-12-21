# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# nccl_ep_device.h declares this tag without defining it on the host.
cdef extern from *:
    """
    struct ncclEpDevHandle;
    """
    ctypedef struct ncclEpDevHandle:
        pass
