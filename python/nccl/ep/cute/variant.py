# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The variant of a device handle: the code its calls run, as its Info's variant fields name it."""

from dataclasses import dataclass
from nccl.ep.enums import (
    CombineQuantizationRecipe as CombineQuant,
    DevCombineAlgo as CombineAlgo,
    DevDispatchAlgo as DispatchAlgo,
    DevRankRole as RankRole,
    DevRowType as RowType,
    DevStreaming as Streaming,
    DispatchQuantizationRecipe as DispatchQuant,
    Layout,
)


@dataclass(frozen=True)
class DevVariant:
    """The variant fields of ncclEpDevHandleInfo_t (nccl_ep_device.h). A prepared handle's comes from its Info
    (DeviceHandle(dev)); a kernel compiled ahead of time names the ones it serves (DeviceHandle variants=)."""

    layout: Layout
    dispatch_algo: DispatchAlgo
    combine_algo: CombineAlgo
    dispatch_row_type: RowType
    combine_row_type: RowType
    dispatch_quant: DispatchQuant = DispatchQuant.NONE
    combine_quant: CombineQuant = CombineQuant.NONE
    rank_role: RankRole = RankRole.EP
    streaming: Streaming = Streaming.OFF
    dispatch_zero_copy: bool = False
    dispatch_one_word: bool = False
    dispatch_lamport_header: bool = False
    dispatch_records_dst: bool = False
