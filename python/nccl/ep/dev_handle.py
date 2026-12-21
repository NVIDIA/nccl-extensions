# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Device handles (``nccl_ep_device.h``): :class:`DevHandle`, its
configuration :class:`DevHandleConfig`, its resolved configuration
:class:`DevHandleInfo`, and :class:`WarpGroupConfig`.

A device handle lets a CUDA or CuTe kernel run the four LL blocks (Dispatch,
Recv, Return, Combine) of a parent :class:`Handle` itself. Prepare one with
:py:meth:`Handle.prepare_dev_handle`; the parent owns it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from nccl.core.typing import NcclDataType, NcclInvalid

from nccl._extensions._binding_helpers import binding_dataclass
from nccl._extensions.bindings import nccl_ep as _ep_bindings
from nccl.ep.enums import (
    CombineQuantizationRecipe,
    DevCombineAlgo,
    DevDispatchAlgo,
    DevRankRole,
    DevReturnMode,
    DevRowType,
    DevStreaming,
    DispatchQuantizationRecipe,
    ExpertIdKind,
    Layout,
    Operation,
    RecvOutPolicy,
)

from nccl.ep.tensor import Tensor

if TYPE_CHECKING:
    from nccl.core.resources import RegisteredWindowHandle
    from nccl.ep.handle import Handle


__all__ = ["DevHandle", "DevHandleConfig", "DevHandleInfo", "WarpGroupConfig"]

@dataclass(frozen=True, kw_only=True)
class DevHandleConfig:
    """Pythonic configuration for :py:meth:`Handle.prepare_dev_handle`.

    Mirrors :c:struct:`ncclEpDevHandleConfig_t` initialized with
    ``NCCL_EP_DEV_HANDLE_CONFIG_INIT`` (BF16, no quantization). Zero CTA
    counts and ``threads_per_cta`` select library defaults, which
    :py:meth:`DevHandle.info` reports.

    Attributes:
        dispatch_in_window, recv_out_window, return_in_window,
            combine_out_window: The four registered windows, one per block
            (Dispatch reads, Recv writes, Return reads, Combine writes).
            Required. A :py:class:`~nccl.core.RegisteredWindowHandle`, or a
            raw window handle.
        dispatch_in_window_bytes, recv_out_window_bytes,
            return_in_window_bytes, combine_out_window_bytes: Each window's
            accessible extent from its base. With a window object, zero
            uses its size. Raw window handles require an explicit extent.
        hidden: Elements per token row. Required.
        topk_weights: FP32 or BF16 ``[T, top_k]`` router weights. Required.
        recv_expert_token_counts: Expert-major: INT32 ``[L]`` tokens
            received per local expert. Required there.
        dispatch_in_scales, recv_out_scales, return_in_scales: Scale tensors
            of the quantization recipes.
        recv_topk_idx, recv_topk_weights, recv_rank_token_counts:
            Rank-major routing outputs; ``recv_topk_weights`` takes
            ``topk_weights``' dtype.
        threads_per_cta, dispatch_ctas, recv_ctas, return_ctas,
            combine_ctas: CTA budget, one per block.
        recv_tile_tokens: Tokens per Recv tile; ``0`` disables tiling.
        streaming_return: Enable selected-row Return and row readiness
            for results. Tiling is configured separately.
        requested_waves_in_flight: Maximum outstanding exchanges. Two
            requires a compatible plan and two receive and Return slots.
        dispatch_quant, combine_quant, dispatch_round_scale: Quantization.
        recv_topk_idx_type: Numbering of ``recv_topk_idx``.
        dispatch_in_datatype, return_in_datatype, combine_out_datatype:
            Datatypes; ``None`` keeps BF16.
        recv_out_policy: What Recv writes into ``recv_out_window``.

    The windows and tensors must stay valid until the parent handle is
    destroyed. See ``ncclEpDevHandleConfig_t`` in
    ``nccl_ep/include/nccl_ep_device.h`` for each field's contract.
    """

    dispatch_in_window: RegisteredWindowHandle | int | None = None
    dispatch_in_window_bytes: int = 0
    recv_out_window: RegisteredWindowHandle | int | None = None
    recv_out_window_bytes: int = 0
    return_in_window: RegisteredWindowHandle | int | None = None
    return_in_window_bytes: int = 0
    combine_out_window: RegisteredWindowHandle | int | None = None
    combine_out_window_bytes: int = 0
    hidden: int = 0
    topk_weights: Tensor | None = None
    recv_expert_token_counts: Tensor | None = None
    dispatch_in_scales: Tensor | None = None
    recv_out_scales: Tensor | None = None
    return_in_scales: Tensor | None = None
    recv_topk_idx: Tensor | None = None
    recv_topk_weights: Tensor | None = None
    recv_rank_token_counts: Tensor | None = None
    threads_per_cta: int = 0
    dispatch_ctas: int = 0
    recv_ctas: int = 0
    return_ctas: int = 0
    combine_ctas: int = 0
    recv_tile_tokens: int = 0
    streaming_return: DevReturnMode = DevReturnMode.WHOLE_WAVE_ONLY
    requested_waves_in_flight: int = 1
    dispatch_quant: DispatchQuantizationRecipe = DispatchQuantizationRecipe.NONE
    combine_quant: CombineQuantizationRecipe = CombineQuantizationRecipe.NONE
    dispatch_round_scale: int = 0
    recv_topk_idx_type: ExpertIdKind = ExpertIdKind.AUTO
    dispatch_in_datatype: NcclDataType | None = None
    return_in_datatype: NcclDataType | None = None
    combine_out_datatype: NcclDataType | None = None
    recv_out_policy: RecvOutPolicy = RecvOutPolicy.CONTIGUOUS

    def _to_lowpp(self) -> _ep_bindings.DevHandleConfig:
        config = _ep_bindings.DevHandleConfig()
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if name.endswith("_window") and value is not None and not isinstance(value, int):
                value = value.handle
            elif name.endswith("_window_bytes") and value == 0:
                window = getattr(self, name.removesuffix("_bytes"))
                if window is not None and not isinstance(window, int):
                    value = int(window.size)
            elif isinstance(value, Tensor):
                value = value.ptr
            if value is not None:
                setattr(config, name, value)
        return config


@dataclass(frozen=True)
class DevHandleInfo:
    """Resolved configuration of a device handle, from :py:meth:`DevHandle.info`.

    Mirrors :c:struct:`ncclEpDevHandleInfo_t`: every zero and AUTO passed in
    :class:`DevHandleConfig` comes back as the value device calls use.
    ``shared_memory_bytes`` is the most dynamic shared memory a device call
    of the handle needs.
    """

    hidden: int
    topk: int
    num_ranks: int
    num_local_experts: int
    num_tokens: int
    max_tokens_per_rank: int
    layout: Layout
    dispatch_in_datatype: NcclDataType
    return_in_datatype: NcclDataType
    combine_out_datatype: NcclDataType
    routing_index_bytes: int
    output_element_bytes: int
    dispatch_quant: DispatchQuantizationRecipe
    combine_quant: CombineQuantizationRecipe
    scale_datatype: NcclDataType
    scales_per_token: int
    dispatch_round_scale: int
    threads_per_cta: int
    dispatch_ctas: int
    recv_ctas: int
    return_ctas: int
    combine_ctas: int
    shared_memory_bytes: int
    recv_tile_tokens: int
    streaming_return: DevReturnMode
    waves_in_flight: int
    has_fabric_peers: int
    recv_out_policy: RecvOutPolicy
    dispatch_algo: DevDispatchAlgo
    combine_algo: DevCombineAlgo
    dispatch_row_type: DevRowType
    combine_row_type: DevRowType
    rank_role: DevRankRole
    streaming: DevStreaming
    dispatch_zero_copy: int
    dispatch_one_word: int
    dispatch_lamport_header: int
    dispatch_records_dst: int
    dispatch_dest_split: int


_INFO_TYPES = {
    "layout": Layout,
    "dispatch_in_datatype": NcclDataType,
    "return_in_datatype": NcclDataType,
    "combine_out_datatype": NcclDataType,
    "dispatch_quant": DispatchQuantizationRecipe,
    "combine_quant": CombineQuantizationRecipe,
    "scale_datatype": NcclDataType,
    "recv_out_policy": RecvOutPolicy,
    "dispatch_algo": DevDispatchAlgo,
    "combine_algo": DevCombineAlgo,
    "dispatch_row_type": DevRowType,
    "combine_row_type": DevRowType,
    "rank_role": DevRankRole,
    "streaming": DevStreaming,
    "streaming_return": DevReturnMode,
}


def _info_of(info: _ep_bindings.DevHandleInfo) -> DevHandleInfo:
    """A :class:`DevHandleInfo` of the bindings' ``DevHandleInfo`` struct."""
    return DevHandleInfo(
        **{
            field.name: _INFO_TYPES.get(field.name, int)(getattr(info, field.name))
            for field in fields(DevHandleInfo)
        }
    )


@binding_dataclass(_ep_bindings.DevWarpGroupConfig)
class WarpGroupConfig:
    """Warps of one CTA that run a device operation, for
    :py:meth:`DevHandle.resolve_warp_group`.

    Mirrors :c:struct:`ncclEpDevWarpGroupConfig_t`. All fields ``0`` ask for
    the operation's unscoped full-CTA default.

    Attributes:
        first_warp: Where the group starts.
        num_warps: How many warps it spans.
        barrier_base: First named barrier it may use.
        threads_per_cta: The CTA it lives in.
        shared_memory_bytes: ``0`` asks the requirement; else your capacity.
        barrier_count: ``0`` asks the requirement; else your capacity.
    """

    first_warp: int = 0
    num_warps: int = 0
    barrier_base: int = 0
    threads_per_cta: int = 0
    shared_memory_bytes: int = 0
    barrier_count: int = 0


class DevHandle:
    """A device handle: the view of a parent :class:`Handle` that kernels call through.

    Created by :py:meth:`Handle.prepare_dev_handle`. The parent owns it:
    it is released with the parent, and must not be used after
    :py:meth:`Handle.destroy`. Kernels take :py:attr:`ptr`, the device
    address of its descriptor.
    """

    def __init__(self, ptr: int, parent: Handle, config: DevHandleConfig) -> None:
        self._ptr = ptr
        self._parent = parent
        self._topk_weights_datatype = config.topk_weights.datatype if config.topk_weights is not None else None

    def _check_valid(self, operation: str) -> None:
        if not self._ptr or not self._parent._ptr:
            raise NcclInvalid(
                f"Cannot {operation}: DevHandle's parent Handle has been destroyed"
            )

    @property
    def ptr(self) -> int:
        """Device address of the ``ncclEpDevHandle_t`` descriptor."""
        self._check_valid("read ptr")
        return self._ptr

    def info(self) -> DevHandleInfo:
        """The resolved configuration (``ncclEpGetDevHandleInfo``). Local, no CUDA work."""
        self._check_valid("query info")
        info = _ep_bindings.DevHandleInfo()
        _ep_bindings.get_dev_handle_info(self._parent.ptr, self._ptr, info.ptr)
        return _info_of(info)

    def resolve_warp_group(
        self, operation: Operation, config: WarpGroupConfig | None = None
    ) -> WarpGroupConfig:
        """Resolve or validate the warp group of one device operation
        (``ncclEpQueryDevGeometry``). Local, no CUDA work.

        ``None`` or a zero config returns the operation's unscoped full-CTA
        default; an explicit geometry is checked, and fields passed as ``0``
        receive the requirement. Raises on a geometry the operation cannot
        run in, leaving ``config`` unchanged.

        Returns:
            A new :class:`WarpGroupConfig` with the resolved values.
        """
        self._check_valid("resolve a warp group")
        values = (
            {}
            if config is None
            else {field.name: getattr(config, field.name) for field in fields(config)}
        )
        resolved = WarpGroupConfig(**values)
        lowpp = resolved._lowpp  # type: ignore[attr-defined]
        _ep_bindings.query_dev_geometry(
            self._parent.ptr, self._ptr, int(operation), lowpp.ptr
        )
        return WarpGroupConfig(
            **{
                field.name: getattr(lowpp, field.name)
                for field in fields(WarpGroupConfig)
            }
        )

    def __repr__(self) -> str:
        if self._ptr and self._parent._ptr:
            return f"<DevHandle ptr={self._ptr:#x}>"
        return "<DevHandle released>"
