# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Per-step EP handle (:class:`Handle`) and the Pythonic dataclasses
that mirror the named-struct ABI used by NCCL EP's dispatch/combine
entry points: :class:`HandleConfig`, :class:`HandleState`,
:class:`DispatchConfig`, :class:`CombineConfig`, :class:`LayoutInfo`,
:class:`DispatchInputs`, :class:`DispatchOutputs`, :class:`CombineInputs`,
:class:`CombineOutputs`, :class:`Signal`.
"""

from __future__ import annotations

import operator
from dataclasses import field
from sys import maxsize
from typing import TYPE_CHECKING

from nccl.core.cuda import get_stream_ptr
from nccl.core.typing import NcclDataType, NcclInvalid, NcclStreamSpec


from nccl._extensions._binding_helpers import binding_dataclass
from nccl._extensions.bindings import nccl_ep as _ep_bindings
from nccl.ep.dev_handle import DevHandle, DevHandleConfig
from nccl.ep.enums import (
    CombineQuantizationRecipe,
    DispatchQuantizationRecipe,
    ExpertIdKind,
    PassDir,
)

if TYPE_CHECKING:
    from nccl.ep.tensor import Tensor


__all__ = [
    "CombineConfig",
    "CombineInputs",
    "CombineOutputs",
    "DispatchConfig",
    "DispatchInputs",
    "DispatchOutputs",
    "Handle",
    "HandleConfig",
    "HandleState",
    "LayoutInfo",
    "Signal",
    "SIGNAL_TILE_FULL",
]


@binding_dataclass(_ep_bindings.HandleConfig)
class HandleConfig:
    """Pythonic configuration for :py:meth:`Group.create_handle`.

    Mirrors :c:struct:`ncclEpHandleConfig_t`. All fields default to 0;
    constructing :py:class:`HandleConfig` without arguments is
    equivalent to passing ``NULL`` for the C ``config`` argument.

    Attributes:
        dispatch_output_per_expert_alignment: HT expert-major only.
            Per-expert zone alignment in tokens (must be a power of 2;
            0/1 = no padding).
        dispatch_output_compact: LL rank-major only. Non-zero selects the
            compact rank-major output: the flat shapes with the blocks of
            the source ranks in ascending source-rank order. Must be the
            same on all ranks.

    See Also:
        NCCL EP ``ncclEpHandleConfig_t``:
        ``nccl_ep/include/nccl_ep.h``
    """

    dispatch_output_per_expert_alignment: int = 0
    dispatch_output_compact: int = 0


@binding_dataclass(_ep_bindings.HandleState)
class HandleState:
    """Host metadata for importing a prepared HT handle buffer.

    Mirrors :c:struct:`ncclEpHandleState_t`. The values must describe the
    routing state used to prepare ``handle_mem`` with :meth:`Handle.update`.

    Attributes:
        num_tokens: Number of token rows in the prepared top-k tensor.
        num_topk: Number of experts selected per token.
        topk_idx_datatype: Top-k index dtype; ``ncclInt32`` or ``ncclInt64``.
    """

    num_tokens: int
    num_topk: int
    topk_idx_datatype: NcclDataType


@binding_dataclass(_ep_bindings.DispatchConfig)
class DispatchConfig:
    """Pythonic configuration for :py:meth:`Handle.dispatch`.

    Mirrors :c:struct:`ncclEpDispatchConfig_t`. All fields default to 0;
    constructing :py:class:`DispatchConfig` without arguments is
    equivalent to passing ``NULL`` for the C ``config`` argument.

    Attributes:
        send_only: If non-zero, only initiate transfers and require a
            subsequent :py:meth:`Handle.complete` call. LL mode only.
        round_scales: If non-zero, round the scaling-factor tensor up to
            a power of 2.
        pass_direction: Forward (default) or backward pass; HT-only.
            ``FWD`` requires ``inputs.topk_weights``; ``BWD`` forbids it
            and also forbids ``outputs.topk_weights`` / ``outputs.topk_idx``.
        quantization_recipe: Selects the quantized dispatch pipeline and
            the scale tensors it requires; see
            :py:class:`DispatchQuantizationRecipe`. Default ``NONE``.
    """

    send_only: int = 0
    round_scales: int = 0
    pass_direction: PassDir = PassDir.FWD
    # Spelled out here for readability; the C field is `quant_recipe`.
    quantization_recipe: DispatchQuantizationRecipe = field(
        default=DispatchQuantizationRecipe.NONE,
        metadata={"lowpp": "quant_recipe"},
    )


@binding_dataclass(_ep_bindings.CombineConfig)
class CombineConfig:
    """Pythonic configuration for :py:meth:`Handle.combine`.

    Mirrors :c:struct:`ncclEpCombineConfig_t`.

    Attributes:
        send_only: If non-zero, only initiate transfers and require a
            subsequent :py:meth:`Handle.complete` call. LL mode only.
        pass_direction: Forward (default) or backward pass; HT-only.
            ``FWD`` forbids ``inputs.topk_weights``; ``BWD`` requires
            both ``inputs.topk_weights`` and ``outputs.topk_weights``.
        quantization_recipe: Selects the quantized combine pipeline; see
            :py:class:`CombineQuantizationRecipe`. Default ``NONE``.
            ``NVFP4`` is LL-only, experimental, and requires
            :py:attr:`CombineInputs.scales`; ``MXFP8`` is HT-only and
            generates its scales internally.
    """

    send_only: int = 0
    pass_direction: PassDir = PassDir.FWD
    # Spelled out here for readability; the C field is `quant_recipe`.
    quantization_recipe: CombineQuantizationRecipe = field(
        default=CombineQuantizationRecipe.NONE,
        metadata={"lowpp": "quant_recipe"},
    )


@binding_dataclass(_ep_bindings.LayoutInfo)
class LayoutInfo:
    """Named local tensors carried alongside dispatch / create_handle.

    Mirrors :c:struct:`ncclEpLayoutInfo_t`. All fields are optional;
    omitting (or leaving ``None``) is the C-side ``NULL`` sentinel and
    is interpreted per the conventions documented in ``nccl_ep.h``.

    Attributes:
        expert_counters: 1D ``[num_local_experts]`` int32 (or int64 in
            HT expert-major).

            * HT (handle time): per-expert received counts — unpadded
              under flat, padded under expert-major (their sum is then
              the output slot count).
            * LL expert-major (dispatch time): per-expert received
              token counts written by NCCL EP.
        src_rank_counters: 1D ``[num_ranks]`` int32. LL rank-major and flat
            (dispatch time): per-source-rank token counts. With AFD, only
            ``[0, num_attn_ranks)`` is written; the remaining entries are
            unspecified.
        expert_offsets: 1D ``[num_local_experts]`` or ``[num_local_experts + 1]``
            int32 or int64. HT expert-major only: prefix sum of padded
            per-expert counts. With the extra entry, it holds the end of
            the retained padded rows, clamped to capacity under
            ``OVERFLOW_DROP``.
        recv_total_counter: 1D ``[1]`` int32 or int64. HT (handle time)
            scalar total received-token count — unpadded under flat, the
            padded slot total under expert-major. Copy it device-to-host
            and synchronize to size dispatch outputs in eager mode.
            LL flat (dispatch time): the number of live rows.
        src_rank_offsets: 1D ``[num_ranks]`` int32. LL flat only (dispatch
            time): first row of each source rank's block; the block
            sizes are in ``src_rank_counters``.
        recv_topk_idx_kind: Numbering of the values written to
            ``recv_topk_idx``; see :py:class:`ExpertIdKind`. ``AUTO``
            (default) resolves to ``LOCAL`` today, but that is not a
            stable contract. Ignored by the expert-major layouts, which
            do not populate ``recv_topk_idx``.
    """

    expert_counters: Tensor | None = None
    src_rank_counters: Tensor | None = None
    expert_offsets: Tensor | None = None
    recv_total_counter: Tensor | None = None
    src_rank_offsets: Tensor | None = None
    recv_topk_idx_kind: ExpertIdKind = ExpertIdKind.AUTO


@binding_dataclass(_ep_bindings.DispatchInputs)
class DispatchInputs:
    """Input tensor bundle for :py:meth:`Handle.dispatch`.

    Mirrors :c:struct:`ncclEpDispatchInputs_t`. ``tokens`` is required;
    other fields are optional (``None`` → C-side ``NULL``).

    Attributes:
        tokens: 2D ``[num_tokens, hidden]``. Token payload.
        topk_weights: 2D ``[num_tokens, top_k]``. LL rank-major accepts
            float32 or bfloat16 routing weights, with matching receive dtype.
            HT forward requires float32. AFD expert ranks omit this field.
        scales: 2D ``[num_tokens, scale_elems_per_token]`` per-token
            scaling factors. Required by
            :py:attr:`DispatchQuantizationRecipe.FWD`, which forwards the
            bytes unconverted; must be absent for
            :py:attr:`~DispatchQuantizationRecipe.NONE` and
            :py:attr:`~DispatchQuantizationRecipe.DS_FP8E3M4`.
    """

    tokens: Tensor | None = None
    topk_weights: Tensor | None = None
    scales: Tensor | None = None


# Mirrors NCCL_EP_SIGNAL_TILE_FULL: a tile spans the whole dimension.
SIGNAL_TILE_FULL = 0


@binding_dataclass(_ep_bindings.Signal)
class Signal:
    """Readiness flags of an HT expert-major pull-push dispatch or combine.

    Mirrors :c:struct:`ncclEpSignal_t`. Set as
    :py:attr:`DispatchOutputs.dispatch_signal` or
    :py:attr:`CombineInputs.combine_signal`; see "Dispatch tile
    completion" and "Combine readiness signaling" in
    ``nccl_ep/docs/documentation/api_reference.md``.

    Attributes:
        tile_rows: Rows per tile. Dispatch: a power of two up to 32768
            that divides the handle's per-expert alignment. Combine:
            :py:data:`SIGNAL_TILE_FULL` (0, every row).
        tile_cols: Hidden elements per tile. Combine: a positive
            multiple of the push tile, or a divisor of it in whole 512
            bytes. Dispatch:
            :py:data:`SIGNAL_TILE_FULL` (0, every column).
        signal: 1D int32 flags, reset to -1 before the op; flag ``i`` is
            set to ``i`` once tile ``i`` is ready.
    """

    tile_rows: int = 0
    tile_cols: int = 0
    signal: Tensor | None = None


@binding_dataclass(_ep_bindings.DispatchOutputs)
class DispatchOutputs:
    """Output tensor bundle for :py:meth:`Handle.dispatch`.

    Mirrors :c:struct:`ncclEpDispatchOutputs_t`. ``tokens`` is required
    except on AFD attention ranks, which omit every receive field; other
    fields are optional (``None`` → C-side ``NULL``).

    See ``nccl_ep/include/nccl_ep.h`` for the shape conventions
    of each field across LL/HT and the supported layouts.

    Attributes:
        tokens: Received tokens.
        topk_weights: Received top-k weights. LL rank-major uses the input
            dtype (float32 or bfloat16); HT uses float32.
        scales: Received per-token scaling factors. Required by
            :py:attr:`DispatchQuantizationRecipe.FWD` (forwarded
            unchanged from the input) and by
            :py:attr:`~DispatchQuantizationRecipe.DS_FP8E3M4` (FP32, one
            per 128 token elements); must be absent for
            :py:attr:`~DispatchQuantizationRecipe.NONE`.
        topk_idx: LL rank-major or HT: received top-k expert indices.
        dispatch_signal: Optional per-tile completion flags; see
            :py:class:`Signal`. ``None`` keeps the unsignaled path.
    """

    tokens: Tensor | None = None
    topk_weights: Tensor | None = None
    scales: Tensor | None = None
    topk_idx: Tensor | None = None
    dispatch_signal: Signal | None = None


@binding_dataclass(_ep_bindings.CombineInputs)
class CombineInputs:
    """Input tensor bundle for :py:meth:`Handle.combine`.

    Mirrors :c:struct:`ncclEpCombineInputs_t`. ``tokens`` is required except
    on AFD attention ranks, which send no expert outputs; other fields are
    optional.

    Attributes:
        tokens: Post-expert activation tensor (shape depends on
            algorithm/layout — see ``nccl_ep.h``).
        topk_weights: 2D ``[num_recv_tokens, top_k]`` float32. HT
            backward combine only.
        scales: Experimental NVFP4 combine only: FP32 per-expert-token
            global quantization scales. For each valid token row, pass
            ``2688 / amax(abs(tokens[row, :]))``, or 0 when ``amax`` is
            0. Must be ``None`` for ``NONE`` and ``MXFP8``.
        combine_signal: Optional per-chunk readiness flags of ``tokens``;
            see :py:class:`Signal`. ``None`` keeps the unsignaled path.
    """

    tokens: Tensor | None = None
    topk_weights: Tensor | None = None
    scales: Tensor | None = None
    combine_signal: Signal | None = None


@binding_dataclass(_ep_bindings.CombineOutputs)
class CombineOutputs:
    """Output tensor bundle for :py:meth:`Handle.combine`.

    Mirrors :c:struct:`ncclEpCombineOutputs_t`. ``tokens`` is required;
    other fields are optional.

    Attributes:
        tokens: 2D ``[num_tokens, hidden]`` combined output, restored to
            original token order.
        topk_weights: 2D ``[num_tokens, top_k]``.

            * LL expert-major: float32 or bfloat16 routing weights, applied
              on the receive side with float32 accumulation.
            * HT backward: float32 combined routing weights output.
    """

    tokens: Tensor | None = None
    topk_weights: Tensor | None = None


class Handle:
    """Per-step routing handle for dispatch/combine.

    Construct via :py:meth:`Group.create_handle`, :py:meth:`Group.init_handle`,
    or :py:meth:`Group.import_handle`; release with :meth:`destroy`.
    """

    def __init__(self, ptr: int, *, handle_mem: Tensor | None = None) -> None:
        self._ptr = ptr
        # Imported and caller-allocated handles borrow this descriptor and its
        # backing buffer. Anchor both until ncclEpHandleDestroy completes.
        self._handle_mem = handle_mem
        self._topk_idx: Tensor | None = None
        self._device_bindings: list[tuple[DevHandleConfig, Tensor | None]] = []

    def _check_valid(self, operation: str) -> None:
        if not self._ptr:
            raise NcclInvalid(
                f"Cannot {operation}: Handle is not initialized or has been destroyed"
            )

    @property
    def ptr(self) -> int:
        """Raw ``ncclEpHandle_t`` address."""
        self._check_valid("read ptr")
        return self._ptr

    def update(
        self,
        topk_idx: Tensor,
        *,
        max_num_tokens: int | None = None,
        layout_info: LayoutInfo | None = None,
        stream: NcclStreamSpec,
    ) -> None:
        """Bind routing with an optional row bound for the next dispatch.

        Finish the previous round, including any required completion calls,
        before updating the handle.

        Args:
            topk_idx: Packed ``[rows, top_k]`` indices tensor. A view can reuse
                the same device allocation as a previous update. Keep the device
                buffer alive while the handle uses it.
            max_num_tokens: Pass the same positive bound on every rank for
                the collective step. Validation is local. The bound must cover
                the local routing rows and fit within the group capacity.
                Omitting the argument or passing zero uses the group capacity.
                The routing shape determines the local input count.
                In LL, the resolved bound sets the packed slot pitch of the
                dispatch outputs and corresponding combine inputs.
            stream: CUDA stream for the update, including HT routing metadata work.
            layout_info: Optional :class:`LayoutInfo`. HT: supply
                ``recv_total_counter`` to learn the actual recv count —
                required to size dispatch outputs in eager mode
                (``max_recv_tokens_per_rank=0``); expert-major
                additionally reports ``expert_counters`` and
                ``expert_offsets``. LL mode: must be ``None``.

        See Also:
            :meth:`dispatch`.
        """
        self._check_valid("update")
        topk_ptr = topk_idx.ptr
        layout_ptr = layout_info._lowpp.ptr if layout_info is not None else 0  # type: ignore[attr-defined]
        stream_ptr = get_stream_ptr(stream)
        if max_num_tokens is None:
            _ep_bindings.update_handle(self._ptr, topk_ptr, layout_ptr, stream_ptr)
        else:
            config = _ep_bindings.HandleUpdateConfig()
            config.max_num_tokens = operator.index(max_num_tokens)
            _ep_bindings.update_handle_ex(self._ptr, topk_ptr, layout_ptr, config.ptr, stream_ptr)
        self._topk_idx = topk_idx

    def dispatch(
        self,
        inputs: DispatchInputs,
        outputs: DispatchOutputs,
        *,
        layout_info: LayoutInfo | None = None,
        config: DispatchConfig | None = None,
        stream: NcclStreamSpec,
    ) -> None:
        """Dispatch tokens to the experts indicated by this handle's top-k routing.

        Routing is fully encoded in the handle (set at
        :meth:`create` / :meth:`update` time via ``topk_idx``), so no
        ``topk_idx`` argument is taken here.

        Args:
            inputs: Input tensor bundle (:class:`DispatchInputs`).
                ``inputs.tokens`` is required. With AFD, ``topk_weights`` is
                required only on attention ranks.
            outputs: Pre-allocated output tensor bundle
                (:class:`DispatchOutputs`). ``outputs.tokens`` is
                required except on AFD attention ranks, which omit all dispatch
                receive tensors; per-layout shape rules in ``nccl_ep.h``.
            stream: CUDA stream for the launch.
            layout_info: Optional :class:`LayoutInfo`. LL expert-major
                writes ``expert_counters``; LL rank-major writes
                ``src_rank_counters``.
            config: Optional :class:`DispatchConfig`. ``None`` forwards
                NULL.

        See Also:
            :meth:`combine`, :meth:`complete`.
        """
        self._check_valid("dispatch")
        _ep_bindings.dispatch(
            self._ptr,
            inputs._lowpp.ptr,  # type: ignore[attr-defined]
            outputs._lowpp.ptr,  # type: ignore[attr-defined]
            layout_info._lowpp.ptr if layout_info is not None else 0,  # type: ignore[attr-defined]
            config._lowpp.ptr if config is not None else 0,  # type: ignore[attr-defined]
            get_stream_ptr(stream),
        )

    def af_dispatch(
        self,
        inputs: DispatchInputs,
        outputs: DispatchOutputs,
        *,
        layout_info: LayoutInfo | None = None,
        config: DispatchConfig | None = None,
        stream: NcclStreamSpec,
    ) -> None:
        """Dispatch from an AFD attention rank to the expert ranks.

        This is the attention-rank role-checked form of :meth:`dispatch`.
        Every rank in the AFD group must participate in the collective at the
        same point: attention ranks call this method while expert ranks call
        :meth:`af_recv`. The group must use low-latency rank-major mode with
        ``num_attn_ranks > 0``.

        Attention ranks provide token payloads and routing weights but omit
        the expert-side receive tensors in ``outputs``.

        Args:
            inputs: Attention-side dispatch inputs.
            outputs: Dispatch outputs with receive fields left ``None``.
            stream: CUDA stream for the launch.
            layout_info: Optional layout metadata; A-ranks do not receive
                source-rank counters.
            config: Optional dispatch configuration; ``None`` uses defaults.

        See Also:
            :meth:`af_recv`, :meth:`af_combine`.
        """
        self._check_valid("AFD dispatch")
        _ep_bindings.af_dispatch(
            self._ptr,
            inputs._lowpp.ptr,  # type: ignore[attr-defined]
            outputs._lowpp.ptr,  # type: ignore[attr-defined]
            layout_info._lowpp.ptr if layout_info is not None else 0,  # type: ignore[attr-defined]
            config._lowpp.ptr if config is not None else 0,  # type: ignore[attr-defined]
            get_stream_ptr(stream),
        )

    def af_recv(
        self,
        inputs: DispatchInputs,
        outputs: DispatchOutputs,
        *,
        layout_info: LayoutInfo | None = None,
        config: DispatchConfig | None = None,
        stream: NcclStreamSpec,
    ) -> None:
        """Receive dispatched tokens on an AFD expert rank.

        This is the expert-rank role-checked form of :meth:`dispatch` and is
        the collective counterpart to :meth:`af_dispatch`. Expert ranks pass
        a zero-row token descriptor, omit ``inputs.topk_weights``, and provide
        the full rank-major receive tensors in ``outputs``.

        Args:
            inputs: Expert-side dispatch inputs.
            outputs: Preallocated rank-major receive tensors.
            stream: CUDA stream for the launch.
            layout_info: Optional metadata containing ``src_rank_counters``.
            config: Optional dispatch configuration; ``None`` uses defaults.

        See Also:
            :meth:`af_dispatch`, :meth:`af_return`.
        """
        self._check_valid("AFD receive")
        _ep_bindings.af_recv(
            self._ptr,
            inputs._lowpp.ptr,  # type: ignore[attr-defined]
            outputs._lowpp.ptr,  # type: ignore[attr-defined]
            layout_info._lowpp.ptr if layout_info is not None else 0,  # type: ignore[attr-defined]
            config._lowpp.ptr if config is not None else 0,  # type: ignore[attr-defined]
            get_stream_ptr(stream),
        )

    def combine(
        self,
        inputs: CombineInputs,
        outputs: CombineOutputs,
        *,
        config: CombineConfig | None = None,
        stream: NcclStreamSpec,
    ) -> None:
        """Gather expert outputs back to each token's home rank.

        Must reuse the same :class:`Handle` from the matching
        :meth:`dispatch`.

        Args:
            inputs: Input tensor bundle (:class:`CombineInputs`).
                ``inputs.tokens`` is required; per-layout shape rules in
                ``nccl_ep.h``. AFD attention ranks omit it because they send no
                expert outputs.
            outputs: Pre-allocated output tensor bundle
                (:class:`CombineOutputs`). ``outputs.tokens`` is
                required (shape ``[num_tokens, hidden]``).
            stream: CUDA stream for the launch.
            config: Optional :class:`CombineConfig`. ``None`` forwards
                NULL.

        See Also:
            :meth:`dispatch`, :meth:`complete`.
        """
        self._check_valid("combine")
        _ep_bindings.combine(
            self._ptr,
            inputs._lowpp.ptr,  # type: ignore[attr-defined]
            outputs._lowpp.ptr,  # type: ignore[attr-defined]
            config._lowpp.ptr if config is not None else 0,  # type: ignore[attr-defined]
            get_stream_ptr(stream),
        )

    def af_combine(
        self,
        inputs: CombineInputs,
        outputs: CombineOutputs,
        *,
        config: CombineConfig | None = None,
        stream: NcclStreamSpec,
    ) -> None:
        """Receive combined results on an AFD attention rank.

        This is the attention-rank role-checked form of :meth:`combine` and
        is the collective counterpart to :meth:`af_return`. Attention ranks
        omit ``inputs.tokens`` and provide the token-order output tensor.

        Args:
            inputs: Combine inputs with ``tokens`` left ``None``.
            outputs: Preallocated attention-side combined output.
            stream: CUDA stream for the launch.
            config: Optional combine configuration; ``None`` uses defaults.

        See Also:
            :meth:`af_return`, :meth:`af_dispatch`.
        """
        self._check_valid("AFD combine")
        _ep_bindings.af_combine(
            self._ptr,
            inputs._lowpp.ptr,  # type: ignore[attr-defined]
            outputs._lowpp.ptr,  # type: ignore[attr-defined]
            config._lowpp.ptr if config is not None else 0,  # type: ignore[attr-defined]
            get_stream_ptr(stream),
        )

    def af_return(
        self,
        inputs: CombineInputs,
        outputs: CombineOutputs,
        *,
        config: CombineConfig | None = None,
        stream: NcclStreamSpec,
    ) -> None:
        """Return expert outputs from an AFD expert rank.

        This is the expert-rank role-checked form of :meth:`combine` and is
        the collective counterpart to :meth:`af_combine`. Expert ranks supply
        the post-expert rank-major tensor in ``inputs.tokens``; their output
        descriptor has zero token rows.

        Args:
            inputs: Post-expert rank-major activations.
            outputs: Zero-row expert-side combine output descriptor.
            stream: CUDA stream for the launch.
            config: Optional combine configuration; ``None`` uses defaults.

        See Also:
            :meth:`af_combine`, :meth:`af_recv`.
        """
        self._check_valid("AFD return")
        _ep_bindings.af_return(
            self._ptr,
            inputs._lowpp.ptr,  # type: ignore[attr-defined]
            outputs._lowpp.ptr,  # type: ignore[attr-defined]
            config._lowpp.ptr if config is not None else 0,  # type: ignore[attr-defined]
            get_stream_ptr(stream),
        )

    def complete(
        self,
        *,
        config: int = 0,
        stream: NcclStreamSpec,
    ) -> None:
        """Complete a staged dispatch/combine (LL mode with ``send_only=True``).

        Args:
            config: Reserved for future options; must be 0 per current
                ``nccl_ep.h``. Exposed for forward-compatibility so a
                future library can accept a non-zero handle without a
                facade rebuild.
            stream: CUDA stream for the launch.

        See Also:
            :meth:`dispatch`, :meth:`combine`.
        """
        self._check_valid("complete")
        _ep_bindings.complete(self._ptr, config, get_stream_ptr(stream))

    def prepare_dev_handle(
        self, config: DevHandleConfig, stream: NcclStreamSpec
    ) -> DevHandle:
        """Collectively prepare an LL device handle outside CUDA graph capture.

        Use separate groups for Host and Device execution. Prepare before
        graph capture. AUTO can grow the LL window until the first device
        descriptor is live. Size rdma_buffer_size for all live descriptors.
        Call on every rank in collective order and serialize with group
        mutations. Retire all waves and finish device use before destroying
        this parent. Preparation binds the current routing buffer, token count
        and index type. A later parent update cannot redirect this binding.
        You may rewrite indices and weights in place between exchanges.
        Keep them unchanged from Dispatch through the last Combine worker of
        every wave that uses them. Keep registered windows and any storage
        passed by raw address valid until parent destruction.
        """
        self._check_valid("prepare a device handle")
        try:
            native = config._to_lowpp()
            stream_ptr = int(get_stream_ptr(stream))
            if not -maxsize - 1 <= stream_ptr <= maxsize:
                raise OverflowError("CUDA stream pointer is outside the native intptr_t range")
            # A prepared descriptor outlives both parent updates and its Python wrapper.
            self._device_bindings.append((config, self._topk_idx))
        except Exception as local_error:
            # Join the native preparation vote with an invalid config so peers can return too.
            try:
                _ep_bindings.prepare_dev_handle(self._ptr, 0, 0)
            except Exception as collective_error:
                raise local_error from collective_error
            raise
        try:
            ptr = _ep_bindings.prepare_dev_handle(self._ptr, native.ptr, stream_ptr)
        except Exception:
            self._device_bindings.pop()
            raise
        return DevHandle(ptr, self, config)

    def destroy(self) -> None:
        """Release the handle. Subsequent operations on this object are invalid."""
        if self._ptr:
            _ep_bindings.handle_destroy(self._ptr)
            self._ptr = 0
            self._handle_mem = None
            self._topk_idx = None
            self._device_bindings.clear()

    def __repr__(self) -> str:
        if self._ptr:
            return f"<Handle ptr={self._ptr:#x}>"
        return "<Handle destroyed>"
