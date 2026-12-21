# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The device calls of nccl_ep_device.cuh for CuTe kernels, each linking its handle's bundle."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass._mlir_helpers.op import dsl_user_op

from ._specialization import _validate_ir_compilation_target, warp_group_of, warp_group_suffix
from .artifact_bundle import CuteBundle, resolve_bundle
from .device_handle import DeviceHandle
from .expert_mask import bind_expert_mask
from .pointer import LLVMDevicePtr, pointer_from_address, pointer_to_address
from .recv_view import RecvView
from .status import WHOLE_ROLE


@dataclass(frozen=True)
class HandleOperations:
    """The device calls of one bundle's IR."""

    dev_dispatch: object
    dev_recv: object
    dev_try_recv: object
    dev_wait_recv: object
    dev_return: object
    dev_combine: object
    dev_release_metadata: object
    dev_release_staging: object
    dev_make_expert_mask: object


def _placed(entries, wg):
    """The entry of a call's placement: entries[None] for the whole CTA, else the placement's."""
    group = warp_group_of(wg)
    if group not in entries:
        raise ValueError(f"the CuTe bundle compiles no warp group {group}: build it with warp_groups "
                         f"including it (build_cute_bundle.py --warp-groups F:W:B)")
    return entries[group]


def _entry_insertion_point(ip):
    """The start of the enclosing function's entry block, where an alloca stays static."""
    block = (ip or ir.InsertionPoint.current).block
    operation = block.owner
    while operation.parent is not None and operation.parent.name not in ("builtin.module", "gpu.module"):
        operation = operation.parent
    return ir.InsertionPoint.at_block_begin(operation.regions[0].blocks[0])


_bitcode_roles = {}
_MASK_SYMBOL = "ncclEpIrMakeExpertMask"


@cache
def _bitcode(path: str):
    """One source per bitcode file, which every call linking it shares."""
    _bitcode_roles[path] = "control" if Path(path).name == "control.bc" else "traffic"
    return cute.BitCode(path)


def _link_source(source, name):
    module = ir.InsertionPoint.current.block.owner.operation
    while module.name not in ("builtin.module", "gpu.module"):
        module = module.parent
    if "link-libraries" not in module.attributes:
        return source
    libraries = module.attributes["link-libraries"]
    role = _bitcode_roles[source.path]
    for linked in libraries:
        if linked.value == source.path or _bitcode_roles.get(linked.value) != role:
            continue
        if role == "control":
            if name == _MASK_SYMBOL:
                return _bitcode(linked.value)
            # The shape-free mask has the same ABI in every control bundle. If it
            # was the only EP control call, let this handle select its definition.
            from .ir.build_cute_bundle import CONTROL_SYMBOLS

            handle_symbols = tuple(symbol for symbol in CONTROL_SYMBOLS if symbol != _MASK_SYMBOL)
            if not any(
                ir.StringAttr(op.attributes["sym_name"]).value.startswith(handle_symbols)
                for op in module.regions[0].blocks[0].operations if "sym_name" in op.attributes
            ):
                module.attributes["link-libraries"] = ir.ArrayAttr.get(
                    [library for library in libraries if library != linked])
                return source
        raise ValueError(f"a CuTe module cannot link different NCCL EP {role} bundles: "
                         f"{linked.value} and {source.path}")
    return source


def bind_handle_operations(traffic_bitcode: Path, control_bitcode: Path, *, compiler_target: str,
                           warp_groups=()) -> HandleOperations:
    """Bind the calls of a validated bundle and of its placements."""
    placements = (None,) + tuple(warp_groups)
    traffic = _bitcode(str(traffic_bitcode))
    control = _bitcode(str(control_bitcode))
    ptr = LLVMDevicePtr
    i32 = cutlass.Int32

    def bind(name, params, source, return_type=cutlass.Int32):
        function = cute.ffi(name=name, params_types=params, return_type=return_type, source=source)

        @dsl_user_op
        def invoke(*arguments, loc=None, ip=None):
            _validate_ir_compilation_target(compiler_target)
            linked = _link_source(source, name)
            callee = function
            if linked != source:
                callee = cute.ffi(name=name, params_types=params, return_type=return_type, source=linked)
            converted = tuple(
                pointer_from_address(value, loc=loc, ip=ip) if kind is ptr else kind(value)
                for value, kind in zip(arguments, params, strict=True)
            )
            return return_type(callee(*converted))

        return invoke

    def suffix(group):
        return "" if group is None else warp_group_suffix(group)

    def bind_roles(name, params):
        whole = {group: bind("ncclEpIr" + name + suffix(group), params, traffic) for group in placements}
        shared = {group: bind("ncclEpIr" + name + "Worker" + suffix(group), params + [i32], traffic)
                  for group in placements}

        def call(arguments, worker, wg):
            if worker is WHOLE_ROLE:
                return _placed(whole, wg)(*arguments)
            if worker is None:
                worker = cute.arch.block_idx()[0]
            return _placed(shared, wg)(*arguments, worker)

        return call

    def bind_control(name, params):
        return {group: bind("ncclEpIr" + name + suffix(group), params, control) for group in placements}

    dispatch = bind_roles("Dispatch", [ptr, ptr, ptr])
    recv = bind_roles("Recv", [ptr, ptr])
    return_rows = bind_roles("Return", [ptr, ptr])
    return_expert = bind_roles("ReturnExpert", [ptr, i32])
    return_tile = bind_roles("ReturnTile", [ptr, i32, i32])
    return_slots = {group: bind("ncclEpIrReturnSlots" + suffix(group), [ptr, ptr, i32], traffic)
                    for group in placements}
    combine = bind_roles("Combine", [ptr, ptr])
    try_recv_expert = bind("ncclEpIrTryRecvExpert", [ptr, i32, ptr], control)
    try_recv_tile = bind("ncclEpIrTryRecvTile", [ptr, i32, i32, ptr], control)
    wait_recv_expert = bind("ncclEpIrWaitRecvExpert", [ptr, i32, ptr], control)
    wait_recv_tile = bind("ncclEpIrWaitRecvTile", [ptr, i32, i32, ptr], control)
    i64 = cutlass.Int64
    return_in_base = bind("ncclEpIrReturnInBase", [ptr, i32, i32], control, i64)
    make_expert_mask = bind(_MASK_SYMBOL, [i64, i64, ptr, ptr, i64], control)
    release_metadata = bind_control("ReleaseMetadata", [ptr])
    release_staging = bind_control("ReleaseStaging", [ptr])

    @dsl_user_op
    def dev_dispatch(h, mask, dispatch_in, worker=None, wg=None, *, loc=None, ip=None):
        """Dispatch (h, mask, dispatch_in [, worker] [, wg]); mask None sends to every expert."""
        return dispatch((h, mask, dispatch_in), worker, wg)

    @dsl_user_op
    def dev_recv(h, mask, worker=None, wg=None, *, loc=None, ip=None):
        """Recv (h, mask [, worker] [, wg]); mask is the output local-expert mask, or None."""
        return recv((h, mask), worker, wg)

    def receive(h, source_or_expert, row_chunk_index, by_expert, by_tile, loc, ip):
        """(status, RecvView) of one block or row_chunk_index, read by by_expert or by_tile into a slot at the function entry."""
        view_type = ir.Type.parse("!llvm.struct<(ptr, i64, i32, i32, ptr)>")
        pointer_type = ir.Type.parse("!llvm.ptr")
        # The slot and its count both go to the function's entry, which dominates every call site.
        entry = _entry_insertion_point(ip)
        slot = llvm.alloca(pointer_type, cutlass.Int32(1).ir_value(loc=loc, ip=entry), view_type, alignment=8, loc=loc,
                           ip=entry)
        llvm.store(llvm.mlir_zero(view_type, loc=loc, ip=ip), slot, alignment=8, loc=loc, ip=ip)
        if row_chunk_index is None:
            status = by_expert(h, source_or_expert, slot)
        else:
            status = by_tile(h, source_or_expert, row_chunk_index, slot)
        view = llvm.load(view_type, slot, alignment=8, loc=loc, ip=ip)
        rows = llvm.extractvalue(pointer_type, view, [0], loc=loc, ip=ip)
        row_base = llvm.extractvalue(ir.IntegerType.get_signless(64), view, [1], loc=loc, ip=ip)
        valid_rows = llvm.extractvalue(ir.IntegerType.get_signless(32), view, [2], loc=loc, ip=ip)
        wave_slot = cutlass.Int32(llvm.extractvalue(ir.IntegerType.get_signless(32), view, [3], loc=loc, ip=ip))
        sources = llvm.extractvalue(pointer_type, view, [4], loc=loc, ip=ip)
        return_in = return_in_base(h, wave_slot, status, loc=loc, ip=ip)
        return status, RecvView(pointer_to_address(rows, loc=loc, ip=ip), cutlass.Int64(row_base),
                                cutlass.Int32(valid_rows), wave_slot, pointer_to_address(sources, loc=loc, ip=ip),
                                return_in, hidden=h.hidden, recv_datatype=h.recv_datatype,
                                return_datatype=h.return_datatype)

    @dsl_user_op
    def dev_try_recv(h, *, source_or_expert, row_chunk_index=None, loc=None, ip=None):
        """Per thread: (status, RecvView) of one recv_out block (source_or_expert; rank-major: source rank) or row_chunk_index."""
        return receive(h, source_or_expert, row_chunk_index, try_recv_expert, try_recv_tile, loc, ip)

    @dsl_user_op
    def dev_wait_recv(h, *, source_or_expert, row_chunk_index=None, loc=None, ip=None):
        """Acquire ready rows for this thread, with a wait bounded by the EP timeout."""
        return receive(h, source_or_expert, row_chunk_index, wait_recv_expert, wait_recv_tile, loc, ip)

    @dsl_user_op
    def dev_return(h, return_in=None, worker=None, wg=None, *, source_or_expert=None, row_chunk_index=None, row_indices=None, count=None,
                   loc=None, ip=None):
        """Return (h, return_in), (h, source_or_expert=e) or (h, source_or_expert=e, row_chunk_index=t), each [, worker] [, wg]; or on a
        streaming rank-major handle (h, row_indices=list, count=n [, wg])."""
        if row_indices is not None:
            if count is None or return_in is not None or source_or_expert is not None or row_chunk_index is not None or worker is not None:
                raise TypeError("dev_return takes row_indices= with count= and an optional wg= alone")
            return _placed(return_slots, wg)(h, row_indices, count)
        if source_or_expert is None:
            if row_chunk_index is not None or count is not None:
                raise TypeError("a receive chunk requires source_or_expert; count requires row_indices")
            return return_rows((h, return_in), worker, wg)
        if return_in is not None or count is not None:
            raise TypeError("source_or_expert selects rows from the prepared Return window")
        # Any CTA may return a whole block or row_chunk_index.
        worker = WHOLE_ROLE if worker is None else worker
        if row_chunk_index is None:
            return return_expert((h, source_or_expert), worker, wg)
        return return_tile((h, source_or_expert, row_chunk_index), worker, wg)

    @dsl_user_op
    def dev_combine(h, combine_out, worker=None, wg=None, *, loc=None, ip=None):
        """Combine (h, combine_out [, worker] [, wg])."""
        return combine((h, combine_out), worker, wg)

    @dsl_user_op
    def dev_release_metadata(h, wg=None, *, loc=None, ip=None):
        """Ends a wave, on one CTA after every role of its Combine operation has returned."""
        return _placed(release_metadata, wg)(h)

    @dsl_user_op
    def dev_release_staging(h, wg=None, *, loc=None, ip=None):
        """Ends the use of rows staged across waves."""
        return _placed(release_staging, wg)(h)

    return HandleOperations(
        dev_dispatch=dev_dispatch,
        dev_recv=dev_recv,
        dev_try_recv=dev_try_recv,
        dev_wait_recv=dev_wait_recv,
        dev_return=dev_return,
        dev_combine=dev_combine,
        dev_release_metadata=dev_release_metadata,
        dev_release_staging=dev_release_staging,
        dev_make_expert_mask=bind_expert_mask(make_expert_mask),
    )


@cache
def _bound(bundle: CuteBundle, nvlink_only: bool) -> HandleOperations:
    return bind_handle_operations(bundle.traffic_bitcode(nvlink_only), bundle.control_bitcode,
                                  compiler_target=bundle.compiler_target, warp_groups=bundle.warp_groups)


def _calls(h) -> HandleOperations:
    """The calls of h's bundle, resolved when the first call is traced."""
    if not isinstance(h, DeviceHandle):
        raise TypeError("h must be a DeviceHandle, whose shape selects the bundle the calls link")
    return _bound(resolve_bundle(h), h.nvlink_only)


# The CuTe device calls; each returns its ncclResult_t (Status) as an Int32. ``h`` is a DeviceHandle.
# ``worker`` is one worker's share of the role, by default the CTA index; WHOLE_ROLE runs every share on
# the calling CTA. A block or tile Return takes the whole block or tile by default.
# ``wg`` is the warp group that runs the call, (first_warp, num_warps, barrier_base) or a
# WarpGroupConfig, one of the placements the bundle compiles; None runs it on the whole CTA.


@dsl_user_op
def dev_dispatch(h, mask, dispatch_in, worker=None, wg=None, *, loc=None, ip=None):
    """Dispatch (h, mask, dispatch_in [, worker] [, wg]); mask None sends to every expert."""
    return _calls(h).dev_dispatch(h, mask, dispatch_in, worker, wg, loc=loc, ip=ip)


@dsl_user_op
def dev_recv(h, mask, worker=None, wg=None, *, loc=None, ip=None):
    """Recv (h, mask [, worker] [, wg]); mask is the output local-expert mask, or None."""
    return _calls(h).dev_recv(h, mask, worker, wg, loc=loc, ip=ip)


@dsl_user_op
def dev_try_recv(h, *, source_or_expert, row_chunk_index=None, loc=None, ip=None):
    """Per thread: (status, RecvView) of one recv_out block (source_or_expert; rank-major: source rank) or row_chunk_index."""
    return _calls(h).dev_try_recv(h, source_or_expert=source_or_expert, row_chunk_index=row_chunk_index, loc=loc, ip=ip)


@dsl_user_op
def dev_wait_recv(h, *, source_or_expert, row_chunk_index=None, loc=None, ip=None):
    """Return a status and view. An expired wait returns IN_PROGRESS."""
    return _calls(h).dev_wait_recv(h, source_or_expert=source_or_expert, row_chunk_index=row_chunk_index, loc=loc, ip=ip)


@dsl_user_op
def dev_return(h, return_in=None, worker=None, wg=None, *, source_or_expert=None, row_chunk_index=None, row_indices=None, count=None, loc=None,
               ip=None):
    """Return (h, return_in), (h, source_or_expert=e) or (h, source_or_expert=e, row_chunk_index=t), each [, worker] [, wg]; or on a streaming
    rank-major handle (h, row_indices=list, count=n [, wg])."""
    return _calls(h).dev_return(h, return_in, worker, wg, source_or_expert=source_or_expert, row_chunk_index=row_chunk_index, row_indices=row_indices, count=count, loc=loc,
                                ip=ip)


@dsl_user_op
def dev_combine(h, combine_out, worker=None, wg=None, *, loc=None, ip=None):
    """Combine (h, combine_out [, worker] [, wg])."""
    return _calls(h).dev_combine(h, combine_out, worker, wg, loc=loc, ip=ip)


@dsl_user_op
def dev_release_metadata(h, wg=None, *, loc=None, ip=None):
    """Ends a wave, on one CTA after every role of its Combine operation has returned."""
    return _calls(h).dev_release_metadata(h, wg, loc=loc, ip=ip)


@dsl_user_op
def dev_release_staging(h, wg=None, *, loc=None, ip=None):
    """Ends the use of rows staged across waves."""
    return _calls(h).dev_release_staging(h, wg, loc=loc, ip=ip)


@dsl_user_op
def dev_make_expert_mask(num_experts, expert_ids, mask, *, loc=None, ip=None):
    """Build the mask of expert_ids, sharing the module's control bundle when present."""
    return _bound(resolve_bundle(), False).dev_make_expert_mask(num_experts, expert_ids, mask, loc=loc, ip=ip)
