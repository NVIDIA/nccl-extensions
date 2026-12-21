# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The device handle as a CuTe kernel parameter, passed by value."""

import ctypes
import json
from dataclasses import dataclass, field, fields, replace
from hashlib import blake2b

from ._specialization import (
    check_variant, normalize_recv, normalize_routing_weights, normalize_variants, normalize_warp_groups,
    variants_to_json,
)
from .artifact_bundle import _CAPABILITIES, _check_positive, resolve_bundle

_RECV_OUT_INDEXED = 1  # NCCL_EP_DEV_RECV_OUT_INDEXED
_DISPATCH_QUANT_NONE = 0  # NCCL_EP_DISP_QUANT_NONE


class _HostArgument(ctypes.Structure):
    _fields_ = [("descriptor", ctypes.c_void_p), ("specialization", ctypes.c_int64)]


def _check_host_argument(argument, expected):
    """Guard a CuTe host entry before any of its launches, forwarding its original arguments."""
    from cuda.bindings.driver import CUresult
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import arith, cf, func, llvm

    body = argument.owner.owner.regions[0]
    entry = body.blocks[0]
    guard = ir.Block.create_before(entry, *(arg.type for arg in entry.arguments))
    rejected = ir.Block.create_after(entry)
    with ir.InsertionPoint(guard):
        packed = guard.arguments[argument.arg_number]
        u8 = ir.IntegerType.get_signless(8)
        i64 = ir.IntegerType.get_signless(64)
        key_ptr = llvm.GEPOp(packed.type, packed, [], [_HostArgument.specialization.offset], u8, 0)
        key = llvm.load(i64, key_ptr, alignment=ctypes.alignment(ctypes.c_int64))
        matches = arith.cmpi(arith.CmpIPredicate.eq, key, arith.constant(i64, expected))
        cf.cond_br(matches, list(guard.arguments), [], entry, rejected)
    with ir.InsertionPoint(rejected):
        i32 = ir.IntegerType.get_signless(32)
        func.return_([arith.constant(i32, int(CUresult.CUDA_ERROR_INVALID_VALUE))])
    return llvm.load(argument.type, argument, alignment=ctypes.alignment(ctypes.c_void_p))


@dataclass(frozen=True)
class DeviceHandle:
    """A device handle and the compile-time shape its calls take.

    ``hidden``, ``topk``, ``routing_bits`` (64 for int64_t, 32 for int32_t) and ``nvlink_only`` are
    the C++ calls' Hidden, TopK, TopkIndex and NvlinkOnly; NvlinkOnly suits handles without fabric
    peers. The optional ``variants`` (``DevVariant`` s), ``recv_out_policies``, ``recv_outputs``,
    ``routing_weights`` (each a name or names) and ``warp_groups`` select the bundle to link.
    Unset options use the bundle builder's defaults when compiling (every variant and Recv form,
    FP32 weights, no placements). For a bare address, unset options accept any prebuilt
    bundle. Specify the descriptor's formats and routing weights when selecting a prebuilt
    bundle, including ``routing_weights="bf16"`` for BF16 weights.

    ``value`` is, in a ``@cute.jit`` function, the address of a host copy of the descriptor: as a
    kernel parameter the handle holds the descriptor in the kernel parameter bank
    (``__grid_constant__``), and device calls read it there, as host launches read their arguments.
    Launch the kernel with that copy (``handle_bytes`` bytes) as its parameter. Inside a kernel,
    ``value`` may also be the device address from preparation.

    ``value`` may instead be a prepared device handle (``Handle.prepare_dev_handle``): the handle
    then takes the other fields from its Info, keeps a host copy of its
    descriptor as ``value``, and can be passed to a ``@cute.jit`` function as is. The bundle key
    defaults to the handle's variant. It specializes streaming modes and narrows both traffic modules
    to the named layouts, row types and quantization recipes.
    ``variants`` can name several variants served by one kernel and must include the handle's variant.
    A compiled host launcher requires the same specialization, including receive policy and row
    datatypes, on every invocation. CuTe reports CUDA_ERROR_INVALID_VALUE for a mismatching handle.
    """

    value: object = field(repr=False)
    hidden: int | None = None
    topk: int | None = None
    routing_bits: int | None = None
    nvlink_only: bool | None = None
    recv_out_policies: object = None
    recv_outputs: object = None
    routing_weights: object = None
    warp_groups: object = None
    variants: object = None
    # The NcclDataType of recv_out's and return_in's rows (RecvView); None where the view has no such rows.
    recv_datatype: object = field(default=None, compare=False, repr=False)
    return_datatype: object = field(default=None, compare=False, repr=False)
    _descriptor: object = field(default=None, init=False, repr=False, compare=False)
    _descriptor_size: int | None = field(default=None, init=False, repr=False, compare=False)
    _prepared: object = field(default=None, init=False, repr=False, compare=False)
    _explicit_capabilities: frozenset = field(init=False, repr=False, compare=False)
    _recv_policy: int | None = field(default=None, init=False, repr=False, compare=False)
    _host_argument: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        from nccl.ep import DevHandle

        explicit = frozenset(name for name in _CAPABILITIES if getattr(self, name) is not None)
        object.__setattr__(self, "_explicit_capabilities", explicit)
        prepared = self.value if isinstance(self.value, DevHandle) else None
        if prepared is not None:
            names = [f.name for f in fields(self) if f.init and f.name != "value"]
            options = {name: getattr(self, name) for name in names if getattr(self, name) is not None}
            info = prepared.info()
            object.__setattr__(self, "_recv_policy", int(info.recv_out_policy))
            # A prepared handle compiles its own variant, or runs on one of the variants it is given.
            if self.variants is not None:
                options["variants"] = normalize_variants(self.variants)
                check_variant(info, options["variants"])
            from nccl.core.typing import NcclDataType

            weight_type = "bf16" if prepared._topk_weights_datatype == NcclDataType.BFLOAT16 else "fp32"
            weights = normalize_routing_weights(options.get("routing_weights", weight_type))
            if weight_type not in weights:
                raise ValueError(f"the prepared handle requires {weight_type} routing weights")
            options["routing_weights"] = weights
            filled = self._from_info(0, info, **options)
            for name in names:
                object.__setattr__(self, name, getattr(filled, name))
        if self.nvlink_only is None:
            object.__setattr__(self, "nvlink_only", False)
        _check_positive(hidden=self.hidden, topk=self.topk)
        if self.routing_bits not in (32, 64) or isinstance(self.routing_bits, bool):
            raise ValueError("routing_bits must be 32 or 64")
        if not isinstance(self.nvlink_only, bool):
            raise ValueError("nvlink_only must be a bool")
        canonical = {
            "recv_out_policies": lambda value: normalize_recv("out_policies", value),
            "recv_outputs": lambda value: normalize_recv("outputs", value),
            "routing_weights": normalize_routing_weights,
            "warp_groups": normalize_warp_groups,
            "variants": normalize_variants,
        }
        for name, normalize in canonical.items():
            if getattr(self, name) is not None:
                object.__setattr__(self, name, normalize(getattr(self, name)))
        if prepared is not None:
            descriptor = (ctypes.c_char * self.handle_bytes)()
            _copy_descriptor(ctypes.addressof(descriptor), prepared.ptr, len(descriptor))
            object.__setattr__(self, "_descriptor", descriptor)
            object.__setattr__(self, "_descriptor_size", len(descriptor))
            object.__setattr__(self, "_prepared", prepared)
            object.__setattr__(self, "value", ctypes.addressof(descriptor))
        if isinstance(self.value, int):
            # Keep the packed argument and its pointer alive for every invocation.
            packed = _HostArgument(self.value, self._launch_specialization())
            pointer = ctypes.cast(ctypes.pointer(ctypes.c_void_p(ctypes.addressof(packed))), ctypes.c_void_p)
            object.__setattr__(self, "_host_argument", (packed, pointer))

    @classmethod
    def _from_info(cls, value, info, **options):
        """The handle of a prepared device handle's Info (DevHandle.info()): its shape and routing width,
        NvlinkOnly without fabric peers, and only the Recv forms it can take (Recv's mask_out is the
        caller's). ``options`` sets the other fields or overrides these."""
        options.setdefault("nvlink_only", not info.has_fabric_peers)
        if options["nvlink_only"] and info.has_fabric_peers:
            raise ValueError("nvlink_only needs a handle without fabric peers")
        indexed = int(info.recv_out_policy) == _RECV_OUT_INDEXED
        policy = "indexed" if indexed else "contiguous"
        policies = normalize_recv("out_policies", options.get("recv_out_policies", policy))
        if policies != "all" and policy not in policies:
            raise ValueError(f"the prepared handle requires {policy} receive output")
        options["recv_out_policies"] = policies
        tiled = info.recv_tile_tokens != 0
        default_outputs = ("mask_out", "tiles") if tiled else "mask_out"
        outputs = normalize_recv("outputs", options.get("recv_outputs", default_outputs))
        if tiled and outputs != "all" and "tiles" not in outputs:
            raise ValueError("the prepared handle requires tiled receive output")
        options["recv_outputs"] = outputs
        # recv_out holds dispatch_in's rows unquantized and copied.
        plain = int(info.dispatch_quant) == _DISPATCH_QUANT_NONE and not indexed
        datatypes = {
            "recv_datatype": info.dispatch_in_datatype if plain else None,
            "return_datatype": info.return_in_datatype,
        }
        for name, expected in datatypes.items():
            if options.get(name, expected) != expected:
                raise ValueError(f"the prepared handle requires {name}={expected!r}")
            options[name] = expected
        # Exactly the handle's variant, unless the options name the several a kernel serves.
        options.setdefault("variants", (info,))
        shape = dict(hidden=info.hidden, topk=info.topk, routing_bits=8 * info.routing_index_bytes)
        for name, expected in shape.items():
            if options.setdefault(name, expected) != expected:
                raise ValueError(f"the prepared handle requires {name}={expected}")
        return cls(value, **options)

    @property
    def key(self) -> tuple:
        """What the IR compiles for this handle, None where it is not set."""
        return (self.hidden, self.topk, self.routing_bits, self.recv_out_policies, self.recv_outputs,
                self.routing_weights, self.warp_groups, self.variants)

    @property
    def handle_bytes(self) -> int:
        """The descriptor's size, sizeof(ncclEpDevHandle_t) of the bundle's install."""
        if self._descriptor_size is not None:
            return self._descriptor_size
        return resolve_bundle(self, for_descriptor=True).handle_bytes

    def _launch_specialization(self):
        key = (*self.key[:-1], None if self.variants is None else variants_to_json(self.variants),
               sorted(self._explicit_capabilities), self.nvlink_only, self._recv_policy,
               self.recv_datatype, self.return_datatype, self._descriptor_size)
        return int.from_bytes(blake2b(json.dumps(key, default=int).encode(), digest_size=8).digest(),
                              "little", signed=True)

    def __c_pointers__(self):
        # The CuTe host entry unwraps this argument before passing the descriptor by value.
        if self._prepared is not None:
            self._prepared.ptr  # Validate the parent before a host launch.
        if self._host_argument is None:
            raise TypeError("a CuTe host launch requires a prepared handle or a host descriptor address")
        return [self._host_argument[1]]

    def __get_mlir_types__(self):
        from cutlass._mlir import ir

        return [ir.Type.parse("!llvm.ptr")]

    def __extract_mlir_values__(self):
        from .pointer import pointer_from_address

        return [pointer_from_address(self.value)]

    def __new_from_mlir_values__(self, values):
        from cutlass._mlir import ir

        value = values[0]
        if self._host_argument is not None and isinstance(value, ir.BlockArgument):
            function = value.owner.owner.operation
            if function.name == "func.func" and function.parent.name == "builtin.module":
                value = _check_host_argument(value, self._host_argument[0].specialization)
        traced = replace(self, value=value)
        object.__setattr__(traced, "_explicit_capabilities", self._explicit_capabilities)
        object.__setattr__(traced, "_recv_policy", self._recv_policy)
        object.__setattr__(traced, "_descriptor_size", self._descriptor_size)
        return traced

    def __extract_mlir_attributes__(self):
        from cutlass._mlir import ir

        # The descriptor's size, 8-byte aligned like its C struct.
        size = resolve_bundle(self).handle_bytes
        if self._descriptor_size is not None and self._descriptor_size != size:
            raise ValueError("the CuTe bundle's device descriptor size does not match the host copy")
        descriptor = ir.Type.parse(f"!llvm.struct<(array<{size // 8} x i64>)>")
        return [ir.DictAttr.get({
            "cute_nvgpu.grid_constant": ir.UnitAttr.get(),
            "llvm.byval": ir.TypeAttr.get(descriptor),
        })]


def _copy_descriptor(host, device, size):
    """Copy a prepared descriptor to host memory once preparation's stream work is done."""
    from cuda.bindings import runtime as cudart

    # Native preparation completes the descriptor copy before publishing the handle.
    (error,) = cudart.cudaMemcpy(host, device, size, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"copying the device handle's descriptor failed: {error}")
