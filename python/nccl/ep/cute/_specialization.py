# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a CuTe bundle is built for: its device variants, Recv forms and placements, and its compiler target."""

import json
import re
from dataclasses import fields as dataclass_fields
from enum import IntEnum

from nccl.ep.enums import DevRowType

from .variant import DevVariant

# Every form of a kind, the default of nccl_ep_device.cuh.
ALL_FORMATS = "all"
# Recv forms of device_handle.cuh (NCCL_EP_DEV_RECV_<KIND>_<FORM>); "none" only for the optional outputs.
RECV_FORMS = {
    "out_policies": ("contiguous", "indexed"),
    "outputs": ("mask_out", "tiles"),
}
# Routing-weight types in a bundle key. FP32 alone is the default.
ROUTING_WEIGHTS = ("fp32", "bf16")
DEFAULT_ROUTING_WEIGHTS = ("fp32",)
_TARGET = re.compile(r"sm_([1-9][0-9]*)([0-9])([af]?)")


# Fields that identify the plans a bundle can serve.
VARIANT_FIELDS = (
    "layout",
    "dispatch_algo",
    "combine_algo",
    "dispatch_quant",
    "combine_quant",
    "dispatch_row_type",
    "combine_row_type",
    "rank_role",
    "streaming",
    "dispatch_zero_copy",
    "dispatch_one_word",
    "dispatch_lamport_header",
    "dispatch_records_dst",
)


def variant_of(value) -> DevVariant:
    """A variant as a DevVariant: a DevVariant, or a prepared handle's Info (its variant fields)."""
    if isinstance(value, (str, bytes, tuple, list, dict)):
        raise ValueError(f"a variant is a DevVariant or a device handle's Info, not {type(value).__name__}: {value!r}")
    missing = [name for name in VARIANT_FIELDS if not hasattr(value, name)]
    if missing:
        raise ValueError(f"a variant has the fields {', '.join(name for name in VARIANT_FIELDS)}; "
                         f"{value!r} lacks {', '.join(missing)}")
    return _variant_from_fields({name: getattr(value, name) for name in VARIANT_FIELDS})


def _variant_from_fields(values) -> DevVariant:
    """The DevVariant of field values by name, each checked against its field's type."""
    types = {item.name: item.type for item in dataclass_fields(DevVariant)}
    unknown = sorted(set(values) - set(types))
    if unknown:
        raise ValueError(f"a variant has no field {', '.join(unknown)}")
    typed = {}
    for name, item in values.items():
        if isinstance(item, bool) and types[name] is not bool or not isinstance(item, int):
            raise ValueError(f"variant field {name} takes an integer: {item!r}")
        if types[name] is bool and item not in (0, 1):
            raise ValueError(f"variant field {name} takes 0 or 1: {item!r}")
        try:
            typed[name] = types[name](item)
        except ValueError:
            raise ValueError(f"variant field {name} has no value {item!r}") from None
    try:
        return DevVariant(**typed)
    except TypeError as error:
        raise ValueError(f"a variant names its fields {', '.join(types)}: {error}") from None


def _variant_key(variant: DevVariant) -> tuple[int, ...]:
    """A variant's field values in VARIANT_FIELDS order, for ordering and narrowing only."""
    return tuple(int(getattr(variant, name)) for name in VARIANT_FIELDS)


def normalize_variants(value) -> tuple[DevVariant, ...]:
    """The variants a bundle compiles, sorted: an iterable of variants; empty compiles every variant."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes, dict)) or isinstance(value, DevVariant):
        raise ValueError(f"variants are an iterable of DevVariants: {value!r}")
    return tuple(sorted({variant_of(item) for item in value}, key=_variant_key))


def _field_text(value) -> str:
    return value.name if isinstance(value, IntEnum) else str(int(value))


def check_variant(value, variants) -> None:
    """Raise unless a prepared handle's variant (a DevVariant or its Info) is one of the compiled variants
    (none: every variant), naming the fields where it differs from the nearest of them."""
    variant, compiled = variant_of(value), normalize_variants(variants)
    if not compiled or variant in compiled:
        return
    differing = {other: [name for name in VARIANT_FIELDS if getattr(variant, name) != getattr(other, name)]
                 for other in compiled}
    nearest = min(compiled, key=lambda other: len(differing[other]))
    fields = ", ".join(f"{name} {_field_text(getattr(variant, name))} "
                       f"(compiled: {_field_text(getattr(nearest, name))})" for name in differing[nearest])
    raise ValueError(f"the device handle's variant is none of the compiled ones ({len(compiled)}); "
                     f"against the nearest it differs in {fields}")


def variants_to_json(variants) -> str:
    """The JSON of variants (the bundle CLI's --variants): a list of objects keyed by field name."""
    listed = [{name: _variant_key(variant)[index] for index, name in enumerate(VARIANT_FIELDS)}
              for variant in normalize_variants(variants)]
    return json.dumps(listed, separators=(",", ":"))


def variants_from_json(text: str) -> tuple[DevVariant, ...]:
    """The variants of variants_to_json's JSON, each object naming DevVariant fields."""
    listed = json.loads(text)
    if not isinstance(listed, list) or any(not isinstance(item, dict) for item in listed):
        raise ValueError(f"variants are a JSON list of objects keyed by DevVariant field: {text}")
    return normalize_variants(_variant_from_fields(item) for item in listed)


def variant_define(variants) -> list[str]:
    """The -D flags that compile, per field, the values of the given variants; none for every variant."""
    variants = normalize_variants(variants)
    if not variants:
        return []
    modes = sorted({int(variant.streaming) for variant in variants})
    bits = "|".join(f"NCCL_EP_DEV_BIT({mode})" for mode in modes)
    return [f"-DNCCL_EP_DEV_STREAMING=({bits})"]


def store_defines(variants, routing_weights) -> list[str]:
    """Limit both traffic modules to the row formats and layouts the bundle advertises."""
    variants = normalize_variants(variants)
    choices = {
        "LAYOUTS": {variant.layout for variant in variants},
        "DISPATCH_TYPES": {variant.dispatch_row_type for variant in variants},
        "RETURN_TYPES": {variant.combine_row_type for variant in variants},
        "DISPATCH_RECIPES": {variant.dispatch_quant for variant in variants},
        "COMBINE_RECIPES": {variant.combine_quant for variant in variants},
        "WEIGHT_TYPES": {DevRowType.BF16 if name == "bf16" else DevRowType.FP32
                         for name in normalize_routing_weights(routing_weights)},
    }
    return [f"-DNCCL_EP_CUTE_STORE_{name}={sum(1 << int(value) for value in values)}ULL"
            for name, values in choices.items() if values]


# C++ geometry determines the named barrier budget for each operation.
_MAX_WARPS = 32
_NAMED_BARRIERS = 16


def warp_group_of(value) -> tuple[int, int, int] | None:
    """The (first_warp, num_warps, barrier_base) of a placement, or None for the whole CTA.

    ``value`` is None, such a tuple, or an object with first_warp, num_warps and barrier_base
    (a WarpGroupConfig from resolve_warp_group).
    """
    if value is None:
        return None
    if all(hasattr(value, name) for name in ("first_warp", "num_warps", "barrier_base")):
        value = (value.first_warp, value.num_warps, value.barrier_base)
    if (not isinstance(value, (tuple, list)) or len(value) != 3 or
            any(not isinstance(item, int) or isinstance(item, bool) for item in value)):
        raise ValueError("a warp group is (first_warp, num_warps, barrier_base)")
    first, warps, barrier = value
    if first < 0 or warps <= 0 or first + warps > _MAX_WARPS:
        raise ValueError(f"warp group {tuple(value)} spans warps outside one CTA")
    if not 1 <= barrier < _NAMED_BARRIERS:
        raise ValueError(f"warp group {tuple(value)} needs a named barrier in [1, {_NAMED_BARRIERS})")
    return (first, warps, barrier)


def normalize_warp_groups(value) -> tuple[tuple[int, int, int], ...]:
    """The placements a bundle compiles, sorted: an iterable of placements, or "F:W:B,F:W:B"."""
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        value = [tuple(int(item) for item in group.split(":")) for group in value.split(",")]
    groups = {warp_group_of(group) for group in value}
    if None in groups:
        raise ValueError("warp_groups lists explicit placements; the whole CTA is always available")
    return tuple(sorted(groups))


def warp_group_suffix(group: tuple[int, int, int]) -> str:
    """The IR entry suffix of a placement (NCCL_EP_IR_WARP_GROUP in nccl_ep_device_traffic.cu)."""
    first, warps, barrier = group
    return f"Wg{first}_{warps}_{barrier}"


def warp_group_define(groups) -> list[str]:
    """The -D flag that compiles each placement's entries, none without placements."""
    if not groups:
        return []
    listed = " ".join(f"NCCL_EP_IR_WARP_GROUP({first},{warps},{barrier})" for first, warps, barrier in groups)
    return [f"-DNCCL_EP_DEV_WARP_GROUPS={listed}"]


def _names(value, allowed, what) -> tuple[str, ...]:
    """A name, or an iterable of names, of `allowed`: distinct, in `allowed`'s order."""
    names = (value,) if isinstance(value, str) else tuple(value) if isinstance(value, (tuple, list)) else ()
    if not names or any(name not in allowed for name in names) or len(set(names)) != len(names):
        raise ValueError(f"{what} takes one or more distinct names of {', '.join(allowed)}: {value!r}")
    return tuple(name for name in allowed if name in names)


def normalize_recv(kind: str, value):
    """Canonical form of the Recv forms a bundle compiles for one kind: ``"all"`` (the default of
    nccl_ep_device.cuh), a tuple of forms, or ``"none"`` for the outputs. ``value`` is one of those, a
    form, or an iterable of forms."""
    if kind not in RECV_FORMS:
        raise ValueError(f"unknown Recv form kind: {kind}")
    if value is None or value == ALL_FORMATS:
        return ALL_FORMATS
    if value == "none" and kind == "outputs":
        return value
    return _names(value, RECV_FORMS[kind], f"Recv {kind}")


def recv_define(kind: str, value) -> list[str]:
    """The -D flag that narrows a bundle's Recv forms, none for every form."""
    value = normalize_recv(kind, value)
    if kind == "out_policies" or value == ALL_FORMATS:
        return []
    macro = f"NCCL_EP_DEV_RECV_{kind.upper()}"
    if value == "none":
        return [f"-D{macro}=0"]
    return [f"-D{macro}=(" + "|".join(f"{macro}_{form.upper()}" for form in value) + ")"]


def normalize_routing_weights(value) -> tuple[str, ...]:
    """Canonical form of the routing-weight types a bundle compiles: a tuple of types, FP32 alone by default."""
    if value is None:
        return DEFAULT_ROUTING_WEIGHTS
    return _names(value, ROUTING_WEIGHTS, "routing weights")


def validate_compiler_target(target: str) -> None:
    if not isinstance(target, str) or _TARGET.fullmatch(target) is None:
        raise ValueError("compiler_target must have the form sm_NNN, sm_NNNa or sm_NNNf")


def _validate_ir_target(compiler_target: str, execution_target: str) -> None:
    """Check that IR built for compiler_target serves a CuTe kernel compiled for execution_target.

    The IR's only architecture gates are numeric __CUDA_ARCH__ thresholds, which agree within a
    major version, and accelerated (a) or family (f) features, which need the same target. So an
    unsuffixed IR target serves CuTe targets of its major version and the same or a higher minor
    (sm_90 IR in an sm_90a kernel, sm_103 IR in an sm_107a kernel, where clang has no sm_107).
    """
    validate_compiler_target(compiler_target)
    validate_compiler_target(execution_target)
    major, minor, suffix = _TARGET.fullmatch(compiler_target).groups()
    target_major, target_minor, _ = _TARGET.fullmatch(execution_target).groups()
    same_major = int(major) == int(target_major)
    if compiler_target == execution_target or (not suffix and same_major and int(minor) <= int(target_minor)):
        return
    raise ValueError(
        f"EP IR target {compiler_target} does not cover CuTe target {execution_target}; "
        f"compile with options='--gpu-arch {compiler_target}' or build a bundle for the CuTe target"
    )


def _validate_ir_compilation_target(compiler_target: str) -> None:
    """Check the target of the CuTe kernel being traced against the bundle's IR target."""
    from cutlass.cutlass_dsl import CuTeDSL

    _validate_ir_target(compiler_target, CuTeDSL._get_dsl().get_arch_enum().to_string())
