# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable, version-checked CuTe bitcode bundles of the EP device calls, and the one a handle's calls link."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Mapping

from ._specialization import (
    ALL_FORMATS, DEFAULT_ROUTING_WEIGHTS, normalize_recv, normalize_routing_weights, normalize_warp_groups,
    _validate_ir_target, validate_compiler_target, variants_from_json,
)

_SCHEMA = 10
_KIND = "ll_device"
# EP owns these public headers and the nccl_ep/ implementation directory; other projects
# install into the same include directory.
_PUBLIC_HEADERS = ("nccl_ep.h", "nccl_ep_device.h", "nccl_ep_device.cuh")
_REQUIRED_HEADERS = _PUBLIC_HEADERS + ("nccl_ep/device_api/handle.cuh",)
# A bundle, or a directory of bundles; default $NCCL_EP_HOME/cute_bundles.
_BUNDLES_ENV = "NCCL_EP_CUTE_BUNDLES"
# Bundles resolved in this process, by install, bundle path, target and handle key.
_resolved = {}
# DeviceHandle.key, as the manifest names them.
_KEY_FIELDS = ("hidden", "topk", "routing_bits", "recv_out_policies", "recv_outputs", "routing_weights", "warp_groups",
               "variants")
_CAPABILITIES = frozenset(_KEY_FIELDS[3:])


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def installed_ep_headers(include_dir: Path) -> list[Path]:
    public = [include_dir / name for name in _PUBLIC_HEADERS if (include_dir / name).is_file()]
    implementation = [path for path in (include_dir / "nccl_ep").rglob("*") if path.is_file()]
    return sorted(public + implementation)


def _installed_headers(include_dir: Path) -> tuple[str, str]:
    """Digest of the installed EP headers, and the EP version they declare."""
    for name in _REQUIRED_HEADERS:
        if not (include_dir / name).is_file():
            raise FileNotFoundError(f"missing installed NCCL EP header: {name}")
    digest = sha256()
    for path in installed_ep_headers(include_dir):
        if path.is_symlink():
            raise ValueError(f"installed header is a symlink: {path}")
        name = path.relative_to(include_dir).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "little"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    ep_header = (include_dir / "nccl_ep.h").read_text()
    parts = []
    for part in ("MAJOR", "MINOR", "PATCH"):
        version = re.search(rf"^#define NCCL_EP_{part}\s+(\d+)\s*$", ep_header, re.MULTILINE)
        if version is None:
            raise ValueError(f"NCCL_EP_{part} not found in installed header")
        parts.append(version.group(1))
    return digest.hexdigest(), ".".join(parts)


def _write_immutable(path: Path, data: bytes) -> None:
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as directory:
        staged = Path(directory) / path.name
        with staged.open("xb") as stream:
            stream.write(data)
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise FileExistsError(f"bundle file already exists with different data: {path}")


def _bundle_name(manifest: Mapping) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return f"ll_h{manifest['hidden']}_k{manifest['topk']}_{sha256(canonical).hexdigest()[:16]}"


def _check_positive(**values) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def package_cute_bundle(
    *,
    include_dir: str | Path,
    library_path: str | Path,
    traffic_bitcode: str | Path,
    traffic_nvlink_bitcode: str | Path,
    control_bitcode: str | Path,
    output_root: str | Path,
    hidden: int,
    topk: int,
    routing_bits: int,
    compiler_target: str,
    handle_bytes: int,
    warp_groups=(),
    build_metadata: Mapping[str, str] | None = None,
) -> Path:
    """Copy built bitcode into an immutable, content-addressed bundle directory."""
    _check_positive(hidden=hidden, topk=topk, handle_bytes=handle_bytes)
    if routing_bits not in (32, 64):
        raise ValueError("routing_bits must be 32 or 64")
    if handle_bytes % 8:
        raise ValueError("handle_bytes must be a multiple of 8")
    validate_compiler_target(compiler_target)
    include = Path(include_dir).resolve(strict=True)
    library = Path(library_path).resolve(strict=True)
    modules = {
        "traffic": Path(traffic_bitcode).resolve(strict=True),
        "traffic_nvlink": Path(traffic_nvlink_bitcode).resolve(strict=True),
        "control": Path(control_bitcode).resolve(strict=True),
    }
    header_hash, version = _installed_headers(include)
    manifest = {
        "schema": _SCHEMA,
        "kind": _KIND,
        "hidden": hidden,
        "topk": topk,
        "routing_bits": routing_bits,
        "warp_groups": [list(group) for group in normalize_warp_groups(warp_groups)],
        "compiler_target": compiler_target,
        "handle_bytes": handle_bytes,
        "nccl_ep_version": version,
        "installed_headers_sha256": header_hash,
        "nccl_ep_library_sha256": _sha256_file(library),
    }
    manifest.update({f"{name}_sha256": _sha256_file(path) for name, path in modules.items()})
    if build_metadata is not None:
        if not build_metadata or any(not isinstance(key, str) or not key or not isinstance(value, str) or not value
                                     for key, value in build_metadata.items()):
            raise ValueError("build_metadata must contain nonempty string fields")
        manifest["build"] = dict(build_metadata)
    output = Path(output_root) / _bundle_name(manifest)
    output.mkdir(parents=True, exist_ok=True)
    for name, path in modules.items():
        _write_immutable(output / f"{name}.bc", path.read_bytes())
    _write_immutable(output / "manifest.json", (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode())
    return output


@dataclass(frozen=True)
class CuteBundle:
    """A validated bundle: its directory and the build its calls serve."""

    path: Path
    compiler_target: str
    handle_bytes: int
    key: tuple

    @property
    def warp_groups(self):
        return self.key[-2]

    def traffic_bitcode(self, nvlink_only: bool) -> Path:
        return self.path / ("traffic_nvlink.bc" if nvlink_only else "traffic.bc")

    @property
    def control_bitcode(self) -> Path:
        return self.path / "control.bc"


def installed_library(root: Path) -> Path:
    """Locate the runtime paired with the headers used for device compilation."""
    from nccl.ep import get_lib_path

    loaded = get_lib_path()
    if loaded is None:
        raise ValueError("cannot determine the libnccl_ep loaded by nccl.ep")
    library = loaded.resolve(strict=True)
    standalone = root / "lib/libnccl_ep.so"
    packaged = tuple((root / "lib").glob("cu*/libnccl_ep.so.0"))
    candidates = ((standalone,) if standalone.is_file() else ()) + packaged
    if any(path.resolve() == library for path in candidates):
        return library
    digest = _sha256_file(library)
    if not any(_sha256_file(path) == digest for path in candidates):
        raise ValueError(f"NCCL_EP_HOME {root} does not contain the loaded libnccl_ep {library}")
    return library


def installation_root() -> Path:
    """Use the supplied install, or the headers and library shipped together in the wheel."""
    home = os.environ.get("NCCL_EP_HOME")
    if home:
        return Path(home).expanduser().resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    if (root / "include/nccl_ep_device.cuh").is_file():
        return root
    raise ValueError("set NCCL_EP_HOME to the NCCL EP install with include/ and lib/")


@cache
def _installation(root: Path, library: Path) -> dict[str, str]:
    """Fingerprint the installed headers and the EP runtime used by the bindings."""
    header_hash, version = _installed_headers(root / "include")
    return {"nccl_ep_version": version, "installed_headers_sha256": header_hash,
            "nccl_ep_library_sha256": _sha256_file(library)}


# What a key leaves unset compiles as the default bundle does: every Recv form and variant, FP32 weights.
_DEFAULTS = (ALL_FORMATS, ALL_FORMATS, DEFAULT_ROUTING_WEIGHTS, (), ())


def complete_key(key: tuple) -> tuple:
    """A handle's key with the default build where it leaves a field unset."""
    return key[:3] + tuple(default if value is None else value for value, default in zip(key[3:], _DEFAULTS))


def _built(manifest: Mapping) -> tuple:
    """The key fields a manifest records, with builder defaults where it lacks them."""
    build = manifest.get("build", {})
    if not isinstance(build, dict) or any(not isinstance(value, str) for value in build.values()):
        raise ValueError("invalid CuTe bundle build metadata")
    recv = json.loads(build.get("recv_forms", "{}"))
    if not isinstance(recv, dict):
        raise ValueError("invalid CuTe bundle receive forms")
    try:
        return (manifest.get("hidden"), manifest.get("topk"), manifest.get("routing_bits"),
                normalize_recv("out_policies", recv.get("out_policies")),
                normalize_recv("outputs", recv.get("outputs")),
                normalize_routing_weights(json.loads(build.get("routing_weights", "null"))),
                normalize_warp_groups(manifest.get("warp_groups", ())),
                variants_from_json(build.get("variants", "[]")))
    except TypeError as error:
        raise ValueError("invalid CuTe bundle specialization") from error


def _covers(name, built, wanted):
    if name in ("recv_out_policies", "recv_outputs"):
        if built == ALL_FORMATS or wanted == "none":
            return True
        if built == "none" or wanted == ALL_FORMATS:
            return False
    if name == "variants":
        if not built:
            return True
        if not wanted:
            return False
    return set(wanted) <= set(built)


def _validated(bundle: Path, installation: Mapping[str, str], key, *, target=None,
               exact=_CAPABILITIES) -> CuteBundle:
    """Reject a bundle whose bitcode, headers, library or build differs from the key, before any JIT.

    Unset fields match any build. Inferred capabilities can be served by a broader prebuilt bundle.
    """
    manifest = json.loads((bundle / "manifest.json").read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != _SCHEMA or manifest.get("kind") != _KIND:
        raise ValueError("unsupported CuTe bundle manifest")
    if bundle.name != _bundle_name(manifest):
        raise ValueError("CuTe bundle identity mismatch")
    built_key = _built(manifest)
    if key is not None:
        for name, wanted, built in zip(_KEY_FIELDS, key, built_key):
            if wanted is None or wanted == built:
                continue
            if name not in _CAPABILITIES or name in exact or not _covers(name, built, wanted):
                raise ValueError(f"CuTe bundle {name} {built} does not cover the handle's {wanted}")
    compiler_target = manifest.get("compiler_target")
    validate_compiler_target(compiler_target)
    if target is not None:
        _validate_ir_target(compiler_target, target)
    _check_positive(handle_bytes=manifest.get("handle_bytes"))
    if manifest["handle_bytes"] % 8:
        raise ValueError("CuTe bundle handle_bytes must be a multiple of 8")
    expected = dict(installation)
    expected.update({f"{name}_sha256": _sha256_file(bundle / f"{name}.bc")
                     for name in ("traffic", "traffic_nvlink", "control")})
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise ValueError(f"CuTe bundle {name} mismatch")
    return CuteBundle(bundle, compiler_target, manifest["handle_bytes"], built_key)


def _bundles(where: Path) -> list[Path]:
    """The bundles at where: a bundle, or a directory of bundles."""
    if (where / "manifest.json").is_file():
        return [where]
    return sorted(manifest.parent for manifest in where.glob("ll_h*/manifest.json"))


def _describe(key) -> str:
    if key is None:
        return "any shape"
    return ", ".join(f"{name} {value}" for name, value in zip(_KEY_FIELDS, key) if value is not None)


def resolve_bundle(h=None, *, for_descriptor=False) -> CuteBundle:
    """The bundle the calls of device handle h link, validated once per process.

    The bundles in NCCL_EP_CUTE_BUNDLES (a bundle, or a directory of bundles) serve alone. Else a
    prebuilt one in $NCCL_EP_HOME/cute_bundles comes first, then h's bundle in the cache, compiled
    into it on a miss (jit.py). Each must pin the install at NCCL_EP_HOME (include/, lib/). Without
    h (the shape-free dev_make_expert_mask), the first bundle this process resolved, else the first
    valid prebuilt or cached one.
    """
    from . import jit

    target = jit._execution_target()
    root = installation_root()
    supplied = os.environ.get(_BUNDLES_ENV)
    where = Path(supplied or root / "cute_bundles").expanduser()
    if supplied and not where.exists():
        raise FileNotFoundError(f"{_BUNDLES_ENV} names no bundle: {where}")
    key = None if h is None else h.key
    exact = _CAPABILITIES if h is None else h._explicit_capabilities
    # The descriptor ABI belongs to the installed EP library. Its host copy may be made
    # before cute.compile supplies the GPU target for the kernel that will consume it.
    selection = (root, where, target, for_descriptor, bool(supplied))
    cache_key = (*selection, key, exact)
    if cache_key in _resolved:
        return _resolved[cache_key]
    if key is None:
        earlier = [bundle for options, bundle in _resolved.items() if options[:-2] == selection]
        if earlier:
            return earlier[0]
    installation = _installation(root, installed_library(root))
    found, refused = [], []
    for path in _bundles(where.resolve()) if where.exists() else []:
        try:
            bundle = _validated(path, installation, key, target=None if for_descriptor else target, exact=exact)
            # Prefer a bundle that serves the inferred key exactly when one is available.
            exact_key = key is None or all(wanted is None or wanted == value for wanted, value in zip(key, bundle.key))
            found.append(((exact_key, bundle.compiler_target == target), bundle))
        except (ValueError, OSError, KeyError) as error:
            refused.append(f"{path.name}: {error}")
    if found:
        best = max(priority for priority, _ in found)
        found = [bundle for priority, bundle in found if priority == best]
    if key is None or (for_descriptor and len({bundle.handle_bytes for bundle in found}) == 1):
        found = found[:1]
    if len(found) > 1:
        raise ValueError(f"{len(found)} CuTe bundles in {where} match {_describe(key)}; give the handle the "
                         f"build it needs (variants, ...) or set {_BUNDLES_ENV} to one")
    if not found and supplied:
        raise ValueError(f"no CuTe bundle in {where} for {_describe(key)}"
                         + "".join(f"; refused {reason}" for reason in refused))
    if not found:
        complete = None if key is None else complete_key(key)
        check = lambda path: _validated(path, installation, complete, target=None if for_descriptor else target)
        check_existing = lambda path: _validated(path, installation, key, target=None if for_descriptor else target,
                                                 exact=exact)
        try:
            found = [jit.cached_bundle(key, check, check_existing)]
        except jit.NoCompiler as error:
            raise ValueError(f"no CuTe bundle for {_describe(key)}: none prebuilt in {where}"
                             + "".join(f" (refused {reason})" for reason in refused) + f"; {error}") from None
    _resolved[cache_key] = found[0]
    return found[0]
