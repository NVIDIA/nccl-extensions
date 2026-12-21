# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CuTe bundle of a handle's key, compiled when first traced and cached, as the host path JIT-compiles LL kernels.

The cache (NCCL_EP_CUTE_CACHE_DIR, else $XDG_CACHE_HOME/nccl_ep/cute or ~/.cache/nccl_ep/cute) holds
one bundle per build key: everything the bitcode depends on (build_cute_bundle.build_inputs). LLVM 22
comes from NCCL_EP_CUTE_CLANG, NCCL_EP_CUTE_LLVM_DIS and NCCL_EP_CUTE_LLVM_AS, else beside that clang,
else clang-22, llvm-dis-22 and llvm-as-22 on PATH; NCCL headers from $NCCL_HOME/include; CUDA from
CUDA_HOME or CUDA_PATH. NCCL_EP_CUTE_TARGET sets the IR target (default: the newest clang has at or
below the CuTe target of its major), NCCL_EP_CUTE_GCC_INSTALL_DIR clang's --gcc-install-dir.
"""

from __future__ import annotations

from functools import cache
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from ._specialization import _TARGET, validate_compiler_target

_TOOLS = (("clang", "NCCL_EP_CUTE_CLANG", "clang-22"), ("llvm_dis", "NCCL_EP_CUTE_LLVM_DIS", "llvm-dis-22"),
          ("llvm_as", "NCCL_EP_CUTE_LLVM_AS", "llvm-as-22"))


class NoCompiler(Exception):
    """No cached bundle matches, and LLVM 22 is not there to compile one."""


def cache_dir() -> Path:
    path = os.environ.get("NCCL_EP_CUTE_CACHE_DIR")
    if path:
        return Path(path).expanduser()
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "nccl_ep" / "cute"


def _tools() -> dict[str, Path] | None:
    """LLVM 22's clang, llvm-dis and llvm-as, or None where one is missing."""
    found = {}
    for name, variable, command in _TOOLS:
        path = os.environ.get(variable)
        if not path and "clang" in found:
            sibling = found["clang"].parent / command
            path = str(sibling) if sibling.is_file() else None
        path = path or shutil.which(command)
        if not path or not Path(path).is_file():
            return None
        found[name] = Path(path).resolve()
    return found


def _execution_target() -> str:
    """The target of the CuTe kernels being compiled."""
    from cutlass.cutlass_dsl import CuTeDSL

    return CuTeDSL._get_dsl().get_arch_enum().to_string()


@cache
def _clang_targets(clang: Path) -> frozenset[str]:
    from nccl.ep.cute.ir.build_cute_bundle import run

    return frozenset(re.findall(r"\bsm_\d+[af]?\b", run([str(clang), "--target=nvptx64-nvidia-cuda",
                                                         "--print-supported-cpus"], False)))


def ir_target(clang: Path, execution: str) -> str:
    """The IR target for CuTe kernels of target execution: unsuffixed, of its major, at or below its minor."""
    explicit = os.environ.get("NCCL_EP_CUTE_TARGET")
    if explicit:
        validate_compiler_target(explicit)
        return explicit
    validate_compiler_target(execution)
    major, minor, _ = _TARGET.fullmatch(execution).groups()
    supported = _clang_targets(clang)
    for candidate in range(int(minor), -1, -1):
        if f"sm_{major}{candidate}" in supported:
            return f"sm_{major}{candidate}"
    raise NoCompiler(f"clang {clang} has no IR target for CuTe target {execution}; set NCCL_EP_CUTE_TARGET")


def _sources() -> dict:
    """The headers and toolchain a compile reads besides the install."""
    nccl_home = os.environ.get("NCCL_HOME")
    if not nccl_home:
        raise NoCompiler("set NCCL_HOME to the NCCL install whose include/ the device calls build against")
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda_home and shutil.which("nvcc"):
        cuda_home = str(Path(shutil.which("nvcc")).resolve().parents[1])
    if not cuda_home:
        raise NoCompiler("set CUDA_HOME to the CUDA toolkit")
    gcc = os.environ.get("NCCL_EP_CUTE_GCC_INSTALL_DIR")
    return dict(nccl_include=Path(nccl_home, "include").resolve(strict=True),
                cuda_home=Path(cuda_home).resolve(strict=True),
                compat=Path(__file__).resolve().parent / "ir/clang_compat",
                gcc=Path(gcc).resolve(strict=True) if gcc else None)


def _entry(entry: Path, check):
    """The valid bundle of a cache entry, or None."""
    manifests = list(entry.glob("ll_h*/manifest.json"))
    if len(manifests) != 1:
        return None
    try:
        return check(manifests[0].parent)
    except (ValueError, OSError, KeyError):
        return None


def _log(message: str) -> None:
    print(f"nccl.ep.cute: {message}", file=sys.stderr, flush=True)


def _build_options(key) -> tuple[dict[str, Path], dict]:
    """The tools and build_bundle options of a complete key, or NoCompiler naming what is missing."""
    tools = _tools()
    if tools is None:
        raise NoCompiler("no LLVM 22 to compile it")
    hidden, topk, routing_bits, policies, outputs, weights, groups, variants = key
    from .artifact_bundle import installation_root, installed_library

    install = installation_root()
    return tools, dict(_sources(), include=install / "include",
                       library=installed_library(install), hidden=hidden, topk=topk,
                       routing_bits=routing_bits, compiler_target=ir_target(tools["clang"], _execution_target()),
                       warp_groups=groups, recv={"out_policies": policies, "outputs": outputs},
                       weights=weights, variants=variants)


def cached_bundle(key, check, check_existing):
    """The bundle of a handle key from the cache, compiled into it once on a miss.

    check validates a fresh build against the complete key. Ranks that trace one key at once take
    a lock on it. Without LLVM 22, check_existing admits a compatible cached bundle.
    """
    from nccl.ep.cute.ir import build_cute_bundle as build

    from .artifact_bundle import complete_key

    root = cache_dir()
    try:
        if key is None:
            raise NoCompiler("dev_make_expert_mask links the bundle of a handle call: trace one first")
        tools, options = _build_options(complete_key(key))
    except NoCompiler as missing:
        # No build key without the toolchain: the one cached bundle the install and key admit.
        name = "ll_h*" if key is None else f"ll_h{key[0]}_k{key[1]}_*"
        found = [bundle for entry in sorted(root.glob(name)) if (bundle := _entry(entry, check_existing)) is not None]
        if found and (key is None or len(found) == 1):
            return found[0]
        if key is None:
            raise
        raise NoCompiler(f"{missing}: install LLVM 22 (clang-22, llvm-dis-22 and llvm-as-22 on PATH, or "
                         "NCCL_EP_CUTE_CLANG, NCCL_EP_CUTE_LLVM_DIS and NCCL_EP_CUTE_LLVM_AS) to compile it when "
                         "traced, or prebuild it with python -m nccl.ep.cute.ir.build_cute_bundle") from None
    inputs = build.build_inputs(clang=tools["clang"], version=_clang_version(tools["clang"]), **options)
    digest = sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    entry = root / f"ll_h{options['hidden']}_k{options['topk']}_{digest[:16]}"
    bundle = _entry(entry, check)
    if bundle is not None:
        return bundle
    root.mkdir(parents=True, exist_ok=True)
    with open(root / f".{entry.name}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bundle = _entry(entry, check)
        if bundle is not None:
            return bundle
        with TemporaryDirectory(dir=root, prefix=f".{entry.name}.") as directory:
            work = Path(directory) / "bundle"
            if entry.exists():
                _log(f"replacing the invalid cache entry {entry}")
                try:
                    os.rename(entry, Path(directory) / "stale")
                except FileNotFoundError:
                    pass
            _log(f"compiling the CuTe bundle {entry.name} ({options['compiler_target']}) into {root}")
            start = time.monotonic()
            build.build_bundle(clang=tools["clang"], llvm_dis=tools["llvm_dis"], assembler=tools["llvm_as"],
                               output_root=work, echo=False, **options)
            shutil.rmtree(work / ".staging", ignore_errors=True)
            try:
                os.rename(work, entry)
            except OSError:
                # Another process published the entry first (NFS can let two past the lock): use it if valid.
                if _entry(entry, check) is None:
                    raise
                _log(f"using {entry.name}, which another process published first")
            else:
                _log(f"compiled {entry.name} in {time.monotonic() - start:.1f} s")
    bundle = _entry(entry, check)
    if bundle is None:
        raise RuntimeError(f"the CuTe bundle compiled into {entry} does not validate")
    return bundle


@cache
def _clang_version(clang: Path) -> str:
    from nccl.ep.cute.ir.build_cute_bundle import clang_version

    return clang_version(clang)
