# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the EP device calls' CuTe bitcode for one shape and package it as a bundle."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from nccl.ep.cute.artifact_bundle import _installed_headers, package_cute_bundle
from nccl.ep.cute._specialization import (
    store_defines, normalize_recv, normalize_routing_weights, normalize_warp_groups, recv_define,
    validate_compiler_target, variant_define, variants_from_json, variants_to_json, warp_group_define,
    warp_group_suffix,
)

# The Return of listed slots (streaming rank-major handles) has no worker form.
PLACED_TRAFFIC_SYMBOLS = tuple(
    "ncclEpIr" + name + form
    for name in ("Dispatch", "Recv", "Return", "ReturnExpert", "ReturnTile", "Combine")
    for form in ("", "Worker")
) + ("ncclEpIrReturnSlots",)
TRAFFIC_SYMBOLS = PLACED_TRAFFIC_SYMBOLS
CONTROL_SYMBOLS = ("ncclEpIrTryRecvExpert", "ncclEpIrTryRecvTile", "ncclEpIrWaitRecvExpert",
                   "ncclEpIrWaitRecvTile", "ncclEpIrReturnInBase", "ncclEpIrReleaseMetadata",
                   "ncclEpIrReleaseStaging", "ncclEpIrMakeExpertMask")
PLACED_CONTROL_SYMBOLS = ("ncclEpIrReleaseMetadata", "ncclEpIrReleaseStaging")


def placed_symbols(symbols, groups):
    """The entry points of each placement a module compiles."""
    return tuple(symbol + warp_group_suffix(group) for group in groups for symbol in symbols)


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def tree_digest(root: Path) -> str:
    result = sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"empty include tree: {root}")
    for path in files:
        if path.is_symlink():
            raise ValueError(f"symlink in include tree: {path}")
        name = path.relative_to(root).as_posix().encode()
        result.update(len(name).to_bytes(8, "little"))
        result.update(name)
        result.update(bytes.fromhex(digest(path)))
    return result.hexdigest()


def run(command: list[str], echo: bool = True) -> str:
    """Run a build command; echo prints it and its output, else a failure raises with them."""
    if echo:
        print("NCCL_EP_CUTE_BUILD_COMMAND", " ".join(command), flush=True)
    result = subprocess.run(command, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if echo:
        print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed ({result.returncode}):\n{result.stdout}")
    return result.stdout


def normalize_link_ir(text: str) -> str:
    """Remove per-module FTZ flags and definition alignment, so CuTe modules can link the IR."""
    removed = set()
    for line in text.splitlines():
        if "nvvm-reflect-ftz" in line:
            match = re.match(r"!(\d+)\s*=", line)
            if match:
                removed.add(match[1])
    result = []
    for line in text.splitlines():
        if "nvvm-reflect-ftz" in line:
            continue
        if line.startswith("!llvm.module.flags"):
            prefix, body = line.split("!{", 1)
            references = re.findall(r"!(\d+)", body)
            line = prefix + "!{" + ", ".join("!" + item for item in references if item not in removed) + "}"
        if line.startswith("define"):
            signature = re.search(r'@(?:"(?:[^"\\]|\\.)*"|[-a-zA-Z$._0-9]+)\(', line)
            if signature:
                depth = 1
                for position in range(signature.end(), len(line)):
                    if line[position] == "(":
                        depth += 1
                    elif line[position] == ")":
                        depth -= 1
                    if depth == 0:
                        line = line[:position + 1] + re.sub(r" align [0-9]+", "", line[position + 1:])
                        break
        result.append(line)
    return "\n".join(result) + "\n"


def drop_device_print(text: str) -> str:
    """Define device printf (vprintf) as a no-op, so the kernels that link the calls keep no print call.

    Failure paths keep their status, error flag and trap; only their messages are dropped.
    """
    no_op = "define internal i32 @vprintf(ptr %0, ptr %1) alwaysinline { ret i32 0 }"
    return re.sub(r"^declare .*@vprintf\(.*$", no_op, text, flags=re.M)


def lower_unsupported_intrinsics(text: str) -> str:
    """Lower the FP4 software conversion's double abs for libNVVM."""
    # Clearing the sign bit preserves zeros, infinities and NaN payloads.
    definition = """define internal double @ncclEpIrAbsF64(double %x) alwaysinline {
  %bits = bitcast double %x to i64
  %magnitude = and i64 %bits, 9223372036854775807
  %result = bitcast i64 %magnitude to double
  ret double %result
}"""
    return re.sub(r"^declare double @llvm\.fabs\.f64\([^\n]*\)[^\n]*$", definition, text,
                  flags=re.MULTILINE).replace("@llvm.fabs.f64(", "@ncclEpIrAbsF64(")


def compile_module(common: list[str], defines: list[str], source: Path, bitcode: Path, llvm_dis: Path,
                   assembler: Path, echo: bool = True) -> str:
    """Compile one module to bitcode ready for CuTe linking; returns its LLVM text."""
    raw = bitcode.with_suffix(".raw.bc")
    run(common + defines + [str(source), "-o", str(raw)], echo)
    raw_text = raw.with_suffix(".ll")
    run([str(llvm_dis), str(raw), "-o", str(raw_text)], echo)
    cleaned = bitcode.with_suffix(".cleaned.ll")
    text = normalize_link_ir(raw_text.read_text())
    cleaned.write_text(lower_unsupported_intrinsics(drop_device_print(text)))
    run([str(assembler), str(cleaned), "-o", str(bitcode)], echo)
    text = bitcode.with_suffix(".ll")
    run([str(llvm_dis), str(bitcode), "-o", str(text)], echo)
    return text.read_text()


def constant_result(text: str, symbol: str) -> int:
    """The constant an IR function returns, as ncclEpIrHandleBytes does."""
    match = re.search(rf"define [^\n]*@{symbol}\(\)[^\n]*\{{\s*(?:\S+:\s*)?ret i64 (\d+)", text)
    if match is None:
        raise RuntimeError(f"control module lacks the constant {symbol}")
    return int(match[1])


def clang_version(clang: Path) -> str:
    """The version line of an LLVM 22 clang; the bitcode needs Clang 22."""
    version_output = run([str(clang), "--version"], False)
    version = next((line for line in version_output.splitlines()
                    if re.search(r"\b(?:clang|LLVM) version 22\.", line, re.I)), None)
    if version is None:
        raise RuntimeError(f"CuTe bitcode requires Clang 22: {version_output}")
    return version


def build_inputs(*, include: Path, library: Path, nccl_include: Path, cuda_home: Path, clang: Path, version: str,
                 compat: Path, gcc: Path | None, hidden: int, topk: int, routing_bits: int, compiler_target: str,
                 warp_groups, recv: dict, weights, variants=()) -> dict:
    """Everything the bundle's bitcode depends on, by digest where it is a file."""
    ir_dir = Path(__file__).resolve().parent
    inputs = {
        "builder_sha256": digest(Path(__file__)),
        "specialization_sha256": digest(ir_dir.parent / "_specialization.py"),
        "traffic_source_sha256": digest(ir_dir / "nccl_ep_device_traffic.cu"),
        "control_source_sha256": digest(ir_dir / "nccl_ep_device_control.cu"),
        "clang_compat_sha256": tree_digest(compat),
        "nccl_headers_sha256": tree_digest(nccl_include),
        "cuda_runtime_header_sha256": digest(cuda_home / "include/cuda_runtime.h"),
        "installed_headers_sha256": _installed_headers(include)[0],
        "nccl_ep_library_sha256": digest(library),
        "clang_version": version,
        "compiler_target": compiler_target,
        "hidden": str(hidden),
        "topk": str(topk),
        "routing_bits": str(routing_bits),
        "warp_groups": json.dumps(warp_groups, separators=(",", ":")),
        "recv_forms": json.dumps(recv, sort_keys=True, separators=(",", ":")),
        "routing_weights": json.dumps(normalize_routing_weights(weights), separators=(",", ":")),
        "variants": variants_to_json(variants),
        "source_path": str(ir_dir),
        "gcc_install_dir": str(gcc) if gcc else "auto",
    }
    return inputs


def build_bundle(*, include: Path, library: Path, nccl_include: Path, cuda_home: Path, clang: Path, llvm_dis: Path,
                 assembler: Path, compat: Path, gcc: Path | None, output_root: Path, hidden: int, topk: int,
                 routing_bits: int, compiler_target: str, warp_groups, recv: dict, weights,
                 variants=(), echo: bool = True) -> Path:
    """Compile the three modules of one shape and package them as a bundle under output_root."""
    ir_dir = Path(__file__).resolve().parent
    traffic_source = ir_dir / "nccl_ep_device_traffic.cu"
    control_source = ir_dir / "nccl_ep_device_control.cu"
    for path in (library, traffic_source, control_source, include / "nccl_ep/config.h",
                 compat / "texture_fetch_functions.h"):
        if not path.is_file():
            raise FileNotFoundError(path)
    inputs = build_inputs(include=include, library=library, nccl_include=nccl_include, cuda_home=cuda_home,
                          clang=clang, version=clang_version(clang), compat=compat, gcc=gcc, hidden=hidden,
                          topk=topk, routing_bits=routing_bits, compiler_target=compiler_target,
                          warp_groups=warp_groups, recv=recv, weights=weights, variants=variants)
    inputs["clang_sha256"] = digest(clang)
    build_key = sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    work = output_root / ".staging" / f"ll_h{hidden}_k{topk}_{build_key[:16]}"
    work.mkdir(parents=True, exist_ok=True)
    # One process per input key at a time, so none packages half-written modules.
    with (work / ".build.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        common = [str(clang), "-std=gnu++17", "-x", "cuda", "--cuda-device-only", f"--cuda-path={cuda_home}",
                  f"--cuda-gpu-arch={compiler_target}", "-nocudalib"]
        # Clang 22 rejects an unroll pragma before if constexpr in the Host
        # CFT sender. Defer parsing unused templates in the CuTe translation
        # units. The Device sender instantiates only the shared primitives.
        if int(compiler_target.removeprefix("sm_").rstrip("af")) >= 100:
            common.append("-fdelayed-template-parsing")
        if gcc is not None:
            common.append(f"--gcc-install-dir={gcc}")
        common += [f"-I{compat}", f"-I{include}", f"-I{include / 'nccl_ep'}", f"-I{nccl_include}",
                   f"-I{nccl_include / 'nccl_device'}", f"-I{cuda_home / 'include'}",
                   f"-I{cuda_home / 'include/cccl'}", "-include", str(include / "nccl_ep/config.h"),
                   "-D__clang_llvm_bitcode_lib__", "-D_NV_RSQRT_SPECIFIER=", "-c", "-emit-llvm", "-O2"]
        common += warp_group_define(warp_groups)
        common += recv_define("out_policies", recv["out_policies"]) + recv_define("outputs", recv["outputs"])
        common += variant_define(variants)
        shape = [f"-DNCCL_EP_DEV_HIDDEN={hidden}", f"-DNCCL_EP_DEV_TOPK={topk}"]
        if routing_bits == 64:
            shape.append("-DNCCL_EP_DEV_INDEX_INT64=1")
        traffic_symbols = TRAFFIC_SYMBOLS + placed_symbols(PLACED_TRAFFIC_SYMBOLS, warp_groups)
        control_symbols = CONTROL_SYMBOLS + placed_symbols(PLACED_CONTROL_SYMBOLS, warp_groups)
        traffic = shape + store_defines(variants, weights)
        modules = (
            ("traffic", traffic_source, traffic + ["-DNCCL_EP_DEV_NVLINK_ONLY=0"], traffic_symbols),
            ("traffic_nvlink", traffic_source, traffic + ["-DNCCL_EP_DEV_NVLINK_ONLY=1"], traffic_symbols),
            ("control", control_source, [], control_symbols),
        )
        # The modules are independent: compile them at once.
        with ThreadPoolExecutor(len(modules)) as pool:
            futures = {name: pool.submit(compile_module, common, defines, source, work / f"{name}.bc", llvm_dis,
                                         assembler, echo)
                       for name, source, defines, _ in modules}
            texts = {name: future.result() for name, future in futures.items()}
        for name, _, _, symbols in modules:
            for symbol in symbols:
                if re.search(rf"define [^\n]*@{symbol}\(", texts[name]) is None:
                    raise RuntimeError(f"{name} module lacks the entry point {symbol}")
        handle_bytes = constant_result(texts["control"], "ncclEpIrHandleBytes")
        if constant_result(texts["control"], "ncclEpIrHandleAlignment") != 8:
            raise RuntimeError("the by-value descriptor type assumes an 8-byte aligned descriptor")
        if (digest(traffic_source) != inputs["traffic_source_sha256"]
                or digest(control_source) != inputs["control_source_sha256"]
                or _installed_headers(include)[0] != inputs["installed_headers_sha256"]
                or tree_digest(nccl_include) != inputs["nccl_headers_sha256"]
                or digest(library) != inputs["nccl_ep_library_sha256"]):
            raise RuntimeError("CuTe build inputs changed during compilation")
        return package_cute_bundle(
            include_dir=include, library_path=library, traffic_bitcode=work / "traffic.bc",
            traffic_nvlink_bitcode=work / "traffic_nvlink.bc", control_bitcode=work / "control.bc",
            output_root=output_root, hidden=hidden, topk=topk, routing_bits=routing_bits,
            compiler_target=compiler_target, handle_bytes=handle_bytes, warp_groups=warp_groups,
            build_metadata=inputs | {"build_key": build_key},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-dir", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--nccl-include-dir", required=True)
    parser.add_argument("--cuda-home", required=True)
    parser.add_argument("--clang", required=True)
    parser.add_argument("--llvm-dis", required=True)
    parser.add_argument("--llvm-as", required=True)
    parser.add_argument("--clang-compat-dir", required=True)
    parser.add_argument("--gcc-install-dir")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--topk", type=int, required=True)
    parser.add_argument("--compiler-target", required=True)
    parser.add_argument("--routing-bits", type=int, choices=(32, 64), default=64)
    parser.add_argument("--warp-groups", default="",
                        help="placements to compile as F:W:B (first warp, warps, barrier base), joined by commas")
    parser.add_argument("--recv-out-policies", nargs="+", default=["all"], help="all, or contiguous and/or indexed")
    parser.add_argument("--recv-outputs", nargs="+", default=["all"], help="all, none, or mask_out and/or tiles")
    parser.add_argument("--routing-weights", nargs="+", default=["fp32"], help="fp32 and/or bf16")
    parser.add_argument("--variants", default="[]",
                        help="JSON list of supported variants, each an object of DevVariant fields by name; "
                             "[] for all")
    args = parser.parse_args()
    if args.hidden <= 0 or args.topk <= 0:
        parser.error("hidden and topk must be positive")
    try:
        validate_compiler_target(args.compiler_target)
        warp_groups = normalize_warp_groups(args.warp_groups)
        recv = {kind: normalize_recv(kind, value[0] if value in (["all"], ["none"]) else value)
                for kind, value in (("out_policies", args.recv_out_policies), ("outputs", args.recv_outputs))}
        weights = normalize_routing_weights(args.routing_weights)
        variants = variants_from_json(args.variants)
    except (ValueError, KeyError) as error:
        parser.error(str(error))

    gcc = Path(args.gcc_install_dir).resolve(strict=True) if args.gcc_install_dir else None
    bundle = build_bundle(
        include=Path(args.include_dir).resolve(strict=True), library=Path(args.library).resolve(strict=True),
        nccl_include=Path(args.nccl_include_dir).resolve(strict=True),
        cuda_home=Path(args.cuda_home).resolve(strict=True), clang=Path(args.clang).resolve(strict=True),
        llvm_dis=Path(args.llvm_dis).resolve(strict=True), assembler=Path(args.llvm_as).resolve(strict=True),
        compat=Path(args.clang_compat_dir).resolve(strict=True), gcc=gcc, output_root=Path(args.output_root),
        hidden=args.hidden, topk=args.topk, routing_bits=args.routing_bits, compiler_target=args.compiler_target,
        warp_groups=warp_groups, recv=recv, weights=weights, variants=variants,
    )
    print("NCCL_EP_CUTE_BUNDLE_BUILT", bundle, flush=True)


if __name__ == "__main__":
    main()
