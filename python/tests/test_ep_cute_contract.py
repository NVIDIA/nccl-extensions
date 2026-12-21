# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the finalized C++ specialization contract."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from nccl import ep
from nccl.core.typing import NcclDataType
from nccl.ep.cute import DeviceHandle, DevVariant
from nccl.ep.cute._specialization import (
    store_defines, recv_define, variant_define, variants_from_json, variants_to_json, warp_group_of,
)
from nccl.ep.cute.artifact_bundle import installed_library, package_cute_bundle, resolve_bundle


class CuteDeviceContractTest(unittest.TestCase):
    def test_counted_cft_variant_round_trip(self):
        variant = DevVariant(
            layout=ep.Layout.RANK_MAJOR, dispatch_algo=ep.DevDispatchAlgo.CFT_LSA_COMPACT,
            combine_algo=ep.DevCombineAlgo.CFT_RM, dispatch_row_type=ep.DevRowType.BF16,
            combine_row_type=ep.DevRowType.BF16, dispatch_zero_copy=True, dispatch_lamport_header=True,
        )
        self.assertEqual(variants_from_json(variants_to_json([variant])), (variant,))

    def test_flags_match_the_device_header(self):
        variant = DevVariant(
            layout=ep.Layout.RANK_MAJOR, dispatch_algo=ep.DevDispatchAlgo.GENERAL,
            combine_algo=ep.DevCombineAlgo.GENERAL, dispatch_row_type=ep.DevRowType.BF16,
            combine_row_type=ep.DevRowType.BF16, streaming=ep.DevStreaming.NET,
        )
        self.assertEqual(variant_define([variant]), ["-DNCCL_EP_DEV_STREAMING=(NCCL_EP_DEV_BIT(2))"])
        self.assertEqual(store_defines([variant], ["fp32", "bf16"]), [
            "-DNCCL_EP_CUTE_STORE_LAYOUTS=4ULL",
            "-DNCCL_EP_CUTE_STORE_DISPATCH_TYPES=1ULL",
            "-DNCCL_EP_CUTE_STORE_RETURN_TYPES=1ULL",
            "-DNCCL_EP_CUTE_STORE_DISPATCH_RECIPES=1ULL",
            "-DNCCL_EP_CUTE_STORE_COMBINE_RECIPES=1ULL",
            "-DNCCL_EP_CUTE_STORE_WEIGHT_TYPES=5ULL",
        ])
        self.assertEqual(store_defines([], ["fp32"]), ["-DNCCL_EP_CUTE_STORE_WEIGHT_TYPES=4ULL"])
        other = replace(variant, layout=ep.Layout.EXPERT_MAJOR, dispatch_row_type=ep.DevRowType.FP8,
                        combine_row_type=ep.DevRowType.FP32, dispatch_quant=ep.DispatchQuantizationRecipe.FWD)
        self.assertEqual(store_defines([other, variant], ["bf16"]), [
            "-DNCCL_EP_CUTE_STORE_LAYOUTS=6ULL",
            "-DNCCL_EP_CUTE_STORE_DISPATCH_TYPES=9ULL",
            "-DNCCL_EP_CUTE_STORE_RETURN_TYPES=5ULL",
            "-DNCCL_EP_CUTE_STORE_DISPATCH_RECIPES=3ULL",
            "-DNCCL_EP_CUTE_STORE_COMBINE_RECIPES=1ULL",
            "-DNCCL_EP_CUTE_STORE_WEIGHT_TYPES=1ULL",
        ])
        self.assertEqual(recv_define("outputs", "none"), ["-DNCCL_EP_DEV_RECV_OUTPUTS=0"])
        self.assertEqual(recv_define("outputs", "tiles"), [
            "-DNCCL_EP_DEV_RECV_OUTPUTS=(NCCL_EP_DEV_RECV_OUTPUTS_TILES)",
        ])
        handle = DeviceHandle(0x1000, hidden=64, topk=1, routing_bits=32, recv_out_policies="indexed")
        self.assertEqual(handle.recv_out_policies, ("indexed",))

    def test_placement_uses_native_barrier_limit(self):
        self.assertEqual(warp_group_of(ep.WarpGroupConfig(first_warp=1, num_warps=1, barrier_base=15)), (1, 1, 15))
        with self.assertRaises(ValueError):
            warp_group_of((1, 1, 16))

    def test_headers_require_the_paired_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            loaded = root / "loaded.so"
            loaded.write_bytes(b"NCCL EP runtime")
            packaged = root / "lib/cu13/libnccl_ep.so.0"
            packaged.parent.mkdir(parents=True)
            with patch.object(ep, "get_lib_path", return_value=loaded):
                with self.assertRaisesRegex(ValueError, "does not contain the loaded libnccl_ep"):
                    installed_library(root)
                packaged.write_bytes(b"Different build")
                with self.assertRaisesRegex(ValueError, "does not contain the loaded libnccl_ep"):
                    installed_library(root)
                packaged.write_bytes(loaded.read_bytes())
                self.assertEqual(installed_library(root), loaded.resolve())

    def test_prepared_view_cannot_reinterpret_rows(self):
        info = SimpleNamespace(
            has_fabric_peers=False, recv_out_policy=ep.RecvOutPolicy.CONTIGUOUS, recv_tile_tokens=0,
            dispatch_quant=ep.DispatchQuantizationRecipe.NONE, dispatch_in_datatype=NcclDataType.BFLOAT16,
            return_in_datatype=NcclDataType.BFLOAT16, hidden=64, topk=1, routing_index_bytes=4,
        )
        with self.assertRaisesRegex(ValueError, "requires return_datatype"):
            DeviceHandle._from_info(4096, info, return_datatype=NcclDataType.FLOAT32)

    def test_prebuilt_selection_covers_inferred_key_on_the_compile_target(self):
        from nccl.ep.cute import jit

        with TemporaryDirectory() as directory:
            root = Path(directory)
            include = root / "include"
            for name in ("nccl_ep.h", "nccl_ep_device.h", "nccl_ep_device.cuh", "nccl_ep/device_api/handle.cuh"):
                header = include / name
                header.parent.mkdir(parents=True, exist_ok=True)
                header.write_text("#define NCCL_EP_MAJOR 1\n#define NCCL_EP_MINOR 2\n#define NCCL_EP_PATCH 3\n")
            library = root / "lib/libnccl_ep.so"
            library.parent.mkdir()
            library.write_bytes(b"lib")
            bitcode = root / "device.bc"
            bitcode.write_bytes(b"IR")
            output = root / "cute_bundles"
            for target in ("sm_90", "sm_100"):
                package_cute_bundle(include_dir=include, library_path=library, traffic_bitcode=bitcode,
                                    traffic_nvlink_bitcode=bitcode, control_bitcode=bitcode, output_root=output,
                                    hidden=64, topk=1, routing_bits=32, compiler_target=target, handle_bytes=128)
            variant = DevVariant(layout=ep.Layout.RANK_MAJOR, dispatch_algo=ep.DevDispatchAlgo.GENERAL,
                                 combine_algo=ep.DevCombineAlgo.GENERAL, dispatch_row_type=ep.DevRowType.BF16,
                                 combine_row_type=ep.DevRowType.BF16)
            handle = DeviceHandle(4096, hidden=64, topk=1, routing_bits=32, variants=(variant,),
                                  recv_out_policies="indexed")
            inferred = SimpleNamespace(key=handle.key, _explicit_capabilities=frozenset())
            with patch.dict("os.environ", {"NCCL_EP_HOME": str(root), "NCCL_EP_CUTE_BUNDLES": str(output)}), \
                    patch.object(ep, "get_lib_path", return_value=library), \
                    patch.object(jit, "_execution_target", return_value="sm_90a") as target:
                self.assertEqual(resolve_bundle(inferred).compiler_target, "sm_90")
                target.return_value = "sm_100"
                self.assertEqual(resolve_bundle(inferred).compiler_target, "sm_100")
                with self.assertRaisesRegex(ValueError, "does not cover"):
                    resolve_bundle(handle)

    def test_expert_mask_shares_the_handle_control_bundle(self):
        try:
            from cutlass._mlir import ir
            from cutlass._mlir.dialects import func
        except ModuleNotFoundError as error:
            if error.name != "cutlass":
                raise
            self.skipTest("requires the CuTe DSL")

        from nccl.ep.cute.handle_operations import _MASK_SYMBOL, _bitcode, _link_source

        with ir.Context(), ir.Location.unknown():
            module = ir.Module.create()
            first = _bitcode("/first/control.bc")
            second = _bitcode("/second/control.bc")
            links = "link-libraries"
            with ir.InsertionPoint(module.body):
                module.operation.attributes[links] = ir.ArrayAttr.get([ir.StringAttr.get(first.path)])
                func.FuncOp(_MASK_SYMBOL, ([], []))
                self.assertEqual(_link_source(second, "ncclEpIrReturnInBase"), second)
                self.assertEqual(len(module.operation.attributes[links]), 0)

                module.operation.attributes[links] = ir.ArrayAttr.get([ir.StringAttr.get(second.path)])
                func.FuncOp("ncclEpIrReturnInBase", ([], []))
                self.assertEqual(_link_source(first, _MASK_SYMBOL), second)
                with self.assertRaisesRegex(ValueError, "cannot link different NCCL EP control bundles"):
                    _link_source(first, "ncclEpIrTryRecvExpert")
