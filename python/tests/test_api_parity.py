# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks that generated bindings and public facades stay in sync."""

from __future__ import annotations

import unittest
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import nccl.ep as ep
from nccl._extensions.bindings import nccl_ep as ep_bindings
from nccl.core.typing import NcclDataType, NcclInvalid


class EpApiParityTest(unittest.TestCase):
    def test_group_timeout_facade(self) -> None:
        group = ep.Group(0x2000)
        with patch.object(ep_bindings, "group_set_timeout") as setter:
            for timeout_ns in (0, 123456, 1_800_000_000_000):
                group.set_timeout_ns(timeout_ns)
                setter.assert_called_with(group.ptr, timeout_ns)
        with patch.object(ep_bindings, "group_get_timeout", return_value=123456) as getter:
            self.assertEqual(group.get_timeout_ns(), 123456)
            getter.assert_called_once_with(group.ptr)
        invalid_group = ep.Group(0)
        with self.assertRaises(NcclInvalid):
            invalid_group.set_timeout_ns(1)
        with self.assertRaises(NcclInvalid):
            invalid_group.get_timeout_ns()

    def test_public_enums_match_generated_bindings(self) -> None:
        enum_pairs = (
            (ep.Algorithm, ep_bindings.Algorithm, {}),
            (ep.Layout, ep_bindings.Layout, {}),
            (
                ep.PassDir,
                ep_bindings.PassDir,
                {"FWD_PASS": "FWD", "BWD_PASS": "BWD"},
            ),
            (
                ep.OverflowPolicy,
                ep_bindings.OverflowPolicy,
                {
                    "OVERFLOW_AUTO": "AUTO",
                    "OVERFLOW_TRAP": "TRAP",
                    "OVERFLOW_DROP": "DROP",
                },
            ),
            (
                ep.ZeroCopyMode,
                ep_bindings.ZeroCopyMode,
                {
                    "ZERO_COPY_AUTO": "AUTO",
                    "ZERO_COPY_OFF": "OFF",
                    "ZERO_COPY_ON": "ON",
                },
            ),
            (ep.HtFlow, ep_bindings.HtFlow, {}),
            (
                ep.MetaExchangePolicy,
                ep_bindings.MetaExchangePolicy,
                {
                    "META_EXCHANGE_AUTO": "AUTO",
                    "META_EXCHANGE_REQUIRE_FUSED": "REQUIRE_FUSED",
                    "META_EXCHANGE_FORCE_SCAN": "FORCE_SCAN",
                },
            ),
            (
                ep.ElasticityMode,
                ep_bindings.ElasticityMode,
                {"ELASTICITY_OFF": "OFF", "ELASTICITY_ON": "ON"},
            ),
            (
                ep.ExpertIdKind,
                ep_bindings.ExpertIdKind,
                {
                    "EXPERT_ID_AUTO": "AUTO",
                    "EXPERT_ID_LOCAL": "LOCAL",
                    "EXPERT_ID_GLOBAL": "GLOBAL",
                },
            ),
            (
                ep.DispatchQuantizationRecipe,
                ep_bindings.DispQuant,
                {},
            ),
            (
                ep.CombineQuantizationRecipe,
                ep_bindings.CombQuant,
                {},
            ),
        )

        for public, generated, aliases in enum_pairs:
            with self.subTest(public=public.__name__):
                generated_to_public = {
                    name: aliases.get(name, name) for name in generated.__members__
                }
                self.assertEqual(
                    set(public.__members__), set(generated_to_public.values())
                )
                for generated_name, public_name in generated_to_public.items():
                    self.assertEqual(
                        int(public[public_name]), int(generated[generated_name])
                    )

    def test_facade_dataclass_fields_exist_in_generated_structs(self) -> None:
        facade_pairs = (
            (ep.AllocConfig, ep_bindings.AllocConfig),
            (ep.GroupConfig, ep_bindings.GroupConfig),
            (ep.GroupPrepareResizeConfig, ep_bindings.GroupPrepareResizeConfig),
            (ep.GroupFinishResizeConfig, ep_bindings.GroupFinishResizeConfig),
            (ep.GroupLeaveConfig, ep_bindings.GroupLeaveConfig),
            (ep.HandleConfig, ep_bindings.HandleConfig),
            (ep.HandleState, ep_bindings.HandleState),
            (ep.DispatchConfig, ep_bindings.DispatchConfig),
            (ep.CombineConfig, ep_bindings.CombineConfig),
            (ep.LayoutInfo, ep_bindings.LayoutInfo),
            (ep.DispatchInputs, ep_bindings.DispatchInputs),
            (ep.DispatchOutputs, ep_bindings.DispatchOutputs),
            (ep.CombineInputs, ep_bindings.CombineInputs),
            (ep.CombineOutputs, ep_bindings.CombineOutputs),
            (ep.Signal, ep_bindings.Signal),
        )

        for facade, generated in facade_pairs:
            with self.subTest(facade=facade.__name__):
                missing = [
                    field.metadata.get("lowpp", field.name)
                    for field in fields(facade)
                    if not hasattr(
                        generated, field.metadata.get("lowpp", field.name)
                    )
                ]
                self.assertEqual(missing, [])

        state = ep.HandleState(
            num_tokens=8,
            num_topk=2,
            topk_idx_datatype=NcclDataType.INT32,
        )
        self.assertEqual(state._lowpp.num_tokens, 8)
        self.assertEqual(state._lowpp.num_topk, 2)
        self.assertEqual(
            int(state._lowpp.topk_idx_datatype), int(NcclDataType.INT32)
        )

    def test_current_ep_entry_points_are_generated(self) -> None:
        required = {
            "get_version",
            "tensor_alloc",
            "tensor_destroy",
            "create_group",
            "group_destroy",
            "group_prepare_resize",
            "group_finish_resize",
            "group_leave",
            "group_join",
            "handle_mem_size",
            "init_handle",
            "import_handle",
            "update_handle",
            "create_handle",
            "handle_destroy",
            "dispatch",
            "combine",
            "complete",
            "mask_query",
            "mask_update",
            "mask_clean",
            "get_async_error",
            "error_clear",
        }
        self.assertEqual(
            {name for name in required if not hasattr(ep_bindings, name)}, set()
        )

    def test_split_handle_facade_forwards_and_anchors_memory(self) -> None:
        group = ep.Group(0x1000)
        config = ep.HandleConfig(dispatch_output_per_expert_alignment=8)
        handle_mem = SimpleNamespace(ptr=0x2000)
        state = ep.HandleState(
            num_tokens=8,
            num_topk=2,
            topk_idx_datatype=NcclDataType.INT32,
        )

        with patch.object(ep_bindings, "handle_mem_size", return_value=4096) as call:
            self.assertEqual(
                group.handle_mem_size(
                    ep.Layout.EXPERT_MAJOR, config=config, num_topk=2
                ),
                4096,
            )
            call.assert_called_once_with(
                group.ptr,
                int(ep.Layout.EXPERT_MAJOR),
                config._lowpp.ptr,
                2,
            )

        with patch.object(ep_bindings, "init_handle", return_value=0x3000) as call:
            handle = group.init_handle(
                ep.Layout.EXPERT_MAJOR,
                config=config,
                num_topk=2,
                handle_mem=handle_mem,
            )
            self.assertIs(handle._handle_mem, handle_mem)
            call.assert_called_once_with(
                group.ptr,
                int(ep.Layout.EXPERT_MAJOR),
                config._lowpp.ptr,
                2,
                handle_mem.ptr,
            )

        with patch.object(ep_bindings, "import_handle", return_value=0x4000) as call:
            imported = group.import_handle(
                ep.Layout.EXPERT_MAJOR,
                state,
                handle_mem,
                config=config,
            )
            self.assertIs(imported._handle_mem, handle_mem)
            call.assert_called_once_with(
                group.ptr,
                int(ep.Layout.EXPERT_MAJOR),
                config._lowpp.ptr,
                state._lowpp.ptr,
                handle_mem.ptr,
            )

    def test_mask_facade_forwards_caller_owned_buffers(self) -> None:
        config = ep.GroupConfig(enable_mask=True)
        comm = SimpleNamespace(ptr=0x1000, nranks=4)
        with patch.object(ep_bindings, "create_group", return_value=0x2000):
            group = ep.Group.create(comm, config)
        output = ep.Tensor(0x3000, dtype=NcclDataType.INT32, shape=(4,))
        mask = np.array([1, 1, 0, 1], dtype=np.int32)
        with patch.object(ep_bindings, "mask_query") as call:
            self.assertIsNone(group.mask_query(output, stream=0x4000))
            call.assert_called_once_with(group.ptr, output.data, 0x4000)
        with patch.object(ep_bindings, "mask_update") as call:
            group.mask_update(mask, stream=0x4000)
            call.assert_called_once_with(group.ptr, mask.ctypes.data, 0x4000)
        with patch.object(ep_bindings, "mask_clean") as call:
            group.mask_clean(stream=0x4000)
            call.assert_called_once_with(group.ptr, 0x4000)
        with patch.object(ep_bindings, "get_async_error", return_value=1) as call:
            self.assertEqual(group.get_async_error(), 1)
            call.assert_called_once_with(group.ptr)
        with patch.object(ep_bindings, "error_clear") as call:
            group.error_clear()
            call.assert_called_once_with(group.ptr)

    def test_mask_facade_rejects_invalid_buffers_and_groups(self) -> None:
        config = ep.GroupConfig(enable_mask=True)
        comm = SimpleNamespace(ptr=0x1000, nranks=4)
        with patch.object(ep_bindings, "create_group", return_value=0x2000):
            group = ep.Group.create(comm, config)
        invalid_masks = (
            [1, 1, 0, 1],
            np.ones(4, dtype=np.int64),
            np.ones(3, dtype=np.int32),
            np.ones((2, 2), dtype=np.int32),
            np.ones(8, dtype=np.int32)[::2],
            np.array([1, 1, 2, 1], dtype=np.int32),
        )
        with patch.object(ep_bindings, "mask_update") as call:
            for mask in invalid_masks:
                with self.subTest(mask=mask), self.assertRaises(NcclInvalid):
                    group.mask_update(mask, stream=0)
            call.assert_not_called()
        with patch.object(ep_bindings, "mask_query") as call:
            for dtype, shape, ptr in (
                (NcclDataType.INT64, (4,), 0x3000),
                (NcclDataType.INT32, (3,), 0x3000),
                (NcclDataType.INT32, (2, 2), 0x3000),
                (NcclDataType.INT32, (4,), 0),
            ):
                output = ep.Tensor(ptr, dtype=dtype, shape=shape)
                with self.subTest(dtype=dtype, shape=shape, ptr=ptr):
                    with self.assertRaises(NcclInvalid):
                        group.mask_query(output, stream=0)
            call.assert_not_called()
        for invalid_group in (ep.Group(0), ep.Group(0x1000)):
            with self.assertRaises(NcclInvalid):
                invalid_group.get_async_error()
        with patch.object(ep_bindings, "create_group", return_value=0x2000):
            for invalid_config in (
                ep.GroupConfig(),
                ep.GroupConfig(enable_mask=True, algorithm=ep.Algorithm.HIGH_THROUGHPUT),
            ):
                invalid_group = ep.Group.create(SimpleNamespace(ptr=0x1000), invalid_config)
                with self.assertRaises(NcclInvalid):
                    invalid_group.get_async_error()

    def test_group_config_bwd_sms_round_trip(self) -> None:
        dispatch_bwd = 24
        combine_bwd = 40
        config = ep.GroupConfig(
            dispatch_bwd_num_sms=dispatch_bwd,
            combine_bwd_num_sms=combine_bwd,
        )

        # Facade field and Cython property read the same value.
        self.assertEqual(config.dispatch_bwd_num_sms, dispatch_bwd)
        self.assertEqual(config.combine_bwd_num_sms, combine_bwd)
        self.assertEqual(config._lowpp.dispatch_bwd_num_sms, dispatch_bwd)
        self.assertEqual(config._lowpp.combine_bwd_num_sms, combine_bwd)

    def test_signal_fields_bind_by_address(self) -> None:
        signal = ep.Signal(tile_rows=128)
        outputs = ep.DispatchOutputs(dispatch_signal=signal)
        inputs = ep.CombineInputs(combine_signal=signal)

        self.assertEqual(signal._lowpp.tile_rows, 128)
        self.assertEqual(signal._lowpp.tile_cols, 0)
        self.assertEqual(outputs._lowpp.dispatch_signal, signal._lowpp.ptr)
        self.assertEqual(inputs._lowpp.combine_signal, signal._lowpp.ptr)
        self.assertEqual(ep.DispatchOutputs()._lowpp.dispatch_signal, 0)
        self.assertEqual(ep.CombineInputs()._lowpp.combine_signal, 0)

    def test_membership_facade_forwards_comm_and_sizes_mask_for_capacity(self) -> None:
        config = ep.GroupConfig(
            enable_mask=True, elasticity_mode=ep.ElasticityMode.ON, max_num_ranks=8
        )
        self.assertEqual(config._lowpp.elasticity_mode, ep.ElasticityMode.ON)
        self.assertEqual(config._lowpp.max_num_ranks, 8)
        comm_a = SimpleNamespace(ptr=0x1000, nranks=4)
        comm_b = SimpleNamespace(ptr=0x5000, nranks=6)

        with patch.object(ep_bindings, "create_group", return_value=0x2000):
            group = ep.Group.create(comm_a, config)
        self.assertEqual(group._mask_num_ranks, 8)
        with patch.object(ep_bindings, "group_prepare_resize") as call:
            group.prepare_resize(comm_b)
            call.assert_called_once_with(group.ptr, comm_b.ptr, 0)
        default_prepare_resize = ep.GroupPrepareResizeConfig()
        self.assertEqual(
            default_prepare_resize._lowpp.size_,
            ep_bindings.group_prepare_resize_config_dtype.itemsize,
        )
        self.assertEqual(default_prepare_resize._lowpp.magic, 0xC00FFFEE)
        with patch.object(ep_bindings, "group_prepare_resize") as call:
            group.prepare_resize(comm_b, config=default_prepare_resize)
            call.assert_called_once_with(
                group.ptr, comm_b.ptr, default_prepare_resize._lowpp.ptr
            )
        with patch.object(ep_bindings, "group_finish_resize") as call:
            group.finish_resize(stream=0x4000)
            call.assert_called_once_with(group.ptr, 0, 0x4000)
        default_finish_resize = ep.GroupFinishResizeConfig()
        self.assertEqual(
            default_finish_resize._lowpp.size_, ep_bindings.group_finish_resize_config_dtype.itemsize
        )
        self.assertEqual(default_finish_resize._lowpp.magic, 0xC00FFFEE)
        with patch.object(ep_bindings, "group_finish_resize") as call:
            group.finish_resize(config=default_finish_resize, stream=0x4000)
            call.assert_called_once_with(group.ptr, default_finish_resize._lowpp.ptr, 0x4000)
        with patch.object(ep_bindings, "group_leave") as call:
            group.leave(stream=0x4000)
            call.assert_called_once_with(group.ptr, 0, 0x4000)
        default_leave = ep.GroupLeaveConfig()
        self.assertEqual(default_leave._lowpp.size_, ep_bindings.group_leave_config_dtype.itemsize)
        self.assertEqual(default_leave._lowpp.magic, 0xC00FFFEE)
        with patch.object(ep_bindings, "group_leave") as call:
            group.leave(config=default_leave, stream=0x4000)
            call.assert_called_once_with(group.ptr, default_leave._lowpp.ptr, 0x4000)

        with patch.object(ep_bindings, "group_join", return_value=0x6000) as call:
            joiner = ep.Group.join(comm_b, config)
            call.assert_called_once_with(comm_b.ptr, config._lowpp.ptr)
        self.assertEqual(joiner.ptr, 0x6000)
        self.assertEqual(joiner._mask_num_ranks, 8)

    def test_from_buffer_preserves_exporter_mutability(self) -> None:
        lowpp_type = ep_bindings.HandleConfig
        dtype = ep_bindings.handle_config_dtype
        field_name = "dispatch_output_per_expert_alignment"
        value = 8

        writable = lowpp_type.from_buffer(bytearray(dtype.itemsize))
        setattr(writable, field_name, value)
        self.assertEqual(getattr(writable, field_name), value)

        readonly = lowpp_type.from_buffer(bytes(dtype.itemsize))
        with self.assertRaisesRegex(ValueError, "read-only"):
            setattr(readonly, field_name, value)


if __name__ == "__main__":
    unittest.main()
