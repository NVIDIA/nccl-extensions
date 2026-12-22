# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for ``nccl.m2n.Config.timeout_ms``.

``config.py`` is loaded by path against a stub binding module, so the compiled
extension is not needed and no other test sees the stub.
"""

from __future__ import annotations

import importlib.util
import numbers  # noqa: F401  # imported outside the patched sys.modules, so config.py and numpy share it
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

CONFIG_PATH = Path(__file__).resolve().parents[2] / "nccl" / "m2n" / "config.py"


class _StubBindingConfig:
    """Stands in for the raw ``ncclM2nConfig_t`` wrapper: unset fields stay absent."""


def _load_config_module() -> types.ModuleType:
    bindings = types.ModuleType("nccl._extensions.bindings")
    stub = types.ModuleType("nccl._extensions.bindings.nccl_m2n")
    stub.Config = _StubBindingConfig
    bindings.nccl_m2n = stub
    stubs = {
        "nccl": types.ModuleType("nccl"),
        "nccl._extensions": types.ModuleType("nccl._extensions"),
        "nccl._extensions.bindings": bindings,
        "nccl._extensions.bindings.nccl_m2n": stub,
    }
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("_m2n_config_under_test", CONFIG_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclass looks its module up here
        spec.loader.exec_module(module)
    return module


class M2nConfigTimeoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.Config = _load_config_module().Config

    def test_default_leaves_timeout_unset(self) -> None:
        # None inherits NCCL_M2N_TIMEOUT_MS: the binding must not carry a value, and the config
        # keeps the binding's default (version-2) ABI.
        binding = self.Config().to_binding()
        self.assertFalse(hasattr(binding, "timeoutMs"))
        self.assertFalse(hasattr(binding, "version"))

    def test_value_is_forwarded(self) -> None:
        binding = self.Config(timeout_ms=1500).to_binding()
        self.assertEqual(1500, binding.timeoutMs)
        # The library reads timeoutMs only from config version 3.
        self.assertEqual(3, binding.version)

    def test_zero_disables_and_is_forwarded(self) -> None:
        # 0 means "no timeout for this handle", which differs from None.
        binding = self.Config(timeout_ms=0).to_binding()
        self.assertEqual(0, binding.timeoutMs)
        self.assertEqual(3, binding.version)

    def test_negative_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.Config(timeout_ms=-1)

    def test_int32_range(self) -> None:
        # The C field is a 32-bit int: a larger value must fail here, not in the binding.
        self.assertEqual(2**31 - 1, self.Config(timeout_ms=2**31 - 1).to_binding().timeoutMs)
        with self.assertRaises(ValueError):
            self.Config(timeout_ms=2**31)

    def test_numpy_integer_is_accepted(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")
        self.assertEqual(1500, self.Config(timeout_ms=np.int64(1500)).to_binding().timeoutMs)
        with self.assertRaises(ValueError):
            self.Config(timeout_ms=np.int64(2**31))

    def test_non_int_is_rejected(self) -> None:
        # 0.5 would truncate to 0 and silently disable the timeout.
        for value in (0.5, 1500.0, True, "1500"):
            with self.assertRaises(ValueError, msg=repr(value)):
                self.Config(timeout_ms=value)


if __name__ == "__main__":
    unittest.main()
