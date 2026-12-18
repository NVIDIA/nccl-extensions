# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of the production benchmark mapping and export helpers."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ModelBenchSupport(unittest.TestCase):
    def test_reporting_schema(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "benchmarks/reshard_model_bench.cu").read_text()
        self.assertNotIn('"pack_backend"', source)
        self.assertIn('{"copy_algorithm", hostNccl ? json(nullptr) : json(benchResolvedCopyAlgorithm())}', source)
        self.assertIn('"window_pack_fallback"', source)

    def test_mapping_and_export(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="m2n-modelbench-cpu-") as directory:
            binary = str(Path(directory) / "test")
            subprocess.run([shutil.which("c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I" + str(root / "benchmarks"), str(root / "tests/model_bench_support_test.cc"),
                            "-o", binary], check=True)
            result = subprocess.run([binary, directory], text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("MODEL_BENCH_SUPPORT_CPU=PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
