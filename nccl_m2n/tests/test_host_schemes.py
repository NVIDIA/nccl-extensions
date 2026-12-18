# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only native NCCL plan/transport regression tests; not GPU validation."""
import itertools
import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests/host_schemes"


class HostSchemesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if not compiler:
            raise unittest.SkipTest("C++17 compiler unavailable")
        cls.tmp = tempfile.TemporaryDirectory(prefix="nccl-host-cpu-")
        cls.build = pathlib.Path(cls.tmp.name)
        flags = [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1",
                 "-I"+str(ROOT / "benchmarks"), "-I"+str(ROOT / "third_party")]
        for source in ("planner_probe", "transport_test"):
            subprocess.run(flags + ["-I"+str(TESTS / "stubs"), str(TESTS / (source+".cc")),
                                    "-o", str(cls.build / source)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def probe(self, shape, src, dst, scheme="striped", success=True):
        result = subprocess.run([str(self.build / "planner_probe")],
                                input=json.dumps(dict(shape=shape, src=src, dst=dst, scheme=scheme, element=2)),
                                text=True, capture_output=True, timeout=30)
        if not success:
            self.assertNotEqual(result.returncode, 0)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_production_transport_byte_validation_with_cpu_spies(self):
        result = subprocess.run([str(self.build / "transport_test")], text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertIn("CPU_STUB_TRANSPORT=PASS", result.stdout)

    def test_small_geometry_exact_coverage_and_copy_offsets(self):
        for scheme in ("striped", "rep0"):
            result = self.probe([16, 12], [2, 3, 1], [4, 2, 0], scheme)
            seen = set()
            for source, receiver, region in result["transfers"]:
                self.assertLess(source, 6)
                for coordinate in itertools.product(*(range(a, b) for a, b in region)):
                    key = (receiver, coordinate)
                    self.assertNotIn(key, seen)
                    seen.add(key)
            for rank, row in enumerate(result["ranks"]):
                if rank >= 6:
                    expected = row["stripe_bytes"] if scheme == "striped" else row["destination_bytes"] if rank < 8 else 0
                    self.assertEqual(sum(key[0] == rank for key in seen)*2, expected)
                for side in ("sends", "receives"):
                    for op in row[side]:
                        pw, ph, x, y, z, w, h, d = op["box"]
                        self.assertEqual((z*ph+y)*pw+x, op["linear"]*2)
                        self.assertEqual(w*h*d, op["bytes"])

    def test_qwen_both_ffn_directions_dp1_dp2_dp4_dp8_dp16(self):
        for shape, axis in (([128, 1536, 4096], 1), ([128, 4096, 1536], 2)):
            for dp in (1, 2, 4, 8, 16):
                for scheme in ("striped", "rep0"):
                    with self.subTest(shape=shape, dp=dp, scheme=scheme):
                        result = self.probe(shape, [1, 16, 0], [dp, 8, axis], scheme)
                        total = 128*1536*4096*2
                        self.assertEqual(sum(op["bytes"] for row in result["ranks"] for op in row["sends"]), total)
                        self.assertEqual(sum(op["bytes"] for row in result["ranks"] for op in row["receives"]), total)
                        for row in result["ranks"][16:]:
                            if scheme == "striped":
                                self.assertTrue(all(op["contiguous"] for op in row["receives"]))
                                self.assertEqual(sum(op["bytes"] for op in row["receives"]), row["stripe_bytes"])
                                self.assertEqual(row["stripe_bytes"], total//8//dp)

    def test_unsupported_layouts_fail_without_fallback(self):
        self.assertIn("dim0", self.probe([6, 8], [1, 2, 0], [4, 2, 1], success=False))
        self.assertIn("divisible", self.probe([16, 10], [1, 3, 1], [4, 2, 0], success=False))
        self.assertIn("stage both", self.probe([16, 12, 12], [1, 3, 1], [4, 3, 2], success=False))
        self.assertIn("invalid", self.probe([16, 8], [0, 2, 0], [4, 2, 1], success=False))

    def test_cli_and_m2n_default_remain_separate(self):
        source = (ROOT / "benchmarks/reshard_model_bench.cu").read_text()
        self.assertIn('const char* schemeName = "m2n";', source)
        self.assertIn('{"nccl-sr-ag", "nccl-sr-ag"}', source)
        self.assertIn('{"nccl-sr-bcast", "nccl-sr-bcast"}', source)
        self.assertIn('if (!hostNccl)', source)
        self.assertIn('if (hostNccl && (apiMode != ReshardApiMode::Default || copyAlgorithm != nullptr))', source)


if __name__ == "__main__":
    unittest.main()
