# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only execution of the production CI functions with a mocked launcher.

The fixtures verify shell control flow and coverage selection, not GPU results.
"""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci/run_nccl_m2n_mpi_tests.sh"


def shell_function(name):
    match = re.search(r"^" + name + r"\(\) \{\n.*?^\}", SCRIPT.read_text(), re.M | re.S)
    if match is None:
        raise AssertionError("Missing production function: " + name)
    return match.group()


class MpiCiCoverage(unittest.TestCase):
    def run_shell(self, code, **extra):
        with tempfile.TemporaryDirectory(prefix="m2n-ci-shell-") as directory:
            env = dict(os.environ, TMPDIR=directory, **extra)
            return subprocess.run(["bash", "-c", "set -euo pipefail\n" + code],
                                  env=env, text=True, capture_output=True, timeout=30)

    def test_negative_assertion_rejects_host_and_accepts_device(self):
        check = shell_function("requireNoHostDispatch")
        for message, expected in [("pack-dispatch: api=window backend=DEVICE", 0),
                                  ("pack-host: rank=0 mode=sr-ag", 1),
                                  ("pack-host: rank=0 mode=direct-sr", 1)]:
            code = check + '\nlog=$(mktemp)\nprintf "%s\\n" "$MESSAGE" > "$log"\n'
            result = self.run_shell(code + 'requireNoHostDispatch "$log"\necho REACHED\n', MESSAGE=message)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            self.assertEqual("REACHED" in result.stdout, expected == 0)

    def test_old_negation_did_not_enforce_failure(self):
        result = self.run_shell("! true\necho REACHED\n")
        self.assertEqual(result.returncode, 0)
        self.assertIn("REACHED", result.stdout)

    def test_multidim_matrix_is_complete(self):
        mock = r'''
runMultiDimCase() {
  printf '%s %s %s %s %s %s\n' "$NCCL_RESHARD_COPY_ALGORITHM" "$NCCL_RESHARD_ALGORITHM" \
    "$NCCL_RESHARD_LB_MODE" "$1" "$2" "$3"
}
'''
        result = self.run_shell(mock + shell_function("runHostMultiDimCoverage") + "\nrunHostMultiDimCoverage\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {f"PACK_HOST RING NODE_AWARE {api} {grouped} {nonblocking}"
                    for api in ["default", "window"] for grouped in [0, 1] for nonblocking in [0, 1]
                    if grouped or nonblocking}
        self.assertEqual(set(result.stdout.splitlines()), expected)
        self.assertEqual(len(result.stdout.splitlines()), 6)

    def test_basic_matrix_requires_both_routes_and_passing_cases(self):
        mock = r'''
binary=basic_api_test_mpi
expectedRanks=8
runMpiProgram() {
  local log="$2"
  shift 2
  [[ "$*" == '--algorithm all --api all --copy-algorithm pack_host --lb-mode uniform --gtest_filter=Matrix/BasicApiMpiTest.*' ]] || return 91
  printf 'worldSize=8, devices=8,\n' > "$log"
  if [[ "$OMIT" != passed ]]; then printf '[  PASSED  ] 5 tests.\n' >> "$log"; fi
  if [[ "$OMIT" != host ]]; then printf 'pack-host: mode=sr-ag\n' >> "$log"; fi
  if [[ "$OMIT" != window ]]; then printf 'pack-dispatch: api=window backend=DEVICE\n' >> "$log"; fi
}
'''
        for omit in ["none", "passed", "host", "window"]:
            result = self.run_shell(mock + shell_function("runHostBasicApiCoverage") +
                                    "\nrunHostBasicApiCoverage\n", OMIT=omit)
            self.assertEqual(result.returncode, 0 if omit == "none" else 1,
                             result.stdout + result.stderr)

    def test_real_multidim_reader_rejects_wrong_or_missing_route(self):
        mock = r'''
expectedRanks=8
multiDimBinary=multi_dim_test_mpi
NCCL_RESHARD_ALGORITHM=RING
NCCL_RESHARD_LB_MODE=NODE_AWARE
runMpiProgram() {
  local log="$2" api=default grouped=0 nonblocking=0
  shift 2
  while [[ $# -gt 0 ]]; do
    case "$1" in --window) api=window;; --grouped) grouped=1;; --nonblocking) nonblocking=1;; esac
    shift
  done
  printf 'MULTI_DIM_GPU_PASS cases=356 api=%s grouped=%s nonblocking=%s src=2x2 dst=2x2\n' \
    "$api" "$grouped" "$nonblocking" > "$log"
  if [[ "$ROUTE" == both || "$ROUTE" == host ]]; then printf 'pack-host: mode=sr-ag\n' >> "$log"; fi
  if [[ "$ROUTE" == both || "$ROUTE" == window ]]; then printf 'pack-dispatch: api=window backend=DEVICE\n' >> "$log"; fi
}
'''
        functions = shell_function("requireNoHostDispatch") + "\n" + shell_function("runMultiDimCase")
        for route in ["host", "window", "both", "none"]:
            for api in ["default", "window"]:
                result = self.run_shell(mock + functions +
                                        f"\nNCCL_RESHARD_COPY_ALGORITHM=PACK_HOST runMultiDimCase {api} 1 1\n",
                                        ROUTE=route)
                passed = route in ["host", "both"] if api == "default" else route == "window"
                self.assertEqual(result.returncode, 0 if passed else 1, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
