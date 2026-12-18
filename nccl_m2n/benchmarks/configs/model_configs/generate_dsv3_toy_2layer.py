#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE.txt for more license information.

"""Generate dsv3-toy-2layer.model.json from dsv3-toy.model.json.

The toy manifest has one layer, so a pipeline-parallel trainer leaves every
stage after the first without parameters. Repeating layer 0 as layer 1 gives
each stage of a two-stage trainer its own parameters.

Usage: generate_dsv3_toy_2layer.py dsv3-toy.model.json dsv3-toy-2layer.model.json
"""

import argparse
import json
from pathlib import Path

LAYER0 = "model.layers.0."
LAYER1 = "model.layers.1."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    base = json.loads(args.source.read_text())
    manifest = dict(base)
    for name, tensor in base.items():
        if not name.startswith(LAYER0):
            raise SystemExit(f"unexpected tensor outside layer 0: {name}")
        manifest[LAYER1 + name[len(LAYER0) :]] = tensor
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
