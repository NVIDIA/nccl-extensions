#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
test_build=$(mktemp -d "${TMPDIR:-/tmp}/m2n-metadata.XXXXXX")
trap 'rm -rf "$test_build"' EXIT
compiler=${CXX:-c++}
flags=(-std=c++17 -Wall -Wextra -Werror -pedantic -g)
if [[ -n ${CXXFLAGS:-} ]]; then
  read -r -a extra_flags <<< "$CXXFLAGS"
  flags+=("${extra_flags[@]}")
fi
if [[ ${SANITIZE:-0} == 1 ]]; then
  flags+=(-fsanitize=address,undefined -fno-omit-frame-pointer)
fi
"$compiler" "${flags[@]}" -I"$root/src" \
  "$root/src/m2n_tensor_directory.cc" "$root/tests/metadata_test.cc" \
  -o "$test_build/metadata_test"
"$test_build/metadata_test"
