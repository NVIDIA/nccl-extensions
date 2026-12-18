// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fstream>
#include <stdexcept>
#include <string>

// CUDA ordinals are process-local. A launcher may expose one assigned GPU,
// or all GPUs while the benchmark uses only a subset of them.
inline int modelBenchSelectDevice(int localRank, int visibleDevices) {
  if (localRank < 0 || visibleDevices < 1 || (visibleDevices > 1 && localRank >= visibleDevices)) {
    throw std::runtime_error("invalid local rank/visible GPU mapping");
  }
  return visibleDevices == 1 ? 0 : localRank;
}

template <typename Record>
void modelBenchWriteMetrics(const std::string& path, const Record& record) {
  std::ofstream output;
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output.open(path);
  output << record.dump(2) << '\n';
  output.flush();
  output.close();
}
