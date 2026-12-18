// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "model_bench_support.h"
#include <cassert>
#include <csignal>
#include <iostream>
#include <iterator>
#include <sys/resource.h>

struct Record {
  std::string dump(int indent) const { assert(indent == 2); return "{\"ok\":true}"; }
};
struct BrokenRecord {
  std::string dump(int) const { throw std::runtime_error("serialization failed"); }
};
template <typename Call> void rejects(Call call) {
  bool failed = false;
  try { call(); } catch (const std::exception&) { failed = true; }
  assert(failed);
}
int main(int argc, char** argv) {
  assert(argc == 2);
  assert(modelBenchSelectDevice(0, 8) == 0);
  assert(modelBenchSelectDevice(1, 8) == 1); // two-rank subset of eight visible GPUs
  assert(modelBenchSelectDevice(7, 8) == 7);
  assert(modelBenchSelectDevice(7, 1) == 0); // rank-local CUDA visibility
  rejects([] { modelBenchSelectDevice(0, 0); });
  rejects([] { modelBenchSelectDevice(8, 8); });
  rejects([] { modelBenchSelectDevice(-1, 1); });
  const std::string path = std::string(argv[1]) + "/rank.json";
  modelBenchWriteMetrics(path, Record{});
  std::ifstream input(path);
  const std::string data{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  assert(data == "{\"ok\":true}\n");
  input.close();
  rejects([&] { modelBenchWriteMetrics(path + "/missing", Record{}); });
  rejects([&] { modelBenchWriteMetrics(path, BrokenRecord{}); });
  // Reproduce a write/flush failure after open succeeds, without filling disk.
  struct rlimit saved{}, limited{};
  assert(getrlimit(RLIMIT_FSIZE, &saved) == 0);
  limited = saved; limited.rlim_cur = 0;
  const auto oldSignal = std::signal(SIGXFSZ, SIG_IGN);
  assert(setrlimit(RLIMIT_FSIZE, &limited) == 0);
  rejects([&] { modelBenchWriteMetrics(path, Record{}); });
  assert(setrlimit(RLIMIT_FSIZE, &saved) == 0);
  std::signal(SIGXFSZ, oldSignal);
  std::cout << "MODEL_BENCH_SUPPORT_CPU=PASS\n";
}
