/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

/*************************************************************************
 * Model Transfer Benchmark (C++)
 *
 * Benchmarks disaggregated model resharding using real model config and
 * system config JSON files.  This replaces synthetic tensor templates
 * with actual per-parameter shapes, dtypes, and placement rules so that
 * the resulting timings faithfully predict end-to-end model transfer
 * cost.
 *
 * Features:
 *   - Reads HF-style model config JSON  (param -> shape + dtype)
 *   - Reads system config JSON           (train/gen PP/TP/EP/DP)
 *   - Implements placement_rules.py in C++ (column/row-parallel,
 *     expert-parallel, vocab-parallel, replicate)
 *   - Groups per-expert 2D tensors into combined 3D expert tensors
 *   - Deduplicates across layers (keeps one representative per pattern)
 *   - PP-aware: one NCCL communicator per (train_stage, gen_stage) pair
 *   - Compatibility API coverage with pre-registered caller windows
 *   - Per-pattern and aggregate bandwidth / latency reporting
 *
 * Grid order (innermost to outermost): TP -> CP -> EP -> DP -> PP
 *
 * Usage:
 *   mpirun -np <worldSize> reshard_model_bench \
 *       --model-config benchmarks/configs/model_configs/dsv3-toy.model.json \
 *       --system-config benchmarks/configs/system_configs/dsv3-256gpus-gb200.json \
 *       [--iterations 10] [--warmup 2] [--verbose] [--validate]
 ************************************************************************/

#include "bench_common.h"
#include "bench_common_kernels.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>
#include <unistd.h>
#include <dlfcn.h>

#include "nccl_m2n.h"
#include "model_bench_support.h"
#include <nlohmann/json.hpp>

using json = nlohmann::json;

// ============================================================================
// Dtype Handling
// ============================================================================

static const std::map<std::string, size_t> DTYPE_ELEMENT_SIZE = {
  {"F32", 4}, {"F16", 2}, {"BF16", 2}, {"I64", 8},     {"I32", 4},
  {"I16", 2}, {"I8", 1},  {"U8", 1},   {"F8_E4M3", 1}, {"F8_E5M2", 1},
};

static size_t getElementSize(const std::string& dtype) {
  auto it = DTYPE_ELEMENT_SIZE.find(dtype);
  if (it != DTYPE_ELEMENT_SIZE.end()) return it->second;
  return 2; // default BF16
}

static const std::map<std::string, ncclDataType_t> DTYPE_TO_NCCL = {
  {"F32", ncclFloat32},  {"F16", ncclFloat16}, {"BF16", ncclBfloat16},
  {"I64", ncclInt64},    {"I32", ncclInt32},   {"I16", ncclFloat16}, // no ncclInt16; use same-size type
  {"I8", ncclInt8},      {"U8", ncclUint8},    {"F8_E4M3", ncclInt8}, // 1-byte type
  {"F8_E5M2", ncclInt8}, // 1-byte type
};

static ncclDataType_t getNcclDtype(const std::string& dtype) {
  auto it = DTYPE_TO_NCCL.find(dtype);
  if (it != DTYPE_TO_NCCL.end()) return it->second;
  return ncclBfloat16; // default
}

// ============================================================================
// Placement Rules  (port of src/placement_rules.py)
// ============================================================================

static const std::vector<std::string> COLUMN_PARALLEL_SUFFIXES = {
  "q_proj.weight",    "k_proj.weight",   "v_proj.weight",   "gate_proj.weight",
  "up_proj.weight",   "q_a_proj.weight", "q_b_proj.weight", "kv_a_proj_with_mqa.weight",
  "kv_b_proj.weight",
};

static const std::vector<std::string> ROW_PARALLEL_SUFFIXES = {
  "o_proj.weight",
  "down_proj.weight",
};

static const std::vector<std::string> VOCAB_PARALLEL_NAMES = {
  "embed_tokens.weight",
  "lm_head.weight",
};

static bool endsWith(const std::string& s, const std::string& suffix) {
  if (suffix.size() > s.size()) return false;
  return s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static bool contains(const std::string& s, const std::string& sub) {
  return s.find(sub) != std::string::npos;
}

static bool isExpertParam(const std::string& name) {
  return contains(name, ".experts.");
}

// Returns -1 if replicated.
static int getTPShardDim(const std::string& name) {
  if (isExpertParam(name)) return -1;
  if (endsWith(name, "mlp.gate.weight") || contains(name, "e_score_correction_bias")) return -1;

  for (auto& s : COLUMN_PARALLEL_SUFFIXES)
    if (endsWith(name, s)) return 0;
  for (auto& s : ROW_PARALLEL_SUFFIXES)
    if (endsWith(name, s)) return 1;
  for (auto& s : VOCAB_PARALLEL_NAMES)
    if (contains(name, s)) return 0;

  return -1;
}

// For expert params, TP shard dim without the .experts. skip.
static int getExpertTPShardDim(const std::string& name) {
  for (auto& s : COLUMN_PARALLEL_SUFFIXES)
    if (endsWith(name, s)) return 0;
  for (auto& s : ROW_PARALLEL_SUFFIXES)
    if (endsWith(name, s)) return 1;
  return -1;
}

// ============================================================================
// Configuration Structures
// ============================================================================

struct ParallelConfig {
  int tp = 1;
  int cp = 1;
  int ep = 1;
  int dp = 1;
  int pp = 1;
  int numGpus = 0;
  std::vector<int> pipelineLayerCounts;

  int ranksPerStage() const { return tp * cp * ep * dp; }
  int totalRanks() const { return ranksPerStage() * pp; }
};

struct ParamInfo {
  std::string name;
  std::vector<size_t> shape;
  std::string dtype;
  size_t elementSize;
};

// Placement: array of per-mesh-dim shard dims.  -1 = Replicate.
struct Placement {
  std::vector<int> shardDims;
};

// ============================================================================
// Mesh Dimension Map
//
// Maps dimension names ("tp","ep","dp") to mesh axis indices.
// Excludes PP (which is handled by separate NCCL comms, not mesh axes).
// Active dims are reversed from the mapping string ordering so that the
// outermost in the name is axis 0 in the mesh (matching Python).
// ============================================================================

struct DimMap {
  std::map<std::string, int> nameToAxis;
  std::vector<int> meshShape;
  int numAxes() const { return (int)meshShape.size(); }
};

static DimMap buildDimMap(const ParallelConfig& cfg) {
  // Default mapping order: tp-cp-ep-dp-pp
  std::vector<std::string> dimNames = {"tp", "cp", "ep", "dp"};
  std::map<std::string, int> sizes = {
    {"tp", cfg.tp},
    {"cp", cfg.cp},
    {"ep", cfg.ep},
    {"dp", cfg.dp},
  };

  std::vector<std::pair<std::string, int>> active;
  for (auto& n : dimNames)
    if (sizes[n] > 1) active.push_back({n, sizes[n]});

  DimMap dm;
  // Reverse so outermost is axis 0 (matches Python's reversed())
  std::reverse(active.begin(), active.end());
  for (int i = 0; i < (int)active.size(); i++) {
    dm.nameToAxis[active[i].first] = i;
    dm.meshShape.push_back(active[i].second);
  }
  return dm;
}

// ============================================================================
// ETP=1 Two-Mesh Builder (Megatron Parallel Folding)
//
// Builds ETP=1 train meshes for Megatron-style parallel folding:
//   - Non-expert mesh: [DP_ne, TP(, CP)] where DP_ne = ranksPerStage / (TP*CP)
//   - Expert mesh:     [EDP,  EP]         where EDP  = ranksPerStage / EP
// Both meshes cover the same physical ranks with different logical layouts.
// ============================================================================

struct DimMapPair {
  DimMap nonExpert;
  DimMap expert;
};

static DimMapPair buildDimMapsETP1(const ParallelConfig& cfg) {
  // Derive per-stage rank count from num_gpus (not TP*CP*EP*DP which
  // would be wrong under Parallel Folding where EP overlaps TP*CP*DP).
  int perStage = cfg.numGpus / cfg.pp;

  ParallelConfig neCfg;
  neCfg.tp = cfg.tp;
  neCfg.cp = cfg.cp;
  neCfg.ep = 1;
  neCfg.dp = perStage / (cfg.tp * cfg.cp);
  neCfg.pp = 1;
  neCfg.numGpus = perStage;

  ParallelConfig exCfg;
  exCfg.tp = 1;
  exCfg.cp = 1;
  exCfg.ep = cfg.ep;
  exCfg.dp = perStage / cfg.ep;
  exCfg.pp = 1;
  exCfg.numGpus = perStage;

  return {buildDimMap(neCfg), buildDimMap(exCfg)};
}

// ============================================================================
// Placement Computation  (port of perf_test._get_placements)
// ============================================================================

static Placement getPlacements(const std::string& paramName, const DimMap& dm, int ndim) {
  int numAxes = dm.numAxes();
  if (numAxes == 0) numAxes = 1;
  Placement pl;
  pl.shardDims.assign(numAxes, -1);

  if (ndim < 2) return pl;

  if (isExpertParam(paramName)) {
    auto epIt = dm.nameToAxis.find("ep");
    if (epIt != dm.nameToAxis.end()) {
      // ETP=1: expert mesh has EP — shard experts only along EP dim.
      // TP acts as DP for experts (not in this mesh's dim_map).
      pl.shardDims[epIt->second] = 0;
    } else {
      // No EP axis (e.g. gen side): TP-shard the weight dim (+1 for
      // the leading expert dimension in the combined 3D tensor).
      int tpDim = getExpertTPShardDim(paramName);
      if (tpDim >= 0) {
        auto tpIt = dm.nameToAxis.find("tp");
        if (tpIt != dm.nameToAxis.end()) pl.shardDims[tpIt->second] = tpDim + 1;
      }
    }
  } else {
    int tpDim = getTPShardDim(paramName);
    if (tpDim >= 0) {
      auto tpIt = dm.nameToAxis.find("tp");
      if (tpIt != dm.nameToAxis.end()) pl.shardDims[tpIt->second] = tpDim;
    }
  }
  return pl;
}

// ============================================================================
// Local Shape Computation
// ============================================================================

// Returns false if shape is not evenly divisible.
static bool computeLocalShape(const std::vector<size_t>& globalShape, const DimMap& dm, const Placement& pl,
                              std::vector<size_t>& localShape) {
  int ndim = (int)globalShape.size();
  std::vector<size_t> factors(ndim, 1);

  for (int meshDim = 0; meshDim < (int)pl.shardDims.size(); meshDim++) {
    int sd = pl.shardDims[meshDim];
    if (sd >= 0 && sd < ndim) {
      int meshSize = (meshDim < (int)dm.meshShape.size()) ? dm.meshShape[meshDim] : 1;
      factors[sd] *= meshSize;
    }
  }

  localShape.resize(ndim);
  for (int d = 0; d < ndim; d++) {
    if (globalShape[d] % factors[d] != 0) return false;
    localShape[d] = globalShape[d] / factors[d];
  }
  return true;
}

// ============================================================================
// JSON Parsing
// ============================================================================

static ParallelConfig parseParallelConfig(const json& j) {
  ParallelConfig c;
  c.numGpus = j.at("num_gpus").get<int>();
  c.tp = j.value("tp_size", 1);
  c.cp = j.value("cp_size", 1);
  c.ep = j.value("ep_size", 1);
  c.dp = j.value("dp_size", 1);
  c.pp = j.value("pp_size", 1);
  if (j.contains("pipeline_layer_counts")) {
    for (const auto& count : j.at("pipeline_layer_counts")) c.pipelineLayerCounts.push_back(count.get<int>());
  }
  return c;
}

static std::map<std::string, ParamInfo> loadModelConfig(const std::string& path) {
  std::ifstream f(path);
  if (!f.is_open()) {
    printf("ERROR: Cannot open model config: %s\n", path.c_str());
    abort();
  }
  json data = json::parse(f);
  std::map<std::string, ParamInfo> params;
  for (auto& [name, obj] : data.items()) {
    ParamInfo pi;
    pi.name = name;
    for (auto& d : obj["shape"]) pi.shape.push_back(d.get<size_t>());
    pi.dtype = obj.value("dtype", "BF16");
    pi.elementSize = getElementSize(pi.dtype);
    params[name] = pi;
  }
  return params;
}

// ============================================================================
// Expert Param Grouping  (port of _group_expert_params)
// ============================================================================

static std::map<std::string, ParamInfo> groupExpertParams(const std::map<std::string, ParamInfo>& modelConfig) {
  std::map<std::string, ParamInfo> result;
  std::map<std::string, std::vector<const ParamInfo*>> expertGroups;

  std::regex expertRe(R"((.+\.experts)\.\d+\.(.+))");
  for (auto& [name, info] : modelConfig) {
    if (isExpertParam(name)) {
      std::smatch m;
      if (std::regex_match(name, m, expertRe)) {
        std::string groupKey = m[1].str() + "." + m[2].str();
        expertGroups[groupKey].push_back(&info);
      } else {
        result[name] = info;
      }
    } else {
      result[name] = info;
    }
  }

  for (auto& [groupKey, experts] : expertGroups) {
    size_t numExperts = experts.size();
    const ParamInfo* rep = experts[0];
    ParamInfo combined;
    combined.name = groupKey;
    combined.shape.push_back(numExperts);
    for (auto d : rep->shape) combined.shape.push_back(d);
    combined.dtype = rep->dtype;
    combined.elementSize = rep->elementSize;
    result[groupKey] = combined;
  }
  return result;
}

// ============================================================================
// Layer Counting + PP Stage Mapping  (port of model_refit_test helpers)
// ============================================================================

static int countLayers(const std::map<std::string, ParamInfo>& params) {
  int maxIdx = -1;
  std::regex layerRe(R"(layers\.(\d+))");
  for (auto& [name, _] : params) {
    std::smatch m;
    if (std::regex_search(name, m, layerRe)) {
      int idx = std::stoi(m[1].str());
      if (idx > maxIdx) maxIdx = idx;
    }
  }
  return maxIdx >= 0 ? maxIdx + 1 : 0;
}

static int getPPStage(
  int layerIdx, int numLayers, int ppSize, const std::vector<int>& pipelineLayerCounts) {
  if (!pipelineLayerCounts.empty()) {
    int layerEnd = 0;
    for (int stage = 0; stage < ppSize; stage++) {
      layerEnd += pipelineLayerCounts[stage];
      if (layerIdx < layerEnd) return stage;
    }
    return ppSize - 1;
  }
  return layerIdx * ppSize / numLayers;
}

static std::pair<int, int> getParamPPStages(const std::string& name, int numLayers, const ParallelConfig& trainCfg,
                                            const ParallelConfig& genCfg) {
  std::regex layerRe(R"(layers\.(\d+))");
  std::smatch m;
  if (std::regex_search(name, m, layerRe)) {
    int layerIdx = std::stoi(m[1].str());
    return {getPPStage(layerIdx, numLayers, trainCfg.pp, trainCfg.pipelineLayerCounts),
            getPPStage(layerIdx, numLayers, genCfg.pp, genCfg.pipelineLayerCounts)};
  }
  if (contains(name, "embed_tokens") || name == "embed.weight" || name == "model.embed.weight") return {0, 0};
  return {trainCfg.pp - 1, genCfg.pp - 1};
}

// ============================================================================
// Deduplication  (port of _deduplicate_params_pp)
// ============================================================================

static std::map<std::string, ParamInfo> deduplicateParamsPP(
  const std::map<std::string, ParamInfo>& params, int numLayers, const ParallelConfig& trainCfg,
  const ParallelConfig& genCfg, int maxPerGroup = 1) {
  std::map<std::string, std::vector<std::pair<std::string, ParamInfo>>> seen;
  std::regex layerRe(R"(layers\.(\d+))");

  for (auto& [name, info] : params) {
    std::string pattern;
    std::smatch m;
    if (std::regex_search(name, m, layerRe)) {
      int layerIdx = std::stoi(m[1].str());
      int tStage = getPPStage(layerIdx, numLayers, trainCfg.pp, trainCfg.pipelineLayerCounts);
      int gStage = getPPStage(layerIdx, numLayers, genCfg.pp, genCfg.pipelineLayerCounts);
      std::string replacement = "layers.T" + std::to_string(tStage) + "G" + std::to_string(gStage);
      pattern = std::regex_replace(name, std::regex(R"(layers\.\d+)"), replacement);
    } else {
      pattern = name;
    }
    if ((int)seen[pattern].size() < maxPerGroup) seen[pattern].push_back({name, info});
  }

  std::map<std::string, ParamInfo> result;
  for (auto& [_, group] : seen)
    for (auto& [name, info] : group) result[name] = info;
  return result;
}

// ============================================================================
// ncclMesh_t / ncclDistTensor_t Construction from Placements
//
// The ncclReshard API splits topology (mesh) from per-tensor placements:
//   ncclMesh_t       :  ndims, dims pointer, startRank
//   ncclDistTensor_t :  ..., placements pointer (mesh.ndims entries)
//
// Convention used here:
//   dims[0] = replicated count (product of non-sharding mesh axes)
//   dims[1] = shard count     (mesh axis that shards the tensor)
//   placement[0] = REPLICATE
//   placement[1] = SHARD(tensor_dim) or REPLICATE
// ============================================================================

struct MeshSpec {
  int repCount;
  int shardCount;
  int shardTensorDim; // -1 if fully replicated
};

static MeshSpec buildMeshSpec(const Placement& pl, const DimMap& dm) {
  int rep = 1;
  int shard = 1;
  int shardTensorDim = -1;

  for (int ax = 0; ax < (int)pl.shardDims.size() && ax < (int)dm.meshShape.size(); ax++) {
    if (pl.shardDims[ax] >= 0) {
      shard *= dm.meshShape[ax];
      shardTensorDim = pl.shardDims[ax];
    } else {
      rep *= dm.meshShape[ax];
    }
  }

  if (shard == 1) {
    // Fully replicated: the whole stage is rep
    int totalRanks = 1;
    for (auto s : dm.meshShape) totalRanks *= s;
    rep = totalRanks;
  }

  return {rep, shard, shardTensorDim};
}

// ============================================================================
// Transfer Descriptor
// ============================================================================

struct TransferDesc {
  std::string paramName;
  ParamInfo param;
  int trainStage;
  int genStage;
  MeshSpec srcMesh;
  MeshSpec dstMesh;
  Placement srcPlacement;
  Placement dstPlacement;
  std::vector<size_t> srcLocalShape;
  std::vector<size_t> dstLocalShape;
  size_t srcLocalBytes;
  size_t dstLocalBytes;
  size_t maxLocalBytes;
  int ndims;
};

enum class CallerStreamMode {
  CreatedBlocking,
  CreatedNonblocking,
  LegacyDefault,
  PerThreadDefault,
};

static const char* callerStreamModeName(CallerStreamMode mode) {
  switch (mode) {
  case CallerStreamMode::CreatedBlocking:
    return "created-blocking";
  case CallerStreamMode::CreatedNonblocking:
    return "created-nonblocking";
  case CallerStreamMode::LegacyDefault:
    return "legacy-default";
  case CallerStreamMode::PerThreadDefault:
    return "per-thread-default";
  }
  return "unknown";
}

static CallerStreamMode parseCallerStreamMode(const char* value) {
  if (benchArgIs(value, "CREATED_NONBLOCKING")) return CallerStreamMode::CreatedNonblocking;
  if (benchArgIs(value, "LEGACY_DEFAULT")) return CallerStreamMode::LegacyDefault;
  if (benchArgIs(value, "PER_THREAD_DEFAULT")) return CallerStreamMode::PerThreadDefault;
  return CallerStreamMode::CreatedBlocking;
}

static cudaStream_t createCallerStream(CallerStreamMode mode, bool* ownsStream) {
  *ownsStream = false;
  cudaStream_t stream = nullptr;
  switch (mode) {
  case CallerStreamMode::CreatedBlocking:
    CUDACHECK(cudaStreamCreate(&stream));
    *ownsStream = true;
    break;
  case CallerStreamMode::CreatedNonblocking:
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    *ownsStream = true;
    break;
  case CallerStreamMode::LegacyDefault:
    stream = nullptr;
    break;
  case CallerStreamMode::PerThreadDefault:
    stream = cudaStreamPerThread;
    break;
  }
  return stream;
}

// ============================================================================
// Main
// ============================================================================

static void printUsage(const char* prog) {
  printf("Usage: %s --model-config <json> --system-config <json> [options]\n", prog);
  printf("\nModel transfer benchmark using real model/system config files.\n");
  printf("\nRequired:\n");
  printf("  --model-config <file>   Model config JSON (HF per-param "
         "shapes/dtypes)\n");
  printf("  --system-config <file>  System config JSON (train/gen "
         "parallelism, optional \"envs\")\n");
  printf("\nOptions:\n");
  printf("  --iterations <N>        Timed iterations (default: 10)\n");
  printf("  --warmup <N>            Warmup iterations (default: 2)\n");
  printf("  --gpus-per-node <N>     GPUs per node (default: 8)\n");
  printf("  --algorithm <auto|ring|direct>  Legacy compatibility setting "
         "(default: auto)\n");
  printf("  --api <window|default|persistent>          Public API to drive (default: "
         "default).\n");
  printf("                                  'default' uses ncclReshard with "
         "cudaMalloc'd\n");
  printf("                                  buffers; window registration is "
         "skipped.\n");
  printf("                                  'window' calls ncclReshardWithWindow with\n");
  printf("                                  caller-window setup.\n");
  printf("                                  'persistent' uses Init/Sync/Start/Wait; the runtime creates PP comms.\n");
  printf("  --copy-algorithm <a>            Advanced staging override: "
         "'pack',\n");
  printf("                                  'pack_host', 'pipe', or 'direct' (default: pack_host).\n");
  printf("  --lb-mode <node|uniform>        Load balance mode (default: "
         "node)\n");
  printf("  --caller-stream <mode>          Caller stream: created-blocking "
         "(default),\n");
  printf("                                  created-nonblocking, legacy-default, "
         "or per-thread-default\n");
  printf("  --receiver-sync-per-transfer    Synchronize only destination ranks "
         "after every reshard\n");
  printf("  --no-dedup              Disable param deduplication\n");
  printf("  --validate              Validate correctness after warmup\n");
  printf("  --validate-iterations <N>  Validation iterations (default: 3)\n");
  printf("  --verbose               Enable debug output\n");
  printf("  --help                  Show this help\n");
}

// The preparation test includes this file to use the actual model placement
// rules as its independent oracle, without compiling the transfer driver.
#ifndef M2N_MODEL_BENCH_METADATA_ONLY
int main(int argc, char* argv[]) {
  MPICHECK(MPI_Init(&argc, &argv));

  int mpiRank, mpiSize;
  MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank));
  MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &mpiSize));

  // Defaults
  std::string modelConfigPath;
  std::string systemConfigPath;
  int iterations = 10;
  int warmup = 2;
  int gpusPerNode = 8;
  bool deduplicate = true;
  bool validate = false;
  int validateIterations = 3;
  bool verbose = false;
  const char* algorithm = "AUTO";
  const char* lbMode = "NODE_AWARE";
  ReshardApiMode apiMode = ReshardApiMode::Default;
  bool usePersistent = false;
  const char* copyAlgorithm = nullptr;
  const char* callerStreamModeValue = "CREATED_BLOCKING";
  CallerStreamMode callerStreamMode = CallerStreamMode::CreatedBlocking;
  bool receiverSyncPerTransfer = false;

  auto parseModelConfig = [&](const char* value) {
    modelConfigPath = value;
    return BenchParseResult::Success;
  };

  auto parseSystemConfig = [&](const char* value) {
    systemConfigPath = value;
    return BenchParseResult::Success;
  };

  auto parseModelApi = [&](const char* value) {
    usePersistent = benchArgIs(value, "persistent");
    if (usePersistent || benchArgIs(value, "default")) {
      apiMode = ReshardApiMode::Default;
      return BenchParseResult::Success;
    }
    if (benchArgIs(value, "window")) {
      apiMode = ReshardApiMode::Window;
      return BenchParseResult::Success;
    }
    if (mpiRank == 0) printf("ERROR: unknown --api value '%s' (use 'window', 'default', or 'persistent')\n", value);
    return BenchParseResult::Error;
  };

  BenchArgParser parser(argc, argv, mpiRank);
  parser.value("--model-config", parseModelConfig)
      .value("--system-config", parseSystemConfig)
      .integer("--iterations", "--iterations", &iterations)
      .integer("--warmup", "--warmup", &warmup)
      .integer("--gpus-per-node", "--gpus-per-node", &gpusPerNode)
      .flag("--no-dedup", [&] { deduplicate = false; })
      .flag("--validate", [&] { validate = true; })
      .integer("--validate-iterations", "--validate-iterations", &validateIterations)
      .flag("--verbose", [&] { verbose = true; })
      .enumValue("--algorithm", &algorithm, {{"auto", "AUTO"}, {"direct", "DIRECT"}, {"ring", "RING"}},
          "ERROR: unknown --algorithm '%s' (use 'auto', 'ring', or 'direct')\n")
      .value("--api", parseModelApi)
      .enumValue("--copy-algorithm", &copyAlgorithm,
          {{"direct", "DIRECT"}, {"pack", "PACK"}, {"pack_host", "PACK_HOST"}, {"pipe", "PIPE"}},
          "ERROR: unknown --copy-algorithm '%s' (use 'direct', 'pack', 'pack_host', or 'pipe')\n")
      .enumValue("--lb-mode", &lbMode, {{"node", "NODE_AWARE"}, {"uniform", "UNIFORM"}},
          "ERROR: unknown --lb-mode '%s' (use 'uniform' or 'node')\n")
      .enumValue("--caller-stream", &callerStreamModeValue,
          {{"created-blocking", "CREATED_BLOCKING"}, {"created-nonblocking", "CREATED_NONBLOCKING"},
              {"legacy-default", "LEGACY_DEFAULT"}, {"per-thread-default", "PER_THREAD_DEFAULT"}},
          "ERROR: unknown --caller-stream '%s' (use 'created-blocking', "
          "'created-nonblocking', 'legacy-default', or 'per-thread-default')\n")
      .flag("--receiver-sync-per-transfer", [&] { receiverSyncPerTransfer = true; })
      .help(printUsage);

  int parseExit = benchParseExitCode(parser.parse());
  if (parseExit >= 0) {
    return parseExit;
  }

  if (iterations <= 0 || warmup < 0 || gpusPerNode <= 0 || validateIterations <= 0) {
    if (mpiRank == 0) {
      printf("ERROR: --iterations > 0, --warmup >= 0, --gpus-per-node > 0, "
             "--validate-iterations > 0 are required\n");
    }
    MPI_Finalize();
    return 1;
  }

  benchConfigureCopyAlgorithm(copyAlgorithm);
  callerStreamMode = parseCallerStreamMode(callerStreamModeValue);

  if (modelConfigPath.empty() || systemConfigPath.empty()) {
    if (mpiRank == 0) {
      printf("ERROR: --model-config and --system-config are required\n");
      printUsage(argv[0]);
    }
    MPI_Finalize();
    return 1;
  }

  // ========================================================================
  // Parse configs
  // ========================================================================
  std::ifstream sysFile(systemConfigPath);
  if (!sysFile.is_open()) {
    if (mpiRank == 0) printf("ERROR: Cannot open system config: %s\n", systemConfigPath.c_str());
    MPI_Finalize();
    return 1;
  }
  json sysJson = json::parse(sysFile);
  ParallelConfig trainCfg = parseParallelConfig(sysJson["train"]);
  ParallelConfig genCfg = parseParallelConfig(sysJson["generation"]);

  // Optional "envs": environment variables this layout needs (for example a larger
  // NCCL_RESHARD_PACK_BUFFSIZES). Set before NCCL and M2N init. A variable already in the
  // environment wins, so a caller can still override the config.
  if (sysJson.contains("envs")) {
    const json& envs = sysJson["envs"];
    if (!envs.is_object()) {
      if (mpiRank == 0) printf("ERROR: system config \"envs\" must be an object of name/string pairs\n");
      MPI_Finalize();
      return 1;
    }
    for (const auto& [name, value] : envs.items()) {
      if (!value.is_string()) {
        if (mpiRank == 0) printf("ERROR: system config env %s must be a string\n", name.c_str());
        MPI_Finalize();
        return 1;
      }
      const std::string& text = value.get_ref<const std::string&>();
      // Reject what the C environment APIs cannot hold: an empty name, '=' in the name, or an
      // embedded NUL (it would truncate the name or value).
      bool ok = !name.empty() && name.find_first_of(std::string("=\0", 2)) == std::string::npos &&
                text.find('\0') == std::string::npos;
      // The benchmark sets these from its own options after this point, so a config value would not take effect.
      if (name == "NCCL_RESHARD_ALGORITHM" || name == "NCCL_RESHARD_LB_MODE" ||
          (verbose && name == "NCCL_RESHARD_LOG_LEVEL")) {
        if (mpiRank == 0)
          printf("ERROR: system config env %s is set by --algorithm, --lb-mode or --verbose; use the option\n",
                 name.c_str());
        MPI_Finalize();
        return 1;
      }
      // NOLINTNEXTLINE(concurrency-mt-unsafe) — benchmark configuration is resolved before worker threads start.
      const char* preset = ok ? getenv(name.c_str()) : nullptr;
      if (preset != nullptr && preset[0] == '\0') preset = nullptr;  // An empty variable counts as unset.
      // NOLINTNEXTLINE(concurrency-mt-unsafe) — benchmark configuration is resolved before worker threads start.
      if (ok && preset == nullptr) ok = setenv(name.c_str(), text.c_str(), 1) == 0;
      if (!ok) {
        if (mpiRank == 0) printf("ERROR: cannot set system config env \"%s\"\n", name.c_str());
        MPI_Finalize();
        return 1;
      }
      // Names only: a value can be sensitive, and the config file holds the configured ones.
      if (mpiRank == 0)
        printf("System config env: %s %s\n", name.c_str(),
               preset != nullptr ? "already set in the environment; config value ignored" : "set from the config");
    }
  }

  int trainNumGpus = trainCfg.numGpus;
  int genNumGpus = genCfg.numGpus;
  int totalGpus = trainNumGpus + genNumGpus;

  if (mpiSize != totalGpus) {
    if (mpiRank == 0)
      printf("ERROR: worldSize=%d != train(%d) + gen(%d) = %d\n", mpiSize, trainNumGpus, genNumGpus, totalGpus);
    MPI_Finalize();
    return 1;
  }

  auto rawModelConfig = loadModelConfig(modelConfigPath);
  auto modelConfig = groupExpertParams(rawModelConfig);

  int numLayers = countLayers(modelConfig);
  int trainPP = trainCfg.pp;
  int genPP = genCfg.pp;
  int trainStageSize = trainNumGpus / trainPP;
  int genStageSize = genNumGpus / genPP;

  auto validatePipelineLayout = [&](const char* role, const ParallelConfig& cfg) {
    if (cfg.pipelineLayerCounts.empty()) return true;
    int total = 0;
    for (int count : cfg.pipelineLayerCounts) {
      if (count < 0) {
        if (mpiRank == 0) printf("ERROR: %s pipeline_layer_counts entries must be non-negative\n", role);
        return false;
      }
      total += count;
    }
    if ((int)cfg.pipelineLayerCounts.size() != cfg.pp || total != numLayers) {
      if (mpiRank == 0) {
        printf("ERROR: %s pipeline_layer_counts must contain PP=%d non-negative entries summing to %d layers\n",
               role, cfg.pp, numLayers);
      }
      return false;
    }
    return true;
  };
  if (!validatePipelineLayout("train", trainCfg) || !validatePipelineLayout("generation", genCfg)) {
    MPI_Finalize();
    return 1;
  }

  if (deduplicate) modelConfig = deduplicateParamsPP(modelConfig, numLayers, trainCfg, genCfg, 1);

  // ETP=1 two-mesh model: non-expert and expert params use different
  // logical mesh layouts over the same physical ranks.
  DimMapPair trainDimMaps = buildDimMapsETP1(trainCfg);

  // Gen side typically has no EP (vLLM doesn't use EP), so a single mesh
  // suffices.  Use buildDimMap for both non-expert and expert on gen.
  DimMap genDimMap = buildDimMap(genCfg);

  // ========================================================================
  // Determine rank role
  // ========================================================================
  bool isTrainer = (mpiRank < trainNumGpus);
  int myGlobalOffset = isTrainer ? 0 : trainNumGpus;
  int myLocalIdx = mpiRank - myGlobalOffset;
  int myStageSize = isTrainer ? trainStageSize : genStageSize;
  int myStage = myLocalIdx / myStageSize;

  // ========================================================================
  // Build transfer descriptors + enumerate PP comm pairs
  // ========================================================================
  std::set<std::pair<int, int>> ppCommPairs;
  std::vector<TransferDesc> allTransfers;

  int skipped = 0;
  for (auto& [paramName, param] : modelConfig) {
    auto [tStage, gStage] = getParamPPStages(paramName, numLayers, trainCfg, genCfg);
    ppCommPairs.insert({tStage, gStage});

    int ndim = (int)param.shape.size();

    if (ndim > 3) {
      skipped++;
      continue;
    }

    // ETP=1: select non-expert or expert DimMap for the train side.
    // Gen side uses a single mesh (no EP).
    const DimMap& trainDM = isExpertParam(paramName) ? trainDimMaps.expert : trainDimMaps.nonExpert;

    Placement srcPl = getPlacements(paramName, trainDM, ndim);
    Placement dstPl = getPlacements(paramName, genDimMap, ndim);

    std::vector<size_t> srcLocal, dstLocal;
    if (!computeLocalShape(param.shape, trainDM, srcPl, srcLocal) ||
        !computeLocalShape(param.shape, genDimMap, dstPl, dstLocal)) {
      skipped++;
      continue;
    }

    MeshSpec srcMesh = buildMeshSpec(srcPl, trainDM);
    MeshSpec dstMesh = buildMeshSpec(dstPl, genDimMap);

    size_t srcBytes = param.elementSize;
    for (auto d : srcLocal) srcBytes *= d;
    size_t dstBytes = param.elementSize;
    for (auto d : dstLocal) dstBytes *= d;

    // Skip fully-replicated tiny params (layernorms, biases) that are
    // replicated on both sides -- they still transfer but are small.
    // We include them for accuracy.

    TransferDesc td;
    td.paramName = paramName;
    td.param = param;
    td.trainStage = tStage;
    td.genStage = gStage;
    td.srcMesh = srcMesh;
    td.dstMesh = dstMesh;
    td.srcPlacement = srcPl;
    td.dstPlacement = dstPl;
    td.srcLocalShape = srcLocal;
    td.dstLocalShape = dstLocal;
    td.srcLocalBytes = srcBytes;
    td.dstLocalBytes = dstBytes;
    td.maxLocalBytes = std::max(srcBytes, dstBytes);
    td.ndims = ndim;
    allTransfers.push_back(td);
  }

  // Ensure embed/lm_head comms exist
  ppCommPairs.insert({0, 0});
  ppCommPairs.insert({trainPP - 1, genPP - 1});

  // ========================================================================
  // Configure reshard library via env vars
  // ========================================================================
  if (verbose) benchSetEnv("NCCL_RESHARD_LOG_LEVEL", "DEBUG");
  benchSetEnv("NCCL_RESHARD_ALGORITHM", algorithm);
  benchSetEnv("NCCL_RESHARD_LB_MODE", lbMode);
  ncclM2nHandle_t m2nHandle = nullptr;
  NCCLCHECK(ncclM2nInit(&m2nHandle, NULL));

  // ========================================================================
  // Print configuration
  // ========================================================================
  if (mpiRank == 0) {
    printf("=== Model Transfer Benchmark ===\n");
    printf("Model config : %s\n", modelConfigPath.c_str());
    printf("System config: %s\n", systemConfigPath.c_str());
    printf("Trainer: TP=%d, CP=%d, EP=%d, DP=%d, PP=%d -> %d GPUs "
           "(%d/stage)\n",
           trainCfg.tp, trainCfg.cp, trainCfg.ep, trainCfg.dp, trainCfg.pp, trainNumGpus, trainStageSize);
    printf("  ETP=1 non-expert mesh: [");
    for (int i = 0; i < (int)trainDimMaps.nonExpert.meshShape.size(); i++)
      printf("%s%d", i ? "," : "", trainDimMaps.nonExpert.meshShape[i]);
    printf("]\n");
    printf("  ETP=1 expert mesh:     [");
    for (int i = 0; i < (int)trainDimMaps.expert.meshShape.size(); i++)
      printf("%s%d", i ? "," : "", trainDimMaps.expert.meshShape[i]);
    printf("]\n");
    printf("Generator: TP=%d, CP=%d, EP=%d, DP=%d, PP=%d -> %d GPUs "
           "(%d/stage)\n",
           genCfg.tp, genCfg.cp, genCfg.ep, genCfg.dp, genCfg.pp, genNumGpus, genStageSize);
    printf("Layers: %d, Params (after grouping+dedup): %zu (%d skipped)\n", numLayers, allTransfers.size(), skipped);
    printf("PP comm pairs: %zu\n", ppCommPairs.size());
    if (usePersistent) {
      printf("API: persistent (Init/Sync/Start/Wait, copy-algorithm=%s)\n", benchResolvedCopyAlgorithm());
    } else if (apiMode == ReshardApiMode::Default) {
      printf("API: default (ncclReshard, copy-algorithm=%s)\n", benchResolvedCopyAlgorithm());
    } else {
      printf("API: window entry point (ncclReshardWithWindow, copy-algorithm=%s)\n",
             benchResolvedCopyAlgorithm());
    }
    printf("Algorithm setting (compatibility): %s, LB Mode: %s\n", algorithm, lbMode);
    printf("Caller stream: %s, receiver sync per transfer: %s\n", callerStreamModeName(callerStreamMode),
           receiverSyncPerTransfer ? "yes" : "no");
    printf("Iterations: %d (warmup: %d), Validate: %s (iters: %d), Dedup: "
           "%s\n",
           iterations, warmup, validate ? "yes" : "no", validateIterations, deduplicate ? "yes" : "no");
    fflush(stdout);
  }

  // ========================================================================
  // Setup CUDA device
  // ========================================================================
  MPI_Comm localComm;
  MPICHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, mpiRank, MPI_INFO_NULL, &localComm));
  int localRank = 0;
  MPICHECK(MPI_Comm_rank(localComm, &localRank));
  MPICHECK(MPI_Comm_free(&localComm));
  int numDevices;
  CUDACHECK(cudaGetDeviceCount(&numDevices));
  int selectedDevice = -1;
  try {
    selectedDevice = modelBenchSelectDevice(localRank, numDevices);
  } catch (const std::exception&) {
    fprintf(stderr, "ERROR: local rank %d cannot select from %d visible GPUs\n", localRank, numDevices);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  CUDACHECK(cudaSetDevice(selectedDevice));

  char hostname[256] = {};
  if (gethostname(hostname, sizeof(hostname) - 1) != 0) {
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  if (char* dot = strchr(hostname, '.')) {
    *dot = '\0';
  }
  cudaDeviceProp properties{};
  CUDACHECK(cudaGetDeviceProperties(&properties, selectedDevice));
  std::ostringstream uuid;
  for (unsigned char byte : properties.uuid.bytes) {
    uuid << std::hex << std::setw(2) << std::setfill('0') << int(byte);
  }
  int ncclVersion = 0;
  NCCLCHECK(ncclGetVersion(&ncclVersion));
  Dl_info m2nIdentity{}, ncclIdentity{};
  if (!dladdr(reinterpret_cast<void*>(ncclReshard), &m2nIdentity) ||
      !dladdr(reinterpret_cast<void*>(ncclGetVersion), &ncclIdentity)) {
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const bool hostPackRequested = strcasecmp(benchResolvedCopyAlgorithm(), "PACK_HOST") == 0;
  json processRecord = {{"rank", mpiRank}, {"pid", getpid()}, {"role", isTrainer ? "trainer" : "generator"},
                        {"role_rank", myLocalIdx}, {"host", hostname}, {"device", selectedDevice},
                        {"uuid", uuid.str()}, {"api", usePersistent ? "persistent" : apiMode == ReshardApiMode::Window ? "window" : "default"},
                        {"nccl_version", ncclVersion},
                        {"m2n_library", m2nIdentity.dli_fname}, {"nccl_library", ncclIdentity.dli_fname},
                        {"copy_algorithm", json(benchResolvedCopyAlgorithm())},
                        {"window_pack_fallback", hostPackRequested && apiMode == ReshardApiMode::Window}};
  size_t memoryFree = 0, memoryTotal = 0;
  CUDACHECK(cudaDeviceSynchronize());
  CUDACHECK(cudaMemGetInfo(&memoryFree, &memoryTotal));
  processRecord["initial_used_bytes"] = memoryTotal - memoryFree;

  MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

  // ========================================================================
  // Create NCCL Communicators — one per (train_stage, gen_stage) pair
  // ========================================================================
  struct PPCommEntry {
    ncclComm_t comm = nullptr;
    int localRank = -1;
    int commSize = 0;
    bool participates = false;
    cudaStream_t stream = nullptr;
    bool ownsStream = false;
  };

  std::map<std::pair<int, int>, PPCommEntry> ppComms;

  ncclComm_t connectorComm = nullptr;
  ncclM2nConnector_t connector = nullptr;
  if (usePersistent) {
    ncclUniqueId id;
    if (mpiRank == 0) NCCLCHECK(ncclGetUniqueId(&id));
    MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
    NCCLCHECK(ncclCommInitRank(&connectorComm, mpiSize, id, mpiRank));
    NCCLCHECK(ncclM2nGetConnectorFromComm(m2nHandle, connectorComm, &connector));
  }

  for (auto& [tStage, gStage] : ppCommPairs) {
    PPCommEntry entry;

    bool participates = false;
    int key = 0;
    if (isTrainer) {
      participates = (myStage == tStage);
      key = participates ? (myLocalIdx % trainStageSize) : 0;
    } else {
      participates = (myStage == gStage);
      key = participates ? (trainStageSize + myLocalIdx % genStageSize) : 0;
    }
    entry.participates = participates;
    entry.commSize = trainStageSize + genStageSize;

    // All ranks must call ncclGetUniqueId / MPI_Bcast in same order.

    ncclUniqueId uniqueId;
    // Root = lowest participating rank.  Train stage 0 rank is always
    // lower than gen ranks, so if this rank is trainer stage tStage
    // with local 0, it's the root.
    int trainStageStart = tStage * trainStageSize;
    int root = trainStageStart; // global rank of train stage's first rank

    if (!usePersistent) {
      if (mpiRank == root) NCCLCHECK(ncclGetUniqueId(&uniqueId));
      MPICHECK(MPI_Bcast(&uniqueId, sizeof(uniqueId), MPI_BYTE, root, MPI_COMM_WORLD));
    }

    if (participates) {
      entry.localRank = key;
      if (!usePersistent) NCCLCHECK(ncclCommInitRank(&entry.comm, entry.commSize, uniqueId, key));
      entry.stream = createCallerStream(callerStreamMode, &entry.ownsStream);
      if (verbose) {
        printf("[Rank %d] caller stream: comm=(%d,%d) mode=%s ptr=%p owned=%s\n", mpiRank, tStage, gStage,
               callerStreamModeName(callerStreamMode), (void*)entry.stream, entry.ownsStream ? "yes" : "no");
        fflush(stdout);
      }
    }

    ppComms[{tStage, gStage}] = entry;
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
  }

  if (mpiRank == 0 && verbose) {
    printf("[DEBUG] %zu PP stage pairs; communicator creation: %s\n", ppComms.size(),
           usePersistent ? "inside persistent Sync" : "benchmark");
    fflush(stdout);
  }

  // ========================================================================
  // Allocate per-param buffers + compatibility-mode windows
  //
  // Each transfer descriptor gets its own buffer so that multiple params in
  // the same pattern group can be in flight without overwriting each other.
  // Compatibility mode also retains the old caller-window setup, although the
  // library ignores it. Streams remain one-per-PP-comm (NCCL ops on the same
  // communicator serialize anyway).
  // ========================================================================
  struct TransferBufferEntry {
    void* buffer = nullptr;
    ncclWindow_t window = nullptr;
    size_t allocSize = 0;
    ncclM2nReshardRequest_t request = nullptr;
    bool inFlight = false;
  };
  std::vector<TransferBufferEntry> transferBuffers(allTransfers.size());

  for (size_t i = 0; i < allTransfers.size(); i++) {
    auto& td = allTransfers[i];
    auto key = std::make_pair(td.trainStage, td.genStage);
    auto& commEntry = ppComms[key];
    if (!commEntry.participates) continue;

    size_t bufSize = td.maxLocalBytes;
    if (bufSize == 0) bufSize = 4096;

    TransferBufferEntry& tbe = transferBuffers[i];
    tbe.allocSize = bufSize;
    if (apiMode == ReshardApiMode::Default) {
      CUDACHECK(cudaMalloc(&tbe.buffer, bufSize));
      CUDACHECK(cudaMemset(tbe.buffer, 0, bufSize));
    } else {
      NCCLCHECK(ncclMemAlloc(&tbe.buffer, bufSize));
      CUDACHECK(cudaMemset(tbe.buffer, 0, bufSize));
      NCCLCHECK(benchWaitCommReady(commEntry.comm));
      NCCLCHECK(ncclCommWindowRegister(commEntry.comm, tbe.buffer, bufSize, &tbe.window,
                                                   NCCL_WIN_COLL_SYMMETRIC));
    }

    if (verbose) {
      printf("[Rank %d] buffer registered: param=%s comm=(%d,%d) size=%zu\n", mpiRank, td.paramName.c_str(), key.first,
             key.second, bufSize);
      fflush(stdout);
    }
  }

  MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

  if (usePersistent) {
    const auto begin = std::chrono::high_resolution_clock::now();
    size_t localRequests = 0;
    for (size_t i = 0; i < allTransfers.size(); ++i) {
      auto& td = allTransfers[i]; auto& tbe = transferBuffers[i];
      if (!tbe.buffer) continue;
      const auto& shape = isTrainer ? td.srcLocalShape : td.dstLocalShape;
      const auto& mesh = isTrainer ? td.srcMesh : td.dstMesh;
      std::vector<ncclM2nTensorShard_t> shards(td.ndims, {0, 1});
      if (mesh.shardTensorDim >= 0) {
        shards[mesh.shardTensorDim] = {
          static_cast<uint32_t>((myLocalIdx % myStageSize) % mesh.shardCount),
          static_cast<uint32_t>(mesh.shardCount)};
      }
      ncclM2nTensor_t local = NCCL_M2N_TENSOR_INITIALIZER;
      local.dataPtr = tbe.buffer;
      local.localShape = shape.data(); local.ndims = td.ndims;
      local.dtype = getNcclDtype(td.param.dtype);
      ncclM2nReshardTensorInputs_t inputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
      inputs.tensorName = td.paramName.c_str(); inputs.tensor = &local; inputs.shard = shards.data();
      NCCLCHECK(ncclM2nReshardInit(connector, &inputs,
          isTrainer ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION, &tbe.request));
      ++localRequests;
    }
    NCCLCHECK(ncclM2nConnectorSync(connector));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - begin).count();
    double maxMs = 0;
    unsigned long long count = localRequests, totalRequests = 0;
    MPICHECK(MPI_Reduce(&ms, &maxMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&count, &totalRequests, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD));
    if (mpiRank == 0) {
      printf("PERSISTENT_PREPARATION_PASS tensors=%zu registrations=%llu pp_pairs=%zu init_sync_max_ms=%.3f\n",
             allTransfers.size(), totalRequests, ppCommPairs.size(), maxMs);
      fflush(stdout);
    }
  }

  // ========================================================================
  // Group transfers by base pattern for per-pattern reporting
  // ========================================================================
  struct PatternGroup {
    std::string baseName;
    std::vector<size_t> transferIndices;
  };
  std::map<std::string, PatternGroup> patternGroups;
  std::regex layerDigitRe(R"(layers\.\d+)");
  for (size_t i = 0; i < allTransfers.size(); i++) {
    std::string pattern = std::regex_replace(allTransfers[i].paramName, layerDigitRe, "layers.X");
    auto& pg = patternGroups[pattern];
    pg.baseName = pattern;
    pg.transferIndices.push_back(i);
  }

  // Finish registration before transfers read the window handles.
  if (apiMode == ReshardApiMode::Window) {
    for (auto& [key, entry] : ppComms) {
      if (entry.participates) NCCLCHECK(benchWaitCommReady(entry.comm));
    }
  }

  // ========================================================================
  // Run a single transfer
  // ========================================================================
  auto runOneTransfer = [&](const TransferDesc& td, TransferBufferEntry& tbe) {
    auto key = std::make_pair(td.trainStage, td.genStage);
    auto commIt = ppComms.find(key);
    if (commIt == ppComms.end() || !commIt->second.participates) return;

    ncclComm_t comm = commIt->second.comm;
    cudaStream_t stream = commIt->second.stream;
    if (usePersistent) {
      NCCLCHECK(ncclM2nReshardStart(tbe.request, stream));
      tbe.inFlight = true;
      if (receiverSyncPerTransfer && !isTrainer) {
        NCCLCHECK(ncclM2nReshardWait(tbe.request));
        tbe.inFlight = false;
      }
      return;
    }
    void* buffer = tbe.buffer;
    ncclWindow_t win = tbe.window;

    int srcMeshDims[] = {td.srcMesh.repCount, td.srcMesh.shardCount};
    ncclMesh_t srcMesh = NCCL_M2N_MESH_INITIALIZER;
    srcMesh.ndims = 2;
    srcMesh.dims = srcMeshDims;
    srcMesh.startRank = 0;

    int dstMeshDims[] = {td.dstMesh.repCount, td.dstMesh.shardCount};
    ncclMesh_t dstMesh = NCCL_M2N_MESH_INITIALIZER;
    dstMesh.ndims = 2;
    dstMesh.dims = dstMeshDims;
    dstMesh.startRank = trainStageSize;

    bool rankIsTrainInComm = (commIt->second.localRank < trainStageSize);

    int srcPlacements[] = {
      NCCL_RESHARD_REPLICATE,
      (td.srcMesh.shardTensorDim >= 0) ? NCCL_RESHARD_SHARD(td.srcMesh.shardTensorDim) : NCCL_RESHARD_REPLICATE,
    };
    size_t srcLocalShape[NCCL_RESHARD_MAX_TENSOR_DIMS] = {};
    ncclDistTensor_t srcTensor = NCCL_M2N_DIST_TENSOR_INITIALIZER;
    srcTensor.dataPtr = rankIsTrainInComm ? buffer : nullptr;
    srcTensor.localShape = srcLocalShape;
    srcTensor.ndims = td.ndims;
    srcTensor.dtype = getNcclDtype(td.param.dtype);
    srcTensor.mesh = &srcMesh;
    srcTensor.placements = srcPlacements;
    for (int d = 0; d < td.ndims; d++) srcTensor.localShape[d] = td.srcLocalShape[d];

    int dstPlacements[] = {
      NCCL_RESHARD_REPLICATE,
      (td.dstMesh.shardTensorDim >= 0) ? NCCL_RESHARD_SHARD(td.dstMesh.shardTensorDim) : NCCL_RESHARD_REPLICATE,
    };
    size_t dstLocalShape[NCCL_RESHARD_MAX_TENSOR_DIMS] = {};
    ncclDistTensor_t dstTensor = NCCL_M2N_DIST_TENSOR_INITIALIZER;
    dstTensor.dataPtr = rankIsTrainInComm ? nullptr : buffer;
    dstTensor.localShape = dstLocalShape;
    dstTensor.ndims = td.ndims;
    dstTensor.dtype = getNcclDtype(td.param.dtype);
    dstTensor.mesh = &dstMesh;
    dstTensor.placements = dstPlacements;
    for (int d = 0; d < td.ndims; d++) dstTensor.localShape[d] = td.dstLocalShape[d];

    if (apiMode == ReshardApiMode::Default) {
      NCCLCHECK(ncclReshard(m2nHandle, comm, &srcTensor, &dstTensor, stream));
    } else {
      NCCLCHECK(ncclReshardWithWindow(m2nHandle, comm, win, &srcTensor, &dstTensor, stream));
    }
    if (receiverSyncPerTransfer && !rankIsTrainInComm) CUDACHECK(cudaStreamSynchronize(stream));
  };

  auto syncAllStreams = [&]() {
    if (usePersistent) {
      for (auto& tbe : transferBuffers) {
        if (tbe.inFlight) {
          NCCLCHECK(ncclM2nReshardWait(tbe.request));
          tbe.inFlight = false;
        }
      }
    }
    for (auto& [key, entry] : ppComms)
      if (entry.participates) CUDACHECK(cudaStreamSynchronize(entry.stream));
  };

  // ========================================================================
  // Warmup
  // ========================================================================
  if (mpiRank == 0) {
    printf("\nRunning %d warmup iterations...\n", warmup);
    fflush(stdout);
  }

  for (int w = 0; w < warmup; w++) {
    for (size_t i = 0; i < allTransfers.size(); i++) runOneTransfer(allTransfers[i], transferBuffers[i]);
    syncAllStreams();
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
  }

  if (mpiRank == 0) {
    printf("Warmup complete.\n");
    fflush(stdout);
  }

  // ========================================================================
  // Timed Iterations — per-pattern reporting with optional validation
  // ========================================================================
  if (mpiRank == 0) {
    printf("%-50s %5s %10s %10s %10s %10s %10s %10s %10s %10s %10s\n", "Parameter Pattern", "Count", "T_MB_min",
           "T_MB_max", "T_MB_avg", "G_MB_min", "G_MB_max", "G_MB_avg", "Lat_max", "BW_min", "BW_max");
    printf("%-50s %5s %10s %10s %10s %10s %10s %10s %10s %10s %10s\n", std::string(50, '-').c_str(), "-----",
           "----------", "----------", "----------", "----------", "----------", "----------", "----------",
           "----------", "----------");
    fflush(stdout);
  }

  double cumulativeLatencyMs = 0.0;
  size_t cumulativeBytes = 0;
  int patternCount = 0;
  bool globalValidationPassed = true;
  json patternRecords = json::array();

  for (auto& patternGroup : patternGroups) {
    const auto& patternName = patternGroup.first;
    auto& pg = patternGroup.second;
    // Compute local bytes for this group, split by role
    size_t groupLocalBytes = 0;
    size_t trainerLocalBytes = 0;
    size_t genLocalBytes = 0;
    for (size_t idx : pg.transferIndices) {
      auto& td = allTransfers[idx];
      auto key = std::make_pair(td.trainStage, td.genStage);
      auto commIt = ppComms.find(key);
      if (commIt == ppComms.end() || !commIt->second.participates) continue;
      bool rankIsTrainInComm = (commIt->second.localRank < trainStageSize);
      size_t bytes = rankIsTrainInComm ? td.srcLocalBytes : td.dstLocalBytes;
      groupLocalBytes += bytes;
      if (rankIsTrainInComm) trainerLocalBytes += bytes;
      else genLocalBytes += bytes;
    }

    auto runGroup = [&]() {
      for (size_t idx : pg.transferIndices) runOneTransfer(allTransfers[idx], transferBuffers[idx]);
      syncAllStreams();
    };

    // Warmup per pattern
    for (int w = 0; w < warmup; w++) {
      runGroup();
      MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    // ----------------------------------------------------------------
    // Per-pattern validation (if --validate)
    //
    // Runs validateIterations passes.  Each pass encodes (iteration,
    // bufferId) into the byte pattern so that every buffer in every
    // iteration has a unique expected value.  Dest buffers are only
    // zeroed on the first pass; subsequent passes must fully overwrite
    // stale data from the previous iteration.
    // ----------------------------------------------------------------
    if (validate) {
      bool patternValid = true;

      for (int vi = 0; vi < validateIterations; vi++) {
        // 1. Init source data (trainer) / zero dest buffer (gen,
        // first iter only).
        for (size_t idx : pg.transferIndices) {
          auto& td = allTransfers[idx];
          auto& tbe = transferBuffers[idx];
          auto key = std::make_pair(td.trainStage, td.genStage);
          auto commIt = ppComms.find(key);
          if (commIt == ppComms.end() || !commIt->second.participates) continue;

          cudaStream_t stream = commIt->second.stream;
          bool rankIsTrainInComm = (commIt->second.localRank < trainStageSize);

          if (rankIsTrainInComm) {
            int rankInStage = myLocalIdx % trainStageSize;
            int shardDim = td.srcMesh.shardTensorDim;
            int shardIdx = (shardDim >= 0) ? (rankInStage % td.srcMesh.shardCount) : 0;
            int shardCount = (shardDim >= 0) ? td.srcMesh.shardCount : 1;

            size_t localDims[3] = {
              td.srcLocalShape[0],
              td.srcLocalShape.size() >= 2 ? td.srcLocalShape[1] : 1,
              td.srcLocalShape.size() >= 3 ? td.srcLocalShape[2] : 1,
            };
            localDims[td.ndims - 1] *= td.param.elementSize;

            benchInitSourceData((char*)tbe.buffer, localDims, td.ndims, shardDim, shardIdx, shardCount, stream, vi,
                                (int)idx);
          } else if (vi == 0) {
            CUDACHECK(cudaMemsetAsync(tbe.buffer, 0, tbe.allocSize, stream));
          }
        }
        syncAllStreams();
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

        // 2. Run transfers (same code path as timed loop)
        for (size_t idx : pg.transferIndices) runOneTransfer(allTransfers[idx], transferBuffers[idx]);
        syncAllStreams();
        MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

        // 3. Validate on gen ranks
        if (!isTrainer) {
          for (size_t idx : pg.transferIndices) {
            auto& td = allTransfers[idx];
            auto& tbe = transferBuffers[idx];
            auto key = std::make_pair(td.trainStage, td.genStage);
            auto commIt = ppComms.find(key);
            if (commIt == ppComms.end() || !commIt->second.participates) continue;

            int rankInStage = myLocalIdx % genStageSize;
            int shardDim = td.dstMesh.shardTensorDim;
            int shardIdx = (shardDim >= 0) ? (rankInStage % td.dstMesh.shardCount) : 0;
            int shardCount = (shardDim >= 0) ? td.dstMesh.shardCount : 1;

            size_t localDims[3] = {
              td.dstLocalShape[0],
              td.dstLocalShape.size() >= 2 ? td.dstLocalShape[1] : 1,
              td.dstLocalShape.size() >= 3 ? td.dstLocalShape[2] : 1,
            };
            localDims[td.ndims - 1] *= td.param.elementSize;

            bool ok = benchValidateDestData((const char*)tbe.buffer, localDims, td.ndims, shardDim, shardIdx,
                                            shardCount, mpiRank, commIt->second.stream, vi, (int)idx);
            if (!ok) {
              printf("[Rank %d] VALIDATION FAILED (iter %d): %s\n", mpiRank, vi, td.paramName.c_str());
              patternValid = false;
            }
          }
        }

        int localOk = patternValid ? 1 : 0;
        int groupOk = 0;
        MPICHECK(MPI_Allreduce(&localOk, &groupOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
        if (!groupOk) {
          globalValidationPassed = false;
          if (mpiRank == 0) {
            printf("  [VALIDATE] %s (iter %d): FAILED\n", patternName.c_str(), vi);
            fflush(stdout);
          }
          break;
        }
      }

      // Re-zero gen buffers for clean timed iterations
      if (!isTrainer) {
        for (size_t idx : pg.transferIndices) {
          auto& tbe = transferBuffers[idx];
          CUDACHECK(cudaMemset(tbe.buffer, 0, tbe.allocSize));
        }
      }
      MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
    }

    // Timed iterations
    double totalLatMs = 0.0;
    std::vector<double> iterationMs;
    for (int it = 0; it < iterations; it++) {
      MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
      CUDACHECK(cudaDeviceSynchronize());

      auto t0 = std::chrono::high_resolution_clock::now();
      runGroup();
      auto t1 = std::chrono::high_resolution_clock::now();

      double latMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
      totalLatMs += latMs;
      iterationMs.push_back(latMs);
    }

    double avgLatMs = totalLatMs / iterations;
    cumulativeLatencyMs += avgLatMs;
    cumulativeBytes += groupLocalBytes;
    patternRecords.push_back({{"pattern", patternName}, {"iterations_ms", iterationMs},
                              {"average_ms", avgLatMs}, {"transfers", pg.transferIndices.size()}});

    // Per-rank BW for this pattern
    double myBw = (groupLocalBytes > 0 && avgLatMs > 0) ?
                    ((double)groupLocalBytes / (avgLatMs / 1000.0)) / (1024.0 * 1024.0 * 1024.0) :
                    0.0;

    // Gather latency min/max/avg across ranks
    double latMin = 0.0, latMax = 0.0, latSum = 0.0;
    MPICHECK(MPI_Reduce(&avgLatMs, &latMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&avgLatMs, &latMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&avgLatMs, &latSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

    // Gather BW min/max/avg across ranks
    double bwMin = 0.0, bwMax = 0.0, bwSum = 0.0;
    MPICHECK(MPI_Reduce(&myBw, &bwMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&myBw, &bwMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&myBw, &bwSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

    // Gather per-role MB stats. Use INFINITY sentinel for the
    // non-participating role.
    double tMB = (double)trainerLocalBytes / (1024.0 * 1024.0);
    double tMBforMin = isTrainer ? tMB : INFINITY;
    double gMB = (double)genLocalBytes / (1024.0 * 1024.0);
    double gMBforMin = isTrainer ? INFINITY : gMB;

    double tMBmin = 0, tMBmax = 0, tMBsum = 0;
    MPICHECK(MPI_Reduce(&tMBforMin, &tMBmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&tMB, &tMBmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&tMB, &tMBsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

    double gMBmin = 0, gMBmax = 0, gMBsum = 0;
    MPICHECK(MPI_Reduce(&gMBforMin, &gMBmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&gMB, &gMBmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    MPICHECK(MPI_Reduce(&gMB, &gMBsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

    if (mpiRank == 0) {
      printf("%-50s %5zu %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %10.3f "
             "%10.2f %10.2f\n",
             patternName.c_str(), pg.transferIndices.size(), tMBmin, tMBmax, tMBsum / trainNumGpus, gMBmin, gMBmax,
             gMBsum / genNumGpus, latMax, bwMin, bwMax);
      fflush(stdout);
    }
    patternCount++;
  }

  // Aggregate per-rank validation status across the world so the summary
  // and exit code reflect *any* rank's failure, not just rank 0's view.
  if (validate) {
    int localOk = globalValidationPassed ? 1 : 0;
    int worldOk = 0;
    MPICHECK(MPI_Allreduce(&localOk, &worldOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    globalValidationPassed = (worldOk != 0);

    if (mpiRank == 0) {
      printf("\n*** VALIDATION %s ***\n\n", globalValidationPassed ? "PASSED" : "FAILED");
      fflush(stdout);
    }
  }

  // ========================================================================
  // Aggregate Summary
  // ========================================================================
  double cumLatMin = 0.0, cumLatMax = 0.0, cumLatSum = 0.0;
  double cumBytesGlobal = 0.0;
  double dCumBytes = (double)cumulativeBytes;
  MPICHECK(MPI_Reduce(&cumulativeLatencyMs, &cumLatMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&cumulativeLatencyMs, &cumLatMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&cumulativeLatencyMs, &cumLatSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&dCumBytes, &cumBytesGlobal, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

  // Per-rank BW for min/max/avg
  double myBwGBs = (cumulativeBytes > 0 && cumulativeLatencyMs > 0) ?
                     ((double)cumulativeBytes / (cumulativeLatencyMs / 1000.0)) / (1024.0 * 1024.0 * 1024.0) :
                     0.0;

  double bwMin, bwMax, bwSum;
  MPICHECK(MPI_Reduce(&myBwGBs, &bwMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&myBwGBs, &bwMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&myBwGBs, &bwSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

  // Trainer-only stats
  double trainerBw = isTrainer ? myBwGBs : 0.0;
  double trainerBwForMin = isTrainer ? myBwGBs : INFINITY;
  double tbMin, tbMax, tbSum;
  MPICHECK(MPI_Reduce(&trainerBwForMin, &tbMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&trainerBw, &tbMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&trainerBw, &tbSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

  // Generator-only stats
  double genBw = isTrainer ? 0.0 : myBwGBs;
  double genBwForMin = isTrainer ? INFINITY : myBwGBs;
  double gbMin, gbMax, gbSum;
  MPICHECK(MPI_Reduce(&genBwForMin, &gbMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&genBw, &gbMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
  MPICHECK(MPI_Reduce(&genBw, &gbSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));

  if (mpiRank == 0) {
    printf("\n==================================================\n");
    printf("       MODEL TRANSFER BENCHMARK RESULTS\n");
    printf("==================================================\n");
    printf("Model  : %s\n", modelConfigPath.c_str());
    printf("System : %s\n", systemConfigPath.c_str());
    printf("Trainer: TP=%d, CP=%d, EP=%d, DP=%d, PP=%d\n", trainCfg.tp, trainCfg.cp, trainCfg.ep, trainCfg.dp,
           trainCfg.pp);
    printf("Generator: TP=%d, CP=%d, EP=%d, DP=%d, PP=%d\n", genCfg.tp, genCfg.cp, genCfg.ep, genCfg.dp, genCfg.pp);
    printf("Params benchmarked: %d patterns, %zu transfers\n", patternCount, allTransfers.size());
    printf("Iterations: %d (warmup: %d)\n", iterations, warmup);

    printf("\n--- Cumulative (sum across all patterns) ---\n");
    printf("Total data (all ranks): %.2f MB\n", cumBytesGlobal / (1024.0 * 1024.0));
    printf("Latency  Min=%.3f  Max=%.3f  Avg=%.3f ms\n", cumLatMin, cumLatMax, cumLatSum / mpiSize);
    double aggBw = (cumBytesGlobal / (cumLatMax / 1000.0)) / (1024.0 * 1024.0 * 1024.0);
    printf("Aggregate bandwidth (using max latency): %.2f GB/s\n", aggBw);

    printf("\n--- Per-rank bandwidth (all %d ranks) ---\n", mpiSize);
    printf("  Min=%.2f  Max=%.2f  Avg=%.2f GB/s\n", bwMin, bwMax, bwSum / mpiSize);

    printf("\n--- Trainers only (%d ranks) ---\n", trainNumGpus);
    printf("  Min=%.2f  Max=%.2f  Avg=%.2f GB/s\n", tbMin, tbMax, tbSum / trainNumGpus);

    printf("\n--- Generators only (%d ranks) ---\n", genNumGpus);
    printf("  Min=%.2f  Max=%.2f  Avg=%.2f GB/s\n", gbMin, gbMax, gbSum / genNumGpus);

    printf("==================================================\n");
    fflush(stdout);
  }

  // ========================================================================
  // Cleanup
  // ========================================================================
  if (const char* directory = getenv("MODEL_BENCH_METRICS_DIR")) {
    CUDACHECK(cudaDeviceSynchronize());
    CUDACHECK(cudaMemGetInfo(&memoryFree, &memoryTotal));
    processRecord["steady_used_bytes"] = memoryTotal - memoryFree;
    processRecord["patterns"] = patternRecords;
    processRecord["cumulative_ms"] = cumulativeLatencyMs;
    processRecord["validated"] = validate && globalValidationPassed;
    const std::string path = std::string(directory) + "/rank-" + std::to_string(mpiRank) + ".json";
    try {
      modelBenchWriteMetrics(path, processRecord);
    } catch (const std::exception& error) {
      fprintf(stderr, "ERROR: rank %d metrics export %s failed: %s\n", mpiRank, path.c_str(), error.what());
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
  for (auto& [key, entry] : ppComms) {
    if (entry.participates) CUDACHECK(cudaStreamSynchronize(entry.stream));
  }
  if (usePersistent) {
    for (auto& tbe : transferBuffers)
      if (tbe.request) NCCLCHECK(ncclM2nReshardDestroy(tbe.request));
    NCCLCHECK(ncclM2nConnectorDestroy(connector));
  }
  NCCLCHECK(ncclM2nFinalize(m2nHandle));
  if (connectorComm) {
    NCCLCHECK(ncclCommFinalize(connectorComm));
    NCCLCHECK(benchWaitCommReady(connectorComm));
    NCCLCHECK(ncclCommDestroy(connectorComm));
  }

  if (apiMode == ReshardApiMode::Window) {
    for (size_t i = 0; i < allTransfers.size(); i++) {
      auto& tbe = transferBuffers[i];
      if (!tbe.buffer) continue;
      auto key = std::make_pair(allTransfers[i].trainStage, allTransfers[i].genStage);
      auto commIt = ppComms.find(key);
      if (commIt != ppComms.end() && commIt->second.comm) {
        NCCLCHECK(benchWaitCommReady(commIt->second.comm));
        NCCLCHECK(ncclCommWindowDeregister(commIt->second.comm, tbe.window));
      }
    }
    // Complete deregistration before releasing the buffers.
    for (auto& [key, entry] : ppComms) {
      if (entry.participates) NCCLCHECK(benchWaitCommReady(entry.comm));
    }
  }
  for (auto& tbe : transferBuffers) {
    if (!tbe.buffer) continue;
    if (apiMode == ReshardApiMode::Default) {
      CUDACHECK(cudaFree(tbe.buffer));
    } else {
      NCCLCHECK(ncclMemFree(tbe.buffer));
    }
  }

  for (auto& [key, entry] : ppComms) {
    if (entry.ownsStream) CUDACHECK(cudaStreamDestroy(entry.stream));
    if (entry.comm) {
      NCCLCHECK(benchWaitCommReady(entry.comm));
      NCCLCHECK(ncclCommDestroy(entry.comm));
    }
  }

  MPICHECK(MPI_Finalize());

  // Propagate validation result to exit code. Without this, a corrupted
  // reshard prints VALIDATION FAILED but the process exits zero — the
  // caller (CI, driver script) has no way to spot the failure.
  int validationRc = (validate && !globalValidationPassed) ? 1 : 0;
  if (mpiRank == 0) {
    if (validationRc == 0) printf("\nBenchmark completed successfully!\n");
    else printf("\nBenchmark completed with VALIDATION FAILURES.\n");
  }

  return validationRc;
}

#endif // M2N_MODEL_BENCH_METADATA_ONLY
