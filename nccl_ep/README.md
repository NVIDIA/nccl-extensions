# NCCL EP (Expert Parallelism) API

NCCL EP is a high-performance NCCL API extension for efficient Mixture-of-Experts (MoE) communication.
It provides optimized dispatch and combine primitives for Expert Parallelism (EP) across distributed GPU systems
implemented on top of NCCL Device API: Load-Store Accessible (LSA) and GPU-Initiated Networking (GIN) operations.

# Maintainers

| GitHub         | Areas                       |
|----------------|-----------------------------|
| @artpol84      | APIs, new features, layouts |
| @kwen2501      | APIs, integration           |
| @sb17v         | Kernels, build systems      |
| @nv-lschneider | Kernels, mnnvl              |
| @kgioioso      | GIN, NCCL                   |

# Table of Contents

- [Overview](#overview)
  - [Key Features](#key-features)
  - [Quick Start](#quick-start)
- [Usage](#usage)
  - [Prerequisites](#prerequisites)
  - [Building](#building)
  - [Running](#running)
- [Core Concepts](#core-concepts)
  - [Key Data Structures](#key-data-structures)
  - [Algorithm-related configurations](#algorithm-related-configurations)
  - [HT-specific modifiers](#ht-specific-modifiers)
  - [LL-specific modifiers](#ll-specific-modifiers)
  - [Zero-copy](#zero-copy)
  - [Custom Allocators](#custom-allocators)
  - [Elastic (GPU + CPU) receive buffers](#elastic-gpu--cpu-receive-buffers)
  - [API Reference](#api-reference)
- [Execution Modes](#execution-modes)
- [Usage Examples](#usage-examples)

**Guides**

- [API Reference](docs/documentation/api_reference.md) — every public entry point
- [JIT Kernel Compilation](docs/documentation/jit.md) — runtime `nvcc` knobs, paths, and cache
- [Quantization](docs/documentation/quantization.md) — dispatch and combine recipes
- [Zero-Copy](docs/documentation/zero_copy.md) — direct peer access to caller buffers
- [Recv Overflow Policy](docs/documentation/overflow_policy.md) — HT trap / drop behavior
- [HT Eager Mode](docs/documentation/eager_mode.md) — per-routing recv sizing
- [Execution Modes](docs/documentation/execution_modes.md) — synchronous and staged semantics
- [Usage Examples](docs/documentation/usage_examples.md) — end-to-end HT and LL walkthroughs
- [Custom Allocators](docs/documentation/custom_allocators.md) — routing internal allocations through a caller pool
- [Elastic Receive Buffers](docs/documentation/elastic_buffers.md) — GPU + CPU backed recv tensors
- [Reading ep_bench Results](docs/documentation/benchmark_analysis.md) — effective bus bandwidth: which bytes the HT columns count for the selected routing, and why that is not observed link traffic

# Overview

The NCCL EP API extends NCCL with native support for efficient MoE communication patterns. It provides optimized implementations for token "dispatch" and expert output "combine" operations, which are an important components of modern large language models employing sparse MoE architectures.

NCCL EP brings the performance benefits of modern device-initiated MoE libraries into the NCCL ecosystem with a unified API. NCCL EP provides unified `ncclEpDispatch` and `ncclEpCombine` primitives that allow selecting the appropriate algorithm based on workload characteristics.

Currently, two distinct communication algorithms tailored for different workload characteristics are supported:

* **Low-Latency (LL)** - optimized for small batch sizes and latency-sensitive workloads (i.e., LLM inference). To minimize latency, it uses direct point-to-point all-to-all communication with experts.

* **High-Throughput (HT)** - optimized for training and inference prefilling with large batch sizes. HT mode implements hierarchical communication patterns, relying on NVLink for intra-node aggregation, and on RDMA for inter-node communication. The implementation leverages Hopper architecture features, including warp-specialized pipelines, and TMA (Tensor Memory Accelerator) operations.

NCCL EP relies on NCCL Device API, using GIN `put`/`signal` operations for RDMA and LSA load/store operations for NVLink communication, eliminating CPU involvement in the critical path while inheriting NCCL topology detection and plugin architecture.

## Key Features

- **Staged Execution** (LL mode only): Enable computation-communication overlap through a `send-only` flag.
- **Automatic Tuning**: Let the API auto-tune buffer sizes, queue pairs, and channels.

## Quick Start

### C API

```c
// Group management. Custom allocator (if any) is set via config.alloc
// (ncclEpAllocConfig_t); zero-init uses cudaMalloc/cudaFree.
ncclEpCreateGroup(&ep_group, comm, &config);
ncclEpGroupDestroy(ep_group);

// Handle management. Both calls take the routing as `const ncclEpTensor_t*`.
// Here `topk_idx` is a caller-owned descriptor passed by address; a heap
// descriptor from ncclEpTensorAlloc would be passed directly instead. The
// routing it carries is cached in the handle and reused by all dispatches
// until ncclEpUpdateHandle is called with new routing.
// `layout_info` is an optional ncclEpLayoutInfo_t* whose fields advertise
// device-side metadata tensors (expert_counters, src_rank_counters,
// expert_offsets, recv_total_counter).
ncclEpCreateHandle(&handle, ep_group, layout, &topk_idx, layout_info, handle_cfg, stream);
ncclEpUpdateHandle(handle, &new_topk_idx, layout_info, stream);  // optional: refresh routing
ncclEpHandleDestroy(handle);

// Communication operations. inputs / outputs are named-struct pointers
// (ncclEpDispatchInputs_t / ncclEpDispatchOutputs_t /
// ncclEpCombineInputs_t / ncclEpCombineOutputs_t); each cross-boundary
// tensor lives in a named field as a `ncclEpTensor_t*`.
ncclEpDispatch(handle, &dispatch_in, &dispatch_out, layout_info, &dispatch_cfg, stream);
ncclEpCombine(handle, &combine_in, &combine_out, &combine_cfg, stream);
ncclEpComplete(handle, config, stream);  // LL mode only
```

### Python API

Install nccl4py, which includes the NCCL EP Python bindings as `nccl.ep`. Only CUDA 13 is supported as of now.

```bash
$ pip install nccl4py[cu13]
```

Import and use NCCL EP in a python application
```python
from nccl.ep import NCCLLibrary, NCCL_EP_ALGO_LOW_LATENCY

nccl_lib = NCCLLibrary()
# Use nccl_lib.ncclEpDispatch, ncclEpCombine, etc.
```

### Benchmarking

For microbenchmarking, NCCL EP provides the performance evaluation tool [`ep_bench`](ep_bench.cu).
Run `ep_bench --help` for the full option list. For debugging, `--disable-token-dropping`
makes Low-Latency runs route every token (no random `-1` sentinels in the topk table),
giving deterministic, drop-free routing.

### LL device API

See the [CUDA and CuTe DSL examples](examples/README.md) for a complete
exchange in one kernel and the [Device benchmark guide](docs/documentation/ep_device_bench.md)
for a Host and Device latency comparison.

### EP waves

An EP wave is one logical exchange on a prepared device handle. Dispatch opens
the exchange. Recv makes the incoming rows available to the application, and
Return and Combine deliver the results. `ncclEpDevReleaseMetadata` retires the
exchange after Combine and releases its staging storage. Call it again if it
returns `ncclInProgress` because a local role is still running. When peer
acknowledgments are required, metadata release waits for them and reports a
timeout as an error.

An application can give a microbatch or an expert partition its own EP wave by
issuing a separate Dispatch. One wave can contain rows for many experts and
many receive tiles. Whole-wave Return covers all result rows on the calling
rank for that exchange. With fine-grained Return, the application can submit
those rows in several calls within the same wave.

### Receive readiness and Return

Set `streaming_return` to `NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY` (the default)
to return the entire wave's local result rows in one role. With
`NCCL_EP_DEV_RETURN_ALLOW_PARTIAL`, the caller can use the whole-wave or
selected-row overloads of `ncclEpDevReturn`. Both publish completion per
result row in that mode. Use one submission style per wave and submit each
valid row exactly once.

Set `recv_tile_tokens` to a power of two from 32 through 1024 to publish tile
readiness, or to zero to disable tiling. Tiling works with either Return mode.
Use the same settings on every rank. `ncclEpDevRecv` exposes the incoming rows
in both modes.

Enable tiling or partial Return to query readiness. With both disabled,
`ncclEpDevTryRecv` returns `ncclInvalidUsage` even after Recv finishes. In
that case, use stream ordering or synchronize with all Recv workers before
reading the receive buffer.

Use `ncclEpDevTryRecv(handle, source_or_expert, row_chunk_index, &view)` to
query a tile when tiling is enabled. Omit `row_chunk_index` to query the whole
group, one source rank in rank-major layout or one local expert in expert-major
layout. The query returns `ncclInProgress` while the selected rows are pending.
A successful query of padding reports zero valid rows.

| Layout | Whole group ready | Tile ready |
| --- | --- | --- |
| Rank-major | When all rows from the source are ready | Once the tile's valid rows arrive, even for a short tile |
| Expert-major | When Recv finishes | Full tiles can be ready during Recv. Short tiles wait for Recv to finish. |

Write results in the prepared `return_in_window` at the view's `wave_slot`
and `row_base`. Match `Hidden`, `TopK`, and `Index` to the prepared handle.
Call `ncclEpDevReturn<Hidden, TopK, Index>(handle, source_or_expert, row_chunk_index)`
to submit one tile, or omit `row_chunk_index` to submit the entire group.
With partial Return enabled, these calls wait only for the selected rows.
For example, once a source's first tile is ready and its results are written,
a Return CTA can send that tile while Recv continues copying other rows.
In rank-major layout, `ncclEpDevReturn<Hidden, TopK, Index>(handle, row_indices, count)`
takes a device array of explicit row indices and waits for Recv to finish. Padding
indices are skipped. Keep any group that waits for rows resident alongside
the Recv workers. Synchronize consumers with the thread that acquired the
view before they read the rows, and publish results to the Return group
before it reads `return_in_window`.

Finish application accesses and complete Return and Combine before releasing
the wave. Receive queries and partial Return follow FIFO order. If waves A
and B are in flight, they address A until `ncclEpDevReleaseMetadata` retires
A, even if Recv has finished B. The view expires at release. Its `wave_slot`
is a reusable buffer index and cannot identify a wave across releases.

The [CUDA qualification](tests/ll_device_api_qualification.cu) shows concurrent
Recv and tile Return in separate CTAs.

To qualify the same Return modes over GIN, allocate two GIN-capable nodes
with one GPU per node and build the MPI runner against the same NCCL and EP
build. The runner checks that the plan has fabric peers.

```sh
export NCCL_HOME=/path/to/nccl-build MPI_HOME=/path/to/mpi
export LD_LIBRARY_PATH="$PWD/build/lib:$NCCL_HOME/lib:$MPI_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
make -C nccl_ep/tests ll-device-api-roundtrip-mpi NVCC_GENCODE='<gencode for your GPU>'
NCCL_MNNVL_ENABLE=0 NCCL_EP_LL_CFT=0 NCCL_EP_LL_HIER_DISPATCH=0 \
    "$MPI_HOME/bin/mpirun" -x LD_LIBRARY_PATH -np 2 --map-by ppr:1:node \
    ./build/test/nccl_ep/ll_device_api_roundtrip_mpi
```

CUDA translation units can narrow the compiled variants with
`NCCL_EP_DEV_RECV_OUTPUTS` and `NCCL_EP_DEV_STREAMING` before including
`nccl_ep_device.cuh`. The receive-output mask selects
`NCCL_EP_DEV_RECV_OUTPUTS_MASK_OUT` and `NCCL_EP_DEV_RECV_OUTPUTS_TILES`.
The streaming mask selects bits for the `streaming` values reported by
`ncclEpGetDevHandleInfo`. Calls requiring excluded variants return
`ncclInvalidUsage`. Kernels using whole-wave Return without tiling or an
output mask can compile without row-progress tracking.

```cpp
#define NCCL_EP_DEV_RECV_OUTPUTS 0
#define NCCL_EP_DEV_STREAMING NCCL_EP_DEV_BIT(NCCL_EP_DEV_STREAMING_OFF)
#include <nccl_ep_device.cuh>
```

### Common scenarios

This section provides a high-level overview of the input, output, and layout
metadata tensors expected by the API for common scenarios. Each cross-boundary
tensor lives in a named field of one of the API's struct types
(`ncclEpDispatchInputs_t`, `ncclEpDispatchOutputs_t`, `ncclEpLayoutInfo_t`,
`ncclEpCombineInputs_t`, `ncclEpCombineOutputs_t`); the **Struct** column
names the struct and the **Field** column names the field within it.

#### Used notation

**Dimensions:**
* B = batch size
* H = hidden dimension
* L = number of local experts
* K = top K
* R = number of ranks (nRanks)
* N(r) = number of tokens targeting rank r

For quantization recipes, tensor contracts, and `max_token_bytes` sizing, see
[Quantization](docs/documentation/quantization.md).


#### LL mode, expert-major layout (same data type)

| Operation | Struct           | Field           | Dims              |
|:---------:|:-----------------|:----------------|:-----------------:|
| Dispatch  | dispatch_inputs  | tokens          | [B x H]           |
|           | dispatch_outputs | tokens          | [L x (R x B) x H] |
|           | layout_info      | expert_counters | [L]               |
| Combine   | combine_inputs   | tokens          | [L x (R x B) x H] |
|           | combine_outputs  | tokens          | [B x H]           |
|           | combine_outputs  | topk_weights    | [B x K]           |

The combine kernel applies the per-token routing weights on the receive side, so
`combine_outputs.topk_weights` is required.

#### LL mode, rank-major layout (same data type)

Tokens arrive grouped by source rank with no expert dimension, so dispatch also
returns per-slot routing metadata and the caller pre-reduces across local experts
before combine.

| Operation | Struct           | Field             | Dims        |
|:---------:|:-----------------|:------------------|:-----------:|
| Dispatch  | dispatch_inputs  | tokens            | [B x H]     |
|           | dispatch_inputs  | topk_weights      | [B x K]     |
|           | dispatch_outputs | tokens            | [R x B x H] |
|           | dispatch_outputs | topk_weights      | [R x B x K] |
|           | dispatch_outputs | topk_idx          | [R x B x K] |
|           | layout_info      | src_rank_counters | [R]         |
| Combine   | combine_inputs   | tokens            | [R x B x H] |
|           | combine_outputs  | tokens            | [B x H]     |

Note `src_rank_counters`, not `expert_counters`. The caller applies the weights
during its own pre-reduction, so `combine_outputs.topk_weights` is left unset.

#### LL mode, flat layout (same data type)

The rank-major rows compacted into 2D tensors of `R * B` rows, as in the HT flat
layout: the rows of all source ranks are back to back, so rows `[0, N)` are
live, where `N` is the number of tokens this rank received. The rows of one
source rank are contiguous. Everything else is as in the rank-major layout,
including the caller's pre-reduction and combine.

| Operation | Struct           | Field              | Dims          |
|:---------:|:-----------------|:-------------------|:-------------:|
| Dispatch  | dispatch_inputs  | tokens             | [B x H]       |
|           | dispatch_inputs  | topk_weights       | [B x K]       |
|           | dispatch_outputs | tokens             | [(R x B) x H] |
|           | dispatch_outputs | topk_weights       | [(R x B) x K] |
|           | dispatch_outputs | topk_idx           | [(R x B) x K] |
|           | layout_info      | recv_total_counter | [1]           |
|           | layout_info      | src_rank_counters  | [R]           |
|           | layout_info      | src_rank_offsets   | [R]           |
| Combine   | combine_inputs   | tokens             | [(R x B) x H] |
|           | combine_outputs  | tokens             | [B x H]       |

`recv_total_counter` receives `N`, `src_rank_counters` the rows per source
rank and `src_rank_offsets` the first row of each source rank's block; all
three are optional. Every `topk_idx` row past `N` holds `-1`, so the live rows
can also be found without reading the total. The order of the source ranks'
blocks is unspecified: it depends on the placement and on the dispatch kernel.
A source rank without rows gets an offset in `[0, N]`. Output is staged only:
a dispatch with a zero-copy output window returns `ncclInvalidUsage`. The
rank-major 3D shape is not accepted for a flat handle.

#### LL mode, compact rank-major layout (same data type)

A rank-major handle created with `ncclEpHandleConfig_t::dispatch_output_compact`
uses the flat shapes above and guarantees the order: the blocks of the source
ranks are back to back from row 0 in ascending source-rank order, on every
dispatch kernel and whatever `NCCL_EP_LL_FLAT_PLACEMENT` says. Source rank `r`
owns rows `[src_rank_offsets[r], src_rank_offsets[r] + src_rank_counters[r])`.

| Operation | Struct      | Field              | Dims |
|:---------:|:------------|:-------------------|:----:|
| Dispatch  | layout_info | recv_total_counter | [1]  |
|           | layout_info | src_rank_counters  | [R]  |
|           | layout_info | src_rank_offsets   | [R]  |

`src_rank_counters` is required; the other two are optional. `src_rank_offsets` is the prefix sum of
`src_rank_counters`; a source rank that sent nothing here, or a masked one, has
a count of zero and the offset of the next block. The restrictions of the flat
layout apply.


#### HT mode (same data type)

HT mode supports `NCCL_EP_LAYOUT_FLAT` and `NCCL_EP_LAYOUT_EXPERT_MAJOR`.
With `NCCL_EP_LAYOUT_FLAT`, dispatch output is a contiguous 2D sequence of N(r) received tokens with no rank-major or expert-major structure.
With `NCCL_EP_LAYOUT_EXPERT_MAJOR`, dispatch output is grouped by local expert, optionally padded via `dispatch_output_per_expert_alignment`.

**Handle creation**

| Operation | Struct      | Field           | Dims |
|-----------|:------------|:----------------|:----:|
| Create    | layout_info | expert_counters | [L]  |


**Forward pass**

`topk_idx` is supplied once via `ncclEpCreateHandle` (or refreshed via
`ncclEpUpdateHandle`) and cached on the handle; subsequent dispatches reuse it.

| Operation | Struct           | Field        | Dims       |
|:---------:|:-----------------|:-------------|:----------:|
| Dispatch  | dispatch_inputs  | tokens       | [B x H]    |
|           | dispatch_inputs  | topk_weights | [B x K]    |
|           | dispatch_outputs | tokens       | [N(r) x H] |
|           | dispatch_outputs | topk_weights | [N(r) x K] |
|           | dispatch_outputs | topk_idx     | [N(r) x K] |
| Combine   | combine_inputs   | tokens       | [N(r) x H] |
|           | combine_outputs  | tokens       | [B x H]    |

**Backward pass**

Compared to the Forward pass, the Backward pass requires per-token routing
weights to be passed as `combine_inputs.topk_weights` and returned via
`combine_outputs.topk_weights`.

| Operation | Struct           | Field            | Dims       |
|:---------:|:-----------------|:-----------------|:----------:|
| Dispatch  | dispatch_inputs  | tokens           | [B x H]    |
|           | dispatch_inputs  | topk_weights     | [B x K]    |
|           | dispatch_outputs | tokens           | [N(r) x H] |
|           | dispatch_outputs | topk_weights     | [N(r) x K] |
|           | dispatch_outputs | topk_idx         | [N(r) x K] |
| Combine   | combine_inputs   | tokens           | [N(r) x H] |
|           | combine_inputs   | **topk_weights** | [N(r) x K] |
|           | combine_outputs  | tokens           | [B x H]    |
|           | combine_outputs  | **topk_weights** | [B x K]    |


# Usage

## Prerequisites

### Dependencies

| Component | Version                    | Notes                             |
|-----------|----------------------------|-----------------------------------|
| CUDA      | 13+                        | Required                          |
| NCCL      | 2.29+                      | With Device API and GIN support   |
| MPI       | Any (OpenMPI, MPICH, etc.) | Required for multi-process launch |
| GPU       | Hopper (H100) or Blackwell | Tested configurations             |

### Discover compute capabilities

Use `nvidia-smi` command to detect the compute capabilities of your NVIDIA GPU.

For example, on Hopper system with `compute_cap` of `90`, the output looks like below:
```bash
$ nvidia-smi --query-gpu=compute_cap --format=csv
compute_cap
9.0
...
```

### Set the environment

```
export COMPUTE_CAP=<discovered compute_cap>
export CUDA_HOME=/path/to/cuda
export MPI_HOME=/path/to/openmpi
export PATH="${CUDA_HOME}/bin:${MPI_HOME}/bin:$PATH"
```

## Building

### Step 1: Get NCCL

This repo vendors a compatible NCCL build via git submodule at
`third_party/nccl`. Build it once:

```bash
make nccl-submodule   # -> third_party/nccl/build/{include,lib}
```

The EP unit tests use the independently pinned GoogleTest submodule at
`third_party/googletest`; they do not rely on a copy inside NCCL.

`NCCL_HOME` defaults to `third_party/nccl/build` automatically — no export
needed. To use your own NCCL build instead (e.g. a different version, or one
with custom patches), set `NCCL_HOME` to override the default:

```bash
export NCCL_HOME=/path/to/your/nccl/build
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/lib64:${CUDA_HOME}/extras/CUPTI/lib64:${NCCL_HOME}/lib:$LD_LIBRARY_PATH"
export PATH="${CUDA_HOME}/bin:${NCCL_HOME}/bin:${MPI_HOME}/bin:$PATH"
```

### Step 2: Build NCCL EP Library and Test

```bash
make -C nccl_ep MPI=1 \
       NVCC_GENCODE="-gencode=arch=compute_${COMPUTE_CAP},code=sm_${COMPUTE_CAP}"
```

Once `make` command is successfuly completed, the following files will be created:
- `${BUILDDIR}/lib/libnccl_ep.a` - Static library
- `${BUILDDIR}/lib/libnccl_ep.so` - Shared library (for Python bindings)
- `${BUILDDIR}/include/nccl_ep.h` - C API header
- `${BUILDDIR}/test/nccl_ep/ep_test` - Test application for both Low-Latency and High-Throughput modes
- `${BUILDDIR}/test/nccl_ep/ep_bench` - Benchmark application for both Low-Latency and High-Throughput modes
- `${BUILDDIR}/test/nccl_ep/ep_device_bench` - Host and Device LL comparison (build with the `ep_device_bench` target)

`BUILDDIR` defaults to `<repo>/build`. Set `BUILDDIR=/path/to/build` to place
all NCCL EP outputs elsewhere.

## Running

### Environment Setup

`NCCL_EP_DISPATCH_TOKENS_PER_CHUNK` overrides the HT dispatch chunk without changing combine. It applies only within one LSA team. Use a positive multiple of 32 that divides the shared `NCCL_EP_TOKENS_PER_CHUNK` value (or its resolved default). Invalid requests are warned about and retain the shared chunk.

When unset, NCCL EP selects the dispatch chunk automatically. Set `NCCL_EP_ENV_VERBOSE=1` to report the resolved chunks.

Make sure to set the generic environment according to the
[Set the environment](#set-the-environment) section.

```bash
# NCCL GIN configuration recommended for multi-node RDMA:
export NCCL_GIN_TYPE=3  # GDAKI - GPU Direct Async Kernel-Initiated
```

For debugging, the following variables can be set

```bash
export NCCL_DEBUG=INFO        # Enable NCCL debug output
export NCCL_DEBUG_SUBSYS=ALL  # All subsystems
export NCCL_EP_DEBUG=1        # NCCL-EP diagnostics, including zero-copy selection and fallback reasons
export NCCL_EP_ENV_VERBOSE=true  # Resolved NCCL-EP environment at group creation
export NCCL_EP_JIT_LOG=1      # Runtime kernel-compilation diagnostics (see docs/documentation/jit.md)
```

> **Runtime kernel compilation.** NCCL EP compiles some device kernels on first
> use, so a deployment needs a reachable `nvcc`, the kernel/NCCL/CUDA headers, and
> a writable cache directory (default `/tmp/nccl_ep/jit`). A build that stays
> where it was built needs no configuration; relocated installs, wheels,
> containers, and read-only filesystems do. See
> [JIT Kernel Compilation](docs/documentation/jit.md) for every knob, including `NCCL_EP_HOME`.

#### NCCL EP compatibility with newer NCCL runtimes

- Builds compiled against NCCL >= 2.31 work with newer NCCL runtimes without additional configuration.
- LL CFT (`NCCL_EP_LL_CFT=1`) additionally needs NCCL >= 2.32 headers (`NCCL_WIN_CFT_COUNTED`) and CUDA 13.3+ at build time. Otherwise the library builds without it and rejects `NCCL_EP_LL_CFT=1`.
- Builds compiled against NCCL >= 2.30.5 and < 2.31 must enable
  `NCCL_DEV_API_JIT` when running with a newer NCCL runtime.
- Builds compiled against NCCL < 2.30.5 must use the same NCCL version at build time and runtime.

```bash
export NCCL_HOME=/path/to/nccl-2.31
export LD_LIBRARY_PATH="${NCCL_HOME}/lib:${LD_LIBRARY_PATH:-}"
export NCCL_DEV_API_JIT=1
```

> The runtime lib and headers must come from the same NCCL installation; mixing Device API layouts is unsupported.
> Forward compatibility is unsupported: the runtime NCCL version must not be older than the build version.

Set `NCCL_EP_ENABLE_NUCS=1` to request NVLink utilization-centric scheduling communication kernels.
It is disabled by default and requires the library to be built with CUDA 13.3 or newer headers
and run with a CUDA 13.3 or newer driver.

`NCCL_EP_DETERMINISTIC` (default `0`, read at `ncclEpCreateGroup`) is a general switch for outputs that
would otherwise depend on kernel scheduling. Set it to `1` to make them deterministic. It currently covers the
row order inside each HT expert-major expert zone: (source rank, source token). Only HT expert-major pull
dispatch with pull-count metadata (not `NCCL_EP_HT_AG_SCAN_MODE`) changes: under `0` it fills each zone in
arrival order. Other paths, including the expert-major local permute, give the same output under both values.
For an LL flat output it also fixes the order of the source ranks' blocks, and so `src_rank_offsets`: every
dispatch kernel then places by `prefix` (see `NCCL_EP_LL_FLAT_PLACEMENT`), in ascending source rank, on the
LSA-CFT kernel after the rank's own block. The rows inside a block keep their arrival order.
Under `1`, these are still not deterministic: LL dispatch, whose rows inside an expert zone or a source rank's
block follow arrival order; a signaled pull dispatch (`outputs->dispatch_signal`), whose rows follow pull order; and a pull dispatch that receives more
rows than its FLAT capacity, whose zones use arrival order. Row order inside an expert zone is not part of the
API contract (see `ep_enums.h`). Ranks need not agree on the value: each receiver builds its own zone order.

### High-Throughput tuning

```bash
# Override the HT dispatch/combine tokens-per-chunk. HT mode only; resolved once
# per layout at ncclEpCreateGroup. Must be a multiple of 32 (non-conforming values
# are rounded up with a warning). When unset, the chunk size defaults to:
#   - RDMA / multi-node configs:  64
#   - LSA-only / single-node:     NUM_OF_TOKENS_PER_GROUP (4) * resolved SM count,
#                                 rounded up to a multiple of 32
# Not used by dispatch or combine with NCCL_EP_HT_GIN_PROTOCOL=UNORDERED on multi-node configs.
export NCCL_EP_TOKENS_PER_CHUNK=128

# NCCL_EP_HT_GIN_PROTOCOL=UNORDERED only: dispatch token batching granularity.
# One network transfer carries this many tokens (64 = 64 tokens in one go), and
# the receiver waits for the whole batch to land before processing it. Smaller
# batches cost more network resources (transfers and GIN signals) but flow
# faster than large ones, so performance peaks in between. Default 64. When
# unset on multi-node, the default is raised as needed to keep the GIN contexts
# within the GIN resource budget: more tokens per rank, more SMs or more nodes
# need larger batches. NCCL_EP_HT_GIN_UNORDERED_RELAX_RESOURCE_BUDGET=1 (below)
# keeps the default. A value that is set is used as given, so one smaller than
# that can make GIN context creation fail at group creation. Accepted values are
# 1 to 4096; any other value is ignored with a warning, as if unset.
# NCCL_EP_ENV_VERBOSE=true prints the value in use. Must be the same on all
# ranks.
export NCCL_EP_UNORDERED_DISPATCH_TOKENS_PER_BATCH=64

# NCCL_EP_HT_GIN_PROTOCOL=UNORDERED only: combine token batching granularity,
# as for dispatch above. Default 32, raised the same way when unset.
export NCCL_EP_UNORDERED_COMBINE_TOKENS_PER_BATCH=32

# NCCL_EP_HT_GIN_PROTOCOL=UNORDERED only: 1 keeps the defaults of the two
# variables above instead of raising them to the GIN resource budget, for GIN
# backends whose contexts fit the defaults. Off by default. Has no effect on a
# value that is set. Must be the same on all ranks.
export NCCL_EP_HT_GIN_UNORDERED_RELAX_RESOURCE_BUDGET=1

# Dump every resolved NCCL EP environment variable (name + value, or "unset")
# at group creation, including NCCL_EP_TOKENS_PER_CHUNK.
export NCCL_EP_ENV_VERBOSE=true
```

HT dispatch and combine automatically adjust their pipeline configuration to
fit the device shared-memory (SMEM) limit. The following variables override the
pipeline defaults:

```bash
# Optional dispatch overrides with defaults
export NCCL_EP_DISPATCH_NUM_STAGES=12
export NCCL_EP_DISPATCH_NUM_PIPELINES=2

# Optional combine overrides with defaults
export NCCL_EP_COMBINE_NUM_STAGES_G2S=12  # 4 with multiple LSA teams
export NCCL_EP_COMBINE_NUM_STAGES_S2G=2
export NCCL_EP_COMBINE_NUM_PIPELINES=2    # 1 with multiple LSA teams
```

More stages or pipelines can improve overlap but consume more SMEM. Explicit
overrides are not reduced by the automatic tuner, and the operation returns
`ncclInvalidArgument` if the requested configuration cannot fit. When unset, the
tuner selects stage and pipeline counts that fit while preserving as much
overlap as possible. Leave these variables unset unless tuning a representative
workload. With `NCCL_EP_ENV_VERBOSE=true`, NCCL EP also prints the requested and
selected pipeline configuration, SMEM usage, and device limit when an HT kernel
configuration is first used.

Dispatch/combine SM-budget controls (LL and HT):

    # Legacy fallback: used by both operations unless overridden below
    export NCCL_EP_COMM_SMS=32

    # Independent operation overrides
    export NCCL_EP_DISPATCH_SMS=12
    export NCCL_EP_COMBINE_SMS=24

    # HT-only backward overrides (pass_direction = NCCL_EP_BWD_PASS); unset inherits forward
    export NCCL_EP_DISPATCH_BWD_SMS=16
    export NCCL_EP_COMBINE_BWD_SMS=32

    # Shuffle and preprocessing default to all device SMs
    export NCCL_EP_SHUFFLE_SMS=<number_of_sms>
    export NCCL_EP_PREPROCESS_NUM_SMS=<number_of_sms>

    # HT signaled combine split, off unless the push one is set: SMs of the last chunk's push and
    # reduce (reduce unset: the other chunks' reduce SMs)
    export NCCL_EP_HT_COMBINE_PUSH_LAST_CHUNK_SMS=<number_of_sms>
    export NCCL_EP_HT_COMBINE_REDUCE_LAST_CHUNK_SMS=<number_of_sms>

Each operation resolves its budget independently. Precedence, highest first,
is its operation-specific environment variable, NCCL_EP_COMM_SMS, its
operation-specific ncclEpGroupConfig_t field, max_num_sms, then the
algorithm default: all device SMs for LL, and for HT the table of the
`NCCL_EP_HT_GIN_PROTOCOL` in use:

| HT default | Flat dispatch | Flat combine | Flat combine, >= 8192 tokens | Expert-major dispatch | Expert-major combine |
|---|---|---|---|---|---|
| ORDERED | 16 | 16 | 32 | 24 | 24 |
| ORDERED, Rubin SM107 | 16 | 16 | 32 | 32 | 32 |
| UNORDERED | 16 | 16 | 16 | 16 | 16 |

Pull-push groups use the ORDERED table under either protocol.
The 8192-token threshold uses the group's `max_dispatch_tokens_per_rank`, even
when a handle dispatches fewer tokens. These defaults are a starting point and
may change with tuning. Leaving both
fields and variables unset uses that default; setting one
operation does not alter the other. Values must be in [1, device_sm_count]
after resolution and must satisfy the LL warp-group geometry when LL is used.

HT backward calls (`pass_direction = NCCL_EP_BWD_PASS`) use `dispatch_bwd_num_sms`
and `combine_bwd_num_sms` (`NCCL_EP_DISPATCH_BWD_SMS` / `NCCL_EP_COMBINE_BWD_SMS`)
with the same precedence. AUTO inherits the resolved forward budget; LL groups ignore both fields.
Budgets must resolve identically on all ranks, otherwise `ncclEpCreateGroup`
returns `ncclInvalidUsage`. The handle's chunk layout follows the forward dispatch
budget. The two last-chunk variables are outside this precedence: they have no
ncclEpGroupConfig_t field and NCCL_EP_COMM_SMS does not set them. Their values may
differ across ranks, but the push one must take effect (1 to the device SM count)
on every rank or on none; an invalid value counts as unset. `ncclEpCreateGroup`
rejects a mismatch with `ncclInvalidUsage`.

For multi-LSA HT groups, `num_qp_per_rank` must cover one reserved context plus
two contexts per SM of the widest forward or backward dispatch budget. With
automatic SM settings this is 49 contexts for ORDERED (65 on Rubin) and 33 for
UNORDERED, including for flat-only groups because group resources support both layouts.
AUTO provisions that minimum; an explicit smaller value fails group creation.

On a single LSA team the ORDERED non-Rubin expert-major default gives a
96-token chunk (UNORDERED push-pull gives 64; multi-LSA groups use 64). Adaptive dispatch
chunk selection is limited to validated defaults of 64, 128, and 256, so
expert-major local-permute retains 96. A dispatch chunk override must divide
the layout's shared chunk: 64 is ignored for a 96-token chunk. Set
`NCCL_EP_TOKENS_PER_CHUNK=128` as well if you need a dispatch chunk of 64.

The budgets do not need to be multiples of 4 or 8; any positive integer within
the device and LL geometry limits is supported. Combine commonly benefits from
a larger budget than dispatch.
An SM budget is the upper bound supplied to an operation launch-geometry

calculation. It is not always the literal CUDA grid size: LL rounds the grid to
its expert/warp-group geometry, while HT currently launches one communication
CTA per budgeted SM. Shuffle and preprocessing kernels have separate budgets.
With `NCCL_EP_LL_CFT=1` the compact counted dispatch kernel sizes its grid from
the batch (a count CTA and one to four CTAs per token), not from the dispatch
budget; its optional receive-only CTAs (`NCCL_EP_LL_CFT_MIN_CTAS`) stay within
an explicitly set budget.

By default EP guards its internal communication buffers so that neighboring
dispatch/combine calls cannot corrupt each other's data; this is safe and needs
no configuration. Advanced callers that can already guarantee consecutive EP
operations will not race on these buffers may disable the guard to reclaim its
overhead with `export NCCL_EP_DISABLE_GUARD=1`.


# Core Concepts

## Key Data Structures

### `ncclEpTensor_t` - Multi-dimensional Tensor Descriptor

A lightweight value-type struct that encapsulates tensor metadata and data layout.
Declare on the stack, as a struct member, or statically — no heap allocation needed for
the descriptor itself. Always zero-initialise with `NCCL_EP_TENSOR_INIT` and then fill
the fields directly:

```c
size_t dims[2] = { num_tokens, hidden };
ncclEpTensor_t t = NCCL_EP_TENSOR_INIT;
t.ndim = 2;
t.datatype = ncclFloat16;
t.data = my_device_ptr;   // device pointer (or set win_hdl/win_offset for windows)
t.sizes = dims;           // caller-owned array of length `ndim`

// No destroy needed — the descriptor holds no resources, but `dims` must
// outlive the descriptor for the duration of any library call that uses it.

// Access tensor properties directly:
data  = t.data;    // data pointer
ndim  = t.ndim;    // number of dimensions
sizes = t.sizes;   // sizes pointer (points to caller-owned storage)
```

### `ncclEpGroup_t` - EP Group Configuration

Created from an NCCL communicator, manages the distributed EP configuration across all ranks in the group:

```c
typedef struct {
    unsigned int size;                          // = sizeof(struct); ABI-size check
    unsigned int magic;                         // = NCCL_EP_MAGIC; type/init check
    unsigned int version;                       // = NCCL_EP_API_VERSION
    ncclEpAlgorithm_t algorithm;                // HT or LL mode
    unsigned int num_experts;                   // Total experts across all ranks
    unsigned int max_dispatch_tokens_per_rank;  // Max tokens any single rank dispatches
    unsigned int max_recv_tokens_per_rank;      // Max tokens any single rank receives
                                                //   HT: required (must be >= max_dispatch_tokens_per_rank)
                                                //   LL: unused (buffers always sized automatically); pass NCCL_EP_AUTO
    unsigned int max_token_bytes;               // Max token-row bytes across dispatch and combine, including
                                                //   scales for quantized rows. LL combine returns
                                                //   ncclInvalidArgument if its row exceeds this budget.
    unsigned long int rdma_buffer_size;         // RDMA buffer size for LL mode.
                                                //   NCCL_EP_AUTO  → lazy: allocate on first ncclEpInitHandle, sized to that
                                                //                  handle's actual (layout, num_topk); collective re-grow
                                                //                  if a later handle needs more. See LL section for caveats.
                                                //   explicit > 0  → allocate exactly that many bytes at group time;
                                                //                  ncclEpInitHandle returns ncclInvalidUsage if a layout
                                                //                  doesn't fit. No reallocation ever performed.
    unsigned int num_qp_per_rank;               // Queue pairs per rank (NCCL_EP_AUTO for auto)
    unsigned int num_channels;                  // Channels per rank (NCCL_EP_AUTO for auto)
    unsigned int max_num_sms;                   // Legacy fallback for both dispatch and combine
    ncclEpAllocConfig_t alloc;                  // Custom device-memory allocator (zero-init → cudaMalloc/cudaFree)
    unsigned int enable_mask;                   // Enable active-mask fault tolerance (LL only)
    uint64_t timeout_ns;                        // GPU-side wait-loop timeout (0 = default)
    ncclEpZeroCopyMode_t zero_copy;             // Window-backed staging control (AUTO / OFF / ON);
                                                //   see docs/documentation/zero_copy.md.
    ncclEpOverflowPolicy_t overflow_policy;     // HT recv-overflow policy (AUTO → TRAP, or DROP);
                                                //   see docs/documentation/overflow_policy.md.
    unsigned int num_topk;                      // Upper bound on per-token top-k across the group's
                                                //   handles. Optional (0 = unset); required for HT
                                                //   eager mode with the expert-major layout;
                                                //   see docs/documentation/eager_mode.md. LL: a handle
                                                //   above it is rejected and the first auto-sized
                                                //   allocation is sized for it (also the Lamport region).
    unsigned char padding_v2[4];                // Consumes V2 tail padding; future fields append after
    unsigned int dispatch_num_sms;              // Dispatch budget (AUTO inherits max_num_sms/default)
    unsigned int combine_num_sms;               // Combine budget (AUTO inherits max_num_sms/default)
    unsigned int num_attn_ranks;                // AFD A-side ranks; 0 = classic EP (universal LL only)
    unsigned char padding_v4[4];                // Consumes V4 tail padding
    unsigned int dispatch_bwd_num_sms;          // HT backward dispatch budget (AUTO inherits forward)
    unsigned int combine_bwd_num_sms;           // HT backward combine budget (AUTO inherits forward)
    unsigned int max_num_ranks;                 // Elastic LL EP capacity, in slots
    ncclEpElasticityMode_t elasticity_mode;     // Elastic LL EP: ON / OFF (default)
} ncclEpGroupConfig_t;

// Use NCCL_EP_GROUP_CONFIG_INIT to pre-fill size/magic/version correctly.
```

Independently passed public structures start with the same `size`/`magic`
fields and are append-only. A newer library accepts a frozen older
prefix and supplies defaults for fields introduced later; an older library
accepts the known prefix of a larger future structure and ignores its unknown
tail. Callers that require a newly introduced field must compare the runtime
version returned by `ncclEpGetVersion` before relying on it. Historical
`NCCL_EP_*_Vn_SIZE` constants freeze each released boundary, while
`NCCL_EP_*_SIZE` describes the current struct size.
`ncclEpGroupConfig_t::version` records the caller's
`NCCL_EP_API_VERSION`; a mismatch is reported as a warning rather than
rejecting an otherwise size-compatible configuration.

### `ncclEpHandle_t` - Operation Handle

Maintains state for a sequence of related MoE operations, i.e. dispatch and combine pairs for forward and (optionally) backward passes. The handle encapsulates routing metadata and communication buffers.

## Algorithm-related configurations

### High Throughput (HT)

- Supports `NCCL_EP_LAYOUT_FLAT` and `NCCL_EP_LAYOUT_EXPERT_MAJOR` layouts.

- **`NCCL_EP_LAYOUT_FLAT`**: dispatch output is a contiguous 2D sequence `[N(r) x hidden]` where `N(r)` is the total number of tokens targeting this rank.
  - Static allocation: the output buffers are pre-allocated with capacity for `max_recv_tokens_per_rank` tokens. Required under CUDA Graph capture.
  - Query-then-allocate: supply `ncclEpLayoutInfo_t.recv_total_counter` to `ncclEpCreateHandle` / `ncclEpUpdateHandle`; the metadata kernel writes the actual N(r) there, and the caller copies it device-to-host and synchronizes before allocating. The count is readable in any mode; to size the dispatch outputs to it rather than to the worst case, create the group in eager mode (see below).
  - `dispatch_outputs.topk_idx` and `dispatch_outputs.topk_weights` carry per-slot routing metadata alongside the received tokens.
  - The caller uses `topk_idx` to route each slot to the correct local expert(s), applies the weighted reduction using `topk_weights`, and passes the pre-reduced `[N(r) x hidden]` tensor as `combine_inputs.tokens` to `ncclEpCombine`.

- **`NCCL_EP_LAYOUT_EXPERT_MAJOR`**: dispatch output is grouped by local expert. Each expert's slice is optionally padded to a multiple of `dispatch_output_per_expert_alignment` (set via `ncclEpHandleConfig_t`).
  - Tokens arrive pre-sorted by expert; the caller feeds each expert's slice directly without needing `topk_idx` for routing.
  - Set `ncclEpLayoutInfo_t.expert_counters` (1D tensor, length = `num_local_experts`) to receive per-expert received token counts.

### Low Latency (LL)

- Supports `NCCL_EP_LAYOUT_EXPERT_MAJOR`, `NCCL_EP_LAYOUT_RANK_MAJOR` and `NCCL_EP_LAYOUT_FLAT` layouts.
- Accepts `ncclInt32` or `ncclInt64` routing indices and supports up to 32 top-k
  entries.
- For rank-major and flat `topk_idx` output (and HT flat), `layout_info.recv_topk_idx_kind`
  selects local or global expert IDs; `-1` marks a slot not routed locally.
  `AUTO` currently selects local IDs; choose `LOCAL` or `GLOBAL` to pin the contract.
- Dispatch output and combine input tokens are packed 3D tensors unless noted. The slot
  pitch `B` is the handle's positive `max_num_tokens`, or the group capacity
  `max_dispatch_tokens_per_rank` by default.
  - Expert-major uses `[num_local_experts, num_ranks * B, hidden]`. `expert_counters[e]` gives the active rows for expert `e`.
  - Rank-major uses `[num_ranks, B, hidden]`.
  - Flat uses 2D `[num_ranks * B, hidden]`; the first
    `recv_total_counter` rows are live. Staged output only; not
    available with the hierarchical dispatch, an attention-FFN split or the 1-sided
    combine (`NCCL_EP_COMBINE_LSA=1sided`: refused where that kernel would run, the
    general kernel elsewhere). `NCCL_EP_LL_FLAT_PLACEMENT=prefix|atomic`
    selects how dispatch finds each source rank's rows: `prefix`
    waits for the counts of the preceding source ranks, `atomic` reserves the rows
    as each count arrives (a group with `enable_mask` uses `prefix` on the LSA store
    and TMA kernels). Unset, the dispatch kernel decides: `atomic` on the general
    kernel, `prefix` on the LSA kernels (store, TMA, LSA-CFT). With
    `NCCL_EP_DETERMINISTIC=1` every kernel uses `prefix`, and `atomic` is overridden
    with a warning.
  - compact rank-major (`dispatch_output_compact` on a rank-major handle): the flat
    shapes with the source ranks' blocks in ascending rank order; `src_rank_offsets`
    receives the first row of each block.
  - After an async error of a flat or compact rank-major dispatch, do not call
    `ncclEpCombine` for it; `recv_total_counter` and `src_rank_offsets` are undefined.
- Supports `send_only` (in `ncclEpDispatchConfig_t` / `ncclEpCombineConfig_t`) to enable computation/communication overlapping.
- Combine kernel: on an NVLink-only group an unquantized expert-major combine runs the LSA combine kernels
  like a rank-major one: the 2-sided kernel by default, the Lamport kernel with `NCCL_EP_COMBINE_LSA=lamport`.
  The 1-sided kernel is rank-major only: with `NCCL_EP_COMBINE_LSA=1sided` an expert-major combine runs the
  general kernel. So does one in a CFT group, where expert-major dispatch runs the general CFT kernel.
- Launch: with `NCCL_EP_LL_PDL=1` the LSA-CFT dispatch kernels (`NCCL_EP_LL_CFT=1`) and the Lamport combine kernel
  are programmatic dependents of the kernel before them on `stream`, and let the next launch be placed while they
  run. The conditions on the kernels before and after them are under "Launch (LL)" of `ncclEpDispatch()` and
  `ncclEpCombine()` in the [API reference](docs/documentation/api_reference.md). Off by default: these launches are
  not cooperative.
- `zero_copy` is dispatch-only in LL; combine always stages. See
  [Zero-Copy](docs/documentation/zero_copy.md).
- Does not support dynamic `max_dispatch_tokens_per_rank` detection.

## HT-specific modifiers

### Flat pull/push

HT defaults to pull dispatch and push combine for flat and expert-major
layouts within one supported LSA team when the group specifies a supported
positive `num_topk`. AUTO retains push/pull for unspecified top-k, multiple
LSA teams, unsupported pull/push dimensions, or explicit EM duplication modes.
Set `config.ht_flow` to `NCCL_EP_HT_FLOW_PUSH_PULL` to select push/pull explicitly.
Under AUTO, `NCCL_EP_HT_PULL_PUSH=0` selects push/pull and `=1` requires pull/push
on every rank. The old `NCCL_EP_HT_EM_PULL_PUSH` name is no longer recognized.

Pull dispatch writes one flat receive row per source token and destination
rank, even when several selected experts belong to that rank. Within each
row, expert IDs are ordered by ascending local expert index, with their
corresponding weights. Push combine returns the caller's
locally reduced row to the source rank, where contributions from destination
ranks are summed. Forward and backward operations use handle-owned routing
maps, including the original top-k positions needed for backward weights.

Measure transport choices over the full update, dispatch, and combine sequence.
Expert-major pull/push also eliminates separate expert-layout permutation and
gather work; flat rows are already locally reduced by the caller. Flat push
still writes peer staging before the final reduction, so wider rows can favor
the existing transport even when fused metadata reduces dispatch overhead.

Transport, metadata preparation, and synchronization are separate choices:

| Control | Effect for HT flat layout |
| --- | --- |
| `NCCL_EP_HT_PULL_PUSH=1` | Select pull dispatch and push combine. |
| `NCCL_EP_HT_AG_SCAN_MODE=1` | Force routing-map exchange and scan instead of fused metadata for pull/push. |
| `NCCL_EP_HT_COUNT_UNFUSED=1` | Retain the scan path for flat metadata preparation. |
| `NCCL_EP_HT_UNFUSED_SYNC=1` | With pull/push, run head/tail synchronization in standalone kernels instead of inside the payload kernels. Does not disable fused metadata. |

`NCCL_EP_HT_COMBINE_PEER_GATE=1` (pull/push with `NCCL_EP_HT_UNFUSED_SYNC=1`;
default off) removes the expert-major push-combine head barrier. After each
push-combine reduce, flat included, every rank publishes its count of finished
reduces into its slot of each team peer's inbox. Before a rank pushes into peer
p's staging, it waits only until p has finished the previous combine reduce, so
a rank no longer waits for the slowest peer to arrive at the combine. Each
push block checks every team peer once at block start. The counters are
device-side, so CUDA
graph replay is safe. The flat push keeps the head barrier.
`NCCL_EP_HT_COMBINE_PEER_GATE_TIMEOUT_MS=<ms>` traps a push that waits longer
than that for one peer; unset or 0 waits without limit, like the head barrier.

Expert-major push-combine variants (BF16/caller-dtype rows pushed in chunks,
for example `NCCL_EP_HT_COMBINE_PUSH_CHUNK_SIZE=1024`; all default off). All four
are ignored for flat and MXFP8 (whole-row) pushes, signaled pushes and slots
narrower than a warp. `RING`, `RELAY` and `RELAY_LA` are also ignored when the
row is stored directly to the peer (LSA teams below 8 ranks under the default
store mode) or when the gather load ring is active; `ORDER` still applies there:

| Control | Effect |
| --- | --- |
| `NCCL_EP_HT_COMBINE_PUSH_RING=<2..8>` | Give each warp a ring of chunk buffers, so up to that many TMA pushes stay in flight while the next chunk is reduced. |
| `NCCL_EP_HT_COMBINE_PUSH_RELAY=1` | Rows with one valid copy skip the registers: lane 0 TMA-loads each chunk into the ring and TMA-pushes it from there. Rows with more copies use the ring for the register reduce. Needs `RING>=2`. Results are bit-identical. |
| `NCCL_EP_HT_COMBINE_PUSH_RELAY_LA=<k>` | Relay load lookahead in chunks, `1 <= k < RING` (default `RING-1`). |
| `NCCL_EP_HT_COMBINE_PUSH_ORDER=0\|1` | Phased row order: the grid sweeps the receive slots as one strided window that starts at destination `my_rank+1`, so each rank pushes to one or two destinations at a time. It replaces the static/dynamic row claim. Default on with `RELAY=1` (with the dynamic row claim the relay is slower at EP32), off otherwise. |

At EP32 most rows have one valid copy, so the relay shortens the gather side of
the push. Fewer combine SMs (for example `--combine-num-sms 20`) are then enough,
and fewer injecting SMs also shorten the fabric congestion tail. Measured at
EP32 (8 VR200 nodes, NVFP4 dispatch, chunk 1024, CUDA graph, D+C average of 3
runs): 755.7/760.8 us (fwd/bwd) with 24 SMs and no variant, 717.2/692.5 us with
`RING=6 RELAY=1 RELAY_LA=3 ORDER=1` and 20 SMs.

The metadata controls now use the `NCCL_EP_HT_` prefix instead of
`NCCL_EP_HT_EM_`. Update existing environment settings; the old names are
no longer parsed.

`NCCL_EP_HT_COUNT_UNFUSED=1` selects unfused count exchange for EM default
transport and scan metadata for flat pull/push. EM pull/push does not use
this override; use `NCCL_EP_HT_AG_SCAN_MODE=1` to force its scan path.

When eligible, fused metadata stages local routing information during
`ncclEpUpdateHandle` and builds receive maps during dispatch. It is supported with pull/push within one LSA team. With expert-major pull/push, eager sizing and explicit update-time layout outputs
all-gather the counts in `ncclEpUpdateHandle` (unfused count) and dispatch still builds the receive maps. Flat handles with eager sizing or early layout outputs, and unsupported metadata configurations, retain the scan path. Fused expert-major pull metadata
supports at most 2048 local experts; larger configurations retain scan metadata.
Enabling fused metadata alone does not select pull/push.

`ep_bench` defers metadata to dispatch by default for both HT layouts where
supported, including validation runs. Pass `--unfused-meta-dispatch` to measure
update-time metadata exchange instead. `--fused-meta-dispatch` remains an
explicit alias for the default. Unsupported configurations retain their
metadata fallback; `--meta-exchange-policy require-fused` requires fusion.

For random HT routing, `ep_bench` defaults to a receive-slot budget of
`ceil(1.15 * top_k * max_tokens_per_rank)` for both flat and expert-major.
Expert-major additionally reserves `local_experts * (alignment - 1)` slots
when per-expert alignment exceeds one. The 15% headroom is a benchmark
capacity policy, not a guarantee for arbitrary routing or very small batches;
overflow still traps by default. Use `--max-recv-token-slots-per-rank N` to
provide a different budget, or `0` for library eager sizing. Explicit budgets
are used as supplied, including any required padding. Legacy expert-major
staged duplication modes retain their required worst-case staging bound.
These benchmark defaults do not change library receive-sizing or overflow
semantics.

To use fused metadata with a fixed receive budget, omit count/offset outputs
from `ncclEpUpdateHandle`; request needed counters through the dispatch
`layout_info` argument and consume them after that dispatch completes on the
stream. All ranks must agree whether early layout outputs are requested.
Flat expert counters use `ncclInt32`; the total receive counter accepts
`ncclInt32` or `ncclInt64`. Flat layout does not provide expert offsets.

Pull/push currently requires one LSA team, top-k at most 32, and at most 65535
experts, with at most 128 ranks in the LSA team. It cannot be combined with the
`NCCL_EP_HT_EM_LOCAL_DUP` or `NCCL_EP_HT_EM_NVLINK_DUP` overrides. Dispatch
supports `NCCL_EP_DISP_QUANT_NONE` and `NCCL_EP_DISP_QUANT_FWD` (forwarded
scales). Group-level transport and synchronization settings must match across
ranks. Each input operand (tokens, weights, or scales) may independently use
its registered window or library staging, but all ranks must use the same
backing choice for that operand. Plain token inputs require a staging copy;
`ep_bench` currently windows expert-major pull inputs by default, while flat
inputs use staging unless `--zcopy` is specified.

Pull/push keeps dispatch-input staging and full-fan-out combine staging even
with `zero_copy=ON`; this can increase group memory relative to push/pull,
especially with a tight receive budget. `zero_copy=ON` requires output windows
but does not guarantee that the group allocates no staging.

For imported backward handles, snapshot handle memory after forward
dispatch has completed so the snapshot includes dispatch-built routing maps.

Combine supports `NCCL_EP_COMB_QUANT_NONE`. MXFP8 combine needs the
expert-major layout: the pull/push push combine quantizes in the push, and
push/pull (`config.ht_flow = NCCL_EP_HT_FLOW_PUSH_PULL`, `zero_copy` AUTO or
OFF, EM duplication overrides disabled) quantizes in the local-permute reduce.
Any other layout or EM mode returns `ncclInvalidArgument`. The combine recipe is supplied per call and cannot be
inferred at group creation; there is no automatic combine-time fallback.
Backward weight tensors use the handle's top-k width. Each token's nonnegative
expert IDs must be unique; duplicate-ID handling is tracked separately in #138.

`NCCL_EP_HT_COMBINE_PUSH_STORE` selects how the expert-major push combine
writes a row split into several chunks (`NCCL_EP_HT_COMBINE_PUSH_CHUNK_SIZE`)
to the peer. Set it before group creation to `AUTO` (default), `TMA`, or
`DIRECT`, case-insensitively; invalid values warn and use `AUTO`. `AUTO` is
chosen by the library and may change between releases; it currently stores
directly in LSA teams of fewer than 8 ranks on Blackwell (SM100, SM103) and
Rubin (SM107), and uses the TMA store on other GPUs. `TMA` stages each chunk in shared
memory and sends it with a TMA store. `DIRECT` stores each chunk to the peer
without the shared-memory buffer, in a team of any size. Flat layout, MXFP8
combine, and single-chunk rows use the TMA store under every setting, without
an error.

### Eager mode

In fixed-capacity mode, staged HT dispatch can copy device-counted token and forwarded-scale rows without host count readback. Set `NCCL_EP_DISPATCH_COPY_MODE` before group creation to `CE`, `SIMT`, or `TMA` (default), case-insensitively. Unset or empty selects TMA. Invalid values warn and use TMA. TMA uses 96 CTAs on Blackwell SM100/SM103 and 128 on other architectures, including Rubin, bounded by the device SM count. It uses 32 threads per CTA with one issuer and 128 KiB of shared memory per CTA. If a staged copy's addresses or row size are not 16-byte aligned, that dispatch uses CE instead. The group's selected mode is unchanged. Explicit SIMT mode uses the shuffle grid.

The TMA copy kernel requires a 128 KiB dynamic shared-memory allocation per CTA, in addition to its static barrier storage. If the device cannot satisfy that opt-in, dispatch falls back to host-issued CE copies, not SIMT, with a warning. This includes SM120/SM121, whose per-CTA shared-memory limit is 99 KiB. The same fallback applies if TMA is compiled out or the opt-in is unsupported. Other CUDA setup errors are returned to the caller.

CE mode synchronously reads back the count outside graph capture and copies the bounded capacity during capture, so unused output rows may be overwritten. Both SM modes leave token and forwarded-scale rows beyond the device count untouched. Output tensors must cover the configured receive budget under every policy. Eager mode below, registered-window zero-copy, LL, and expert-major local permutation are unchanged.

HT forward metadata conversion reads the device count under every copy policy. Routing weights and indices beyond that extent remain untouched. Direct expert-major conversion includes alignment padding, while local permutation retains its own padding handling.

A group normally commits to a fixed per-rank recv budget, and every dispatch recv
tensor is sized to it. Creating the group with
`max_recv_tokens_per_rank = NCCL_EP_AUTO` selects *eager mode* instead, where the
caller sizes those tensors per iteration to the actual recv count of the current
routing, read from `ncclEpLayoutInfo_t.recv_total_counter`.
Refer to the [Eager Mode](docs/documentation/eager_mode.md) documentation for more
details.

### Recv overflow policy

Routing is data-dependent, so a rank can be targeted by more tokens than the
`max_recv_tokens_per_rank` budget its group was created with.
`ncclEpGroupConfig_t::overflow_policy` selects what happens then: by default the
device traps and the process aborts, while `NCCL_EP_OVERFLOW_DROP` discards the
excess tokens and lets the pipeline continue. LL ignores the field.
Refer to the [Recv Overflow Policy](docs/documentation/overflow_policy.md)
documentation for more details.

### GIN ordered/unordered network EP HT kernel type

`NCCL_EP_HT_GIN_PROTOCOL` selects which kernel HT dispatch and combine run:

- `UNORDERED`: the kernel for unordered networks. Work in progress: combine still
  relies on the network delivering in order. On multi-node groups it requires a runtime
  NCCL of 2.32.6 or newer, on every GIN backend. With an older NCCL, group creation prints
  `[HT GIN] Error: the unordered HT kernel requires NCCL >= 2.32.6` and the process exits;
  there is no fallback to `ORDERED`.
- `ORDERED` or unset: the ordered network (GIN strong signals) kernel. This is the default.

The selection applies only to kernels that communicate through the GIN network
layer, which is what may be ordered or unordered. Kernels that carry no GIN
traffic are unaffected, such as the single-node pull dispatch and push combine
selected by `NCCL_EP_HT_PULL_PUSH=1`.

### GIN data-signal sharing (unordered kernel)

With `NCCL_EP_HT_GIN_PROTOCOL=UNORDERED`, HT dispatch and combine share one pool of GIN indexed
signals instead of one each, which halves the signal ids (and so the network resources) a rank
reserves. `NCCL_EP_HT_GIN_UNORDERED_SHARE_DISPATCH_COMBINE_SIGNALS=0` gives each phase its own
pool again. The ordered kernel always uses separate pools; setting the variable to 1 there
prints a warning and keeps them separate.

Sharing the ids also shares the cross-round guard. A per-phase guard only proves that a
peer finished its previous *dispatch*, or its previous *combine*, never the other phase, so
with one pool the next phase could reuse an id the other phase still had in flight. The
shared guard proves the peer finished its most recent phase, whichever kind it was. For the
same reason sharing is off when the guard is disabled (`NCCL_EP_DISABLE_GUARD=1`).

This makes the guard stricter: before each phase a rank waits until every rail peer has
finished its most recent phase of either kind, not only its last phase of the same kind, so
a peer that is late in one phase can also delay the next phase of the other kind.

This requires that dispatch and combine of one group never run concurrently: the shared
round counter is advanced with a plain store, so two overlapping phases lose an update.

### GIN signal sharing across LSA teams (unordered kernel)

`NCCL_EP_HT_GIN_UNORDERED_SHARE_SIGNALS_ACROSS_LSA_TEAMS` forces the LSA teams to share GIN signals,
for platforms with a tight GIN signal budget: every LSA team that sends a rank part of a batch adds
to that batch's one signal id, so the signal ids a rank reserves do not grow with the number of LSA
teams. Enabling it has a performance penalty, because the rank starts a batch only when the last
LSA team's part of it lands. If the signal budget does not need it, do not enable it.

Sharing is off by default, and `NCCL_EP_HT_GIN_UNORDERED_SHARE_SIGNALS_ACROSS_LSA_TEAMS=1` turns it
on for any GIN backend. It has no effect on the ordered kernel or on a single LSA team. It is off when the
guard is disabled (`NCCL_EP_DISABLE_GUARD=1`): the guard keeps an LSA team's transfers for the next
call off an id that the receiver is counting for the current call.

## LL-specific modifiers

### `rdma_buffer_size` and lazy allocation (LL only)

The group's RDMA buffer is sized by `config.rdma_buffer_size`:

- **`NCCL_EP_AUTO`** (recommended for most users): the buffer is **not** allocated at `ncclEpCreateGroup` time. 
The first `ncclEpInitHandle` allocates it sized to that handle's actual `(layout, num_topk)`.
A later `ncclEpInitHandle` whose layout needs a larger buffer (for example, the first `EXPERT_MAJOR`
handle on a group that previously only hosted `RANK_MAJOR` handles, or a handle with a larger `num_topk`)
**collectively reallocates** the buffer: deregister window → free → `ncclMemAlloc` → register.
The recorded layout offsets on every live handle are pure offsets relative to the group's `rdma_buffer` and resolve correctly against the new base at use time, so existing handles remain valid.

  Handle initialization has the following constraints:
  1. **All ranks must call `ncclEpInitHandle` in lockstep with the same `(layout, num_topk)` and the same `ncclEpHandleConfig_t::dispatch_output_compact`**. With AUTO sizing or hierarchical shared bank layout changes, `ncclEpInitHandle` is a conditionally collective call. The compact flag takes part in the dispatch kernel selection (it turns off the automatic hierarchical dispatch); a mismatch is not detected.
  2. **Reallocation drops the contents of the old RDMA buffer.** Any operation issued with `send_only = 1` that has staged data but is still awaiting its receive half via `ncclEpComplete` will lose its in-flight data. No communication may be in flight during LL handle initialization in either sizing mode: call `ncclEpComplete` for all pending staged operations on every handle, then synchronize their streams on all ranks.
  3. **CUDA graph capture bakes the RDMA base pointer into the captured kernel parameters.** `ncclEpInitHandle` must not be called between `cudaStreamBeginCapture` and `cudaStreamEndCapture`. Any previously captured graph containing EP kernels must be destroyed and re-captured after a reallocation or shared bank layout change.

- **Explicit `> 0`**: the buffer is allocated to exactly that size at `ncclEpCreateGroup` time. `ncclEpInitHandle` may still collectively change shared bank offsets in hierarchical LL, or re-create the Lamport landing region with the Lamport combine (see below); it returns `ncclInvalidUsage` if the requested `(layout, num_topk)` does not fit. This mode avoids reallocation, but shared bank layout changes still require matching handle initialization across ranks and graph recapture as above. With `NCCL_EP_COMBINE_LSA=lamport`, a handle of either layout whose `num_topk` exceeds the capacity of the Lamport landing region (the first Lamport handle included) re-creates the region in place, which is collective with no operation in flight and must not be captured in a CUDA graph. Set `config.num_topk` to the largest `num_topk` of any handle to avoid it: the region is then created at `ncclEpCreateGroup` and never grows (a buffer too small to hold it is rejected there). In an auto-sized group the same setting sizes the first allocation, so a later handle with a larger `num_topk` does not reallocate. There is currently no public API for computing the required size — one is planned for a future release. Until then, size conservatively: a buffer that is too small for the requested `(layout, num_topk)` is reported cleanly by `ncclEpInitHandle` rather than failing later.

**Expert-major handles** are sized for the rank-major dispatch wire header (8 bytes per top-k entry instead of 2), whichever dispatch kernel runs. The LSA dispatch kernels (`NCCL_EP_DISPATCH_LSA=tma`, the default, or `simt`) put that header on the wire for either layout; the general kernel sends the handle's own header in the same slot. The two sizes differ only when dispatch, not combine, sets the slot size (few local experts per rank and a small token row). An explicit `rdma_buffer_size` must hold that layout, or `ncclEpInitHandle` returns `ncclInvalidUsage`. In a CFT group (`NCCL_EP_LL_CFT`) an expert-major handle runs the general dispatch and combine kernels only, for every call, and is sized for its own header. Because the header on the wire follows the dispatch kernel, `NCCL_EP_DISPATCH_LSA` must be the same on every rank for expert-major handles; a mismatch is not detected.

## Zero-copy

Dispatch and combine normally move payloads through library-owned staging
buffers. A caller can enable direct peer access to input/output buffers by
attaching a NCCL window (`ncclCommWindowRegister`) to the respective tensor.
Refer to the [Zero-Copy](docs/documentation/zero_copy.md) documentation for more
details.

With `NCCL_EP_HT_GIN_PROTOCOL=UNORDERED` on multi-node runs, input zero-copy is
**not supported for dispatch**: it always copies its inputs into library buffers
before sending. Output windows are used as usual.

## Custom Allocators

EP allocates its internal device buffers with `cudaMalloc`/`cudaFree` by default.
A caller can route those allocations through its own memory pool or
framework-specific allocator by setting `ncclEpGroupConfig_t::alloc`
(`ncclEpAllocConfig_t`).
Refer to the [Custom Allocators](docs/documentation/custom_allocators.md)
documentation for more details.

## Elastic (GPU + CPU) receive buffers

Because the receive token count is data-dependent, a receive buffer sized for the
absolute worst case wastes scarce GPU memory. An *elastic buffer* is one
contiguous VA range backed partly by GPU memory and partly by host memory, so the
GPU segment covers the common case while the CPU segment absorbs rare outliers.
It is reference code rather than a shipped API, and only the Expert-Major kernel
path can drive its CPU segment safely.
Refer to the [Elastic Receive Buffers](docs/documentation/elastic_buffers.md)
documentation for more details.

## API Reference

The complete C API reference lives in **[docs/documentation/api_reference.md](docs/documentation/api_reference.md)**,
covering all 27 public entry points:

| Group                    | Functions                                                                                                    |
|--------------------------|--------------------------------------------------------------------------------------------------------------|
| Library                  | `ncclEpGetVersion`                                                                                           |
| Group Management         | `ncclEpCreateGroup`, `ncclEpGroupDestroy`                                                                    |
| Tensor Descriptors       | `ncclEpTensorAlloc`, `ncclEpTensorDestroy`                                                                   |
| Handle Management        | `ncclEpCreateHandle`, `ncclEpInitHandle`, `ncclEpUpdateHandle`, `ncclEpHandleMemSize`, `ncclEpImportHandle`, `ncclEpHandleDestroy` |
| Communication Operations | `ncclEpDispatch`, `ncclEpCombine`, `ncclEpAfDispatch`, `ncclEpAfRecv`, `ncclEpAfCombine`, `ncclEpAfReturn`, `ncclEpComplete` |
| Fault Tolerance (LL)     | `ncclEpMaskQuery`, `ncclEpMaskUpdate`, `ncclEpMaskClean`, `ncclEpGetAsyncError`, `ncclEpErrorClear`          |
| Elasticity (LL)          | `ncclEpGroupPrepareResize`, `ncclEpGroupFinishResize`, `ncclEpGroupJoin`, `ncclEpGroupLeave` |

# Execution Modes

Both `ncclEpDispatch()` and `ncclEpCombine()` support synchronous semantics, where
the call completes the whole operation, and — in Low Latency mode — staged
semantics, where `send_only` initiates the transfers and `ncclEpComplete()`
finishes them so the application can overlap computation in between.
Refer to the [Execution Modes](docs/documentation/execution_modes.md)
documentation for more details.

# Usage Examples

Complete, compilable walkthroughs for High Throughput (forward and backward pass)
and Low Latency (expert-major and rank-major) live in the
[Usage Examples](docs/documentation/usage_examples.md) documentation. For a
runnable version, see [`ep_test.cu`](ep_test.cu).
