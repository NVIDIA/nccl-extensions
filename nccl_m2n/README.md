# NCCL M2N

NCCL M2N is a standalone NCCL-based library for cross-group GPU data
movement. It provides the **reshard** functionality: redistribute a global
tensor between two disjoint groups of GPU processes (the source group holds
one sharding / replication layout, the destination group holds another),
with a single API call from the application side.

The library provides direct reshard calls (`ncclReshard` and
`ncclReshardWithWindow`) and a connector/request API that matches locally
registered tensors by name. Both use the copy/staging transport selected by
`NCCL_RESHARD_COPY_ALGORITHM`, whose default is `PACK_HOST`. The window entry
point routes that selection to DEVICE `PACK`. The shared library
is installed as `libnccl_m2n.so`; the public header is `nccl_m2n.h`.

## Maintainers

| GitHub | Areas |
|--------|-------|
| @kaushik-ks | Design, kernels, performance |
| @spotluri | Design, kernels, performance |
| @kingchc | APIs, integration |
| @kwen2501 | APIs, integration |
| @pkousha | APIs, integration |

---

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
  - [Build](#build)
  - [Install](#install)
- [Public API Reference](#public-api-reference)
  - [Mesh and placement API](#mesh-and-placement-api)
  - [Reshard by Tensor Name API](#reshard-by-tensor-name-api)
- [Build Reference](#build-reference)
- [Benchmarks](#benchmarks)
- [Timeouts](#timeouts)
- [Runtime environment variables](#runtime-environment-variables)
- [Contributing](#contributing)
- [Third-party software](#third-party-software)
- [License](#license)

---

## Overview

The **mesh and placement API** (`ncclReshard` and `ncclReshardWithWindow`)
lets applications explicitly describe the source and destination rank meshes,
local tensor shapes, and sharding/replication placements. The application
creates the communicator covering the transfer and supplies both sides'
descriptors on every rank. See [Mesh and placement API](#mesh-and-placement-api)
for the layout semantics and C/Python usage.

The **reshard by tensor name API** lets each rank register its local
tensor names, buffers, and shard coordinates on a connector created from one
communicator spanning all sources and destinations. Init registers local
requests; collective Sync matches names and derives participant communicators,
meshes, and placements. Prepared requests are reused across updates with
Start/Wait. See [Reshard by Tensor Name API](#reshard-by-tensor-name-api)
for the registration rules and complete C/Python examples.

---

## Quick Start

Prerequisites: CUDA and an MPI runtime for the benchmarks. NCCL is vendored
as a git submodule (`third_party/nccl`); `NCCL_HOME` defaults to its build
output automatically. To use a different NCCL build instead, set
`NCCL_HOME` explicitly (see below).

```bash
git clone <repo-url> nccl-m2n
cd nccl-m2n

# One-time: initialize and build the vendored NCCL submodule (skip if you
# set NCCL_HOME below to point at your own build)
make nccl-submodule

# Point at the NCCL build. Make defaults to the submodule's build output
# above, so this is optional for Make and required for CMake.
export NCCL_HOME=$PWD/third_party/nccl/build
```

### Build

Two build paths are shipped side-by-side — pick either. Make defaults to
`build/`; CMake writes to the directory passed with `-B`.

**Make**

```bash
make -C nccl_m2n                           # → build/lib/libnccl_m2n.so
make -C nccl_m2n reshard                   # → build/bin/reshard_bench (also a worked example)
```

`make help` lists all targets. `make` (no target) builds only the library.

**CMake**

```bash
cmake -S nccl_m2n -B build -DNCCL_HOME="$NCCL_HOME" \
      -DNCCL_M2N_BUILD_BENCH=ON
cmake --build build -j

# Library only (faster):
# cmake -S nccl_m2n -B build -DNCCL_HOME="$NCCL_HOME" && cmake --build build -j
```

See [Build Reference](#build-reference) for the full target list and
required/optional environment variables.

### Install

```bash
# Make — copies lib + nccl_m2n.h to $PREFIX (default /usr/local)
make -C nccl_m2n install

# CMake — copies lib + headers to CMAKE_INSTALL_PREFIX (default /usr/local)
cmake --build build --target install
```

For usage after installation, choose [Mesh and placement API](#mesh-and-placement-api)
or [Reshard by Tensor Name API](#reshard-by-tensor-name-api). The
[Public API Reference](#public-api-reference) contains the descriptors,
semantics, and C/Python usage for both styles.

---

## Public API Reference

Both API styles share the M2N runtime and handle lifecycle. The common calls
below initialize/finalize a handle and report errors. Complete all M2N work
before finalization, following each API's resource lifetime rules below.
Python exposes explicit handles through `m2n.Handle.create()` /
`handle.destroy()` and the `m2n.init()` context manager. The complete persistent
examples below include their own setup and teardown.

| Function | Purpose |
|---|---|
| `ncclM2nInit(handle, config)` | Initialize an explicit handle from an optional `ncclM2nConfig_t` (`NULL` config = all defaults). |
| `ncclM2nFinalize(handle)` | Release a handle — or `NULL` for the internal default handle — once its M2N work has completed. |
| `ncclM2nGetLastError()` | Return detail for the most recent M2N error on the calling thread. |

Initialize the runtime. The config struct lets you cap CTA count; other
tuning knobs are env-driven (see [Runtime environment variables](#runtime-environment-variables)):

```cpp
#include "nccl_m2n.h"

ncclM2nHandle_t m2nHandle = nullptr;
ncclM2nConfig_t cfg = NCCL_M2N_CONFIG_INITIALIZER;
cfg.maxCta = 8;
ncclM2nInit(&m2nHandle, &cfg);
```

### Mesh and placement API

#### Concepts and descriptors

A typical caller has two disjoint sets of ranks inside one NCCL
communicator: a source group and a destination group (e.g. trainer ranks
and inference / generator ranks). Both sides hold the same logical tensor —
each rank owns a local tile of it — but distributed under a different
layout. `ncclReshard` transfers the tensor from the source group to the
destination group with a single call, reshaping the tile on every
destination rank to match the destination layout.

The direct APIs describe layouts with two abstractions:

- **Mesh** (`ncclMesh_t`) — one side's rank topology only (no per-tensor
  placement), matching PyTorch DTensor's `DeviceMesh` / JAX's `Mesh`.
- **Distributed tensor** (`ncclDistTensor_t`) — the tensor descriptor for
  that side: shape, dtype, a pointer to its mesh, and **placement**
  (`NCCL_RESHARD_REPLICATE` / `NCCL_RESHARD_SHARD(d)`) per mesh axis,
  describing how each axis maps onto the tensor.

For these direct calls, every rank in the communicator — including ranks
outside both meshes — must pass **both** source and destination mesh and
tensor descriptors. A rank that doesn't participate on a
given side still provides that side's descriptor with `dataPtr = NULL`,
since the library reads both meshes everywhere to derive the transfer
geometry.

Both mesh axes may independently use `REPLICATE` or `SHARD(d)`, where
`0 <= d < tensor.ndims`. This includes `(SHARD(0), SHARD(1))`, swapped
placements, and repeated sharding such as `(SHARD(0), SHARD(0))`.
Mesh axes are applied in placement order: axis 0 partitions the global
tensor, then axis 1 partitions each resulting piece. For a length-16 tensor
on a `2 x 2` mesh with `(SHARD(0), SHARD(0))`, mesh coordinates `(0,0)`,
`(0,1)`, `(1,0)`, `(1,1)` own `[0,4)`, `[4,8)`, `[8,12)`, `[12,16)`.

Each rank holds a contiguous, equally sized local tile. For each tensor
dimension `d`, its global extent is `localShape[d]` times the product of
mesh-axis sizes placed at `SHARD(d)`. Source and destination global shapes
must match. Fully replicated layouts `(REPLICATE, REPLICATE)` are supported.
Public meshes have one or two axes, and tensors may have 1–3 dimensions.
These placement semantics apply to both `ncclReshard` and
`ncclReshardWithWindow`, including grouped calls and Python bindings.

**Reshard geometry** — each source tile sends its intersection with each
destination tile, including when either side shards multiple dimensions.
Replicas reuse the existing replication load balancing and forwarding paths.

Layouts are described with two descriptors (both in
[`src/nccl_m2n.h`](src/nccl_m2n.h), with static initializers
`NCCL_M2N_MESH_INITIALIZER` / `NCCL_M2N_DIST_TENSOR_INITIALIZER` /
`NCCL_M2N_CONFIG_INITIALIZER`):

| Descriptor | Fields |
|---|---|
| `ncclMesh_t` | `ndims`, `dims[]`, `startRank` — one side's rank topology only. |
| `ncclDistTensor_t` | `dataPtr`, `localShape[]`, `ndims`, `dtype`, `mesh`, `placements[]` — the per-rank tile plus its shape/dtype, a pointer to its mesh, and per-axis placement (`NCCL_RESHARD_REPLICATE` / `NCCL_RESHARD_SHARD(d)`). |

#### C API

```c
#include "nccl_m2n.h"
```

| Function | Purpose |
|---|---|
| `ncclReshard(handle, comm, src, dst, stream)` | Primary reshard entry point; copy/staging transport selected by `NCCL_RESHARD_COPY_ALGORITHM`. |
| `ncclReshardWithWindow(handle, comm, window, src, dst, stream)` | Reshard entry point for callers that supply a user-registered NCCL window. |
| `ncclM2nGroupStart()` | Begin recording `ncclReshard`/`ncclReshardWithWindow` calls on the calling thread instead of issuing them immediately. |
| `ncclM2nGroupEnd()` | Close the outermost group and issue its recorded calls. |
| `ncclM2nGroupAbort()` | Discard an active group's recorded calls without issuing them. |

See [`src/nccl_m2n.h`](src/nccl_m2n.h) for the full contract on every
function and field, including preconditions, error codes, and
group-submission semantics.

##### C usage example

The following snippets continue from the shared runtime initialization above.
They assume an existing NCCL communicator `comm`, CUDA stream `stream`, local
device `buffer`, and rank-role flags `is_source` / `is_dest`.

Describe each side's mesh and tensor descriptor. Example: 8 ranks split 4
source / 4 destination, both native 1-D meshes sharding the outer tensor
dim. `dataPtr` is `NULL` on the side a rank doesn't participate in:

```cpp
int srcMeshDims[] = {4};
ncclMesh_t srcMesh = NCCL_M2N_MESH_INITIALIZER;
srcMesh.ndims = 1;
srcMesh.dims = srcMeshDims;
srcMesh.startRank = 0;

int dstMeshDims[] = {4};
ncclMesh_t dstMesh = NCCL_M2N_MESH_INITIALIZER;
dstMesh.ndims = 1;
dstMesh.dims = dstMeshDims;
dstMesh.startRank = 4;

int srcPlacements[] = {NCCL_RESHARD_SHARD(0)};
size_t srcLocalShape[] = {256, 1024};
ncclDistTensor_t src = NCCL_M2N_DIST_TENSOR_INITIALIZER;
src.dataPtr = is_source ? buffer : nullptr;
src.localShape = srcLocalShape;
src.ndims = 2;
src.dtype = ncclFloat32;
src.mesh = &srcMesh;
src.placements = srcPlacements;

int dstPlacements[] = {NCCL_RESHARD_SHARD(0)};
size_t dstLocalShape[] = {256, 1024};
ncclDistTensor_t dst = NCCL_M2N_DIST_TENSOR_INITIALIZER;
dst.dataPtr = is_dest ? buffer : nullptr;
dst.localShape = dstLocalShape;
dst.ndims = 2;
dst.dtype = ncclFloat32;
dst.mesh = &dstMesh;
dst.placements = dstPlacements;
```

Issue the reshard, then complete and finalize. Reshard is asynchronous, so
synchronize the stream before releasing its resources:

```cpp
ncclReshard(m2nHandle, comm, &src, &dst, stream);

cudaStreamSynchronize(stream);
ncclM2nFinalize(m2nHandle);
```

Callers that have an NCCL window registered can use `ncclReshardWithWindow`
instead, passing the window alongside the same `src`/`dst` descriptors.
With `PACK_HOST` selected, this entry point always uses DEVICE PACK (even for
a NULL window); it does not change the configured backend for subsequent
ordinary calls. Grouped calls retain this choice per entry. HOST's ordinary
entry point requires user buffers unregistered with the parent communicator;
there is no automatic discovery of externally registered raw pointers.

#### Python API

```python
import nccl.m2n as m2n
```

| Call | Purpose |
|---|---|
| `m2n.reshard(src, dst, comm, stream=..., src_mesh=..., src_placements=..., dst_mesh=..., dst_placements=...)` | Primary reshard entry point (staging-backed). |
| `m2n.reshard_with_window(...)` | Reshard entry point for callers that supply a user-registered NCCL window. |
| `m2n.Mesh(dims, start_rank=...)` | Rank-topology descriptor — flat list (1-D) or nested list (2-D). |
| `m2n.Shard(dim)` | Placement helper for a sharded mesh axis. |
| `m2n.init()` | Context manager yielding a handle exposing `handle.reshard(comm, src, dst, stream=...)`. |
| `m2n.group()` | Defines a grouped submission boundary for reshard calls. |
| `m2n.group_start()` / `m2n.group_end()` / `m2n.group_abort()` | Explicit group control for non-context-manager code. |

See the [M2N Python guide](../python/nccl/m2n/README.md) for install steps
and full usage examples.

<a id="connector-and-persistent-requests"></a>

### Reshard by Tensor Name API

#### Concepts and descriptors

The connector/request API accepts only each rank's local tensor name, buffer,
shape, dtype and shard coordinates. Create one NCCL communicator covering all
source and destination ranks, then one connector from it. The library matches
names and derives participant communicators, meshes and placements. Applications
can register different local tensor sets without constructing per-layer or
pipeline-stage communicators themselves. Existing direct reshard calls remain
available.

Use matching M2N headers/library and Python bindings. The supported host-call
model is one NCCL rank per process, with complete M2N calls serialized across
all handles/connectors in that process.

| C descriptor | Python descriptor | Meaning |
| --- | --- | --- |
| `ncclM2nTensorShard_t` | `m2n.TensorShard(index, count)` | One dimension's shard coordinate: `0 <= index < count`; `(0, 1)` is unsharded. |
| `ncclM2nTensor_t` | `m2n.LocalTensor(buffer)` | Contiguous row-major local buffer, shape and dtype. |
| `ncclM2nReshardTensorInputs_t` | `m2n.ReshardTensorInputs(name, tensor, shards)` | Exact matching name, local tensor descriptor and one shard record per tensor dimension. |

Use the C initializers to populate size/magic headers. Local storage must be contiguous row-major; no layout field is exposed.
Python infers shape and dtype from tensor objects; raw pointers require
explicit `local_shape` and `dtype`, with caller-managed allocation lifetime.
For each dimension, `global_shape = local_shape * shard_count`. The current
adapter supports positive, equally sized local tiles with 1–3 dimensions and
at most one sharded dimension per side. Repeated shard coordinates represent
replicas; each side must cover its complete shard grid with uniform replica
multiplicity, and source replicas must contain identical data.

#### API calls and semantics

| C API | Python equivalent | Purpose |
| --- | --- | --- |
| `ncclM2nGetConnectorFromComm` | `handle.get_connector_from_comm(comm)` | Collectively create a connector on the full communicator; blocks the CPU. |
| `ncclM2nReshardInit` | `connector.reshard_init(inputs, role)` | Register one local tensor and return a pending request, without waiting for remote owners. |
| `ncclM2nConnectorSync` | `connector.sync()` | Collectively match and prepare all pending registrations; blocks the CPU without transferring tensor data. |
| `ncclM2nReshardStart` | `request.start(stream=...)` | Submit a prepared request; GPU completion is asynchronous, though initial backend setup may block. |
| `ncclM2nReshardWait` | `request.wait()` | Block the CPU until that request completes; then reuse its buffer/request. |
| `ncclM2nReshardDestroy` | `request.destroy()` | Release a ready request after completing any outstanding Wait. |
| `ncclM2nConnectorDestroy` | `connector.destroy()` | Collectively destroy the connector after destroying all local requests. |

Register every local tensor needed in a generation, including every replica,
once under its exact name. Registration counts and orders may differ by rank.
All connector ranks call Sync, including ranks with no local registrations.
Init copies names and metadata; device buffers must keep the same allocation,
shape and dtype until their requests are destroyed. Python requests retain
tensor objects; raw device-pointer owners remain the caller's responsibility.

After successful Sync, reuse requests for updates with the same layout using
Start/Wait only. Additional Init calls register the next generation; a later
Sync can prepare changed layouts without modifying old prepared requests.
Complete all outstanding Wait calls before Sync, and do not overlap Sync with
Init, Start or destruction. Pending requests cannot be removed before Sync.

Participants must use matching generations/updates and start overlapping
request collectives in consistent order. Sync matches names; Start does not
schedule or match them. Disjoint participant groups need no global ordering.
Order producer work before Start on its CUDA stream or with explicit stream
dependencies. Call outside NCCL/M2N groups and CUDA graph capture. Wait covers
the request, not later work queued on the stream.

Destroy requests, collectively destroy the connector, then finalize the M2N
handle before destroying the caller-owned communicator. Finish teardown before
new runtime initialization. Metadata rejected by Sync on a healthy transport
can be corrected after destroying the failed requests; uncertain transport or
execution failures are fail-stop and require coordinated job shutdown. See
[the public header](src/nccl_m2n.h) for the full error and lifetime contracts.

#### C example

Save as `connector_example.c`. Launch four MPI processes, one per GPU. Ranks
0–1 own `(4, 8)` row shards of an `(8, 8)` tensor; ranks 2–3 receive `(8, 4)`
column shards. All register the same name. Init/Sync run once; the loop updates
the source buffers in place and validates three transfers.

```c
#include <stdio.h>
#include <mpi.h>
#include <cuda_runtime_api.h>
#include "nccl_m2n.h"

#define NCCL_CHECK(call) do { \
  ncclResult_t result = (call); \
  if (result != ncclSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, ncclGetErrorString(result)); \
    MPI_Abort(MPI_COMM_WORLD, 1); \
  } \
} while (0)
#define CUDA_CHECK(call) do { \
  cudaError_t result = (call); \
  if (result != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(result)); \
    MPI_Abort(MPI_COMM_WORLD, 1); \
  } \
} while (0)

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks, local_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (ranks != 4) MPI_Abort(MPI_COMM_WORLD, 1);
  MPI_Comm local;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                      MPI_INFO_NULL, &local);
  MPI_Comm_rank(local, &local_rank);
  MPI_Comm_free(&local);
  CUDA_CHECK(cudaSetDevice(local_rank));

  // One global communicator containing both sources and both destinations.
  ncclUniqueId id;
  if (rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  NCCL_CHECK(ncclCommInitRank(&comm, ranks, id, rank));
  ncclM2nHandle_t handle;
  ncclM2nConnector_t connector;
  NCCL_CHECK(ncclM2nInit(&handle, NULL));
  NCCL_CHECK(ncclM2nGetConnectorFromComm(handle, comm, &connector));

  int source = rank < 2, index = rank % 2;
  size_t shape[] = {source ? 4u : 8u, source ? 8u : 4u};
  ncclM2nTensorShard_t shards[] = {{0, 1}, {0, 1}};
  shards[source ? 0 : 1].shardIndex = index;
  shards[source ? 0 : 1].shardCount = 2;
  float *weight, host[32];
  CUDA_CHECK(cudaMalloc((void**)&weight, sizeof(host)));
  ncclM2nTensor_t tensor = NCCL_M2N_TENSOR_INITIALIZER;
  tensor.dataPtr = weight;
  tensor.localShape = shape;
  tensor.ndims = 2;
  tensor.dtype = ncclFloat32;
  ncclM2nReshardTensorInputs_t inputs = NCCL_M2N_RESHARD_TENSOR_INPUTS_INITIALIZER;
  inputs.tensorName = "model.layers.0.self_attn.q_proj.weight";
  inputs.tensor = &tensor;
  inputs.shard = shards;
  ncclM2nReshardRequest_t request;
  NCCL_CHECK(ncclM2nReshardInit(connector, &inputs,
      source ? NCCL_M2N_ROLE_SOURCE : NCCL_M2N_ROLE_DESTINATION, &request));
  NCCL_CHECK(ncclM2nConnectorSync(connector));  // All ranks; registration is now prepared.

  for (int update = 0; update < 3; ++update) {
    if (source) {
      for (int e = 0; e < 32; ++e)
        host[e] = (float)(update * 64 + (index * 4 + e / 8) * 8 + e % 8);
      CUDA_CHECK(cudaMemcpy(weight, host, sizeof(host), cudaMemcpyHostToDevice));
    }
    NCCL_CHECK(ncclM2nReshardStart(request, NULL));
    NCCL_CHECK(ncclM2nReshardWait(request));
    if (!source) {
      CUDA_CHECK(cudaMemcpy(host, weight, sizeof(host), cudaMemcpyDeviceToHost));
      for (int e = 0; e < 32; ++e)
        if (host[e] != (float)(update * 64 + (e / 4) * 8 + index * 4 + e % 4))
          MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
  NCCL_CHECK(ncclM2nReshardDestroy(request));
  NCCL_CHECK(ncclM2nConnectorDestroy(connector));
  NCCL_CHECK(ncclM2nFinalize(handle));
  NCCL_CHECK(ncclCommDestroy(comm));
  CUDA_CHECK(cudaFree(weight));
  if (rank == 0) puts("C example passed");
  MPI_Finalize();
  return 0;
}
```

From the repository root after building the library:

```bash
mpicc -std=c11 connector_example.c -o connector_example \
  -I nccl_m2n/src -I "$NCCL_HOME/include" -I "$CUDA_HOME/include" \
  -L build/lib -lnccl_m2n -L "$NCCL_HOME/lib" -lnccl \
  -L "$CUDA_HOME/lib64" -lcudart
export LD_LIBRARY_PATH="$PWD/build/lib:$NCCL_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
mpirun -np 4 ./connector_example
```

#### Python example

Save as `connector_example.py`. Install the [Python package](../python/README.md),
PyTorch with CUDA support, and mpi4py. The example uses the same four-rank layout
and persistent request as the C program, with the installed library/bindings.

```python
import mpi4py
mpi4py.rc.thread_level = "single"
from mpi4py import MPI
import torch
import nccl.core as nccl
import nccl.m2n as m2n


def main():
    mpi = MPI.COMM_WORLD
    rank = mpi.rank
    if mpi.size != 4:
        raise ValueError("launch exactly four MPI processes")
    local = mpi.Split_type(MPI.COMM_TYPE_SHARED)
    torch.cuda.set_device(local.rank)
    local.Free()

    # One communicator across all four ranks; no per-layer subcommunicators.
    uid = nccl.get_unique_id(empty=rank != 0)
    mpi.Bcast([uid.as_ndarray, MPI.BYTE], root=0)
    comm = nccl.Communicator.init(nranks=mpi.size, rank=rank, unique_id=uid)
    handle = m2n.Handle.create()
    connector = handle.get_connector_from_comm(comm)
    source, index = rank < 2, rank % 2
    weight = torch.empty((4, 8) if source else (8, 4), device="cuda")
    shards = [m2n.TensorShard(0, 1), m2n.TensorShard(0, 1)]
    shards[0 if source else 1] = m2n.TensorShard(index, 2)
    inputs = m2n.ReshardTensorInputs(
        "model.layers.0.self_attn.q_proj.weight", m2n.LocalTensor(weight), shards)
    role = m2n.Role.SOURCE if source else m2n.Role.DESTINATION
    request = connector.reshard_init(inputs, role)
    connector.sync()  # Every connector rank participates.

    for update in range(3):
        reference = torch.arange(64, dtype=torch.float32, device="cuda").reshape(8, 8)
        reference.add_(update * 64)
        expected = reference.chunk(2, dim=0 if source else 1)[index]
        if source:
            weight.copy_(expected)  # Reuse the registered allocation.
        request.start(stream=torch.cuda.current_stream())
        request.wait()  # CPU-blocking completion.
        if not source:
            assert torch.equal(weight, expected)

    request.destroy()
    connector.destroy()
    handle.destroy()
    comm.destroy()
    if rank == 0:
        print("Python example passed")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
```

```bash
mpirun -np 4 python connector_example.py
```

---

## Build Reference

Both Make and CMake are supported; pick the one that fits your toolchain.

### Make targets

| Target | Output | Notes |
|---|---|---|
| `make` / `make lib`             | `build/lib/libnccl_m2n.so`                  | Library only; no MPI link. |
| `make reshard`                  | `build/bin/reshard_bench`                | Single-layer bench (links MPI). |
| `make reshard_batch_user_window` | `build/bin/reshard_batch_bench_user_window` | Batched/concurrent comm sweep. |
| `make reshard_model`            | `build/bin/reshard_model_bench`           | Config-driven model transfer bench (links MPI). |
| `make bench`                    | All bench binaries above                    | |
| `make bench reshard`            | Equivalent to `make reshard`                | Sub-name picker, see `make help`. |
| `make install`                  | Copies `lib` + `nccl_m2n.h` to `$PREFIX`  | Defaults `PREFIX=/usr/local`. |
| `make clean`                    | Removes M2N artifacts from `build/`         | Preserves other libraries' artifacts. |

### CMake targets

```bash
cmake -S nccl_m2n -B build -DNCCL_HOME="$NCCL_HOME" \
      [-DNCCL_M2N_BUILD_BENCH=ON]
cmake --build build -j [--target <name>]
```

| `--target` | Output | Notes |
|---|---|---|
| *(default)*           | `build/lib/libnccl_m2n.{so,a}`            | Builds all configured targets. |
| `nccl_m2n_shared`    | `build/lib/libnccl_m2n.so`                | Library only. |
| `nccl_m2n_static`    | `build/lib/libnccl_m2n.a`                 | Static archive. |
| `reshard_bench` *etc.* | `build/bin/<name>`                        | Requires `-DNCCL_M2N_BUILD_BENCH=ON`. |
| `install`             | Copies `lib` + headers to `CMAKE_INSTALL_PREFIX` | Defaults `/usr/local`. |

### Required environment

| Variable | Default | Purpose |
|---|---|---|
| `NCCL_HOME` | Make: `third_party/nccl/build` (vendored submodule); CMake: required at configure time (no default) | Path to a from-source NCCL build (`$NCCL_HOME/include/nccl_device.h` must exist). Make reads the env var directly; CMake configure fails when `NCCL_HOME` is unset. Pass `-DNCCL_HOME=...` or set the environment variable. Override to point at your own build. |

### Optional environment / cache vars

| Make var | CMake equivalent | Default | Purpose |
|---|---|---|---|
| `CUDA_HOME` | auto-detected by `find_package(CUDAToolkit)` | `/usr/local/cuda` | CUDA install. CUDA ≥ 12.8 is needed for the default `sm_100` arch. |
| `MPI_HOME` | auto-detected by `find_package(MPI)` | system MPI | Used by benchmarks only (the library does not link MPI). |
| `PREFIX` | `CMAKE_INSTALL_PREFIX` | `/usr/local` | `install` destination. |
| `NVCC_GENCODE` | `CMAKE_CUDA_ARCHITECTURES` | `sm_80, sm_90, sm_100` (Make) / `80;90;100` (CMake) | Target GPU arch. |
| `DEBUG=1` / `DEBUG=full` | `-DCMAKE_BUILD_TYPE=Debug` (+ `-DCMAKE_CUDA_FLAGS_DEBUG=...`) | unset / Release | Line info / device debug. |
| `BUILDDIR` | `cmake -B <dir>` | `build/` | Make output directory. |

---

## Benchmarks

All benches link MPI for NCCL bootstrap; rank 0 broadcasts the unique ID.

### Single layer — `reshard_bench`

Drives one reshard with the configuration given on the command line; runs
warmup + timed iterations, optionally validates the byte pattern.

```bash
# 8 GPUs, 2-D, same-dim sharding
mpirun -np 8 ./build/bin/reshard_bench \
    --src-mesh-dims 1,4 --dst-mesh-dims 1,4 \
    --tensor-dims 1024,1024 \
    --src-shard-dim 0 --dst-shard-dim 0 \
    --algorithm ring --validate

# 3-D cross-dim
mpirun -np 8 ./build/bin/reshard_bench \
    --src-mesh-dims 1,4 --dst-mesh-dims 1,4 \
    --tensor-dims 256,128,64 \
    --src-shard-dim 0 --dst-shard-dim 2 \
    --algorithm ring --validate
```

`--help` lists all flags (`--lb-mode`, `--print-all-ranks`,
`--verbose`, ...).

### Model transfer — `reshard_model_bench`

A config-driven benchmark that measures disaggregated model resharding using
real model parameter shapes, dtypes, and parallelism configs. Unlike the
synthetic `reshard_bench` (single-layer), this benchmark reads HuggingFace-style model config
and system config JSON files, automatically computing placement rules, expert
grouping, PP stage mapping, and deduplication.

#### How It Works

- Parses the model config (per-parameter shapes/dtypes) and system config
  (train/gen parallelism: TP, CP, EP, DP, PP) into a transfer descriptor
  per parameter.
- Groups per-expert weights into 3D tensors and deduplicates repeated
  PP-stage patterns by default (disable with `--no-dedup`).
- Infers each parameter's placement (column-/row-/expert-parallel, or
  replicated) from its name.
- Creates one NCCL communicator and CUDA stream per (train_stage,
  gen_stage) pair, and allocates a device buffer per transfer descriptor.
- Runs a warmup pass followed by timed iterations (with optional
  `--validate` correctness checks), reporting per-pattern and aggregate
  bandwidth/latency.

#### Input File Formats

**Model config JSON** (generated by `hf_converter.py` from a HuggingFace repo):

```json
{
  "lm_head.weight": { "shape": [129280, 7168], "dtype": "BF16" },
  "model.layers.0.self_attn.q_proj.weight": { "shape": [7168, 7168], "dtype": "F8_E4M3" },
  "model.layers.0.input_layernorm.weight": { "shape": [7168], "dtype": "BF16" }
}
```

**System config JSON**:

```json
{
  "train": {
    "num_gpus": 32,
    "tp_size": 1,
    "cp_size": 1,
    "ep_size": 16,
    "dp_size": 1,
    "pp_size": 2
  },
  "generation": {
    "num_gpus": 32,
    "tp_size": 8,
    "cp_size": 1,
    "ep_size": 1,
    "dp_size": 4,
    "pp_size": 1
  }
}
```

Total MPI world size must equal `train.num_gpus + generation.num_gpus`.
Ranks `[0, train.num_gpus)` are trainers; ranks
`[train.num_gpus, total)` are generators.

An optional top-level `envs` object, next to `train` and `generation`, sets environment
variables that the layout needs, before NCCL and M2N initialize, for example the staging pool
size:

```json
{
  "envs": {
    "NCCL_RESHARD_PACK_BUFFSIZES": "1879048192:2"
  }
}
```

Values must be strings. A variable that is already set to a non-empty value in the
environment wins over the config. The benchmark sets `NCCL_RESHARD_ALGORITHM` and
`NCCL_RESHARD_LB_MODE` from its `--algorithm` and `--lb-mode` options, and
`NCCL_RESHARD_LOG_LEVEL` under `--verbose`, so `envs` rejects those names in that case: use the
options instead.

#### Building

```bash
make bench reshard_model
make bench reshard_model NVCC_GENCODE="-gencode=arch=compute_100,code=sm_100"
```

#### Running

```bash
mpirun -np <total_gpus> ./build/bin/reshard_model_bench \
    --model-config benchmarks/configs/model_configs/<model>.json \
    --system-config benchmarks/configs/system_configs/<system>.json \
    --iterations 10 --warmup 2 \
    --algorithm auto --lb-mode node \
    --validate
```

`--help` lists all flags and defaults.

#### Shipped configs

This tree ships a toy DeepSeek-style model config at
`benchmarks/configs/model_configs/dsv3-toy.model.json` plus system config
examples under `benchmarks/configs/system_configs/`:

- `dsv3-128gpus-gb200.json`
- `dsv3-256gpus-gb200.json`
- `dsv3-pp-64gpus-gb200.json`
- `qwen235b-TP2CP2PP4EP16-128gpus-gb200.json`

---

## Timeouts

Set `NCCL_M2N_TIMEOUT_MS` or `ncclM2nConfig_t.timeoutMs` so that an M2N call
does not wait forever on the host for a dead or stalled peer. A host wait that
passes the call's deadline returns `ncclTimeout`. M2N never exits the process.

- **Scope.** The deadline starts once the call has resolved its handle and
  tensor descriptors. It bounds the waits for non-blocking NCCL host calls
  (window registration, DevComm creation, split; for PACK_HOST, its
  Send/Recv groups and its replica communicators). M2N creates a PACK_HOST
  replica communicator non-blocking only in a call with a timeout, since
  non-blocking costs some steady-state latency; replica communicators are
  pooled, so one created by a call without a timeout stays blocking for
  later calls. It does not bound the CUDA syncs inside a call (PACK_HOST
  synchronizes its stream while it sets up a replica group) or in
  `ncclM2nFinalize`, and it does not watch GPU work after the call returns.
- **Requirement.** Use communicators created with `ncclConfig_t.blocking = 0`.
  On a blocking communicator, an NCCL host call that waits for a dead peer
  never returns. NCCL does not report a communicator's blocking mode, so M2N
  only logs this requirement once, at the first handle with a timeout.
- **Groups.** `ncclReshard` inside a group starts no deadline. In
  `ncclM2nGroupEnd`, each fused PACK submission has one deadline, and each
  entry that runs on its own has its own deadline. A group can therefore wait
  for more than one timeout in total. After a timeout, `ncclM2nGroupEnd`
  returns `ncclTimeout` and submits no further entries. Entries submitted
  before it stay on their streams, and the last error names the entry that
  timed out.
- **Connectors and persistent requests.** `ncclM2nGetConnectorFromComm`,
  `ncclM2nConnectorSync`, `ncclM2nReshardStart`, `ncclM2nReshardWait` and
  `ncclM2nConnectorDestroy` each start their own deadline from the handle's
  timeout: the connector control exchanges, the submission, and the wait for
  the request to complete. The timeout of `ncclM2nReshardWait` counts from the
  Wait, not from the Start. After a timeout, the request and its connector fail
  and cannot be reused; a connector whose Destroy timed out keeps its resources.
  `ncclM2nReshardInit` does not wait, so it has no deadline.
- **After a timeout.** M2N is unusable for the rest of the process. Every
  later `ncclM2nInit`, `ncclM2nGroupStart`, `ncclM2nGroupEnd`, `ncclReshard`,
  `ncclReshardWithWindow`, `ncclM2nGetConnectorFromComm`, `ncclM2nReshardInit`,
  `ncclM2nConnectorSync`, `ncclM2nReshardStart` and `ncclM2nReshardWait` returns
  `ncclTimeout` before any work, on every communicator; `ncclM2nFinalize`,
  `ncclM2nGroupAbort`, `ncclM2nReshardDestroy` and `ncclM2nConnectorDestroy`
  still run. A call
  already running on another thread returns `ncclTimeout` at its next wait for
  NCCL, which can be after part of its work is enqueued: its peers see a
  partial transfer, so give them a timeout too. On the thread whose call timed
  out, `ncclM2nGetLastError()` names the call and the wait that expired; a later
  call that M2N rejects reports only `ncclTimeout`. The first timeout logs
  one line on stderr; M2N's other log messages stop. Stop
  submitting M2N work, do not synchronize a stream that M2N used, and restart
  the process. Teardown leaks the shared resources instead of waiting on stuck
  work.
- **Finding the cause.** `ncclTimeout` names neither the cause nor the stalled
  peer. Check `cudaStreamQuery` on your stream (a device fault, or a stream
  that is still blocked) and `ncclCommGetAsyncError` on each communicator (a
  network or remote error).
- **API lock.** The first wait for the M2N API lock is not counted, and a
  timed-out wait takes the lock back before the call returns. A call can still
  wait for the lock behind a call that has no timeout, so set a timeout on
  every handle.

## Runtime environment variables

### Generic

Apply regardless of the selected copy algorithm.

| Variable | Effect |
|---|---|
| `NCCL_RESHARD_LOG_LEVEL`      | One of `NONE`, `WARN` (default), `INFO`, `DEBUG`, `TRACE`. |
| `NCCL_RESHARD_COPY_ALGORITHM` | `PACK_HOST` (default, HOST for ordinary calls; DEVICE PACK for the window entry point), `PACK` (existing DEVICE implementation), `DIRECT`, or `PIPE` (beta). Explicit `PACK` retains its previous meaning. |
| `NCCL_RESHARD_NUM_CTAS`       | Directly overrides the resolved CTA count; invalid values are ignored. |
| `NCCL_RESHARD_DEVCOMM_CACHE_CAPACITY` | Maximum cached DevComms per process (default 64). A positive integer, captured at runtime initialization; host storage is allocated on first use and DevComms are created lazily. No runtime eviction or automatic growth. Exhaustion fails locally before new DevComm creation; abort the distributed job on error, increase the limit, and restart. No cross-rank admission collective is performed, so peers may otherwise remain waiting in setup. Does not change split-communicator or persistent-control limits. |
| `NCCL_M2N_TIMEOUT_MS`         | Default per-call timeout in milliseconds; unset or `0` disables it. `ncclM2nConfig_t.timeoutMs` overrides it per handle. Requires non-blocking communicators. See [Timeouts](#timeouts). |

### Algorithm-specific

| Variable | Algorithm | Effect |
|---|---|---|
| `NCCL_RESHARD_PACK_BUFFSIZES` | PACK, PACK_HOST | Bounded staging pool as comma-separated `size[:slots]` buckets (default `536870912:2`). Sizes accept bytes or binary `k`/`m` suffixes; omitted slots default to one. Invalid profiles retain the built-in default. DEVICE only: multiple size buckets disable split comm and use the parent DevComm path; one bucket with multiple slots retains split support. HOST reuses the pool/events without device registration. |
| `NCCL_RESHARD_STAGING_NUM_CHANNELS` | DIRECT, PIPE | Channel count for the channelized staging pool (separate from PACK's pool above); default 4, or 8 for PIPE host-RMA. |
| `NCCL_RESHARD_STAGING_CHANNEL_SIZE` | DIRECT, PIPE | Per-channel data capacity for that pool; default 8 MiB, or 128 MiB for PIPE host-RMA. |
| `NCCL_RESHARD_STAGING_CHUNK_SIZE` | DIRECT, PIPE | Chunk size within a staging channel; default 1 MiB, or 32 MiB for PIPE host-RMA. |
| `NCCL_RESHARD_PIPE_NET_MODE` | PIPE (beta) | `DEVICE` (default, persistent CUDA kernel) or `HOST_RMA` (host-initiated NCCL one-sided put/signal). `HOST_RMA` requires NCCL 2.31.2 or newer (public tag `v2.31.2-1`); older NCCL can hang when a rank has no PIPE edges, so `ncclReshard` returns `ncclInvalidUsage` instead. |
| `NCCL_RESHARD_GEN_COMM_CONCURRENCY` | PACK, PIPE split-comm | Positive execution-concurrency limit, maximum 64, set before runtime initialization. PACK: an explicit value caps active physical slots in each bucket to `min(configured slots, limit)`; commB uses the same effective slot count. If unset, PACK preserves its configured profile, including profiles with more than four slots. PIPE: lane count, default 4; lane = agreed persistent namespace ID modulo concurrency. Parents sharing a lane are event-ordered but retain separate persistent signals/counters, and must be submitted in consistent relative order across generator ranks. No additional collective. |
| `NCCL_RESHARD_GEN_COMM_PARENT_CAPACITY` | PIPE split-comm | Reserved persistent parent namespaces per shared generator commB (default 8, maximum 64), independent of concurrency. Set before runtime initialization. A parent reuses its namespace across calls; IDs never wrap or recycle during the runtime epoch. Exceeding capacity fails collectively during parent setup. Signals/counters are reserved for all namespaces up front; execution contexts are sized by concurrency. Does not affect PACK. |

### PACK_HOST

`NCCL_RESHARD_COPY_ALGORITHM=PACK_HOST` selects host-orchestrated PACK. It is also the unset-environment default; explicit `PACK` selects DEVICE.

`ncclReshardWithWindow` dispatches PACK_HOST to DEVICE PACK, not to HOST with
registered buffers. This avoids mixing registered user receives with
unregistered packed sends in parent NCCL Send/Recv. The route is per call,
including grouped calls, and is selected by entry point on every rank rather
than a rank-local registration guess. Window fallback tests are DEVICE
compatibility coverage, not HOST execution coverage.

HOST and DEVICE staging use distinct lazy pools so DEVICE registration cannot
contaminate a later HOST call on the same communicator. Each retains the
configured bucket/slot bounds; applications using both paths may retain both
pools. HOST-only applications allocate only HOST staging. Caller-owned windows
are never deregistered or modified by this dispatch policy.

PACK_HOST keeps the existing normalized tensor/mesh contract, overlap planner,
CE packing geometry, staging pool, and caller-stream ordering. It does not copy
tensor payloads to host memory. It stripes each destination shard along its
leading local dimension across destination replicas, sends each stripe through
ordinary NCCL Send/Recv on the caller's parent communicator, then performs an
in-place AllGather among ranks holding the same destination shard. Contiguous
receives land directly in their final stripe. Other rectangles use CE unpacking
before AllGather. Noncontiguous source rectangles are packed once and reused.

No M2N parent split, DevComm, window registration, GIN, or control AllReduce is
used. AllGather still requires ordinary host NCCL communicators: these are built
directly with `ncclCommInitRankConfig`, with unique IDs distributed using parent
P2P. Pooled setup gathers ordered GPU UUIDs, process identities and staging
profiles using cold parent Send/Recv exchanges, then agrees on a resource lane
and communicator instance. It does not initialize a parent metadata collective.
Replica0 proposes the lane; local physical staging-slot numbers may differ.
The key includes the complete ordered generator membership, replica order,
effective staging profile and lane, but excludes the source group and PP parent
handle. Partial cache hits or different distributed instances fail closed.
Small control scratch is separate from the bounded tensor staging pool and
stays allocated until epoch finalization (retained after a quarantining error).

AG owners are shared across parent aliases, with one completion event and
host-submission reservation per lane, and are destroyed exactly once at epoch
finalization. Each AG waits on the previous use of its lane before submitting
on the caller stream. Tensor staging already uses the existing bounded PACK
pool and is not duplicated per PP parent. An explicit
`NCCL_RESHARD_GEN_COMM_CONCURRENCY=C` caps each configured bucket to
`min(slots,C)`; AG owners are bounded by the **total effective slots** per ordered
generator group (a multi-bucket profile can therefore exceed C). Unset preserves
the configured profile. Pooling is always enabled; there is no per-parent mode.

The first HOST PACK call of each layout (dtypes, local shapes, meshes and
placements) on a parent is collective: all parent ranks make their NCCL
connections and synchronize before any data is queued (an async error on the
parent or its AG lane ends that wait with the error). Later calls of that
layout only enqueue work; a parent with very many distinct layouts can repeat
this setup. All parent ranks, including inactive ranks, must make first calls
of new layouts, and first-use setup, in the same order; a different order fails
with an error where it can and can otherwise hang.
Parents sharing an AG lane must be submitted in the
same relative order across that generator group, as for pooled split commB.
A local mutex is not a distributed scheduler: arbitrary concurrent cross-parent
collective order is unsupported. Overlapping cold construction of the same owner
from multiple host threads in one process is unsupported; rejection is not guaranteed. Ordinary NCCL communicator
memory still exists; this is not a zero-memory transport.

The initial HOST policy balances source replicas uniformly and ignores the
DEVICE algorithm, load-balance, split, and GIN tuning knobs. If the destination's
leading local dimension cannot divide evenly among replicas, HOST logs
`fallback=1` and uses direct Send/Recv to all replicas; it never silently selects
DEVICE. One destination replica needs no AllGather. Dynamic plans support the
library's 1D–3D, repeated-axis and multi-axis mesh sharding layouts, not just Qwen
FFN geometry. Execution plans are CPU-local and rebuilt for each call, without a
layout-count cap. There are at most 256 parent aliases and 256 pooled AG owners
per process/epoch; resource exhaustion fails rather than evicting in-flight resources. Scratch
must fit the configured PACK staging bucket. Finalizing the last M2N handle
drains staging and releases owned host communicators. Protocol failures quarantine
the epoch rather than reusing potentially in-flight resources. CUDA graph capture
remains unsupported for this copy entry point; existing DEVICE and PIPE behavior
is selected explicitly and otherwise unchanged.

Known failure/lifetime limitations: configuration must agree across participating
ranks, a parent used with HOST PACK must stay alive and unreplaced until epoch
finalization,
and asymmetric local setup/allocation errors or quarantine can strand peers.
Local quarantine prevents unsafe reuse; it is not distributed recovery.
These shared lifecycle limitations are not fixed by this backend.

Modelbench optionally exports per-rank JSON to `MODEL_BENCH_METRICS_DIR`.
Records identify the selected process-local CUDA device and UUID, timings and
synchronized resident-memory endpoints (not asynchronous peaks). Export errors
are fatal. Initial memory sampling currently runs even without JSON export;
no per-call memory profiling is added to the production HOST library.

CPU planner/runtime-spy regression tests (these compile local CPU stubs, not GPU
code): `M2N_TEST_NCCL_INCLUDE=$NCCL_HOME/include python3 tests/test_host_pack.py`.
Live public-API coverage: launch `multi_dim_test_mpi --host-pack --grouped` on
8 ranks; also run with `--nonblocking` and `--default-stream`.

---

## Contributing

Issues and merge requests are tracked on this same GitLab project. When
reporting a bug, include:

- Cluster / GPU model and NCCL version.
- The mesh shape, tensor shape, shard dims, algorithm, and load-balance mode
  used.
- The minimal `reshard_bench` command line that reproduces the issue.

See `RELEASE.md` for release history.

---

## Third-party software

This product includes `nlohmann/json` (JSON for Modern C++), which is used
for JSON parsing and serialization.

| Component | Version | Source | License and copyright | Used by |
|---|---|---|---|---|
| [JSON for Modern C++](https://github.com/nlohmann/json) (`nlohmann/json`) | 3.12.0 | `json.hpp` from `nlohmann/json`, for example upstream `single_include/nlohmann/json.hpp`; bundled here as `third_party/nlohmann/json.hpp` | MIT License; Copyright (c) 2013-2025 Niels Lohmann | `benchmarks/reshard_model_bench.cu` parses model and system configuration JSON files. |

The applicable third-party copyright and license notice is included in this
product's [nlohmann/json MIT license file](third_party/nlohmann/LICENSE.MIT).

---

## License

Apache-2.0 in the NCCL contrib drop, inherited from the parent `nccl/nccl`
`LICENSE.txt`. The third-party license for the vendored `nlohmann/json`
dependency is in [`third_party/nlohmann/LICENSE.MIT`](third_party/nlohmann/LICENSE.MIT).
© NVIDIA Corporation.
