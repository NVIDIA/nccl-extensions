# NCCL M2N Python API

The `nccl.m2n` package provides Python access to the NCCL M2N resharding
library. See the [Python package overview](../../README.md) for installation
and packaging information.

## Entry points

`nccl.m2n.reshard` is the primary entry point and uses staging.
`nccl.m2n.reshard_with_window` is a compatibility alias that ignores the
supplied window; providing one does not guarantee zero-copy execution.

The package also provides explicit handles, grouped submission, mesh and
placement descriptors, and DTensor interop.

```python
import nccl.m2n as m2n

# Staging-backed reshard.
m2n.reshard(src, dst, comm, stream=stream, src_mesh=src_mesh,
            src_placements=src_placements, dst_mesh=dst_mesh,
            dst_placements=dst_placements)

# Compatibility entry point for a caller-registered window.
m2n.reshard_with_window(src, dst, comm, window, stream=stream,
                        src_mesh=src_mesh, src_placements=src_placements,
                        dst_mesh=dst_mesh, dst_placements=dst_placements)
```

## Mesh and placement

`Mesh` accepts flat rank lists and nested 2-D rank grids. A flat list keeps the
historical Python `Mesh.dims == (N, 1)` view while emitting a native 1-D C
descriptor. Use one placement for a flat list and two placements for a nested
2-D grid. The current Python API supports one or two mesh dimensions.

The C descriptor uses borrowed arrays for `dims`, `localShape`, and
`placements`; grouped calls snapshot those arrays before submission.

Existing high-level `nccl.m2n` call signatures remain source-compatible for
2-D callers. The low-level C ABI and generated Cython struct view intentionally
change from fixed inline arrays to versioned pointer-backed descriptors. Code
that initializes `ncclMesh_t` or `ncclDistTensor_t` directly must use the new
descriptor layout.

For example, this uses native 1-D source and destination meshes. `comm` must
cover all source and destination ranks, and `rank` is this process's rank in
that communicator:

```python
import torch
import nccl.m2n as m2n

src_size, dst_size = 4, 4
global_rows = 4096
src_mesh = m2n.Mesh([src_size], start_rank=0)
dst_mesh = m2n.Mesh([dst_size], start_rank=src_size)
stream = torch.cuda.current_stream()

src = (
    torch.empty((global_rows // src_size,), device="cuda")
    if rank < src_size
    else None
)
dst = (
    torch.empty((global_rows // dst_size,), device="cuda")
    if rank >= src_size
    else None
)
m2n.reshard(
    src,
    dst,
    comm,
    stream=stream,
    src_mesh=src_mesh,
    src_placements=[m2n.Shard(0)],
    dst_mesh=dst_mesh,
    dst_placements=[m2n.Shard(0)],
)
stream.synchronize()
```

## Persistent resharding API

The request API is additive. Existing reshard functions, distributed-tensor
placement descriptors and grouping calls retain their existing interfaces.
The persistent API uses local tensor names and shard coordinates; matching and
planning happen in the native runtime. `TensorShard(index, count)` describes logical ownership.
`LocalTensor` describes a contiguous row-major local buffer, shape and dtype.
`ReshardTensorInputs` associates its matching name and one shard coordinate per
tensor dimension with that tensor. There is no layout field in this release.
Rebuild this unreleased draft's library and bindings together. The existing
legacy API ABI remains unchanged. The installed native library must provide the complete
request API. Libraries compatible with the existing legacy ABI remain usable
for legacy calls; requesting the persistent API from a library without its symbols raises
`FunctionNotFoundError` before connector creation.

```python
# comm is an NCCL4Py communicator covering all source and destination ranks.
# weight is a contiguous local CUDA tensor; role and coordinates are local.
connector = handle.get_connector_from_comm(comm)  # collective, CPU blocking
local = m2n.LocalTensor(buffer=weight)
inputs = m2n.ReshardTensorInputs(
    "model.layers.3.mlp.experts.17.gate_proj.weight", local,
    shards=[m2n.TensorShard(shard_index, shard_count), m2n.TensorShard(0, 1)],
)
request = connector.reshard_init(inputs, role=m2n.Role.SOURCE)  # destination uses DESTINATION
# Register any additional locally owned tensors before sealing the generation.
connector.sync()  # every connector rank participates, including empty ranks
request.start(stream=stream)
request.wait()  # blocks the CPU; releases the GIL while waiting in native code
# Update contents and repeat Start/Wait with the same buffer/layout if needed.
request.destroy()
connector.destroy()  # collective; all local requests must already be destroyed
```

`TensorShard(index, count)` specifies a coordinate for each tensor dimension;
it is distinct from the legacy mesh placement `Shard(dim)`. Shape and dtype
are inferred from tensor objects. Raw device pointers require explicit
`local_shape` and `dtype`. Buffers must be contiguous; the wrapper performs no
implicit GPU allocation or packing. Native v1 supports 1–3 dimensions and at
most one sharded dimension per side. Source replicas must contain identical data.

Init copies metadata locally. Registration orders and local tensor sets may
differ. Every owner of each tensor included in the generation must register.
Sync blocks until native matching/validation/preparation finishes; it does not
transfer tensor data. After Sync, further Init calls belong to the next
generation, and old prepared requests remain valid. Complete all outstanding
executions with Wait before Sync. Calls on a connector must be serialized.
Execution order across overlapping participant groups must remain consistent
across ranks, and Start may perform lazy collective backend setup.

Live connectors are pinned until explicit destruction, so dropping Python
references (including reference cycles) cannot free buffers still held by native
requests. Applications must destroy requests and connectors explicitly.
A request retains its tensor object until successful destruction, including
between transfers. The connector retains its handle, communicator and requests.
Do not resize/reallocate registered tensors; Start checks their original pointer,
shape and dtype. Raw pointers and integer handles require caller-managed owners.
Streams are retained until Wait succeeds; `None` passes the native null stream.
Order producer work before Start using the caller stream or explicit dependencies.
Start/Wait are outside NCCL/M2N groups and CUDA graph capture. Destruction is
explicit; Python garbage collection never initiates collective cleanup.
Native errors preserve their NCCL status and detail. A failed operation retains
owners until successful cleanup; execution failure follows the native fail-stop
contract. Failed metadata generations can be destroyed and corrected as described
in the [native API contract](../../../nccl_m2n/src/nccl_m2n.h).

## Grouping M2N calls

Use `m2n.group()` to submit several reshard calls together. The context ends
the group on success and aborts it if its body raises an exception.

Grouping defines a submission boundary and preserves abort and error
semantics. Grouping does not guarantee a performance benefit, and broader
grouping optimizations are future work.

```python
import nccl.m2n as m2n

# `comm`, `stream`, `src0`, `dst0`, `src1`, and `dst1` are prepared as for a
# normal M2N reshard call.
with m2n.init() as handle:
    with m2n.group():
        handle.reshard(comm, src0, dst0, stream=stream)
        handle.reshard(comm, src1, dst1, stream=stream)
    stream.synchronize()
```

For explicit control, pair `group_start()` with `group_end()` and abort on an
exception:

```python
with m2n.init() as handle:
    m2n.group_start()
    try:
        handle.reshard(comm, src0, dst0, stream=stream)
        handle.reshard(comm, src1, dst1, stream=stream)
    except BaseException:
        m2n.group_abort()
        raise
    else:
        m2n.group_end()
    stream.synchronize()
```

## JAX sample

[`reshard_jax.py`](examples/reshard_jax.py) demonstrates a BF16 weight transfer
from row sharding to column sharding. By default, it uses source ranks 0-1 and
destination ranks 2-3. It launches one local Python process per rank, uses JAX
arrays at both framework boundaries, and writes directly into a JAX-owned
mutable destination Ref before freezing it as a JAX array.

Install GPU-enabled JAX separately. The default layout needs four visible CUDA
devices, one per rank. Wait for the source JAX array before passing its pointer
to M2N, and keep it alive until the transfer completes. Keep the destination
Ref alive and synchronize the M2N CUDA stream before freezing and reading it.
The raw-pointer write is outside JAX's execution model, so this is eager
interop with explicit stream ordering, not a JAX FFI integration.

Use `--source-ranks`, `--destination-ranks`, and `--timeout-seconds` to change
the default `2 + 2` layout and synchronization timeout. The process count is
the sum of source and destination ranks.

The launcher is intentionally minimal and does not implement production failure
recovery.

```bash
python -m nccl.m2n.examples.reshard_jax --shape 4096,4096

# One source rank and three destination ranks.
python -m nccl.m2n.examples.reshard_jax --shape 8,12 \
  --source-ranks 1 --destination-ranks 3
```

## Benchmark

Install the optional benchmark dependency before running the packaged M2N
benchmark:

```bash
pip install 'nccl-extensions[bench]'
python -m nccl.m2n.benchmarks.reshard_bench --help
```

## Native library loading

The M2N loader uses `NCCL_M2N_LIBRARY` when supplied. Otherwise, it prefers the
bundled `nccl/m2n/lib/cu12` or `lib/cu13` library selected by the installed
`cuda.bindings` major, and retains the existing `NCCL_M2N_HOME`, Conda, CUDA,
and SONAME fallbacks.

### Reusing fixed reshard geometry

For repeated copy/staging reshards with unchanged shapes, dtypes, meshes and
placements, prepare the geometry once on the explicit handle:

```python
prepared = handle.prepare_reshard(src_template, dst_template)
# Construct fresh DistTensor descriptors with this update's current buffers.
handle.reshard(comm, current_src, current_dst, stream=stream, prepared=prepared)
```

Templates may have `None` buffers. Preparation retains private host metadata,
not tensors, device pointers, communicators or streams. Each call validates the
current descriptors against both prepared geometries and creates independent
call structs that reference the fixed metadata. The same preparation is usable
inside `group()`; native enqueue copies the descriptors' metadata before the
Python call returns. Public `DistTensor.as_binding()` results stay independent
and mutable. Preparations belong to one handle and cannot be used after it is
destroyed or with another handle.

This only reuses descriptor geometry. Callers still own live CUDA buffer
lifetimes until completion; new source values must be supplied on every update.
A native failure retains its existing fail-stop semantics. Ordinary calls and
`reshard_with_window` are unchanged. CPU-only descriptor tests do not qualify
GPU correctness or establish an end-to-end speedup.

## Binding validation

Build/install the wheel, then run CPU descriptor/API checks against that installed
package:

```bash
python -m unittest discover -s python/tests -p 'test*.py' -v
```

With four/eight MPI ranks and one rank per GPU, `python/tests/m2n_request_mpi.py`
validates request lifetimes, GC retention, generations, subset participation,
streams, replicas, 1–3-D layouts, and raw pointers. Eight-rank mode additionally
uses the tiny Qwen manifest with source PP2 and destination PP1/PP2, following
the model benchmark's TP placement rules, and tests 256 individual expert gates
with source EP4 and destination TP2/DP2. Set `NCCL_RESHARD_COPY_ALGORITHM` to
`DIRECT`, `PACK` or `PIPE` before launching. Pass
`--qwen-manifest nccl_m2n/benchmarks/configs/model_configs/qwen3-tiny-request.model.json`
in eight-rank mode. `python/tests/m2n_legacy_mpi.py` checks legacy grouping,
abort, data updates and native error details on four ranks. The Python package
CI gate runs the CPU suite after installing the wheel.

Legacy mesh/tensor/config bindings retain descriptor version 2 so the same
Python facade remains usable with supported pre-request native libraries. The
current native API generation is 3 and accepts both compatible legacy versions;
new tensor/input descriptors use their own size/magic headers.
