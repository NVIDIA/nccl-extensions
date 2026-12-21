# nccl-extensions (Python)

Python bindings for the [nccl-extensions](../README.md) communication
libraries.

## Package layout

This package installs into the **`nccl` namespace**, so the import paths are
`nccl.ep`, `nccl.m2n` and `nccl.nd`:

```python
import nccl.ep as ep
import nccl.m2n as m2n
import nccl.nd as nd
```

It contributes exactly four directories to that namespace, and no
`nccl/__init__.py`:

| path | contents |
| --- | --- |
| `nccl/ep/` | public facade for nccl_ep, plus CUDA-specific native libraries and headers |
| `nccl/m2n/` | public facade for NCCL M2N, plus CUDA-specific native libraries and headers. See the [M2N Python guide](nccl/m2n/README.md) for API usage and examples. |
| `nccl/nd/` | public facade for NCCL ND, plus CUDA-specific native libraries and headers. See the [ND Python guide](nccl/nd/README.md). |
| `nccl/_extensions/` | internals shared by every extension library — the Cython bindings, `binding_dataclass`, the distribution version |

## Install

```bash
CUDA_HOME=/usr/local/cuda pip install -e python/
```

Building requires a CUDA toolkit and a Cython toolchain.

Stage native artifacts before building a distributable wheel:

```text
python/nccl/ep/lib/cu{12,13}/libnccl_ep.so.0
python/nccl/ep/include/**
python/nccl/m2n/lib/cu{12,13}/libnccl_m2n.so
python/nccl/m2n/include/**
python/nccl/nd/lib/cu{12,13}/libnccl_nd.so
python/nccl/nd/include/**
```

EP wheels include one regular SONAME file (currently `libnccl_ep.so.0`) in
each `nccl/ep/lib/cu{12,13}/` directory. The Python loader opens this file
directly. Native consumers can link with `-l:libnccl_ep.so.0` (or its full
path) and set RPATH/RUNPATH to the matching CUDA variant directory. Wheels
do not include the unversioned linker name or the full release-version name.

For a complete Linux wheel build, the internal
[`build_assets/build_wheels.sh`](build_assets/README.md) script builds and
stages these artifacts in a temporary project copy before running
cibuildwheel. It does not stage artifacts into the source package tree.

Missing shared libraries emit explicit build warnings by default. Set
`NCCL_EXTENSIONS_REQUIRE_NATIVE_LIBS=1` to turn a missing library into a build
error; the production wheel script sets this automatically. With the default
value `0`, the resulting wheel is not self-contained and needs compatible
external libraries at runtime.

The sdist is source-only and excludes native shared libraries. Building a
wheel from it must stage the native libraries at the paths above to bundle
them, or provide compatible external libraries for runtime loading.

Pick a CUDA-variant extra to pull in the matching runtime stack (they forward
to nccl4py's `cu12` / `cu13` extras, and are mutually exclusive):

```bash
pip install -e 'python/[cu13]'
```

At runtime, the installed `cuda.bindings` major selects the matching bundled
`lib/cu12` or `lib/cu13` native libraries. NCCL EP compiles kernels at runtime
with `NCCL_EP_JIT_NVCC`, `NVCC`, or the compiler under `CUDA_HOME`; that compiler
and its headers must match the selected CUDA major.

> **Do not run Python from inside `python/`.** There is no `nccl/__init__.py`
> there, so that directory resolves only as a namespace portion and these
> modules become invisible. Always go through the editable install.

## NCCL EP Device API

Use `nccl.ep` to prepare a communication handle in Python and `nccl.ep.cute`
to call Dispatch, Recv, Return and Combine inside a CuTe DSL kernel. Install
the `cute` extra for this experimental API. See the [NCCL EP Device API
overview](../nccl_ep/README.md#nccl-ep-device-api) for kernel support.

**Upgrading multi-block CuTe kernels.** Omitting `worker` or passing `None`
now runs the entire operation on the calling block or warp group. If you
relied on the block index, pass `worker=cute.arch.block_idx()[0]` explicitly.
See [worker placement](../nccl_ep/docs/documentation/device_api_reference.md#place-workers).

[Run the CuTe example](../nccl_ep/examples/README.md#cute-dsl) ·
[Prepare a device handle](../nccl_ep/docs/documentation/device_api_reference.md#prepare-a-handle) ·
[Look up device calls](../nccl_ep/docs/documentation/device_api_reference.md#device-operations)

## NCCL EP handle lifecycle

`Group.create_handle(...)` remains the fused route. The v0.2 facade also
exposes the split and imported-handle C APIs, which let applications allocate
routing memory before CUDA graph capture or restore a prepared HT routing
buffer:

```python
import nccl.ep as ep
from nccl.core.typing import NcclDataType

# device_uint8_buffer must provide at least this many bytes.
num_bytes = group.handle_mem_size(ep.Layout.EXPERT_MAJOR, num_topk=-1)
handle_mem = ep.Tensor(device_uint8_buffer)

handle = group.init_handle(
    ep.Layout.EXPERT_MAJOR,
    num_topk=-1,
    handle_mem=handle_mem,
)
handle.update(topk_idx, layout_info=layout_info, stream=stream)

# After copying a prepared HT handle buffer, bind the snapshot locally.
state = ep.HandleState(
    num_tokens=num_tokens,
    num_topk=num_topk,
    topk_idx_datatype=NcclDataType.INT32,
)
restored = group.import_handle(
    ep.Layout.EXPERT_MAJOR,
    state,
    restored_handle_mem,
)
```

To bound the local routing rows, pass `max_num_tokens=n` to
`handle.update()` with a packed routing view of at most `n` rows. Pass the
same positive bound on every rank for the collective step. NCCL EP checks
locally that the view fits within the bound and the bound fits within the
group capacity. After completing the previous round,
write the next step's routing into the existing contiguous CUDA allocation.

```python
import nccl.ep as ep

# topk_storage has shape (128, top_k). Slicing reuses its device allocation.
routing_view = ep.Tensor(topk_storage[:12])
handle.update(routing_view, max_num_tokens=17, stream=stream)
```

Keep `topk_storage` alive through dispatch and combine, and pass 12-row views
for the local dispatch input and combine output. Omitting the keyword,
passing `None`, or passing `0` uses the group capacity as the bound.
The routing shape determines the local count. LL ranks may bind different
local counts.

For LL rank-major, provide packed `[num_ranks, 17, hidden]` token views for
dispatch output and combine input in this example. For a contiguous receive
allocation, take the prefix of its flattened rows and reshape it to establish
the new pitch.

```python
recv_view = ep.Tensor(recv_storage.view(-1, hidden)[:num_ranks * 17].view(num_ranks, 17, hidden))
```

Rank-major routing and scale outputs use the same slot pitch. LL expert-major
token views use `[local_experts, num_ranks * 17, hidden]`.

Combine-side MXFP8 is selected with
`CombineConfig(quantization_recipe=CombineQuantizationRecipe.MXFP8)`. It is an
HT expert-major, single-LSA-team path; input tokens are BF16 and
`CombineInputs.scales` must be `None` because NCCL EP generates E8M0 scales
internally.

## NCCL EP readiness signals

HT expert-major pull-push dispatch and combine take optional readiness flags
through `ep.Signal`, mirroring `ncclEpSignal_t`:

```python
# dispatch_flags / combine_flags: ep.Tensor over GPU int32 memory reset to -1.
outputs = ep.DispatchOutputs(
    tokens=recv_tokens,
    topk_weights=recv_weights,
    dispatch_signal=ep.Signal(tile_rows=128, tile_cols=ep.SIGNAL_TILE_FULL, signal=dispatch_flags),
)
inputs = ep.CombineInputs(
    tokens=expert_out,
    combine_signal=ep.Signal(tile_rows=ep.SIGNAL_TILE_FULL, tile_cols=2048, signal=combine_flags),
)
```

A dispatch tile spans `tile_rows` rows and a combine tile `tile_cols` hidden
elements; the other dimension stays `ep.SIGNAL_TILE_FULL` (0, the whole
output). The dispatch sets `flag[i] = i` once tile `i` is complete; the combine
pushes chunk `i` once its producer sets `flag[i] = i`. The `Signal` is read at call
time; its flag memory stays valid until the op and its consumer complete on
the stream. See "Dispatch tile completion" and
"Combine readiness signaling" in the NCCL EP API reference for the contract.

## NCCL EP active-mask fault tolerance

Create an LL group with `GroupConfig(enable_mask=True)` to enable rank masking.
The public group methods expose the mask and the separate host timeout flag:

```python
import numpy as np

# mask_status is a preallocated ep.Tensor over contiguous GPU int32[num_ranks]
# memory on the group's device. Allocate it before CUDA graph capture.
group.mask_query(mask_status, stream=stream)

# Update takes CPU memory; keep it alive and unchanged until stream completion.
mask = np.ones(num_ranks, dtype=np.int32)
mask[-1] = 0  # 1 = active, 0 = masked
group.mask_update(mask, stream=stream)

error = group.get_async_error()  # 0 = no error, 1 = a rank timed out

# After at least one LL handle has been initialized, all surviving ranks
# call clean together to reset RDMA buffers and re-admit delayed ranks.
group.mask_clean(stream=stream)
stream.sync()
group.error_clear()  # Clean does not clear the timeout flag.
```

`mask_query` fills the supplied output without allocating or synchronizing and
supports CUDA graph capture. Keep the output buffer alive through completion of
all graph replays. Read it in stream order, or establish a dependency before
using it on another stream. Reading on the CPU requires a device-to-host copy
and synchronization. `mask_update` does not promise graph capture support.
Error polling and clearing operate on the host without GPU synchronization.
These methods are not supported for HT groups. Mask cleaning re-admits delayed
ranks within the same communicator; replacing a failed rank requires a new
communicator and EP group.

## Changing LL wait timeouts

An LL group supports `group.set_timeout_ns(ns)` and `group.get_timeout_ns()`
with or without rank masking. Use a larger budget for warmup or graph capture,
then restore the creation-time budget with `group.set_timeout_ns(0)`.
Creation resolves `NCCL_EP_TIMEOUT_MS` before `GroupConfig.timeout_ns`, then the
default; a positive setter value overrides that resolved budget.

Each launch copies the current budget into its kernel arguments. Existing work
and captured graphs keep their budget on replay, so set the desired timeout
**before capture**. The setter does not change an existing graph. Serialize
host operations on a group; no GPU synchronization is needed to update it.
HT groups reject these methods.

Budgets use the device clock rate recorded at group creation and are nominal
rather than wall-clock deadlines. Positive requests retain sub-millisecond
precision, round down to cycles, and clamp to `[1, UINT64_MAX // 2]` cycles.
The getter converts the effective budget back to nanoseconds, rounding up and
saturating at `UINT64_MAX`.

## Generated bindings

Everything under `nccl/_extensions/bindings/` is generated and checked in. Do
not edit it by hand. Public builds use these checked-in sources directly.
