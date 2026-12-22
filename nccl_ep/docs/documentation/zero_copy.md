# Zero-Copy

By default NCCL EP moves payloads through library-owned staging buffers: dispatch
writes tokens into an internal buffer that peers read, and combine does the
mirror. Zero-copy may remove that hop for certain algorithms as peers can read and
write the caller's own input/output buffers directly.

The enabler is an **NCCL window**. A tensor whose memory is registered as a window
is addressable by remote peers, so the library can point them at it instead of at
its own staging.

## Preparing a tensor for zero-copy

Register the buffer with `ncclCommWindowRegister`, then attach the resulting
handle to the `ncclEpTensor_t` descriptor via `win_hdl` / `win_offset` instead of
setting `data`. This example uses ordinary symmetric registration for non-CFT zero-copy.
For an LL CFT group's zero-copy token and forwarded-scale outputs, pass
`NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_CFT_COUNTED` to the same registration call.

```c
size_t dims[2] = { num_recv_slots, hidden };
void*  buf     = nullptr;
ncclMemAlloc(&buf, num_recv_slots * hidden * sizeof(nv_bfloat16));

ncclWindow_t win;
ncclCommWindowRegister(comm, buf, bytes, &win, NCCL_WIN_COLL_SYMMETRIC);

ncclEpTensor_t recv = NCCL_EP_TENSOR_INIT;
recv.ndim = 2;
recv.datatype = ncclBfloat16;
recv.sizes = dims;
recv.win_hdl = win;        // instead of recv.data
recv.win_offset = 0;       // byte offset into the window
```

Notes:

- Registration is **collective** — every rank in the communicator must register
  its corresponding buffer.
- Registered sizes may differ across ranks. NCCL reserves the largest local size
  in the shared virtual-address layout while preserving each rank's actual
  allocation size.
- `win_offset` lets several tensors share one registration; give each its byte
  offset within the window.
- Only *user-registered* windows count. The library's own internal window does not
  put a tensor on the zero-copy path.
- A descriptor with no window is an ordinary tensor and simply stages.

Rows and the window offset must satisfy the same 16-byte alignment rules as any
other EP tensor; see [Quantization](quantization.md) for the quantized cases.

## What is supported today

Direct access is used **wherever the path supports it, in any mode** — attaching
a window is enough. Support differs by algorithm.

### High Throughput

Both directions are supported:

| Call             | Tensor            |
|------------------|-------------------|
| `ncclEpDispatch` | `outputs->tokens` |
| `ncclEpCombine`  | `inputs->tokens`  |

Under `NCCL_EP_DISP_QUANT_FWD` the scale tensors participate in the same pairing.
Dispatch **inputs** may also be windowed; that is an independent per-tensor
choice, not something the group flag governs. Input zero-copy is not supported for
unordered (`NCCL_EP_HT_GIN_PROTOCOL=UNORDERED`) multi-node dispatch: the inputs are
always copied into library buffers.

Expert-major dispatch on the permute path — what you get under `AUTO`/`OFF` —
stages into the recv buffer even when the tensor is windowed, because the permute
kernel, not the peers, writes the caller's tensor. Setting `ON` selects a
different expert-major mode that does write peer buffers directly; see the
algorithm switch below.

### Low Latency

Zero-copy is **dispatch-only**. LL combine reads its input directly and uses
windows only to translate peer receive-buffer pointers, so it always stages.

LL dispatch takes the direct path only when all of these hold:

- **NVLink-only topology** — `lsa_team_size == nRanks`, i.e. no RDMA leg;
- **`NCCL_EP_LAYOUT_RANK_MAJOR`**;
- recipe is `NCCL_EP_DISP_QUANT_NONE`, `NCCL_EP_DISP_QUANT_FWD`, or
  `NCCL_EP_DISP_QUANT_DS_FP8E3M4`.

Then `outputs->tokens` is written directly when windowed. Under `QUANT_FWD`
and fused `DS_FP8E3M4`, `outputs->scales` is independently written directly
when windowed — either, both, or neither. DSFP8 accepts BF16 input and generates
FP8 tokens and FP32 inverse scales inside dispatch. Universal, LSA SIMT, and
LSA TMA dispatch all support this fused zero-copy path.

`NCCL_EP_LAYOUT_FLAT` in LL mode is staged only: the receiver places the rows,
so a dispatch with a windowed output returns `ncclInvalidUsage`, and so does
handle creation in a `zero_copy` `ON` group.

Set `NCCL_EP_LL_TMA_QUANT_WARPS` to `2` through `6` to tune LL TMA fused
DSFP8 performance (default `2`). The setting is captured when the group is
created. TMA dispatch requires these quantization workers plus a control warp
and a cleanup warp. Invalid worker counts or insufficient CTA warps return
`ncclInvalidArgument`. The setting does not affect BF16, SIMT, or universal dispatch.

For AFD, the same window must be represented on every rank in the collective.
F-ranks register their full rank-major receive buffer. A-ranks, which receive no
dispatch payload, register a minimal placeholder allocation and attach that
window handle to `outputs->tokens`; asymmetric NCCL registration avoids a full
receive allocation on those ranks. Under `AUTO`, either all ranks attach their
corresponding handles or none do. Mixed attachment is unsupported, matching the
existing classic LL contract.

#### CFT dispatch

With CFT dispatch (`NCCL_EP_LL_CFT=1`) and `zero_copy` `ON`, the LSA-CFT
kernel puts the output rows through NCCL's own CFT endpoints. NCCL binds a
window into its counted endpoints when the window is registered, so NCCL EP
does no binding of its own and a dispatch can use any registered window. The
rules are:

- Register token and forwarded-scale output windows with `NCCL_WIN_CFT_COUNTED`
  on the group's communicator. Choose the flags for the group that will use
  the window, including when registering before group creation. LL CFT
  zero-copy dispatch rejects an uncounted output window with `ncclInvalidUsage`.
- Register windows in the same order on every rank. For each dispatch, all
  ranks must select the corresponding token window and the same byte offset
  within it. The same rule applies independently to the forwarded-scale output.
  A sender uses its local endpoint offset to address every peer.
- Ranks can switch windows or offsets together between dispatches. The first
  dispatch on a group can be captured directly in a CUDA graph.
- Under `QUANT_FWD`, `outputs->tokens` and `outputs->scales` must both be
  window-backed. They may be separate windows or two ranges of one window.
- Token and scale rows must each be a multiple of 16 bytes, and each output
  must start at a multiple of 16 bytes in its window.
- Keep each window registered and its backing memory valid until all ranks
  finish using it. A graph captures the selected offsets. Keep its original
  registrations and memory valid through completion of the last replay on
  every rank, including the intervals between replays. Capture a new graph
  to use different windows or offsets.

#### Reusing memory across operations

Peers write an LL zero-copy dispatch output window directly, and they do not
wait for the destination rank before doing so. A peer can start writing a
rank's window for the next dispatch as soon as it has finished its own previous
operation. The destination may still be before `ncclEpComplete()` of a staged
(`send_only`) combine, or running other work on its stream before its next
dispatch starts. Memory inside a zero-copy dispatch output window must
therefore hold nothing else between dispatches, such as a combine output or a
buffer that another kernel reads or writes. Keep dispatch output windows for
dispatch outputs only.

## The group-wide `zero_copy` flag

`ncclEpGroupConfig_t::zero_copy` allows users to inform the library that the
tensors on the direct paths — `ncclEpDispatch` outputs and `ncclEpCombine`
inputs — will have a NCCL window attached. Having zero-copy guaranteed allows
NCCL EP to optimize memory consumption by allocating only the required staging
buffer space.

| Value                    | Behavior                                                                                               |
|--------------------------|--------------------------------------------------------------------------------------------------------|
| `NCCL_EP_ZERO_COPY_AUTO` | Opportunistic: windows are used where supported, missing windows stage.                                |
| `NCCL_EP_ZERO_COPY_OFF`  | Identical to `AUTO`.                                                                                   |
| `NCCL_EP_ZERO_COPY_ON`   | Windows become required. A missing window is an error, not a fallback. Token staging is not allocated. |

Under `ON`:

- **HT** rejects a plain `ncclEpDispatch` `outputs->tokens` or `ncclEpCombine`
  `inputs->tokens` with `ncclInvalidArgument`.
- **LL** requires at least one eligible payload window on dispatch and fails with
  `ncclInvalidArgument` naming the unmet condition otherwise.

### `ON` changes the expert-major algorithm

A token routed to *k* of this rank's local experts needs *k* copies in the
expert-major output. **Who makes those copies, and when**, is the expert-major
recipe, and it is auto-selected from `zero_copy` and the topology:

| `zero_copy` | LSA teams | Expert-major recipe                                                                         |
|-------------|-----------|---------------------------------------------------------------------------------------------|
| not `ON`    | any       | Tokens are staged deduplicated; a permute kernel then expands them into the caller's buffer |
| `ON`        | > 1       | The sender writes one copy per destination expert directly over NVLink                      |
| `ON`        | 1         | The receiver fans each token out to its local experts                                       |

So `ON` is a performance decision as well as a memory one: it selects a different
implementation with different staging and different behavior.

**`ON` and the permute recipe are mutually exclusive.** Setting `zero_copy = ON`
always selects one of the two duplicating recipes, and there is no way to require
windows while keeping the permute recipe. Expert-major uses permute only when
`zero_copy` is not `ON` *and* neither of the env overrides below is set.

The overrides work in one direction only: `NCCL_EP_HT_EM_NVLINK_DUP` and
`NCCL_EP_HT_EM_LOCAL_DUP` force the sender-side and receiver-side recipes
respectively, even under `AUTO`/`OFF` — but nothing forces the permute recipe
back on. So choosing `ON` for its window enforcement or its memory saving also
commits you to a different expert-major implementation; the two decisions cannot
be made separately.

> **Note:** the mapping from `zero_copy` to expert-major recipe, and the fact
> that the two are coupled, may change in future releases. Do not depend on a
> particular recipe being selected.

### Memory

`ON` elides both token staging regions in the intra-LSA buffer — the dispatch and
combine token regions are simply not allocated. There is no dedicated scale
region: `QUANT_FWD` scales are carved from each token slot's tail slack, so when
the token regions are elided the caller must window `outputs->scales` too. The
per-expert probability regions are still allocated.

## Debugging

`NCCL_EP_DEBUG=1` reports, per dispatch, whether zero-copy was selected and — when
it was not — which condition failed: the recipe, the requested mode, whether the
topology is NVLink-only, the layout, and which tensors carried windows. That is
the fastest way to find out why a group is still staging.
