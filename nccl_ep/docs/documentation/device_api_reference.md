# NCCL EP Device API reference

The NCCL EP Device API lets CUDA C++ and CuTe DSL kernels call the optimized
NCCL EP communication routines directly. A **wave** is one exchange of
tokens and results on a prepared handle.

```text
Dispatch → Recv → application computation → Return → Combine → ReleaseMetadata
```

This experimental release supports Low Latency (LL) kernels on fixed-membership
groups with rank-major or expert-major layouts. High Throughput (HT) support
is planned for a future release.

[Kernel support matrix](#kernel-support-matrix) · [Data types](#data-types) ·
[Worker placement](#place-workers) · [Buffer reuse](#waves-and-buffer-reuse) ·
[Examples](../../examples/README.md)

## Functions

Include `<nccl_ep_device.cuh>` in CUDA C++ or `<nccl_ep_device.h>` for
host declarations only. The Python examples use these imports.

```python
import cutlass.cute as cute
import nccl.ep as ep
import nccl.ep.cute as dev
```

| Host function | Python method | Purpose |
|---|---|---|
| [`ncclEpPrepareDevHandle`](#nccleppreparedevhandle) | [`parent.prepare_dev_handle`](#nccleppreparedevhandle) | Bind buffers and select kernels collectively. |
| [`ncclEpGetDevHandleInfo`](#ncclepgetdevhandleinfo) | [`prepared.info`](#ncclepgetdevhandleinfo) | Read the selected kernels, formats and launch requirements. |
| [`ncclEpQueryDevGeometry`](#ncclepquerydevgeometry) | [`prepared.resolve_warp_group`](#ncclepquerydevgeometry) | Validate a thread block or warp group for one operation. |

| CUDA C++ device function | CuTe DSL function | Purpose |
|---|---|---|
| [`ncclEpDevDispatch`](#ncclepdevdispatch) | [`dev.dev_dispatch`](#ncclepdevdispatch) | Send tokens to the ranks that own the selected experts. |
| [`ncclEpDevRecv`](#ncclepdevrecv) | [`dev.dev_recv`](#ncclepdevrecv) | Make incoming tokens and routing information available. |
| [`ncclEpDevTryRecv`](#ncclepdevtryrecv) | [`dev.dev_try_recv`](#ncclepdevtryrecv) | Check once whether a source, expert or tile is ready. |
| — | [`dev.dev_wait_recv`](#dev_wait_recv) | Wait for the same data up to the configured timeout. |
| [`ncclEpDevReturn`](#ncclepdevreturn) | [`dev.dev_return`](#ncclepdevreturn) | Return all or part of the computed results. |
| [`ncclEpDevCombine`](#ncclepdevcombine) | [`dev.dev_combine`](#ncclepdevcombine) | Reduce results in the original token order. |
| [`ncclEpDevReleaseStaging`](#ncclepdevreleasestaging) | [`dev.dev_release_staging`](#ncclepdevreleasestaging) | Allow earlier reuse of transfer sources. Optional. |
| [`ncclEpDevReleaseMetadata`](#ncclepdevreleasemetadata) | [`dev.dev_release_metadata`](#ncclepdevreleasemetadata) | Retire the oldest wave. Required. |
| [`ncclEpDevMakeExpertMask`](#ncclepdevmakeexpertmask) | [`dev.dev_make_expert_mask`](#ncclepdevmakeexpertmask) | Build an expert selection mask for Dispatch. |

## Kernel support matrix

Read `info.dispatch_algo` and `info.combine_algo` after
[preparation](#nccleppreparedevhandle). The two kernels must support the
**same layout, topology and options**. For example, rank-major SIMT Dispatch
can use one-sided Combine with direct receive. Expert-major SIMT Dispatch
can use two-sided Combine.

**Transport** describes how GPUs in the group communicate. **NVLink** and
**Network** each mean that all GPU pairs use that transport. **Mixed** means
GPUs use NVLink within a team and the network between teams.

**Both** means rank-major and expert-major. **Warp groups** lists the
operations that can use a subset of a CUDA thread block. Check each
placement with the [geometry query](#ncclepquerydevgeometry).

### Dispatch and Recv kernels

`ncclEpDevDispatchAlgo_t` uses the prefix `NCCL_EP_DEV_DISPATCH_ALGO_`.
Python uses `ep.DevDispatchAlgo`. Direct receive lets peers write tokens into the
application's receive window. Indexed receive gives the application references
to tokens in communication storage. These options are mutually exclusive.

| Kernel (`dispatch_algo`) | Layout | Transport | Indexed | Zero copy | Warp groups |
|---|---|---|---|---|---|
| Universal STORE (`GENERAL`) | Both | NVLink, Network, Mixed | Yes | Optional | Dispatch, Recv |
| SIMT STORE (`LSA_SIMT`) | Both | NVLink | Yes | Optional | Dispatch, Recv |
| TMA STORE (`LSA_TMA`) | Both | NVLink | Yes | Optional | Recv |
| General CFT (`GENERAL_CFT`) | Both | NVLink | Yes | No | Recv |
| LSA CFT (`CFT_LSA`) | Rank-major | NVLink | Yes | Optional | Recv |
| Compact CFT (`CFT_LSA_COMPACT`) | Rank-major | NVLink | No | Required | Recv |
| Hierarchical (`HIERARCHICAL`) | Rank-major | Network, Mixed | No | No | Neither |

- **Zero copy** (direct receive) requires rank-major contiguous output within one NVLink team.
  Set the group's `zero_copy` to `ON` to require it or `OFF` to disable it.
  CFT requires explicit `ON` for direct receive.
- **SIMT and TMA** require input rows in multiples of 512 bytes. TMA also
  needs shared memory for at least one stage.
- **Counted fabric transport (CFT)** requires one unmasked NVLink team,
  CFT-capable Blackwell or newer GPUs, CUDA 13.3+ and NCCL headers with
  `NCCL_WIN_CFT_COUNTED`. For direct receive, register `recv_out_window` with
  this flag. With forwarded scales, the window backing `recv_out_scales`
  also needs this flag.
- **General CFT** accepts BF16, FP16 or forwarded E4M3. Forwarded E4M3 requires
  `hidden` divisible by 512 and either `hidden/32` UINT8 or `hidden/128` FP32
  scales per token.
- **LSA CFT** accepts BF16, FP16 or forwarded data with input rows in
  multiples of 512 bytes. It supports up to 512 ranks and requires
  `max_dispatch_tokens_per_rank` below 1,048,576.
- **Compact CFT** also requires SM100, SM103 or SM107, top-k ≤ 16 and at
  most 65,535 experts (65,534 with Lamport headers), evenly distributed
  across ranks. Leave `dispatch_ctas` automatic or set it to at least 2.
  A [single block](#place-workers) can still execute the entire operation.
  Selection can differ by source rank and token count.
- **Hierarchical Dispatch** requires network connectivity between teams.
  On mixed systems, a GPU can receive a token over the network and forward
  it to other GPUs in its team over NVLink. Use unquantized BF16 Dispatch,
  contiguous receive, no receive tiling and whole-wave Return with general
  Combine. Disable rank masking and CFT.

### Return and Combine kernels

`ncclEpDevCombineAlgo_t` uses the prefix `NCCL_EP_DEV_COMBINE_ALGO_`.
Python uses `ep.DevCombineAlgo`. Push sends results to the token owner.
Pull lets the owner read results from the peer's Return window.

| Kernel (`combine_algo`) | Layout | Transport | Receive tiles | Partial Return | Waves in flight | Warp groups |
|---|---|---|---|---|---|---|
| Universal (`GENERAL`) | Both | NVLink, Network, Mixed | Yes | Yes | 1 or 2 | Return, Combine |
| Two-sided push (`LSA_2SIDED`) | Both | NVLink | No | No | 1 | Neither |
| One-sided pull (`LSA_1SIDED`) | Rank-major | NVLink | No | No | 1 | Neither |
| Adaptive push or pull (`LSA_AUTO`) | Rank-major | NVLink | No | No | 1 | Neither |
| Two-sided Lamport (`LSA_LAMPORT`) | Both | NVLink | Yes | Yes | 1 or 2 | Return, Combine |
| Counted CFT (`CFT_RM`) | Rank-major | NVLink | Yes | No | 1 or 2 | Neither |

- **Two-sided push, one-sided pull and adaptive** require unmasked ranks,
  unquantized Dispatch and Combine, and at most 512 ranks. With
  `zero_copy=ON`, all three require SIMT or TMA Dispatch. Pull and adaptive
  require `zero_copy=ON` and BF16 Return. Adaptive chooses push or pull per wave.
- **Two-sided Lamport** requires unquantized Combine. It can pair with
  compact CFT Dispatch. `NCCL_EP_LL_CFT_LAMPORT_HDR` separately controls
  compact Dispatch headers.
- All four LSA Combine kernels require the result vector to fit a whole
  number of send and reduction tiles. Preparation checks the vector width
  for the chosen data type. Use general Combine for other widths.
- **Counted CFT** requires CFT Dispatch, at most 512 ranks, unquantized BF16
  or FP16 Return and `hidden` divisible by 1024.
- With separate attention and expert ranks, use `GENERAL` for both kernels.
  Only general Combine supports NVFP4. All selections must fit the available
  threads, shared memory and [wave storage](#waves-and-buffer-reuse).

### Kernel selection

Leave selectors unset for automatic selection. To request a particular
kernel, set the same options on every rank **before group creation**.

| Option | Values and effect |
|---|---|
| `NCCL_EP_DISPATCH_LSA` | With CFT and hierarchical Dispatch disabled, `universal`, `simt` or `tma` selects the STORE kernel. |
| `NCCL_EP_LL_HIER_DISPATCH=1` | Request hierarchical Dispatch on a supported network topology. |
| `NCCL_EP_LL_CFT=1` | Require CFT. Use `NCCL_EP_LL_CFT_LSA=0` or `NCCL_EP_DISPATCH_LSA=universal` for general CFT. Otherwise eligible ranks use LSA CFT or compact CFT. |
| `NCCL_EP_COMBINE_LSA` | `universal`, `2sided`, `1sided`, `lamport` or `cft_counted`. Leave unset to allow adaptive selection on eligible handles. |

## Data types

| CUDA C++ | Python or CuTe DSL | Purpose |
|---|---|---|
| [`ncclEpDevHandle_t`](#nccleppreparedevhandle) | `ep.DevHandle`, [`dev.DeviceHandle`](#cute-compilation) | Prepared handle and its kernel argument |
| [`ncclEpDevHandleConfig_t`](#ncclepdevhandleconfig_t) | `ep.DevHandleConfig` | Buffers, formats and execution options |
| [`ncclEpDevHandleInfo_t`](#ncclepdevhandleinfo_t) | `ep.DevHandleInfo` | Resolved configuration |
| [`ncclEpDevWarpGroupConfig_t`](#ncclepdevwarpgroupconfig_t) | `ep.WarpGroupConfig` | Thread, barrier and shared memory requirements |
| [`ncclEpDevWorker_t`, `nccl_ep::warp_group`](#place-workers) | `worker`, `wg` | Work assignment and participating threads |
| [`ncclEpDevRecvView_t`](#ncclepdevrecvview_t) | `dev.RecvView` | Ready tokens and corresponding Return positions |
| [`ncclEpDevRecvRef_t`, `ncclEpDevRecvSource_t`](#indexed-receive) | `view.references`, `view.sources` | Indexed token addresses |

### `ncclEpDevHandleConfig_t`

Initialize the configuration and set the fields for your layout. Python
uses the same field names as keyword arguments to `ep.DevHandleConfig`.

```cpp
ncclEpDevHandleConfig_t config = NCCL_EP_DEV_HANDLE_CONFIG_INIT;
```

A **row** holds one token vector of `H = hidden` elements. `R` is the number
of ranks, `L` the number of local experts, `T` the group's
`max_dispatch_tokens_per_rank` and `K` the number of routes per token.
A **block of rows** groups tokens by source rank or local expert.

| Parent layout | Blocks × rows per block `[B, N]` | What the application writes to Return |
|---|---|---|
| Rank-major | `[R, T]` | One weighted sum of the local expert results for each token. Combine adds the sums across ranks. |
| Expert-major | `[L, R*T]` | One unweighted result per expert and token. Combine applies the routing weights. |

#### Registered windows

Register each window (`ncclWindow_t`) on the group's NCCL communicator. Set its
size field to the accessible byte count from the window base.
In Python a registered window object supplies its size by default. An integer
window handle requires an explicit byte count.

| Required window | Size in bytes | Shape for one wave | Access |
|---|---|---|---|
| `dispatch_in_window` | `dispatch_in_window_bytes` | `[T, H]` | Dispatch reads the active tokens. |
| `recv_out_window` | `recv_out_window_bytes` | `[B, N, H]` or [indexed storage](#indexed-receive) | Recv provides incoming tokens. |
| `return_in_window` | `return_in_window_bytes` | `[B, N, H]` | Return reads computed results. For pull, peers read this window directly. |
| `combine_out_window` | `combine_out_window_bytes` | `[T, H]` | Combine writes one result per active token. |

Align token buffers and slot strides to 16 bytes. Size `max_token_bytes` for
the largest of the input, transmitted token including scales, and Return row.
For direct receive, all peers must use corresponding collective registrations
for data and window-backed scales. Keep receive data and scales disjoint
from each other and from Dispatch inputs, including for staged contiguous
LSA CFT. For pull, keep Return input and Combine output disjoint.

#### Routing tensors

The parent supplies `[num_tokens, K]` global expert IDs as INT32 or INT64.
Use `-1` for a dropped route and `[0, num_experts)` otherwise. CFT requires
IDs that fit in signed 32 bits on every Dispatch, including graph replays.
The caller is responsible for supplying valid IDs. An invalid ID can lead
to an out-of-bounds access on a peer.

Use `ncclEpTensor_t` descriptors or `ep.Tensor` objects. Leave unused
tensors null. Counts exclude padding.

| Field | Type and shape | Required for |
|---|---|---|
| `topk_weights` | FP32 or BF16 `[T, K]` | Both layouts. Only the first `num_tokens` rows are used. |
| `recv_topk_idx` | INT32 `[R, T, K]` | Rank-major. `recv_topk_idx_type` selects local or global expert IDs. |
| `recv_topk_weights` | Same type as `topk_weights`, `[R, T, K]` | Rank-major |
| `recv_expert_token_counts` | INT32 `[L]` | Expert-major |
| `recv_rank_token_counts` | INT32 `[R]` | Optional in either layout |

`recv_topk_idx_type` accepts `NCCL_EP_EXPERT_ID_AUTO` (default, currently
local), `NCCL_EP_EXPERT_ID_LOCAL` or `NCCL_EP_EXPERT_ID_GLOBAL`
(`ep.ExpertIdKind`). Leave it at `AUTO` for expert-major. With compact CFT
and `NCCL_EP_LL_CFT_STALE_FILL=0`, unused IDs may be stale. Read only
`valid_rows` from a ready view or the first `recv_rank_token_counts[source]`
rows after Recv.

#### Formats and scales

Set `hidden` to a positive multiple of 16. `dispatch_in_datatype` accepts BF16
(default), FP16, FP32, E4M3, E5M2 or packed `ncclFloat4x2` (two FP4 values
per element). `return_in_datatype` and `combine_out_datatype` must match
and accept BF16 (default), FP16 or FP32.

| Field | Recipe | Requirements |
|---|---|---|
| `dispatch_quant` | `NCCL_EP_DISP_QUANT_NONE` (default) | Preserve the input type. Omit scales. |
| | `NCCL_EP_DISP_QUANT_FWD` | Forward `dispatch_in_scales[T, S]`. Each row occupies a positive multiple of 16 bytes. |
| | `NCCL_EP_DISP_QUANT_DS_FP8E3M4` | BF16 input, `H` divisible by 512, no input scales. Produces E4M3 and `S = H/128` FP32 scales. Only this recipe accepts `dispatch_round_scale=1` (default 0). |
| `combine_quant` | `NCCL_EP_COMB_QUANT_NONE` (default) | Omit Return scales. |
| | `NCCL_EP_COMB_QUANT_NVFP4` | BF16 Return, `H` divisible by 64 and FP4 toolkit support. Optional FP32 `return_in_scales[B, N, 1]` supplies per-row multipliers. Otherwise EP derives them. |

Supply `recv_out_scales[B, N, S]` for contiguous scaled receive in the
forwarded or generated type. Align Dispatch and receive scale buffers to
16 bytes. Indexed receive stores scales with the token. Python uses
`ep.DispatchQuantizationRecipe` and `ep.CombineQuantizationRecipe`.
See [Quantization](quantization.md) for format details.

#### Execution options

| Field | Default | Accepted values |
|---|---|---|
| `threads_per_cta` | 0, automatic | Multiples of 32 through 1024, subject to kernel limits |
| `dispatch_ctas`, `recv_ctas`, `return_ctas`, `combine_ctas` | 0, automatic | Workers per operation, up to the GPU's SM count. Hierarchical Dispatch and Recv also allow the larger default grid if selected. |
| `recv_out_policy` | `NCCL_EP_DEV_RECV_OUT_CONTIGUOUS` | Contiguous tokens or `NCCL_EP_DEV_RECV_OUT_INDEXED` references (`ep.RecvOutPolicy`) |
| `recv_tile_tokens` | 0, disabled | Power of two from 32 to 1024 rows per [tile](#receive-readiness-and-partial-return) |
| `streaming_return` | `NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY` | Whole wave or `NCCL_EP_DEV_RETURN_ALLOW_PARTIAL` (`ep.DevReturnMode`) |
| `requested_waves_in_flight` | 1 | 0 or 1 for one wave, 2 for [two waves](#waves-and-buffer-reuse) |

### `ncclEpDevHandleInfo_t`

[`ncclEpGetDevHandleInfo`](#ncclepgetdevhandleinfo) returns the following
fields. Python exposes them on `ep.DevHandleInfo`.

| Fields | Meaning |
|---|---|
| `num_ranks`, `num_local_experts`, `max_tokens_per_rank`, `hidden`, `topk` | `R`, `L`, `T`, `H` and `K` from the [configuration](#ncclepdevhandleconfig_t) |
| `layout`, `num_tokens`, `routing_index_bytes` | Parent layout, active tokens and routing ID width in bytes at preparation |
| `dispatch_in_datatype`, `return_in_datatype`, `combine_out_datatype`, `output_element_bytes` | Buffer types and bytes per Combine output element |
| `dispatch_quant`, `combine_quant`, `dispatch_round_scale`, `scale_datatype`, `scales_per_token` | Selected recipes, rounding and receive scale format. Zero scales means none. |
| `threads_per_cta`, `dispatch_ctas`, `recv_ctas`, `return_ctas`, `combine_ctas`, `shared_memory_bytes` | Threads per block, workers per operation and dynamic shared memory per block for a kernel running all roles |
| `recv_out_policy`, `recv_tile_tokens`, `streaming_return`, `waves_in_flight` | Receive format, tile size, Return mode and maximum outstanding waves |
| `has_fabric_peers`, `rank_role`, `streaming` | Peers outside the NVLink team, [rank responsibilities](#place-workers) and partial Return transport (`OFF`, `NVLINK` or `NET`) |
| `dispatch_algo`, `combine_algo` | Selected [kernels](#kernel-support-matrix). `NONE` means no kernel was selected. |
| `dispatch_row_type`, `combine_row_type` | Row formats (`BF16`, `FP16`, `FP32`, `FP8` or `FP4`) |
| `dispatch_zero_copy`, `dispatch_one_word`, `dispatch_lamport_header`, `dispatch_records_dst` | Direct receive, single-word CFT token mask, compact Lamport header and recorded destinations for pull |
| `dispatch_dest_split` | Number of destination shares per token. When using explicit worker indices with compact CFT, include the final Dispatch worker even though it sends no tokens. |

### `ncclEpDevWarpGroupConfig_t`

Use `ep.WarpGroupConfig` in Python. A zero-initialized configuration asks
[`ncclEpQueryDevGeometry`](#ncclepquerydevgeometry) for the default full
thread block (CTA).

| Field | Direction | Meaning |
|---|---|---|
| `first_warp`, `num_warps` | In/out | Zero-based first participating warp and number of consecutive warps |
| `threads_per_cta` | In/out | Total threads in the enclosing block |
| `barrier_base` | In | 0 for a full block, otherwise the first named barrier ID, from 1 to 15 |
| `barrier_count` | In/out | Available consecutive IDs. Zero requests the minimum for a warp group. Use zero for a full block. |
| `shared_memory_bytes` | In/out | Available dynamic shared memory per block. Zero requests the required size, including the group's offset. |

### `ncclEpDevRecvView_t`

A successful [readiness query](#ncclepdevtryrecv) returns a view of the
oldest wave. Use only its first `valid_rows` entries. An empty block or
tile has zero valid rows. The view expires at metadata release.

| C++ field | CuTe `dev.RecvView` | Meaning |
|---|---|---|
| `wave_slot` | `wave_slot` | Which receive and Return buffers hold this wave |
| `row_base` | `row_base` | Index of the first logical row within that slot |
| `valid_rows` | `valid_rows` | Number of ready tokens in the requested range |
| `rows` | `references` | Address of the first token or indexed reference in this view |
| `sources` | `sources` | Address of the indexed source table, null for contiguous receive |
| — | `rows` | Contiguous, unquantized input tensor of shape `[valid_rows, hidden]` |
| — | `return_in`, `return_rows` | Return slot address and writable tensor for just this range |
| — | `hidden`, `recv_datatype`, `return_datatype` | Row width and element types. `recv_datatype` is `None` for indexed or quantized receive. |

CuTe tensor accessors support BF16, FP16 and FP32. For entry `i`, write
the result to row `row_base + i` of the C++ Return slot or to
`view.return_rows[i, ...]` in CuTe. The CuTe tensor already includes the offset.

#### Indexed receive

Align each indexed receive slot to `alignof(ncclEpDevRecvSource_t)`.
Recv writes `B*N` references followed immediately by `R` source entries.

| Type | Fields | Meaning |
|---|---|---|
| `ncclEpDevRecvRef_t` | `uint32_t source, slot` | Source rank and row number within that source |
| `ncclEpDevRecvSource_t` | `const void* base`, `uint64_t stride, offset` | Base address, byte stride between rows and byte offset of the first row |

For reference `ref`, let `s = sources[ref.source]`. The token starts at
`static_cast<const char*>(s.base) + s.offset + ref.slot * s.stride`.
Scales follow the `hidden` elements. In rank-major layout row `r*T + i`
has reference `{r, i}`. The Return layout stays the same as for contiguous
receive. Finish reading or copy the data before releasing metadata.

## Prepare a handle

The three host functions return `ncclResult_t`. The Python methods return
the requested object and raise an exception on failure.

### `ncclEpPrepareDevHandle()`

Collectively binds the parent's routing and the application's buffers to a
device handle and selects the kernels for subsequent exchanges.

**C/C++**

```cpp
ncclResult_t ncclEpPrepareDevHandle(
    const ncclEpDevHandle_t** device_handle,
    ncclEpHandle_t parent,
    const ncclEpDevHandleConfig_t* config,
    cudaStream_t stream);
```

**Python**

```python
prepared = parent.prepare_dev_handle(config, stream)
```

| Parameter | Direction | Description |
|---|---|---|
| `device_handle` | Out | Device pointer owned by the parent. Python returns an `ep.DevHandle` with device address `prepared.ptr`. |
| `parent` | In | [Parent handle](api_reference.md#handle-management) with routing and the active token count set |
| `config` | In | [Configuration](#ncclepdevhandleconfig_t) with registered windows and metadata tensors |
| `stream` | In | CUDA stream for initialization. Order first use after setup on this stream. |

**Return values**

| Result | Meaning |
|---|---|
| `ncclSuccess` | The handle is ready for use in stream order. |
| `ncclInvalidArgument` | Invalid handle, routing description, buffer, shape or configuration. |
| `ncclInvalidUsage` | Unsupported configuration, active capture, incompatible group use or insufficient workspace. |
| `ncclInProgress` | Group recovery is pending. |
| `ncclSystemError`, `ncclUnhandledCudaError` | System or CUDA failure. Follow [recovery guidance](#errors-and-recovery) before retrying. |

Other NCCL errors propagate. On failure the output pointer is null.

**Execution and lifetime**

- Call on every rank in the same order, outside graph capture. Serialize
  preparation with group changes, recovery and destruction. Set the group
  timeout before preparing the handle.
- Dedicate the group to Device execution. A prior Host Dispatch or Combine
  prevents preparation. Once ranks agree to initialize Device storage, the
  group remains dedicated even if initialization fails or the parent is destroyed.
- Size `rdma_buffer_size` for all live handles. An automatically sized
  workspace can grow only while no prepared handle is live.
- Pass the immutable device pointer or the address of a by-value copy.
  Copies share wave state. Keep windows, underlying storage, routing and
  tensors alive until parent destruction. Finish all users and retire all
  waves first. There is no separate device handle destroy call.

### `ncclEpGetDevHandleInfo()`

Reads the local handle's [resolved configuration](#ncclepdevhandleinfo_t)
without launching GPU work.

**C/C++**

```cpp
ncclResult_t ncclEpGetDevHandleInfo(
    ncclEpHandle_t parent,
    const ncclEpDevHandle_t* device_handle,
    ncclEpDevHandleInfo_t* info);
```

**Python**

```python
info = prepared.info()
```

| Parameter | Direction | Description |
|---|---|---|
| `parent` | In | Owner of the prepared handle |
| `device_handle` | In | Original device pointer returned by preparation |
| `info` | Out | Initialize with `NCCL_EP_DEV_HANDLE_INFO_INIT`. Python returns `ep.DevHandleInfo`. |

**Return values** — `ncclSuccess` on success. `ncclInvalidArgument` for
an invalid handle, parent mismatch or invalid output structure. The output
is unchanged on failure.

### `ncclEpQueryDevGeometry()`

Checks whether one operation can run with the requested [placement](#place-workers)
and returns its resource requirements. This is a local host query.

**C/C++**

```cpp
ncclResult_t ncclEpQueryDevGeometry(
    ncclEpHandle_t parent,
    const ncclEpDevHandle_t* device_handle,
    ncclEpDevOperation_t operation,
    ncclEpDevWarpGroupConfig_t* config);
```

**Python**

```python
block = prepared.resolve_warp_group(ep.Operation.DISPATCH)
```

| Parameter | Direction | Description |
|---|---|---|
| `parent`, `device_handle` | In | Owner and original prepared device pointer |
| `operation` | In | `NCCL_EP_DEV_DISPATCH`, `NCCL_EP_DEV_RECV`, `NCCL_EP_DEV_RETURN`, `NCCL_EP_DEV_COMBINE` or `NCCL_EP_DEV_RELEASE`. Python uses `ep.Operation`. Both releases use `RELEASE`. |
| `config` | In/out | [Geometry](#ncclepdevwarpgroupconfig_t) to resolve. Python returns a new `ep.WarpGroupConfig`. |

**Return values** — `ncclSuccess` fills in requested defaults and preserves
sufficient capacities. `ncclInvalidArgument` leaves the configuration
unchanged if the handle, operation, placement or capacity is invalid.

For a different full block width, set `threads_per_cta` and `num_warps` to
cover the block. Leave `first_warp`, `barrier_base` and `barrier_count` at
zero. Query each operation separately before using that width.

For a full block, use the returned resource requirements to size the launch
and pass `wg=None`. Only add explicit warp groups to `warp_groups`. For
example, to assign Recv to the first warp of a block with at least two
warps on a [supported kernel](#dispatch-and-recv-kernels), reserve barrier 1.

```python
placement = prepared.resolve_warp_group(
    ep.Operation.RECV,
    ep.WarpGroupConfig(first_warp=0, num_warps=1, barrier_base=1,
                       threads_per_cta=prepared.info().threads_per_cta),
)
h = dev.DeviceHandle(prepared, warp_groups=(placement,))
```

Only threads in that warp call `dev.dev_recv` with `wg=placement`.

### CuTe compilation

Install the [Python package](../../../python/README.md#install) with the
`cute` and `cu13` extras. Wrap the prepared handle and pass it to the CuTe
kernel. CuTe infers the shape, formats and kernel selection.

```python
h = dev.DeviceHandle(prepared)
```

Compile before CUDA Graph capture. To build the device calls on first use,
set `NCCL_HOME` to the NCCL installation and `CUDA_HOME` to the CUDA toolkit.
Make the LLVM 22 tools `clang-22`, `llvm-dis-22` and `llvm-as-22` available
on `PATH`. This also applies to wheel installations. To skip this build,
point `NCCL_EP_CUTE_BUNDLES` at a compatible prebuilt bundle.

<details>
<summary>Advanced DeviceHandle options and raw launch arguments</summary>

For a raw launch argument, `value` points to a host copy of the descriptor
of `h.handle_bytes` bytes. Inside a kernel it can be a device address.

| Option | Meaning |
|---|---|
| `variants` | Supported `dev.DevVariant` values, including the prepared selection |
| `warp_groups` | Placements used by `wg`, for example `warp_groups=(placement,)` for a resolved warp group |
| `recv_out_policies`, `recv_outputs` | Receive policies (`contiguous`, `indexed`) and enabled outputs (`mask_out`, `tiles`). Use `"none"` if neither output is needed. |
| `routing_weights` | Weight type, `"fp32"` or `"bf16"`. Specify it for raw descriptors. |
| `hidden`, `topk`, `routing_bits` | Shape and routing width (32 or 64 bits). Required for a raw descriptor. |
| `nvlink_only` | Defaults to `False` for a raw descriptor. Set to `True` only if all peers belong to one NVLink team. |
| `recv_datatype`, `return_datatype` | Element types for view accessors |

`dev.DevVariant` specifies `layout`, `dispatch_algo`, `combine_algo`,
`dispatch_row_type` and `combine_row_type`. Optional fields select
`dispatch_quant`, `combine_quant`, `rank_role`, `streaming` and the four
Dispatch flags in [handle info](#ncclepdevhandleinfo_t). Use `ep.Layout`,
`ep.DevRowType`, `ep.DevRankRole` and `ep.DevStreaming` for the corresponding
fields. Reuse a compiled launcher only with a matching specialization.

</details>

## Device operations

Each call returns `ncclResult_t` in C++ or a `cutlass.Int32` [status](#device-status-codes)
in CuTe. Readiness queries also return a view. The CUDA declarations below
show full-block overloads first.

| Common argument | Meaning |
|---|---|
| `handle` / `h` | Prepared device pointer in CUDA C++ or `dev.DeviceHandle` in CuTe |
| `Hidden`, `TopK` | Match `info.hidden` and `info.topk`. `TopK` must be in `[1, 31]`. |
| `Index` | `int32_t` or `int64_t` matching the routing IDs |
| `NvlinkOnly` | `true` only when every peer belongs to the NVLink team. Use `false` to allow network peers. |
| `worker` | Which share of the operation to execute |
| `Group` / `wg` | Which threads execute that share |

### Place workers

One **worker** is one share of an operation. Assign it to a full block or
a group of warps. Each participating thread must call with the same arguments.
All threads in that worker receive the same status.

**Omit `worker` to run the entire operation on one block or warp group.**
An explicit index, including zero, runs only that worker's share.

To split work among blocks, use indices relative to the operation.
For example, if blocks 32–63 run Recv, subtract 32 from the block index
so that the Recv workers are numbered 0–31.

| Assignment | CUDA C++ | CuTe DSL |
|---|---|---|
| One worker with role-local index `i` | `ncclEpDevWorker_t{i}` | `worker=i` |
| One group handles the entire operation | Omit `worker` | Omit `worker`, pass `None` or use `worker=dev.WHOLE_ROLE` |
| Use the block's x index | `ncclEpDevWorker_t{int(blockIdx.x)}` | `worker=cute.arch.block_idx()[0]` |
| Full thread block | Omit `Group` | `wg=None` |
| Consecutive warps | `nccl_ep::warp_group<First, Warps, Barrier>` | `wg=(first_warp, num_warps, barrier_base)` or a resolved `ep.WarpGroupConfig` |

**Upgrading CuTe kernels.** Earlier versions used the block's x index when
`worker` was omitted or `None` for Dispatch, Recv, whole-wave Return and
Combine. Pass `worker=cute.arch.block_idx()[0]` to preserve that mapping.
Otherwise each calling block repeats the entire operation. Source, expert
and tile Return already defaulted to the entire selection.

- Either execute the entire operation once or run every index from zero
  through the corresponding `*_ctas - 1` once. Workers of the same operation
  must use the same thread count within a wave.
- Query [geometry](#ncclepquerydevgeometry) for each placement. Give
  concurrent groups disjoint barrier IDs and shared memory, including
  application usage. Include each explicit CuTe warp group in `warp_groups`.
- Ensure that waiting workers allow their producers to run. Check residency
  for the final kernel. Grid synchronization requires a cooperative launch
  with all blocks participating.
- An `EP` rank runs all four operations. With separate attention and expert
  ranks, `ATTN` runs Dispatch and Combine, and `FFN` runs Recv and Return.
  Every rank releases the wave.

### `ncclEpDevDispatch()`

Opens a wave and sends the active tokens according to their routing IDs.

**CUDA C++**

```cpp
template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input,
    ncclEpDevWorker_t worker);
```

<details>
<summary>CUDA C++ warp group overloads</summary>

```cpp
template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevDispatch(
    const ncclEpDevHandle_t* handle, const uint64_t* mask, const void* input,
    ncclEpDevWorker_t worker);
```

</details>

**CuTe DSL**

```python
status = dev.dev_dispatch(h, mask, dispatch_in, worker=None, wg=None)
```

| Parameter | Direction | Description |
|---|---|---|
| `handle` / `h` | In | Prepared handle on a rank that owns input tokens |
| `mask` | In | Null selects all experts. Otherwise pass `ceil(num_experts / 64)` unsigned 64-bit words. Bit `e % 64` of word `e / 64` selects global expert `e`. General CFT requires null. |
| `input` / `dispatch_in` | In | First input row, or `nullptr` / `None` for `dispatch_in_window` |
| `worker`, `Group` / `wg` | In | [Dispatch worker and placement](#place-workers) |

**Return values** — `ncclSuccess` / `dev.Status.SUCCESS` when this worker
finishes sending. See [device errors](#device-status-codes) for failures.

Use the same mask for all workers and keep it unchanged until all finish.
[`ncclEpDevMakeExpertMask`](#ncclepdevmakeexpertmask) constructs this mask.
Dispatch completion alone does not make received tokens ready to read.

### `ncclEpDevRecv()`

Makes received tokens, routing metadata and counts available in the
[configured buffers](#ncclepdevhandleconfig_t).

**CUDA C++**

```cpp
template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out, ncclEpDevWorker_t worker);
```

<details>
<summary>CUDA C++ warp group overloads</summary>

```cpp
template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out);

template <int Hidden, int TopK, typename Index, bool NvlinkOnly, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevRecv(
    const ncclEpDevHandle_t* handle, uint64_t* mask_out, ncclEpDevWorker_t worker);
```

</details>

**CuTe DSL**

```python
status = dev.dev_recv(h, mask, worker=None, wg=None)
```

| Parameter | Direction | Description |
|---|---|---|
| `handle` / `h` | In | Prepared handle on a rank that owns experts |
| `mask_out` / `mask` | Out | Optional common array of `ceil(num_local_experts / 64)` unsigned 64-bit words. A set bit marks a local expert that received tokens. Pass `nullptr` / `None` to omit. |
| `worker`, `Group` / `wg` | In | [Recv worker and placement](#place-workers) |

**Return values** — `ncclSuccess` / `dev.Status.SUCCESS` when this worker
finishes its receive work. See [device errors](#device-status-codes) for failures.

Synchronize with all Recv workers before reading the full output or mask.
To read a subset earlier, use [TryRecv](#ncclepdevtryrecv) or
[WaitRecv](#dev_wait_recv). Both require Recv workers to make progress.

### `ncclEpDevReturn()`

Makes computed results available to the original token owners. Choose a
whole-wave submission or [partial Return](#receive-readiness-and-partial-return)
for each wave. Submit every valid result exactly once.

**CUDA C++**

```cpp
template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index,
    ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const int* row_indices, int count);
```

<details>
<summary>CUDA C++ warp group overloads</summary>

```cpp
template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const void* input, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index,
    ncclEpDevWorker_t worker);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReturn(
    const ncclEpDevHandle_t* handle, const int* row_indices, int count);
```

</details>

**CuTe DSL** — choose one form per submission.

```python
# Whole wave
status = dev.dev_return(h, return_in=None, worker=None, wg=None)

# One source rank or local expert
status = dev.dev_return(h, source_or_expert=b, worker=None, wg=None)

# One tile of that source or expert
status = dev.dev_return(h, source_or_expert=b, row_chunk_index=t, worker=None, wg=None)

# A list of rank-major rows
status = dev.dev_return(h, row_indices=indices, count=n, wg=None)
```

| Parameter | Direction | Description |
|---|---|---|
| `handle` / `h` | In | Prepared handle on an expert rank |
| `input` / `return_in` | In | Whole wave only. First result row or `nullptr` / `None` for the prepared slot. In C++, integer `0` selects source or expert zero. |
| `source_or_expert` | In | Zero-based source rank in rank-major or local expert in expert-major |
| `row_chunk_index` | In | Zero-based tile within that source or expert. Omit to return the entire block. |
| `row_indices`, `count` | In | Rank-major only. Device list of `count` distinct INT32 logical row indices in `[0, R*T)`. Use `0 ≤ count ≤ R*T` and a valid pointer for a nonempty list. |
| `worker`, `Group` / `wg` | In | [Return worker and placement](#place-workers). No worker argument for a list. |

**Return values**

| CUDA C++ | CuTe `dev.Status` | Meaning |
|---|---|---|
| `ncclSuccess` | `SUCCESS` | Results submitted successfully. |
| `ncclInvalidArgument` | `INVALID_ARGUMENT` | Invalid argument, such as a negative tile index or an out-of-range row count. |
| `ncclInvalidUsage` | `INVALID_USAGE` | Unsupported selection, such as partial Return on a whole-wave-only handle. |

CuTe raises `TypeError` during compilation for incompatible arguments,
such as `row_indices` without `count` or a tile without `source_or_expert`.
See [device errors](#device-status-codes) for communication failures.

**Execution semantics**

- Make application writes visible to the Return workers first. Follow the
  [layout's weighting rule](#ncclepdevhandleconfig_t). For pull or adaptive
  Combine use the registered Return window and keep its results available
  through peer reads.
- Partial calls read the prepared Return slot of the oldest wave. In CuTe,
  pass selectors by keyword and omit `return_in`. A source, expert or tile
  uses one group by default in both languages. To divide that selection
  among workers, pass every Return worker index once for that selection.
- A block or tile waits only for its own received rows and may overlap
  Recv. A list uses one group, waits for local Recv completion and skips
  padding. Keep the list valid through the call.

### `ncclEpDevCombine()`

Receives or fetches the returned results and reduces them to one vector
per original input token.

**CUDA C++**

```cpp
template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output);

template <int Hidden, int TopK, typename Index>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output, ncclEpDevWorker_t worker);
```

<details>
<summary>CUDA C++ warp group overloads</summary>

```cpp
template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output);

template <int Hidden, int TopK, typename Index, typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevCombine(
    const ncclEpDevHandle_t* handle, void* output, ncclEpDevWorker_t worker);
```

</details>

**CuTe DSL**

```python
status = dev.dev_combine(h, combine_out, worker=None, wg=None)
```

| Parameter | Direction | Description |
|---|---|---|
| `handle` / `h` | In | Prepared handle on a token owner |
| `output` / `combine_out` | Out | First output row, or `nullptr` / `None` for `combine_out_window` |
| `worker`, `Group` / `wg` | In | [Combine worker and placement](#place-workers) |

**Return values** — `ncclSuccess` / `dev.Status.SUCCESS` when this worker
has reduced its assigned tokens. See [device errors](#device-status-codes).

In expert-major layout Combine applies the original routing weights.
In rank-major layout it sums the already weighted results. For a simple
exchange, finish all Combine workers, call
[ReleaseMetadata](#ncclepdevreleasemetadata) and then consume the output.
See [ordering and buffer lifetime](#ordering-and-buffer-lifetime) for
specialized CUDA kernels.

## Receive readiness and partial Return

A **tile** is a consecutive range of `recv_tile_tokens` rows within a source
or expert block. Configure readiness queries and result submission separately.
Use the same settings on all ranks.

| `streaming_return` | `recv_tile_tokens` | Readiness queries | Return selections |
|---|---|---|---|
| `WHOLE_WAVE_ONLY` | 0 (default) | Disabled | Whole wave |
| `WHOLE_WAVE_ONLY` | Tile size | Block, tile | Whole wave |
| `ALLOW_PARTIAL` | 0 | Block | Whole wave, block, rank-major list |
| `ALLOW_PARTIAL` | Tile size | Block, tile | Whole wave, block, tile, rank-major list |

`ALLOW_PARTIAL` tracks completion per row even for a whole-wave Return.
Use [kernel support](#kernel-support-matrix) to check which options can be combined.

### `ncclEpDevTryRecv()`

Checks once whether the calling thread can read a block or tile of the
oldest unretired wave. The call never blocks.

**CUDA C++**

```cpp
static __device__ __forceinline__ ncclResult_t ncclEpDevTryRecv(
    const ncclEpDevHandle_t* handle, int source_or_expert, ncclEpDevRecvView_t* view);

static __device__ __forceinline__ ncclResult_t ncclEpDevTryRecv(
    const ncclEpDevHandle_t* handle, int source_or_expert, int row_chunk_index,
    ncclEpDevRecvView_t* view);
```

**CuTe DSL**

```python
status, view = dev.dev_try_recv(h, source_or_expert=b, row_chunk_index=None)
```

| Parameter | Direction | Description |
|---|---|---|
| `handle` / `h` | In | Prepared handle on a rank that owns experts |
| `source_or_expert` | In | Source rank in `[0, R)` for rank-major, local expert in `[0, L)` for expert-major |
| `row_chunk_index` | In | Tile index in `[0, ceil(N / recv_tile_tokens))`. Omit or pass `None` in CuTe to query the entire block. |
| `view` | Out | [Receive view](#ncclepdevrecvview_t). Read only on success. |

**Return values**

| CUDA C++ | CuTe `dev.Status` | Meaning |
|---|---|---|
| `ncclSuccess` | `SUCCESS` | Ready, including empty ranges with `valid_rows == 0`. |
| `ncclInProgress` | `IN_PROGRESS` | Pending. Retry or work on another range. |
| `ncclInvalidArgument` | `INVALID_ARGUMENT` | Invalid handle, view, rank role, source or expert, or a negative tile index. |
| `ncclInvalidUsage` | `INVALID_USAGE` | Readiness disabled, tiling disabled for a tile query, or tile beyond the block capacity. |
| `ncclRemoteError` | `REMOTE_ERROR` | Communication failed. |

**When data becomes ready**

| Layout | Entire block | Tile |
|---|---|---|
| Rank-major | All tokens from that source are available. | The tile's valid tokens are available, including a short final tile. |
| Expert-major | Local Recv has finished. | A full tile can become ready early. A short tile waits for local Recv completion. |

Success acquires the data for the **calling thread**. Synchronize with other
consumers before they read it. Issue the asynchronous proxy fence before
TMA loads. Coordinate the group before entering a collective device call.

### `dev_wait_recv()`

Waits for a block or tile by retrying [TryRecv](#ncclepdevtryrecv) up to
the prepared timeout. This helper is available in CuTe DSL only.

```python
status, view = dev.dev_wait_recv(h, source_or_expert=b, row_chunk_index=None)
```

**Parameters and return values** — uses the same handle, keyword arguments,
view and per-thread synchronization rules as TryRecv. `dev.Status.IN_PROGRESS`
means the wait expired. Use the view only on `dev.Status.SUCCESS`.
In CUDA C++, use a bounded loop around `ncclEpDevTryRecv` for the same behavior.

## Resource management

### `ncclEpDevReleaseStaging()`

Optionally releases transfer sources after Combine while keeping the wave
and its receive views live.

**CUDA C++**

```cpp
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseStaging(
    const ncclEpDevHandle_t* handle);
```

<details>
<summary>CUDA C++ warp group overload</summary>

```cpp
template <typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseStaging(
    const ncclEpDevHandle_t* handle);
```

</details>

**CuTe DSL**

```python
status = dev.dev_release_staging(h, wg=None)
```

| Parameter | Direction | Description |
|---|---|---|
| `handle` / `h` | In | Prepared handle for the oldest outstanding wave |
| `Group` / `wg` | In | One [participating group](#place-workers) after Combine |

**Return values** — `ncclSuccess` / `dev.Status.SUCCESS` allows reuse of
staging storage. With network peers, retry `ncclInProgress` / `dev.Status.IN_PROGRESS`
while waiting for peers to finish reading. Stop on [error](#device-status-codes).
Indexed receive views stay valid until metadata release.

### `ncclEpDevReleaseMetadata()`

Retires the oldest wave, invalidates its views and releases any remaining
staging storage. Call once per wave on every rank, including for a single wave.

**CUDA C++**

```cpp
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseMetadata(
    const ncclEpDevHandle_t* handle);
```

<details>
<summary>CUDA C++ warp group overload</summary>

```cpp
template <typename Group>
static __device__ __forceinline__ ncclResult_t ncclEpDevReleaseMetadata(
    const ncclEpDevHandle_t* handle);
```

</details>

**CuTe DSL**

```python
status = dev.dev_release_metadata(h, wg=None)
```

| Parameter | Direction | Description |
|---|---|---|
| `handle` / `h` | In | Prepared handle with a wave to retire |
| `Group` / `wg` | In | One [participating group](#place-workers) after local operations and all consumers of the wave's rows finish |

**Return values** — `ncclSuccess` / `dev.Status.SUCCESS` makes the slot
reusable. Retry `ncclInProgress` / `dev.Status.IN_PROGRESS` for the same
wave until local work and required peer acknowledgments finish. A peer
acknowledgment timeout is an [error](#errors-and-recovery).

## Expert selection

### `ncclEpDevMakeExpertMask()`

Builds a [Dispatch](#ncclepdevdispatch) mask from a list of global expert IDs.
Call with one full warp and synchronize before Dispatch reads the mask.
In CuTe, compiling this helper on its own requires a compatible cached or
prebuilt bundle. On a fresh installation, compile a kernel that uses a
device handle first.

**CUDA C++**

```cpp
__device__ __forceinline__ ncclResult_t ncclEpDevMakeExpertMask(
    int experts, int count, const int* expert_ids, uint64_t* mask);
```

**CuTe DSL**

```python
status = dev.dev_make_expert_mask(num_experts, expert_ids, mask)
```

| Parameter | Direction | Description |
|---|---|---|
| `experts` / `num_experts` | In | Total expert count in the group, from 1 through 65535 |
| `count` | In | Nonnegative list length. CuTe infers it from `expert_ids`. |
| `expert_ids` | In | Global IDs in `[0, experts)`. CuTe takes a one-dimensional, unit-stride `cutlass.Int32` tensor. |
| `mask` | Out | At least `ceil(experts / 64)` words. CuTe takes a one-dimensional, unit-stride `cutlass.Uint64` or `cutlass.Int64` tensor. |

**Return values** — `ncclSuccess` / `dev.Status.SUCCESS` replaces the mask.
An empty list selects no experts. Invalid counts or IDs return
`ncclInvalidArgument` / `dev.Status.INVALID_ARGUMENT` without changing the
mask. C++ also rejects a null mask or a null ID list with nonzero count.
The caller must provide accessible storage of the required size. CuTe
checks the mask capacity and can raise `TypeError` or `ValueError` for
invalid tensor arguments during compilation.

## Ordering and buffer lifetime

Order operations consistently across ranks and prepared handles on the same
group. Complete a communication operation before switching handles. Within
one handle, synchronize producers and consumers with stream ordering or
synchronization covering all participating threads.

For a simple whole-wave exchange, finish Dispatch before Recv and Recv
before Return. Make the computed results visible before Return and finish
Return before Combine. For overlapping work, follow the [readiness rules](#receive-readiness-and-partial-return).

A Dispatch input, whole-wave Return input or Combine output override must
point to this wave's first row with the prepared shape, type and 16-byte
alignment. All workers of the operation must agree. CuTe accepts device
addresses, pointers or tensors. Routing and scales stay bound. Keep inputs
live until consumed, asynchronous sources through staging release and
outputs through their last reader.

### Specialized CUDA kernels

If you use the [CUDA compile-time settings](../../device_api/api.cuh) that
select ordered calls, the application is responsible for synchronization.
Validate the selected algorithms, data types and geometry on the host.
Use one rank-major wave with contiguous receive, no quantization, tiling,
partial Return or rank masking. Use the same specialization across ranks,
operations and releases for the lifetime of the handle.

- Finish Dispatch before Recv and Recv before Return. For LSA Dispatch,
  each worker may start Recv after its own Dispatch finishes. For hierarchical
  Dispatch, this overlap also requires disjoint buffers. A Recv-only worker
  in a hierarchical exchange must wait for all Dispatch workers.
- Finish Return before Combine, or have each Return worker enter Combine
  after sending its results. With the latter schedule, one successful
  Combine worker may release metadata after the workers synchronize inside
  Combine. Lamport requires all Combine workers to finish before release.
- With direct CFT and Lamport, finish application reads of received tokens
  before Return. Return may use those tokens in place. Keep Combine output
  separate from receive storage. Before changing the source rank or buffer
  range assigned to any token stripe, finish all ranks' reads of that stripe.
- Finish all workers and metadata release before consuming the combined
  output, reusing storage or starting the next wave.

### Waves and buffer reuse

One wave may contain many experts and tiles. To overlap two exchanges,
set `requested_waves_in_flight=2` on every rank and check `info.waves_in_flight`.

- Split `recv_out_window` and `return_in_window` into two equal slots each.
  Each half must meet the one-wave size and alignment requirements. Keep
  one slot's receive data disjoint from the other slot's Return data.
- Add a leading dimension of 2 to `recv_expert_token_counts`,
  `recv_rank_token_counts`, `recv_topk_idx`, `recv_topk_weights`,
  `recv_out_scales` and `return_in_scales` when supplied.
- Finish every worker of an operation before starting that operation for
  the next wave. A second wave can finish Recv while the first still has
  readers. Queries, partial Return and retirement address the oldest wave.
- Retire waves in Dispatch order. Reuse a slot only after successful
  metadata release. Dispatch input and Combine output remain shared.
  Wait for prior users before overwriting them.

### CUDA Graph replay

Prepare and compile before capture. Include [metadata release](#ncclepdevreleasemetadata)
in the captured exchange. Keep the handle and buffers live through the final replay.

| Change | Required action |
|---|---|
| New token data with the same shape | Update the input after its last use and before Dispatch. |
| Different expert IDs or weights | Rewrite the original buffers in place after every prior reader, including the last Combine worker, and before any new Dispatch worker. Overlapping waves share these buffers. |
| New routing address, index type or active token count | Prepare another device handle and update the launch. `ncclEpUpdateHandle` cannot rebind an existing device handle. |

## Errors and recovery

### Device status codes

Check every worker's status. A successful kernel launch alone does not
establish that communication succeeded.

| CUDA C++ | CuTe `dev.Status` | Meaning |
|---|---|---|
| `ncclSuccess` | `SUCCESS` | The calling worker or thread succeeded. |
| `ncclInProgress` | `IN_PROGRESS` | A query or release is pending, or a CuTe readiness wait expired. |
| `ncclInvalidArgument` | `INVALID_ARGUMENT` | Invalid argument such as a worker index, pointer, shape or count. |
| `ncclInvalidUsage` | `INVALID_USAGE` | Incompatible operation, placement, resource budget or kernel selection. |
| `ncclRemoteError` | `REMOTE_ERROR` | Communication failure or transport timeout. |
| `ncclUnhandledCudaError` | Raw NCCL result code | Device failure. |

### Recovery

Poll `ncclEpGetAsyncError(group, &error)` or `group.get_async_error()` for
asynchronous failures. Serialize polling with preparation, recovery and
destruction. The output flag is separate from the call's return value.
Zero means no error reported, 1 a timeout or communication failure, and
2 a terminal copy-engine failure.

- **Recoverable error or masked rank.** Stop new submissions and finish
  local EP work on every original rank, including masked ranks. Poll while
  waiting. Keep buffers live and call `ncclEpMaskClean(group, stream)`
  collectively. Retry on `ncclInProgress`. Resume only after every rank
  succeeds. `ncclEpErrorClear` alone cannot reset device waves.
  The C API supports this recovery with masking disabled on groups with
  prepared handles. Python's `group.mask_clean(stream=...)` requires masking
  enabled. If you need in-place recovery from Python, enable masking when
  creating the group and select kernels that support it.
- **Terminal failure.** Coordinate all affected ranks through the application
  or runtime. A local error does not mean peers have stopped accessing
  buffers. Abort stalled device work. If preparation returns
  `ncclUnhandledCudaError`, coordinate a communicator abort. Restart with
  a new communicator and EP group.

See [Fault tolerance](api_reference.md#fault-tolerance) for the host recovery functions.
