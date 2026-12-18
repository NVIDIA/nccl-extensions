# LL device API example

Start with `dispatchCombineRoundTrip` in [device_api.cu](device_api.cu).
This cooperative CUDA kernel calls Dispatch and Recv, doubles the received
rows in place, then calls Return, Combine and ReleaseMetadata. The host
prepares a Universal STORE handle, queries the worker geometry and checks
the output on two Hopper-or-newer GPUs in one NVLink team.

Run from the repository root.

```sh
make -C nccl_ep device_api_example
NCCL_EP_LL_CFT=0 NCCL_EP_LL_HIER_DISPATCH=0 ./build/test/nccl_ep/device_api_example
```

When compiling an application against the installed CUDA header
`nccl_ep_device.cuh`, add both `include` and `include/nccl_ep` from the NCCL EP
installation to the compiler's include path, along with the NCCL headers.

Set the group timeout before preparing the device handle. Each prepared
handle keeps its wait budget across launches and CUDA Graph replays.

## Updating routes on graph replay

Prepare once for a fixed token count. Before each replay, write the new
expert IDs and weights to the original buffers. Order those writes before
Dispatch and wait for all Combine workers that read the buffers before
rewriting them. Overlapping waves that share these buffers use the same
routes and weights. Changing the buffer addresses or token count requires
a new prepared handle.

## Composing Universal STORE

The [shared setup header](device_api_round_trip.cuh) defines the
compile-time masks for buffered rank-major Universal STORE. It pins both
algorithms to GENERAL, both quantization modes to NONE, a single type for
each row and the routing weights, streaming off and no receive tiles. Use
this specialization for one wave on a single NVLink team, with contiguous
outputs, no attention-only ranks, rank masking off and zero copy off. Check
the shape and types against the prepared handle on the host. Keep the same
specialization across all ranks, roles and releases for the handle's lifetime.
Other configurations use the general calls. Define `NCCL_EP_DEVICE_API_DEBUG`
to retain the checked calls in a specialized build.

- Query each placement with `ncclEpQueryDevGeometry`. Verify cooperative
  residency with the final block size, shared memory and cluster dimensions.
  A waiting worker must be able to run alongside its producers.
- Finish Dispatch before Recv. Finish local Recv and publish the results to
  Return before whole-wave Return. Use stream ordering or an appropriate
  synchronization between the participating workers inside a fused kernel.
- Each logical wave uses one of two physical banks. Return clears the idle
  bank while sending from the active bank. `ncclEpDevReleaseStaging` has
  no outstanding network transfers to drain in this specialization.
- Call `ncclEpDevReleaseMetadata` once. If every Return worker enters Combine,
  a successful Combine worker may release after the channel handoff. Every
  reducer has already selected its bank. Otherwise wait for all Return and
  Combine workers. Finish all workers and release before starting the next
  wave, reusing any buffer or reading the combined output.
- Check each worker's status and poll `ncclEpGetAsyncError`. Recover the
  group after a communication failure before attempting reuse.

For receive readiness, enable tiling or partial Return. See
[Receive readiness and Return](../README.md#receive-readiness-and-return)
for the lifetime of views and the readiness rules for each layout.

## CuTe DSL

Start with `dispatch_combine_round_trip` in [device_api_cute.py](device_api_cute.py).
The same buffer lifetime and graph replay rules apply as in CUDA.

The optional `nccl.ep.cute` bindings link the device calls from
`nccl_ep_device.cuh` inside a CuTe kernel. Prepare with
`Handle.prepare_dev_handle(config, stream)`, use `DevHandle.info()` and
`resolve_warp_group()` for launch geometry, then pass
`nccl.ep.cute.DeviceHandle(prepared)` to a CuTe kernel. The by-value kernel
argument carries the descriptor. Keep the parent and its registered storage
valid, including across CUDA Graph replay.
Reuse a compiled launcher with handles of the same specialization, including
the receive output policy and row types. A CuTe module links one NCCL EP
traffic bundle and one control bundle.

To query readiness with `dev_try_recv` or `dev_wait_recv`, set
`streaming_return=DevReturnMode.ALLOW_PARTIAL` or enable receive tiling.
Both calls return `Status.INVALID_USAGE` on an untiled `WHOLE_WAVE_ONLY`
handle. A caller that queries readiness can still return the whole wave.
Read rows only after success. The view reports the row base, number of ready rows and wave
slot. With indexed output, its references and source table identify the
payload. Use `dev_return` for a whole wave, a source or expert group, a receive
tile, or a rank-major list of row indices, as allowed by the prepared mode.
Each device call returns a status. Finish local consumers and retire the
wave before reusing its storage.

The CuTe example uses CUTLASS DSL 4.8 and CUDA Python 13. Install the
`cute` and `bench` extras of the Python package to run it with MPI. Set
`NCCL_HOME` to the NCCL install and `CUDA_HOME` to the toolkit. Set
`NCCL_EP_HOME` when using an external EP install. The wheel can use its
packaged headers and library directly. CuTe uses a compatible prebuilt
bundle under `$NCCL_EP_HOME/cute_bundles` or builds one using LLVM 22.
`NCCL_EP_CUTE_BUNDLES` selects explicitly supplied bundles, and
`NCCL_EP_CUTE_CACHE_DIR` selects the cache directory. To prebuild a bundle,
see `python -m nccl.ep.cute.ir.build_cute_bundle --help`.

```sh
NCCL_EP_LL_CFT=0 NCCL_EP_LL_HIER_DISPATCH=0 \
    mpirun -np 2 python nccl_ep/examples/device_api_cute.py
```

Add `--benchmark` on two NVLink-connected GPUs for the DeepSeek-V3 shape
used by `ep_device_bench --device-api`. The CuTe benchmark measures CUDA Graph
replay after preparation and compilation and includes wave release.

For manual GPU qualification, run
`nccl_ep/tests/cute_device_api_qualification.py` with two MPI ranks and the
same environment. It verifies indexed receive payloads, Combine on a placed
warp, and reuse after two exchanges are in flight. On a GIN-enabled
two-node allocation, run one rank per node and pass `--require-gin`.
`--tiled` also exercises tile readiness and partial Return.
