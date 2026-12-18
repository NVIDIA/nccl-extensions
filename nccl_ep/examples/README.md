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

With streaming enabled, `ncclEpDevTryRecv` can report a complete source
block in rank-major layout while other sources are still arriving. An
expert-major block becomes ready at the end of Recv. The query addresses
the oldest unretired wave. The view remains valid until metadata release,
including for indexed receive after staging release. With streaming off,
the query returns `ncclInvalidUsage`. Order consumers after Recv instead.
