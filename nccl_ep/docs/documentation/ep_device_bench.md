# Compare Host and Device LL latency

[`ep_device_bench`](../../ep_device_bench.cu) runs both the Host and Device
paths on separate LL groups. It defaults to a matched two-launch comparison. Pass `--device-api`
to compare launch strategies. The original `ep_bench` runs independently.

The default workload uses the DeepSeek-V3 routed MoE shape (hidden size 7168, top-8,
256 routed experts) with 32 BF16 tokens per rank on two NVLink-connected MPI
ranks. Synthetic routing selects four distinct experts on each rank for
every token. Both paths use staged rank-major LL and return one identity
contribution per destination rank. Combine sums the two contributions.
The reported latency is the larger of the two ranks' mean round-trip times
on CUDA Graph replay. The launch comparison reports one cooperative launch, two
cooperative launches, and separate launches for each role. All three include
wave release. Handle setup and validation are outside the timed region.

Run from the repository root.

```sh
make -C nccl_ep MPI=1 MPI_HOME=/path/to/mpi ep_device_bench
export NCCL_EP_LL_CFT=0 NCCL_EP_LL_HIER_DISPATCH=0
# Compare with the host library's default kernel selection.
env -u NCCL_EP_DISPATCH_LSA -u NCCL_EP_COMBINE_LSA \
    mpirun -np 2 ./build/test/nccl_ep/ep_device_bench --device-api
# Compare with general STORE on both paths.
NCCL_EP_DISPATCH_LSA=universal NCCL_EP_COMBINE_LSA=universal \
    mpirun -np 2 ./build/test/nccl_ep/ep_device_bench --device-api
# Match the Host and Device cooperative launches, including cluster width.
NCCL_EP_DISPATCH_LSA=universal NCCL_EP_COMBINE_LSA=universal \
    mpirun -np 2 ./build/test/nccl_ep/ep_device_bench --device-api-matched
```

The matched comparison times the round trip without an intermediate event.
A second set of replays records the boundary between Dispatch/Recv and
Return/Combine, including metadata release in the second phase. Compare
totals directly. The phase measurements can come from different ranks and
need not add up to the total.

## Matching other LL kernels

`--device-api-matched` selects the Host algorithms to match the compiled
Device specialization. Rebuild `ep_device_bench` in a separate build directory for
each pair. For example, to compare SIMT Dispatch and Lamport Combine on two
NVLink ranks, run

```sh
NVCC_PREPEND_FLAGS="-DNCCL_EP_CUTE_LL_DISPATCH_ALGOS=NCCL_EP_DEV_BIT(NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT) \
-DNCCL_EP_DEV_COMBINE_ALGOS=NCCL_EP_DEV_BIT(NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT)" \
make -C nccl_ep BUILDDIR="$PWD/build-simt-lamport" MPI=1 MPI_HOME=/path/to/mpi ep_device_bench
mpirun -np 2 ./build-simt-lamport/test/nccl_ep/ep_device_bench --device-api-matched
```

The masks use the Dispatch and Combine enums in `nccl_ep_device.h`.
The following cases need additional setup.

- **One-sided and AUTO** use registered rows with SIMT or TMA Dispatch.
  AUTO uses capacity 64 and 32 active tokens per rank. Set
  `NCCL_EP_COMBINE_LSA_1SIDED_THRESH` to 0 for pull or 32 for push.
- **Direct CFT** needs CUDA 13.3 or later and counted output windows.
  Include both `CFT_LSA` and `CFT_LSA_COMPACT` in the Dispatch mask so
  each rank can select its sender. With Lamport Combine, set
  `NCCL_EP_BENCH_TOKENS_PER_RANK=16,32` and
  `NCCL_EP_LL_CFT_COUNTED_MAX_TOKENS=16` to exercise mixed senders.
  With ordered Lamport, finish reading the received rows before Return.
  Each source waits for its results in Combine before reusing its own rows.
  Join all workers and call `ncclEpDevReleaseMetadata` before the next Dispatch.
  Use checked calls if readers continue past Return.
  To check reuse on two CFT-capable GPUs, build `ll-device-api-direct-reuse`
  in `nccl_ep/tests` with the same build directory and GPU target as the library.
  Run `build/test/nccl_ep/ll_device_api_direct_reuse` with the library on
  `LD_LIBRARY_PATH`. The test exercises reuse across handles. Build with
  `NCCL_EP_DEVICE_API_DEBUG` to check readers that continue after Combine.
- **Hierarchical Dispatch** uses Universal Combine and requires two nodes,
  one rank per node, with FULL GIN. Query the CTA width and shared memory
  separately for Dispatch and Combine.
