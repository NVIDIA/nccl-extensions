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
