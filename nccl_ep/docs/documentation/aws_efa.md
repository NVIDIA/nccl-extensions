# AWS EFA

NCCL EP moves inter-node traffic through NCCL's GPU-Initiated Networking (GIN)
API. On AWS Elastic Fabric Adapter (EFA) the GIN backend is provided by the
[aws-ofi-nccl](https://github.com/aws/aws-ofi-nccl) plugin, and the
configuration validated with NCCL EP is NCCL's **GIN CPU proxy**
(`NCCL_GIN_TYPE=2`): the GPU queues each network operation in host memory and a
CPU thread inside NCCL posts it to the NIC through the plugin and libfabric's
`efa` provider. The `NCCL_GIN_TYPE=3` (GDAKI) setting recommended under
[Environment Setup](../../README.md#environment-setup) was not validated on
EFA; see [Limitations](#limitations).

This page lists what the proxy configuration needs, how to set it up, how to
confirm that NCCL EP traffic is on EFA, and the exact configuration the
validation ran.

**Validation status.** The guide was validated on nccl-extensions `901c4e65`, a
development commit after the NCCL EP 0.2.0 release (its `nccl_ep.h` reports
0.2.0). The tag `nccl-extensions-v0.2.0` ships NCCL EP 0.3.0, not the code that
was validated. NCCL EP v0.3 and v0.3.1 have not been re-validated on EFA, so
treat the commands and numbers below as a starting point on those versions.

## Requirements

Everything NCCL EP itself needs still applies ([Prerequisites](../../README.md#prerequisites),
[JIT Kernel Compilation](jit.md)). On EFA, in addition:

| Component | Version | Notes |
|-----------|---------|-------|
| aws-ofi-nccl | 1.21+ (validated: 1.21.1) | `libnccl-net-ofi.so` is both the NET and the GIN plugin. GIN support arrived in plugin release 1.21 ([GIN getting started at v1.21.1][ofi-gin]) |
| NCCL | 2.31.2+ | The GIN floor of aws-ofi-nccl. NCCL EP must be built against a NCCL the runtime accepts; see [NCCL EP compatibility with newer NCCL runtimes](../../README.md#nccl-ep-compatibility-with-newer-nccl-runtimes) |
| GDRCopy | 2.5+ | Both the runtime (`libgdrapi`) and the `gdrdrv` kernel module, in proxy mode too: aws-ofi-nccl's GIN initialization loads `libgdrapi.so` and opens a GDRCopy handle, and throws if either fails (`src/nccl_ofi_gdrcopy.cpp` lines 49-80 at [v1.21.1][ofi-gdr]) |
| EFA | kernel driver on the host, user space from the [EFA installer](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-start.html) | The installer provides libfabric, aws-ofi-nccl and Open MPI. In a container, install the user space only (`--skip-kmod`) |
| Instance type | `p5en.48xlarge` | Validated: 8 H200 GPUs and 16 EFA devices per node. Other types are discussed under [Limitations](#limitations) |

Containers need `/dev/gdrdrv` and the EFA devices exposed. With the NVIDIA
container toolkit, `NVIDIA_GDRCOPY=enabled` in the container environment exposes
`/dev/gdrdrv` (the NVIDIA Kubernetes device plugin installs that path with
`gdrcopyEnabled=true`); the AWS EFA Kubernetes device plugin exposes the EFA
devices as the `vpc.amazonaws.com/efa` resource. The validated workers also had
the `IPC_LOCK` capability and a memory-backed `/dev/shm`.

## Environment setup

Set the GIN type and name the plugin. The validated run set both explicitly. The
aws-ofi-nccl guide notes that NCCL 2.31 defaults to the proxy for EFA; setting
`NCCL_GIN_TYPE=2` pins that choice and makes it visible in the log as
`NCCL_GIN_TYPE set by environment to 2`.

```bash
export NCCL_GIN_TYPE=2                                               # GIN CPU proxy
export NCCL_NET_PLUGIN=/opt/amazon/ofi-nccl/lib/libnccl-net-ofi.so  # aws-ofi-nccl, NET + GIN
```

`/opt/amazon/ofi-nccl/lib` is where the EFA installer places the plugin; a
plugin built from source lives wherever it was installed.

Where each variable is defined (NCCL at v2.32.3-1 and aws-ofi-nccl at v1.21.1,
the versions validated):

| Variable | Defined in |
|----------|------------|
| `NCCL_NET_PLUGIN`, `NCCL_SOCKET_IFNAME`, `NCCL_DEBUG`, `NCCL_DEBUG_SUBSYS`, `NCCL_GIN_PLUGIN` | [NCCL 2.32.3 environment variables][nccl-env] |
| `NCCL_GIN_TYPE` | NCCL: `NCCL_PARAM(GinType, "GIN_TYPE", -1)` in [`src/transport/net_ib/gin.cc` line 46][nccl-gin-type], values in [`src/include/nccl_device/core.h` lines 75-78][nccl-gin-values] (proxy 2, GDAKI 3, GPI 4, EFA-GDA 5). The NCCL 2.31 proxy default for EFA is stated in the [aws-ofi-nccl GIN guide at v1.21.1][ofi-gin] |
| `FI_PROVIDER`, `FI_EFA_USE_DEVICE_RDMA` | libfabric / EFA settings, listed in the [aws-ofi-nccl EFA environment variable guide at v1.21.1][ofi-env] |

The validated run also set the following. They are part of the validated
configuration, not known requirements:

```bash
export NCCL_GIN_PLUGIN=/opt/amazon/ofi-nccl/lib/libnccl-net-ofi.so  # the same library
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=1
export NCCL_SOCKET_IFNAME=^lo,docker
```

The JIT variables from [JIT Kernel Compilation](jit.md) apply unchanged. The
validated container set `NCCL_EP_HOME` to its `BUILDDIR`, `NCCL_HOME` and
`CUDA_HOME` to the installed NCCL and CUDA, and `NCCL_EP_JIT_CACHE_DIR` to a
writable directory.

With an ssh-based `mpirun`, the ranks do not inherit the container image's
`ENV`; pass every variable with `-x`. To keep the EFA counters attributable to
NCCL EP, keep MPI's own traffic on TCP (`--mca pml ob1 --mca btl self,vader,tcp`).

## Checking the transport

Run with `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=INIT,ENV,NET`. Every rank
should log these lines (16 NICs on `p5en.48xlarge`):

```text
NCCL INFO NCCL_GIN_TYPE set by environment to 2.
NCCL INFO NET/OFI Selected provider is efa, fabric is efa-direct (found 16 nics)
NCCL INFO RMA/Plugin: Assigned plugin Libfabric to comm
NCCL INFO Using network Libfabric
NCCL INFO GIN Proxy will not be using GDRCopy
```

`GIN Proxy will not be using GDRCopy` was logged on every rank of the validated
run, which did not set `NCCL_GDRCOPY_ENABLE` (a NCCL setting, default 0; see the
[NCCL 2.32.3 environment variables][nccl-env]). GDRCopy is still needed
for the plugin's GIN initialization (see [Requirements](#requirements)). A rank that
logs `NET/Socket` is not on EFA.

The log shows which transport NCCL selected, not that bytes moved. For that,
read the EFA hardware counters before and after a run, on every node:

```bash
for f in /sys/class/infiniband/rdmap*/ports/1/hw_counters/rdma_write_bytes; do
  echo "$(hostname) $f $(cat "$f")"
done
```

The increase summed over a node's devices is the wire volume, and it is the ground
truth. `ep_bench`'s bandwidth columns are not a link measurement. Current `ep_bench`
prints `total_bw`, `nvl_bw` and `scale_out_bw` per direction (`ep_bench.cu`,
`printHtBandwidthLine`). Per [Reading ep_bench Results](benchmark_analysis.md), each
is an effective bus bandwidth: the bytes the selected routing requires to cross a
link, divided by elapsed time.

The run validated here used `ep_bench` at `901c4e65`, which printed `rdma_bw` and a
`rdma_send` count per remote destination rank, and in that run they were about 3.2x
the bytes the NICs carried, because a token crosses to the other node once and is
forwarded over NVLink there. Commit `62198b4` (PR #28) renamed `rdma_bw` to
`scale_out_bw`, and `scale_out_send` now counts per destination node, the local node
included unless `--ignore-local-traffic` is passed. For a comparison with the NIC
counters, use `scale_out_bw` with `--ignore-local-traffic`; with two nodes that
matches the "each token crosses once" model above, as a lower bound.
Containers do not always see `hw_counters`; if the read prints
`No such file or directory`, read the same files on the node.

## Running `ep_test` and `ep_bench`

The validation used NCCL EP's own programs, launched with Open MPI, one rank per
GPU on two nodes. `ep_test` runs the built-in dispatch and combine checks;
`ep_bench --validate` times a fixed shape and checks its output at the end. Both
exit non-zero on a wrong result.

```bash
MPIRUN="mpirun -np 16 -N 8 --bind-to none \
  --mca pml ob1 --mca btl self,vader,tcp \
  -x PATH -x LD_LIBRARY_PATH -x NCCL_EP_HOME -x NCCL_HOME -x CUDA_HOME \
  -x NCCL_GIN_TYPE -x NCCL_NET_PLUGIN -x NCCL_GIN_PLUGIN \
  -x FI_PROVIDER -x FI_EFA_USE_DEVICE_RDMA -x NCCL_SOCKET_IFNAME \
  -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS -x NCCL_EP_JIT_CACHE_DIR"

# Correctness: HIGH_THROUGHPUT algorithm, FLAT layout.
${MPIRUN} ep_test -a ht -L fl

# Timing with validation. 61 passes at 901c4e65: 10 warm-up, 50 timed, 1 validation.
${MPIRUN} ep_bench --algorithm ht --layout flat --tokens 4096 --hidden 7168 \
  --top-k 8 --experts 256 --validate
```

A passing `ep_test` prints, per rank, `HIGH_THROUGHPUT Dispatch flow passed
successfully`, `Combine verification PASSED!` and `[MPI Rank <n>] Success`. A
passing `ep_bench` ends with `Global validation: Dispatch=PASSED, Combine=PASSED`.

For the `ep_bench` shape above, with 256 experts split across two nodes and 8
experts chosen per token, nearly every token has at least one expert on the other
node, and NCCL EP sends each such token across once. A rank's 4096 tokens of 7168
BF16 values put about 58.5 MB on the wire per dispatch, and combine returns the
same amount, so the counters should rise by about 117 MB per rank per pass. This
estimate was derived for the HT data path at `901c4e65` and has not been
re-derived for v0.3.x.

## Validated configuration

The validation is a two-node run packaged as a container recipe, with a pass/fail
checker, in awslabs/awsome-distributed-ai:
[`micro-benchmarks/expert-parallelism/nccl-ep-benchmark`](https://github.com/awslabs/awsome-distributed-ai/tree/main/micro-benchmarks/expert-parallelism/nccl-ep-benchmark)
(merged as [awslabs/awsome-distributed-ai#1283](https://github.com/awslabs/awsome-distributed-ai/pull/1283)).
It builds from a public NGC base and public sources, and launches one Kubeflow
MPIJob whose exit status is the result.

| Component | Validated |
|-----------|-----------|
| nccl-extensions | `901c4e65` (development commit after the NCCL EP 0.2.0 release; `nccl_ep.h` reports 0.2.0), built with `MPI=1` for sm_90, sm_100 and sm_103 |
| NCCL | 2.32.3 (`libnccl2` / `libnccl-dev` `2.32.3-1+cuda13.4`, the build and the runtime NCCL) |
| CUDA | 13.0, base image `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04` |
| EFA installer | 1.50.0: libfabric 2.6.0amzn1.0, aws-ofi-nccl 1.21.1, Open MPI 4.1.7 |
| GDRCopy | v2.5.2 user space; `gdrdrv` from the host |
| Nodes | 2 x `p5en.48xlarge` (8 x H200, 16 EFA devices each), 16 ranks, Amazon EKS, Kubeflow MPI Operator 0.6.0 |

Results, in four launches of the same image. All results and numbers in this
section were measured at `901c4e65` (`nccl_ep.h` reports 0.2.0), with the
`ep_bench` defaults of that commit:

- `ep_test -a ht -L fl`: `Success` on 16 of 16 ranks in every launch.
- `ep_bench` (shape above): `Dispatch=PASSED, Combine=PASSED` in every launch.
- Transport: every rank logged the lines under [Checking the transport](#checking-the-transport);
  no rank used `NET/Socket`; no `NCCL WARN` lines.
- Counters: `rdma_write_bytes` rose on every rank over `ep_bench`,
  119.5 MB per rank per pass against the expected 117 MB.

On v0.3.x the `ep_bench` defaults differ from that commit, including these two:
fused metadata exchange is on by default where supported, and random HT routing
uses a receive-slot budget of `ceil(1.15 * top_k * max_tokens_per_rank)` (see the
`ep_bench` notes under [Flat pull/push](../../README.md#flat-pullpush)). NCCL EP
0.3.0 also changed other HT defaults, such as pull dispatch with push combine
within one LSA team, and the fused-metadata and pull/push defaults apply only
within the scopes stated there, which may not include a two-node EFA run. Results
on v0.3.x can therefore differ.

The timing `ep_bench` reported is descriptive, not a performance
characterization: CUDA-event averages across the 16 ranks from one launch, with
NCCL's default single proxy thread, were dispatch total 7790 us and combine total
2531 us. With `NCCL_GIN_PROXY_NTHREADS=2`, one launch gave dispatch 4621 us with
the same bytes on the wire; 4 threads gave the same as 2, and combine stayed at
2531-2599 us in all of them. Repeat on fresh nodes before comparing numbers.
`NCCL_GIN_PROXY_NTHREADS` is a NCCL setting (default 1), defined in NCCL's
`src/gin/gin_host.cc` at [v2.32.3-1][nccl-gin-host].

## Limitations

- **GIN proxy only.** `NCCL_GIN_TYPE=3` (GDAKI) was not validated on EFA.
  aws-ofi-nccl's GPU-initiated backend, EFA-GDA (`NCCL_GIN_TYPE=5`), does not
  support strong or VA signals, which NCCL EP's device communicator requires:
  with NCCL's symmetric GIN kernels left enabled (the default),
  `ncclEpCreateGroup` fails with
  `GIN strong signals are required, but the GIN plugin does not support them`.
  The `NCCL_SYM_GIN_KERNELS_ENABLE=0` setting from the aws-ofi-nccl guide
  (NCCL setting, see the [NCCL 2.32.3 environment variables][nccl-env]) was not
  run.
- **High-Throughput with the FLAT layout only.** Low-Latency mode and the other
  layouts were not exercised.
- **Two `p5en.48xlarge` nodes only.** More nodes and other instance types were
  not run. 32-NIC `p5.48xlarge` hits
  [NVIDIA/nccl#2160](https://github.com/NVIDIA/nccl/issues/2160) during topology
  detection with NCCL 2.32.3; it is fixed in NCCL 2.32.6, which was not tested
  here.
- **Library drift.** The validation ran `ep_test` and `ep_bench` as built at
  `901c4e65` (`nccl_ep.h` reports 0.2.0). Both have changed since: `ep_test.cu`
  by one line (an added include), `ep_bench.cu` substantially, and the library
  itself, which has v0.3 and v0.3.1 releases. NCCL EP v0.3 and v0.3.1 have not
  been re-validated on EFA, and the documented commands were checked only
  against the current `ep_test` and `ep_bench` option parsers.
- **Frameworks.** A framework process that uses NCCL EP must load the same
  `libnccl.so.2` that NCCL EP was built against. That is not covered here; a
  TensorRT-LLM example over the same transport, on an older NCCL EP, is proposed
  in [awslabs/awsome-distributed-ai#1240](https://github.com/awslabs/awsome-distributed-ai/pull/1240).

[nccl-env]: https://github.com/NVIDIA/nccl/blob/v2.32.3-1/docs/userguide/source/env.rst
[nccl-gin-host]: https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/gin/gin_host.cc
[nccl-gin-type]: https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/transport/net_ib/gin.cc#L46
[nccl-gin-values]: https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/include/nccl_device/core.h#L75-L78
[ofi-gin]: https://github.com/aws/aws-ofi-nccl/blob/v1.21.1/doc/gin-getting-started.md
[ofi-env]: https://github.com/aws/aws-ofi-nccl/blob/v1.21.1/doc/efa-env-var.md
[ofi-gdr]: https://github.com/aws/aws-ofi-nccl/blob/v1.21.1/src/nccl_ofi_gdrcopy.cpp#L49-L80
