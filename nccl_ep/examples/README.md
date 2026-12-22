# NCCL EP Device API examples

Both examples run Dispatch, Recv, Return and Combine in a single cooperative
kernel. Each GPU sends 32 BF16 tokens to an expert on the other GPU and
checks the results when they return.

Run the commands from the repository root with two Hopper or newer GPUs.
The commands below use one NVLink team. The CuTe example also supports
GPUs connected over a network.

## CUDA C++

[`dispatchCombineRoundTrip`](device_api.cu) doubles each token's 4096 values
in place between Recv and Return. The [setup code](device_api_round_trip.cuh)
prepares the handle.

[Build NCCL EP](../README.md#building) before running the example.

```sh
make -C nccl_ep device_api_example
./build/test/nccl_ep/device_api_example
```

Expected output is `CUDA C++ Device API round trip passed`.

## CuTe DSL

[`dispatch_combine_round_trip`](device_api_cute.py) uses 64 values per token
and two MPI ranks, one per GPU. CuTe uses the backend selected during handle
preparation.

The [Python wheel](../../python/README.md#install) includes the NCCL EP
library and headers. For an editable install using the default
[local build](../README.md#building), set `NCCL_HOME` and `CUDA_HOME`, then run

```sh
python -m pip install -e 'python/[cu13,cute,bench]'
export NCCL_EP_HOME="$PWD/build"
export LD_LIBRARY_PATH="$NCCL_EP_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

For either installation, follow the [CuTe compilation requirements](../docs/documentation/device_api_reference.md#cute-compilation).
The example also needs MPI and `mpi4py` (included in the `bench` extra).

```sh
mpirun -np 2 python nccl_ep/examples/device_api_cute.py
mpirun -np 2 python nccl_ep/examples/device_api_cute.py --partial-return
```

| Run | What the kernel does | Expected result |
|---|---|---|
| Default | Returns the received rows unchanged | Output equals input |
| `--partial-return` | Waits for each source's tile, doubles its valid rows and returns the tile | Output equals twice the input |

Both runs print `CuTe Device API round trip passed`. The partial Return
example uses one 32-token tile per source. See
[receive readiness and partial Return](../docs/documentation/device_api_reference.md#receive-readiness-and-partial-return).

For a network run, use one rank per node and add `--require-gin` to check
that the plan uses network peers.
