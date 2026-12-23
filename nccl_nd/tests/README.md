# NCCL ND tests

`nd_test` and `nd_fault_test` run on one node with one process per GPU. No MPI
or job scheduler is needed.

## Requirements

- One node with two or more GPUs connected by NVLink; eight for the run below.
- CUDA Toolkit 12.5 or newer.
- NCCL from `third_party/nccl`, or an existing NCCL build with the device API.
  At run time, NCCL must be at least the version ND was built against.

## Build

From the repository root:

```sh
export CUDA_HOME=/usr/local/cuda NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"
git submodule update --init third_party/nccl
make -C third_party/nccl -j"$(nproc)" src.build
export NCCL_HOME=$PWD/third_party/nccl/build
export LD_LIBRARY_PATH=$PWD/build/lib:${NCCL_HOME}/lib:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}
make -C nccl_nd -j"$(nproc)" lib tests
```

`NVCC_GENCODE` above targets H100; set it for your GPU. To use an existing NCCL
build, skip the submodule and NCCL `make` lines and point `NCCL_HOME` at it.
The tests are built in `build/test/nccl_nd/`.

## Run

```sh
nccl_nd/tests/run_tests.sh 2 8
```

This runs both binaries at 2 and then 8 ranks; with no arguments it uses every
visible GPU. Under Slurm, run it as one task on one node:
`srun -N 1 -n 1 --cpu-bind=none nccl_nd/tests/run_tests.sh 2 8`.

For binaries built elsewhere, set `NCCL_ND_TEST` to the `nd_test` path and,
if `nd_fault_test` is not next to it, `NCCL_ND_FAULT_TEST`.

## Coverage

- `nd_test`: all-to-all output compared bitwise with a host reference, for
  FP16/BF16/FP32, 2-D and 4-D tensors, both axis directions, grouped Q/K/V,
  CUDA Graph replay, and rejected misuse.
- `nd_fault_test`: injected launch and copy failures, the documented recovery
  path, and the copy order for `NCCL_ND_COPY_ORDER=peer` and `tensor`.

## Pass criteria

Exit status 0. Each of the four runs (two binaries at 2 and 8 ranks) prints
`PASS <case>` lines and ends with `ALL PASSED: 0 failure(s) across N ranks`.
`NCCL ND WARN` lines in `nd_fault_test` output are expected. On a failure the
script prints every rank's log and exits 1.
