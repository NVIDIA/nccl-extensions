# NCCL ND Python API

> **Experimental:** The ND APIs are experimental and subject to change.

The `nccl.nd` package provides Python access to the NCCL ND library, which
redistributes N-dimensional tensors across the ranks of a communicator. See the
[Python package overview](../../README.md) for installation and packaging, and
the [C README](../../../nccl_nd/README.md) for the native contract.

## All-to-all

`Handle.all_to_all` splits each rank's input along `scatter_dim` and
concatenates the pieces it receives along `gather_dim`. On rank `d`, the output
is `concat_s(split(x_s, P, scatter_dim)[d], gather_dim)`.

```python
import torch
import nccl.core as nccl
import nccl.nd as nd

handle = nd.Handle(comm)  # collective; comm is an NCCL4Py Communicator

# Inputs live in a symmetric window; outputs are plain device memory.
buf = nccl.mem_alloc(nbytes)
win = comm.register_window(torch.as_tensor(buf_view, device="cuda"),
                           nccl.WindowFlag.COLL_SYMMETRIC)
x = nd.Tensor.from_window(win, (S, H), torch.bfloat16)
y = torch.empty(S * P, H // P, dtype=torch.bfloat16, device="cuda")

handle.all_to_all(x, y, scatter_dim=1, gather_dim=0, stream=stream)
stream.synchronize()
handle.destroy()
```

Supported `(scatter_dim, gather_dim)` pairs are (1, 0) and (0, 1) for `[S, H]`,
and (2, 1) and (1, 2) for `[B, S, H, D]`. Tensors are dense row-major float16,
bfloat16 or float32 with extents divisible by `P`, and 16-byte aligned.
Every rank registers the input window with `COLL_SYMMETRIC` and uses the same
offset.

## Grouping ND calls

Use `nd.group()` to submit several calls together, for example Q, K and V.
If the body raises, the group is invalidated and nothing is enqueued on this
rank.

```python
with nd.group():
    for x, y in ((q_in, q_out), (k_in, k_out), (v_in, v_out)):
        handle.all_to_all(x, y, 2, 1, stream=stream)
```

All calls in a group use the same handle and stream, and every rank must issue
the same calls in the same order. ND groups are independent of NCCL groups.

## Streams and lifetime

- `stream` is required and must not be the default stream.
- Calls are asynchronous and may be captured into a CUDA graph. Keep the
  communicator, handle, window and output alive until the last call or graph
  replay that uses them completes.
- `Handle` creation is collective and runs outside graph capture and groups.
  `destroy()` is explicit; garbage collection never destroys a handle.

Library failures raise `nd.NdError` with `.status` set to the `ncclResult_t`.

## Native library loading

The loader uses `NCCL_ND_LIBRARY` when supplied. Otherwise it prefers the
bundled `nccl/nd/lib/cu12` or `lib/cu13` library that matches the installed
`cuda.bindings` major, and falls back to `NCCL_ND_HOME`. ND uses the NCCL
already loaded in the process, which must be 2.32.3 or newer.

## Tests

```bash
python -m unittest discover -s python/tests -p test_nd.py   # no GPU
torchrun --nproc-per-node 8 python/tests/nd_torchrun.py
```
