# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU tests for nccl.nd; one process per GPU on one LSA team.

    torchrun --nproc-per-node <P> python/tests/nd_torchrun.py

Prints ``ND_PY_RESULT pass=N fail=N skip=N`` on rank 0 and exits nonzero on
any failure or when nothing passed. Every case runs the same calls on every
rank, so a rejected call is rejected everywhere and nothing waits for a peer.
"""
import gc
import os
import sys
import traceback
import weakref

import torch
import torch.distributed as dist

import nccl.core as nccl
import nccl.nd as nd
from nccl.core.typing import NcclInvalid

INVALID_ARGUMENT = 4
INVALID_USAGE = 5
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
ALIGN = 4096


class _DeviceArray:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = dict(version=3, shape=(nbytes,), typestr="|u1",
                                             data=(ptr, False), strides=None)


class SymmetricPool:
    """One ncclMemAlloc'd region registered as a symmetric window, carved by offset."""

    def __init__(self, comm, nbytes):
        self.buffer = nccl.mem_alloc(nbytes)
        self.bytes = torch.as_tensor(_DeviceArray(int(self.buffer.handle), nbytes), device="cuda")
        self.window = comm.register_window(self.bytes, nccl.WindowFlag.COLL_SYMMETRIC)
        self.next = 0

    def tensor(self, shape, dtype):
        """Return (torch view, nd input descriptor) for the next slot."""
        count = 1
        for dim in shape:
            count *= dim
        nbytes = count * torch.empty((), dtype=dtype).element_size()
        offset = self.next
        self.next = (offset + nbytes + ALIGN - 1) // ALIGN * ALIGN
        assert self.next <= self.bytes.numel(), "pool exhausted"
        view = self.bytes[offset:offset + nbytes].view(dtype).view(shape)
        return view, nd.Tensor.from_window(self.window, shape, dtype, offset=offset)

    def close(self):
        self.window.close()
        del self.bytes
        self.buffer.close()


def source(rank, shape, dtype, salt=0):
    count = 1
    for dim in shape:
        count *= dim
    values = (torch.arange(count, device="cuda", dtype=torch.int64) + 7919 * rank + 104729 * salt) % 251
    return values.to(dtype).view(shape)


def expected(world, rank, shape, dtype, scatter, gather, salt=0):
    parts = [source(s, shape, dtype, salt).chunk(world, dim=scatter)[rank] for s in range(world)]
    return torch.cat(parts, dim=gather)


def out_shape(world, shape, scatter, gather):
    shape = list(shape)
    shape[scatter] //= world
    shape[gather] *= world
    return tuple(shape)


class Skip(Exception):
    pass


class Ctx:
    def __init__(self):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.stream = torch.cuda.Stream()
        uid = nccl.get_unique_id(empty=self.rank != 0)
        box = [uid.as_bytes if self.rank == 0 else None]
        dist.broadcast_object_list(box, src=0)
        if self.rank != 0:
            uid = nccl.UniqueId.from_bytes(box[0])
        self.comm = nccl.Communicator.init(nranks=self.world, rank=self.rank, unique_id=uid)
        self.handle = nd.Handle(self.comm)
        self.pool = SymmetricPool(self.comm, 64 << 20)

    def shapes(self):
        P = self.world
        return {
            "2d": ((64 * P, 16 * P), ((1, 0), (0, 1))),
            "4d": ((2, 16 * P, 8 * P, 64), ((2, 1), (1, 2))),
        }

    def check_one(self, shape, dtype, scatter, gather, salt=0):
        src, inp = self.pool.tensor(shape, dtype)
        with torch.cuda.stream(self.stream):
            src.copy_(source(self.rank, shape, dtype, salt))
            out = torch.empty(out_shape(self.world, shape, scatter, gather), dtype=dtype, device="cuda")
        self.handle.all_to_all(inp, out, scatter, gather, stream=self.stream)
        self.stream.synchronize()
        ref = expected(self.world, self.rank, shape, dtype, scatter, gather, salt)
        # Agree before the next collective so one rank's mismatch cannot hang the others.
        ok = torch.tensor([int(torch.equal(out, ref))])
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        assert ok.item() == 1, f"{shape} {dtype} ({scatter},{gather}) mismatch on some rank"


def expect_nd_error(status, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except nd.NdError as exc:
        assert exc.status == status, f"expected status {status}, got {exc.status}"
        return
    raise AssertionError(f"expected NdError({status})")


def expect_raises(kind, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except kind:
        return
    raise AssertionError(f"expected {kind.__name__}")


# ---------------------------------------------------------------- cases


def case_version(c):
    assert nd.version() >= (0, 2, 0), nd.version()
    path = nd.api._nd.get_library_path()
    print(f"[rank {c.rank}] libnccl_nd: {path}", flush=True)
    if os.environ.get("ND_EXPECT_BUNDLED") == "1":
        assert path and "/nccl/nd/lib/cu" in path, f"not the bundled library: {path}"


def case_redistribute_all_layouts(c):
    for name, (shape, pairs) in c.shapes().items():
        for dtype in DTYPES:
            for scatter, gather in pairs:
                c.pool.next = 0
                c.check_one(shape, dtype, scatter, gather)


def case_round_trip(c):
    c.pool.next = 0
    shape = (64 * c.world, 16 * c.world)
    src, inp = c.pool.tensor(shape, torch.bfloat16)
    mid_shape = out_shape(c.world, shape, 1, 0)
    mid, mid_in = c.pool.tensor(mid_shape, torch.bfloat16)  # output registered for reuse as input
    back = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    with torch.cuda.stream(c.stream):
        src.copy_(source(c.rank, shape, torch.bfloat16))
    c.handle.all_to_all(inp, mid, 1, 0, stream=c.stream)
    c.handle.all_to_all(mid_in, back, 0, 1, stream=c.stream)
    c.stream.synchronize()
    assert torch.equal(back, source(c.rank, shape, torch.bfloat16))


def run_qkv(c, stream, salts=(1, 2, 3)):
    shape = (2, 16 * c.world, 8 * c.world, 64)
    ins, outs = [], []
    for salt in salts:
        src, inp = c.pool.tensor(shape, torch.bfloat16)
        with torch.cuda.stream(stream):
            src.copy_(source(c.rank, shape, torch.bfloat16, salt))
        ins.append(inp)
        outs.append(torch.empty(out_shape(c.world, shape, 2, 1), dtype=torch.bfloat16, device="cuda"))
    with nd.group():
        for inp, out in zip(ins, outs):
            c.handle.all_to_all(inp, out, 2, 1, stream=stream)
    return shape, outs


def case_grouped_qkv(c):
    c.pool.next = 0
    shape, outs = run_qkv(c, c.stream)
    c.stream.synchronize()
    for salt, out in zip((1, 2, 3), outs):
        assert torch.equal(out, expected(c.world, c.rank, shape, torch.bfloat16, 2, 1, salt))


def case_invalid_inputs(c):
    c.pool.next = 0
    P = c.world
    shape = (64 * P, 16 * P)
    _, inp = c.pool.tensor(shape, torch.float16)
    out = torch.empty(out_shape(P, shape, 1, 0), dtype=torch.float16, device="cuda")
    # Unsupported axis pair, same axis, out-of-range axis.
    expect_nd_error(INVALID_ARGUMENT, c.handle.all_to_all, inp, out, 0, 0, stream=c.stream)
    expect_nd_error(INVALID_ARGUMENT, c.handle.all_to_all, inp, out, 2, 0, stream=c.stream)
    # Output shape inconsistent with the redistribution.
    wrong = torch.empty(shape, dtype=torch.float16, device="cuda")
    expect_nd_error(INVALID_ARGUMENT, c.handle.all_to_all, inp, wrong, 1, 0, stream=c.stream)
    # dtype mismatch between input and output.
    other = torch.empty(out_shape(P, shape, 1, 0), dtype=torch.float32, device="cuda")
    expect_nd_error(INVALID_ARGUMENT, c.handle.all_to_all, inp, other, 1, 0, stream=c.stream)
    # Scatter extent not divisible by the world size.
    _, odd = c.pool.tensor((64 * P, 16 * P + 1), torch.float16)
    expect_nd_error(INVALID_ARGUMENT, c.handle.all_to_all, odd, out, 1, 0, stream=c.stream)
    # Legacy default stream is rejected by the library; None by the binding.
    expect_nd_error(INVALID_USAGE, c.handle.all_to_all, inp, out, 1, 0, stream=0)
    expect_raises(TypeError, c.handle.all_to_all, inp, out, 1, 0, stream=None)
    # Python-side role checks.
    expect_raises(TypeError, c.handle.all_to_all, nd.Tensor.from_buffer(out), out, 1, 0, stream=c.stream)
    expect_raises(TypeError, c.handle.all_to_all, inp, inp, 1, 0, stream=c.stream)
    # The handle still works after the rejections.
    c.check_one(shape, torch.float16, 1, 0)


def case_group_error_propagation(c):
    c.pool.next = 0
    P = c.world
    shape = (64 * P, 16 * P)
    _, inp = c.pool.tensor(shape, torch.float16)
    good = torch.empty(out_shape(P, shape, 1, 0), dtype=torch.float16, device="cuda")
    bad = torch.empty(shape, dtype=torch.float16, device="cuda")
    with torch.cuda.stream(c.stream):
        good.fill_(-1)
    nd.group_start()
    c.handle.all_to_all(inp, good, 1, 0, stream=c.stream)
    expect_nd_error(INVALID_ARGUMENT, c.handle.all_to_all, inp, bad, 1, 0, stream=c.stream)
    # Every later call returns the first error, valid or not.
    expect_nd_error(INVALID_ARGUMENT, c.handle.all_to_all, inp, good, 1, 0, stream=c.stream)
    expect_nd_error(INVALID_ARGUMENT, nd.group_end)
    c.stream.synchronize()
    assert bool((good == -1).all()), "a failed group enqueued work"
    # A second stream inside one group is rejected.
    other = torch.cuda.Stream()
    nd.group_start()
    c.handle.all_to_all(inp, good, 1, 0, stream=c.stream)
    expect_nd_error(INVALID_USAGE, c.handle.all_to_all, inp, good, 1, 0, stream=other)
    expect_nd_error(INVALID_USAGE, nd.group_end)
    # Create and destroy are unsupported inside a group.
    nd.group_start()
    expect_nd_error(INVALID_USAGE, nd.Handle, c.comm)
    expect_nd_error(INVALID_USAGE, nd.group_end)
    nd.group_start()
    expect_nd_error(INVALID_USAGE, c.handle.destroy)
    expect_nd_error(INVALID_USAGE, nd.group_end)
    assert c.handle.ptr != 0, "a rejected destroy released the handle"
    # Exception in a context-manager body: nothing enqueued.
    with torch.cuda.stream(c.stream):
        good.fill_(-1)
    try:
        with nd.group():
            c.handle.all_to_all(inp, good, 1, 0, stream=c.stream)
            raise KeyError("body")
    except KeyError:
        pass
    c.stream.synchronize()
    assert bool((good == -1).all()), "an aborted group enqueued work"
    c.check_one(shape, torch.float16, 1, 0)


def case_explicit_streams(c):
    # Producer, collective and consumer on one nondefault stream with no host sync between them.
    for stream in (torch.cuda.Stream(), torch.cuda.Stream(priority=-1)):
        c.pool.next = 0
        shape = (2, 16 * c.world, 8 * c.world, 64)
        src, inp = c.pool.tensor(shape, torch.float16)
        out = torch.empty(out_shape(c.world, shape, 1, 2), dtype=torch.float16, device="cuda")
        with torch.cuda.stream(stream):
            torch.cuda._sleep(20_000_000)  # the copy below must still precede the collective
            src.copy_(source(c.rank, shape, torch.float16, 5))
        c.handle.all_to_all(inp, out, 1, 2, stream=stream)
        with torch.cuda.stream(stream):
            result = out.float().sum()
        stream.synchronize()
        ref = expected(c.world, c.rank, shape, torch.float16, 1, 2, 5)
        assert torch.equal(out, ref) and result.item() == ref.float().sum().item()


def case_lifetime(c):
    second = nd.Handle(c.comm)  # several handles may share a communicator
    ref = weakref.ref(second)
    c.pool.next = 0
    shape = (64 * c.world, 16 * c.world)
    src, inp = c.pool.tensor(shape, torch.float32)
    out = torch.empty(out_shape(c.world, shape, 0, 1), dtype=torch.float32, device="cuda")
    with torch.cuda.stream(c.stream):
        src.copy_(source(c.rank, shape, torch.float32))
    second.all_to_all(inp, out, 0, 1, stream=c.stream)
    c.stream.synchronize()
    assert torch.equal(out, expected(c.world, c.rank, shape, torch.float32, 0, 1))
    second.destroy()
    second.destroy()  # idempotent
    assert second.ptr == 0
    expect_raises(NcclInvalid, second.all_to_all, inp, out, 0, 1, stream=c.stream)
    with nd.Handle(c.comm) as third:
        assert third.ptr != 0
    assert third.ptr == 0
    # Descriptors keep their window object alive; dropping them releases it.
    window_ref = weakref.ref(c.pool.window)
    t = nd.Tensor.from_window(c.pool.window, shape, torch.float32)
    del t, second, third
    gc.collect()
    assert ref() is None and window_ref() is not None


def case_cuda_graph(c):
    c.pool.next = 0
    shape = (2, 16 * c.world, 8 * c.world, 64)
    src, inp = c.pool.tensor(shape, torch.bfloat16)
    out = torch.empty(out_shape(c.world, shape, 2, 1), dtype=torch.bfloat16, device="cuda")
    g = torch.cuda.CUDAGraph()
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(g, stream=capture):
        c.handle.all_to_all(inp, out, 2, 1, stream=capture)
    dist.barrier()
    for salt in range(4):  # fresh input before each replay; output must follow
        with torch.cuda.stream(capture):
            src.copy_(source(c.rank, shape, torch.bfloat16, 10 + salt))
            g.replay()
        capture.synchronize()
        assert torch.equal(out, expected(c.world, c.rank, shape, torch.bfloat16, 2, 1, 10 + salt)), salt
    # Grouped calls captured together.
    c.pool.next = 0
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=capture):
        shape, outs = run_qkv(c, capture, salts=(21, 22, 23))
    dist.barrier()
    for _ in range(3):
        with torch.cuda.stream(capture):
            g2.replay()
        capture.synchronize()
        for salt, o in zip((21, 22, 23), outs):
            assert torch.equal(o, expected(c.world, c.rank, shape, torch.bfloat16, 2, 1, salt))
    del g, g2


CASES = [
    case_version,
    case_redistribute_all_layouts,
    case_round_trip,
    case_grouped_qkv,
    case_invalid_inputs,
    case_group_error_propagation,
    case_explicit_streams,
    case_lifetime,
    case_cuda_graph,
]


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    c = Ctx()
    if c.world < 2:
        raise SystemExit("nd_torchrun.py needs at least 2 ranks")
    only = set(filter(None, os.environ.get("ND_CASES", "").split(",")))
    counts = torch.zeros(3, dtype=torch.int64)  # pass, fail, skip
    for case in CASES:
        name = case.__name__.removeprefix("case_")
        if only and name not in only:
            continue
        status = 0
        try:
            case(c)
        except Skip as exc:
            status = 2
            print(f"[rank {c.rank}] SKIP {name}: {exc}", flush=True)
        except Exception:
            status = 1
            print(f"[rank {c.rank}] FAIL {name}\n{traceback.format_exc()}", flush=True)
        torch.cuda.synchronize()
        flags = torch.tensor([status == 1, status == 2], dtype=torch.int64)
        dist.all_reduce(flags)
        verdict = 1 if flags[0] else (2 if flags[1] else 0)
        counts[verdict] += 1
        if c.rank == 0:
            print(f"ND_CASE {name} {('PASS', 'FAIL', 'SKIP')[verdict]} ranks={c.world}", flush=True)
        if verdict == 1:
            break  # a failed collective case can leave peers out of step
    torch.cuda.synchronize()
    c.handle.destroy()
    c.pool.close()
    c.comm.destroy()
    if c.rank == 0:
        print(f"ND_PY_RESULT pass={counts[0]} fail={counts[1]} skip={counts[2]} ranks={c.world}", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if counts[1] or not counts[0] else 0)


if __name__ == "__main__":
    main()
