# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installed-wheel GPU checks. Launch with 4 or 8 MPI ranks, one rank/GPU."""
import argparse
import gc
import json
import os
import re
import weakref
import zlib
from pathlib import Path
import mpi4py
mpi4py.rc.thread_level = "single"
from mpi4py import MPI
import torch
import nccl.core as nccl
import nccl.m2n as m2n
from nccl._extensions.bindings import nccl_m2n as bindings
from nccl.core.typing import NcclInvalid

mpi = MPI.COMM_WORLD
rank, size = mpi.rank, mpi.size

def expect_error(fn):
    try:
        fn()
    except (m2n.NcclReshardError, NcclInvalid, ValueError):
        return
    raise AssertionError("expected an API error")

def pattern(name, shape, update, dtype):
    seed = zlib.crc32(name.encode())
    x = torch.arange(__import__('math').prod(shape), device="cuda", dtype=torch.int64)
    # Mix each global offset with all tensor/update salt bits before reducing
    # to exactly representable BF16 integers. A simple XOR/modulo pattern can
    # alias different expert names over an entire local shard.
    x = (x + seed + update * 7919) & 0xffffffff
    for _ in range(2):
        x = ((x ^ (x >> 16)) * 0x45d9f3b) & 0xffffffff
    return ((x ^ (x >> 16)) % 127 - 63).to(dtype).view(shape)

def region(global_tensor, dim, coordinate, count):
    return global_tensor.chunk(count, dim=dim)[coordinate].contiguous()

def descriptor(name, shape, source, side_rank, dim, count, dtype=torch.float32, raw=False):
    local_shape = list(shape)
    local_shape[dim] //= count
    data = torch.empty(local_shape, dtype=dtype, device="cuda")
    shards = [m2n.TensorShard(0, 1) for _ in shape]
    shards[dim] = m2n.TensorShard(side_rank % count, count)
    local = m2n.LocalTensor(data.data_ptr() if raw else data,
                           local_shape=local_shape, dtype=str(dtype))
    return local, data, shards

def exercise(conn, specs, updates=(1, 2), default_stream=False, raw=False):
    """specs: name/global-shape/source/side-rank/shard-dim/count/dtype."""
    entries = {}
    # Different registration orders must still match exact tensor names.
    for spec in sorted(specs, key=lambda x: x[0], reverse=bool(rank % 2)):
        name, shape, source, side_rank, dim, count, dtype = spec
        local, data, shards = descriptor(*spec, raw=raw)
        req = conn.reshard_init(m2n.ReshardTensorInputs(spec[0], local, shards), m2n.Role.SOURCE if source else m2n.Role.DESTINATION)
        entries[name] = (req, data, spec)
    conn.sync()
    streams = {name: None if default_stream else torch.cuda.Stream()
               for name in entries}
    for update in updates:
        for name, (req, data, spec) in entries.items():
            _, shape, source, side_rank, dim, count, dtype = spec
            if source:
                data.copy_(region(pattern(name, shape, update, dtype), dim, side_rank % count, count))
            else:
                data.fill_(99)
        torch.cuda.synchronize()
        mpi.Barrier()
        # Execution order is consistent across overlapping participant groups.
        for name in sorted(entries): entries[name][0].start(stream=streams[name])
        for name in sorted(entries): entries[name][0].wait()
        for name, (req, data, spec) in entries.items():
            _, shape, source, side_rank, dim, count, dtype = spec
            expected = region(pattern(name, shape, update, dtype), dim, side_rank % count, count)
            assert torch.equal(data, expected), (rank, name, update)
        mpi.Barrier()
    return entries

def destroy(entries):
    for request, data, spec in entries.values(): request.destroy()

def simple_specs(src_count=2, dst_count=2, name="tensor", shape=(32,16), dtype=torch.float32):
    source = rank < size // 2
    side_rank = rank if source else rank - size // 2
    return [(name, shape, source, side_rank, 0 if source else len(shape)-1,
             src_count if source else dst_count, dtype)]

def owning_pointer_copy(conn):
    """Execute a request after an owning copy of both descriptors and shards."""
    import ctypes as C
    from test_m2n import LocalABI, InputsABI
    spec = simple_specs(name="pointer-copy.weight")[0]
    local, data, shards = descriptor(*spec)
    prepared = m2n.ReshardTensorInputs(spec[0], local, shards)._as_binding()
    copied = bindings.ReshardTensorInputs.from_ptr(prepared.ptr)
    assert InputsABI.from_address(copied.ptr).tensor.contents.size == C.sizeof(LocalABI)
    # The owning copy must not depend on the source descriptor's metadata.
    del prepared, local, shards
    gc.collect()
    role = m2n.Role.SOURCE if spec[2] else m2n.Role.DESTINATION
    request = bindings.m2n_reshard_init(conn.ptr, copied.ptr, int(role))
    del copied
    gc.collect()
    conn.sync()
    name, shape, source, side_rank, dim, count, dtype = spec
    for update in (1, 2):
        expected = region(pattern(name, shape, update, dtype), dim, side_rank % count, count)
        data.copy_(expected if source else torch.full_like(data, 99))
        torch.cuda.synchronize()
        mpi.Barrier()
        bindings.m2n_reshard_start(request, 0)
        bindings.m2n_reshard_wait(request)
        assert torch.equal(data, expected), (rank, name, update)
        mpi.Barrier()
    bindings.m2n_reshard_destroy(request)
    if rank == 0: print("OWNING_POINTER_COPY_TRANSFER_PASS", flush=True)

def lifecycle(conn):
    spec = simple_specs()[0]
    local, data, shards = descriptor(*spec)
    # Rejected metadata must not queue a record or consume a sequence.
    # The valid Init below reuses the exact same name and generation.
    role = m2n.Role.SOURCE if spec[2] else m2n.Role.DESTINATION
    mutable = local._as_binding()
    bundle = bindings.ReshardTensorInputs()
    bundle.tensorName = spec[0]
    bundle.tensor = mutable
    # Native Init must reject a missing inputs.shard without queuing a record.
    try:
        bindings.m2n_reshard_init(conn.ptr, bundle.ptr, int(role))
    except m2n.NcclReshardError as error:
        assert "shards must be non-null" in str(error), str(error)
    else:
        raise AssertionError("native Init accepted missing input shards")
    bundle.shard = tuple((s.index, s.count) for s in shards)
    mutable.localShape = (1,) + local.local_shape
    assert len(bundle.shard) == len(local.local_shape)
    from test_m2n import LocalABI, InputsABI
    InputsABI.from_address(bundle.ptr).tensor.contents.magic ^= 1
    expect_error(lambda: bindings.m2n_reshard_init(conn.ptr, bundle.ptr, int(role)))
    InputsABI.from_address(bundle.ptr).tensor.contents.magic ^= 1
    InputsABI.from_address(bundle.ptr).magic ^= 1
    expect_error(lambda: bindings.m2n_reshard_init(conn.ptr, bundle.ptr, int(role)))
    del mutable, bundle
    reference = weakref.ref(data)
    request = conn.reshard_init(m2n.ReshardTensorInputs(spec[0], local, shards), m2n.Role.SOURCE if spec[2] else m2n.Role.DESTINATION)
    del local, data
    gc.collect()
    assert reference() is not None
    expect_error(lambda: request.start())
    expect_error(lambda: request.destroy())
    expect_error(lambda: conn.destroy())
    conn.sync()
    name, shape, source, side_rank, dim, count, dtype = spec
    reference().copy_(region(pattern(name, shape, 11, dtype), dim, side_rank % count, count) if source
                      else torch.full_like(reference(), 99))
    torch.cuda.synchronize()
    request.start()
    expect_error(lambda: request.start())
    expect_error(lambda: request.destroy())
    request.wait()
    expect_error(lambda: request.wait())
    assert torch.equal(reference(), region(pattern(name, shape, 11, dtype), dim, side_rank % count, count))
    request.destroy()
    gc.collect()
    assert reference() is None, "destroy must release the retained GPU buffer"
    expect_error(lambda: request.start())
    request.destroy()  # Python destroy is idempotent, like Handle.destroy.
    mpi.Barrier()

def generations(conn):
    old = exercise(conn, simple_specs(name="generation"))
    new = exercise(conn, simple_specs(dst_count=1, name="generation"))
    # Old prepared requests keep their original layout after the second Sync.
    for req, data, spec in old.values(): req.start()
    for req, data, spec in old.values(): req.wait()
    for req, data, spec in old.values():
        name, shape, source, side_rank, dim, count, dtype = spec
        assert torch.equal(data, region(pattern(name, shape, 2, dtype), dim, side_rank % count, count))
    destroy(old); destroy(new)
    # A collectively invalid generation must not prevent later valid use.
    source = rank < size // 2
    shape = (16,16) if source else (17,16)
    data = torch.empty(shape, device="cuda")
    bad = conn.reshard_init(m2n.ReshardTensorInputs("bad-global-shape", m2n.LocalTensor(data),
        [m2n.TensorShard(rank % 2,2), m2n.TensorShard(0,1)]),
        m2n.Role.SOURCE if source else m2n.Role.DESTINATION)
    expect_error(conn.sync)
    bad.destroy()
    recovered = exercise(conn, simple_specs(name="recovered"))
    destroy(recovered)

def subset(conn):
    specs = []
    if rank == 0:
        specs = [("subset", (32,16), True, 0, 0, 1, torch.float32)]
    elif rank >= size // 2:
        specs = [("subset", (32,16), False, rank-size//2, 1, 2, torch.float32)]
    entries = exercise(conn, specs)
    destroy(entries)
    conn.sync()  # Entirely empty generation is valid.

def qwen(conn, manifest, dst_pp):
    tensors = json.loads(Path(manifest).read_text())
    specs = []
    source = rank < 4
    for name, info in tensors.items():
        match = re.search(r"layers\.(\d+)\.", name)
        stage = int(match[1]) if match else (0 if "embed_tokens" in name else 1)
        if source and rank // 2 != stage: continue
        if not source and dst_pp == 2 and (rank-4)//2 != stage: continue
        shape = tuple(info["shape"])
        # Follow the model benchmark's TP placement rules: 1-D norms are
        # replicated, row-parallel projections shard columns, others shard rows.
        dim = len(shape)-1 if name.endswith(("o_proj.weight", "down_proj.weight")) else 0
        count = 1 if len(shape) == 1 else 2
        specs.append((name, shape, source, rank % 2, dim, count, torch.bfloat16))
    entries = exercise(conn, specs)
    destroy(entries)
    if rank == 0: print(f"QWEN_PP2_PASS names={len(tensors)} destination_pp={dst_pp}", flush=True)

def experts(conn):
    specs = []
    for expert in range(256):
        source = rank < 4
        if source and expert % 4 != rank: continue
        specs.append((f"model.layers.3.mlp.experts.{expert}.gate_proj.weight",
                      (32,16), source, 0 if source else (rank-4)%2,
                      0, 1 if source else 2, torch.bfloat16))
    entries = exercise(conn, specs)
    registrations = mpi.allreduce(len(entries), op=MPI.SUM)
    assert registrations == 1280
    destroy(entries)
    if rank == 0: print("EXPERTS_256_PASS registrations=1280 src_ep=4 dst_tp=2 dst_dp=2", flush=True)

def gc_ownership(handle, comm):
    connector = handle.get_connector_from_comm(comm)
    spec = simple_specs()[0]
    local, data, shards = descriptor(*spec)
    request = connector.reshard_init(m2n.ReshardTensorInputs(spec[0], local, shards), m2n.Role.SOURCE if spec[2] else m2n.Role.DESTINATION)
    connector_ref, request_ref, data_ref = weakref.ref(connector), weakref.ref(request), weakref.ref(data)
    del connector, request, local, data
    gc.collect()
    assert connector_ref() is not None and request_ref() is not None and data_ref() is not None
    # Recover the owners only for explicit collective cleanup.
    connector, request = connector_ref(), request_ref()
    connector.sync()
    request.destroy()
    gc.collect()
    assert data_ref() is None
    connector.destroy()
    del connector, request
    gc.collect()
    assert connector_ref() is None and request_ref() is None
    mpi.Barrier()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-manifest")
    parser.add_argument("--qwen-only", action="store_true")
    args = parser.parse_args()
    assert size in (4,8)
    local_rank = int(os.environ.get("SLURM_LOCALID", rank % 4))
    torch.cuda.set_device(local_rank)
    uid = nccl.get_unique_id(empty=rank != 0)
    mpi.Bcast([uid.as_ndarray, MPI.BYTE], root=0)
    comm = nccl.Communicator.init(nranks=size, rank=rank, unique_id=uid)
    handle = m2n.Handle.create()
    conn = handle.get_connector_from_comm(comm)
    if size == 4:
        owning_pointer_copy(conn)
        lifecycle(conn)
        generations(conn)
        subset(conn)
        for shape in ((64,), (32,16), (16,16,8)):
            for src_count, dst_count in ((2,2),(1,2),(2,1)):
                entries = exercise(conn, simple_specs(src_count,dst_count,shape=shape),
                                   default_stream=src_count == 1)
                destroy(entries)
        destroy(exercise(conn, simple_specs(), raw=True))
    else:
        assert args.qwen_manifest
        qwen(conn, args.qwen_manifest, dst_pp=1)
        qwen(conn, args.qwen_manifest, dst_pp=2)
        if not args.qwen_only: experts(conn)
    conn.destroy()
    if size == 4: gc_ownership(handle, comm)
    handle.destroy()
    comm.destroy()
    if rank == 0: print(f"PYTHON_REQUEST_MPI_PASS ranks={size}", flush=True)

if __name__ == "__main__":
    try: main()
    except BaseException:
        import traceback
        traceback.print_exc()
        mpi.Abort(1)
