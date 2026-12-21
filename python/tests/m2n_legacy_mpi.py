# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real legacy grouped submission/abort regression for the installed wheel."""
import os
import mpi4py
mpi4py.rc.thread_level = "single"
from mpi4py import MPI
import torch
import nccl.core as nccl
import nccl.m2n as m2n

mpi = MPI.COMM_WORLD

def main():
    rank = mpi.rank
    assert mpi.size == 4
    torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", rank)))
    uid = nccl.get_unique_id(empty=rank != 0)
    mpi.Bcast([uid.as_ndarray, MPI.BYTE], root=0)
    comm = nccl.Communicator.init(nranks=4, rank=rank, unique_id=uid)
    handle = m2n.Handle.create()
    src_mesh, dst_mesh = m2n.Mesh([1,2]), m2n.Mesh([1,2], start_rank=2)
    source = rank < 2
    data = [torch.empty((8,16) if source else (16,8), device="cuda") for _ in range(2)]
    stream = torch.cuda.Stream()
    try:
        m2n.group_end()
    except m2n.NcclReshardError as error:
        assert error.detail, "preserve native last-error detail"
    else: raise AssertionError("group_end without group_start must fail")
    for update in (1,2):
        global_tensors = [((torch.arange(256,device="cuda").view(16,16)*17 + i*53 + update*7)%127).float()
                          for i in range(2)]
        for i in range(2):
            data[i].copy_(global_tensors[i].chunk(2,dim=0)[rank] if source else torch.full_like(data[i],99))
        torch.cuda.synchronize()
        mpi.Barrier()
        with m2n.group():
            for buffer in data:
                src = m2n.DistTensor(buffer if source else None, local_shape=(8,16),dtype="float32",
                                    mesh=src_mesh,placements=[m2n.Replicate(),m2n.Shard(0)])
                dst = m2n.DistTensor(None if source else buffer, local_shape=(16,8),dtype="float32",
                                    mesh=dst_mesh,placements=[m2n.Replicate(),m2n.Shard(1)])
                handle.reshard(comm,src,dst,stream=stream)
        stream.synchronize()
        if not source:
            for i in range(2): assert torch.equal(data[i],global_tensors[i].chunk(2,dim=1)[rank-2])
        mpi.Barrier()
    if not source:
        for buffer in data: buffer.fill_(99)
    torch.cuda.synchronize()
    m2n.group_start()
    handle.reshard(comm,src,dst,stream=stream)
    m2n.group_abort()
    stream.synchronize()
    if not source:
        for buffer in data: assert torch.all(buffer == 99)
    mpi.Barrier()
    handle.destroy(); comm.destroy()
    if rank == 0: print("PYTHON_LEGACY_GROUP_PASS",flush=True)

if __name__ == "__main__":
    try: main()
    except BaseException:
        import traceback
        traceback.print_exc()
        mpi.Abort(1)
