# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manual two-rank CuTe qualification of indexed receive, placed Combine and two live waves."""

import argparse
from contextlib import ExitStack
from dataclasses import replace

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver, runtime
from cutlass.base_dsl.common import DSLCudaRuntimeError
from mpi4py import MPI
from nccl._extensions.bindings.nccl_ep import NCCLEpError
import nccl.core as nccl
import nccl.ep as ep
import nccl.ep.cute as dev
import numpy as np


TOKENS = 32
HIDDEN = 64
THREADS = 128


@cute.jit
def tensor_at(dtype: cutlass.Constexpr, addr, size):
    return cute.make_tensor(cute.make_ptr(dtype, addr, cute.AddressSpace.gmem), cute.make_layout((size,)))


@cute.jit
def copy_indexed(view, peer, row):
    # ncclEpDevRecvRef_t is two uint32_t fields. The source entry is a pointer
    # and two uint64_t byte counts (stride and offset).
    refs = tensor_at(cutlass.Uint32, view.references, view.valid_rows * 2)
    source = refs[2 * row]
    slot = refs[2 * row + 1]
    valid = source == peer and slot == row
    if valid:
        sources = tensor_at(cutlass.Uint64, view.sources, 6)
        base = sources[3 * source]
        stride = sources[3 * source + 1]
        offset = sources[3 * source + 2]
        payload = cutlass.Int64(base + offset + cutlass.Uint64(slot) * stride)
        incoming = tensor_at(cutlass.BFloat16, payload, HIDDEN)
        output = view.return_rows
        for column in range(HIDDEN):
            output[row, column] = cutlass.BFloat16(cutlass.Float32(incoming[column]) * 2)
    return valid


@cute.kernel
def phase_kernel(handle: dev.DeviceHandle, status: cutlass.Int64, peer: cutlass.Int32,
                 slot: cutlass.Int32, phase: cutlass.Constexpr, placement: cutlass.Constexpr,
                 tiled: cutlass.Constexpr):
    lane = cute.arch.thread_idx()[0]
    result = cutlass.Int32(dev.Status.SUCCESS)
    if cutlass.const_expr(phase == "dispatch"):
        result = dev.dev_dispatch(handle, None, None)
    elif cutlass.const_expr(phase == "recv"):
        result = dev.dev_recv(handle, None, worker=None)
    elif cutlass.const_expr(phase == "copy"):
        if lane < TOKENS:
            if cutlass.const_expr(tiled):
                result, view = dev.dev_try_recv(handle, source_or_expert=peer, row_chunk_index=0)
            else:
                result, view = dev.dev_try_recv(handle, source_or_expert=peer)
            if result == dev.Status.SUCCESS:
                if view.row_base != peer * TOKENS or view.valid_rows != TOKENS or view.wave_slot != slot:
                    result = cutlass.Int32(dev.Status.INVALID_USAGE)
                elif not copy_indexed(view, peer, lane):
                    result = cutlass.Int32(dev.Status.INVALID_ARGUMENT)
    elif cutlass.const_expr(phase == "return"):
        if cutlass.const_expr(tiled):
            result = dev.dev_return(handle, source_or_expert=peer, row_chunk_index=0, worker=dev.WHOLE_ROLE)
        else:
            result = dev.dev_return(handle)
    elif cutlass.const_expr(phase == "combine"):
        if lane >= placement[0] * 32 and lane < (placement[0] + placement[1]) * 32:
            result = dev.dev_combine(handle, None, wg=placement)
    else:
        result = dev.dev_release_metadata(handle)
        attempts = cutlass.Int32(0)
        while result == dev.Status.IN_PROGRESS and attempts < 32768:
            result = dev.dev_release_metadata(handle)
            attempts += 1
    tensor_at(cutlass.Int32, status, THREADS)[lane] = result


@cute.jit
def launch_phase(handle: dev.DeviceHandle, status: cutlass.Int64, peer: cutlass.Int32,
                 slot: cutlass.Int32, smem: cutlass.Int32, stream: driver.CUstream,
                 phase: cutlass.Constexpr, placement: cutlass.Constexpr, tiled: cutlass.Constexpr):
    phase_kernel(handle, status, peer, slot, phase, placement, tiled).launch(
        grid=[1, 1, 1], block=[THREADS, 1, 1], smem=smem, stream=stream)


@cute.kernel
def make_mask(expert_id, words, mask, status):
    result = dev.dev_make_expert_mask(65, tensor_at(cutlass.Int32, expert_id, 1),
                                     tensor_at(cutlass.Uint64, mask, words))
    if cute.arch.thread_idx()[0] == 0:
        tensor_at(cutlass.Int32, status, 1)[0] = result


@cute.jit
def launch_mask(expert_id: cutlass.Int64, words: cutlass.Int32, mask: cutlass.Int64,
                status: cutlass.Int64, stream: driver.CUstream):
    make_mask(expert_id, words, mask, status).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)


def cuda(result):
    status, *values = result
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA call failed: {status}")
    return values[0] if values else None


def bf16_bits(rows):
    return (rows.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def run(world, require_gin, tiled):
    if world.size != 2:
        raise ValueError("Run this qualification with two MPI ranks")
    rank = world.rank
    peer = 1 - rank
    local = world.Split_type(MPI.COMM_TYPE_SHARED)
    gpu = 0 if cuda(runtime.cudaGetDeviceCount()) == 1 else local.rank
    local.Free()
    cuda(runtime.cudaSetDevice(gpu))
    uid_bytes = nccl.get_unique_id().as_bytes if rank == 0 else None
    uid = nccl.UniqueId.from_bytes(world.bcast(uid_bytes))
    token_bytes = TOKENS * HIDDEN * 2
    # Two source ranks, each with one reference per input row and a source entry per receive slot.
    recv_slot_bytes = 2 * TOKENS * 8 + 2 * 24
    return_slot_bytes = 2 * token_bytes
    input_rows = [4 * rank + 2 * wave + np.arange(TOKENS)[:, None] / 8 + np.arange(HIDDEN) % 8 / 32
                  for wave in range(4)]

    with ExitStack() as cleanup:
        comm = nccl.Communicator.init(2, rank, uid)
        cleanup.callback(comm.destroy)
        stream = cuda(runtime.cudaStreamCreateWithFlags(1))
        cleanup.callback(lambda: cuda(runtime.cudaStreamDestroy(stream)))

        def window(size):
            buffer = nccl.mem_alloc(size)
            cleanup.callback(nccl.mem_free, buffer)
            registration = comm.register_window(buffer, nccl.WindowFlag.COLL_SYMMETRIC)
            cleanup.callback(registration.close)
            return int(buffer.handle), registration

        def allocate(size):
            pointer = cuda(runtime.cudaMalloc(size))
            cleanup.callback(lambda: cuda(runtime.cudaFree(pointer)))
            return int(pointer)

        def upload(pointer, values):
            cuda(runtime.cudaMemcpy(pointer, values.ctypes.data, values.nbytes,
                                    runtime.cudaMemcpyKind.cudaMemcpyHostToDevice))

        input_ptr, input_window = window(token_bytes)
        _, recv_window = window(2 * recv_slot_bytes)
        _, return_window = window(2 * return_slot_bytes)
        output_ptr, output_window = window(token_bytes)
        shape = (TOKENS, 1)
        route_ptr = allocate(4 * TOKENS)
        weight_ptr = allocate(4 * TOKENS)
        upload(route_ptr, np.full(shape, peer, dtype=np.int32))
        upload(weight_ptr, np.ones(shape, dtype=np.float32))
        routing = ep.Tensor(route_ptr, dtype=nccl.NcclDataType.INT32, shape=shape)
        weights = ep.Tensor(weight_ptr, dtype=nccl.NcclDataType.FLOAT32, shape=shape)
        recv_shape = (2, 2, TOKENS, 1)
        recv_idx = ep.Tensor(allocate(16 * TOKENS), dtype=nccl.NcclDataType.INT32, shape=recv_shape)
        recv_weights = ep.Tensor(allocate(16 * TOKENS), dtype=nccl.NcclDataType.FLOAT32, shape=recv_shape)
        statuses = np.empty(THREADS, dtype=np.int32)
        status_ptr = allocate(statuses.nbytes)
        group = ep.Group.create(comm, ep.GroupConfig(
            algorithm=ep.Algorithm.LOW_LATENCY, num_experts=2, num_topk=1,
            max_dispatch_tokens_per_rank=TOKENS, max_token_bytes=HIDDEN * 2,
            zero_copy=ep.ZeroCopyMode.OFF,
        ))
        cleanup.callback(group.destroy)
        parent = group.create_handle(ep.Layout.RANK_MAJOR, routing, stream=int(stream))
        cleanup.callback(parent.destroy)
        config = ep.DevHandleConfig(
            dispatch_in_window=input_window, dispatch_in_window_bytes=token_bytes,
            recv_out_window=recv_window, recv_out_window_bytes=2 * recv_slot_bytes,
            return_in_window=return_window, return_in_window_bytes=2 * return_slot_bytes,
            combine_out_window=output_window, combine_out_window_bytes=token_bytes,
            hidden=HIDDEN, threads_per_cta=THREADS, topk_weights=weights,
            # Each phase launches one block. Omitting worker must cover both shares.
            dispatch_ctas=2, recv_ctas=2, return_ctas=2, combine_ctas=2,
            recv_topk_idx=recv_idx, recv_topk_weights=recv_weights,
            recv_out_policy=ep.RecvOutPolicy.INDEXED, requested_waves_in_flight=2,
            recv_tile_tokens=TOKENS if tiled else 0,
            # Both variants query readiness. The untiled case still returns the whole wave.
            streaming_return=ep.DevReturnMode.ALLOW_PARTIAL,
        )
        # A rank-local conversion error must reach the same preparation vote as its peer.
        invalid = replace(config, threads_per_cta=-1) if rank == 0 else config
        rejection = None
        try:
            parent.prepare_dev_handle(invalid, int(stream))
        except OverflowError:
            rejection = "overflow"
        except NCCLEpError as error:
            rejection = error.status
        rejections = world.allgather(rejection)
        if rejections != ["overflow", dev.Status.INVALID_ARGUMENT]:
            raise RuntimeError(f"Invalid Python preparation returned {rejections} across ranks")
        prepared = parent.prepare_dev_handle(config, int(stream))
        info = prepared.info()
        if info.waves_in_flight != 2 or info.recv_out_policy != ep.RecvOutPolicy.INDEXED:
            raise RuntimeError(f"Expected two indexed receive slots, got {info}")
        if bool(info.has_fabric_peers) != require_gin:
            raise RuntimeError(f"Expected {'GIN' if require_gin else 'NVLink'}, got {info}")
        geometry = prepared.resolve_warp_group(ep.Operation.COMBINE, ep.WarpGroupConfig(
            first_warp=1, num_warps=1, barrier_base=15, threads_per_cta=THREADS))
        placement = (geometry.first_warp, geometry.num_warps, geometry.barrier_base)
        handle = dev.DeviceHandle(prepared, warp_groups=(placement,), recv_outputs="tiles" if tiled else "none")
        operations = {"dispatch": ep.Operation.DISPATCH, "recv": ep.Operation.RECV,
                      "return": ep.Operation.RETURN, "combine": ep.Operation.COMBINE,
                      "release": ep.Operation.RELEASE}
        binaries = {}
        for phase in ("dispatch", "recv", "copy", "return", "combine", "release"):
            if phase == "combine":
                shared = geometry.shared_memory_bytes
            elif phase == "copy":
                shared = 0
            else:
                shared = prepared.resolve_warp_group(operations[phase]).shared_memory_bytes
            args = (handle, cutlass.Int64(status_ptr), cutlass.Int32(peer), cutlass.Int32(0),
                    cutlass.Int32(shared), driver.CUstream(int(stream)))
            binaries[phase] = cute.compile(launch_phase, *args, phase, placement, tiled), args
        copy_rows_to_return, args = binaries["copy"]
        different_specialization = dev.DeviceHandle(
            handle.value, hidden=info.hidden, topk=info.topk, routing_bits=handle.routing_bits,
            nvlink_only=handle.nvlink_only, recv_out_policies="contiguous",
            recv_datatype=info.dispatch_in_datatype, return_datatype=info.return_in_datatype)
        try:
            copy_rows_to_return(different_specialization, *args[1:])
        except DSLCudaRuntimeError as error:
            if error._error_code != driver.CUresult.CUDA_ERROR_INVALID_VALUE:
                raise
        else:
            raise RuntimeError(f"Rank {rank}: incompatible handle was accepted by the compiled launcher")

        mask_words = np.full(2, 0xAB, dtype=np.uint64)
        mask_ptr = allocate(mask_words.nbytes)
        upload(mask_ptr, mask_words)
        mask_args = (cutlass.Int64(route_ptr), cutlass.Int32(1), cutlass.Int64(mask_ptr),
                     cutlass.Int64(status_ptr), driver.CUstream(int(stream)))
        build_mask = cute.compile(launch_mask, *mask_args)
        for words, expected_status, expected_mask in (
                (1, dev.Status.INVALID_ARGUMENT, [0xAB, 0xAB]), (2, dev.Status.SUCCESS, [1 << peer, 0])):
            build_mask(mask_args[0], cutlass.Int32(words), *mask_args[2:])
            cuda(runtime.cudaStreamSynchronize(stream))
            cuda(runtime.cudaMemcpy(statuses.ctypes.data, status_ptr, statuses.itemsize,
                                    runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            cuda(runtime.cudaMemcpy(mask_words.ctypes.data, mask_ptr, mask_words.nbytes,
                                    runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            if statuses[0] != expected_status:
                raise RuntimeError(f"Rank {rank}: mask capacity {words} returned status {statuses[0]}")
            np.testing.assert_array_equal(mask_words, expected_mask, err_msg=f"rank {rank}, mask capacity {words}")
        world.Barrier()

        # Dispatch chooses the next bank on the GPU. Replay the same graph
        # across slot reuse and a change of the bound routing contents.
        dispatch, args = binaries["dispatch"]
        cuda(runtime.cudaStreamBeginCapture(stream, runtime.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal))
        status = dispatch(*args)
        graph = cuda(runtime.cudaStreamEndCapture(stream))
        cleanup.callback(lambda: cuda(runtime.cudaGraphDestroy(graph)))
        if status:
            raise RuntimeError(f"Rank {rank} Dispatch capture failed: {runtime.cudaError_t(status)}")
        replay = cuda(runtime.cudaGraphInstantiate(graph, 0))
        cleanup.callback(lambda: cuda(runtime.cudaGraphExecDestroy(replay)))

        def launch(phase, wave, source):
            if phase == "dispatch":
                cuda(runtime.cudaGraphLaunch(replay, stream))
            else:
                binary, args = binaries[phase]
                status = binary(*args[:2], cutlass.Int32(source), cutlass.Int32(wave % 2), *args[4:])
                if status:
                    raise RuntimeError(f"Rank {rank} {phase} launch failed: {runtime.cudaError_t(status)}")
            cuda(runtime.cudaStreamSynchronize(stream))
            cuda(runtime.cudaMemcpy(statuses.ctypes.data, status_ptr, statuses.nbytes,
                                    runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            async_status = group.get_async_error()
            if np.any(statuses != dev.Status.SUCCESS) or async_status:
                raise RuntimeError(f"Rank {rank}, wave {wave}, {phase}: {np.unique(statuses)}, async={async_status}")

        def receive(wave, source=peer):
            upload(input_ptr, bf16_bits(input_rows[wave]))
            launch("dispatch", wave, source)
            launch("recv", wave, source)

        def retire(wave, source=peer):
            cuda(runtime.cudaMemset(output_ptr, 0, token_bytes))
            for phase in ("copy", "return", "combine", "release"):
                launch(phase, wave, source)
            result = np.empty((TOKENS, HIDDEN), dtype=np.uint16)
            cuda(runtime.cudaMemcpy(result.ctypes.data, output_ptr, result.nbytes,
                                    runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            np.testing.assert_array_equal(result, bf16_bits(2 * input_rows[wave]), err_msg=f"rank {rank}, wave {wave}")

        receive(0)
        receive(1)
        retire(0)
        receive(2)
        retire(1)
        retire(2)
        world.Barrier()
        upload(route_ptr, np.full(shape, rank, dtype=np.int32))
        receive(3, rank)
        retire(3, rank)
        world.Barrier()
        if rank == 0:
            print(f"PASS {'GIN' if require_gin else 'NVLink'} indexed receive, placed Combine, two live waves, and rerouted graph replay"
                  + (" with tiled Return" if tiled else ""), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-gin", action="store_true")
    parser.add_argument("--tiled", action="store_true")
    args = parser.parse_args()
    try:
        run(MPI.COMM_WORLD, args.require_gin, args.tiled)
    except Exception:
        import traceback

        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
        raise
