# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two-rank NCCL EP Device API exchange in a CuTe kernel, with an optional CUDA Graph benchmark."""

import argparse
from contextlib import ExitStack

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver, runtime
from mpi4py import MPI
import nccl.core as nccl
import nccl.ep as ep
import nccl.ep.cute as dev
import numpy as np


@cute.jit
def keep_error(current, result):
    if current == dev.Status.SUCCESS:
        current = result
    return current


@cute.kernel
def dispatch_combine_round_trip(
    handle: dev.DeviceHandle, status: cutlass.Int64, dispatch: cutlass.Int32,
    recv: cutlass.Int32, returned: cutlass.Int32, combine: cutlass.Int32,
    combine_begin: cutlass.Int32, partial: cutlass.Constexpr,
):
    cta = cute.arch.block_idx()[0]
    result = cutlass.Int32(dev.Status.SUCCESS)
    # The first group of CTAs sends tokens and receives rows.
    if cta < combine_begin:
        if cta < dispatch:
            result = dev.dev_dispatch(handle, None, None, worker=cta)
        if cta < recv:
            received = dev.dev_recv(handle, None, worker=cta)
            result = keep_error(result, received)
    else:
        # The remaining CTAs return results and reduce them at the source.
        worker = cta - combine_begin
        if cutlass.const_expr(partial):
            if worker == 0:
                for source in cutlass.range_constexpr(2):
                    ready, view = dev.dev_wait_recv(handle, source_or_expert=source, row_chunk_index=0)
                    result = keep_error(result, ready)
                    if ready == dev.Status.SUCCESS:
                        rows = view.rows
                        output = view.return_rows
                        thread = cute.arch.thread_idx()[0]
                        threads = cute.arch.block_dim()[0]
                        for element in range(thread, view.valid_rows * handle.hidden, threads):
                            row = element // handle.hidden
                            col = element % handle.hidden
                            output[row, col] = cutlass.BFloat16(cutlass.Float32(rows[row, col]) * 2)
                    # The Return group consumes stores from every compute lane.
                    cute.arch.sync_threads()
                    sent = dev.dev_return(handle, source_or_expert=source, row_chunk_index=0)
                    result = keep_error(result, sent)
        else:
            if worker < returned:
                result = dev.dev_return(handle, None, worker=worker)
        if worker < combine:
            combined = dev.dev_combine(handle, None, worker=worker)
            result = keep_error(result, combined)
        if worker == 0:
            # Other workers may still be completing this wave.
            released = dev.dev_release_metadata(handle)
            attempts = cutlass.Int32(0)
            while released == dev.Status.IN_PROGRESS and attempts < 32768:
                released = dev.dev_release_metadata(handle)
                attempts += 1
            result = keep_error(result, released)
    thread = cute.arch.thread_idx()[0]
    if result != dev.Status.SUCCESS:
        statuses = cute.make_ptr(cutlass.Int32, status, cute.AddressSpace.gmem)
        if cutlass.const_expr(partial):
            # Readiness is per thread, so preserve failures from every lane.
            threads = cute.arch.block_dim()[0]
            errors = cute.make_tensor(statuses, cute.make_layout((cute.arch.grid_dim()[0] * threads,)))
            errors[cta * threads + thread] = result
        elif thread == 0:
            cute.make_tensor(statuses, cute.make_layout((cute.arch.grid_dim()[0],)))[cta] = result


@cute.jit
def launch(handle: dev.DeviceHandle, status: cutlass.Int64, dispatch: cutlass.Int32,
           recv: cutlass.Int32, returned: cutlass.Int32, combine: cutlass.Int32,
           combine_begin: cutlass.Int32, grid: cutlass.Int32, threads: cutlass.Constexpr,
           smem: cutlass.Int32, stream: driver.CUstream, partial: cutlass.Constexpr):
    dispatch_combine_round_trip(handle, status, dispatch, recv, returned, combine, combine_begin, partial).launch(
        grid=[grid, 1, 1], block=[threads, 1, 1], smem=smem, stream=stream, cooperative=True)


def cuda(result):
    error, *values = result
    if error != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA operation failed: {error}")
    return values[0] if values else None


def bf16_bits(data):
    return (data.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def graph_latency(submit, stream, world, output_ptr, output_bytes, validate):
    for _ in range(10):
        submit()
        cuda(runtime.cudaStreamSynchronize(stream))
        world.Barrier()
    with ExitStack() as cleanup:
        start = cuda(runtime.cudaEventCreate())
        cleanup.callback(lambda: cuda(runtime.cudaEventDestroy(start)))
        stop = cuda(runtime.cudaEventCreate())
        cleanup.callback(lambda: cuda(runtime.cudaEventDestroy(stop)))
        cuda(runtime.cudaStreamBeginCapture(stream, runtime.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed))
        cuda(runtime.cudaEventRecordWithFlags(start, stream, 1))
        submit()
        cuda(runtime.cudaEventRecordWithFlags(stop, stream, 1))
        graph = cuda(runtime.cudaStreamEndCapture(stream))
        cleanup.callback(lambda: cuda(runtime.cudaGraphDestroy(graph)))
        replay = cuda(runtime.cudaGraphInstantiate(graph, 0))
        cleanup.callback(lambda: cuda(runtime.cudaGraphExecDestroy(replay)))
        world.Barrier()
        elapsed = 0.0
        for iteration in range(51):
            cuda(runtime.cudaGraphLaunch(replay, stream))
            cuda(runtime.cudaStreamSynchronize(stream))
            if iteration:
                elapsed += cuda(runtime.cudaEventElapsedTime(start, stop))
            world.Barrier()
        cuda(runtime.cudaMemsetAsync(output_ptr, 0, output_bytes, stream))
        world.Barrier()
        cuda(runtime.cudaGraphLaunch(replay, stream))
        cuda(runtime.cudaStreamSynchronize(stream))
        validate()
        return world.allreduce(1000 * elapsed / 50, op=MPI.MAX)


def run(world, benchmark, partial, require_gin):
    rank = world.rank
    if world.size != 2:
        raise ValueError("Run with two MPI ranks")
    local = world.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank = local.rank
    local.Free()
    gpu = 0 if cuda(runtime.cudaGetDeviceCount()) == 1 else local_rank
    cuda(runtime.cudaSetDevice(gpu))
    uid = nccl.get_unique_id().as_bytes if rank == 0 else None
    uid = nccl.UniqueId.from_bytes(world.bcast(uid, root=0))
    hidden, topk, experts = (7168, 8, 256) if benchmark else (64, 1, 2)
    tokens = 32
    token_bytes = tokens * hidden * 2

    with ExitStack() as cleanup:
        comm = nccl.Communicator.init(2, rank, uid)
        cleanup.callback(comm.destroy)
        stream = cuda(runtime.cudaStreamCreateWithFlags(1))
        cleanup.callback(lambda: cuda(runtime.cudaStreamDestroy(stream)))

        def allocate(size, window=False):
            if not window:
                address = cuda(runtime.cudaMalloc(size))
                cleanup.callback(lambda: cuda(runtime.cudaFree(address)))
                return int(address)
            buffer = nccl.mem_alloc(size)
            cleanup.callback(nccl.mem_free, buffer)
            registered = comm.register_window(buffer, nccl.WindowFlag.COLL_SYMMETRIC)
            cleanup.callback(registered.close)
            return int(buffer.handle), registered

        def upload(values):
            address = allocate(values.nbytes)
            cuda(runtime.cudaMemcpy(address, values.ctypes.data, values.nbytes,
                                    runtime.cudaMemcpyKind.cudaMemcpyHostToDevice))
            return address

        rows = 1 + 16 * rank + np.arange(tokens)[:, None] % 13 + (np.arange(hidden) % 8) * 0.125
        routes = np.arange(topk, dtype=np.int32)[None, :]
        local_experts = experts // 2
        indices = ((rank + 1 + routes) % 2 * local_experts
                   + (np.arange(tokens, dtype=np.int32)[:, None] * topk + routes // 2) % local_experts)
        input_ptr, input_window = allocate(token_bytes, window=True)
        _, receive_window = allocate(2 * token_bytes, window=True)
        output_ptr, output_window = allocate(token_bytes, window=True)
        values = bf16_bits(rows)
        cuda(runtime.cudaMemcpy(input_ptr, values.ctypes.data, values.nbytes,
                                runtime.cudaMemcpyKind.cudaMemcpyHostToDevice))
        route_shape = (tokens, topk)
        receive_shape = (2, tokens, topk)
        routing = ep.Tensor(upload(indices), dtype=nccl.NcclDataType.INT32, shape=route_shape)
        weights = ep.Tensor(upload(np.ones(route_shape, dtype=np.float32)),
                            dtype=nccl.NcclDataType.FLOAT32, shape=route_shape)
        recv_indices = ep.Tensor(allocate(8 * tokens * topk), dtype=nccl.NcclDataType.INT32, shape=receive_shape)
        recv_weights = ep.Tensor(allocate(8 * tokens * topk), dtype=nccl.NcclDataType.FLOAT32, shape=receive_shape)
        group = ep.Group.create(comm, ep.GroupConfig(
            algorithm=ep.Algorithm.LOW_LATENCY, num_experts=experts, num_topk=topk,
            max_dispatch_tokens_per_rank=tokens, max_token_bytes=hidden * 2,
            zero_copy=ep.ZeroCopyMode.OFF,
        ))
        cleanup.callback(group.destroy)
        parent = group.create_handle(ep.Layout.RANK_MAJOR, routing, stream=int(stream))
        cleanup.callback(parent.destroy)
        prepared = parent.prepare_dev_handle(ep.DevHandleConfig(
            dispatch_in_window=input_window, dispatch_in_window_bytes=token_bytes,
            recv_out_window=receive_window, recv_out_window_bytes=2 * token_bytes,
            return_in_window=receive_window, return_in_window_bytes=2 * token_bytes,
            combine_out_window=output_window, combine_out_window_bytes=token_bytes,
            hidden=hidden, topk_weights=weights, recv_topk_idx=recv_indices, recv_topk_weights=recv_weights,
            recv_tile_tokens=tokens if partial else 0,
            streaming_return=ep.DevReturnMode.ALLOW_PARTIAL if partial else ep.DevReturnMode.WHOLE_WAVE_ONLY,
        ), int(stream))
        info = prepared.info()
        if require_gin and not info.has_fabric_peers:
            raise RuntimeError("the prepared plan has no GIN peers")
        if benchmark and info.has_fabric_peers:
            raise RuntimeError("the matched benchmark requires one NVLink team")
        handle = dev.DeviceHandle(prepared, recv_outputs="tiles" if partial else "none")
        combine_begin = max(info.dispatch_ctas, info.recv_ctas)
        grid = combine_begin + max(info.return_ctas, info.combine_ctas)
        geometry = [prepared.resolve_warp_group(operation) for operation in ep.Operation]
        shared_bytes = max(role.shared_memory_bytes for role in geometry)
        status_count = grid * info.threads_per_cta if partial else grid
        status = allocate(status_count * 4)
        cuda(runtime.cudaMemset(status, 0, status_count * 4))
        role_args = (handle, cutlass.Int64(status), *(cutlass.Int32(x) for x in (
            info.dispatch_ctas, info.recv_ctas, info.return_ctas, info.combine_ctas,
            combine_begin, grid,
        )))
        shared_arg = cutlass.Int32(shared_bytes)
        stream_arg = driver.CUstream(int(stream))
        compiled = cute.compile(launch, *role_args, info.threads_per_cta, shared_arg, stream_arg, partial)

        def submit():
            error = compiled(*role_args, shared_arg, stream_arg)
            if error:
                raise RuntimeError(f"CuTe kernel launch failed: {runtime.cudaError_t(error)}")

        world.Barrier()
        submit()
        cuda(runtime.cudaStreamSynchronize(stream))

        def validate():
            errors = np.empty(status_count, dtype=np.int32)
            actual = np.empty(rows.shape, dtype=np.uint16)
            cuda(runtime.cudaMemcpy(errors.ctypes.data, status, errors.nbytes,
                                    runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            async_error = group.get_async_error()
            if np.any(errors) or async_error:
                raise RuntimeError(
                    f"rank {rank} EP statuses {np.unique(errors[errors != 0])}, asynchronous error {async_error}")
            cuda(runtime.cudaMemcpy(actual.ctypes.data, output_ptr, actual.nbytes,
                                    runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            np.testing.assert_array_equal(actual, bf16_bits(rows * min(2, topk) * (2 if partial else 1)))

        validate()
        if benchmark:
            elapsed = graph_latency(submit, stream, world, output_ptr, token_bytes, validate)
            if rank == 0:
                print(f"CuTe Device API Dispatch={info.dispatch_algo.name} Combine={info.combine_algo.name} "
                      f"one launch including release: {elapsed:.2f} us")
        elif rank == 0:
            print("CuTe Device API round trip passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="use the ep_device_bench DeepSeek-V3 shape")
    parser.add_argument("--partial-return", action="store_true", help="process and return a tile as soon as it is ready")
    parser.add_argument("--require-gin", action="store_true", help="require the prepared plan to include fabric peers")
    options = parser.parse_args()
    if options.benchmark and options.partial_return:
        parser.error("select the benchmark or the partial Return example")
    try:
        run(MPI.COMM_WORLD, options.benchmark, options.partial_return, options.require_gin)
    except Exception:
        import traceback

        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
        raise
