# NCCL M2N v0.4 Release Notes

NCCL M2N v0.4 requires NCCL 2.30.5 or newer and a Linux build.

## New Features

- Introduce experimental APIs for persistent resharding by tensor name.
  - Local descriptions register each tensor by name, local shape and shard
    coordinates. Each rank no longer needs full source and destination mesh
    and placement descriptors.
  - Connector sync matches tensors by name and validates metadata across ranks.
  - Persistent requests can be registered once and reused for each weight update.
  - C and Python applications create a connector, register tensors, and sync.
    They then call `ncclM2nReshardStart` and `ncclM2nReshardWait` in C, or
    `request.start()` and `request.wait()` in Python, for each update.
- Introduce `PACK_HOST`, a reshard algorithm using NCCL host Send/Recv and
  AllGather. It can reduce memory footprint and improve performance for some
  workloads. Set `NCCL_RESHARD_COPY_ALGORITHM=PACK` to use the device implementation.
- Both PACK implementations now default to two 512 MiB staging slots per pool.
  Configure the pool with `NCCL_RESHARD_PACK_BUFFSIZES`.
- Set `NCCL_M2N_TIMEOUT_MS` to bound host waits for nonblocking NCCL calls.
  If M2N detects a timeout during one of these waits, the affected call
  can now return `ncclTimeout`. Override the timeout per handle with
  `ncclM2nConfig_t.timeoutMs` or Python `Config(timeout_ms=...)`.
  Timeouts are off by default.
- Device-based resharding supports up to 32 sources per rank, up from 16.
  The limit remains 64 targets per rank.

## Fixes

- Fixed host submission stalls in device PACK transfers by using smaller
  ring-kernel launch arguments.
- Fixed reverse and grouped device PACK transfers falling back to GIN on
  eligible single-LSA communicators. See [#58](https://github.com/NVIDIA/nccl-extensions/issues/58).
- Reduced memory footprint by optimizing split communicator setup.
- Fixed a benchmark issue causing hangs when the grid stride overflows a
  32-bit integer on large tensors. See [#15](https://github.com/NVIDIA/nccl-extensions/issues/15).

## Known Limitations

| Limitation | Description |
|---|---|
| Tensor and mesh rank | Tensors support up to 3 dimensions. Meshes support 1 or 2 dimensions. CPU buffers, including pinned memory, are unsupported. |
| Persistent requests | Connectors require NCCL 2.30.7 or newer, one rank per process and serialized calls. Use contiguous row-major tensors with at most one sharded dimension per side. Keep buffers at fixed addresses until request destruction. |
| Registered buffers | HOST PACK requires buffers unregistered with the parent communicator. With `PACK_HOST`, `ncclReshardWithWindow` uses device PACK even for a null window. |
| Communicator lifetime | Serialize host calls on each communicator. Keep the HOST PACK parent communicator alive until the last M2N handle is finalized. |
| Finalization | `ncclM2nFinalize` does not synchronize caller streams. Complete submitted M2N work before finalization or resource destruction. |
| Failure recovery | An error after PACK host-RMA protocol work begins is fail-stop for the communicator and runtime epoch. All ranks must stop M2N work on the communicator and coordinate shutdown. |
| Timeouts | Use nonblocking communicators and configure every rank. Deadlines do not cover CUDA synchronization or GPU work after return. After `ncclTimeout`, restart the process to use M2N again. |
| PIPE host-RMA | Requires NCCL 2.31.2 or newer. |
