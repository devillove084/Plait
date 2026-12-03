# NCCL-compatible Python backend

`crates/plait-nccl` exposes a PyO3 extension (`plait_nccl._plait_nccl`) and a
Python package (`plait_nccl`). The vLLM fork uses this package for its collective
and point-to-point device communication.

## Build and install

```sh
maturin build --release
python -m pip install --force-reinstall target/wheels/plait_nccl-*.whl
```

The Rust extension also exports the NCCL C symbols for non-Python callers.

## vLLM peer transport

Install the wheel in each worker's environment and set `VLLM_USE_PLAIT=1`.
Choose the device adapter locally on each worker. The workers exchange endpoints
over the vLLM Gloo group and connect directly over TCP. Each adapter stages its
device buffers through host memory.

| `PLAIT_NCCL_BACKEND` | Device runtime |
|---|---|
| `cuda` (default) | CUDA driver |
| `rocm` | HIP |
| `huawei` | CANN |
| `ppu` | HGGC |

On ROCm, the default loader opens `libamdhip64.so`. If the launch environment
requires an explicit `PLAIT_ROCM_HIP_LIB`, point it to the HIP library used by
PyTorch in that worker. Loading a second HIP runtime into the same worker can
cause a crash at shutdown.

To use a group published by the Plait control plane, set
`VLLM_PLAIT_TP_GROUP_CONFIG`. A worker then joins using its device grant and
validates the ordered group manifest.
[Join a committed TP group](rankless-nccl.md#join-a-committed-tp-group-from-vllm)

### Configure TCP parallelism for large AllReduce

Set `PLAIT_NCCL_TCP_STRIPES` to the same integer from 1 to 4 on all workers
before creating the communicator. The default is 1. Both workers must
support this setting to use a value above 1. A mismatch fails group setup.

A two-member TCP scope with distinct endpoint IPs opens the requested number
of collective connections. Plait divides FP16 and BF16 Sum AllReduce inputs
of 8 MiB or larger across those connections when it selects its TCP pipeline.
The stripes share one collective sequence. Each worker delivers its result
after all stripes finish. A detected connection error fails the communicator
and cancels the pending transfers across its connections.

Set `PLAIT_NCCL_TCP_REUSE_SCRATCH=1` before creating a communicator to reuse
striped receive buffers for inputs up to 64 MiB. Workers can choose this
setting independently. The default is disabled.

Idle buffers occupy up to 32 MiB of the local staging budget, shared across
the communication scopes of the same device grant. Request admission frees
idle buffers when it needs the space. Buffers in use keep their reservation
until the transfer finishes. If the budget cannot cover a cache allocation,
the transfer uses its per-call receive buffer.

### Configure TCP parallelism for large point-to-point tensors

On Linux, set `PLAIT_NCCL_P2P_TCP_STRIPES` to the same integer from
1 to 4 on all workers before creating the communicator. The default is
1. A mismatch fails group setup.

Links between distinct endpoint IPs use the requested number of direct
connections for tensors of at least 1 MiB. The primary connection also
carries descriptors, metadata, and smaller tensors in FIFO order.
Delivery waits for every payload range. Collective connections stay
available for concurrent operations and carry disconnect notifications.

### Pass a CANN stream from PyTorch

When calling Plait with raw `torch_npu` device pointers, synchronize the
PyTorch stream before passing its `npu_stream` handle. This flushes the
framework's host-side queue. Plait synchronizes the ACL stream, which covers
operations that have already reached ACL. The caller must make pending writes
to both the input and output buffers visible before the call.

```python
stream = torch.npu.current_stream()
stream.synchronize()
status = comm.reduce_scatter(
    input_tensor.data_ptr(), output_tensor.data_ptr(), output_tensor.numel(),
    6, 0, stream.npu_stream,  # FP16, sum
)
if status != 0:
    raise RuntimeError(f"Plait ReduceScatter failed with status {status}")
```

Keep the buffers alive until the operation finishes. For a queued collective,
apply the stream ordering requirement both when submitting an input and when
delivering the result to an output buffer. The vLLM fork handles this when
converting a `torch_npu` stream to a native handle.

### Enable Ascend device AllReduce

Build `kernels/ascend` with the target's CANN toolkit and
`-DPLAIT_ASCEND_PEER_SUM=ON`. Set `PLAIT_ASCEND_PEER_LIBRARY` to the built
`libplait-ascend-peer.so` and `PLAIT_NCCL_LOCAL_IPC=1` before starting both
workers. The device lane serves eager two-process groups on separate cards
of the same host. It uses the device path for BF16 Sum AllReduce with a
32-byte-aligned output and a payload size divisible by 32 bytes. Set
`PLAIT_NCCL_LOCAL_IPC_BYTES` on both members to size the payload bank, which
defaults to 256 KiB. The group uses its host path for other operations or
when device negotiation falls back.

### Enable pinned host AllReduce on CUDA

Set `PLAIT_NCCL_LOCAL_IPC=1` and `PLAIT_NCCL_CUDA_PINNED_HOST=1` consistently
across the participating workers. When device VMM is unavailable, a
two-member CUDA group in the same Linux memory namespace can register a
shared host arena. An eager BF16 Sum AllReduce stages its local input with
DMA and sums the local device input with the peer's mapped host input.
Both workers confirm their reads are complete before another operation
can reuse the bank.

The path covers payloads from 256 KiB through the group's
`PLAIT_NCCL_LOCAL_IPC_BYTES` limit. The group's staging budget covers two
payload banks per participant. Both registrations must succeed. The group
retains its normal host transport for smaller payloads, other collectives,
and unavailable registrations. CUDA Graph capture requires a replay-capable
device lane.

### Reuse host-staged request inputs

Set `PLAIT_NCCL_REUSE_HOST_INPUT=1` before creating a communicator to reuse
host buffers for blocking and queued peer collective inputs from 8 through
64 MiB. The call synchronizes the producer stream and completes the
device-to-host copy before it returns. The buffer can return to the pool
after the collective consumes the input.

The input cache shares the staging budget with active requests and other
communication scopes of the same device grant. Idle input buffers have a
256 MiB cap. Each queued request reserves its output separately. Admission can
release idle buffers to fund new work. The default is disabled.

### Profile asynchronous collectives

Set `PLAIT_NCCL_ASYNC_PHASE_LOG` to a writable file path before submitting
requests. The worker appends one tab-separated row for each successful
background collective.

```text
pid  group_fingerprint  slot  world  sequence  operation  dtype  input_bytes  queue_ns  collective_ns  wire_ns  fold_ns
```

Match rows across workers by group fingerprint and sequence. The fingerprint
comes from the manifest agreed at peer bootstrap. The sequence is shared with
blocking collectives within that group.

`queue_ns` measures from enqueue to worker pickup. `collective_ns` includes
waiting for the collective's turn and executing it. `wire_ns` includes socket
I/O and readiness waits, and `fold_ns` measures host reduction. Both are parts
of `collective_ns`. The worker records the row after input staging and before
delivery to the caller. Blocking requests use `PLAIT_NCCL_PHASE_LOG`.

Set `PLAIT_NCCL_INPUT_STAGE_LOG` to record caller-side host staging for
blocking and queued peer collectives. Each successful staging call appends
one tab-separated row.

```text
pid  group_fingerprint  slot  operation  dtype  input_bytes  sync_ns  preparation_ns  download_ns
```

`sync_ns` measures producer stream synchronization. `preparation_ns` covers
work to prepare the host buffer after synchronization. A queued request can
check out a cached input before this interval, during admission.
`download_ns` measures copying the input to host memory.

For striped TCP, `wire_ns` and `fold_ns` each record the maximum time for
that phase across the stripes. The phases can overlap across connections.
Use the collective duration to compare end-to-end time.

Set `PLAIT_NCCL_SHARD_PHASE_LOG` to trace scatter and gather frames on each
peer connection. The trace works for both blocking and asynchronous calls.
Match it to the asynchronous trace by group fingerprint, slot, and sequence.

```text
pid  group_fingerprint  slot  sequence  peer  operation  stage  tx_bytes  rx_bytes  tx_first_payload_ns  tx_last_ns  rx_header_ns  rx_first_payload_ns  rx_last_ns
```

Single-connection AllReduce uses stage 0 for scatter and stage 1 for gather.
Striped TCP uses stages 3 and 4 and appends `stripe` and `poll_ns`.
The stripe number is zero-based within the collective. Both rows for one
stripe report the same total time spent in `poll` across both phases.
Count that value once per stripe.

Times are relative to entry into the sharded operation on that worker.
Transmit times record
acceptance by the local socket. Receive times record when the worker validates
the header, reads the first payload, and finishes reading the frame. A zero
first-payload time indicates an empty payload. Compare intervals on each worker
using its local monotonic clock.

### Profile point-to-point transfers

Set `PLAIT_NCCL_P2P_PHASE_LOG` before starting the workers. Each row
uses a local monotonic clock and identifies the communicator and peer.

```text
pid  group_fingerprint  slot  peer  phase  dtype  bytes  first_ns  second_ns  third_ns
```

| Phase | `first_ns` | `second_ns` | `third_ns` |
| --- | --- | --- | --- |
| `send` | Producer stream wait | Host allocation and device readback | Enqueue, including backpressure |
| `async_send` | Zero | Device snapshot submission | Enqueue, including backpressure |
| `write` | Submission to writer pickup | Payload preparation and any deferred device readback | Write through local socket acceptance |
| `readback` | Wait for the CUDA snapshot event | Device-to-host copy and completion | Zero |
| `recv` | Destination stream wait | Wait and read from the peer | Upload to the destination device |

The trace covers successful individual tensor calls and direct tensor writer
activity. For deferred CUDA sends, `readback` splits the writer's
payload preparation interval.
The enqueue latency can overlap the writer's submission-to-pickup
interval when the queue is full. Compare each phase separately.

### Send pipeline metadata on the peer connection

Set `PLAIT_NCCL_PP_METADATA=1` before creating the peer communicator on every
participating worker. The handshake checks the frame protocol. Each worker
can read `comm.peer_metadata_limit` to get the negotiated payload limit of
64 KiB. A value of zero indicates that the metadata protocol is disabled.

Use `comm.send_peer_metadata(peer, payload)` with a `bytes` payload, followed
by the tensor sends to that peer. The receiver consumes the metadata with
`comm.recv_peer_metadata(peer)` before receiving those tensors. Both kinds
of frame share the same ordered connection. The runtime owns a copy of the
metadata when the send returns. A descriptor mismatch or an oversized
incoming frame fails the peer group before any payload is allocated.

The Plait vLLM fork uses this path for PP tensor dictionaries. It sends an
empty metadata frame to select the existing Gloo exchange for an object
that exceeds the limit.

## Legacy NCCL bootstrap

Call `patch_vllm()` to replace the Python NCCL wrapper before communicator
construction in integrations that use the legacy bootstrap.

```python
import plait_nccl
plait_nccl.patch_vllm()   # replace pynccl.NCCLLibrary / pynccl_wrapper.NCCLLibrary

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
comm = PyNcclCommunicator(group, device=local_rank)
```

The legacy `ncclCommInitRank` bootstrap uses a coordinator at slot 0.

| Variable | Meaning |
|---|---|
| `PLAIT_NCCL_MASTER_ADDR` | rank-0 host; falls back to `MASTER_ADDR` |
| `PLAIT_NCCL_PORT` | TCP rendezvous port; rank 0 listens, peers retry for 60s |
| `PLAIT_NCCL_DEVICE` | Process-local device ordinal override. Falls back to `LOCAL_RANK` |
| `PLAIT_NCCL_SHM` | `1` enables the single-host shared-memory all-reduce fast path |
| `PLAIT_NCCL_SHM_MAX` | largest message using shared memory (default 64 KiB) |
| `PLAIT_NCCL_HOSTS` | per-host rank ranges, e.g. `0-3,4-11`; enables two-level allreduce |
| `PLAIT_NCCL_CROSS_CHANNELS` | parallel TCP channels between host leaders (default 8) |
| `PLAIT_NCCL_TIMING` | `1` prints per-rank all-reduce call/latency summary at exit |
| `PLAIT_NCCL_TIMING_LOG` | append `rank,start_ns,elapsed_ns` rows to this file |
| `PLAIT_NCCL_SHM_BYTES` | per-rank shm slot size (default 64 MiB with host layout) |

`ncclGetUniqueId` encodes the port in bytes 4..6 after the `PLNC` magic, so
vLLM's existing `dist.broadcast` of the 128-byte unique id carries the
rendezvous port to every rank. The legacy point-to-point path uses a separate
relay port.

## Operations

Implemented on GPU pointers: `all_reduce`, `all_gather`, `reduce_scatter`,
`reduce`, `broadcast`, `send`/`recv`, group start/end (no-op), comm
destroy/abort, and symmetric window register/deregister (no-op handles).
