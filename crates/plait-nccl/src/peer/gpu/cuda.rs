use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, DriverError, sys};
use plait_collective::ipc::{PeerSumKernel, PeerSumType, VmmRegion};

use super::{Backend, Buffers, MAX_PEERS, Mapping, Mode, SHARD_ALIGNMENT, Scratch};
use crate::BackendError;

const MIN_STAGED_SHARD_BYTES: usize = 256 * 1024;

mod replay;
pub(super) use replay::{Replay, WINDOW_BYTES as REPLAY_WINDOW_BYTES};

pub(in crate::peer) struct PinnedHost {
    context: Arc<CudaContext>,
    kernel: PeerSumKernel,
    host: usize,
    mapped: u64,
}

impl PinnedHost {
    /// The caller retains the shared mapping until this registration drops.
    pub(in crate::peer) unsafe fn new(
        context: Arc<CudaContext>,
        host: usize,
        bytes: usize,
    ) -> io::Result<Self> {
        let kernel = PeerSumKernel::current(context.clone()).map_err(io::Error::other)?;
        check("register shared CUDA host buffers", unsafe {
            sys::cuMemHostRegister_v2(host as *mut _, bytes, sys::CU_MEMHOSTREGISTER_DEVICEMAP)
        })
        .map_err(io::Error::other)?;
        let mut pinned = Self {
            context,
            kernel,
            host,
            mapped: 0,
        };
        check("map shared CUDA host buffers", unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut pinned.mapped, host as *mut _, 0)
        })
        .map_err(io::Error::other)?;
        Ok(pinned)
    }

    pub(in crate::peer) fn publish(
        &self,
        offset: usize,
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        self.context
            .bind_to_thread()
            .map_err(|error| device_error("bind CUDA context", error.0))?;
        let stream = buffers.stream as sys::CUstream;
        check("stage CUDA input in shared host memory", unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                (self.host + offset) as *mut _,
                buffers.input,
                buffers.bytes,
                stream,
            )
        })?;
        synchronize(stream)
    }

    pub(in crate::peer) fn fold(
        &self,
        offset: usize,
        slot: usize,
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        let mut inputs = [self.mapped + offset as u64; 2];
        inputs[slot] = buffers.input;
        let stream = buffers.stream as sys::CUstream;
        // The shared mailbox guarantees that both copies completed and that
        // the peer retains its buffer until the current stream finishes.
        unsafe {
            self.kernel.launch(
                PeerSumType::Bfloat16,
                &inputs,
                buffers.output,
                (buffers.bytes / 2) as i32,
                stream,
            )
        }
        .map_err(|error| device_error("sum CUDA inputs through shared host memory", error.0))?;
        synchronize(stream)
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            unsafe { sys::cuMemHostUnregister(self.host as *mut _) };
        }
    }
}

pub(super) struct Cuda {
    device: usize,
    context: Arc<CudaContext>,
    kernel: Arc<PeerSumKernel>,
    output: Option<OutputFence>,
    defer_output: bool,
    early_gather: bool,
    copy_reduce: CopyReduce,
    replay: bool,
}

enum CopyReduce {
    Direct,
    Staged,
    StagedAtFourPeers,
}

impl CopyReduce {
    fn enabled(&self, peers: usize) -> bool {
        matches!(self, Self::Staged) || (matches!(self, Self::StagedAtFourPeers) && peers == 4)
    }
}

struct OutputFence {
    event: CudaEvent,
    pending: Mutex<bool>,
}

impl Cuda {
    pub(super) fn new(device: usize, context: Arc<CudaContext>) -> io::Result<Self> {
        let kernel = Arc::new(PeerSumKernel::current(context.clone()).map_err(io::Error::other)?);
        let replay = std::env::var_os("PLAIT_NCCL_CUDA_GRAPH").is_some_and(|value| value == "1")
            && context
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .is_ok_and(|sms| sms >= 16);
        let defer_output =
            std::env::var_os("PLAIT_NCCL_CUDA_DEFER_OUTPUT").is_some_and(|value| value == "1");
        let early_gather = replay
            && std::env::var_os("PLAIT_NCCL_CUDA_EARLY_GATHER").is_some_and(|value| value == "1");
        let output = (defer_output || early_gather)
            .then(|| context.new_event(None).ok())
            .flatten()
            .map(|event| OutputFence {
                event,
                pending: Mutex::new(false),
            });
        let early_gather = early_gather && output.is_some();
        let copy_reduce = match std::env::var_os("PLAIT_NCCL_CUDA_COPY_REDUCE") {
            Some(value) if value == "1" => CopyReduce::Staged,
            // The large-message staged path was faster on a four-device
            // SM12 group. Keep the explicit override for other layouts.
            None if matches!(
                context.attribute(
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
                ),
                Ok(12)
            ) =>
            {
                CopyReduce::StagedAtFourPeers
            }
            _ => CopyReduce::Direct,
        };
        Ok(Self {
            device,
            context,
            kernel,
            output,
            defer_output,
            early_gather,
            copy_reduce,
            replay,
        })
    }

    fn copy_reduce_inputs(
        &self,
        scratch: u64,
        inputs: &[u64],
        owner: usize,
        bytes: usize,
        buffers: Buffers,
        addresses: &mut [u64],
    ) -> Result<(), BackendError> {
        let stride = bytes.next_multiple_of(SHARD_ALIGNMENT);
        // Start at different sources across owners. Keep pointers in slot
        // order so staging preserves the original FP32 addition order.
        addresses[owner] = inputs[owner];
        for step in 1..inputs.len() {
            let peer = (owner + step) % inputs.len();
            let target = scratch + ((step - 1) * stride) as u64;
            if let Err(error) = self.copy(target, inputs[peer], bytes, buffers.stream) {
                let _ = self.wait(buffers.stream);
                return Err(error);
            }
            addresses[peer] = target;
        }
        Ok(())
    }
}

impl Mapping for VmmRegion {
    fn address(&self) -> u64 {
        self.device_address()
    }
}

impl Backend for Cuda {
    fn mode(&self) -> Mode {
        if self.replay {
            Mode::CudaReadOnlyReplay
        } else {
            Mode::CudaReadOnly
        }
    }

    fn allocate(&self, bytes: usize) -> io::Result<(Box<dyn Mapping>, OwnedFd)> {
        let region = VmmRegion::alloc(self.device, bytes).map_err(io::Error::other)?;
        if self.replay {
            let control = region.device_address() + (bytes - REPLAY_WINDOW_BYTES) as u64;
            check("clear CUDA replay control window", unsafe {
                sys::cuMemsetD8_v2(control, 0, plait_collective::ipc::PEER_REPLAY_CONTROL_BYTES)
            })
            .map_err(io::Error::other)?;
            self.wait(0).map_err(io::Error::other)?;
        }
        let fd = region.export_fd().map_err(io::Error::other)?;
        // SAFETY: a successful export returns an owned POSIX descriptor.
        Ok((Box::new(region), unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    fn import(&self, fd: OwnedFd, bytes: usize) -> io::Result<Box<dyn Mapping>> {
        VmmRegion::import_read_only(fd.as_raw_fd(), self.device, bytes)
            .map(|region| Box::new(region) as Box<dyn Mapping>)
            .map_err(io::Error::other)
    }

    fn init_replay(
        &self,
        regions: Arc<[Box<dyn Mapping>]>,
        slot: usize,
        legacy_bytes: usize,
        timeout: Duration,
    ) -> io::Result<Option<Replay>> {
        self.replay
            .then(|| {
                Replay::new(
                    self.context.clone(),
                    self.kernel.clone(),
                    regions,
                    slot,
                    legacy_bytes,
                    timeout,
                    self.early_gather,
                )
            })
            .transpose()
    }

    fn copy(&self, target: u64, input: u64, bytes: usize, stream: u64) -> Result<(), BackendError> {
        self.context
            .bind_to_thread()
            .map_err(|error| device_error("bind CUDA context", error.0))?;
        check("copy CUDA peer data", unsafe {
            sys::cuMemcpyDtoDAsync_v2(target, input, bytes, stream as sys::CUstream)
        })
    }

    fn wait(&self, stream: u64) -> Result<(), BackendError> {
        synchronize(stream as sys::CUstream)
    }

    fn finish_output(&self, stream: u64, defer: bool) -> Result<(), BackendError> {
        if !defer && !self.defer_output {
            return self.wait(stream);
        }
        let Some(output) = &self.output else {
            return self.wait(stream);
        };
        let mut pending = output.pending.lock().unwrap();
        debug_assert!(!*pending);
        let stream = stream as sys::CUstream;
        if let Err(error) = check("record CUDA output completion", unsafe {
            sys::cuEventRecord(output.event.cu_event(), stream)
        }) {
            let _ = synchronize(stream);
            return Err(error);
        }
        *pending = true;
        Ok(())
    }

    fn drain_output(&self) -> Result<(), BackendError> {
        let Some(output) = &self.output else {
            return Ok(());
        };
        let mut pending = output.pending.lock().unwrap();
        if *pending {
            output.event.synchronize().map_err(|DriverError(status)| {
                device_error("wait for CUDA output completion", status)
            })?;
            *pending = false;
        }
        Ok(())
    }

    fn poll_output(&self) -> Result<(), BackendError> {
        let Some(output) = &self.output else {
            return Ok(());
        };
        let Ok(mut pending) = output.pending.try_lock() else {
            return Ok(());
        };
        if *pending {
            self.context
                .bind_to_thread()
                .map_err(|error| device_error("bind CUDA context", error.0))?;
            let status = unsafe { sys::cuEventQuery(output.event.cu_event()) };
            if status != sys::CUresult::CUDA_ERROR_NOT_READY {
                check("poll CUDA output completion", status)?;
                *pending = false;
            }
        }
        Ok(())
    }

    fn reduce(
        &self,
        dtype: PeerSumType,
        count: i32,
        inputs: &[u64],
        buffers: Buffers,
        scratch: Option<Scratch>,
    ) -> Result<(), BackendError> {
        let stream = buffers.stream as sys::CUstream;
        let mut addresses = [0u64; MAX_PEERS];
        let scalar_bytes = if matches!(dtype, PeerSumType::Float32) {
            4
        } else {
            2
        };
        let bytes = count as usize * scalar_bytes;
        let staged = if self.copy_reduce.enabled(inputs.len())
            && let Some(scratch) = scratch
            && bytes >= MIN_STAGED_SHARD_BYTES
            && bytes.next_multiple_of(SHARD_ALIGNMENT) * (inputs.len() - 1) <= scratch.bytes
            && let Some(owner) = inputs.iter().position(|address| *address == buffers.output)
        {
            self.copy_reduce_inputs(
                scratch.address,
                inputs,
                owner,
                bytes,
                buffers,
                &mut addresses,
            )?;
            true
        } else {
            false
        };
        let inputs = if staged {
            &addresses[..inputs.len()]
        } else {
            inputs
        };
        // SAFETY: the lane keeps the mappings live through stream completion.
        // An in-place shard waits for the scratch reads before advertising
        // completion to peers or admitting the next operation.
        let result = unsafe {
            self.kernel
                .launch(dtype, inputs, buffers.output, count, stream)
        }
        .map_err(|DriverError(status)| device_error("launch CUDA peer sum", status));
        if staged && result.is_err() {
            let _ = self.wait(buffers.stream);
        }
        result
    }
}

fn synchronize(stream: sys::CUstream) -> Result<(), BackendError> {
    check("wait for CUDA peer stream", unsafe {
        sys::cuStreamSynchronize(stream)
    })
}

fn check(operation: &str, status: sys::CUresult) -> Result<(), BackendError> {
    if status == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(device_error(operation, status))
    }
}

fn device_error(operation: &str, status: sys::CUresult) -> BackendError {
    let message = format!("{operation}: {status:?}");
    if status == sys::CUresult::CUDA_ERROR_ECC_UNCORRECTABLE {
        BackendError::WorkerUnavailable(message)
    } else {
        BackendError::Operation(message)
    }
}
