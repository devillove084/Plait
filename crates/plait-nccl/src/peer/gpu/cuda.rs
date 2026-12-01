use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaContext, CudaEvent, DriverError, sys};
use plait_collective::ipc::{PeerSumKernel, PeerSumType, VmmRegion};

use super::{Backend, Buffers, Mapping, Mode};
use crate::BackendError;

pub(super) struct Cuda {
    device: usize,
    context: Arc<CudaContext>,
    kernel: PeerSumKernel,
    output: Option<OutputFence>,
}

struct OutputFence {
    event: CudaEvent,
    pending: Mutex<bool>,
}

impl Cuda {
    pub(super) fn new(device: usize, context: Arc<CudaContext>) -> io::Result<Self> {
        let kernel = PeerSumKernel::current(context.clone()).map_err(io::Error::other)?;
        let output =
            if std::env::var_os("PLAIT_NCCL_CUDA_DEFER_OUTPUT").is_some_and(|value| value == "1") {
                context.new_event(None).ok().map(|event| OutputFence {
                    event,
                    pending: Mutex::new(false),
                })
            } else {
                None
            };
        Ok(Self {
            device,
            context,
            kernel,
            output,
        })
    }
}

impl Mapping for VmmRegion {
    fn address(&self) -> u64 {
        self.device_address()
    }
}

impl Backend for Cuda {
    fn mode(&self) -> Mode {
        Mode::CudaReadOnly
    }

    fn allocate(&self, bytes: usize) -> io::Result<(Box<dyn Mapping>, OwnedFd)> {
        let region = VmmRegion::alloc(self.device, bytes).map_err(io::Error::other)?;
        let fd = region.export_fd().map_err(io::Error::other)?;
        // SAFETY: a successful export returns an owned POSIX descriptor.
        Ok((Box::new(region), unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    fn import(&self, fd: OwnedFd, bytes: usize) -> io::Result<Box<dyn Mapping>> {
        VmmRegion::import_read_only(fd.as_raw_fd(), self.device, bytes)
            .map(|region| Box::new(region) as Box<dyn Mapping>)
            .map_err(io::Error::other)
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

    fn finish_output(&self, stream: u64) -> Result<(), BackendError> {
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
    ) -> Result<(), BackendError> {
        let stream = buffers.stream as sys::CUstream;
        // SAFETY: the lane keeps the mappings live through stream completion.
        unsafe {
            self.kernel
                .launch(dtype, inputs, buffers.output, count, stream)
        }
        .map_err(|DriverError(status)| device_error("launch CUDA peer sum", status))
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
