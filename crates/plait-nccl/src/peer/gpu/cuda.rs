use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError, sys};
use plait_collective::ipc::{PeerSumKernel, PeerSumType, VmmRegion};

use super::{Backend, Buffers, Mapping, Mode};
use crate::BackendError;

pub(super) struct Cuda {
    device: usize,
    context: Arc<CudaContext>,
    kernel: PeerSumKernel,
}

impl Cuda {
    pub(super) fn new(device: usize, context: Arc<CudaContext>) -> io::Result<Self> {
        let kernel = PeerSumKernel::current(context.clone()).map_err(io::Error::other)?;
        Ok(Self {
            device,
            context,
            kernel,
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
        .map_err(|DriverError(status)| device_error("launch CUDA peer sum", status))?;
        synchronize(stream)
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
