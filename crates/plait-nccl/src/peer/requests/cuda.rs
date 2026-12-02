use std::ffi::c_void;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DriverError, sys};
use plait_collective::ipc::PeerSumType;

use super::super::Link;
use super::Reservation;
use crate::backend::CudaRuntime;
use crate::{BackendError, Collective, PeerGroup, peer::DeviceBuffers, profile::Phases};

pub(crate) struct Streams {
    context: Arc<CudaContext>,
    work: Arc<CudaStream>,
    cleanup: Arc<CudaStream>,
    readback: Mutex<Option<Arc<CudaStream>>>,
}

impl Streams {
    pub(super) fn new(context: Arc<CudaContext>) -> Result<Option<Self>, BackendError> {
        let supported = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)
            .map_err(|error| operation("query stream-ordered allocation support", error))?;
        if supported == 0 {
            return Ok(None);
        }
        let work = context
            .new_stream()
            .map_err(|error| operation("create request stream", error))?;
        let cleanup = context
            .new_stream()
            .map_err(|error| operation("create request cleanup stream", error))?;
        Ok(Some(Self {
            context,
            work,
            cleanup,
            readback: Mutex::new(None),
        }))
    }

    fn readback_stream(&self) -> Result<Arc<CudaStream>, BackendError> {
        let mut stream = self.readback.lock().unwrap();
        if let Some(stream) = &*stream {
            return Ok(stream.clone());
        }
        let created = self
            .context
            .new_stream()
            .map_err(|error| operation("create snapshot readback stream", error))?;
        *stream = Some(created.clone());
        Ok(created)
    }
}

pub(crate) struct Staged {
    streams: Arc<Streams>,
    ready: CudaEvent,
    pointer: u64,
    bytes: usize,
    reservation: Option<Reservation>,
}

impl Staged {
    pub(crate) fn new(
        streams: Arc<Streams>,
        send: u64,
        bytes: usize,
        stream: u64,
        reservation: Reservation,
    ) -> Result<Self, BackendError> {
        streams
            .context
            .bind_to_thread()
            .map_err(|error| operation("bind request context", error))?;
        let ready = streams
            .context
            .new_event(None)
            .map_err(|error| operation("create input event", error))?;
        let stream = stream as sys::CUstream;
        let mut pointer = 0;
        check("allocate collective staging", unsafe {
            sys::cuMemAllocAsync(&mut pointer, bytes, stream)
        })?;
        let staged = (|| {
            check("copy collective input", unsafe {
                sys::cuMemcpyDtoDAsync_v2(pointer, send, bytes, stream)
            })?;
            check("record collective input", unsafe {
                sys::cuEventRecord(ready.cu_event(), stream)
            })
        })();
        if let Err(error) = staged {
            // Prior staging work is ordered in the producer stream.
            free(pointer, stream, reservation);
            return Err(error);
        }
        Ok(Self {
            streams,
            ready,
            pointer,
            bytes,
            reservation: Some(reservation),
        })
    }

    pub(super) fn run(
        &self,
        group: &PeerGroup,
        sequence: u64,
        collective: Collective,
        dtype: PeerSumType,
        phases: &mut Phases,
    ) -> io::Result<()> {
        self.wait_for_producer(group, &group.links)?;
        let work = &self.streams.work;
        work.wait(&self.ready)
            .map_err(|error| device_failure(group, operation("order collective input", error)))?;
        let runtime = CudaRuntime::from_context(self.streams.context.clone());
        group.execute_device_reserved(
            sequence,
            collective,
            dtype,
            DeviceBuffers {
                input: self.pointer,
                output: self.pointer,
                bytes: self.bytes,
                stream: work.cu_stream() as u64,
                wait_for_output: true,
            },
            &runtime,
            phases,
        )
    }

    pub(in crate::peer) fn readback(&self, group: &PeerGroup, peer: usize) -> io::Result<Vec<u8>> {
        self.wait_for_producer(group, std::slice::from_ref(&group.links[peer]))?;
        let mut bytes = vec![0; self.bytes];
        let stream = self
            .streams
            .readback_stream()
            .map_err(|error| device_failure(group, error))?;
        let stream = stream.cu_stream();
        check("read CUDA send snapshot", unsafe {
            sys::cuMemcpyDtoHAsync_v2(bytes.as_mut_ptr().cast(), self.pointer, bytes.len(), stream)
        })
        .map_err(|error| device_failure(group, error))?;
        check("complete CUDA send readback", unsafe {
            sys::cuStreamSynchronize(stream)
        })
        .map_err(|error| device_failure(group, error))?;
        group.live()?;
        Ok(bytes)
    }

    fn wait_for_producer(&self, group: &PeerGroup, connections: &[Option<Link>]) -> io::Result<()> {
        self.streams
            .context
            .bind_to_thread()
            .map_err(|error| device_failure(group, operation("bind request context", error)))?;
        let start = Instant::now();
        loop {
            group.live()?;
            let status = unsafe { sys::cuEventQuery(self.ready.cu_event()) };
            match status {
                sys::CUresult::CUDA_SUCCESS => return Ok(()),
                sys::CUresult::CUDA_ERROR_NOT_READY => {}
                status => {
                    return Err(device_failure(
                        group,
                        operation("poll collective input", DriverError(status)),
                    ));
                }
            }
            let elapsed = start.elapsed();
            if elapsed < Duration::from_micros(8).min(group.timeout) {
                std::hint::spin_loop();
                continue;
            }
            if let Err(error) = super::super::local::check_peer_connections(connections) {
                group.fail(plait_core::group::GroupFault::Transport);
                return Err(error);
            }
            let left = group.timeout.saturating_sub(elapsed);
            if left.is_zero() {
                group.fail(plait_core::group::GroupFault::Device);
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "CUDA request producer did not complete",
                ));
            }
            std::thread::sleep(Duration::from_micros(100).min(left));
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes
    }

    pub(crate) fn deliver(
        &mut self,
        target: u64,
        stream: u64,
        wait: bool,
    ) -> Result<(), BackendError> {
        let stream = stream as sys::CUstream;
        self.streams
            .context
            .bind_to_thread()
            .map_err(|error| operation("bind collective destination", error))?;
        check("copy collective result", unsafe {
            sys::cuMemcpyDtoDAsync_v2(target, self.pointer, self.bytes, stream)
        })?;
        if wait {
            return check("wait for collective result copy", unsafe {
                sys::cuStreamSynchronize(stream)
            });
        }

        // The worker has finished using the input event and the staged bytes.
        // Re-record the event so the cleanup stream follows the consumer copy.
        let recorded = check("record collective result copy", unsafe {
            sys::cuEventRecord(self.ready.cu_event(), stream)
        });
        if recorded.is_err() {
            // The consumer copy was queued. Order reclamation on that stream
            // when the event could not carry the dependency to cleanup.
            free(
                self.pointer,
                stream,
                self.reservation.take().expect("live device staging"),
            );
        }
        recorded
    }
}

pub(crate) fn stream_supported(context: &CudaContext, stream: u64) -> Result<bool, BackendError> {
    context
        .bind_to_thread()
        .map_err(|error| operation("bind request context", error))?;
    let mut capture = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let status = unsafe { sys::cuStreamIsCapturing(stream as sys::CUstream, &mut capture) };
    if status == sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_IMPLICIT {
        return Ok(false);
    }
    check("query request stream capture", status)?;
    Ok(capture == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
}

impl Drop for Staged {
    fn drop(&mut self) {
        let Some(reservation) = self.reservation.take() else {
            return;
        };
        // Accepted jobs hold the allocation through output production. A
        // rejected job can still have a copy in flight on the producer stream.
        // Cleanup has its own stream so rejected jobs cannot stall execution.
        let cleanup = &self.streams.cleanup;
        if cleanup.wait(&self.ready).is_ok() {
            free(self.pointer, cleanup.cu_stream(), reservation);
        }
    }
}

fn free(pointer: u64, stream: sys::CUstream, reservation: Reservation) {
    if unsafe { sys::cuMemFreeAsync(pointer, stream) } != sys::CUresult::CUDA_SUCCESS {
        return;
    }
    // Hold admission until the stream reaches the free. CUDA invokes this
    // callback on failure as well. The callback only releases host accounting.
    let ticket = Box::into_raw(Box::new(reservation));
    let status =
        unsafe { sys::cuStreamAddCallback(stream, Some(release_reservation), ticket.cast(), 0) };
    if status != sys::CUresult::CUDA_SUCCESS {
        let _ = unsafe { sys::cuStreamSynchronize(stream) };
        unsafe { drop(Box::from_raw(ticket)) };
    }
}

unsafe extern "C" fn release_reservation(_: sys::CUstream, _: sys::CUresult, data: *mut c_void) {
    unsafe { drop(Box::from_raw(data.cast::<Reservation>())) };
}

fn operation(name: &str, DriverError(status): DriverError) -> BackendError {
    let message = format!("{name}: {status:?}");
    if status == sys::CUresult::CUDA_ERROR_ECC_UNCORRECTABLE {
        BackendError::WorkerUnavailable(message)
    } else {
        BackendError::Operation(message)
    }
}

fn device_failure(group: &PeerGroup, error: BackendError) -> io::Error {
    match error {
        BackendError::WorkerUnavailable(_) => group.fail_unavailable_worker(),
        BackendError::Operation(_) => group.fail(plait_core::group::GroupFault::Device),
    }
    io::Error::other(error)
}

fn check(name: &str, status: sys::CUresult) -> Result<(), BackendError> {
    if status == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(operation(name, DriverError(status)))
    }
}
