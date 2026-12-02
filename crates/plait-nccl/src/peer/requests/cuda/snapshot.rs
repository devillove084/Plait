use std::ffi::c_void;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, sys};

use super::{Reservation, check, device_failure, free, operation, wait_for_producer};
use crate::{BackendError, DataType, PeerGroup, profile};

const MAX_SNAPSHOT_BYTES: usize = 256 * 1024;

struct Slot {
    pointer: u64,
    ready: CudaEvent,
}

pub(crate) struct SnapshotPool {
    context: Arc<CudaContext>,
    cleanup: Arc<CudaStream>,
    readback: Arc<CudaStream>,
    idle: Mutex<Vec<Slot>>,
    slot_bytes: usize,
}

impl SnapshotPool {
    pub(crate) fn new(
        context: Arc<CudaContext>,
        staging_limit: usize,
    ) -> Result<Option<Arc<Self>>, BackendError> {
        if staging_limit == 0 {
            return Ok(None);
        }
        let supported = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)
            .map_err(|error| operation("query CUDA snapshot support", error))?;
        if supported == 0 {
            return Ok(None);
        }
        let cleanup = context
            .new_stream()
            .map_err(|error| operation("create snapshot cleanup stream", error))?;
        let readback = context
            .new_stream()
            .map_err(|error| operation("create snapshot readback stream", error))?;
        let slot_bytes = staging_limit.min(MAX_SNAPSHOT_BYTES);
        let capacity = (staging_limit / slot_bytes).min(super::super::QUEUE_DEPTH);
        let mut pool = Self {
            context,
            cleanup,
            readback,
            idle: Mutex::new(Vec::with_capacity(capacity)),
            slot_bytes,
        };
        for _ in 0..capacity {
            let ready = pool
                .context
                .new_event(None)
                .map_err(|error| operation("create snapshot event", error))?;
            let mut pointer = 0;
            check("allocate CUDA snapshot slot", unsafe {
                sys::cuMemAllocAsync(&mut pointer, slot_bytes, pool.cleanup.cu_stream())
            })?;
            pool.idle.get_mut().unwrap().push(Slot { pointer, ready });
        }
        pool.cleanup
            .synchronize()
            .map_err(|error| operation("prepare CUDA snapshot slots", error))?;
        Ok(Some(Arc::new(pool)))
    }

    pub(crate) fn accepts(&self, bytes: usize) -> bool {
        (1..=self.slot_bytes).contains(&bytes)
    }

    pub(crate) fn stage(
        self: &Arc<Self>,
        source: u64,
        bytes: usize,
        stream: u64,
        reservation: Reservation,
    ) -> Result<Option<Snapshot>, BackendError> {
        debug_assert!(self.accepts(bytes));
        let Some(slot) = self.idle.lock().unwrap().pop() else {
            return Ok(None);
        };
        let stream = stream as sys::CUstream;
        // The caller validated the capture state and bound the device context.
        let posted = check("copy CUDA send snapshot", unsafe {
            sys::cuMemcpyDtoDAsync_v2(slot.pointer, source, bytes, stream)
        })
        .and_then(|()| {
            check("record CUDA send snapshot", unsafe {
                sys::cuEventRecord(slot.ready.cu_event(), stream)
            })
        });
        if let Err(error) = posted {
            // The copy may already be in the producer stream. Retire the slot
            // on that stream because its event may still describe old work.
            free(slot.pointer, stream, reservation);
            return Err(error);
        }
        Ok(Some(Snapshot {
            pool: self.clone(),
            pending: Some((slot, reservation)),
            bytes,
        }))
    }
}

impl Drop for SnapshotPool {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            for slot in self.idle.get_mut().unwrap().drain(..) {
                // Idle slots have finished readback. During partial
                // construction their allocations are on this same stream.
                let _ = unsafe { sys::cuMemFreeAsync(slot.pointer, self.cleanup.cu_stream()) };
            }
        }
    }
}

pub(crate) struct Snapshot {
    pool: Arc<SnapshotPool>,
    pending: Option<(Slot, Reservation)>,
    bytes: usize,
}

impl Snapshot {
    pub(in crate::peer) fn readback(
        mut self,
        group: &PeerGroup,
        peer: usize,
        dtype: DataType,
    ) -> io::Result<Vec<u8>> {
        let (slot, _) = self.pending.as_ref().expect("live CUDA snapshot");
        let log = profile::direct_log();
        let mut ready = profile::Timer::new(log.is_some());
        ready.measure(|| {
            wait_for_producer(
                &self.pool.context,
                &slot.ready,
                group,
                std::slice::from_ref(&group.links[peer]),
            )
        })?;
        let mut bytes = vec![0; self.bytes];
        let stream = self.pool.readback.cu_stream();
        let mut readback = profile::Timer::new(log.is_some());
        let completed = readback.measure(|| {
            check("read CUDA send snapshot", unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    bytes.as_mut_ptr().cast(),
                    slot.pointer,
                    bytes.len(),
                    stream,
                )
            })
            .and_then(|()| {
                check("complete CUDA send readback", unsafe {
                    sys::cuStreamSynchronize(stream)
                })
            })
        });
        let (slot, reservation) = self.pending.take().expect("live CUDA snapshot");
        if let Err(error) = completed {
            // Failed readback can leave the host destination in use. Retire
            // the device slot on the readback stream and hold the host memory
            // until the driver reports the end of its work.
            let _ = unsafe { sys::cuMemFreeAsync(slot.pointer, stream) };
            let lease = Box::into_raw(Box::new((bytes, reservation)));
            let _ = unsafe {
                sys::cuStreamAddCallback(stream, Some(release_readback), lease.cast(), 0)
            };
            // If callback registration fails, quarantine the destination.
            return Err(device_failure(group, error));
        }
        self.pool.idle.lock().unwrap().push(slot);
        drop(reservation);
        group.live()?;
        if let Some(log) = log {
            profile::record_direct(
                log,
                (group.profile_group(), group.slot(), peer),
                "readback",
                dtype,
                bytes.len(),
                [ready.elapsed(), readback.elapsed(), Duration::ZERO],
            );
        }
        Ok(bytes)
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        if let Some((slot, reservation)) = self.pending.take()
            && self.pool.cleanup.wait(&slot.ready).is_ok()
        {
            // Cancellation retires the slot without waiting for the pending
            // producer on the network thread. This slot never returns to the pool.
            free(slot.pointer, self.pool.cleanup.cu_stream(), reservation);
        }
    }
}

unsafe extern "C" fn release_readback(_: sys::CUstream, _: sys::CUresult, lease: *mut c_void) {
    // The callback only releases host memory and accounting.
    unsafe { drop(Box::from_raw(lease.cast::<(Vec<u8>, Reservation)>())) };
}
