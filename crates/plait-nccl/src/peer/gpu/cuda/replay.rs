use std::ffi::c_void;
use std::io;
use std::ptr::{NonNull, null_mut};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Duration;

use cudarc::driver::{CudaContext, DriverError, sys};
use plait_collective::ipc::{
    PEER_REPLAY_CONTROL_BYTES, PEER_REPLAY_MAX_BYTES, PeerGatherLaunch, PeerReplayLaunch,
    PeerSumKernel, PeerSumType,
};

use super::{Buffers, MAX_PEERS, Mapping, check, device_error};
use crate::BackendError;

pub(in crate::peer::gpu) const WINDOW_BYTES: usize =
    PEER_REPLAY_CONTROL_BYTES + 2 * PEER_REPLAY_MAX_BYTES;

// The replay CTA descriptors occupy the start of the control page.
const GATHER_SIGNALS_OFFSET: usize = PEER_REPLAY_CONTROL_BYTES - 128;

struct StatusPage {
    context: Arc<CudaContext>,
    host: NonNull<AtomicU32>,
    device: u64,
}

// SAFETY: the pointer owns aligned, mapped host storage. The host updates
// word 0 and the device reports a failure in word 1 through system-scope stores.
unsafe impl Send for StatusPage {}
// SAFETY: host accesses to the mapped words are atomic.
unsafe impl Sync for StatusPage {}

impl StatusPage {
    fn new(context: Arc<CudaContext>) -> Result<Self, BackendError> {
        context
            .bind_to_thread()
            .map_err(|error| device_error("bind replay context", error.0))?;
        let mut raw: *mut c_void = null_mut();
        check("allocate mapped replay status", unsafe {
            sys::cuMemHostAlloc(
                &mut raw,
                2 * size_of::<AtomicU32>(),
                sys::CU_MEMHOSTALLOC_DEVICEMAP,
            )
        })?;
        let host = NonNull::new(raw.cast::<AtomicU32>()).expect("CUDA allocated mapped status");
        unsafe {
            host.as_ptr().write(AtomicU32::new(0));
            host.as_ptr().add(1).write(AtomicU32::new(0));
        }
        let mut page = Self {
            context,
            host,
            device: 0,
        };
        check("map replay status", unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut page.device, raw, 0)
        })?;
        Ok(page)
    }

    fn cancel(&self) {
        unsafe { self.host.as_ref() }.store(1, Ordering::Release);
    }

    fn failed(&self) -> bool {
        unsafe { &*self.host.as_ptr().add(1) }.load(Ordering::Acquire) != 0
    }
}

impl Drop for StatusPage {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            let _ = unsafe { sys::cuMemFreeHost(self.host.as_ptr().cast()) };
        }
    }
}

struct Resources {
    status: StatusPage,
    kernel: Arc<PeerSumKernel>,
    _regions: Arc<[Box<dyn Mapping>]>,
}

static RECLAIM: OnceLock<io::Result<mpsc::Sender<Arc<Resources>>>> = OnceLock::new();

fn start_reclaimer() -> io::Result<()> {
    RECLAIM
        .get_or_init(|| {
            let (send, receive) = mpsc::channel();
            std::thread::Builder::new()
                .name("plait-cuda-graph-reclaim".to_owned())
                .spawn(move || receive.into_iter().for_each(drop))?;
            Ok(send)
        })
        .as_ref()
        .map(|_| ())
        .map_err(|error| io::Error::other(error.to_string()))
}

unsafe extern "C" fn reclaim_resources(raw: *mut c_void) {
    // CUDA user-object destructors cannot call the CUDA API. Transfer
    // ownership to the normal thread that can unmap memory and unload modules.
    let resources = *unsafe { Box::from_raw(raw.cast::<Arc<Resources>>()) };
    let queue = RECLAIM.get().and_then(|queue| queue.as_ref().ok());
    if let Some(queue) = queue {
        if let Err(error) = queue.send(resources) {
            std::mem::forget(error.0);
        }
    } else {
        std::mem::forget(resources);
    }
}

pub(in crate::peer::gpu) struct Replay {
    resources: Arc<Resources>,
    user_object: sys::CUuserObject,
    addresses: [u64; MAX_PEERS],
    world: usize,
    slot: i32,
    timeout_ns: u64,
    early_gather: bool,
}

// SAFETY: the CUDA user object is retained by graph handles independently
// of the calling thread. The replay object keeps its initial reference.
unsafe impl Send for Replay {}
// SAFETY: launches refer to immutable addresses and CUDA owns graph mutation.
unsafe impl Sync for Replay {}

impl Replay {
    pub(super) fn new(
        context: Arc<CudaContext>,
        kernel: Arc<PeerSumKernel>,
        regions: Arc<[Box<dyn Mapping>]>,
        slot: usize,
        legacy_bytes: usize,
        timeout: Duration,
        early_gather: bool,
    ) -> io::Result<Self> {
        start_reclaimer()?;
        let mut addresses = [0; MAX_PEERS];
        let world = regions.len();
        for (address, region) in addresses.iter_mut().zip(regions.iter()) {
            *address = region.address() + legacy_bytes as u64;
        }
        let status = StatusPage::new(context).map_err(io::Error::other)?;
        let resources = Arc::new(Resources {
            status,
            kernel,
            _regions: regions,
        });
        let retained = Box::into_raw(Box::new(resources.clone()));
        let mut user_object = null_mut();
        let result = unsafe {
            sys::cuUserObjectCreate(
                &mut user_object,
                retained.cast(),
                Some(reclaim_resources),
                1,
                sys::CUuserObject_flags::CU_USER_OBJECT_NO_DESTRUCTOR_SYNC as u32,
            )
        };
        if let Err(error) = check("create replay graph resource lease", result) {
            drop(unsafe { Box::from_raw(retained) });
            return Err(io::Error::other(error));
        }
        Ok(Self {
            resources,
            user_object,
            addresses,
            world,
            slot: slot as i32,
            timeout_ns: timeout.as_nanos().min(u128::from(u64::MAX)) as u64,
            early_gather,
        })
    }

    pub(in crate::peer::gpu) fn capture(
        &self,
        dtype: Option<PeerSumType>,
        buffers: Buffers,
    ) -> Result<bool, BackendError> {
        if buffers.stream == 0 {
            return Ok(false);
        }
        let stream = buffers.stream as sys::CUstream;
        self.resources
            .status
            .context
            .bind_to_thread()
            .map_err(|error| device_error("bind replay context", error.0))?;
        let mut mode = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let mut graph = null_mut();
        check("query CUDA replay capture", unsafe {
            sys::cuStreamGetCaptureInfo_v3(
                stream,
                &mut mode,
                null_mut(),
                &mut graph,
                null_mut(),
                null_mut(),
                null_mut(),
            )
        })?;
        if mode == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Ok(false);
        }
        if mode != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE {
            return Err(BackendError::Operation(
                "CUDA capture is invalidated".into(),
            ));
        }
        let dtype = dtype
            .filter(|_| (1..=PEER_REPLAY_MAX_BYTES).contains(&buffers.bytes))
            .ok_or_else(|| {
                BackendError::Operation("collective outside CUDA replay support".into())
            })?;
        check("retain CUDA replay mappings", unsafe {
            sys::cuGraphRetainUserObject(graph, self.user_object, 1, 0)
        })?;
        let width = if matches!(dtype, PeerSumType::Float32) {
            4
        } else {
            2
        };
        let launch = PeerReplayLaunch {
            regions: &self.addresses[..self.world],
            slot: self.slot,
            input: buffers.input,
            output: buffers.output,
            count: (buffers.bytes / width) as i32,
            status: self.resources.status.device,
            stream,
            timeout_ns: self.timeout_ns,
        };
        // SAFETY: the graph lease retains the kernel, status and all peer
        // mappings through its last replay. The caller owns both tensors.
        unsafe { self.resources.kernel.launch_replay(dtype, launch) }
            .map_err(|DriverError(error)| device_error("capture CUDA peer sum", error))?;
        Ok(true)
    }

    pub(in crate::peer::gpu) fn cancel(&self) {
        self.resources.status.cancel();
    }

    pub(in crate::peer::gpu) fn early_gather(&self) -> bool {
        self.early_gather
    }

    fn gather_signal(&self, peer: usize, bank: usize) -> u64 {
        self.addresses[peer] + (GATHER_SIGNALS_OFFSET + bank * 64) as u64
    }

    pub(in crate::peer::gpu) fn signal_gather(
        &self,
        bank: usize,
        generation: u64,
        stream: u64,
    ) -> Result<(), BackendError> {
        // SAFETY: the lane owns this local signal and drains the producer
        // stream on failure. The input copy is already queued on it.
        unsafe {
            self.resources.kernel.signal_gather(
                self.gather_signal(self.slot as usize, bank),
                generation,
                stream as sys::CUstream,
            )
        }
        .map_err(|DriverError(error)| device_error("publish CUDA gather input", error))
    }

    pub(in crate::peer::gpu) fn enqueue_gather(
        &self,
        bank: usize,
        generation: u64,
        inputs: &[u64],
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        let mut signals = [0; MAX_PEERS];
        for (peer, signal) in signals[..self.world].iter_mut().enumerate() {
            *signal = self.gather_signal(peer, bank);
        }
        // SAFETY: the lane and completion fence hold the mappings and
        // status page until the queued kernel exits.
        unsafe {
            self.resources.kernel.launch_gather(PeerGatherLaunch {
                inputs,
                signals: &signals[..self.world],
                output: buffers.output,
                bytes: buffers.bytes as u32,
                generation,
                status: self.resources.status.device,
                timeout_ns: self.timeout_ns,
                stream: buffers.stream as sys::CUstream,
            })
        }
        .map_err(|DriverError(error)| device_error("enqueue CUDA gather reads", error))
    }

    pub(in crate::peer::gpu) fn failed(&self) -> bool {
        self.resources.status.failed()
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        self.cancel();
        if self.resources.status.context.bind_to_thread().is_ok() {
            let _ = unsafe { sys::cuUserObjectRelease(self.user_object, 1) };
        }
    }
}
