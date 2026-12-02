use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, Weak};
use std::thread;
use std::time::Instant;

use super::{Collective, PeerGroup};
use crate::profile::{self, Phases};

#[cfg(target_os = "linux")]
pub(crate) mod cuda;

pub(super) const QUEUE_DEPTH: usize = 8;
const DEFAULT_STAGING_BYTES: usize = 1024 * 1024 * 1024;
const MAX_IDLE_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
const MAX_IDLE_INPUT_BYTES: usize = 256 * 1024 * 1024;

struct Job {
    sequence: u64,
    operation: Collective,
    input: Input,
    result: SyncSender<io::Result<StagedOutput>>,
    admission: Admission,
    timing: Option<(&'static File, Instant)>,
}

pub(crate) enum Input {
    Host(HostInput),
    #[cfg(target_os = "linux")]
    Cuda(cuda::Staged, plait_collective::ipc::PeerSumType),
}

pub(crate) enum HostInput {
    Fresh(Vec<u8>),
    Cached(Scratch, usize),
}

impl HostInput {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Fresh(bytes) => bytes,
            Self::Cached(buffer, bytes) => &buffer.bytes[..*bytes],
        }
    }
}

impl AsMut<[u8]> for HostInput {
    fn as_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Fresh(bytes) => bytes,
            Self::Cached(buffer, bytes) => &mut buffer.bytes[..*bytes],
        }
    }
}

pub(crate) enum Payload {
    Host(Vec<u8>),
    #[cfg(target_os = "linux")]
    Cuda(cuda::Staged),
}

impl Payload {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Host(bytes) => bytes.len(),
            #[cfg(target_os = "linux")]
            Self::Cuda(staged) => staged.len(),
        }
    }
}

impl Job {
    fn run(self, group: &Weak<PeerGroup>) {
        let Admission { slot, staging } = self.admission;
        drop(slot);
        let timing = self.timing.map(|(log, enqueued)| (log, enqueued.elapsed()));
        let outcome = match group.upgrade() {
            Some(group) => {
                let mut phases = Phases::new(timing.is_some());
                let (bytes, outcome) = match self.input {
                    Input::Host(input) => {
                        let bytes = input.as_slice().len();
                        let result = phases.collective.measure(|| {
                            group.execute_reserved(
                                self.sequence,
                                self.operation,
                                input.as_slice(),
                                &mut phases.wire,
                                &mut phases.fold,
                            )
                        });
                        if result.is_ok() {
                            group
                                .requests
                                .recycle_host_input(input, || !group.is_failed());
                        }
                        (bytes, result.map(Payload::Host))
                    }
                    #[cfg(target_os = "linux")]
                    Input::Cuda(input, dtype) => {
                        let bytes = input.len();
                        if let Err(error) =
                            input.run(&group, self.sequence, self.operation, dtype, &mut phases)
                        {
                            // Publish failure before handing the still-live buffer to cleanup.
                            let _ = self.result.send(Err(error));
                            return;
                        }
                        (bytes, Ok(Payload::Cuda(input)))
                    }
                };
                if let (Ok(_), Some((log, queued))) = (&outcome, timing) {
                    phases.record_async(log, &group, self.sequence, self.operation, bytes, queued);
                }
                outcome
            }
            None => Err(disconnected()),
        };
        let result = outcome.map(|payload| StagedOutput {
            payload,
            _staging: staging,
        });
        let _ = self.result.send(result);
    }
}

pub(crate) struct Dispatcher {
    sender: Mutex<Option<SyncSender<Job>>>,
    pending: Arc<AtomicUsize>,
    staging: Arc<StagingBudget>,
    reuse_host_input: bool,
    #[cfg(target_os = "linux")]
    cuda: Mutex<Option<Arc<cuda::Streams>>>,
}

struct StagingBudget {
    used: Arc<AtomicUsize>,
    limit: usize,
    idle: Mutex<IdleBuffers>,
}

#[derive(Default)]
struct IdleBuffers {
    scratch: Vec<Scratch>,
    input: Vec<Scratch>,
}

#[derive(Clone, Copy)]
enum Cache {
    Scratch,
    Input,
}

impl Cache {
    fn select(self, idle: &mut IdleBuffers) -> &mut Vec<Scratch> {
        match self {
            Self::Scratch => &mut idle.scratch,
            Self::Input => &mut idle.input,
        }
    }

    fn limit(self) -> (usize, usize) {
        match self {
            Self::Scratch => (super::MAX_TCP_STRIPES, MAX_IDLE_SCRATCH_BYTES),
            Self::Input => (QUEUE_DEPTH, MAX_IDLE_INPUT_BYTES),
        }
    }
}

pub(crate) struct Scratch {
    pub(super) bytes: Vec<u8>,
    _charge: Reservation,
}

impl Dispatcher {
    pub(super) fn from_env(staging_ceiling: usize) -> io::Result<Self> {
        let limit = match std::env::var("PLAIT_NCCL_PEER_ASYNC_STAGING_BYTES") {
            Ok(value) => value.parse().map_err(|_| invalid_limit())?,
            Err(std::env::VarError::NotPresent) => DEFAULT_STAGING_BYTES,
            Err(_) => return Err(invalid_limit()),
        };
        Ok(Self::new(limit.min(staging_ceiling)))
    }

    pub(super) fn new(staging_limit: usize) -> Self {
        Self {
            sender: Mutex::new(None),
            pending: Arc::new(AtomicUsize::new(0)),
            staging: Arc::new(StagingBudget {
                used: Arc::new(AtomicUsize::new(0)),
                limit: staging_limit,
                idle: Mutex::new(IdleBuffers::default()),
            }),
            reuse_host_input: std::env::var("PLAIT_NCCL_REUSE_HOST_INPUT").as_deref() == Ok("1"),
            #[cfg(target_os = "linux")]
            cuda: Mutex::new(None),
        }
    }

    #[cfg(feature = "control")]
    pub(super) fn share_staging(&self) -> Self {
        Self {
            sender: Mutex::new(None),
            pending: Arc::new(AtomicUsize::new(0)),
            staging: self.staging.clone(),
            reuse_host_input: self.reuse_host_input,
            #[cfg(target_os = "linux")]
            cuda: Mutex::new(None),
        }
    }

    pub(crate) fn admit(&self, bytes: usize) -> Option<Admission> {
        let slot = Reservation::try_new(&self.pending, 1, QUEUE_DEPTH)?;
        let staging = self.reserve_buffer(bytes)?;
        Some(Admission {
            slot,
            staging: Some(staging),
        })
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn staging_limit(&self) -> usize {
        self.staging.limit
    }

    pub(super) fn reserve_buffer(&self, bytes: usize) -> Option<Reservation> {
        let reserve = || Reservation::try_new(&self.staging.used, bytes, self.staging.limit);
        if let Some(reservation) = reserve() {
            return Some(reservation);
        }
        if bytes > self.staging.limit {
            return None;
        }
        // Leave checked-out buffers with their transfers. Admission may be
        // retried if the short pool lock is held or active work owns the budget.
        let idle = std::mem::take(&mut *self.staging.idle.try_lock().ok()?);
        drop(idle);
        reserve()
    }

    pub(super) fn take_scratch(&self, bytes: usize) -> Option<Scratch> {
        self.take_buffer(bytes, Cache::Scratch)
    }

    pub(crate) fn take_host_input(&self, bytes: usize) -> Option<HostInput> {
        self.take_buffer(bytes, Cache::Input)
            .map(|buffer| HostInput::Cached(buffer, bytes))
    }

    pub(crate) fn can_reuse_host_input(&self, bytes: usize) -> bool {
        self.reuse_host_input && (8 * 1024 * 1024..=64 * 1024 * 1024).contains(&bytes)
    }

    pub(crate) fn recycle_host_input(&self, input: HostInput, can_reuse: impl FnOnce() -> bool) {
        if let HostInput::Cached(buffer, _) = input {
            self.recycle_buffer(buffer, Cache::Input, can_reuse);
        }
    }

    fn take_buffer(&self, bytes: usize, cache: Cache) -> Option<Scratch> {
        let unused = {
            let mut idle = self.staging.idle.lock().unwrap();
            let buffers = cache.select(&mut idle);
            let fit = buffers
                .iter()
                .enumerate()
                .filter(|(_, buffer)| buffer.bytes.len() >= bytes)
                .min_by_key(|(_, buffer)| buffer.bytes.len())
                .map(|(index, _)| index);
            if let Some(index) = fit {
                return Some(buffers.swap_remove(index));
            }
            // The idle allocations are all too small for this request.
            std::mem::take(buffers)
        };
        drop(unused);
        let charge = Reservation::try_new(&self.staging.used, bytes, self.staging.limit)?;
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).ok()?;
        data.resize(bytes, 0);
        Some(Scratch {
            bytes: data,
            _charge: charge,
        })
    }

    pub(super) fn recycle_scratch(&self, buffer: Scratch, can_reuse: impl FnOnce() -> bool) {
        self.recycle_buffer(buffer, Cache::Scratch, can_reuse);
    }

    fn recycle_buffer(&self, buffer: Scratch, cache: Cache, can_reuse: impl FnOnce() -> bool) {
        let mut idle = self.staging.idle.lock().unwrap();
        let buffers = cache.select(&mut idle);
        let bytes: usize = buffers.iter().map(|entry| entry.bytes.len()).sum();
        let (count_limit, byte_limit) = cache.limit();
        if can_reuse() && buffers.len() < count_limit && bytes + buffer.bytes.len() <= byte_limit {
            buffers.push(buffer);
        }
    }

    pub(super) fn discard_idle_buffers(&self) {
        let idle = std::mem::take(&mut *self.staging.idle.lock().unwrap());
        drop(idle);
    }

    pub(crate) fn submit(
        group: &Arc<PeerGroup>,
        operation: Collective,
        input: Input,
        admission: Admission,
    ) -> io::Result<Completion> {
        group.live()?;
        let log = profile::async_log();
        let mut sender = group.requests.sender.lock().unwrap();
        if sender.is_none() {
            let (tx, rx) = sync_channel::<Job>(QUEUE_DEPTH);
            let weak = Arc::downgrade(group);
            thread::Builder::new()
                .name("plait-peer-collectives".into())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        job.run(&weak);
                    }
                })?;
            *sender = Some(tx);
        }
        let (result, receiver) = sync_channel(1);
        let sender = sender.as_ref().expect("collective queue started");
        group.reserve(|sequence| {
            sender
                .try_send(Job {
                    sequence,
                    operation,
                    input,
                    result,
                    admission,
                    timing: log.map(|log| (log, Instant::now())),
                })
                .map_err(|error| match error {
                    TrySendError::Full(_) => {
                        io::Error::new(io::ErrorKind::WouldBlock, "peer collective queue is full")
                    }
                    TrySendError::Disconnected(_) => disconnected(),
                })
        })?;
        Ok(Completion {
            receiver,
            result: None,
        })
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn cuda_streams(
        &self,
        context: Arc<cudarc::driver::CudaContext>,
    ) -> Result<Option<Arc<cuda::Streams>>, crate::BackendError> {
        let mut streams = self.cuda.lock().unwrap();
        if let Some(streams) = &*streams {
            return Ok(Some(streams.clone()));
        }
        let created = cuda::Streams::new(context)?.map(Arc::new);
        *streams = created.clone();
        Ok(created)
    }
}

pub(crate) struct Admission {
    slot: Reservation,
    staging: Option<Reservation>,
}

impl Admission {
    #[cfg(target_os = "linux")]
    pub(crate) fn take_staging(&mut self) -> Reservation {
        self.staging.take().expect("admitted collective staging")
    }
}

pub(crate) struct Reservation {
    used: Arc<AtomicUsize>,
    count: usize,
}

impl Reservation {
    fn try_new(used: &Arc<AtomicUsize>, count: usize, limit: usize) -> Option<Self> {
        used.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
            used.checked_add(count).filter(|&next| next <= limit)
        })
        .ok()?;
        Some(Self {
            used: Arc::clone(used),
            count,
        })
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.used.fetch_sub(self.count, Ordering::Relaxed);
    }
}

fn invalid_limit() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "PLAIT_NCCL_PEER_ASYNC_STAGING_BYTES must be a nonnegative byte count",
    )
}

pub(crate) struct Completion {
    receiver: Receiver<io::Result<StagedOutput>>,
    result: Option<io::Result<StagedOutput>>,
}

pub(crate) struct StagedOutput {
    pub(crate) payload: Payload,
    // Held by the channel, then by whoever copies or drops these bytes.
    _staging: Option<Reservation>,
}

impl Completion {
    pub(crate) fn ready(&mut self) -> bool {
        if self.result.is_none() {
            self.result = match self.receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Disconnected) => Some(Err(disconnected())),
                Err(TryRecvError::Empty) => None,
            };
        }
        self.result.is_some()
    }

    pub(crate) fn wait(self) -> io::Result<StagedOutput> {
        self.result
            .unwrap_or_else(|| self.receiver.recv().unwrap_or_else(|_| Err(disconnected())))
    }
}

fn disconnected() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "peer collective worker closed")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_admission_evicts_idle_scratch_only() {
        let dispatcher = Dispatcher::new(24);
        let mut buffer = dispatcher.take_scratch(12).unwrap();
        buffer.bytes[0] = 37;
        assert!(dispatcher.admit(24).is_none());

        dispatcher.recycle_scratch(buffer, || true);
        let buffer = dispatcher.take_scratch(8).unwrap();
        assert_eq!(buffer.bytes[0], 37);
        dispatcher.recycle_scratch(buffer, || true);
        assert!(dispatcher.admit(25).is_none());
        assert_eq!(dispatcher.staging.used.load(Ordering::Relaxed), 12);

        let admission = dispatcher.admit(24).unwrap();
        assert!(dispatcher.staging.idle.lock().unwrap().scratch.is_empty());
        assert_eq!(dispatcher.staging.used.load(Ordering::Relaxed), 24);
        drop(admission);
        assert_eq!(dispatcher.staging.used.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn cached_input_and_live_output_each_keep_their_charge() {
        let dispatcher = Dispatcher::new(24);
        let output = dispatcher.admit(12).unwrap();
        let Some(HostInput::Cached(mut buffer, 12)) = dispatcher.take_host_input(12) else {
            panic!("source cache did not get its reservation");
        };
        buffer.bytes[0] = 41;
        assert!(dispatcher.reserve_buffer(1).is_none());
        dispatcher.recycle_buffer(buffer, Cache::Input, || true);
        let Some(HostInput::Cached(buffer, 12)) = dispatcher.take_host_input(12) else {
            panic!("the charged idle source should be reusable with a live output");
        };
        assert_eq!(buffer.bytes[0], 41);
        dispatcher.recycle_buffer(buffer, Cache::Input, || true);
        assert!(dispatcher.admit(24).is_none());
        assert_eq!(dispatcher.staging.used.load(Ordering::Relaxed), 12);
        drop(output);
        assert!(dispatcher.admit(24).is_some());
    }

    #[cfg(feature = "control")]
    #[test]
    fn staging_scopes_share_scratch_pressure_and_release() {
        let tensor = Dispatcher::new(16);
        let pipeline = tensor.share_staging();
        let idle = tensor.take_scratch(6).unwrap();
        let active = tensor.take_scratch(6).unwrap();
        tensor.recycle_scratch(idle, || true);

        let admission = pipeline.admit(10).unwrap();
        assert_eq!(tensor.staging.used.load(Ordering::Relaxed), 16);
        assert!(pipeline.take_scratch(1).is_none());
        drop(admission);

        tensor.recycle_scratch(active, || true);
        let stopped = tensor.take_scratch(3).unwrap();
        let other = tensor.take_scratch(2).unwrap();
        tensor.recycle_scratch(other, || true);
        pipeline.discard_idle_buffers();
        tensor.recycle_scratch(stopped, || false);
        assert_eq!(pipeline.staging.used.load(Ordering::Relaxed), 0);
    }
}
