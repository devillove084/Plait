//! A process-shared lane for small collectives in one Linux memory namespace.

use std::cell::UnsafeCell;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use plait_core::NodeId;

use super::{Link, PeerGroup, frame, gpu, requests, try_local_setup};
use crate::BackendError;
use crate::profile::Timer;

pub(super) const SLOT_BYTES: usize = 64 * 1024;
const MIN_CUDA_HOST_BYTES: usize = 256 * 1024;
const MAX_SLOT_BYTES: usize = 64 * 1024 * 1024;
const MAX_PEERS: usize = 16;
const BANKS: usize = 2;
const OFFER_BYTES: usize = 24;
const SEALS: libc::c_int = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
const FAILURE_POLL_INTERVAL: Duration = Duration::from_millis(2);

pub(super) fn slot_bytes(enabled: bool) -> io::Result<usize> {
    let value = enabled
        .then(|| std::env::var_os("PLAIT_NCCL_LOCAL_SHM_BYTES"))
        .flatten();
    let Some(value) = value else {
        return Ok(SLOT_BYTES);
    };
    value
        .to_str()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|bytes| (SLOT_BYTES..=MAX_SLOT_BYTES).contains(bytes) && bytes % SLOT_BYTES == 0)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "PLAIT_NCCL_LOCAL_SHM_BYTES must be 64 KiB to 64 MiB, in multiples of 65536 bytes",
            )
        })
}

#[repr(C, align(64))]
struct Mailbox {
    published: [AtomicU64; BANKS],
    reduced: [AtomicU64; BANKS],
    descriptor: [UnsafeCell<Proposal>; BANKS],
}

#[derive(Copy, Clone)]
#[repr(C)]
struct Proposal {
    descriptor: [u8; 24],
    route: u8,
}

#[derive(Copy, Clone, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Route {
    Tcp,
    Shared,
    Device,
    DeviceEarlyInput,
}

#[repr(C, align(64))]
struct Header {
    nonce: [u8; 16],
    event: AtomicU32,
    aborted: AtomicU32,
    mailboxes: [Mailbox; MAX_PEERS],
}

pub(super) struct Arena {
    mapping: NonNull<Header>,
    size: usize,
    peers: usize,
    slot: usize,
    cuda: Option<gpu::PinnedHost>,
    _staging: requests::Reservation,
}

// SAFETY: PeerGroup serializes collective execution for its slot. Payloads and
// descriptors are published with release/acquire; abort can touch only atomics.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    pub(super) fn negotiate(
        slot: usize,
        links: &[Option<Link>],
        timeout: Duration,
        dispatcher: &requests::Dispatcher,
        slot_bytes: usize,
    ) -> io::Result<Option<Self>> {
        let peers = links.len();
        if !(2..=MAX_PEERS).contains(&peers) {
            return Ok(None);
        }
        let size = size_of::<Header>() + peers * BANKS * slot_bytes;
        let mut staging = dispatcher.reserve_buffer(size.div_ceil(peers));
        // Slot zero publishes an anonymous file descriptor at initialization.
        // All members exchange equal offers and retain independent mappings.
        let mut offer = [0; OFFER_BYTES];
        let mut local = None;
        if slot == 0
            && let Some(reservation) = staging.take()
        {
            if let Some((arena, file, nonce)) = try_local_setup(
                slot,
                "arena creation",
                Self::create(slot, peers, size, reservation),
            ) {
                offer[..4].copy_from_slice(&std::process::id().to_le_bytes());
                offer[4..8].copy_from_slice(&file.as_raw_fd().to_le_bytes());
                offer[8..].copy_from_slice(&nonce);
                local = Some((arena, Some(file)));
            }
        }
        let offers = exchange(links, &offer, *b"PLAIT-PEER-LOCAL-OFFER-1", timeout)?;
        if slot != 0
            && let Some(reservation) = staging
        {
            let offer = &offers[0];
            let pid = u32::from_le_bytes(offer[..4].try_into().unwrap());
            let fd = i32::from_le_bytes(offer[4..8].try_into().unwrap());
            let nonce: [u8; 16] = offer[8..].try_into().unwrap();
            if pid != 0
                && let Some(arena) = try_local_setup(
                    slot,
                    "arena import",
                    OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(format!("/proc/{pid}/fd/{fd}"))
                        .and_then(|file| {
                            Self::import(&file, slot, peers, size, nonce, reservation)
                        }),
                )
            {
                local = Some((arena, None));
            }
        }
        let readiness = [u8::from(local.is_some())];
        let confirmations = exchange(links, &readiness, *b"PLAIT-PEER-LOCAL-READY-1", timeout)?;
        if links
            .iter()
            .zip(confirmations)
            .any(|(link, ack)| link.is_some() && ack != [1])
        {
            return Ok(None);
        }
        Ok(local.map(|(arena, _file)| arena))
    }

    fn create(
        slot: usize,
        peers: usize,
        size: usize,
        staging: requests::Reservation,
    ) -> io::Result<(Self, File, [u8; 16])> {
        // SAFETY: the name is a static C string and the returned fd is owned.
        let fd = unsafe {
            libc::memfd_create(
                c"plait-peer-arena".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        if unsafe { libc::fchmod(fd, 0o600) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let allocation = unsafe { libc::posix_fallocate(fd, 0, size as libc::off_t) };
        if allocation != 0 {
            return Err(io::Error::from_raw_os_error(allocation));
        }
        if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, SEALS) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let arena = Self::map(&file, slot, peers, size, staging)?;
        let nonce = *NodeId::random().as_bytes();
        // SAFETY: no peer can open the file before the offer is sent.
        unsafe {
            arena.mapping.as_ptr().write(Header {
                nonce,
                event: AtomicU32::new(0),
                aborted: AtomicU32::new(0),
                mailboxes: std::array::from_fn(|_| Mailbox {
                    published: std::array::from_fn(|_| AtomicU64::new(0)),
                    reduced: std::array::from_fn(|_| AtomicU64::new(0)),
                    descriptor: std::array::from_fn(|_| {
                        UnsafeCell::new(Proposal {
                            descriptor: [0; 24],
                            route: Route::Tcp as u8,
                        })
                    }),
                }),
            });
        }
        Ok((arena, file, nonce))
    }

    fn import(
        file: &File,
        slot: usize,
        peers: usize,
        size: usize,
        nonce: [u8; 16],
        staging: requests::Reservation,
    ) -> io::Result<Self> {
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || seals & SEALS != SEALS || file.metadata()?.len() != size as u64 {
            return Err(io::Error::other("invalid local collective arena"));
        }
        let arena = Self::map(file, slot, peers, size, staging)?;
        if arena.header().nonce != nonce {
            return Err(io::Error::other(
                "local collective arena does not match its offer",
            ));
        }
        Ok(arena)
    }

    fn map(
        file: &File,
        slot: usize,
        peers: usize,
        size: usize,
        staging: requests::Reservation,
    ) -> io::Result<Self> {
        // SAFETY: the sealed fd owns size initialized bytes. The mapping and
        // header alignment are guaranteed by mmap page alignment.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mapping = NonNull::new(raw.cast()).expect("non-null mmap");
        Ok(Self {
            mapping,
            size,
            peers,
            slot,
            cuda: None,
            _staging: staging,
        })
    }

    fn header(&self) -> &Header {
        // SAFETY: the mapping outlives self and its header was initialized at creation.
        unsafe { self.mapping.as_ref() }
    }

    fn payload(&self, bank: usize, slot: usize) -> *mut u8 {
        // SAFETY: both indices are bounded by the negotiated layout.
        unsafe {
            self.mapping
                .as_ptr()
                .cast::<u8>()
                .add(self.payload_offset(bank, slot))
        }
    }

    fn payload_offset(&self, bank: usize, slot: usize) -> usize {
        size_of::<Header>() + (bank * self.peers + slot) * self.slot_bytes()
    }

    pub(super) fn negotiate_cuda(
        slot: usize,
        links: &[Option<Link>],
        timeout: Duration,
        dispatcher: &requests::Dispatcher,
        slot_bytes: usize,
        device: Option<&gpu::Device>,
    ) -> io::Result<Option<Self>> {
        let context = match device {
            Some(gpu::Device::Cuda(_, context)) => Some(context),
            _ => None,
        };
        let flags = exchange(
            links,
            &[u8::from(context.is_some())],
            *b"PLAIT-PEER-PIN-OFFER---1",
            timeout,
        )?;
        let Some(context) = context.filter(|_| flags[1 - slot] == [1]) else {
            return Ok(None);
        };
        let Some(mut arena) = Self::negotiate(slot, links, timeout, dispatcher, slot_bytes)? else {
            return Ok(None);
        };
        // SAFETY: the registration lives inside arena and drops before munmap.
        arena.cuda = try_local_setup(slot, "CUDA host registration", unsafe {
            gpu::PinnedHost::new(context.clone(), arena.mapping.as_ptr() as usize, arena.size)
        });
        let flags = exchange(
            links,
            &[u8::from(arena.cuda.is_some())],
            *b"PLAIT-PEER-PIN-READY---1",
            timeout,
        )?;
        Ok((arena.cuda.is_some() && flags[1 - slot] == [1]).then_some(arena))
    }

    pub(super) fn has_cuda(&self) -> bool {
        self.cuda.is_some()
    }

    pub(super) fn supports_cuda(&self, bytes: usize) -> bool {
        self.has_cuda() && (MIN_CUDA_HOST_BYTES..=self.slot_bytes()).contains(&bytes)
    }

    pub(super) fn stage_cuda(
        &self,
        bank: usize,
        buffers: gpu::Buffers,
    ) -> Result<(), BackendError> {
        self.cuda
            .as_ref()
            .expect("registered host arena")
            .publish(self.payload_offset(bank, self.slot), buffers)
    }

    pub(super) fn fold_cuda(&self, bank: usize, buffers: gpu::Buffers) -> Result<(), BackendError> {
        self.cuda.as_ref().expect("registered host arena").fold(
            self.payload_offset(bank, 1 - self.slot),
            self.slot,
            buffers,
        )
    }

    pub(super) fn slot_bytes(&self) -> usize {
        (self.size - size_of::<Header>()) / (self.peers * BANKS)
    }

    pub(super) fn abort(&self) {
        self.header().aborted.store(1, Ordering::Release);
        self.wake();
    }

    pub(super) fn failed(&self) -> bool {
        self.header().aborted.load(Ordering::Acquire) != 0
    }

    fn wake(&self) {
        let event = &self.header().event;
        event.fetch_add(1, Ordering::Release);
        // SAFETY: a naturally aligned shared futex word lives in the mapping.
        unsafe {
            libc::syscall(libc::SYS_futex, event.as_ptr(), libc::FUTEX_WAKE, i32::MAX);
        }
    }

    pub(super) fn run(
        &self,
        group: &PeerGroup,
        sequence: u64,
        descriptor: [u8; 24],
        input: Option<&[u8]>,
        fold: impl FnOnce(&[&[u8]]) -> Vec<u8>,
        wire: &mut Timer,
        reduce: &mut Timer,
    ) -> io::Result<Option<Vec<u8>>> {
        let proposal = if input.is_some() {
            Route::Shared
        } else {
            Route::Tcp
        };
        let (bank, route) = self.arrive(group, sequence, descriptor, proposal, input, wire)?;
        if route != Route::Shared {
            return Ok(None);
        }
        let bytes = input.expect("shared route requires local data").len();
        Ok(Some(reduce.measure(|| {
            let mut slices = [&[][..]; MAX_PEERS];
            for (slot, slice) in slices[..self.peers].iter_mut().enumerate() {
                // SAFETY: the ready barrier still protects this bank during fold.
                *slice = unsafe { std::slice::from_raw_parts(self.payload(bank, slot), bytes) };
            }
            fold(&slices[..self.peers])
        })))
    }

    pub(super) fn bank(sequence: u64) -> usize {
        (sequence % BANKS as u64) as usize
    }

    pub(super) fn arrive(
        &self,
        group: &PeerGroup,
        sequence: u64,
        descriptor: [u8; 24],
        proposal: Route,
        input: Option<&[u8]>,
        wire: &mut Timer,
    ) -> io::Result<(usize, Route)> {
        if input.is_some_and(|input| input.len() > self.slot_bytes()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "local collective input too large",
            ));
        }
        let bank = Self::bank(sequence);
        let generation = sequence + 1;
        let header = self.header();
        let lane = &header.mailboxes[self.slot];
        wire.measure(|| {
            // SAFETY: a process writes only its current slot. A bank is reused
            // only after all peers published into the other bank, which they
            // cannot do until their previous reads of this bank have finished.
            unsafe {
                lane.descriptor[bank].get().write(Proposal {
                    descriptor,
                    route: proposal as u8,
                });
                if let Some(input) = input {
                    self.payload(bank, self.slot)
                        .copy_from_nonoverlapping(input.as_ptr(), input.len());
                }
            }
            lane.published[bank].store(generation, Ordering::Release);
            self.wake();
            self.wait_for(group, |mailboxes| {
                Ok(mailboxes
                    .iter()
                    .all(|lane| lane.published[bank].load(Ordering::Acquire) >= generation))
            })?;
            let mut route = proposal;
            for lane in &header.mailboxes[..self.peers] {
                // SAFETY: all descriptors in this bank are published.
                let other = unsafe { *lane.descriptor[bank].get() };
                if other.descriptor != descriptor {
                    return Err(io::Error::other(
                        "local peers submitted different collective descriptors",
                    ));
                }
                if other.route != proposal as u8 {
                    route = Route::Tcp;
                }
            }
            Ok((bank, route))
        })
    }

    pub(super) fn collect_reduced(
        &self,
        group: &PeerGroup,
        sequence: u64,
        first: usize,
        when_ready: bool,
        mut copy: impl FnMut(usize) -> io::Result<()>,
    ) -> io::Result<()> {
        let bank = Self::bank(sequence);
        let generation = sequence + 1;
        self.header().mailboxes[self.slot].reduced[bank].store(generation, Ordering::Release);
        self.wake();
        let ready = |lane: &Mailbox| lane.reduced[bank].load(Ordering::Acquire) >= generation;
        let rotation = || (0..self.peers).map(|step| (first + step) % self.peers);
        if !when_ready {
            self.wait_for(group, |mailboxes| Ok(mailboxes.iter().all(ready)))?;
            group.live()?;
            return rotation().try_for_each(copy);
        }

        // Keep the staggered source order so receivers do not all read
        // from the first owner that finishes. A ready prefix may still
        // overlap other owners' reductions. Bank reuse waits for all reads.
        let mut sources = rotation().peekable();
        self.wait_for(group, |mailboxes| {
            while let Some(&peer) = sources.peek() {
                if !ready(&mailboxes[peer]) {
                    return Ok(false);
                }
                group.live()?;
                copy(peer)?;
                sources.next();
            }
            Ok(true)
        })
    }

    fn wait_for(
        &self,
        group: &PeerGroup,
        mut advance: impl FnMut(&[Mailbox]) -> io::Result<bool>,
    ) -> io::Result<()> {
        let header = self.header();
        let end = Instant::now()
            .checked_add(group.timeout)
            .ok_or_else(|| io::Error::other("local collective timeout overflow"))?;
        loop {
            let event = header.event.load(Ordering::Acquire);
            if self.failed() {
                return Err(io::Error::other("local peer communicator has failed"));
            }
            if advance(&header.mailboxes[..self.peers])? {
                return Ok(());
            }
            let time = end.saturating_duration_since(Instant::now());
            if time.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "local peer collective exchange",
                ));
            }
            let time = time.min(FAILURE_POLL_INTERVAL);
            let timeout = libc::timespec {
                tv_sec: time.as_secs().try_into().unwrap_or(libc::time_t::MAX),
                tv_nsec: time.subsec_nanos().into(),
            };
            // SAFETY: use the shared futex variant; event values close lost wakeups.
            let status = unsafe {
                libc::syscall(
                    libc::SYS_futex,
                    header.event.as_ptr(),
                    libc::FUTEX_WAIT,
                    event,
                    &timeout,
                )
            };
            if status < 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(libc::ETIMEDOUT) {
                    check_peer_connections(&group.links)?;
                }
                if !matches!(
                    error.raw_os_error(),
                    Some(libc::EAGAIN | libc::EINTR | libc::ETIMEDOUT)
                ) {
                    return Err(error);
                }
            }
        }
    }
}

pub(super) fn check_peer_connections(links: &[Option<Link>]) -> io::Result<()> {
    let mut fds = [libc::pollfd {
        fd: -1,
        events: libc::POLLRDHUP,
        revents: 0,
    }; MAX_PEERS];
    for (fd, link) in fds.iter_mut().zip(links.iter().flatten()) {
        fd.fd = link.collective.as_raw_fd();
    }
    // SAFETY: the sockets and the poll array outlive the zero-timeout poll.
    if unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, 0) } < 0 {
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    let disconnected = libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;
    if fds.iter().any(|fd| fd.revents & disconnected != 0) {
        return Err(io::Error::new(
            io::ErrorKind::ConnectionAborted,
            "local peer connection closed",
        ));
    }
    Ok(())
}

pub(super) fn watch_early_input(group: &std::sync::Arc<PeerGroup>) -> io::Result<()> {
    let sockets = group
        .links
        .iter()
        .flatten()
        .map(|link| link.collective.try_clone())
        .collect::<io::Result<Vec<_>>>()?;
    let group = std::sync::Arc::downgrade(group);
    std::thread::Builder::new()
        .name("plait-cuda-input-watch".into())
        .spawn(move || {
            let mut fds: Vec<_> = sockets
                .iter()
                .map(|socket| libc::pollfd {
                    fd: socket.as_raw_fd(),
                    events: libc::POLLRDHUP,
                    revents: 0,
                })
                .collect();
            loop {
                // SAFETY: the sockets remain open during poll. Shutdown on
                // group drop wakes the poll even though it owns socket clones.
                let result = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, -1) };
                if result >= 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                    break;
                }
            }
            if let Some(group) = group.upgrade() {
                group.fail(plait_core::group::GroupFault::Transport);
            }
        })
        .map(|_| ())
}

impl Drop for Arena {
    fn drop(&mut self) {
        drop(self.cuda.take());
        // SAFETY: the mapping is owned by this value.
        unsafe { libc::munmap(self.mapping.as_ptr().cast(), self.size) };
    }
}

pub(super) fn exchange<const N: usize>(
    links: &[Option<Link>],
    own: &[u8; N],
    header: [u8; 24],
    timeout: Duration,
) -> io::Result<Vec<[u8; N]>> {
    let mut received = vec![[0; N]; links.len()];
    frame::exchange_all(
        links
            .iter()
            .zip(&mut received)
            .enumerate()
            .filter_map(|(slot, (link, response))| {
                Some((
                    slot,
                    &link.as_ref()?.collective,
                    own.as_slice(),
                    response.as_mut_slice(),
                ))
            }),
        &header,
        timeout,
        &mut Timer::new(false),
        None,
    )?;
    Ok(received)
}
