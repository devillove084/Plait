//! Version-scoped device VMM transport for same-host collectives.

use std::io;
use std::ops::Range;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;
use plait_collective::ipc::PeerSumType;
use plait_core::NodeId;

use super::{Link, PeerGroup, local, try_local_setup};
use crate::BackendError;

pub(super) const REPLICATED_BYTES: usize = 256 * 1024;
const MAX_BANK_BYTES: usize = 64 * 1024 * 1024;
const ALIGNMENT: usize = 64 * 1024;
const SHARD_ALIGNMENT: usize = 256;

pub(super) fn bank_bytes(enabled: bool) -> io::Result<usize> {
    let configured = if enabled {
        std::env::var_os("PLAIT_NCCL_LOCAL_IPC_BYTES")
    } else {
        None
    };
    let Some(configured) = configured else {
        return Ok(REPLICATED_BYTES);
    };
    configured
        .to_str()
        .and_then(|bytes| bytes.parse::<usize>().ok())
        .filter(|bytes| {
            (REPLICATED_BYTES..=MAX_BANK_BYTES).contains(bytes) && bytes % ALIGNMENT == 0
        })
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "PLAIT_NCCL_LOCAL_IPC_BYTES must be 256 KiB to 64 MiB, in multiples of 65536 bytes",
            )
        })
}

/// Assign whole transfer units to owners. Only the final unit can be partial.
pub(super) fn shard_ranges(bytes: usize, peers: usize) -> Vec<Range<usize>> {
    let padded = bytes.next_multiple_of(SHARD_ALIGNMENT);
    let mut ranges = super::shard_ranges(padded, SHARD_ALIGNMENT, peers);
    for range in &mut ranges {
        *range = range.start.min(bytes)..range.end.min(bytes);
    }
    ranges
}

const MAX_PEERS: usize = 8;
const TOKEN_BYTES: usize = 16;
const MODE_OFFSET: usize = 2 * TOKEN_BYTES;
const OFFER_BYTES: usize = MODE_OFFSET + 1;

mod ascend;
mod cuda;
mod ppu;
pub(super) use cuda::PinnedHost;

#[derive(Clone)]
pub(super) enum Device {
    Cuda(usize, Arc<CudaContext>),
    Ppu(usize),
    Ascend(usize),
}

#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Mode {
    CudaReadOnly = 1,
    PpuReadWrite = 2,
    // Mode 3 partitioned replay slots into sixteen blocks. The new layout
    // has four blocks, so the two versions cannot share a replay window.
    CudaReadOnlyReplay = 4,
    // Value 5 predates the peer retirement exchange. A mixed-version pair
    // must fall back instead of exporting a device bank it cannot retire.
    AscendReadWrite = 6,
}

impl Mode {
    pub(super) fn description(self) -> &'static str {
        match self {
            Self::CudaReadOnly | Self::CudaReadOnlyReplay => "CUDA VMM",
            Self::PpuReadWrite => "PPU VMM (read/write)",
            Self::AscendReadWrite => "Ascend VMM (read/write)",
        }
    }

    fn allocation_bytes(self, legacy_bytes: usize) -> usize {
        if matches!(self, Self::CudaReadOnlyReplay) {
            legacy_bytes + cuda::REPLAY_WINDOW_BYTES
        } else {
            legacy_bytes
        }
    }
}

trait Mapping: Send + Sync {
    fn address(&self) -> u64;
}

trait Backend: Send + Sync {
    fn mode(&self) -> Mode;
    fn allocate(&self, _bytes: usize) -> io::Result<(Box<dyn Mapping>, OwnedFd)> {
        Err(io::Error::other(
            "device backend does not export POSIX handles",
        ))
    }
    fn import(&self, _fd: OwnedFd, _bytes: usize) -> io::Result<Box<dyn Mapping>> {
        Err(io::Error::other(
            "device backend does not import POSIX handles",
        ))
    }
    fn init_replay(
        &self,
        _regions: Arc<[Box<dyn Mapping>]>,
        _slot: usize,
        _legacy_bytes: usize,
        _timeout: Duration,
    ) -> io::Result<Option<cuda::Replay>> {
        Ok(None)
    }
    fn copy(&self, target: u64, input: u64, bytes: usize, stream: u64) -> Result<(), BackendError>;
    fn wait(&self, stream: u64) -> Result<(), BackendError>;
    fn finish_output(&self, stream: u64, _defer: bool) -> Result<(), BackendError> {
        self.wait(stream)
    }
    fn drain_output(&self) -> Result<(), BackendError> {
        Ok(())
    }
    fn poll_output(&self) -> Result<(), BackendError> {
        Ok(())
    }
    fn reduce(
        &self,
        dtype: PeerSumType,
        count: i32,
        inputs: &[u64],
        buffers: Buffers,
        scratch: Option<Scratch>,
    ) -> Result<(), BackendError>;
}

struct Scratch {
    address: u64,
    bytes: usize,
}

pub(super) struct Lane {
    backend: Box<dyn Backend>,
    regions: Arc<[Box<dyn Mapping>]>,
    replay: Option<cuda::Replay>,
    slot: usize,
    bank_bytes: usize,
    gather_when_ready: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Buffers {
    pub(crate) input: u64,
    pub(crate) output: u64,
    pub(crate) bytes: usize,
    pub(crate) stream: u64,
    pub(crate) wait_for_output: bool,
}

enum Offer {
    Posix(PosixOffer),
    Ascend(ascend::Offer),
}

struct PosixOffer {
    address: [u8; TOKEN_BYTES],
    token: [u8; TOKEN_BYTES],
    socket: UnixDatagram,
    handle: OwnedFd,
    region: Box<dyn Mapping>,
    backend: Box<dyn Backend>,
}

impl Offer {
    fn new(device: Device, timeout: Duration, region_bytes: usize) -> io::Result<Self> {
        let backend: Box<dyn Backend> = match device {
            Device::Cuda(device, context) => Box::new(cuda::Cuda::new(device, context)?),
            Device::Ppu(device) => Box::new(ppu::Ppu::new(device)?),
            Device::Ascend(device) => {
                return Ok(Self::Ascend(ascend::Offer::new(device, region_bytes)?));
            }
        };
        let address = *NodeId::random().as_bytes();
        let token = *NodeId::random().as_bytes();
        let socket = UnixDatagram::bind_addr(&socket_address(&address)?)?;
        socket.set_read_timeout(Some(timeout))?;
        let (region, handle) = backend.allocate(backend.mode().allocation_bytes(region_bytes))?;
        Ok(Self::Posix(PosixOffer {
            address,
            token,
            socket,
            handle,
            region,
            backend,
        }))
    }

    fn mode(&self) -> Mode {
        match self {
            Self::Posix(offer) => offer.backend.mode(),
            Self::Ascend(_) => Mode::AscendReadWrite,
        }
    }

    fn encoded(&self) -> [u8; OFFER_BYTES] {
        let mut encoded = [0; OFFER_BYTES];
        match self {
            Self::Posix(offer) => {
                encoded[..TOKEN_BYTES].copy_from_slice(&offer.address);
                encoded[TOKEN_BYTES..MODE_OFFSET].copy_from_slice(&offer.token);
            }
            Self::Ascend(offer) => offer.encode_identity(&mut encoded[..MODE_OFFSET]),
        }
        encoded[MODE_OFFSET] = self.mode() as u8;
        encoded
    }
}

impl Lane {
    pub(super) fn negotiate(
        slot: usize,
        links: &[Option<Link>],
        timeout: Duration,
        device: Option<Device>,
        bank_bytes: usize,
    ) -> io::Result<Option<Self>> {
        if !(2..=MAX_PEERS).contains(&links.len()) {
            return Ok(None);
        }
        // The authenticated group selects one handle format and access mode
        // before any descriptors are transferred outside its TCP links.
        let local_timeout = timeout.min(Duration::from_millis(500));
        let own = device
            .filter(|device| !matches!(device, Device::Ascend(_)) || links.len() == 2)
            .and_then(|device| {
                try_local_setup(
                    slot,
                    "device offer",
                    Offer::new(device, local_timeout, 2 * bank_bytes),
                )
            });
        let offers = local::exchange(
            links,
            &own.as_ref().map_or([0; OFFER_BYTES], Offer::encoded),
            *b"PLAIT-PEER-DEV-OFFER---1",
            timeout,
        )?;
        let Some(own) = own else {
            return Ok(None);
        };
        let mode = own.mode() as u8;
        if offers
            .iter()
            .enumerate()
            .any(|(peer, entry)| peer != slot && entry[MODE_OFFSET] != mode)
        {
            return Ok(None);
        }
        let lane = match own {
            Offer::Posix(offer) => {
                Self::open_posix(slot, offer, &offers, local_timeout, bank_bytes, timeout)
            }
            Offer::Ascend(offer) => offer.open(slot, links, &offers[1 - slot], bank_bytes, timeout),
        };
        let lane = try_local_setup(slot, "device handle exchange", lane);
        let confirmations = local::exchange(
            links,
            &[u8::from(lane.is_some())],
            *b"PLAIT-PEER-DEV-READY---1",
            timeout,
        )?;
        if confirmations
            .iter()
            .enumerate()
            .any(|(index, ready)| index != slot && *ready != [1])
        {
            return Ok(None);
        }
        Ok(lane)
    }

    fn open_posix(
        slot: usize,
        own: PosixOffer,
        offers: &[[u8; OFFER_BYTES]],
        timeout: Duration,
        bank_bytes: usize,
        group_timeout: Duration,
    ) -> io::Result<Self> {
        let sender = UnixDatagram::unbound()?;
        sender.set_nonblocking(true)?;
        for (index, offer) in offers.iter().enumerate() {
            if index != slot {
                sender.connect_addr(&socket_address(&offer[..TOKEN_BYTES])?)?;
                send_handle(&sender, &own.token, &own.handle)?;
            }
        }
        let mut regions: Vec<Option<Box<dyn Mapping>>> = (0..offers.len()).map(|_| None).collect();
        regions[slot] = Some(own.region);
        let deadline = Instant::now() + timeout;
        for _ in 1..offers.len() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "device peer handle exchange",
                ));
            }
            own.socket.set_read_timeout(Some(remaining))?;
            let (token, handle) = receive_handle(&own.socket)?;
            let peer = offers
                .iter()
                .position(|offer| offer[TOKEN_BYTES..MODE_OFFSET] == token)
                .filter(|&peer| regions[peer].is_none())
                .ok_or_else(|| io::Error::other("unexpected device peer handle"))?;
            let bytes = own.backend.mode().allocation_bytes(2 * bank_bytes);
            regions[peer] = Some(own.backend.import(handle, bytes)?);
        }
        let gather_when_ready = matches!(
            own.backend.mode(),
            Mode::CudaReadOnly | Mode::CudaReadOnlyReplay
        ) && std::env::var_os("PLAIT_NCCL_CUDA_READY_GATHER")
            .is_some_and(|value| value == "1");
        let regions: Arc<[_]> = regions
            .into_iter()
            .map(|region| region.expect("complete device offer"))
            .collect();
        let replay =
            own.backend
                .init_replay(regions.clone(), slot, 2 * bank_bytes, group_timeout)?;
        Ok(Self {
            backend: own.backend,
            regions,
            replay,
            slot,
            bank_bytes,
            gather_when_ready,
        })
    }

    pub(super) fn supports(&self, bytes: usize) -> bool {
        (1..=self.bank_bytes).contains(&bytes)
    }

    pub(super) fn mode(&self) -> Mode {
        self.backend.mode()
    }

    pub(super) fn reduce_sharded(&self, bytes: usize) -> bool {
        bytes > REPLICATED_BYTES && !matches!(self.mode(), Mode::AscendReadWrite)
    }

    pub(super) fn capture_replay(
        &self,
        dtype: Option<PeerSumType>,
        buffers: Buffers,
    ) -> Result<bool, BackendError> {
        self.replay
            .as_ref()
            .map_or(Ok(false), |replay| replay.capture(dtype, buffers))
    }

    pub(super) fn cancel_replay(&self) {
        if let Some(replay) = &self.replay {
            replay.cancel();
        }
    }

    pub(super) fn publish(&self, bank: usize, buffers: Buffers) -> Result<(), BackendError> {
        self.backend.copy(
            self.address(self.slot, bank, 0),
            buffers.input,
            buffers.bytes,
            buffers.stream,
        )?;
        self.backend.wait(buffers.stream)
    }

    pub(super) fn early_gather(&self) -> bool {
        self.replay.as_ref().is_some_and(cuda::Replay::early_gather)
    }

    pub(super) fn publish_gather(
        &self,
        bank: usize,
        generation: u64,
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        self.backend.copy(
            self.address(self.slot, bank, 0),
            buffers.input,
            buffers.bytes,
            buffers.stream,
        )?;
        self.replay
            .as_ref()
            .expect("early gather lane")
            .signal_gather(bank, generation, buffers.stream)
    }

    pub(super) fn enqueue_gather(
        &self,
        bank: usize,
        generation: u64,
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        let mut inputs = [0; MAX_PEERS];
        let inputs = &mut inputs[..self.regions.len()];
        for (peer, input) in inputs.iter_mut().enumerate() {
            *input = self.address(peer, bank, 0);
        }
        self.replay
            .as_ref()
            .expect("early gather lane")
            .enqueue_gather(bank, generation, inputs, buffers)?;
        if buffers.wait_for_output {
            return self.wait(buffers.stream);
        }
        self.backend.finish_output(buffers.stream, true)
    }

    pub(super) fn wait(&self, stream: u64) -> Result<(), BackendError> {
        self.backend.wait(stream)
    }

    fn address(&self, peer: usize, bank: usize, byte_offset: usize) -> u64 {
        self.regions[peer].address() + (bank * self.bank_bytes + byte_offset) as u64
    }

    pub(super) fn fold(
        &self,
        bank: usize,
        dtype: PeerSumType,
        count: i32,
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        self.reduce(bank, dtype, count, 0, buffers, None)?;
        self.finish_output(buffers)
    }

    pub(super) fn all_gather(&self, bank: usize, buffers: Buffers) -> Result<(), BackendError> {
        let peers = self.regions.len();
        // Arrival already confirmed that every input copy has completed.
        // Rotate the first read across lanes, keeping output in slot order.
        for step in 1..=peers {
            let peer = (self.slot + step) % peers;
            if let Err(error) = self.backend.copy(
                buffers.output + (peer * buffers.bytes) as u64,
                self.address(peer, bank, 0),
                buffers.bytes,
                buffers.stream,
            ) {
                // Earlier reads must complete before the group can retire.
                let _ = self.backend.wait(buffers.stream);
                return Err(error);
            }
        }
        self.finish_output(buffers)
    }

    pub(super) fn reduce_shard(
        &self,
        bank: usize,
        dtype: PeerSumType,
        count: i32,
        shard: &Range<usize>,
        mut buffers: Buffers,
    ) -> Result<(), BackendError> {
        // Each lane writes just its assigned shard, and that output aliases
        // its own input at the same element. The other lanes read other shards.
        buffers.output = self.address(self.slot, bank, shard.start);
        // Every lane has published this sequence after draining the previous
        // sequence's output reads. Only the owner uses its inactive bank as
        // scratch and the reduction completes before that owner reuses it.
        let scratch = Scratch {
            address: self.address(self.slot, 1 - bank, 0),
            bytes: self.bank_bytes,
        };
        self.reduce(bank, dtype, count, shard.start, buffers, Some(scratch))?;
        self.backend.wait(buffers.stream)
    }

    fn reduce(
        &self,
        bank: usize,
        dtype: PeerSumType,
        count: i32,
        offset: usize,
        buffers: Buffers,
        scratch: Option<Scratch>,
    ) -> Result<(), BackendError> {
        let mut inputs = [0u64; MAX_PEERS];
        for (peer, input) in inputs[..self.regions.len()].iter_mut().enumerate() {
            *input = self.address(peer, bank, offset);
        }
        self.backend.reduce(
            dtype,
            count,
            &inputs[..self.regions.len()],
            buffers,
            scratch,
        )
    }

    pub(super) fn gather(
        &self,
        group: &PeerGroup,
        arena: &local::Arena,
        sequence: u64,
        shards: &[Range<usize>],
        buffers: Buffers,
    ) -> io::Result<()> {
        let bank = local::Arena::bank(sequence);
        // Start each CUDA lane at a different remote source to distribute
        // copy-engine traffic across all peers rather than one source at a time.
        let first = match self.mode() {
            Mode::CudaReadOnly | Mode::CudaReadOnlyReplay => (self.slot + 1) % shards.len(),
            Mode::PpuReadWrite | Mode::AscendReadWrite => 0,
        };
        let mut attempted_copy = false;
        let copied =
            arena.collect_reduced(group, sequence, first, self.gather_when_ready, |peer| {
                let shard = &shards[peer];
                let aligned_end = shard.end - shard.len() % SHARD_ALIGNMENT;
                [shard.start..aligned_end, aligned_end..shard.end]
                    .into_iter()
                    .filter(|range| !range.is_empty())
                    .try_for_each(|range| {
                        attempted_copy = true;
                        self.backend
                            .copy(
                                buffers.output + range.start as u64,
                                self.address(peer, bank, range.start),
                                range.len(),
                                buffers.stream,
                            )
                            .map_err(io::Error::other)
                    })
            });
        match copied {
            Ok(()) => self.finish_output(buffers).map_err(io::Error::other),
            Err(error) => {
                // Queued reads must leave the stream before the caller can
                // reuse its output or the communicator releases mappings.
                if attempted_copy {
                    let _ = self.backend.wait(buffers.stream);
                }
                Err(error)
            }
        }
    }

    fn finish_output(&self, buffers: Buffers) -> Result<(), BackendError> {
        if buffers.wait_for_output {
            self.backend.wait(buffers.stream)
        } else {
            self.backend.finish_output(buffers.stream, false)
        }
    }

    pub(super) fn drain_output(&self) -> Result<(), BackendError> {
        self.backend.drain_output()?;
        self.check_replay_failure()
    }

    pub(super) fn poll_output(&self) -> Result<(), BackendError> {
        self.check_replay_failure()?;
        self.backend.poll_output()
    }

    fn check_replay_failure(&self) -> Result<(), BackendError> {
        if self.replay.as_ref().is_some_and(cuda::Replay::failed) {
            return Err(BackendError::Operation(
                "CUDA device collective did not complete".into(),
            ));
        }
        Ok(())
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        // A recorded output operation still reads the imported mappings.
        let _ = self.drain_output();
    }
}

#[cfg(test)]
mod shard_tests {
    use super::*;

    #[test]
    fn device_shards_partition_bytes_with_at_most_one_partial_unit() {
        for peers in [2, 3, 4, 8] {
            for bytes in [
                0,
                2,
                254,
                256,
                256 * peers,
                256 * peers + 6,
                10 * 1024 * 1024 + 6,
            ] {
                let ranges = shard_ranges(bytes, peers);
                let mut end = 0;
                for range in ranges {
                    assert_eq!(range.start, end);
                    assert!(range.end <= bytes);
                    if !range.is_empty() {
                        assert!(range.start.is_multiple_of(SHARD_ALIGNMENT));
                    }
                    if range.end != bytes {
                        assert!(range.end.is_multiple_of(SHARD_ALIGNMENT));
                    }
                    end = range.end;
                }
                assert_eq!(end, bytes);
            }
        }
    }
}

fn socket_address(address: &[u8]) -> io::Result<SocketAddr> {
    let mut name = *b"plait-vmm-0000000000000000";
    name[10..].copy_from_slice(address);
    SocketAddr::from_abstract_name(name)
}

#[repr(align(16))]
struct Control([u8; 64]);

fn send_handle(socket: &UnixDatagram, token: &[u8; TOKEN_BYTES], fd: &OwnedFd) -> io::Result<()> {
    let mut control = Control([0; 64]);
    let mut body = libc::iovec {
        iov_base: token.as_ptr().cast_mut().cast(),
        iov_len: token.len(),
    };
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut body;
    message.msg_iovlen = 1;
    message.msg_control = control.0.as_mut_ptr().cast();
    message.msg_controllen = unsafe { libc::CMSG_SPACE(size_of::<libc::c_int>() as u32) } as usize;
    // SAFETY: the aligned buffer fits this SCM_RIGHTS header and descriptor.
    let header = unsafe { libc::CMSG_FIRSTHDR(&message) };
    let result = unsafe {
        (*header).cmsg_level = libc::SOL_SOCKET;
        (*header).cmsg_type = libc::SCM_RIGHTS;
        (*header).cmsg_len = libc::CMSG_LEN(size_of::<libc::c_int>() as u32) as usize;
        libc::CMSG_DATA(header)
            .cast::<libc::c_int>()
            .write(fd.as_raw_fd());
        libc::sendmsg(socket.as_raw_fd(), &message, libc::MSG_NOSIGNAL)
    };
    if result == body.iov_len as isize {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

fn receive_handle(socket: &UnixDatagram) -> io::Result<([u8; TOKEN_BYTES], OwnedFd)> {
    let mut control = Control([0; 64]);
    let mut token = [0u8; TOKEN_BYTES];
    let mut body = libc::iovec {
        iov_base: token.as_mut_ptr().cast(),
        iov_len: token.len(),
    };
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut body;
    message.msg_iovlen = 1;
    message.msg_control = control.0.as_mut_ptr().cast();
    message.msg_controllen = control.0.len();
    let received =
        unsafe { libc::recvmsg(socket.as_raw_fd(), &mut message, libc::MSG_CMSG_CLOEXEC) };
    if received < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut fds = Vec::new();
    // SAFETY: recvmsg populates the aligned control buffer. Descriptors
    // attached by the kernel are owned here, including on packet rejection.
    unsafe {
        let mut header = libc::CMSG_FIRSTHDR(&message);
        while !header.is_null() {
            if (*header).cmsg_level == libc::SOL_SOCKET && (*header).cmsg_type == libc::SCM_RIGHTS {
                let count =
                    ((*header).cmsg_len - libc::CMSG_LEN(0) as usize) / size_of::<libc::c_int>();
                let data = libc::CMSG_DATA(header).cast::<libc::c_int>();
                for index in 0..count {
                    fds.push(OwnedFd::from_raw_fd(data.add(index).read()));
                }
            }
            header = libc::CMSG_NXTHDR(&message, header);
        }
    }
    if received != token.len() as isize
        || message.msg_flags & (libc::MSG_TRUNC | libc::MSG_CTRUNC) != 0
        || fds.len() != 1
    {
        return Err(io::Error::other("invalid CUDA peer handle packet"));
    }
    Ok((token, fds.pop().unwrap()))
}
