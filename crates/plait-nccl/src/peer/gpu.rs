//! Version-scoped POSIX VMM transport for same-host AllReduce.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;
use plait_collective::ipc::PeerSumType;
use plait_core::NodeId;

use super::{Link, local};
use crate::BackendError;

const BANK_BYTES: usize = 256 * 1024;
const REGION_BYTES: usize = 2 * BANK_BYTES;
const MAX_PEERS: usize = 8;
const TOKEN_BYTES: usize = 16;
const MODE_OFFSET: usize = 2 * TOKEN_BYTES;
const OFFER_BYTES: usize = MODE_OFFSET + 1;

mod cuda;
mod ppu;

#[derive(Clone)]
pub(super) enum Device {
    Cuda(usize, Arc<CudaContext>),
    Ppu(usize),
}

impl Device {
    fn open(self) -> io::Result<Box<dyn Backend>> {
        match self {
            Self::Cuda(device, context) => Ok(Box::new(cuda::Cuda::new(device, context)?)),
            Self::Ppu(device) => Ok(Box::new(ppu::Ppu::new(device)?)),
        }
    }
}

#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Mode {
    CudaReadOnly = 1,
    PpuReadWrite = 2,
}

impl Mode {
    pub(super) fn description(self) -> &'static str {
        match self {
            Self::CudaReadOnly => "CUDA VMM",
            Self::PpuReadWrite => "PPU VMM (read/write)",
        }
    }
}

trait Mapping: Send + Sync {
    fn address(&self) -> u64;
}

trait Backend: Send + Sync {
    fn mode(&self) -> Mode;
    fn allocate(&self, bytes: usize) -> io::Result<(Box<dyn Mapping>, OwnedFd)>;
    fn import(&self, fd: OwnedFd, bytes: usize) -> io::Result<Box<dyn Mapping>>;
    fn stage(&self, target: u64, buffers: Buffers) -> Result<(), BackendError>;
    fn reduce(
        &self,
        dtype: PeerSumType,
        count: i32,
        inputs: &[u64],
        buffers: Buffers,
    ) -> Result<(), BackendError>;
}

pub(super) struct Lane {
    backend: Box<dyn Backend>,
    regions: Vec<Box<dyn Mapping>>,
    slot: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Buffers {
    pub(crate) input: u64,
    pub(crate) output: u64,
    pub(crate) bytes: usize,
    pub(crate) stream: u64,
}

struct Offer {
    address: [u8; TOKEN_BYTES],
    token: [u8; TOKEN_BYTES],
    socket: UnixDatagram,
    handle: OwnedFd,
    region: Box<dyn Mapping>,
    backend: Box<dyn Backend>,
}

impl Offer {
    fn new(device: Device, timeout: Duration) -> io::Result<Self> {
        let address = *NodeId::random().as_bytes();
        let token = *NodeId::random().as_bytes();
        let socket = UnixDatagram::bind_addr(&socket_address(&address)?)?;
        socket.set_read_timeout(Some(timeout))?;
        let backend = device.open()?;
        let (region, handle) = backend.allocate(REGION_BYTES)?;
        Ok(Self {
            address,
            token,
            socket,
            handle,
            region,
            backend,
        })
    }

    fn encoded(&self) -> [u8; OFFER_BYTES] {
        let mut encoded = [0; OFFER_BYTES];
        encoded[..TOKEN_BYTES].copy_from_slice(&self.address);
        encoded[TOKEN_BYTES..MODE_OFFSET].copy_from_slice(&self.token);
        encoded[MODE_OFFSET] = self.backend.mode() as u8;
        encoded
    }
}

impl Lane {
    pub(super) fn negotiate(
        slot: usize,
        links: &[Option<Link>],
        timeout: Duration,
        device: Option<Device>,
    ) -> io::Result<Option<Self>> {
        if !(2..=MAX_PEERS).contains(&links.len()) {
            return Ok(None);
        }
        // The authenticated group selects one handle format and access mode
        // before any descriptors are transferred outside its TCP links.
        let local_timeout = timeout.min(Duration::from_millis(500));
        let own = device.and_then(|device| Offer::new(device, local_timeout).ok());
        let offers = local::exchange(
            links,
            &own.as_ref().map_or([0; OFFER_BYTES], Offer::encoded),
            *b"PLAIT-PEER-DEV-OFFER---1",
            timeout,
        )?;
        let Some(own) = own else {
            return Ok(None);
        };
        let mode = own.backend.mode() as u8;
        if offers
            .iter()
            .enumerate()
            .any(|(peer, entry)| peer != slot && entry[MODE_OFFSET] != mode)
        {
            return Ok(None);
        }
        let lane = Self::open(slot, own, &offers, local_timeout).ok();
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

    fn open(
        slot: usize,
        own: Offer,
        offers: &[[u8; OFFER_BYTES]],
        timeout: Duration,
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
            regions[peer] = Some(own.backend.import(handle, REGION_BYTES)?);
        }
        Ok(Self {
            backend: own.backend,
            regions: regions
                .into_iter()
                .map(|region| region.expect("complete device offer"))
                .collect(),
            slot,
        })
    }

    pub(super) fn supports(&self, bytes: usize) -> bool {
        (1..=BANK_BYTES).contains(&bytes)
    }

    pub(super) fn mode(&self) -> Mode {
        self.backend.mode()
    }

    pub(super) fn publish(&self, bank: usize, buffers: Buffers) -> Result<(), BackendError> {
        let target = self.regions[self.slot].address() + (bank * BANK_BYTES) as u64;
        self.backend.stage(target, buffers)
    }

    pub(super) fn fold(
        &self,
        bank: usize,
        dtype: PeerSumType,
        count: i32,
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        let mut inputs = [0u64; MAX_PEERS];
        for (input, region) in inputs.iter_mut().zip(&self.regions) {
            *input = region.address() + (bank * BANK_BYTES) as u64;
        }
        // The backend completes the caller stream before returning. The next
        // sequence cannot overwrite a bank still in use by an older reduction.
        self.backend
            .reduce(dtype, count, &inputs[..self.regions.len()], buffers)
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
