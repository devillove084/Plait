//! A version-scoped CUDA VMM lane for same-host AllReduce.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, DriverError, sys};
use plait_collective::ipc::{PeerSumKernel, PeerSumType, VmmRegion};
use plait_core::NodeId;

use super::{Link, local};
use crate::BackendError;

const BANK_BYTES: usize = 256 * 1024;
const REGION_BYTES: usize = 2 * BANK_BYTES;
const MAX_PEERS: usize = 8;
const TOKEN_BYTES: usize = 16;
const OFFER_BYTES: usize = 2 * TOKEN_BYTES;

pub(super) struct Lane {
    context: Arc<CudaContext>,
    kernel: PeerSumKernel,
    regions: Vec<VmmRegion>,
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
    region: VmmRegion,
    kernel: PeerSumKernel,
}

impl Offer {
    fn new(device: usize, context: Arc<CudaContext>, timeout: Duration) -> io::Result<Self> {
        let address = *NodeId::random().as_bytes();
        let token = *NodeId::random().as_bytes();
        let socket = UnixDatagram::bind_addr(&socket_address(&address)?)?;
        socket.set_read_timeout(Some(timeout))?;
        let region = VmmRegion::alloc(device, REGION_BYTES).map_err(io::Error::other)?;
        let kernel = PeerSumKernel::current(context).map_err(io::Error::other)?;
        let fd = region.export_fd().map_err(io::Error::other)?;
        // SAFETY: a successful export returns an owned POSIX descriptor.
        let handle = unsafe { OwnedFd::from_raw_fd(fd) };
        Ok(Self {
            address,
            token,
            socket,
            handle,
            region,
            kernel,
        })
    }

    fn encoded(&self) -> [u8; OFFER_BYTES] {
        let mut encoded = [0; OFFER_BYTES];
        encoded[..TOKEN_BYTES].copy_from_slice(&self.address);
        encoded[TOKEN_BYTES..].copy_from_slice(&self.token);
        encoded
    }
}

impl Lane {
    pub(super) fn negotiate(
        slot: usize,
        links: &[Option<Link>],
        timeout: Duration,
        cuda: Option<(usize, Arc<CudaContext>)>,
    ) -> io::Result<Option<Self>> {
        if !(2..=MAX_PEERS).contains(&links.len()) {
            return Ok(None);
        }
        // The Unix exchange is optional. Its deadline leaves time for every
        // peer to agree on the result on the authenticated collective links.
        let local_timeout = timeout.min(Duration::from_millis(500));
        let own = cuda
            .as_ref()
            .and_then(|(device, context)| Offer::new(*device, context.clone(), local_timeout).ok());
        let offers = local::exchange(
            links,
            &own.as_ref().map_or([0; OFFER_BYTES], Offer::encoded),
            *b"PLAIT-PEER-CUDA-OFFER--1",
            timeout,
        )?;
        if own.is_none()
            || offers
                .iter()
                .enumerate()
                .any(|(index, offer)| index != slot && *offer == [0; OFFER_BYTES])
        {
            return Ok(None);
        }
        let lane = cuda.zip(own).and_then(|((device, context), own)| {
            Self::open(slot, device, context, own, &offers, local_timeout).ok()
        });
        let confirmations = local::exchange(
            links,
            &[u8::from(lane.is_some())],
            *b"PLAIT-PEER-CUDA-READY--1",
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
        device: usize,
        context: Arc<CudaContext>,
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
        let mut regions: Vec<Option<VmmRegion>> = (0..offers.len()).map(|_| None).collect();
        regions[slot] = Some(own.region);
        let deadline = Instant::now() + timeout;
        for _ in 1..offers.len() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "CUDA peer handle exchange",
                ));
            }
            own.socket.set_read_timeout(Some(remaining))?;
            let (token, handle) = receive_handle(&own.socket)?;
            let peer = offers
                .iter()
                .position(|offer| offer[TOKEN_BYTES..] == token)
                .filter(|&peer| regions[peer].is_none())
                .ok_or_else(|| io::Error::other("unexpected CUDA peer handle"))?;
            let region = VmmRegion::import_read_only(handle.as_raw_fd(), device, REGION_BYTES)
                .map_err(io::Error::other)?;
            regions[peer] = Some(region);
        }
        Ok(Self {
            context,
            kernel: own.kernel,
            regions: regions
                .into_iter()
                .map(|region| region.expect("complete CUDA offer"))
                .collect(),
            slot,
        })
    }

    pub(super) fn supports(&self, bytes: usize) -> bool {
        (1..=BANK_BYTES).contains(&bytes)
    }

    pub(super) fn publish(&self, bank: usize, buffers: Buffers) -> Result<(), BackendError> {
        self.context
            .bind_to_thread()
            .map_err(|error| device_error("bind CUDA context", error.0))?;
        let target = self.regions[self.slot].device_address() + (bank * BANK_BYTES) as u64;
        let stream = buffers.stream as sys::CUstream;
        let copied =
            unsafe { sys::cuMemcpyDtoDAsync_v2(target, buffers.input, buffers.bytes, stream) };
        check("stage CUDA peer input", copied)?;
        synchronize(stream)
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
            *input = region.device_address() + (bank * BANK_BYTES) as u64;
        }
        let stream = buffers.stream as sys::CUstream;
        // SAFETY: the lane owns all mappings, publication means the inputs are
        // ready, and the caller keeps its output and stream live until return.
        unsafe {
            self.kernel.launch(
                dtype,
                &inputs[..self.regions.len()],
                buffers.output,
                count,
                stream,
            )
        }
        .map_err(|DriverError(status)| device_error("launch CUDA peer sum", status))?;
        // A bank can only be published again after all peers reach the next
        // sequence. Completing the kernel here puts GPU reads before that point.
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
