use std::io;

use rdma_io::mr::{AccessFlags, OwnedMemoryRegion};
use rdma_io::wc::{WcOpcode, WorkCompletion};
use rdma_io::wr::{RecvWr, SendFlags, SendWr, Sge, WrOpcode};

use super::{Endpoint, RdmaDevice, RdmaQp, io_error};

const SEND: u64 = 1;
const RECEIVE: u64 = 2;

/// A reliable, two-sided lane with one outstanding send and receive per
/// direction. The QP is destroyed before the registered buffers are released,
/// including when a caller drops a lane with pending work after a timeout.
pub struct MessageLane {
    qp: RdmaQp,
    send: OwnedMemoryRegion,
    receive: OwnedMemoryRegion,
    sending: bool,
    receiving: Option<u32>,
    received: Option<usize>,
}

impl MessageLane {
    pub fn new(device: &RdmaDevice, capacity: usize) -> io::Result<Self> {
        if capacity == 0 || u32::try_from(capacity).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid RDMA message capacity",
            ));
        }
        let qp = device.create_rc_qp(4, AccessFlags::empty())?;
        let send = device
            .pd
            .reg_mr_owned(vec![0; capacity], AccessFlags::empty())
            .map_err(io_error)?;
        let receive = device
            .pd
            .reg_mr_owned(vec![0; capacity], AccessFlags::LOCAL_WRITE)
            .map_err(io_error)?;
        Ok(Self {
            qp,
            send,
            receive,
            sending: false,
            receiving: None,
            received: None,
        })
    }

    pub fn endpoint(&self) -> Endpoint {
        self.qp.endpoint()
    }

    pub fn active_mtu(&self) -> u32 {
        self.qp.active_mtu
    }

    pub fn connect(&self, peer: Endpoint, mtu: u32) -> io::Result<()> {
        // A SEND can arrive while the peer is replenishing its receive.
        self.qp.connect_route(peer, mtu, 1)
    }

    pub fn post_send(&mut self, header: &[u8], payload: &[u8]) -> io::Result<()> {
        if self.sending {
            return Err(io::Error::other("RDMA send already posted"));
        }
        let size = header.len().saturating_add(payload.len());
        let len = check_length(&self.send, size)?;
        self.send.as_mut_slice()[..header.len()].copy_from_slice(header);
        self.send.as_mut_slice()[header.len()..size].copy_from_slice(payload);
        let mut wr = SendWr::new(SEND, WrOpcode::Send)
            .flags(SendFlags::SIGNALED)
            .sg(Sge::new(self.send.addr(), len, self.send.lkey()));
        self.qp.qp.post_send(&mut wr).map_err(io_error)?;
        self.sending = true;
        Ok(())
    }

    pub fn post_receive(&mut self, len: usize) -> io::Result<()> {
        if self.receiving.is_some() || self.received.is_some() {
            return Err(io::Error::other("RDMA receive already posted or unread"));
        }
        let len = check_length(&self.receive, len)?;
        let mut wr =
            RecvWr::new(RECEIVE).sg(Sge::new(self.receive.addr(), len, self.receive.lkey()));
        self.qp.qp.post_recv(&mut wr).map_err(io_error)?;
        self.receiving = Some(len);
        Ok(())
    }

    /// The returned bytes can be reused once the matching send WC succeeds.
    /// Receive buffers become readable only after the matching receive WC.
    pub fn poll(&mut self) -> io::Result<()> {
        let mut completions = [WorkCompletion::default(); 2];
        let count = self.qp.cq.poll(&mut completions).map_err(io_error)?;
        for wc in &completions[..count] {
            if !wc.is_success() {
                return Err(io::Error::other(format!(
                    "RDMA completion failed: {:?}, status {}, vendor {}",
                    wc.opcode(),
                    wc.status_raw(),
                    wc.vendor_err()
                )));
            }
            match (wc.wr_id(), wc.opcode()) {
                (SEND, WcOpcode::Send) if self.sending => self.sending = false,
                (RECEIVE, WcOpcode::Recv) if self.receiving == Some(wc.byte_len()) => {
                    self.receiving = None;
                    self.received = Some(wc.byte_len() as usize);
                }
                _ => {
                    return Err(io::Error::other(
                        "unexpected RDMA completion or message length",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn sending(&self) -> bool {
        self.sending
    }

    pub fn take_received(&mut self) -> Option<&[u8]> {
        let size = self.received.take()?;
        Some(&self.receive.as_slice()[..size])
    }
}

fn check_length(region: &OwnedMemoryRegion, len: usize) -> io::Result<u32> {
    if len == 0 || len > region.as_slice().len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "RDMA message exceeds registered capacity",
        ));
    }
    Ok(len as u32)
}
