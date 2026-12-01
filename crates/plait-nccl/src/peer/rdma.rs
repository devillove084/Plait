use std::io;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use plait_rdma::{Endpoint, MessageLane, RdmaDevice};

use super::{Link, frame};
use crate::profile::Timer;

pub(super) const SCOPE_BYTES: usize = 16;
pub(super) const HEADER_BYTES: usize = 24 + SCOPE_BYTES;
const DEFAULT_CHUNK_BYTES: usize = 256 * 1024;
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub(super) struct Options {
    selection: Option<(String, u8, u8)>,
    chunk_bytes: u32,
}

impl Options {
    pub(super) fn from_env() -> io::Result<Option<Self>> {
        if std::env::var("PLAIT_NCCL_PEER_RDMA").as_deref() != Ok("1") {
            return Ok(None);
        }
        let selection = std::env::var("PLAIT_NCCL_RDMA_DEVICE")
            .ok()
            .map(|device| {
                let invalid = || {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "PLAIT_NCCL_RDMA_DEVICE must be name:port:gid_index",
                    )
                };
                let (name, rest) = device.split_once(':').ok_or_else(invalid)?;
                let (port, gid) = rest.split_once(':').ok_or_else(invalid)?;
                let port = port.parse().map_err(|_| invalid())?;
                let gid = gid.parse().map_err(|_| invalid())?;
                if name.is_empty() || port == 0 {
                    return Err(invalid());
                }
                Ok((name.to_owned(), port, gid))
            })
            .transpose()?;
        let chunk_bytes = match std::env::var("PLAIT_NCCL_RDMA_CHUNK_BYTES") {
            Ok(text) => text
                .parse::<u32>()
                .ok()
                .filter(|bytes| *bytes > 0 && *bytes <= u32::MAX - HEADER_BYTES as u32)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid PLAIT_NCCL_RDMA_CHUNK_BYTES",
                    )
                })?,
            Err(_) => DEFAULT_CHUNK_BYTES as u32,
        };
        Ok(Some(Self {
            selection,
            chunk_bytes,
        }))
    }

    fn open(&self) -> io::Result<Option<RdmaDevice>> {
        match &self.selection {
            Some((name, port, gid)) => RdmaDevice::open_selected(name, *port, *gid),
            None => RdmaDevice::open_first(),
        }
    }
}

pub(super) struct Lane {
    pub(super) chunk_bytes: usize,
    pub(super) scope: [u8; SCOPE_BYTES],
    messages: Mutex<Option<MessageLane>>,
}

impl Lane {
    pub(super) fn with_messages<T>(
        &self,
        f: impl FnOnce(&mut MessageLane) -> io::Result<T>,
    ) -> io::Result<T> {
        let mut lane = self.messages.lock().unwrap();
        f(lane
            .as_mut()
            .ok_or_else(|| io::Error::other("RDMA lane closed"))?)
    }

    pub(super) fn abort(&self) {
        self.messages.lock().unwrap().take();
    }
}

fn bootstrap_round<const N: usize>(
    links: &[Option<Link>],
    outgoing: &[[u8; N]],
    round: u8,
    timeout: Duration,
) -> io::Result<Vec<[u8; N]>> {
    let mut incoming = vec![[0; N]; links.len()];
    frame::exchange_all(
        links
            .iter()
            .zip(outgoing)
            .zip(&mut incoming)
            .enumerate()
            .filter_map(|(peer, ((link, local), remote))| {
                Some((
                    peer,
                    &link.as_ref()?.collective,
                    local.as_slice(),
                    remote.as_mut_slice(),
                ))
            }),
        &[round; 24],
        timeout,
        &mut Timer::new(false),
        None,
    )?;
    Ok(incoming)
}

struct Offer {
    endpoint: Endpoint,
    chunk_bytes: u32,
    mtu: u32,
}

impl Offer {
    fn encode(&self) -> [u8; 30] {
        let mut bytes = [0; 30];
        bytes[..4].copy_from_slice(&self.endpoint.qpn.to_le_bytes());
        bytes[4..6].copy_from_slice(&self.endpoint.lid.to_le_bytes());
        bytes[6..22].copy_from_slice(&self.endpoint.gid);
        bytes[22..26].copy_from_slice(&self.chunk_bytes.to_le_bytes());
        bytes[26..].copy_from_slice(&self.mtu.to_le_bytes());
        bytes
    }

    fn decode(bytes: [u8; 30]) -> Option<Self> {
        let qpn = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let chunk_bytes = u32::from_le_bytes(bytes[22..26].try_into().unwrap());
        (qpn > 0 && chunk_bytes > 0).then(|| Self {
            endpoint: Endpoint {
                qpn,
                lid: u16::from_le_bytes(bytes[4..6].try_into().unwrap()),
                gid: bytes[6..22].try_into().unwrap(),
                gid_index: 0,
            },
            chunk_bytes,
            mtu: u32::from_le_bytes(bytes[26..].try_into().unwrap()),
        })
    }
}

// Offers and votes run on the version-bound TCP streams. A link can use verbs
// only after both endpoints exchange the scope digest over their candidate QP.
// Every participant learns whether any link succeeded before choosing a plan.
pub(super) fn negotiate(
    links: &mut [Option<Link>],
    options: &Options,
    manifest: &[u8; 32],
    timeout: Duration,
) -> io::Result<bool> {
    if links.len() <= 1 {
        return Ok(false);
    }
    let device = optional(options.open()).flatten();
    let capacity = (options.chunk_bytes as usize + HEADER_BYTES).max(manifest.len());
    let mut candidates: Vec<_> = links
        .iter()
        .map(|link| {
            link.as_ref()?;
            optional(MessageLane::new(device.as_ref()?, capacity))
        })
        .collect();
    let offers: Vec<_> = candidates
        .iter()
        .map(|lane| {
            lane.as_ref().map_or([0; 30], |lane| {
                Offer {
                    endpoint: lane.endpoint(),
                    chunk_bytes: options.chunk_bytes,
                    mtu: lane.active_mtu(),
                }
                .encode()
            })
        })
        .collect();
    let remote = bootstrap_round(links, &offers, 1, timeout)?;
    let mut chunks = vec![0; links.len()];
    let mut ready = vec![[0]; links.len()];
    let deadline = Instant::now() + timeout.min(PROBE_TIMEOUT);
    for (peer, (candidate, offer)) in candidates.iter_mut().zip(remote).enumerate() {
        let Some(mut lane) = candidate.take() else {
            continue;
        };
        let Some(offer) = Offer::decode(offer) else {
            continue;
        };
        let probe = lane
            .connect(offer.endpoint, offer.mtu)
            .and_then(|()| lane.post_receive(manifest.len()))
            .and_then(|()| lane.post_send(manifest, &[]));
        if optional(probe).is_some() {
            chunks[peer] = options.chunk_bytes.min(offer.chunk_bytes) as usize;
            *candidate = Some(lane);
        }
    }
    let mut received = vec![false; links.len()];
    while Instant::now() < deadline {
        let mut pending = false;
        for (peer, candidate) in candidates.iter_mut().enumerate() {
            let Some(lane) = candidate.as_mut() else {
                continue;
            };
            if ready[peer] == [1] {
                continue;
            }
            if optional(lane.poll()).is_none() {
                *candidate = None;
                continue;
            }
            if let Some(probe) = lane.take_received() {
                if probe != manifest {
                    *candidate = None;
                    continue;
                }
                received[peer] = true;
            }
            if received[peer] && !lane.sending() {
                ready[peer] = [1];
            } else {
                pending = true;
            }
        }
        if !pending {
            break;
        }
        std::thread::yield_now();
    }
    let remote_ready = bootstrap_round(links, &ready, 2, timeout)?;
    let mut count = 0;
    for (peer, candidate) in candidates.into_iter().enumerate() {
        if ready[peer] == [1] && remote_ready[peer] == [1] {
            links[peer].as_mut().unwrap().rdma = Some(Lane {
                chunk_bytes: chunks[peer],
                scope: manifest[..SCOPE_BYTES].try_into().unwrap(),
                messages: Mutex::new(candidate),
            });
            count += 1;
        }
    }
    let any = u8::from(count != 0);
    let remote = bootstrap_round(links, &vec![[any]; links.len()], 3, timeout)?;
    if count > 0 {
        eprintln!("plait-nccl: RDMA enabled for {count} peer collective links");
    }
    Ok(any == 1 || remote.contains(&[1]))
}

fn optional<T>(result: io::Result<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            eprintln!("plait-nccl: RDMA bootstrap unavailable: {error}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DataType, ReduceOp,
        peer::{Collective, Listener},
    };

    #[test]
    fn unavailable_verbs_device_keeps_the_collective_group_on_tcp() {
        let address = "127.0.0.1:0".parse().unwrap();
        let mut left = Listener::bind(address, [1; 16]).unwrap();
        let mut right = Listener::bind(address, [2; 16]).unwrap();
        let options = Options {
            selection: Some(("plait-test-unavailable".to_owned(), 1, 0)),
            chunk_bytes: 4096,
        };
        left.rdma = Some(options.clone());
        right.rdma = Some(options);
        let endpoints = vec![left.endpoint(), right.endpoint()];
        let timeout = Duration::from_secs(4);
        let run = |listener: Listener, slot, members| {
            let group = listener.connect(slot, members, timeout).unwrap();
            assert!(!group.has_rdma);
            assert!(group.links.iter().flatten().all(|link| link.rdma.is_none()));
            let operation = Collective::AllReduce(DataType::Int32, ReduceOp::Sum);
            let input = (slot as i32 + 1).to_ne_bytes();
            assert_eq!(
                group.execute(operation, &input).unwrap(),
                3i32.to_ne_bytes()
            );
        };
        let other_endpoints = endpoints.clone();
        std::thread::scope(|scope| {
            scope.spawn(|| run(left, 0, other_endpoints));
            run(right, 1, endpoints);
        });
    }
}
