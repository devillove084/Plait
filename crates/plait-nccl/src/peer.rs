//! Fixed-membership host transport. Every participant owns its listener.
//! Slot numbers determine tensor layout, reduction order, and wire order.

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use plait_core::DeviceId;
use plait_core::collective::{
    PeerAllReducePlan, peer_all_reduce_plan, peer_all_reduce_plan_with_egress, peer_shard_elements,
};
pub use plait_core::group::PeerEndpoint as Endpoint;
use plait_core::group::{GroupFault, GroupVersion, peer_digest};
use sha2::{Digest, Sha256};

use crate::profile::{self, Timer};
use crate::{DataType, ReduceOp, host_reduce, reduce_bytes, reduce_fp8_to_f32, reduce_slices};

mod frame;
#[cfg(target_os = "linux")]
mod gpu;
#[cfg(target_os = "linux")]
pub(crate) use gpu::Buffers as DeviceBuffers;

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
pub(crate) enum DeviceCollective {
    Sum(plait_collective::ipc::PeerSumType),
    AllGather,
    PinnedBf16,
}
#[cfg(target_os = "linux")]
mod local;
mod rankless;
#[cfg(all(target_os = "linux", feature = "rdma"))]
mod rdma;
pub(crate) mod requests;
mod striped;
#[cfg(feature = "control")]
pub(crate) use rankless::ModelScopes;
#[cfg(feature = "control")]
pub use rankless::{ContextParallelLayout, ExpertParallelLayout};
pub use rankless::{RanklessListener, RanklessMember};

#[cfg(target_os = "linux")]
fn try_local_setup<T>(slot: usize, stage: &str, result: io::Result<T>) -> Option<T> {
    result
        .inspect_err(|error| {
            if profile::log().is_some() {
                eprintln!("plait-nccl: local lane slot {slot} {stage} failed: {error}");
            }
        })
        .ok()
}

const BASE_TCP_LANES: usize = 2;
const MAX_TCP_STRIPES: usize = 4;
const EXTRA_TCP_LANE: u8 = 0x80;
const DIRECT_TCP_LANE: u8 = 0x40;
const DIRECT_STRIPE_START: usize = BASE_TCP_LANES + MAX_TCP_STRIPES - 1;
#[cfg(target_os = "linux")]
const MIN_DIRECT_STRIPE_BYTES: usize = 1024 * 1024;
const REPLICATED_EXCHANGE: u8 = 2;
const MIN_MULTI_PIPELINE_SHARD_BYTES: usize = 4 * frame::PIPELINE_BLOCK_BYTES;

pub struct Listener {
    socket: TcpListener,
    endpoint: Endpoint,
    version: Option<GroupVersion>,
    staging_ceiling: usize,
    replicated_egress_bytes: Option<u64>,
    peer_metadata: bool,
    local_shm: bool,
    local_ipc: bool,
    tcp_stripes: usize,
    direct_tcp_stripes: usize,
    reuse_stripe_scratch: bool,
    #[cfg(all(target_os = "linux", feature = "rdma"))]
    rdma: Option<rdma::Options>,
    #[cfg(target_os = "linux")]
    local_ipc_bytes: usize,
    #[cfg(target_os = "linux")]
    cuda_pinned_host: bool,
    #[cfg(target_os = "linux")]
    local_shm_bytes: usize,
    #[cfg(target_os = "linux")]
    device: Option<gpu::Device>,
}

#[derive(Default)]
struct LocalOptions {
    #[cfg(feature = "python")]
    peer_metadata: bool,
    #[cfg(all(target_os = "linux", feature = "rdma"))]
    rdma: Option<rdma::Options>,
    #[cfg(target_os = "linux")]
    shm: bool,
    #[cfg(target_os = "linux")]
    shm_bytes: usize,
    #[cfg(target_os = "linux")]
    ipc: bool,
    #[cfg(target_os = "linux")]
    ipc_bytes: usize,
    #[cfg(target_os = "linux")]
    cuda_pinned_host: bool,
    #[cfg(target_os = "linux")]
    device: Option<gpu::Device>,
}

impl Listener {
    pub fn bind(address: SocketAddr, ticket: [u8; 16]) -> io::Result<Self> {
        Self::bind_scoped(address, ticket, None)
    }

    pub fn bind_in_epoch(
        address: SocketAddr,
        ticket: [u8; 16],
        version: GroupVersion,
    ) -> io::Result<Self> {
        if version.epoch == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "group epoch must be positive",
            ));
        }
        Self::bind_scoped(address, ticket, Some(version))
    }

    fn bind_scoped(
        address: SocketAddr,
        ticket: [u8; 16],
        version: Option<GroupVersion>,
    ) -> io::Result<Self> {
        let socket = TcpListener::bind(address)?;
        let endpoint = Endpoint {
            address: socket.local_addr()?,
            ticket,
        };
        if endpoint.address.ip().is_unspecified() {
            return Err(io::Error::other(
                "the group endpoint needs an advertised IP",
            ));
        }
        socket.set_nonblocking(true)?;
        let local_ipc = cfg!(target_os = "linux")
            && std::env::var("PLAIT_NCCL_LOCAL_IPC").as_deref() == Ok("1");
        let local_shm = cfg!(target_os = "linux")
            && std::env::var("PLAIT_NCCL_LOCAL_SHM").as_deref() == Ok("1");
        #[cfg(not(all(target_os = "linux", feature = "rdma")))]
        if std::env::var("PLAIT_NCCL_PEER_RDMA").as_deref() == Ok("1") {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "PLAIT_NCCL_PEER_RDMA requires a Linux build with the rdma feature",
            ));
        }
        let tcp_stripes = tcp_width("PLAIT_NCCL_TCP_STRIPES")?;
        let direct_tcp_stripes = tcp_width("PLAIT_NCCL_P2P_TCP_STRIPES")?;
        if direct_tcp_stripes > 1 && !cfg!(target_os = "linux") {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "PLAIT_NCCL_P2P_TCP_STRIPES requires Linux",
            ));
        }
        Ok(Self {
            socket,
            endpoint,
            version,
            staging_ceiling: usize::MAX,
            replicated_egress_bytes: None,
            peer_metadata: cfg!(feature = "python")
                && std::env::var("PLAIT_NCCL_PP_METADATA").as_deref() == Ok("1"),
            local_shm,
            local_ipc,
            tcp_stripes,
            direct_tcp_stripes,
            reuse_stripe_scratch: std::env::var("PLAIT_NCCL_TCP_REUSE_SCRATCH").as_deref()
                == Ok("1"),
            #[cfg(all(target_os = "linux", feature = "rdma"))]
            rdma: rdma::Options::from_env()?,
            #[cfg(target_os = "linux")]
            local_ipc_bytes: gpu::bank_bytes(local_ipc)?,
            #[cfg(target_os = "linux")]
            cuda_pinned_host: local_ipc
                && std::env::var_os("PLAIT_NCCL_CUDA_PINNED_HOST").is_some_and(|v| v == "1"),
            #[cfg(target_os = "linux")]
            local_shm_bytes: local::slot_bytes(local_shm)?,
            #[cfg(target_os = "linux")]
            device: None,
        })
    }

    pub fn endpoint(&self) -> Endpoint {
        self.endpoint
    }

    pub(crate) fn set_replicated_egress_bytes(&mut self, bytes: u64) {
        self.replicated_egress_bytes = Some(bytes);
    }

    pub(crate) fn connect(
        self,
        slot: usize,
        members: Vec<Endpoint>,
        timeout: Duration,
    ) -> io::Result<Arc<PeerGroup>> {
        self.connect_bound(slot, members, None, timeout, timeout)
    }

    fn connect_bound(
        self,
        slot: usize,
        members: Vec<Endpoint>,
        binding: Option<GrantBinding>,
        timeout: Duration,
        bootstrap_timeout: Duration,
    ) -> io::Result<Arc<PeerGroup>> {
        let manifest = binding.as_ref().map_or_else(
            || {
                peer_digest(self.version, members.iter().copied())
                    .finalize()
                    .into()
            },
            |binding| binding.handshake_digest,
        );
        let manifest = self.wire_digest(manifest);
        let expected = vec![true; members.len()];
        let requests = requests::Dispatcher::from_env(self.staging_ceiling)?;
        let links = self.connect_links(
            &members,
            &expected,
            Bootstrap::new(slot, manifest, timeout, bootstrap_timeout)?,
        )?;
        let use_local = self.local_scope(members.iter().map(|member| member.address));
        PeerGroup::new(
            slot,
            links,
            manifest,
            timeout,
            self.replicated_egress_bytes,
            requests,
            binding,
            use_local,
        )
    }

    pub(crate) fn set_local_runtime(
        &mut self,
        _device: usize,
        _runtime: &dyn crate::DeviceRuntime,
    ) {
        #[cfg(target_os = "linux")]
        if self.local_ipc {
            self.device = _runtime
                .cuda_context()
                .map(|context| gpu::Device::Cuda(_device, context))
                .or_else(|| {
                    _runtime
                        .has_native_hggc_context()
                        .then_some(gpu::Device::Ppu(_device))
                })
                .or_else(|| {
                    (_runtime.has_native_acl_context()
                        && std::env::var_os("PLAIT_ASCEND_PEER_LIBRARY").is_some())
                    .then_some(gpu::Device::Ascend(_device))
                });
        }
    }

    fn local_scope(&self, _addresses: impl Iterator<Item = SocketAddr>) -> LocalOptions {
        let mut options = LocalOptions {
            #[cfg(feature = "python")]
            peer_metadata: self.peer_metadata,
            ..Default::default()
        };
        #[cfg(all(target_os = "linux", feature = "rdma"))]
        {
            options.rdma = self.rdma.clone();
        }
        #[cfg(target_os = "linux")]
        {
            let mut addresses = _addresses;
            if (self.local_shm || self.local_ipc)
                && addresses
                    .next()
                    .is_some_and(|first| addresses.all(|peer| peer.ip() == first.ip()))
            {
                options.shm = self.local_shm;
                options.shm_bytes = self.local_shm_bytes;
                options.ipc = self.local_ipc;
                options.ipc_bytes = self.local_ipc_bytes;
                options.cuda_pinned_host = self.cuda_pinned_host;
                options.device = self.device.clone();
            }
        }
        options
    }

    fn wire_digest(&self, mut manifest: [u8; 32]) -> [u8; 32] {
        if self.peer_metadata {
            let mut digest = Sha256::new();
            digest.update(b"plait-peer-metadata-v1");
            digest.update(manifest);
            manifest = digest.finalize().into();
        }
        if self.tcp_stripes > 1 {
            let mut digest = Sha256::new();
            digest.update(b"plait-peer-tcp-stripes-v1");
            digest.update([self.tcp_stripes as u8]);
            digest.update(manifest);
            manifest = digest.finalize().into();
        }
        if self.direct_tcp_stripes > 1 {
            let mut digest = Sha256::new();
            digest.update(b"plait-peer-direct-tcp-stripes-v1");
            digest.update([self.direct_tcp_stripes as u8]);
            digest.update(manifest);
            manifest = digest.finalize().into();
        }
        #[cfg(all(target_os = "linux", feature = "rdma"))]
        if self.rdma.is_some() {
            let mut digest = Sha256::new();
            digest.update(b"plait-peer-verbs-v1");
            digest.update(manifest);
            manifest = digest.finalize().into();
        }
        if self.local_shm || self.local_ipc {
            let mut digest = Sha256::new();
            digest.update(b"plait-peer-local-v4");
            digest.update([u8::from(self.local_shm), u8::from(self.local_ipc)]);
            #[cfg(target_os = "linux")]
            if self.local_ipc {
                digest.update((self.local_ipc_bytes as u64).to_le_bytes());
                digest.update(b"aligned-device-shards-v1");
                if self.cuda_pinned_host {
                    digest.update(b"cuda-pinned-host-v1");
                }
            }
            #[cfg(target_os = "linux")]
            if self.local_shm && self.local_shm_bytes != local::SLOT_BYTES {
                digest.update(b"large-host-payload-v1");
                digest.update((self.local_shm_bytes as u64).to_le_bytes());
            }
            digest.update(manifest);
            manifest = digest.finalize().into();
        }
        if let Some(bytes) = self.replicated_egress_bytes {
            let mut digest = Sha256::new();
            digest.update(b"plait-peer-all-reduce-egress-v1");
            digest.update(manifest);
            digest.update(bytes.to_le_bytes());
            digest.finalize().into()
        } else {
            manifest
        }
    }

    fn connect_links(
        &self,
        members: &[Endpoint],
        expected: &[bool],
        bootstrap: Bootstrap,
    ) -> io::Result<Vec<Option<Link>>> {
        let expected: Vec<_> = expected.iter().map(|&peer| [peer]).collect();
        self.connect_link_sets(members, &expected, bootstrap)
            .map(|rows| rows.into_iter().map(|[link]| link).collect())
    }

    fn connect_link_sets<const SCOPES: usize>(
        &self,
        members: &[Endpoint],
        expected: &[[bool; SCOPES]],
        bootstrap: Bootstrap,
    ) -> io::Result<Vec<[Option<Link>; SCOPES]>> {
        let slot = bootstrap.slot;
        if members.len() != expected.len()
            || SCOPES > usize::from(DIRECT_TCP_LANE) / MAX_TCP_STRIPES
            || members.len() > i32::MAX as usize
            || members.get(slot) != Some(&self.endpoint)
            || members
                .iter()
                .map(|m| m.address)
                .collect::<HashSet<_>>()
                .len()
                != members.len()
            || members
                .iter()
                .map(|m| m.ticket)
                .collect::<HashSet<_>>()
                .len()
                != members.len()
            || members
                .iter()
                .any(|m| m.address.ip().is_unspecified() || m.address.port() == 0)
        {
            return Err(io::Error::other("invalid peer group manifest"));
        }
        let mut connections = (0..members.len())
            .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| None)))
            .collect::<Vec<_>>();
        let scope_sizes: [usize; SCOPES] =
            std::array::from_fn(|scope| expected.iter().filter(|axes| axes[scope]).count());
        let widths: Vec<[LaneWidth; SCOPES]> = members
            .iter()
            .zip(expected)
            .map(|(member, axes)| {
                std::array::from_fn(|scope| {
                    if !axes[scope] {
                        return LaneWidth::default();
                    }
                    let cross_host = member.address.ip() != self.endpoint.address.ip();
                    LaneWidth {
                        ordinary: if scope_sizes[scope] == 2 && cross_host {
                            1 + self.tcp_stripes
                        } else {
                            BASE_TCP_LANES
                        },
                        direct_extra: if cross_host {
                            self.direct_tcp_stripes - 1
                        } else {
                            0
                        },
                    }
                })
            })
            .collect();
        let (incoming, local_and_outgoing) = connections.split_at_mut(slot);
        thread::scope(|scope| {
            let inbound =
                scope.spawn(|| bootstrap.accept_lower(&self.socket, &widths[..slot], incoming));
            let dialed = bootstrap.dial_higher(
                &members[slot + 1..],
                &widths[slot + 1..],
                &mut local_and_outgoing[1..],
            );
            let accepted = inbound.join().expect("peer bootstrap listener panicked");
            dialed.and(accepted)
        })?;
        let mut links = Vec::with_capacity(members.len());
        for (index, scopes) in connections.into_iter().enumerate() {
            let mut row = std::array::from_fn(|_| None);
            for (scope, [collective, direct, extra @ ..]) in scopes.into_iter().enumerate() {
                row[scope] = match (collective, direct) {
                    (Some(collective), Some(direct)) => {
                        collective.set_nonblocking(true)?;
                        let mut extra = extra.into_iter();
                        let stripes: Vec<_> = extra
                            .by_ref()
                            .take(DIRECT_STRIPE_START - BASE_TCP_LANES)
                            .flatten()
                            .collect();
                        let direct_stripes = extra.flatten().collect();
                        for socket in &stripes {
                            socket.set_nonblocking(true)?;
                        }
                        Some(Link {
                            collective,
                            reuse_stripe_scratch: self.reuse_stripe_scratch && !stripes.is_empty(),
                            stripes,
                            #[cfg(all(target_os = "linux", feature = "rdma"))]
                            rdma: None,
                            direct_write: Mutex::new(None),
                            direct_read: Mutex::new(()),
                            direct,
                            direct_stripes,
                        })
                    }
                    (None, None) if index == slot || !expected[index][scope] => None,
                    _ => return Err(io::Error::other("peer group is missing a wire lane")),
                };
            }
            links.push(row);
        }
        Ok(links)
    }
}

struct GrantBinding {
    devices: Vec<DeviceId>,
    digest: [u8; 32],
    handshake_digest: [u8; 32],
    #[cfg(feature = "python")]
    local_grant: plait_core::group::WorkerGrant,
}

type WireLanes = [Option<TcpStream>; DIRECT_STRIPE_START + MAX_TCP_STRIPES - 1];

#[derive(Default)]
struct LaneWidth {
    ordinary: usize,
    direct_extra: usize,
}

impl LaneWidth {
    fn slots(&self) -> impl Iterator<Item = usize> {
        (0..self.ordinary).chain(DIRECT_STRIPE_START..DIRECT_STRIPE_START + self.direct_extra)
    }

    fn contains(&self, socket: usize) -> bool {
        socket < self.ordinary
            || (DIRECT_STRIPE_START..DIRECT_STRIPE_START + self.direct_extra).contains(&socket)
    }
}

fn wire_lane(scope: usize, socket: usize) -> u8 {
    if socket < BASE_TCP_LANES {
        (scope * BASE_TCP_LANES + socket) as u8
    } else if socket < DIRECT_STRIPE_START {
        EXTRA_TCP_LANE | (scope * MAX_TCP_STRIPES + socket - BASE_TCP_LANES) as u8
    } else {
        DIRECT_TCP_LANE | (scope * MAX_TCP_STRIPES + socket - DIRECT_STRIPE_START) as u8
    }
}

fn wire_lane_location(lane: u8) -> Option<(usize, usize)> {
    let flags = lane & (EXTRA_TCP_LANE | DIRECT_TCP_LANE);
    let index = usize::from(lane ^ flags);
    match flags {
        0 => Some((index / BASE_TCP_LANES, index % BASE_TCP_LANES)),
        EXTRA_TCP_LANE => Some((
            index / MAX_TCP_STRIPES,
            BASE_TCP_LANES + index % MAX_TCP_STRIPES,
        )),
        DIRECT_TCP_LANE => Some((
            index / MAX_TCP_STRIPES,
            DIRECT_STRIPE_START + index % MAX_TCP_STRIPES,
        )),
        _ => None,
    }
}

fn tcp_width(variable: &str) -> io::Result<usize> {
    match std::env::var(variable) {
        Err(std::env::VarError::NotPresent) => Ok(1),
        value => value
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|width| (1..=MAX_TCP_STRIPES).contains(width))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{variable} must be between 1 and {MAX_TCP_STRIPES}"),
                )
            }),
    }
}

struct Bootstrap {
    slot: usize,
    timeout: Duration,
    deadline: Instant,
    manifest: [u8; 32],
}

impl Bootstrap {
    fn new(
        slot: usize,
        manifest: [u8; 32],
        timeout: Duration,
        bootstrap_timeout: Duration,
    ) -> io::Result<Self> {
        if timeout.is_zero() || bootstrap_timeout.is_zero() {
            return Err(io::Error::other("peer bootstrap timeout must be positive"));
        }
        let deadline = Instant::now()
            .checked_add(bootstrap_timeout)
            .ok_or_else(|| io::Error::other("invalid peer bootstrap timeout"))?;
        Ok(Self {
            slot,
            timeout,
            deadline,
            manifest,
        })
    }

    fn accept_lower<const SCOPES: usize>(
        &self,
        listener: &TcpListener,
        widths: &[[LaneWidth; SCOPES]],
        incoming: &mut [[WireLanes; SCOPES]],
    ) -> io::Result<()> {
        let connections: usize = widths
            .iter()
            .flatten()
            .map(|width| width.ordinary + width.direct_extra)
            .sum();
        for _ in 0..connections {
            let mut stream = accept(listener, self.deadline)?;
            configure(&stream, remaining(self.deadline)?)?;
            let mut hello = [0; 45];
            stream.read_exact(&mut hello)?;
            let source = u32::from_le_bytes(hello[4..8].try_into().unwrap()) as usize;
            let lane = hello[44];
            let (scope, socket) = wire_lane_location(lane)
                .ok_or_else(|| io::Error::other("invalid peer wire lane"))?;
            if source >= self.slot
                || scope >= SCOPES
                || !widths[source][scope].contains(socket)
                || incoming[source][scope][socket].is_some()
                || hello != greeting(&self.manifest, source, self.slot, lane)
            {
                return Err(io::Error::other("wrong peer group greeting"));
            }
            stream.write_all(&greeting(&self.manifest, self.slot, source, lane))?;
            configure(&stream, self.timeout)?;
            incoming[source][scope][socket] = Some(stream);
        }
        Ok(())
    }

    fn dial_higher<const SCOPES: usize>(
        &self,
        members: &[Endpoint],
        widths: &[[LaneWidth; SCOPES]],
        outgoing: &mut [[WireLanes; SCOPES]],
    ) -> io::Result<()> {
        for (offset, ((member, scopes), widths)) in
            members.iter().zip(outgoing).zip(widths).enumerate()
        {
            let target = self.slot + 1 + offset;
            for (scope, (pair, width)) in scopes.iter_mut().zip(widths).enumerate() {
                for socket in width.slots() {
                    let lane = wire_lane(scope, socket);
                    let mut stream =
                        TcpStream::connect_timeout(&member.address, remaining(self.deadline)?)?;
                    configure(&stream, remaining(self.deadline)?)?;
                    stream.write_all(&greeting(&self.manifest, self.slot, target, lane))?;
                    let mut reply = [0; 45];
                    stream.read_exact(&mut reply)?;
                    if reply != greeting(&self.manifest, target, self.slot, lane) {
                        return Err(io::Error::other("wrong peer group acknowledgement"));
                    }
                    configure(&stream, self.timeout)?;
                    pair[socket] = Some(stream);
                }
            }
        }
        Ok(())
    }
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    let time = deadline.saturating_duration_since(Instant::now());
    if time.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "peer group bootstrap",
        ));
    }
    Ok(time)
}

fn accept(listener: &TcpListener, deadline: Instant) -> io::Result<TcpStream> {
    loop {
        let time = remaining(deadline)?;
        match listener.accept() {
            Ok((stream, _)) => return Ok(stream),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(time.min(Duration::from_millis(2)));
            }
            Err(error) => return Err(error),
        }
    }
}

fn configure(stream: &TcpStream, timeout: Duration) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))
}

fn greeting(manifest: &[u8; 32], source: usize, target: usize, lane: u8) -> [u8; 45] {
    let mut bytes = [0; 45];
    bytes[..4].copy_from_slice(b"PLP2");
    bytes[4..8].copy_from_slice(&(source as u32).to_le_bytes());
    bytes[8..12].copy_from_slice(&(target as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(manifest);
    bytes[44] = lane;
    bytes
}

struct Link {
    collective: TcpStream,
    stripes: Vec<TcpStream>,
    reuse_stripe_scratch: bool,
    #[cfg(all(target_os = "linux", feature = "rdma"))]
    rdma: Option<rdma::Lane>,
    direct: TcpStream,
    direct_stripes: Vec<TcpStream>,
    direct_write: Mutex<Option<SyncSender<DirectMessage>>>,
    direct_read: Mutex<()>,
}

struct DirectMessage {
    kind: DirectKind,
    payload: DirectPayload,
    queued_at: Option<Instant>,
}

const DIRECT_METADATA_TAG: u8 = u8::MAX;
#[cfg(any(feature = "python", test))]
pub(crate) const DIRECT_METADATA_LIMIT: usize = 64 * 1024;

#[derive(Clone, Copy)]
enum DirectKind {
    Tensor(DataType),
    #[cfg_attr(not(any(feature = "python", test)), allow(dead_code))]
    Metadata,
}

impl DirectKind {
    fn tag(self) -> u8 {
        match self {
            Self::Tensor(dtype) => dtype as u8,
            Self::Metadata => DIRECT_METADATA_TAG,
        }
    }
}

enum DirectPayload {
    Host(requests::HostInput),
    #[cfg(target_os = "linux")]
    Cuda(requests::cuda::Snapshot, requests::Admission),
}

#[derive(Clone, Copy)]
pub(crate) enum Collective {
    AllReduce(DataType, ReduceOp),
    AllGather(DataType),
    ReduceScatter(DataType, ReduceOp),
    Broadcast(DataType, usize),
    Reduce(DataType, ReduceOp, usize),
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    AllReduceFp8ToF32,
}

impl Collective {
    pub(crate) fn reads_input(self, slot: usize) -> bool {
        !matches!(self, Self::Broadcast(_, source) if source != slot)
    }

    pub(crate) fn wire(self) -> (u8, DataType, ReduceOp, usize) {
        match self {
            Self::AllReduce(dtype, op) => (1, dtype, op, 0),
            Self::AllGather(dtype) => (2, dtype, ReduceOp::Sum, 0),
            Self::ReduceScatter(dtype, op) => (3, dtype, op, 0),
            Self::Broadcast(dtype, source) => (4, dtype, ReduceOp::Sum, source),
            Self::Reduce(dtype, op, dest) => (5, dtype, op, dest),
            Self::AllReduceFp8ToF32 => (6, DataType::Float8e4m3, ReduceOp::Sum, 0),
        }
    }

    fn header(self, sequence: u64, bytes: usize, stage: u8) -> [u8; 24] {
        let (kind, dtype, op, endpoint) = self.wire();
        let mut header = [0; 24];
        header[..8].copy_from_slice(&sequence.to_le_bytes());
        header[8..16].copy_from_slice(&(bytes as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(endpoint as u32).to_le_bytes());
        header[20..].copy_from_slice(&[kind, dtype as u8, op as u8, stage]);
        header
    }

    fn reduce(self, inputs: &[Vec<u8>]) -> Vec<u8> {
        let (_, dtype, op, _) = self.wire();
        if matches!(self, Collective::AllReduceFp8ToF32) {
            reduce_fp8_to_f32(inputs)
        } else {
            reduce_bytes(op, dtype, inputs)
        }
    }
}

fn use_replicated_exchange(
    collective: Collective,
    bytes: usize,
    world: usize,
    egress: Option<u64>,
) -> bool {
    let plan = match egress {
        Some(egress) => peer_all_reduce_plan_with_egress(bytes as u64, world, egress),
        None => peer_all_reduce_plan(bytes as u64, world),
    };
    matches!(
        collective,
        Collective::AllReduce(..) | Collective::AllReduceFp8ToF32
    ) && plan == PeerAllReducePlan::Replicated
}

pub(crate) struct PeerGroup {
    slot: usize,
    links: Vec<Option<Link>>,
    #[cfg(all(target_os = "linux", feature = "rdma"))]
    has_rdma: bool,
    profile_group: u128,
    timeout: Duration,
    replicated_egress_bytes: Option<u64>,
    #[cfg(feature = "python")]
    pub(crate) peer_metadata: bool,
    order: Mutex<CollectiveOrder>,
    turn: Condvar,
    pub(crate) requests: requests::Dispatcher,
    failed: AtomicBool,
    binding: Option<GrantBinding>,
    #[cfg(target_os = "linux")]
    local: Option<local::Arena>,
    #[cfg(target_os = "linux")]
    local_shm: bool,
    #[cfg(target_os = "linux")]
    device_lane: Option<gpu::Lane>,
    #[cfg(target_os = "linux")]
    early_input_watch: std::sync::OnceLock<io::Result<()>>,
    #[cfg(target_os = "linux")]
    pub(crate) cuda_send_snapshots: std::sync::OnceLock<Arc<requests::cuda::SnapshotPool>>,
    #[cfg(feature = "control")]
    grant_watch: std::sync::OnceLock<Arc<crate::control::GrantReporter>>,
}

#[derive(Default)]
struct CollectiveOrder {
    submitted: u64,
    completed: u64,
}

impl PeerGroup {
    #[allow(clippy::too_many_arguments)]
    fn new(
        slot: usize,
        links: Vec<Option<Link>>,
        manifest: [u8; 32],
        timeout: Duration,
        replicated_egress_bytes: Option<u64>,
        requests: requests::Dispatcher,
        binding: Option<GrantBinding>,
        #[cfg_attr(not(target_os = "linux"), allow(unused_variables))] use_local: LocalOptions,
    ) -> io::Result<Arc<Self>> {
        #[cfg(target_os = "linux")]
        let (local, device_lane) = {
            let mut arena = if use_local.shm || use_local.ipc {
                let slot_bytes = if use_local.shm { local::SLOT_BYTES } else { 0 };
                local::Arena::negotiate(slot, &links, timeout, &requests, slot_bytes)?
            } else {
                None
            };
            let device_lane = if use_local.ipc && arena.is_some() {
                gpu::Lane::negotiate(
                    slot,
                    &links,
                    timeout,
                    use_local.device.clone(),
                    use_local.ipc_bytes,
                )?
            } else {
                None
            };
            // Device IPC takes precedence. The two-member host path needs
            // registration and a staging reservation at both participants.
            if use_local.cuda_pinned_host
                && links.len() == 2
                && device_lane.is_none()
                && arena.is_some()
                && let Some(pinned) = local::Arena::negotiate_cuda(
                    slot,
                    &links,
                    timeout,
                    &requests,
                    use_local.ipc_bytes,
                    use_local.device.as_ref(),
                )?
            {
                arena = Some(pinned);
            }
            // Preserve the ordinary arena if an expanded payload does not fit.
            if use_local.shm
                && links.len() == 2
                && device_lane.is_none()
                && arena.as_ref().is_some_and(|arena| !arena.has_cuda())
                && use_local.shm_bytes > local::SLOT_BYTES
            {
                arena =
                    local::Arena::negotiate(slot, &links, timeout, &requests, use_local.shm_bytes)?
                        .or(arena);
            }
            if slot == 0 {
                if let Some(lane) = &device_lane {
                    eprintln!(
                        "plait-nccl: local {} lane enabled for {} peers",
                        lane.mode().description(),
                        links.len()
                    );
                }
                if use_local.shm && arena.is_some() {
                    eprintln!(
                        "plait-nccl: local shared-memory lane enabled for {} peers",
                        links.len()
                    );
                }
                if let Some(arena) = arena.as_ref()
                    && arena.slot_bytes() > local::SLOT_BYTES
                {
                    eprintln!(
                        "plait-nccl: local shared-memory payload capacity {} bytes per peer",
                        arena.slot_bytes()
                    );
                }
                if arena.as_ref().is_some_and(local::Arena::has_cuda) {
                    eprintln!("plait-nccl: local CUDA pinned-host lane enabled for 2 peers");
                }
            }
            let arena =
                arena.filter(|arena| use_local.shm || device_lane.is_some() || arena.has_cuda());
            (arena, device_lane)
        };
        #[cfg(all(target_os = "linux", feature = "rdma"))]
        let (links, has_rdma) = {
            let mut links = links;
            let has_rdma = if let Some(options) = &use_local.rdma {
                rdma::negotiate(&mut links, options, &manifest, timeout)?
            } else {
                false
            };
            (links, has_rdma)
        };
        Ok(Arc::new(Self {
            slot,
            links,
            #[cfg(all(target_os = "linux", feature = "rdma"))]
            has_rdma,
            profile_group: u128::from_le_bytes(manifest[..16].try_into().unwrap()),
            timeout,
            replicated_egress_bytes,
            #[cfg(feature = "python")]
            peer_metadata: use_local.peer_metadata,
            order: Mutex::new(CollectiveOrder::default()),
            turn: Condvar::new(),
            requests,
            failed: AtomicBool::new(false),
            binding,
            #[cfg(target_os = "linux")]
            local,
            #[cfg(target_os = "linux")]
            local_shm: use_local.shm,
            #[cfg(target_os = "linux")]
            device_lane,
            #[cfg(target_os = "linux")]
            early_input_watch: std::sync::OnceLock::new(),
            #[cfg(target_os = "linux")]
            cuda_send_snapshots: std::sync::OnceLock::new(),
            #[cfg(feature = "control")]
            grant_watch: std::sync::OnceLock::new(),
        }))
    }

    pub(crate) fn live(&self) -> io::Result<()> {
        if self.is_failed() {
            return Err(io::Error::other("peer communicator has failed"));
        }
        Ok(())
    }

    pub(crate) fn is_failed(&self) -> bool {
        #[cfg(target_os = "linux")]
        if self.local.as_ref().is_some_and(local::Arena::failed) {
            return true;
        }
        self.failed.load(Ordering::Acquire)
    }

    pub(crate) fn poll_failure(&self) -> bool {
        #[cfg(target_os = "linux")]
        if !self.is_failed()
            && let Some(lane) = &self.device_lane
            && let Err(error) = lane.poll_output()
        {
            match error {
                crate::BackendError::WorkerUnavailable(_) => self.fail_unavailable_worker(),
                crate::BackendError::Operation(_) => self.fail(GroupFault::Device),
            }
        }
        self.is_failed()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn has_ascend_lane(&self) -> bool {
        self.device_lane
            .as_ref()
            .is_some_and(|lane| matches!(lane.mode(), gpu::Mode::AscendReadWrite))
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn retire_ascend_lane(&self) -> io::Result<()> {
        let Some(lane) = self
            .device_lane
            .as_ref()
            .filter(|lane| matches!(lane.mode(), gpu::Mode::AscendReadWrite))
        else {
            return Ok(());
        };
        let (order, _) = self
            .turn
            .wait_timeout_while(self.order.lock().unwrap(), self.timeout, |order| {
                order.completed != order.submitted && !self.is_failed()
            })
            .unwrap();
        self.live()?;
        if order.completed != order.submitted {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "waiting for Ascend peer operations before retirement",
            ));
        }
        drop(order);
        lane.drain_output().map_err(io::Error::other)?;
        // The export remains mapped until the importer has finished reading.
        // This exchange also covers the last sequence, which has no successor
        // to prove that the previous output is finished.
        let retired =
            local::exchange(&self.links, &[1], *b"PLAIT-ASCEND-RETIRE----1", self.timeout)?;
        if retired[1 - self.slot] != [1] {
            return Err(io::Error::other("invalid Ascend peer retirement acknowledgment"));
        }
        Ok(())
    }

    pub(crate) fn slot(&self) -> usize {
        self.slot
    }

    pub(crate) fn world(&self) -> usize {
        self.links.len()
    }

    pub(crate) fn profile_group(&self) -> u128 {
        self.profile_group
    }

    pub(crate) fn device_slot(&self, device: DeviceId) -> Option<usize> {
        self.binding
            .as_ref()?
            .devices
            .iter()
            .position(|&id| id == device)
    }

    pub fn cancel(&self) {
        self.close(None);
    }

    pub(crate) fn fail(&self, fault: GroupFault) {
        self.close(Some(fault));
    }

    pub(crate) fn fail_unavailable_worker(&self) {
        #[cfg(feature = "control")]
        if let Some(reporter) = self.grant_watch.get() {
            let first = self.mark_failed();
            reporter.withdraw();
            if first {
                self.disconnect(Some(GroupFault::Device));
            }
            return;
        }
        self.fail(GroupFault::Device);
    }

    fn close(&self, fault: Option<GroupFault>) {
        if self.mark_failed() {
            self.disconnect(fault);
        }
    }

    fn mark_failed(&self) -> bool {
        let _order = self.order.lock().unwrap();
        let first = !self.failed.swap(true, Ordering::AcqRel);
        self.turn.notify_all();
        first
    }

    fn disconnect(&self, _fault: Option<GroupFault>) {
        #[cfg(target_os = "linux")]
        if let Some(lane) = &self.device_lane {
            lane.cancel_replay();
        }
        #[cfg(target_os = "linux")]
        if let Some(arena) = &self.local {
            arena.abort();
        }
        for link in self.links.iter().flatten() {
            let _ = link.collective.shutdown(Shutdown::Both);
            let _ = link.direct.shutdown(Shutdown::Both);
            for stripe in link.stripes.iter().chain(&link.direct_stripes) {
                let _ = stripe.shutdown(Shutdown::Both);
            }
            #[cfg(all(target_os = "linux", feature = "rdma"))]
            if let Some(lane) = &link.rdma {
                lane.abort();
            }
        }
        self.requests.discard_idle_buffers();
        #[cfg(feature = "control")]
        if let Some(watch) = self.grant_watch.get() {
            watch.closed(_fault);
        }
    }

    #[cfg(feature = "control")]
    pub(crate) fn watch_grant(&self, reporter: Arc<crate::control::GrantReporter>) {
        assert!(
            self.grant_watch.set(reporter).is_ok(),
            "one watcher per communicator"
        );
    }

    pub(crate) fn manifest_digest(&self) -> Option<[u8; 32]> {
        let binding = self.binding.as_ref()?;
        (!self.is_failed()).then_some(binding.digest)
    }

    #[cfg(feature = "python")]
    pub(crate) fn local_grant(&self) -> Option<plait_core::group::WorkerGrant> {
        let binding = self.binding.as_ref()?;
        (!self.is_failed()).then_some(binding.local_grant)
    }

    fn link(&self, slot: usize) -> &Link {
        self.links[slot].as_ref().expect("remote participant")
    }

    fn partners(&self) -> impl Iterator<Item = usize> + '_ {
        let world = self.links.len();
        let pivot = if world % 2 == 0 { world - 1 } else { world };
        (0..pivot).filter_map(move |round| {
            // Circle schedule. An odd group has one idle slot per round.
            let peer = if self.slot == pivot {
                round
            } else if self.slot == round {
                pivot
            } else {
                (2 * round + pivot - self.slot) % pivot
            };
            (peer < world).then_some(peer)
        })
    }

    fn exchange(
        &self,
        peer: usize,
        header: &[u8; 24],
        outgoing: &[u8],
        incoming: &mut [u8],
    ) -> io::Result<()> {
        let link = self.link(peer);
        #[cfg(all(target_os = "linux", feature = "rdma"))]
        if link.rdma.is_some() {
            return frame::exchange_links(
                std::iter::once((peer, link, outgoing, incoming)),
                header,
                self.timeout,
                &mut Timer::new(false),
                None,
            );
        }
        frame::exchange_pair(
            peer,
            &link.collective,
            header,
            outgoing,
            incoming,
            self.timeout,
        )
    }

    fn use_tcp_pipeline(&self) -> bool {
        #[cfg(all(target_os = "linux", feature = "rdma"))]
        if self.has_rdma {
            return false;
        }
        true
    }

    #[cfg(test)]
    pub fn execute(&self, collective: Collective, input: &[u8]) -> io::Result<Vec<u8>> {
        self.execute_timed(
            collective,
            input,
            &mut Timer::new(false),
            &mut Timer::new(false),
        )
    }

    pub(crate) fn execute_timed(
        &self,
        collective: Collective,
        input: &[u8],
        wire: &mut Timer,
        fold: &mut Timer,
    ) -> io::Result<Vec<u8>> {
        let sequence = self.reserve(Ok)?;
        self.execute_reserved(sequence, collective, input, wire, fold)
    }

    fn reserve<T>(&self, admit: impl FnOnce(u64) -> io::Result<T>) -> io::Result<T> {
        let mut order = self.order.lock().unwrap();
        self.live()?;
        let next = order
            .submitted
            .checked_add(1)
            .ok_or_else(|| io::Error::other("peer collective sequence exhausted"))?;
        let value = admit(order.submitted)?;
        order.submitted = next;
        Ok(value)
    }

    fn execute_reserved(
        &self,
        sequence: u64,
        collective: Collective,
        input: &[u8],
        wire: &mut Timer,
        fold: &mut Timer,
    ) -> io::Result<Vec<u8>> {
        self.execute_in_order(
            sequence,
            || Ok(()),
            || self.run(collective, sequence, input, wire, fold),
        )
    }

    fn execute_in_order<T>(
        &self,
        sequence: u64,
        stage: impl FnOnce() -> io::Result<()>,
        execute: impl FnOnce() -> io::Result<T>,
    ) -> io::Result<T> {
        let order = self
            .turn
            .wait_while(self.order.lock().unwrap(), |order| {
                order.completed != sequence && !self.is_failed()
            })
            .unwrap();
        self.live()?;
        drop(order);
        let result = (|| {
            // Staging touches the other device bank. Peers cannot reuse
            // the bank still being read until this call advertises arrival.
            stage()?;
            #[cfg(target_os = "linux")]
            if let Some(lane) = &self.device_lane {
                lane.drain_output().map_err(io::Error::other)?;
                self.live()?;
            }
            execute()
        })();
        match &result {
            Ok(_) => {
                self.order.lock().unwrap().completed += 1;
                self.turn.notify_all();
            }
            Err(error) if error.kind() == io::ErrorKind::Unsupported => self.cancel(),
            Err(error) => match error
                .get_ref()
                .and_then(|error| error.downcast_ref::<crate::BackendError>())
            {
                Some(crate::BackendError::WorkerUnavailable(_)) => self.fail_unavailable_worker(),
                Some(crate::BackendError::Operation(_)) => self.fail(GroupFault::Device),
                None => self.fail(GroupFault::Transport),
            },
        }
        result
    }

    fn run(
        &self,
        collective: Collective,
        sequence: u64,
        input: &[u8],
        wire: &mut Timer,
        fold: &mut Timer,
    ) -> io::Result<Vec<u8>> {
        let (_, dtype, op, _) = collective.wire();
        if matches!(
            collective,
            Collective::AllReduce(..) | Collective::ReduceScatter(..) | Collective::Reduce(..)
        ) && (dtype == DataType::Float64
            || (!matches!(
                dtype,
                DataType::Float16 | DataType::Bfloat16 | DataType::Float32 | DataType::Float8e4m3
            ) && op != ReduceOp::Sum))
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "unsupported host reduction",
            ));
        }
        #[cfg(target_os = "linux")]
        if let Some(arena) = &self.local {
            let bytes = input.len();
            let pinned_sum = matches!(
                collective,
                Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum)
            ) && arena.supports_cuda(bytes);
            if arena.has_cuda() && !self.local_shm && !pinned_sum {
                return self.run_transport(collective, sequence, input, wire, fold);
            }
            let header = collective.header(sequence, bytes, 0);
            let replicated = bytes <= local::SLOT_BYTES
                && use_replicated_exchange(
                    collective,
                    bytes,
                    self.world(),
                    self.replicated_egress_bytes,
                );
            let large_sum = self.world() == 2
                && bytes > local::SLOT_BYTES
                && matches!(
                    collective,
                    Collective::AllReduce(
                        DataType::Bfloat16 | DataType::Float16 | DataType::Float32,
                        ReduceOp::Sum
                    )
                );
            let use_payload = self.local_shm
                && bytes <= arena.slot_bytes()
                && matches!(collective, Collective::AllReduce(..))
                && (replicated || large_sum);
            if let Some(output) = arena.run(
                self,
                sequence,
                header,
                use_payload.then_some(input),
                |buffers| reduce_slices(op, dtype, buffers),
                wire,
                fold,
            )? {
                return Ok(output);
            }
        }
        self.run_transport(collective, sequence, input, wire, fold)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn device_collective(
        &self,
        collective: Collective,
        bytes: usize,
        output: u64,
    ) -> Option<DeviceCollective> {
        use DataType::{Bfloat16, Float16, Float32};
        use plait_collective::ipc::PeerSumType;
        let Some(lane) = self.device_lane.as_ref() else {
            return (matches!(collective, Collective::AllReduce(Bfloat16, ReduceOp::Sum))
                && output != 0
                && self
                    .local
                    .as_ref()
                    .is_some_and(|arena| arena.supports_cuda(bytes)))
            .then_some(DeviceCollective::PinnedBf16);
        };
        if !lane.supports(bytes) {
            return None;
        }
        if matches!(lane.mode(), gpu::Mode::AscendReadWrite) {
            return (matches!(collective, Collective::AllReduce(Bfloat16, ReduceOp::Sum))
                && bytes % 32 == 0
                && output != 0
                && output % 32 == 0)
                .then_some(DeviceCollective::Sum(PeerSumType::Bfloat16));
        }
        match collective {
            Collective::AllReduce(Float32, ReduceOp::Sum) => {
                Some(DeviceCollective::Sum(PeerSumType::Float32))
            }
            Collective::AllReduce(Float16, ReduceOp::Sum) => {
                Some(DeviceCollective::Sum(PeerSumType::Float16))
            }
            Collective::AllReduce(Bfloat16, ReduceOp::Sum) => {
                Some(DeviceCollective::Sum(PeerSumType::Bfloat16))
            }
            Collective::AllGather(_)
                if matches!(
                    lane.mode(),
                    gpu::Mode::CudaReadOnly | gpu::Mode::CudaReadOnlyReplay
                ) =>
            {
                Some(DeviceCollective::AllGather)
            }
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn capture_replay(
        &self,
        operation: Option<DeviceCollective>,
        buffers: DeviceBuffers,
    ) -> Result<bool, crate::BackendError> {
        let dtype = match operation {
            Some(DeviceCollective::Sum(dtype)) => Some(dtype),
            _ => None,
        };
        self.device_lane
            .as_ref()
            .map_or(Ok(false), |lane| lane.capture_replay(dtype, buffers))
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn execute_device_timed(
        self: &Arc<Self>,
        collective: Collective,
        operation: DeviceCollective,
        buffers: DeviceBuffers,
        runtime: &dyn crate::DeviceRuntime,
        phases: &mut crate::profile::Phases,
    ) -> io::Result<()> {
        if matches!(operation, DeviceCollective::AllGather)
            && self
                .device_lane
                .as_ref()
                .is_some_and(gpu::Lane::early_gather)
            && let Err(error) = self
                .early_input_watch
                .get_or_init(|| local::watch_early_input(self))
        {
            self.fail(GroupFault::Transport);
            return Err(io::Error::new(error.kind(), error.to_string()));
        }
        self.execute_device_reserved(
            self.reserve(Ok)?,
            collective,
            operation,
            buffers,
            runtime,
            phases,
        )
    }

    #[cfg(target_os = "linux")]
    fn execute_device_reserved(
        &self,
        sequence: u64,
        collective: Collective,
        operation: DeviceCollective,
        buffers: DeviceBuffers,
        runtime: &dyn crate::DeviceRuntime,
        phases: &mut crate::profile::Phases,
    ) -> io::Result<()> {
        let lane = self.device_lane.as_ref();
        let arena = self
            .local
            .as_ref()
            .expect("device lane needs local rendezvous");
        let bytes = buffers.bytes;
        let (_, scalar, _, _) = collective.wire();
        let bank = local::Arena::bank(sequence);
        let early = matches!(operation, DeviceCollective::AllGather)
            && self.early_input_watch.get().is_some_and(Result::is_ok);
        let mut staged = false;
        let result = self.execute_in_order(
            sequence,
            || {
                phases
                    .sync
                    .measure(|| {
                        let Some(lane) = lane else {
                            return arena.stage_cuda(bank, buffers);
                        };
                        if early {
                            staged = true;
                            lane.publish_gather(bank, sequence + 1, buffers)
                        } else {
                            lane.publish(bank, buffers)
                        }
                    })
                    .map_err(io::Error::other)
            },
            || {
                let header = collective.header(sequence, bytes, 0);
                let output = phases.collective.measure(|| {
                    let proposal = if early {
                        local::Route::DeviceEarlyInput
                    } else {
                        local::Route::Device
                    };
                    let (_, route) =
                        arena.arrive(self, sequence, header, proposal, None, &mut phases.wire)?;
                    self.live()?;
                    if route == local::Route::DeviceEarlyInput {
                        let lane = lane.expect("early input requires a device lane");
                        phases
                            .wire
                            .measure(|| lane.enqueue_gather(bank, sequence + 1, buffers))
                            .map_err(io::Error::other)?;
                        return Ok(None);
                    }
                    if route == local::Route::Device {
                        let Some(lane) = lane else {
                            phases
                                .fold
                                .measure(|| arena.fold_cuda(bank, buffers))
                                .map_err(io::Error::other)?;
                            // Other collectives can skip this arena. Confirm
                            // that both GPU readers retired before the bank
                            // can be reused at a later eligible sequence.
                            phases.wire.measure(|| {
                                arena.collect_reduced(self, sequence, 0, false, |_| Ok(()))
                            })?;
                            return Ok(None);
                        };
                        let dtype = match operation {
                            DeviceCollective::Sum(dtype) => dtype,
                            DeviceCollective::AllGather => {
                                phases
                                    .wire
                                    .measure(|| lane.all_gather(bank, buffers))
                                    .map_err(io::Error::other)?;
                                return Ok(None);
                            }
                            DeviceCollective::PinnedBf16 => {
                                unreachable!("host arena owns the route")
                            }
                        };
                        let width = scalar.bytes();
                        if !lane.reduce_sharded(bytes) {
                            let count = (bytes / width) as i32;
                            phases
                                .fold
                                .measure(|| lane.fold(bank, dtype, count, buffers))
                                .map_err(io::Error::other)?;
                        } else {
                            let ranges = gpu::shard_ranges(bytes, self.world());
                            let shard = &ranges[self.slot];
                            phases
                                .fold
                                .measure(|| {
                                    lane.reduce_shard(
                                        bank,
                                        dtype,
                                        (shard.len() / width) as i32,
                                        shard,
                                        buffers,
                                    )
                                })
                                .map_err(io::Error::other)?;
                            phases
                                .wire
                                .measure(|| lane.gather(self, arena, sequence, &ranges, buffers))?;
                        }
                        return Ok(None);
                    }

                    // A host-staged request at the same sequence votes for TCP.
                    // Retain the original input until the route is selected.
                    if early {
                        let lane = lane.expect("early input requires a device lane");
                        phases
                            .download
                            .measure(|| lane.wait(buffers.stream))
                            .map_err(io::Error::other)?;
                    }
                    let mut input = vec![0; bytes];
                    phases
                        .download
                        .measure(|| runtime.copy_device_to_host(buffers.input, &mut input))
                        .map_err(io::Error::other)?;
                    self.run_transport(
                        collective,
                        sequence,
                        &input,
                        &mut phases.wire,
                        &mut phases.fold,
                    )
                    .map(Some)
                })?;
                self.live()?;
                if let Some(output) = output {
                    phases
                        .upload
                        .measure(|| runtime.copy_host_to_device(buffers.output, &output))
                        .map_err(io::Error::other)?;
                    if buffers.wait_for_output {
                        runtime.synchronize_stream(0).map_err(io::Error::other)?;
                    }
                }
                Ok(())
            },
        );
        if staged && result.is_err() {
            // A failed arrival can leave a producer copy on this stream.
            // Drain it before this call releases its bank and caller input.
            let _ = lane
                .expect("early input requires a device lane")
                .wait(buffers.stream);
        }
        result
    }

    fn run_transport(
        &self,
        collective: Collective,
        sequence: u64,
        input: &[u8],
        wire: &mut Timer,
        fold: &mut Timer,
    ) -> io::Result<Vec<u8>> {
        let world = self.links.len();
        let bytes = input.len();
        let header = collective.header(sequence, bytes, 0);
        let (_, dtype, op, endpoint) = collective.wire();
        let replicated =
            use_replicated_exchange(collective, bytes, world, self.replicated_egress_bytes);
        if replicated {
            let header = collective.header(sequence, bytes, REPLICATED_EXCHANGE);
            if world == 2
                && let Collective::AllReduce(dtype, op) = collective
            {
                let mut remote = vec![0; bytes];
                wire.measure(|| self.exchange(1 - self.slot, &header, input, &mut remote))?;
                let inputs = if self.slot == 0 {
                    [input, remote.as_slice()]
                } else {
                    [remote.as_slice(), input]
                };
                return Ok(fold.measure(|| reduce_slices(op, dtype, &inputs)));
            }
            let mut inputs = vec![vec![0; bytes]; world];
            inputs[self.slot].copy_from_slice(input);
            let peers = self.links.iter().zip(&mut inputs).enumerate().filter_map(
                |(peer, (link, received))| {
                    Some((peer, link.as_ref()?, input, received.as_mut_slice()))
                },
            );
            frame::exchange_links(peers, &header, self.timeout, wire, None)?;
            return Ok(fold.measure(|| collective.reduce(&inputs)));
        }
        if self.use_tcp_pipeline()
            && (world == 2 || (world > 2 && bytes / world >= MIN_MULTI_PIPELINE_SHARD_BYTES))
            && matches!(
                collective,
                Collective::AllReduce(DataType::Float16 | DataType::Bfloat16, ReduceOp::Sum)
            )
        {
            if world == 2
                && !self.link(1 - self.slot).stripes.is_empty()
                && bytes >= striped::MIN_STRIPED_BYTES
            {
                return self.striped_sum(collective, sequence, input, wire, fold);
            }
            return self.pipeline_sum(collective, sequence, input, wire, fold);
        }
        match collective {
            Collective::AllReduce(..)
            | Collective::ReduceScatter(..)
            | Collective::AllReduceFp8ToF32 => {
                let trace = frame::ShardTrace::new(self, sequence);
                let ranges = shard_ranges(bytes, dtype.bytes(), world);
                let inputs = self.contributions(&header, input, &ranges, wire, trace.as_ref())?;
                let fp8 = matches!(collective, Collective::AllReduceFp8ToF32);
                let reduced = fold.measure(|| collective.reduce(&inputs));
                if matches!(collective, Collective::ReduceScatter(..)) {
                    return Ok(reduced);
                }
                let output_width = if fp8 { 4 } else { 1 };
                let total = bytes
                    .checked_mul(output_width)
                    .ok_or_else(|| io::Error::other("reduction size overflow"))?;
                let mut output = vec![0; total];
                let header = collective.header(sequence, bytes, 1);
                self.gather(
                    &header,
                    &reduced,
                    &mut output,
                    ranges.iter().map(|range| range.len() * output_width),
                    wire,
                    trace.as_ref(),
                )?;
                Ok(output)
            }
            Collective::AllGather(_) => {
                let trace = frame::ShardTrace::new(self, sequence);
                let total = bytes
                    .checked_mul(world)
                    .ok_or_else(|| io::Error::other("gather size overflow"))?;
                let mut output = vec![0; total];
                self.gather(
                    &header,
                    input,
                    &mut output,
                    std::iter::repeat_n(bytes, world),
                    wire,
                    trace.as_ref(),
                )?;
                Ok(output)
            }
            Collective::Broadcast(..) => {
                let mut output = input.to_vec();
                if self.slot == endpoint {
                    for peer in self.partners() {
                        wire.measure(|| self.exchange(peer, &header, input, &mut []))?;
                    }
                } else {
                    wire.measure(|| self.exchange(endpoint, &header, &[], &mut output))?;
                }
                Ok(output)
            }
            Collective::Reduce(..) => {
                if self.slot == endpoint {
                    let mut contributions = vec![vec![0; bytes]; world];
                    contributions[self.slot].copy_from_slice(input);
                    for peer in self.partners() {
                        wire.measure(|| {
                            self.exchange(peer, &header, &[], &mut contributions[peer])
                        })?;
                    }
                    Ok(fold.measure(|| reduce_bytes(op, dtype, &contributions)))
                } else {
                    wire.measure(|| self.exchange(endpoint, &header, input, &mut []))?;
                    Ok(Vec::new())
                }
            }
        }
    }

    fn pipeline_sum(
        &self,
        collective: Collective,
        sequence: u64,
        input: &[u8],
        wire: &mut Timer,
        fold: &mut Timer,
    ) -> io::Result<Vec<u8>> {
        let trace = frame::ShardTrace::new(self, sequence);
        let (_, dtype, op, _) = collective.wire();
        let world = self.links.len();
        let ranges = shard_ranges(input.len(), dtype.bytes(), world);
        let own = ranges[self.slot].clone();
        let local = &input[own.clone()];
        let mut contributions = vec![vec![0; local.len()]; world - 1];
        let mut output = vec![0; input.len()];
        let (mut before, tail) = output.split_at_mut(own.start);
        let (gather_send, mut after) = tail.split_at_mut(own.len());
        // The lane order is also the order of the remote operands.
        let mut lanes: Vec<_> = (0..world)
            .filter(|&peer| peer != self.slot)
            .zip(&mut contributions)
            .map(|(peer, received)| {
                let range = ranges[peer].clone();
                let rest = if peer < self.slot {
                    &mut before
                } else {
                    &mut after
                };
                let (gather_recv, remaining) = std::mem::take(rest).split_at_mut(range.len());
                *rest = remaining;
                frame::ScatterGatherLane::new(
                    peer,
                    &self.link(peer).collective,
                    &input[range],
                    received,
                    gather_recv,
                )
            })
            .collect();
        frame::ScatterGather {
            scatter_header: collective.header(sequence, input.len(), 0),
            gather_header: collective.header(sequence, input.len(), 1),
            gather_send,
        }
        .run(
            &mut lanes,
            self.timeout,
            wire,
            trace.as_ref(),
            |start, lanes, result| {
                let block = start..start + result.len();
                fold.measure(|| {
                    let local = &local[block.clone()];
                    if let [lane] = lanes {
                        let remote = &lane.contribution()[block];
                        fold_half_pair(self.slot, dtype, local, remote, result);
                    } else if let [first, second, third] = lanes
                        && dtype == DataType::Bfloat16
                    {
                        let mut ordered = [
                            local,
                            &first.contribution()[block.clone()],
                            &second.contribution()[block.clone()],
                            &third.contribution()[block],
                        ];
                        ordered[..=self.slot].rotate_left(1);
                        if !host_reduce::try_sum_bf16_into(ordered, result) {
                            result.copy_from_slice(&reduce_slices(op, dtype, &ordered));
                        }
                    } else {
                        let mut ordered = Vec::with_capacity(world);
                        ordered
                            .extend(lanes.iter().map(|lane| &lane.contribution()[block.clone()]));
                        ordered.insert(self.slot, local);
                        result.copy_from_slice(&reduce_slices(op, dtype, &ordered));
                    }
                });
            },
        )?;
        Ok(output)
    }

    fn contributions(
        &self,
        header: &[u8; 24],
        input: &[u8],
        ranges: &[Range<usize>],
        wire: &mut Timer,
        trace: Option<&frame::ShardTrace>,
    ) -> io::Result<Vec<Vec<u8>>> {
        let own = ranges[self.slot].clone();
        let mut contributions = vec![vec![0; own.len()]; self.links.len()];
        contributions[self.slot].copy_from_slice(&input[own]);
        let peers = self
            .links
            .iter()
            .zip(&mut contributions)
            .enumerate()
            .filter_map(|(peer, (link, received))| {
                Some((
                    peer,
                    link.as_ref()?,
                    &input[ranges[peer].clone()],
                    received.as_mut_slice(),
                ))
            });
        frame::exchange_links(peers, header, self.timeout, wire, trace)?;
        Ok(contributions)
    }

    fn gather(
        &self,
        header: &[u8; 24],
        input: &[u8],
        mut output: &mut [u8],
        shard_lengths: impl Iterator<Item = usize>,
        wire: &mut Timer,
        trace: Option<&frame::ShardTrace>,
    ) -> io::Result<()> {
        let peers =
            self.links
                .iter()
                .zip(shard_lengths)
                .enumerate()
                .filter_map(|(peer, (link, bytes))| {
                    let (shard, rest) = std::mem::take(&mut output).split_at_mut(bytes);
                    output = rest;
                    if let Some(link) = link {
                        Some((peer, link, input, shard))
                    } else {
                        shard.copy_from_slice(input);
                        None
                    }
                });
        frame::exchange_links(peers, header, self.timeout, wire, trace)
    }

    pub fn send(self: &Arc<Self>, peer: usize, dtype: DataType, input: Vec<u8>) -> io::Result<()> {
        self.send_host_input(peer, dtype, requests::HostInput::Fresh(input))
    }

    pub(crate) fn send_host_input(
        self: &Arc<Self>,
        peer: usize,
        dtype: DataType,
        input: requests::HostInput,
    ) -> io::Result<()> {
        self.enqueue_direct(peer, DirectKind::Tensor(dtype), DirectPayload::Host(input))
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn send_metadata(self: &Arc<Self>, peer: usize, input: Vec<u8>) -> io::Result<()> {
        if input.len() > DIRECT_METADATA_LIMIT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "peer metadata exceeds limit",
            ));
        }
        self.enqueue_direct(
            peer,
            DirectKind::Metadata,
            DirectPayload::Host(requests::HostInput::Fresh(input)),
        )
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn send_cuda(
        self: &Arc<Self>,
        peer: usize,
        dtype: DataType,
        input: requests::cuda::Snapshot,
        admission: requests::Admission,
    ) -> io::Result<()> {
        self.enqueue_direct(
            peer,
            DirectKind::Tensor(dtype),
            DirectPayload::Cuda(input, admission),
        )
    }

    fn enqueue_direct(
        self: &Arc<Self>,
        peer: usize,
        kind: DirectKind,
        payload: DirectPayload,
    ) -> io::Result<()> {
        self.live()?;
        let log = profile::direct_log();
        let link = self.link(peer);
        let mut queue = link.direct_write.lock().unwrap();
        self.live()?;
        if queue.is_none() {
            let stream = link.direct.try_clone()?;
            #[cfg(target_os = "linux")]
            let collective = link.collective.try_clone()?;
            #[cfg(target_os = "linux")]
            let direct_stripes = link
                .direct_stripes
                .iter()
                .map(TcpStream::try_clone)
                .collect::<io::Result<Vec<_>>>()?;
            #[cfg(target_os = "linux")]
            let timeout = self.timeout;
            let group = Arc::downgrade(self);
            let endpoint = (self.profile_group(), self.slot(), peer);
            let (send, recv) = sync_channel::<DirectMessage>(requests::QUEUE_DEPTH);
            // An NCCL caller can enqueue a send before posting its receive.
            // A per-link writer keeps the group thread free to post that receive.
            thread::Builder::new()
                .name("plait-peer-send".to_owned())
                .spawn(move || {
                    while let Ok(DirectMessage {
                        kind,
                        payload,
                        queued_at,
                    }) = recv.recv()
                    {
                        let queue_delay =
                            queued_at.map(|start| start.elapsed()).unwrap_or_default();
                        let mut staging = Timer::new(log.is_some());
                        let payload = staging.measure(|| match payload {
                            DirectPayload::Host(bytes) => Some(bytes),
                            #[cfg(target_os = "linux")]
                            DirectPayload::Cuda(staged, _admission) => {
                                group.upgrade().and_then(|group| {
                                    let DirectKind::Tensor(dtype) = kind else {
                                        unreachable!("a CUDA snapshot is a tensor");
                                    };
                                    staged
                                        .readback(&group, peer, dtype)
                                        .ok()
                                        .map(requests::HostInput::Fresh)
                                })
                            }
                        });
                        let Some(payload) = payload else {
                            break;
                        };
                        let bytes = payload.as_slice();
                        let header = direct_header(kind.tag(), bytes.len());
                        let mut wire = Timer::new(log.is_some());
                        #[cfg(target_os = "linux")]
                        let written = wire.measure(|| {
                            if striped_direct(kind, bytes.len(), &direct_stripes) {
                                frame::write_direct_striped(
                                    &stream,
                                    &direct_stripes,
                                    &collective,
                                    &header,
                                    bytes,
                                    timeout,
                                )
                            } else {
                                frame::write_direct(
                                    &stream,
                                    &collective,
                                    &header,
                                    bytes,
                                    timeout,
                                )
                            }
                        });
                        #[cfg(not(target_os = "linux"))]
                        let written = wire.measure(|| frame::write(&stream, &header, bytes));
                        if written.is_err() {
                            if let Some(group) = group.upgrade() {
                                group.fail(GroupFault::Transport);
                            }
                            break;
                        }
                        if let Some(log) = log
                            && let DirectKind::Tensor(dtype) = kind
                        {
                            profile::record_direct(
                                log,
                                endpoint,
                                "write",
                                dtype,
                                bytes.len(),
                                [queue_delay, staging.elapsed(), wire.elapsed()],
                            );
                        }
                        if matches!(&payload, requests::HostInput::Cached(..))
                            && let Some(group) = group.upgrade()
                        {
                            group.requests.recycle_host_input(payload, || !group.is_failed());
                        }
                    }
                })?;
            *queue = Some(send);
        }
        let sender = queue.as_ref().unwrap();
        let message = DirectMessage {
            kind,
            payload,
            queued_at: log.map(|_| Instant::now()),
        };
        // A full queue means the peer is applying backpressure. The writer
        // releases credit on progress, or closes the queue on socket failure.
        let result = sender
            .send(message)
            .map_err(|error| io::Error::other(format!("peer send queue: {error}")));
        if result.is_err() {
            self.fail(GroupFault::Transport);
        }
        result
    }

    pub fn recv(&self, peer: usize, dtype: DataType, bytes: usize) -> io::Result<Vec<u8>> {
        self.recv_direct(peer, DirectKind::Tensor(dtype), bytes..=bytes)
    }

    #[cfg(any(feature = "python", test))]
    pub(crate) fn recv_metadata(&self, peer: usize) -> io::Result<Vec<u8>> {
        let bytes = self.recv_direct(peer, DirectKind::Metadata, 0..=DIRECT_METADATA_LIMIT)?;
        self.live()?;
        Ok(bytes)
    }

    fn recv_direct(
        &self,
        peer: usize,
        kind: DirectKind,
        allowed_bytes: std::ops::RangeInclusive<usize>,
    ) -> io::Result<Vec<u8>> {
        self.live()?;
        let link = self.link(peer);
        let _reading = link.direct_read.lock().unwrap();
        let mut stream = &link.direct;
        let result = (|| {
            let mut header = [0; 9];
            stream.read_exact(&mut header)?;
            let bytes = usize::try_from(u64::from_le_bytes(header[1..].try_into().unwrap())).ok();
            let Some(bytes) = bytes.filter(|size| allowed_bytes.contains(size)) else {
                return Err(io::Error::other(
                    "peer sent an invalid point-to-point length",
                ));
            };
            if header[0] != kind.tag() {
                return Err(io::Error::other(
                    "peer sent a different point-to-point descriptor",
                ));
            }
            let mut payload = vec![0; bytes];
            #[cfg(target_os = "linux")]
            if striped_direct(kind, bytes, &link.direct_stripes) {
                frame::read_direct_striped(
                    stream,
                    &link.direct_stripes,
                    &link.collective,
                    &mut payload,
                    self.timeout,
                )?;
                return Ok(payload);
            }
            stream.read_exact(&mut payload)?;
            Ok(payload)
        })();
        if result.is_err() {
            self.fail(GroupFault::Transport);
        }
        result
    }
}

impl Drop for PeerGroup {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn direct_header(tag: u8, bytes: usize) -> [u8; 9] {
    let mut header = [0; 9];
    header[0] = tag;
    header[1..].copy_from_slice(&(bytes as u64).to_le_bytes());
    header
}

#[cfg(target_os = "linux")]
fn striped_direct(kind: DirectKind, bytes: usize, extra: &[TcpStream]) -> bool {
    matches!(kind, DirectKind::Tensor(_)) && bytes >= MIN_DIRECT_STRIPE_BYTES && !extra.is_empty()
}

fn shard_ranges(bytes: usize, width: usize, world: usize) -> Vec<Range<usize>> {
    let elements = (bytes / width) as u64;
    (0..world)
        .scan(0, |start, slot| {
            let end = *start + peer_shard_elements(elements, world, slot) as usize * width;
            let range = *start..end;
            *start = end;
            Some(range)
        })
        .collect()
}

fn fold_half_pair(slot: usize, dtype: DataType, local: &[u8], peer: &[u8], output: &mut [u8]) {
    let [first, second] = if slot == 0 {
        [local, peer]
    } else {
        [peer, local]
    };
    let reduced = match dtype {
        DataType::Float16 => host_reduce::try_sum_fp16_pair_into(first, second, output),
        DataType::Bfloat16 => host_reduce::try_sum_bf16_into([first, second], output),
        _ => unreachable!("pipeline sum requires a half-precision type"),
    };
    if !reduced {
        output.copy_from_slice(&reduce_slices(ReduceOp::Sum, dtype, &[first, second]));
    }
}

#[cfg(test)]
mod tests;
