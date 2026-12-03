#![allow(clippy::not_unsafe_ptr_arg_deref)]
//! NCCL-compatible C ABI for Plait.
//!
//! This exposes the collective surface used by vLLM's `pynccl_wrapper`.
//! CUDA, ROCm, Huawei CANN, and PPU
//! adapters are selected at runtime; group and point-to-point transport is
//! shared. Host-staged TCP is the fallback, with shared-memory two-level
//! allreduce when the host layout is declared.

use std::collections::HashMap;
use std::ffi::CString;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use cudarc::driver::CudaContext;
use half::{bf16, f16};
use plait_core::group::GroupFault;

mod backend;
mod communicator;
mod compatibility;
#[cfg(feature = "control")]
mod control;
mod cross;
mod host_reduce;
mod ipc;
mod kernel;
mod native;
mod p2p;
mod p2p_group;
mod peer;
mod profile;
#[cfg(feature = "python")]
mod python_control;
mod shm;

use backend::{
    BackendError, CudaRuntime, DeviceRuntime, HostCopyRuntime, HuaweiRuntime, PpuRuntime,
};
#[cfg(feature = "control")]
pub use control::{
    JoinGroup, join_committed_context_group, join_committed_decode_context_group,
    join_committed_expert_group, join_committed_group, join_committed_model_group,
};
use peer::{Collective, PeerGroup};
#[cfg(feature = "control")]
pub use peer::{ContextParallelLayout, ExpertParallelLayout};
pub use peer::{
    Endpoint as PeerEndpoint, Listener as PeerListener, RanklessListener, RanklessMember,
};

pub type NcclResult = i32;
pub const NCCL_SUCCESS: NcclResult = 0;
pub const NCCL_UNHANDLED_CUDA_ERROR: NcclResult = 1;
pub const NCCL_SYSTEM_ERROR: NcclResult = 2;
pub const NCCL_INTERNAL_ERROR: NcclResult = 3;
pub const NCCL_INVALID_ARGUMENT: NcclResult = 4;
pub const NCCL_INVALID_USAGE: NcclResult = 5;
pub const NCCL_REMOTE_ERROR: NcclResult = 6;
pub const NCCL_IN_PROGRESS: NcclResult = 7;
pub const NCCL_UNSUPPORTED: NcclResult = NCCL_INVALID_USAGE;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcclUniqueId {
    pub internal: [u8; 128],
}

#[repr(C)]
pub struct NcclCommProperties {
    pub size: usize,
    pub magic: u32,
    pub version: u32,
    pub rank: i32,
    pub n_ranks: i32,
    pub cuda_dev: i32,
    pub nvml_dev: i32,
    pub device_api_support: bool,
    pub multimem_support: bool,
    pub gin_type: i32,
    pub n_lsa_teams: i32,
    pub host_rma_support: bool,
    pub railed_gin_type: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DataType {
    Int8 = 0,
    Uint8 = 1,
    Int32 = 2,
    Uint32 = 3,
    Int64 = 4,
    Uint64 = 5,
    Float16 = 6,
    Float32 = 7,
    Float64 = 8,
    Bfloat16 = 9,
    Float8e4m3 = 10,
    Float8e5m2 = 11,
}

impl DataType {
    fn from_raw(value: i32) -> Option<Self> {
        Some(match value {
            0 => Self::Int8,
            1 => Self::Uint8,
            2 => Self::Int32,
            3 => Self::Uint32,
            4 => Self::Int64,
            5 => Self::Uint64,
            6 => Self::Float16,
            7 => Self::Float32,
            8 => Self::Float64,
            9 => Self::Bfloat16,
            10 => Self::Float8e4m3,
            11 => Self::Float8e5m2,
            _ => return None,
        })
    }
    fn bytes(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Float8e4m3 | Self::Float8e5m2 => 1,
            Self::Float16 | Self::Bfloat16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Int64 | Self::Uint64 | Self::Float64 => 8,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ReduceOp {
    Sum = 0,
    Prod = 1,
    Max = 2,
    Min = 3,
    Avg = 4,
}

impl ReduceOp {
    fn from_raw(value: i32) -> Option<Self> {
        Some(match value {
            0 => Self::Sum,
            1 => Self::Prod,
            2 => Self::Max,
            3 => Self::Min,
            4 => Self::Avg,
            _ => return None,
        })
    }
}

struct Network {
    root: Option<TcpStream>,
    peers: Vec<TcpStream>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Cuda,
    Rocm,
    Huawei,
    Ppu,
}

struct HostLayout {
    groups: Vec<Vec<usize>>,
    group: usize,
    index: usize,
    leader: usize,
}

impl HostLayout {
    fn from_env(world: usize, rank: usize) -> Result<Option<Self>, String> {
        let Ok(spec) = std::env::var("PLAIT_NCCL_HOSTS") else {
            return Ok(None);
        };
        let mut groups = Vec::new();
        for part in spec.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (start, end) = if let Some((left, right)) = part.split_once('-') {
                let start = left
                    .trim()
                    .parse::<usize>()
                    .map_err(|error| format!("host range start: {error}"))?;
                let end = right
                    .trim()
                    .parse::<usize>()
                    .map_err(|error| format!("host range end: {error}"))?;
                (start, end)
            } else {
                let value = part
                    .parse::<usize>()
                    .map_err(|error| format!("host rank: {error}"))?;
                (value, value)
            };
            if start > end || end >= world {
                return Err(format!("host range {part} is outside world {world}"));
            }
            groups.push((start..=end).collect::<Vec<_>>());
        }
        if groups.iter().flatten().count() != world {
            return Err("PLAIT_NCCL_HOSTS must cover each rank exactly once".to_owned());
        }
        groups.sort_by_key(|group| group.first().copied().unwrap_or(usize::MAX));
        let mut seen = vec![false; world];
        for group in &groups {
            for &item in group {
                if std::mem::replace(&mut seen[item], true) {
                    return Err(format!("rank {item} appears in multiple host groups"));
                }
            }
        }
        if groups
            .iter()
            .find(|group| group.contains(&0))
            .and_then(|group| group.first())
            != Some(&0)
        {
            return Err("PLAIT_NCCL_HOSTS must start the root group with rank 0".to_owned());
        }
        let group = groups
            .iter()
            .position(|group| group.contains(&rank))
            .ok_or_else(|| format!("rank {rank} is absent from PLAIT_NCCL_HOSTS"))?;
        let index = groups[group]
            .iter()
            .position(|item| *item == rank)
            .ok_or_else(|| "host group index".to_owned())?;
        let leader = groups[group][0];
        Ok(Some(Self {
            groups,
            group,
            index,
            leader,
        }))
    }

    fn is_leader(&self) -> bool {
        self.index == 0
    }

    fn group_size(&self) -> usize {
        self.groups[self.group].len()
    }

    fn remote_leaders(&self) -> Vec<usize> {
        self.groups
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != self.group)
            .map(|(_, group)| group[0])
            .collect()
    }
}

fn shm_enabled() -> bool {
    std::env::var("PLAIT_NCCL_SHM").as_deref() == Ok("1")
}

fn cross_channels() -> usize {
    std::env::var("PLAIT_NCCL_CROSS_CHANNELS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(8)
}

fn make_cross(
    rank: usize,
    port: u16,
    layout: Option<&HostLayout>,
) -> Result<Option<cross::Cross>, String> {
    let Some(layout) = layout else {
        return Ok(None);
    };
    if !shm_enabled() || layout.groups.len() < 2 || !layout.is_leader() {
        return Ok(None);
    }
    let channels = cross_channels();
    if channels == 0 {
        return Ok(None);
    }
    let cross = if rank == 0 {
        cross::Cross::root(port, &layout.remote_leaders(), channels)
    } else {
        cross::Cross::leader(port, rank, channels)
    };
    cross.map(Some).map_err(|error| error.0)
}

fn shm_threshold() -> usize {
    if std::env::var_os("PLAIT_NCCL_HOSTS").is_some() {
        // A two-level group benefits from shm for large messages too.
        return usize::MAX;
    }
    std::env::var("PLAIT_NCCL_SHM_MAX")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(64 * 1024)
}

fn create_runtime(backend: BackendKind, device: usize) -> Result<Box<dyn DeviceRuntime>, String> {
    match backend {
        BackendKind::Cuda => CudaRuntime::new(device)
            .map(|runtime| Box::new(runtime) as Box<dyn DeviceRuntime>)
            .map_err(|error| error.to_string()),
        BackendKind::Rocm => HostCopyRuntime::hip(device)
            .map(|runtime| Box::new(runtime) as Box<dyn DeviceRuntime>)
            .map_err(|error| error.to_string()),
        BackendKind::Huawei => HuaweiRuntime::new(device)
            .map(|runtime| Box::new(runtime) as Box<dyn DeviceRuntime>)
            .map_err(|error| error.to_string()),
        BackendKind::Ppu => {
            if std::env::var_os("PLAIT_PPU_LIB").is_some() {
                return PpuRuntime::new(device)
                    .map(|runtime| Box::new(runtime) as Box<dyn DeviceRuntime>)
                    .map_err(|error| error.to_string());
            }
            match HostCopyRuntime::hggc(device) {
                Ok(runtime) => Ok(Box::new(runtime)),
                Err(error) if std::env::var_os("PLAIT_PPU_HGGCRT_LIB").is_some() => {
                    Err(error.to_string())
                }
                Err(native) => PpuRuntime::new(device)
                    .map(|runtime| Box::new(runtime) as Box<dyn DeviceRuntime>)
                    .map_err(|adapter| format!("{native}; {adapter}")),
            }
        }
    }
}

fn backend_from_env() -> Result<BackendKind, String> {
    match std::env::var("PLAIT_NCCL_BACKEND").as_deref() {
        Ok("cuda") | Err(_) => Ok(BackendKind::Cuda),
        Ok("rocm") => Ok(BackendKind::Rocm),
        Ok("huawei") => Ok(BackendKind::Huawei),
        Ok("ppu") => Ok(BackendKind::Ppu),
        Ok(other) => Err(format!("unknown PLAIT_NCCL_BACKEND={other}")),
    }
}

pub struct Comm {
    rank: usize,
    world: usize,
    device: usize,
    transport: Transport,
    kernel: Option<Mutex<kernel::KernelAllreduce>>,
    shm: Option<Arc<Mutex<shm::Shm>>>,
    cross: Option<Mutex<cross::Cross>>,
    ipc: Option<Mutex<ipc::IpcAllreduce>>,
    layout: Option<HostLayout>,
    runtime: Box<dyn DeviceRuntime>,
    compatibility: compatibility::State,
}

impl Drop for Comm {
    fn drop(&mut self) {
        self.cancel_peers();
    }
}

/// A peer-only communicator without the legacy IPC and device-kernel state.
pub struct RanklessComm(Box<Comm>);

// SAFETY: the private constructor installs only a PeerGroup and a Send + Sync
// DeviceRuntime. The legacy IPC, kernel, and shared-memory fields stay empty.
unsafe impl Send for RanklessComm {}
// SAFETY: peer operations synchronize independently of the legacy fields.
unsafe impl Sync for RanklessComm {}

impl std::ops::Deref for RanklessComm {
    type Target = Comm;

    fn deref(&self) -> &Comm {
        &self.0
    }
}

impl RanklessComm {
    /// Borrow the NCCL handle. It remains owned by this value.
    pub fn as_ptr(&self) -> *mut Comm {
        std::ptr::from_ref(&*self.0).cast_mut()
    }

    fn into_raw(self) -> *mut Comm {
        Box::into_raw(self.0)
    }
}

enum Transport {
    Star {
        network: Mutex<Network>,
        p2p: Mutex<p2p::P2p>,
    },
    Peers(Arc<PeerGroup>),
}

impl Comm {
    pub fn connect_rankless(
        listener: RanklessListener,
        members: Vec<RanklessMember>,
        backend: BackendKind,
        device: usize,
        timeout: Duration,
    ) -> Result<RanklessComm, String> {
        let runtime = create_runtime(backend, device)?;
        Self::connect_rankless_with_runtime(
            listener, members, None, device, runtime, timeout, timeout,
        )
    }

    /// Use the caller's logical slot order while retaining stable device grants.
    pub fn connect_rankless_layout(
        listener: RanklessListener,
        members: Vec<RanklessMember>,
        layout: &[plait_core::DeviceId],
        backend: BackendKind,
        device: usize,
        timeout: Duration,
    ) -> Result<RanklessComm, String> {
        let runtime = create_runtime(backend, device)?;
        Self::connect_rankless_with_runtime(
            listener,
            members,
            Some(layout),
            device,
            runtime,
            timeout,
            timeout,
        )
    }

    fn connect_rankless_with_runtime(
        mut listener: RanklessListener,
        members: Vec<RanklessMember>,
        layout: Option<&[plait_core::DeviceId]>,
        device: usize,
        runtime: Box<dyn DeviceRuntime>,
        timeout: Duration,
        bootstrap_timeout: Duration,
    ) -> Result<RanklessComm, String> {
        listener.set_local_runtime(device, runtime.as_ref());
        let group = listener
            .connect(members, layout, timeout, bootstrap_timeout)
            .map_err(|error| error.to_string())?;
        Ok(Self::rankless_from_peers(group, device, runtime))
    }

    fn rankless_from_peers(
        group: Arc<PeerGroup>,
        device: usize,
        runtime: Box<dyn DeviceRuntime>,
    ) -> RanklessComm {
        let slot = group.slot();
        let world = group.world();
        RanklessComm(Box::new(Self::with_peers(
            group, slot, world, device, runtime,
        )))
    }

    pub fn peer_slot(&self, device: plait_core::DeviceId) -> Option<usize> {
        match &self.transport {
            Transport::Peers(group) => group.device_slot(device),
            Transport::Star { .. } => None,
        }
    }

    pub fn peer_manifest_digest(&self) -> Option<[u8; 32]> {
        match &self.transport {
            Transport::Peers(group) => group.manifest_digest(),
            Transport::Star { .. } => None,
        }
    }

    /// Close the peer sockets and refuse new calls. The caller must wait for
    /// active calls to return before destroying the handle or its buffers.
    pub fn cancel_peers(&self) -> bool {
        let Transport::Peers(group) = &self.transport else {
            return false;
        };
        group.cancel();
        true
    }

    pub fn peers_failed(&self) -> Option<bool> {
        match &self.transport {
            Transport::Peers(group) => Some(group.poll_failure()),
            Transport::Star { .. } => None,
        }
    }

    pub fn connect_peers(
        mut listener: PeerListener,
        members: Vec<PeerEndpoint>,
        slot: usize,
        device: usize,
        timeout: Duration,
    ) -> Result<Box<Self>, String> {
        let world = members.len();
        let runtime = create_runtime(backend_from_env()?, device)?;
        listener.set_local_runtime(device, runtime.as_ref());
        let group = listener
            .connect(slot, members, timeout)
            .map_err(|error| error.to_string())?;
        Ok(Box::new(Self::with_peers(
            group, slot, world, device, runtime,
        )))
    }

    fn with_peers(
        group: Arc<PeerGroup>,
        rank: usize,
        world: usize,
        device: usize,
        runtime: Box<dyn DeviceRuntime>,
    ) -> Self {
        #[cfg(target_os = "linux")]
        if std::env::var_os("PLAIT_NCCL_CUDA_ASYNC_SEND").is_some_and(|value| value == "1")
            && let Some(context) = runtime.cuda_context()
        {
            use peer::requests::cuda::SnapshotPool;

            match SnapshotPool::new(context, group.requests.staging_limit()) {
                Ok(Some(pool)) => {
                    let _ = group.cuda_send_snapshots.set(pool);
                }
                Ok(None) => {}
                Err(error) => eprintln!("plait-nccl: prepare CUDA peer send snapshots: {error}"),
            }
        }
        Self {
            rank,
            world,
            device,
            transport: Transport::Peers(group),
            kernel: None,
            shm: None,
            cross: None,
            ipc: None,
            layout: None,
            runtime,
            compatibility: compatibility::State::default(),
        }
    }

    fn star_network(&self) -> &Mutex<Network> {
        match &self.transport {
            Transport::Star { network, .. } => network,
            Transport::Peers(_) => unreachable!("requires a star communicator"),
        }
    }

    fn device_error(&self, error: BackendError, status: NcclResult) -> NcclResult {
        if let Transport::Peers(group) = &self.transport {
            match &error {
                BackendError::WorkerUnavailable(_) => group.fail_unavailable_worker(),
                BackendError::Operation(_) => group.fail(GroupFault::Device),
            }
        }
        set_error(error.to_string());
        status
    }
}

thread_local! {
    static LAST_ERROR: std::cell::RefCell<CString> = std::cell::RefCell::new(CString::default());
}

fn set_error(message: impl Into<String>) -> NcclResult {
    let message = message.into().replace('\0', "\\0");
    LAST_ERROR.with(|error| *error.borrow_mut() = CString::new(message).unwrap());
    NCCL_INVALID_USAGE
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclGetLastError(_comm: *const Comm) -> *const i8 {
    LAST_ERROR.with(|error| error.borrow().as_ptr())
}
fn recv_exact(stream: &mut TcpStream, bytes: &mut [u8]) -> std::io::Result<()> {
    stream.read_exact(bytes)
}

fn send_all(stream: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    stream.write_all(bytes)?;
    stream.flush()
}

fn port_from_id(id: &NcclUniqueId) -> u16 {
    u16::from_le_bytes([id.internal[4], id.internal[5]])
}

fn master_addr() -> String {
    std::env::var("PLAIT_NCCL_MASTER_ADDR")
        .or_else(|_| std::env::var("MASTER_ADDR"))
        .unwrap_or_else(|_| "127.0.0.1".to_owned())
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
fn world_from_id(id: &NcclUniqueId) -> Option<usize> {
    let world = u32::from_le_bytes(id.internal[6..10].try_into().ok()?);
    (world > 0).then_some(world as usize)
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
fn unique_id_for_group(port: u16, world: usize) -> NcclUniqueId {
    let mut bytes = [0u8; 128];
    bytes[..4].copy_from_slice(b"PLNC");
    bytes[4..6].copy_from_slice(&port.to_le_bytes());
    bytes[6..10].copy_from_slice(&(world as u32).to_le_bytes());
    NcclUniqueId { internal: bytes }
}

fn init_network(rank: usize, world: usize, id: &NcclUniqueId) -> std::io::Result<Network> {
    let port = port_from_id(id);
    let master = master_addr();
    if rank == 0 {
        let listener = TcpListener::bind(("0.0.0.0", port))?;
        let mut peers: Vec<Option<TcpStream>> = (0..world).map(|_| None).collect();
        for _ in 1..world {
            let (mut stream, _) = listener.accept()?;
            stream.set_nodelay(true)?;
            let mut rank_bytes = [0u8; 4];
            stream.read_exact(&mut rank_bytes)?;
            let peer_rank = u32::from_le_bytes(rank_bytes) as usize;
            if peer_rank == 0 || peer_rank >= world || peers[peer_rank].is_some() {
                return Err(std::io::Error::other("duplicate or invalid rank handshake"));
            }
            peers[peer_rank] = Some(stream);
        }
        let peers = peers
            .into_iter()
            .skip(1)
            .map(|stream| stream.ok_or_else(|| std::io::Error::other("missing rank")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Network { root: None, peers })
    } else {
        // CUDA context creation can take seconds on a cold GPU. Connecting
        // first lets the worker wait for rank 0 without racing its listener.
        let mut last_error = None;
        let mut connected = None;
        for _ in 0..600 {
            match TcpStream::connect((master.as_str(), port)) {
                Ok(mut stream) => {
                    stream.set_nodelay(true)?;
                    stream.write_all(&(rank as u32).to_le_bytes())?;
                    connected = Some(stream);
                    break;
                }
                Err(error) => {
                    last_error = Some(error);
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
        let stream = connected.ok_or_else(|| {
            last_error.unwrap_or_else(|| std::io::Error::other("no connection attempt"))
        })?;
        Ok(Network {
            root: Some(stream),
            peers: Vec::new(),
        })
    }
}

fn host_to_device(
    runtime: &dyn DeviceRuntime,
    device_ptr: u64,
    host: &[u8],
) -> Result<(), NcclResult> {
    runtime
        .copy_host_to_device(device_ptr, host)
        .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)
}

fn device_to_host(
    runtime: &dyn DeviceRuntime,
    device_ptr: u64,
    host: &mut [u8],
) -> Result<(), NcclResult> {
    runtime
        .copy_device_to_host(device_ptr, host)
        .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)
}

fn check_comm_live(comm: &Comm) -> Result<(), NcclResult> {
    if comm
        .compatibility
        .finalized
        .load(std::sync::atomic::Ordering::Acquire)
    {
        return Err(NCCL_INVALID_USAGE);
    }
    if let Transport::Peers(group) = &comm.transport {
        group.live().map_err(|error| set_error(error.to_string()))?;
    }
    Ok(())
}

fn synchronize_stream(comm: &Comm, stream: *mut std::ffi::c_void) -> Result<(), NcclResult> {
    check_comm_live(comm)?;
    comm.runtime
        .synchronize_stream(stream as u64)
        .map_err(|error| comm.device_error(error, NCCL_INVALID_USAGE))
}

fn execute_peer_collective(
    comm: &Comm,
    group: &Arc<PeerGroup>,
    op: Collective,
    send: *const std::ffi::c_void,
    recv: *mut std::ffi::c_void,
    bytes: usize,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    let log = profile::log();
    let mut phases = profile::Phases::new(log.is_some());
    #[cfg(target_os = "linux")]
    {
        if comm
            .compatibility
            .finalized
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return NCCL_INVALID_USAGE;
        }
        let buffers = peer::DeviceBuffers {
            input: send as u64,
            output: recv as u64,
            bytes,
            stream: stream as u64,
            wait_for_output: false,
        };
        let device_op = group.device_collective(op, bytes, buffers.output);
        match group.capture_replay(device_op, buffers) {
            Ok(true) => return NCCL_SUCCESS,
            Ok(false) => {}
            Err(error) => {
                set_error(error.to_string());
                return NCCL_INVALID_USAGE;
            }
        }
        if let Some(device_op) = device_op {
            // Reject capture before reserving an eager shared bank.
            let capture_error = match device_op {
                peer::DeviceCollective::AllGather => {
                    Some("CUDA AllGather is not supported during stream capture")
                }
                peer::DeviceCollective::PinnedBf16 => {
                    Some("CUDA pinned-host AllReduce is not supported during stream capture")
                }
                _ => None,
            };
            if let Some(message) = capture_error
                && let Some(context) = comm.runtime.cuda_context()
            {
                match peer::requests::cuda::stream_supported(&context, buffers.stream) {
                    Ok(true) => {}
                    Ok(false) => {
                        set_error(message);
                        return NCCL_INVALID_USAGE;
                    }
                    Err(error) => return comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR),
                }
            }
            if let Err(error) = group.execute_device_timed(
                op,
                device_op,
                buffers,
                comm.runtime.as_ref(),
                &mut phases,
            ) {
                let device_error = error
                    .get_ref()
                    .is_some_and(|source| source.is::<BackendError>());
                let result = set_error(error.to_string());
                return if device_error {
                    NCCL_UNHANDLED_CUDA_ERROR
                } else {
                    result
                };
            }
            if let Some(log) = log {
                phases.record(log, comm.rank, comm.world, op, bytes);
            }
            return NCCL_SUCCESS;
        }
    }
    let cached = if op.reads_input(comm.rank) && group.requests.can_reuse_host_input(bytes) {
        group.requests.take_host_input(bytes)
    } else {
        None
    };
    let staged = match cached {
        Some(input) => prepare_peer_input(comm, group, op, send, stream, &mut phases, || Ok(input)),
        None => stage_peer_input(comm, group, op, send, bytes, stream, &mut phases)
            .map(peer::requests::HostInput::Fresh),
    };
    let input = match staged {
        Ok(input) => input,
        Err(error) => return error,
    };
    let output = match phases
        .collective
        .measure(|| group.execute_timed(op, input.as_slice(), &mut phases.wire, &mut phases.fold))
    {
        Ok(output) => output,
        Err(error) => return set_error(error.to_string()),
    };
    group
        .requests
        .recycle_host_input(input, || !group.is_failed());
    if let Err(error) = group.live() {
        return set_error(error.to_string());
    }
    if !output.is_empty() {
        if let Err(error) = phases
            .upload
            .measure(|| comm.runtime.copy_host_to_device(recv as u64, &output))
        {
            return comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR);
        }
    }
    if let Some(log) = log {
        phases.record(log, comm.rank, comm.world, op, bytes);
    }
    NCCL_SUCCESS
}

fn stage_peer_input(
    comm: &Comm,
    group: &PeerGroup,
    op: Collective,
    send: *const std::ffi::c_void,
    bytes: usize,
    stream: *mut std::ffi::c_void,
    phases: &mut profile::Phases,
) -> Result<Vec<u8>, NcclResult> {
    prepare_peer_input(comm, group, op, send, stream, phases, || {
        let mut input = Vec::new();
        input
            .try_reserve_exact(bytes)
            .map_err(|error| set_error(format!("peer input allocation: {error}")))?;
        input.resize(bytes, 0);
        Ok(input)
    })
}

fn prepare_peer_input<T: AsMut<[u8]>>(
    comm: &Comm,
    group: &PeerGroup,
    op: Collective,
    send: *const std::ffi::c_void,
    stream: *mut std::ffi::c_void,
    phases: &mut profile::Phases,
    buffer: impl FnOnce() -> Result<T, NcclResult>,
) -> Result<T, NcclResult> {
    let log = profile::input_stage_log();
    let started = log.map(|_| Instant::now());
    phases.sync.measure(|| synchronize_stream(comm, stream))?;
    let synchronized = log.map(|_| Instant::now());
    let mut input = buffer()?;
    let target = input.as_mut();
    let bytes = target.len();
    let allocated = log.map(|_| Instant::now());
    if bytes != 0 && op.reads_input(comm.rank) {
        if send.is_null() {
            group.cancel();
            return Err(NCCL_UNHANDLED_CUDA_ERROR);
        }
        let copied = phases
            .download
            .measure(|| comm.runtime.copy_device_to_host(send as u64, target));
        if let Err(error) = copied {
            return Err(comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR));
        }
    }
    if let (Some(log), Some(started), Some(synchronized), Some(allocated)) =
        (log, started, synchronized, allocated)
    {
        profile::record_input_stage(
            log,
            group,
            op,
            bytes,
            [
                synchronized - started,
                allocated - synchronized,
                allocated.elapsed(),
            ],
        );
    }
    Ok(input)
}

/// E4M3 finite value, used by the optional quantized-communication path.
pub(crate) fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = ((bits >> 3) & 0x0f) as i32;
    let mantissa = (bits & 0x07) as f32;
    if exponent == 0x0f {
        // E4M3FN uses the last mantissa code for NaN; 0x7e is the finite
        // maximum 448.
        return if mantissa == 7.0 {
            f32::NAN
        } else {
            sign * (1.0 + mantissa / 8.0) * 256.0
        };
    }
    if exponent == 0 {
        return sign * (mantissa / 8.0) * 2f32.powi(-6);
    }
    sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
}

pub(crate) fn f32_to_fp8_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let magnitude = value.abs().min(448.0);
    if magnitude == 0.0 {
        return sign;
    }
    let exponent = magnitude.log2().floor() as i32;
    if exponent < -6 {
        let mantissa = (magnitude / 2f32.powi(-9)).round_ties_even() as u8;
        return sign | mantissa;
    }
    let mut exponent = exponent.clamp(-6, 8);
    let mut mantissa = ((magnitude / 2f32.powi(exponent) - 1.0) * 8.0).round_ties_even() as i32;
    if mantissa == 8 {
        exponent += 1;
        mantissa = 0;
    }
    if exponent > 8 {
        return sign | 0x7e;
    }
    sign | (((exponent + 7) as u8) << 3) | mantissa.clamp(0, 7) as u8
}

pub(crate) fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    f16::from_bits(u16::from(bits) << 8).to_f32()
}

pub(crate) fn f32_to_fp8_e5m2(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let bounded = value.clamp(-57_344.0, 57_344.0);
    if bounded == 0.0 {
        return if bounded.is_sign_negative() { 0x80 } else { 0 };
    }
    // Round directly at E5M2 precision to avoid a second rounding through F16.
    let exponent = ((bounded.to_bits() >> 23) & 0xff) as i32 - 127;
    let quantum = 2f32.powi((exponent - 2).max(-16));
    let rounded = (bounded / quantum).round_ties_even() * quantum;
    (f16::from_f32(rounded).to_bits() >> 8) as u8
}

pub(crate) fn reduce_bytes(op: ReduceOp, dtype: DataType, buffers: &[Vec<u8>]) -> Vec<u8> {
    let slices: Vec<&[u8]> = buffers.iter().map(Vec::as_slice).collect();
    reduce_slices(op, dtype, &slices)
}

/// Reduce FP8 E4M3 payloads in FP32 and return an FP32 byte buffer. The
/// vLLM-facing allreduce API has a single dtype, so the quantized path needs
/// this explicit mixed-input/mixed-output helper to avoid quantizing the sum
/// a second time.
pub(crate) fn reduce_fp8_to_f32(buffers: &[Vec<u8>]) -> Vec<u8> {
    let Some(first) = buffers.first() else {
        return Vec::new();
    };
    let mut values = vec![0.0f32; first.len()];
    for buffer in buffers {
        for (index, byte) in buffer.iter().enumerate() {
            values[index] += fp8_e4m3_to_f32(*byte);
        }
    }
    values
        .into_iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[cfg(feature = "python")]
fn all_reduce_fp8_host(comm: &Comm, send: &[u8]) -> Result<Vec<u8>, NcclResult> {
    let mut network = comm.star_network().lock().unwrap();
    if comm.world == 1 {
        return Ok(reduce_fp8_to_f32(&[send.to_vec()]));
    }
    if comm.rank == 0 {
        let mut buffers = Vec::with_capacity(comm.world);
        buffers.push(send.to_vec());
        for peer in &mut network.peers {
            let mut buffer = vec![0u8; send.len()];
            recv_exact(peer, &mut buffer).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
            buffers.push(buffer);
        }
        let result = reduce_fp8_to_f32(&buffers);
        for peer in &mut network.peers {
            send_all(peer, &result).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        }
        Ok(result)
    } else {
        let root = network.root.as_mut().unwrap();
        send_all(root, send).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        let mut result = vec![0u8; send.len() * 4];
        recv_exact(root, &mut result).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        Ok(result)
    }
}

pub(crate) fn reduce_slices(op: ReduceOp, dtype: DataType, buffers: &[&[u8]]) -> Vec<u8> {
    if buffers.is_empty() {
        return Vec::new();
    }
    let bytes = buffers[0].len();
    match dtype {
        DataType::Float32 => {
            let mut values = vec![0.0f32; bytes / 4];
            for (index, chunk) in buffers[0].chunks_exact(4).enumerate() {
                values[index] = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            for buffer in &buffers[1..] {
                for (index, chunk) in buffer.chunks_exact(4).enumerate() {
                    let value = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    values[index] = match op {
                        ReduceOp::Sum | ReduceOp::Avg => values[index] + value,
                        ReduceOp::Prod => values[index] * value,
                        ReduceOp::Max => values[index].max(value),
                        ReduceOp::Min => values[index].min(value),
                    };
                }
            }
            if matches!(op, ReduceOp::Avg) {
                let n = buffers.len() as f32;
                for value in &mut values {
                    *value /= n;
                }
            }
            let mut output = Vec::with_capacity(bytes);
            for value in values {
                output.extend_from_slice(&value.to_ne_bytes());
            }
            output
        }
        DataType::Float16 => {
            if matches!(op, ReduceOp::Sum)
                && let Some(sum) = host_reduce::sum_fp16(buffers)
            {
                return sum;
            }
            let mut values = vec![0.0f32; bytes / 2];
            for (index, chunk) in buffers[0].chunks_exact(2).enumerate() {
                values[index] = f16::from_bits(u16::from_ne_bytes([chunk[0], chunk[1]])).to_f32();
            }
            for buffer in &buffers[1..] {
                for (index, chunk) in buffer.chunks_exact(2).enumerate() {
                    let value = f16::from_bits(u16::from_ne_bytes([chunk[0], chunk[1]])).to_f32();
                    values[index] = match op {
                        ReduceOp::Sum | ReduceOp::Avg => values[index] + value,
                        ReduceOp::Prod => values[index] * value,
                        ReduceOp::Max => values[index].max(value),
                        ReduceOp::Min => values[index].min(value),
                    };
                }
            }
            if matches!(op, ReduceOp::Avg) {
                let n = buffers.len() as f32;
                for value in &mut values {
                    *value /= n;
                }
            }
            let mut output = Vec::with_capacity(bytes);
            for value in values {
                output.extend_from_slice(&f16::from_f32(value).to_bits().to_ne_bytes());
            }
            output
        }
        DataType::Bfloat16 => {
            if matches!(op, ReduceOp::Sum)
                && let Some(sum) = host_reduce::sum_bf16(buffers)
            {
                return sum;
            }
            let mut values = vec![0.0f32; bytes / 2];
            for (index, chunk) in buffers[0].chunks_exact(2).enumerate() {
                values[index] = bf16::from_bits(u16::from_ne_bytes([chunk[0], chunk[1]])).to_f32();
            }
            for buffer in &buffers[1..] {
                for (index, chunk) in buffer.chunks_exact(2).enumerate() {
                    let value = bf16::from_bits(u16::from_ne_bytes([chunk[0], chunk[1]])).to_f32();
                    values[index] = match op {
                        ReduceOp::Sum | ReduceOp::Avg => values[index] + value,
                        ReduceOp::Prod => values[index] * value,
                        ReduceOp::Max => values[index].max(value),
                        ReduceOp::Min => values[index].min(value),
                    };
                }
            }
            if matches!(op, ReduceOp::Avg) {
                let n = buffers.len() as f32;
                for value in &mut values {
                    *value /= n;
                }
            }
            let mut output = Vec::with_capacity(bytes);
            for value in values {
                output.extend_from_slice(&bf16::from_f32(value).to_bits().to_ne_bytes());
            }
            output
        }
        DataType::Float8e4m3 | DataType::Float8e5m2 => {
            let (decode, encode): (fn(u8) -> f32, fn(f32) -> u8) = if dtype == DataType::Float8e4m3
            {
                (fp8_e4m3_to_f32, f32_to_fp8_e4m3)
            } else {
                (fp8_e5m2_to_f32, f32_to_fp8_e5m2)
            };
            let mut values = vec![0.0f32; bytes];
            for (index, byte) in buffers[0].iter().enumerate() {
                values[index] = decode(*byte);
            }
            for buffer in &buffers[1..] {
                for (index, byte) in buffer.iter().enumerate() {
                    let value = decode(*byte);
                    values[index] = match op {
                        ReduceOp::Sum | ReduceOp::Avg => values[index] + value,
                        ReduceOp::Prod => values[index] * value,
                        ReduceOp::Max => values[index].max(value),
                        ReduceOp::Min => values[index].min(value),
                    };
                }
            }
            if matches!(op, ReduceOp::Avg) {
                let n = buffers.len() as f32;
                for value in &mut values {
                    *value /= n;
                }
            }
            values.into_iter().map(encode).collect()
        }
        DataType::Float64 => host_reduce::reduce_f64(op, buffers),
        DataType::Int8
        | DataType::Uint8
        | DataType::Int32
        | DataType::Uint32
        | DataType::Int64
        | DataType::Uint64 => host_reduce::reduce_integer(op, dtype, buffers),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclGetVersion(version: *mut i32) -> NcclResult {
    if version.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    unsafe {
        *version = 23004;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclGetErrorString(result: NcclResult) -> *const i8 {
    let text = match result {
        NCCL_SUCCESS => "success",
        NCCL_UNHANDLED_CUDA_ERROR => "unhandled CUDA error",
        NCCL_SYSTEM_ERROR => "system error",
        NCCL_INTERNAL_ERROR => "internal error",
        NCCL_INVALID_ARGUMENT => "invalid argument",
        NCCL_INVALID_USAGE => "invalid usage",
        NCCL_REMOTE_ERROR => "peer communicator has failed or closed",
        NCCL_IN_PROGRESS => "operation in progress",
        _ => "unknown NCCL error",
    };
    static STRINGS: OnceLock<Mutex<HashMap<i32, CString>>> = OnceLock::new();
    let strings = STRINGS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut strings = strings.lock().unwrap();
    let value = strings
        .entry(result)
        .or_insert_with(|| CString::new(text).unwrap());
    value.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclGetUniqueId(id: *mut NcclUniqueId) -> NcclResult {
    if id.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let configured = std::env::var("PLAIT_NCCL_PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok());
    let port = match configured.map_or_else(available_bootstrap_port, Ok) {
        Ok(port) => port,
        Err(error) => {
            set_error(format!("select NCCL bootstrap port: {error}"));
            return NCCL_SYSTEM_ERROR;
        }
    };
    let mut bytes = [0u8; 128];
    bytes[..4].copy_from_slice(b"PLNC");
    bytes[4..6].copy_from_slice(&port.to_le_bytes());
    bytes[10..26].copy_from_slice(plait_core::NodeId::random().as_bytes());
    unsafe {
        (*id).internal = bytes;
    }
    NCCL_SUCCESS
}

fn available_bootstrap_port() -> std::io::Result<u16> {
    for _ in 0..32 {
        let bootstrap = TcpListener::bind(("0.0.0.0", 0))?;
        let port = bootstrap.local_addr()?.port();
        // The legacy relay uses the port adjacent to the bootstrap listener.
        if port < 65_000 && TcpListener::bind(("0.0.0.0", port + 1)).is_ok() {
            return Ok(port);
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AddrInUse,
        "no available bootstrap and relay port pair",
    ))
}

fn create_comm(
    nranks: i32,
    id: &NcclUniqueId,
    rank: i32,
    device_override: Option<usize>,
) -> Result<*mut Comm, String> {
    if nranks <= 0 || rank < 0 || rank >= nranks {
        return Err("invalid rank or world size".to_owned());
    }
    let backend = backend_from_env()?;
    let device = device_override
        .or_else(|| {
            std::env::var("PLAIT_NCCL_DEVICE")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
        })
        .or_else(|| {
            std::env::var("LOCAL_RANK")
                .ok()
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(rank as usize);
    // Establish the rendezvous before touching CUDA: the cold-context
    // initialization can take seconds and peers should already be waiting.
    let network = init_network(rank as usize, nranks as usize, id)
        .map_err(|error| format!("plait nccl rendezvous: {error}"))?;
    let port = port_from_id(id);
    let p2p = if rank == 0 {
        p2p::P2p::root(port, nranks as usize).map_err(|error| error.0)?
    } else {
        p2p::P2p::worker(rank as u32, &master_addr(), port).map_err(|error| error.0)?
    };
    let layout = HostLayout::from_env(nranks as usize, rank as usize)?;
    let cross = make_cross(rank as usize, port, layout.as_ref())?;
    let shm = if shm_enabled() {
        let (group_rank, group_size, tag, leader) = match &layout {
            Some(layout) => (
                layout.index,
                layout.group_size(),
                layout.group,
                layout.is_leader(),
            ),
            None => (rank as usize, nranks as usize, 0, rank == 0),
        };
        Some(Arc::new(Mutex::new(
            shm::Shm::open(group_rank, group_size, port, tag, leader).map_err(|error| error.0)?,
        )))
    } else {
        None
    };
    let runtime = create_runtime(backend, device)?;
    if let Some(shm) = &shm {
        let shm = shm.lock().unwrap();
        if let Err(error) = runtime.pin_host(shm.base_pointer() as u64, shm.mapped_size()) {
            eprintln!("plait-nccl: shm pin unavailable: {error}");
        }
    }
    let mut comm = Box::new(Comm {
        rank: rank as usize,
        world: nranks as usize,
        device,
        transport: Transport::Star {
            network: Mutex::new(network),
            p2p: Mutex::new(p2p),
        },
        kernel: None,
        shm,
        cross: cross.map(Mutex::new),
        ipc: None,
        layout,
        runtime,
        compatibility: compatibility::State::default(),
    });
    if std::env::var("PLAIT_NCCL_KERNEL").as_deref() == Ok("1")
        && comm.world == 2
        && comm.layout.is_none()
    {
        if let Some(shm) = &comm.shm {
            match kernel::KernelAllreduce::new(
                comm.runtime.as_ref(),
                comm.runtime
                    .cuda_context()
                    .unwrap_or_else(|| CudaContext::new(comm.device).expect("CUDA context")),
                Arc::clone(shm),
                comm.rank as i32,
            ) {
                Ok(value) => comm.kernel = Some(Mutex::new(value)),
                Err(error) => eprintln!("plait-nccl: kernel allreduce unavailable: {error}"),
            }
        }
    }
    if std::env::var("PLAIT_NCCL_IPC").as_deref() == Ok("1")
        && nranks == 2
        && comm.layout.is_none()
        && comm.shm.is_some()
    {
        let capacity = std::env::var("PLAIT_NCCL_IPC_BYTES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(1024 * 1024);
        match ipc::IpcAllreduce::new(&mut comm, capacity) {
            Ok(value) => comm.ipc = Some(Mutex::new(value)),
            Err(error) => eprintln!("plait-nccl: CUDA IPC unavailable: {error}"),
        }
    }
    Ok(Box::into_raw(comm))
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
fn join_group(
    id: &NcclUniqueId,
    device_override: Option<usize>,
    root: bool,
) -> Result<*mut Comm, String> {
    let world = world_from_id(id).ok_or_else(|| "group id has no world size".to_owned())?;
    let port = port_from_id(id);
    let device_base = device_override
        .or_else(|| {
            std::env::var("PLAIT_NCCL_DEVICE")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
        })
        .or_else(|| {
            std::env::var("LOCAL_RANK")
                .ok()
                .and_then(|v| v.parse().ok())
        });
    let (rank, network, p2p) = if root {
        let listener = TcpListener::bind(("0.0.0.0", port))
            .map_err(|error| format!("group listen: {error}"))?;
        let mut peers = Vec::with_capacity(world.saturating_sub(1));
        for assigned in 1..world {
            let (mut stream, _) = listener
                .accept()
                .map_err(|error| format!("group accept: {error}"))?;
            stream
                .set_nodelay(true)
                .map_err(|error| format!("group nodelay: {error}"))?;
            stream
                .write_all(&(assigned as u32).to_le_bytes())
                .map_err(|error| format!("group rank: {error}"))?;
            peers.push(stream);
        }
        drop(listener);
        let p2p = p2p::P2p::root(port, world).map_err(|error| error.0)?;
        (0usize, Network { root: None, peers }, p2p)
    } else {
        let mut last = String::new();
        let mut stream = None;
        for _ in 0..600 {
            match TcpStream::connect((master_addr().as_str(), port)) {
                Ok(value) => {
                    value
                        .set_nodelay(true)
                        .map_err(|error| format!("group nodelay: {error}"))?;
                    stream = Some(value);
                    break;
                }
                Err(error) => {
                    last = error.to_string();
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
        let mut stream = stream.ok_or_else(|| format!("group connect: {last}"))?;
        let mut assigned = [0u8; 4];
        stream
            .read_exact(&mut assigned)
            .map_err(|error| format!("group rank read: {error}"))?;
        let rank = u32::from_le_bytes(assigned) as usize;
        let p2p = p2p::P2p::worker(rank as u32, &master_addr(), port).map_err(|error| error.0)?;
        (
            rank,
            Network {
                root: Some(stream),
                peers: Vec::new(),
            },
            p2p,
        )
    };
    let device = device_base.unwrap_or(rank);
    let backend = backend_from_env()?;
    let layout = HostLayout::from_env(world, rank)?;
    let cross = make_cross(rank, port, layout.as_ref())?;
    let shm = if shm_enabled() {
        let (group_rank, group_size, tag, leader) = match &layout {
            Some(layout) => (
                layout.index,
                layout.group_size(),
                layout.group,
                layout.is_leader(),
            ),
            None => (rank, world, 0, rank == 0),
        };
        Some(Arc::new(Mutex::new(
            shm::Shm::open(group_rank, group_size, port, tag, leader).map_err(|error| error.0)?,
        )))
    } else {
        None
    };
    let runtime = create_runtime(backend, device)?;
    if let Some(shm) = &shm {
        let shm = shm.lock().unwrap();
        if let Err(error) = runtime.pin_host(shm.base_pointer() as u64, shm.mapped_size()) {
            eprintln!("plait-nccl: shm pin unavailable: {error}");
        }
    }
    let mut comm = Box::new(Comm {
        rank,
        world,
        device,
        transport: Transport::Star {
            network: Mutex::new(network),
            p2p: Mutex::new(p2p),
        },
        kernel: None,
        shm,
        cross: cross.map(Mutex::new),
        ipc: None,
        layout,
        runtime,
        compatibility: compatibility::State::default(),
    });
    if std::env::var("PLAIT_NCCL_IPC").as_deref() == Ok("1")
        && world == 2
        && comm.layout.is_none()
        && comm.shm.is_some()
    {
        let capacity = std::env::var("PLAIT_NCCL_IPC_BYTES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(1024 * 1024);
        match ipc::IpcAllreduce::new(&mut comm, capacity) {
            Ok(value) => comm.ipc = Some(Mutex::new(value)),
            Err(error) => eprintln!("plait-nccl: CUDA IPC unavailable: {error}"),
        }
    }
    Ok(Box::into_raw(comm))
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommInitRank(
    comm: *mut *mut Comm,
    nranks: i32,
    id: NcclUniqueId,
    rank: i32,
) -> NcclResult {
    initialize_comm(comm, nranks, id, rank, None)
}

fn initialize_comm(
    comm: *mut *mut Comm,
    nranks: i32,
    id: NcclUniqueId,
    rank: i32,
    device: Option<usize>,
) -> NcclResult {
    if comm.is_null() || nranks <= 0 || rank < 0 || rank >= nranks {
        return NCCL_INVALID_ARGUMENT;
    }
    if p2p_group::active() {
        unsafe { comm.write(std::ptr::null_mut()) };
        let output = comm.expose_provenance();
        return p2p_group::defer(output, move || {
            initialize_comm(
                std::ptr::with_exposed_provenance_mut(output),
                nranks,
                id,
                rank,
                device,
            )
        });
    }
    match create_comm(nranks, &id, rank, device) {
        Ok(handle) => {
            unsafe { *comm = handle };
            NCCL_SUCCESS
        }
        Err(error) => set_error(error),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommDestroy(comm: *mut Comm) -> NcclResult {
    if comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let status = finalize_ascend_on_destroy(comm);
    if status != NCCL_SUCCESS {
        return status;
    }
    ncclCommAbort(comm)
}

fn finalize_ascend_on_destroy(comm: *mut Comm) -> NcclResult {
    #[cfg(target_os = "linux")]
    if let Transport::Peers(group) = &unsafe { &*comm }.transport
        && group.has_ascend_lane()
        && !group.is_failed()
    {
        return communicator::ncclCommFinalize(comm);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = comm;
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommAbort(comm: *mut Comm) -> NcclResult {
    if comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    p2p_group::forget(comm);
    unsafe {
        drop(Box::from_raw(comm));
    }
    NCCL_SUCCESS
}

/// Query whether a peer communicator has entered its terminal failure state.
///
/// Legacy host-staged operations report transport errors in the calling thread.
#[unsafe(no_mangle)]
pub extern "C" fn ncclCommGetAsyncError(comm: *const Comm, status: *mut NcclResult) -> NcclResult {
    if comm.is_null() || status.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let failed = unsafe { &*comm }.peers_failed() == Some(true);
    unsafe {
        status.write(if failed {
            NCCL_REMOTE_ERROR
        } else {
            NCCL_SUCCESS
        });
    }
    NCCL_SUCCESS
}

/// Defer point-to-point calls on this thread until the outermost group ends.
/// Keep their buffers, streams and communicators live until that boundary.
#[unsafe(no_mangle)]
pub extern "C" fn ncclGroupStart() -> NcclResult {
    p2p_group::start()
}
#[unsafe(no_mangle)]
pub extern "C" fn ncclGroupEnd() -> NcclResult {
    p2p_group::end()
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommCount(comm: *const Comm, count: *mut i32) -> NcclResult {
    if comm.is_null() || count.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    unsafe {
        *count = (*comm).world as i32;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommUserRank(comm: *const Comm, rank: *mut i32) -> NcclResult {
    if comm.is_null() || rank.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    unsafe {
        *rank = (*comm).rank as i32;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommCuDevice(comm: *const Comm, device: *mut i32) -> NcclResult {
    if comm.is_null() || device.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    unsafe {
        *device = (*comm).device as i32;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommQueryProperties(
    comm: *const Comm,
    properties: *mut NcclCommProperties,
) -> NcclResult {
    if comm.is_null() || properties.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    unsafe {
        std::ptr::write_bytes(properties, 0, 1);
        (*properties).size = std::mem::size_of::<NcclCommProperties>();
        (*properties).magic = 0x504c_4149;
        (*properties).version = 23004;
        (*properties).rank = (*comm).rank as i32;
        (*properties).n_ranks = (*comm).world as i32;
        (*properties).cuda_dev = (*comm).device as i32;
        (*properties).n_lsa_teams = (*comm).world as i32;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommWindowRegister(
    _comm: *mut Comm,
    buffer: *mut std::ffi::c_void,
    _size: usize,
    window: *mut *mut std::ffi::c_void,
    _flags: i32,
) -> NcclResult {
    if window.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    unsafe {
        *window = buffer;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommWindowDeregister(
    _comm: *mut Comm,
    _window: *mut std::ffi::c_void,
) -> NcclResult {
    NCCL_SUCCESS
}

fn all_reduce_two_level_finish(
    comm: &Comm,
    shm: &shm::Shm,
    layout: &HostLayout,
    generation: u32,
    bytes: usize,
    dtype: DataType,
    op: ReduceOp,
) -> Result<(), NcclResult> {
    if !layout.is_leader() {
        shm.wait_group(generation);
        shm.wait_final(generation);
        return Ok(());
    }

    shm.wait_started(generation);
    let local = shm.group_reduce(bytes, dtype, op);
    shm.publish_group(&local, generation);

    let final_result = if layout.leader == 0 {
        let remote_leaders = layout.remote_leaders();
        let cross = comm.cross.as_ref().map(|cross| cross.lock().unwrap());
        let mut parts = Vec::with_capacity(remote_leaders.len() + 1);
        parts.push(local);
        if let Some(cross) = &cross {
            for leader in &remote_leaders {
                parts.push(
                    cross
                        .root_recv(*leader, bytes)
                        .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?,
                );
            }
            let result = reduce_bytes(op, dtype, &parts);
            for leader in &remote_leaders {
                cross
                    .root_send(*leader, &result)
                    .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
            }
            result
        } else {
            let mut network = comm.star_network().lock().unwrap();
            for leader in &remote_leaders {
                let index = leader.checked_sub(1).ok_or(NCCL_INVALID_USAGE)?;
                let peer = network.peers.get_mut(index).ok_or(NCCL_INVALID_USAGE)?;
                let mut buffer = vec![0u8; bytes];
                recv_exact(peer, &mut buffer).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
                parts.push(buffer);
            }
            let result = reduce_bytes(op, dtype, &parts);
            for leader in &remote_leaders {
                let index = leader.checked_sub(1).ok_or(NCCL_INVALID_USAGE)?;
                let peer = network.peers.get_mut(index).ok_or(NCCL_INVALID_USAGE)?;
                send_all(peer, &result).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
            }
            result
        }
    } else if let Some(cross) = &comm.cross {
        let cross = cross.lock().unwrap();
        cross
            .leader_send(&local)
            .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        cross
            .leader_recv(bytes)
            .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?
    } else {
        let mut network = comm.star_network().lock().unwrap();
        let root = network.root.as_mut().ok_or(NCCL_INVALID_USAGE)?;
        send_all(root, &local).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        let mut result = vec![0u8; bytes];
        recv_exact(root, &mut result).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        result
    };
    shm.publish_final(&final_result, generation);
    Ok(())
}

fn all_gather_shm(
    comm: &Comm,
    shm: &mut shm::Shm,
    layout: &HostLayout,
    input: &[u8],
    bytes: usize,
) -> Result<Vec<u8>, NcclResult> {
    let world_bytes = bytes * comm.world;
    if world_bytes > shm.slot_bytes() {
        return Err(NCCL_INVALID_USAGE);
    }
    let generation = shm.begin_input();
    shm.input_slot_mut(bytes).copy_from_slice(input);
    shm.mark_started(generation);
    if !layout.is_leader() {
        shm.wait_final(generation);
        return Ok(shm.result_slot(world_bytes).to_vec());
    }
    shm.wait_started(generation);
    let local = shm.collect_inputs(bytes);
    let final_result = if layout.leader == 0 {
        let remote_leaders = layout.remote_leaders();
        let cross = comm.cross.as_ref().map(|cross| cross.lock().unwrap());
        let mut parts = Vec::with_capacity(remote_leaders.len() + 1);
        parts.push(local);
        if let Some(cross) = &cross {
            for leader in &remote_leaders {
                let group_size = layout
                    .groups
                    .iter()
                    .find(|group| group.first() == Some(leader))
                    .map(Vec::len)
                    .ok_or(NCCL_INVALID_USAGE)?;
                parts.push(
                    cross
                        .root_recv(*leader, bytes * group_size)
                        .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?,
                );
            }
            let full = parts.concat();
            for leader in &remote_leaders {
                cross
                    .root_send(*leader, &full)
                    .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
            }
            full
        } else {
            return Err(NCCL_INVALID_USAGE);
        }
    } else {
        let Some(cross) = &comm.cross else {
            return Err(NCCL_INVALID_USAGE);
        };
        let cross = cross.lock().unwrap();
        cross
            .leader_send(&local)
            .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        cross
            .leader_recv(world_bytes)
            .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?
    };
    shm.publish_final(&final_result, generation);
    Ok(final_result)
}

fn broadcast_shm(
    comm: &Comm,
    shm: &mut shm::Shm,
    layout: &HostLayout,
    input: Option<&[u8]>,
    bytes: usize,
) -> Result<Vec<u8>, NcclResult> {
    let generation = shm.begin_input();
    if comm.rank == 0 {
        let input = input.ok_or(NCCL_INVALID_USAGE)?;
        shm.input_slot_mut(bytes).copy_from_slice(input);
        let Some(cross) = &comm.cross else {
            return Err(NCCL_INVALID_USAGE);
        };
        let cross = cross.lock().unwrap();
        for leader in layout.remote_leaders() {
            cross
                .root_send(leader, input)
                .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        }
        shm.publish_final(input, generation);
        Ok(input.to_vec())
    } else if layout.is_leader() {
        let Some(cross) = &comm.cross else {
            return Err(NCCL_INVALID_USAGE);
        };
        let cross = cross.lock().unwrap();
        let result = cross
            .leader_recv(bytes)
            .map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        shm.publish_final(&result, generation);
        Ok(result)
    } else {
        shm.wait_final(generation);
        Ok(shm.result_slot(bytes).to_vec())
    }
}

#[allow(clippy::too_many_arguments)]
fn all_reduce_shm_two_rank(
    comm: &Comm,
    shm: &mut shm::Shm,
    sendbuff: u64,
    recvbuff: u64,
    bytes: usize,
    dtype: DataType,
    op: ReduceOp,
    stream: u64,
) -> NcclResult {
    if comm.world != 2 || comm.layout.is_some() || bytes > shm.slot_bytes() {
        return NCCL_INVALID_USAGE;
    }
    let slot = shm.input_slot_mut(bytes);
    if device_to_host(comm.runtime.as_ref(), sendbuff, slot).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    shm.barrier();
    let result = shm.symmetric_result(bytes, dtype, op);
    shm.write_own_result(&result);
    if comm
        .runtime
        .copy_host_to_device_async(recvbuff, shm.own_result_slot(bytes), stream)
        .is_err()
    {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn all_reduce_shm(
    comm: &Comm,
    shm: &mut shm::Shm,
    layout: Option<&HostLayout>,
    sendbuff: u64,
    recvbuff: u64,
    bytes: usize,
    dtype: DataType,
    op: ReduceOp,
) -> NcclResult {
    let generation = shm.begin_input();
    {
        let slot = shm.input_slot_mut(bytes);
        if device_to_host(comm.runtime.as_ref(), sendbuff, slot).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
    }
    shm.mark_started(generation);
    let result = match layout {
        Some(layout) if !matches!(op, ReduceOp::Avg) => {
            all_reduce_two_level_finish(comm, shm, layout, generation, bytes, dtype, op)
        }
        _ => {
            shm.finish_single(generation, bytes, dtype, op);
            Ok(())
        }
    };
    if result.is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let result = shm.result_slot(bytes);
    if host_to_device(comm.runtime.as_ref(), recvbuff, result).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

fn all_reduce_host(
    comm: &Comm,
    send: &[u8],
    dtype: DataType,
    op: ReduceOp,
) -> Result<Vec<u8>, NcclResult> {
    let mut network = comm.star_network().lock().unwrap();
    if comm.world == 1 {
        return Ok(send.to_vec());
    }
    if comm.rank == 0 {
        let mut buffers = Vec::with_capacity(comm.world);
        buffers.push(send.to_vec());
        for peer in &mut network.peers {
            let mut buffer = vec![0u8; send.len()];
            recv_exact(peer, &mut buffer).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
            buffers.push(buffer);
        }
        let result = reduce_bytes(op, dtype, &buffers);
        for peer in &mut network.peers {
            send_all(peer, &result).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        }
        Ok(result)
    } else {
        let root = network.root.as_mut().unwrap();
        send_all(root, send).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        let mut result = vec![0u8; send.len()];
        recv_exact(root, &mut result).map_err(|_| NCCL_UNHANDLED_CUDA_ERROR)?;
        Ok(result)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclAllReduce(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    op: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    if sendbuff.is_null() || recvbuff.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let comm = unsafe { &*comm };
    let Some(builtin) = ReduceOp::from_raw(op) else {
        return compatibility::pre_mul_sum(
            comm,
            op,
            dtype,
            count,
            sendbuff,
            recvbuff,
            stream,
            compatibility::Reduction::All,
        );
    };
    if p2p_group::active() {
        return p2p_group::defer_collective(
            std::ptr::from_ref(comm).cast_mut(),
            sendbuff,
            recvbuff,
            stream,
            move |comm, send, recv, stream| {
                ncclAllReduce(send, recv, count, datatype, op, comm, stream)
            },
        );
    }
    let op = builtin;
    if let Transport::Peers(group) = &comm.transport {
        return execute_peer_collective(
            comm,
            group,
            Collective::AllReduce(dtype, op),
            sendbuff,
            recvbuff,
            bytes,
            stream,
        );
    }
    if comm
        .compatibility
        .finalized
        .load(std::sync::atomic::Ordering::Acquire)
    {
        return NCCL_INVALID_USAGE;
    }
    if let Some(kernel) = &comm.kernel {
        if matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::Bfloat16
        ) && matches!(op, ReduceOp::Sum)
            && bytes <= shm_threshold()
        {
            let kernel = kernel.lock().unwrap();
            let result = kernel.submit(
                sendbuff as u64,
                recvbuff as u64,
                bytes,
                dtype,
                op,
                stream as u64,
            );
            if result == NCCL_SUCCESS {
                return result;
            }
        }
    }
    if let Err(error) = synchronize_stream(comm, stream) {
        return error;
    }
    if op == ReduceOp::Sum
        && matches!(
            dtype,
            DataType::Float32 | DataType::Bfloat16 | DataType::Float16
        )
        && let (Some(ipc), Some(shm)) = (&comm.ipc, &comm.shm)
    {
        let mut ipc = ipc.lock().unwrap();
        if bytes <= ipc.capacity() {
            let shm = shm.lock().unwrap();
            let result = ipc.run(&shm, sendbuff as u64, recvbuff as u64, bytes, dtype);
            if result == NCCL_SUCCESS {
                return result;
            }
        }
    }
    if let Some(shm) = &comm.shm {
        let mut shm = shm.lock().unwrap();
        if comm.world == 2
            && comm.layout.is_none()
            && bytes <= shm.slot_bytes()
            && bytes <= shm_threshold()
        {
            let symmetric = all_reduce_shm_two_rank(
                comm,
                &mut shm,
                sendbuff as u64,
                recvbuff as u64,
                bytes,
                dtype,
                op,
                stream as u64,
            );
            if symmetric == NCCL_SUCCESS {
                return symmetric;
            }
        }
        if bytes <= shm.slot_bytes()
            && bytes <= shm_threshold()
            && !(comm.layout.is_some() && matches!(op, ReduceOp::Avg))
        {
            return all_reduce_shm(
                comm,
                &mut shm,
                comm.layout.as_ref(),
                sendbuff as u64,
                recvbuff as u64,
                bytes,
                dtype,
                op,
            );
        }
    }
    let mut host = vec![0u8; bytes];
    if device_to_host(comm.runtime.as_ref(), sendbuff as u64, &mut host).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let result = match all_reduce_host(comm, &host, dtype, op) {
        Ok(result) => result,
        Err(error) => return error,
    };
    if host_to_device(comm.runtime.as_ref(), recvbuff as u64, &result).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclAllGather(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    if sendbuff.is_null() || recvbuff.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let comm = unsafe { &*comm };
    let Some(bytes) = count
        .checked_mul(dtype.bytes())
        .filter(|bytes| bytes.checked_mul(comm.world).is_some())
    else {
        return NCCL_INVALID_ARGUMENT;
    };
    if p2p_group::active() {
        return p2p_group::defer_collective(
            std::ptr::from_ref(comm).cast_mut(),
            sendbuff,
            recvbuff,
            stream,
            move |comm, send, recv, stream| {
                ncclAllGather(send, recv, count, datatype, comm, stream)
            },
        );
    }
    if let Transport::Peers(group) = &comm.transport {
        return execute_peer_collective(
            comm,
            group,
            Collective::AllGather(dtype),
            sendbuff,
            recvbuff,
            bytes,
            stream,
        );
    }
    if let Err(error) = synchronize_stream(comm, stream) {
        return error;
    }
    if let (Some(shm), Some(layout)) = (&comm.shm, &comm.layout) {
        let mut shm = shm.lock().unwrap();
        if layout.groups.len() > 1 && bytes * comm.world <= shm.slot_bytes() {
            let mut input = vec![0u8; bytes];
            if device_to_host(comm.runtime.as_ref(), sendbuff as u64, &mut input).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
            if let Ok(result) = all_gather_shm(comm, &mut shm, layout, &input, bytes) {
                if host_to_device(comm.runtime.as_ref(), recvbuff as u64, &result).is_err() {
                    return NCCL_UNHANDLED_CUDA_ERROR;
                }
                return NCCL_SUCCESS;
            }
        }
    }
    let mut host = vec![0u8; bytes];
    if device_to_host(comm.runtime.as_ref(), sendbuff as u64, &mut host).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let mut network = comm.star_network().lock().unwrap();
    let result = if comm.rank == 0 {
        let mut all = Vec::with_capacity(bytes * comm.world);
        all.extend_from_slice(&host);
        for peer in &mut network.peers {
            let mut buffer = vec![0u8; bytes];
            if recv_exact(peer, &mut buffer).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
            all.extend_from_slice(&buffer);
        }
        for peer in &mut network.peers {
            if send_all(peer, &all).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
        }
        all
    } else {
        let root = network.root.as_mut().unwrap();
        if send_all(root, &host).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        let mut all = vec![0u8; bytes * comm.world];
        if recv_exact(root, &mut all).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        all
    };
    drop(network);
    if host_to_device(comm.runtime.as_ref(), recvbuff as u64, &result).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclBroadcast(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    root_rank: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    if recvbuff.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    if root_rank < 0 || root_rank as usize >= unsafe { (*comm).world } {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let comm = unsafe { &*comm };
    if p2p_group::active() {
        return p2p_group::defer_collective(
            std::ptr::from_ref(comm).cast_mut(),
            sendbuff,
            recvbuff,
            stream,
            move |comm, send, recv, stream| {
                ncclBroadcast(send, recv, count, datatype, root_rank, comm, stream)
            },
        );
    }
    if let Transport::Peers(group) = &comm.transport {
        return execute_peer_collective(
            comm,
            group,
            Collective::Broadcast(dtype, root_rank as usize),
            sendbuff,
            recvbuff,
            bytes,
            stream,
        );
    }
    if let Err(error) = synchronize_stream(comm, stream) {
        return error;
    }
    if let (Some(shm), Some(layout)) = (&comm.shm, &comm.layout) {
        let mut shm = shm.lock().unwrap();
        if layout.groups.len() > 1 && root_rank == 0 && bytes <= shm.slot_bytes() {
            let mut input = vec![0u8; bytes];
            if !sendbuff.is_null()
                && device_to_host(comm.runtime.as_ref(), sendbuff as u64, &mut input).is_err()
            {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
            let send = if sendbuff.is_null() {
                None
            } else {
                Some(input.as_slice())
            };
            if let Ok(result) = broadcast_shm(comm, &mut shm, layout, send, bytes) {
                if host_to_device(comm.runtime.as_ref(), recvbuff as u64, &result).is_err() {
                    return NCCL_UNHANDLED_CUDA_ERROR;
                }
                return NCCL_SUCCESS;
            }
        }
    }
    // NCCL allows non-root ranks to pass a null send buffer; rank 0 still
    // needs a buffer from every peer so it can select the root's payload.
    let mut host = vec![0u8; bytes];
    if !sendbuff.is_null()
        && device_to_host(comm.runtime.as_ref(), sendbuff as u64, &mut host).is_err()
    {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let mut network = comm.star_network().lock().unwrap();
    let result = if comm.rank == 0 {
        let mut buffers = Vec::with_capacity(comm.world);
        buffers.push(host.clone());
        for peer in &mut network.peers {
            let mut buffer = vec![0u8; bytes];
            if recv_exact(peer, &mut buffer).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
            buffers.push(buffer);
        }
        let selected = buffers.get(root_rank as usize).cloned().unwrap_or(host);
        for peer in &mut network.peers {
            if send_all(peer, &selected).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
        }
        selected
    } else {
        let root = network.root.as_mut().unwrap();
        if send_all(root, &host).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        let mut selected = vec![0u8; bytes];
        if recv_exact(root, &mut selected).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        selected
    };
    drop(network);
    if host_to_device(comm.runtime.as_ref(), recvbuff as u64, &result).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn reduce_scatter_shm(
    comm: &Comm,
    shm: &mut shm::Shm,
    layout: Option<&HostLayout>,
    sendbuff: u64,
    recvbuff: u64,
    width: usize,
    total: usize,
    dtype: DataType,
    op: ReduceOp,
) -> NcclResult {
    let generation = shm.begin_input();
    {
        let slot = shm.input_slot_mut(total);
        if device_to_host(comm.runtime.as_ref(), sendbuff, slot).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
    }
    shm.mark_started(generation);
    let result = match layout {
        Some(layout) if !matches!(op, ReduceOp::Avg) => {
            all_reduce_two_level_finish(comm, shm, layout, generation, total, dtype, op)
        }
        _ => {
            shm.finish_single(generation, total, dtype, op);
            Ok(())
        }
    };
    if result.is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let full = shm.result_slot(total);
    let start = comm.rank * width;
    let end = (start + width).min(total);
    if host_to_device(comm.runtime.as_ref(), recvbuff, &full[start..end]).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclReduceScatter(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    op: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    if sendbuff.is_null() || recvbuff.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    // NCCL's reduce-scatter count is per rank: the send buffer holds
    // count * world elements and each rank receives count elements.
    let comm = unsafe { &*comm };
    let Some(width) = count.checked_mul(dtype.bytes()) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let Some(bytes) = width.checked_mul(comm.world) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let Some(builtin) = ReduceOp::from_raw(op) else {
        return compatibility::pre_mul_sum(
            comm,
            op,
            dtype,
            count,
            sendbuff,
            recvbuff,
            stream,
            compatibility::Reduction::Scatter,
        );
    };
    if p2p_group::active() {
        return p2p_group::defer_collective(
            std::ptr::from_ref(comm).cast_mut(),
            sendbuff,
            recvbuff,
            stream,
            move |comm, send, recv, stream| {
                ncclReduceScatter(send, recv, count, datatype, op, comm, stream)
            },
        );
    }
    let op = builtin;
    if let Transport::Peers(group) = &comm.transport {
        return execute_peer_collective(
            comm,
            group,
            Collective::ReduceScatter(dtype, op),
            sendbuff,
            recvbuff,
            bytes,
            stream,
        );
    }
    if let Err(error) = synchronize_stream(comm, stream) {
        return error;
    }
    if let Some(shm) = &comm.shm {
        let mut shm = shm.lock().unwrap();
        if bytes <= shm.slot_bytes() && !(comm.layout.is_some() && matches!(op, ReduceOp::Avg)) {
            return reduce_scatter_shm(
                comm,
                &mut shm,
                comm.layout.as_ref(),
                sendbuff as u64,
                recvbuff as u64,
                width,
                bytes,
                dtype,
                op,
            );
        }
    }
    let mut host = vec![0u8; bytes];
    if device_to_host(comm.runtime.as_ref(), sendbuff as u64, &mut host).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let mut network = comm.star_network().lock().unwrap();
    let result = if comm.rank == 0 {
        let mut buffers = Vec::with_capacity(comm.world);
        buffers.push(host);
        for peer in &mut network.peers {
            let mut buffer = vec![0u8; bytes];
            if recv_exact(peer, &mut buffer).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
            buffers.push(buffer);
        }
        let reduced = reduce_bytes(op, dtype, &buffers);
        for (index, peer) in network.peers.iter_mut().enumerate() {
            let start = (index + 1) * width;
            let end = (start + width).min(bytes);
            if send_all(peer, &reduced[start..end]).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
        }
        reduced[..width].to_vec()
    } else {
        let root = network.root.as_mut().unwrap();
        if send_all(root, &host).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        let mut chunk = vec![0u8; width];
        if recv_exact(root, &mut chunk).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        chunk
    };
    drop(network);
    if host_to_device(comm.runtime.as_ref(), recvbuff as u64, &result).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclReduce(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    op: i32,
    root_rank: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    if sendbuff.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let comm = unsafe { &*comm };
    if root_rank < 0
        || root_rank as usize >= comm.world
        || (comm.rank == root_rank as usize && recvbuff.is_null())
    {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(builtin) = ReduceOp::from_raw(op) else {
        return compatibility::pre_mul_sum(
            comm,
            op,
            dtype,
            count,
            sendbuff,
            recvbuff,
            stream,
            compatibility::Reduction::Root(root_rank as usize),
        );
    };
    if p2p_group::active() {
        return p2p_group::defer_collective(
            std::ptr::from_ref(comm).cast_mut(),
            sendbuff,
            recvbuff,
            stream,
            move |comm, send, recv, stream| {
                ncclReduce(send, recv, count, datatype, op, root_rank, comm, stream)
            },
        );
    }
    let op = builtin;
    if let Transport::Peers(group) = &comm.transport {
        return execute_peer_collective(
            comm,
            group,
            Collective::Reduce(dtype, op, root_rank as usize),
            sendbuff,
            recvbuff,
            bytes,
            stream,
        );
    }
    if let Err(error) = synchronize_stream(comm, stream) {
        return error;
    }
    let mut host = vec![0u8; bytes];
    if device_to_host(comm.runtime.as_ref(), sendbuff as u64, &mut host).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let mut network = comm.star_network().lock().unwrap();
    let reduced = if comm.rank == 0 {
        let mut buffers = Vec::with_capacity(comm.world);
        buffers.push(host);
        for peer in &mut network.peers {
            let mut buffer = vec![0u8; bytes];
            if recv_exact(peer, &mut buffer).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
            buffers.push(buffer);
        }
        let reduced = reduce_bytes(op, dtype, &buffers);
        let selected = reduced.clone();
        for peer in &mut network.peers {
            if send_all(peer, &selected).is_err() {
                return NCCL_UNHANDLED_CUDA_ERROR;
            }
        }
        reduced
    } else {
        let root = network.root.as_mut().unwrap();
        if send_all(root, &host).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        let mut reduced = vec![0u8; bytes];
        if recv_exact(root, &mut reduced).is_err() {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        reduced
    };
    drop(network);
    if comm.rank == root_rank as usize
        && host_to_device(comm.runtime.as_ref(), recvbuff as u64, &reduced).is_err()
    {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclAlltoAll(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    p2p_group::all_to_all(sendbuff, recvbuff, count, datatype, comm, stream)
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclGather(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    root: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    p2p_group::rooted_exchange(
        p2p_group::RootedExchange::Gather,
        sendbuff,
        recvbuff,
        count,
        datatype,
        root,
        comm,
        stream,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclScatter(
    sendbuff: *const std::ffi::c_void,
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    root: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    p2p_group::rooted_exchange(
        p2p_group::RootedExchange::Scatter,
        sendbuff,
        recvbuff,
        count,
        datatype,
        root,
        comm,
        stream,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclSend(
    sendbuff: *const std::ffi::c_void,
    count: usize,
    datatype: i32,
    dest: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    if p2p_group::active() {
        return p2p_group::send(sendbuff, count, datatype, dest, comm, stream);
    }
    if sendbuff.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let comm = unsafe { &*comm };
    if dest < 0 || dest as usize >= comm.world || dest as usize == comm.rank {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return NCCL_INVALID_ARGUMENT;
    };
    #[cfg(target_os = "linux")]
    if let Transport::Peers(group) = &comm.transport
        && group
            .cuda_send_snapshots
            .get()
            .is_some_and(|pool| pool.accepts(bytes))
    {
        match try_cuda_peer_send(
            comm,
            group,
            dest as usize,
            dtype,
            sendbuff as u64,
            bytes,
            stream as u64,
        ) {
            Ok(true) => return NCCL_SUCCESS,
            Ok(false) => {}
            Err(status) => return status,
        }
    }
    let log = profile::direct_log();
    let mut sync = profile::Timer::new(log.is_some());
    if let Err(error) = sync.measure(|| synchronize_stream(comm, stream)) {
        return error;
    }
    let mut staging = profile::Timer::new(log.is_some());
    let host = match staging.measure(|| {
        let cached = match &comm.transport {
            Transport::Peers(group) if group.requests.can_reuse_host_input(bytes) => {
                group.requests.take_host_input(bytes)
            }
            _ => None,
        };
        let mut host = cached.unwrap_or_else(|| peer::requests::HostInput::Fresh(vec![0; bytes]));
        comm.runtime
            .copy_device_to_host(sendbuff as u64, host.as_mut())
            .map(|()| host)
    }) {
        Ok(host) => host,
        Err(error) => return comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR),
    };
    let mut enqueue = profile::Timer::new(log.is_some());
    let result = enqueue.measure(|| match &comm.transport {
        Transport::Star { p2p, .. } => p2p
            .lock()
            .unwrap()
            .send(dest as u32, host.as_slice())
            .map_err(|error| error.to_string()),
        Transport::Peers(group) => group
            .send_host_input(dest as usize, dtype, host)
            .map_err(|error| error.to_string()),
    });
    if result.is_ok()
        && let Some(log) = log
        && let Transport::Peers(group) = &comm.transport
    {
        profile::record_direct(
            log,
            (group.profile_group(), comm.rank, dest as usize),
            "send",
            dtype,
            bytes,
            [sync.elapsed(), staging.elapsed(), enqueue.elapsed()],
        );
    }
    result.map_or_else(
        |error| set_error(format!("p2p send: {error}")),
        |()| NCCL_SUCCESS,
    )
}

#[cfg(target_os = "linux")]
fn try_cuda_peer_send(
    comm: &Comm,
    group: &Arc<PeerGroup>,
    peer: usize,
    dtype: DataType,
    source: u64,
    bytes: usize,
    stream: u64,
) -> Result<bool, NcclResult> {
    use peer::requests::cuda::stream_supported;

    check_comm_live(comm)?;
    let Some(context) = comm.runtime.cuda_context() else {
        return Ok(false);
    };
    let device_error = |error| comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR);
    if !stream_supported(&context, stream).map_err(device_error)? {
        return Ok(false);
    }
    let Some(mut admission) = group.requests.admit(bytes) else {
        return Ok(false);
    };
    let pool = group
        .cuda_send_snapshots
        .get()
        .expect("enabled CUDA snapshot pool");
    let log = profile::direct_log();
    let mut staging = profile::Timer::new(log.is_some());
    let Some(staged) = staging
        .measure(|| pool.stage(source, bytes, stream, admission.take_staging()))
        .map_err(device_error)?
    else {
        return Ok(false);
    };
    let mut enqueue = profile::Timer::new(log.is_some());
    enqueue
        .measure(|| group.send_cuda(peer, dtype, staged, admission))
        .map_err(|error| set_error(format!("p2p send: {error}")))?;
    if let Some(log) = log {
        profile::record_direct(
            log,
            (group.profile_group(), comm.rank, peer),
            "async_send",
            dtype,
            bytes,
            [Duration::ZERO, staging.elapsed(), enqueue.elapsed()],
        );
    }
    Ok(true)
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclRecv(
    recvbuff: *mut std::ffi::c_void,
    count: usize,
    datatype: i32,
    src: i32,
    comm: *mut Comm,
    stream: *mut std::ffi::c_void,
) -> NcclResult {
    if p2p_group::active() {
        return p2p_group::recv(recvbuff, count, datatype, src, comm, stream);
    }
    if recvbuff.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let comm = unsafe { &*comm };
    if src < 0 || src as usize >= comm.world || src as usize == comm.rank {
        return NCCL_INVALID_ARGUMENT;
    }
    let log = profile::direct_log();
    let mut sync = profile::Timer::new(log.is_some());
    if let Err(error) = sync.measure(|| synchronize_stream(comm, stream)) {
        return error;
    }
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let mut receive = profile::Timer::new(log.is_some());
    let received = receive.measure(|| match &comm.transport {
        Transport::Star { p2p, .. } => p2p
            .lock()
            .unwrap()
            .recv(src as u32, bytes)
            .map_err(|error| error.to_string()),
        Transport::Peers(group) => group
            .recv(src as usize, dtype, bytes)
            .map_err(|error| error.to_string()),
    });
    let result = match received {
        Ok(buffer) => buffer,
        Err(error) => return set_error(format!("p2p recv: {error}")),
    };
    if let Err(error) = check_comm_live(comm) {
        return error;
    }
    let mut upload = profile::Timer::new(log.is_some());
    if let Err(error) =
        upload.measure(|| comm.runtime.copy_host_to_device(recvbuff as u64, &result))
    {
        return comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR);
    }
    if let Some(log) = log
        && let Transport::Peers(group) = &comm.transport
    {
        profile::record_direct(
            log,
            (group.profile_group(), comm.rank, src as usize),
            "recv",
            dtype,
            bytes,
            [sync.elapsed(), receive.elapsed(), upload.elapsed()],
        );
    }
    NCCL_SUCCESS
}

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyModule};

#[cfg(feature = "python")]
fn unique_id_for_port(port: u16) -> NcclUniqueId {
    let mut bytes = [0u8; 128];
    bytes[..4].copy_from_slice(b"PLNC");
    bytes[4..6].copy_from_slice(&port.to_le_bytes());
    NcclUniqueId { internal: bytes }
}

#[cfg(feature = "python")]
#[pyclass]
struct CommHandle {
    ptr: *mut Comm,
}

#[cfg(feature = "python")]
unsafe impl Send for CommHandle {}
#[cfg(feature = "python")]
unsafe impl Sync for CommHandle {}

#[cfg(feature = "python")]
impl CommHandle {
    fn pointer(&self) -> *mut Comm {
        self.ptr
    }

    fn metadata_peer(&self, peer: usize) -> PyResult<&Arc<PeerGroup>> {
        let comm = unsafe { &*self.ptr };
        if peer >= comm.world || peer == comm.rank {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid metadata peer",
            ));
        }
        let Transport::Peers(group) = &comm.transport else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "metadata requires a peer communicator",
            ));
        };
        if !group.peer_metadata {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "metadata is disabled on the peer communicator",
            ));
        }
        check_comm_live(comm).map_err(|status| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "metadata communicator unavailable ({status}): {}",
                take_last_error()
            ))
        })?;
        Ok(group)
    }

    fn call(
        &self,
        py: Python<'_>,
        function: impl FnOnce(*mut Comm) -> NcclResult + Send,
    ) -> NcclResult {
        if matches!(&unsafe { &*self.ptr }.transport, Transport::Peers(_)) {
            py.allow_threads(move || function(self.pointer()))
        } else {
            function(self.ptr)
        }
    }

    fn submit_peer_request(
        &self,
        py: Python<'_>,
        descriptor: native::PlaitPeerCollective,
        send: u64,
        stream: u64,
        device: bool,
    ) -> PyResult<Option<PyPeerRequest>> {
        let outcome = py.allow_threads(|| {
            let comm = unsafe { &*self.pointer() };
            if device {
                native::PlaitPeerRequest::submit_device(comm, &descriptor, send, stream)
            } else {
                native::PlaitPeerRequest::submit(comm, &descriptor, send, stream)
            }
        });
        match outcome {
            Ok(request) => Ok(Some(PyPeerRequest(Mutex::new(Some(request))))),
            Err(native::PLAIT_PEER_BUSY | native::PLAIT_PEER_UNSUPPORTED) => Ok(None),
            Err(status) => Err(peer_request_error(status)),
        }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl CommHandle {
    #[new]
    fn new(rank: i32, world: i32, device: i32, port: u16) -> PyResult<Self> {
        let id = unique_id_for_port(port);
        let ptr = create_comm(world, &id, rank, Some(device as usize))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok(Self { ptr })
    }

    #[pyo3(signature = (address, seeds, calibration, update=None, timeout_ms=5000))]
    fn compute_rate(
        &self,
        py: Python<'_>,
        address: &str,
        seeds: Vec<String>,
        calibration: &str,
        update: Option<(u64, u64)>,
        timeout_ms: u32,
    ) -> PyResult<u64> {
        python_control::compute_rate(self, py, address, seeds, calibration, update, timeout_ms)
    }

    #[getter]
    fn rank(&self) -> i32 {
        unsafe { (*self.ptr).rank as i32 }
    }

    #[getter]
    fn world(&self) -> i32 {
        unsafe { (*self.ptr).world as i32 }
    }

    #[getter]
    fn peer_failed(&self) -> Option<bool> {
        unsafe { &*self.ptr }.peers_failed()
    }

    fn abort(&self) {
        unsafe { &*self.ptr }.cancel_peers();
    }

    fn finalize_for_destroy(&self, py: Python<'_>) -> NcclResult {
        let address = self.ptr.expose_provenance();
        py.allow_threads(move || {
            finalize_ascend_on_destroy(std::ptr::with_exposed_provenance_mut(address))
        })
    }

    fn report_execution_failure(&self) {
        if let Transport::Peers(group) = &unsafe { &*self.ptr }.transport {
            group.fail(GroupFault::Device);
        }
    }

    #[getter]
    fn peer_metadata_limit(&self) -> usize {
        match &unsafe { &*self.ptr }.transport {
            Transport::Peers(group) if group.peer_metadata => peer::DIRECT_METADATA_LIMIT,
            _ => 0,
        }
    }

    fn send_peer_metadata(&self, py: Python<'_>, peer: usize, payload: &[u8]) -> PyResult<()> {
        if payload.len() > peer::DIRECT_METADATA_LIMIT {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "peer metadata exceeds limit",
            ));
        }
        let group = self.metadata_peer(peer)?;
        let payload = payload.to_vec();
        py.allow_threads(|| group.send_metadata(peer, payload))
            .map_err(Into::into)
    }

    fn recv_peer_metadata<'py>(
        &self,
        py: Python<'py>,
        peer: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let group = self.metadata_peer(peer)?;
        let payload = py.allow_threads(|| group.recv_metadata(peer))?;
        self.metadata_peer(peer)?;
        Ok(PyBytes::new(py, &payload))
    }

    fn submit_all_gather(
        &self,
        py: Python<'_>,
        send: u64,
        count: usize,
        datatype: i32,
        stream: u64,
    ) -> PyResult<Option<PyPeerRequest>> {
        self.submit_peer_request(
            py,
            native::PlaitPeerCollective {
                kind: 2,
                datatype,
                count,
                reduction: 0,
                root: 0,
            },
            send,
            stream,
            false,
        )
    }

    #[pyo3(signature = (send, count, datatype, reduction, stream, device=false))]
    #[allow(clippy::too_many_arguments)] // The Python token is in addition to the request arguments.
    fn submit_all_reduce(
        &self,
        py: Python<'_>,
        send: u64,
        count: usize,
        datatype: i32,
        reduction: i32,
        stream: u64,
        device: bool,
    ) -> PyResult<Option<PyPeerRequest>> {
        self.submit_peer_request(
            py,
            native::PlaitPeerCollective {
                kind: 1,
                datatype,
                count,
                reduction,
                root: 0,
            },
            send,
            stream,
            device,
        )
    }

    fn all_reduce(
        &self,
        py: Python<'_>,
        send: u64,
        recv: u64,
        count: usize,
        dtype: i32,
        op: i32,
    ) -> i32 {
        self.call(py, |ptr| {
            ncclAllReduce(
                send as *const std::ffi::c_void,
                recv as *mut std::ffi::c_void,
                count,
                dtype,
                op,
                ptr,
                std::ptr::null_mut(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)] // The Python token is in addition to the public ABI.
    fn all_reduce_stream(
        &self,
        py: Python<'_>,
        send: u64,
        recv: u64,
        count: usize,
        dtype: i32,
        op: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |ptr| {
            ncclAllReduce(
                send as *const std::ffi::c_void,
                recv as *mut std::ffi::c_void,
                count,
                dtype,
                op,
                ptr,
                stream as *mut std::ffi::c_void,
            )
        })
    }

    fn all_reduce_fp8_to_f32(&self, py: Python<'_>, send: u64, recv: u64, count: usize) -> i32 {
        self.call(py, |ptr| all_reduce_fp8(ptr, send, recv, count))
    }

    #[pyo3(signature = (send, recv, count, dtype, stream=0))]
    fn all_gather(
        &self,
        py: Python<'_>,
        send: u64,
        recv: u64,
        count: usize,
        dtype: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |ptr| {
            ncclAllGather(
                send as *const std::ffi::c_void,
                recv as *mut std::ffi::c_void,
                count,
                dtype,
                ptr,
                stream as *mut std::ffi::c_void,
            )
        })
    }

    #[pyo3(signature = (send, recv, count, dtype, stream=0))]
    fn all_to_all(
        &self,
        py: Python<'_>,
        send: u64,
        recv: u64,
        count: usize,
        dtype: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |ptr| {
            ncclAlltoAll(
                send as *const std::ffi::c_void,
                recv as *mut std::ffi::c_void,
                count,
                dtype,
                ptr,
                stream as *mut std::ffi::c_void,
            )
        })
    }

    #[pyo3(signature = (send, recv, count, dtype, root, stream=0))]
    #[allow(clippy::too_many_arguments)]
    fn broadcast(
        &self,
        py: Python<'_>,
        send: u64,
        recv: u64,
        count: usize,
        dtype: i32,
        root: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |ptr| {
            ncclBroadcast(
                send as *const std::ffi::c_void,
                recv as *mut std::ffi::c_void,
                count,
                dtype,
                root,
                ptr,
                stream as *mut std::ffi::c_void,
            )
        })
    }

    #[pyo3(signature = (send, recv, count, dtype, op, stream=0))]
    #[allow(clippy::too_many_arguments)]
    fn reduce_scatter(
        &self,
        py: Python<'_>,
        send: u64,
        recv: u64,
        count: usize,
        dtype: i32,
        op: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |ptr| {
            ncclReduceScatter(
                send as *const std::ffi::c_void,
                recv as *mut std::ffi::c_void,
                count,
                dtype,
                op,
                ptr,
                stream as *mut std::ffi::c_void,
            )
        })
    }

    #[pyo3(signature = (send, recv, count, dtype, op, root, stream=0))]
    #[allow(clippy::too_many_arguments)]
    fn reduce(
        &self,
        py: Python<'_>,
        send: u64,
        recv: u64,
        count: usize,
        dtype: i32,
        op: i32,
        root: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |ptr| {
            ncclReduce(
                send as *const std::ffi::c_void,
                recv as *mut std::ffi::c_void,
                count,
                dtype,
                op,
                root,
                ptr,
                stream as *mut std::ffi::c_void,
            )
        })
    }

    #[pyo3(signature = (ptr, count, dtype, dest, stream=0))]
    fn send(
        &self,
        py: Python<'_>,
        ptr: u64,
        count: usize,
        dtype: i32,
        dest: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |comm| {
            ncclSend(
                ptr as *const std::ffi::c_void,
                count,
                dtype,
                dest,
                comm,
                stream as *mut std::ffi::c_void,
            )
        })
    }

    #[pyo3(signature = (ptr, count, dtype, src, stream=0))]
    fn recv(
        &self,
        py: Python<'_>,
        ptr: u64,
        count: usize,
        dtype: i32,
        src: i32,
        stream: u64,
    ) -> i32 {
        self.call(py, |comm| {
            ncclRecv(
                ptr as *mut std::ffi::c_void,
                count,
                dtype,
                src,
                comm,
                stream as *mut std::ffi::c_void,
            )
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "PeerRequest")]
struct PyPeerRequest(Mutex<Option<native::PlaitPeerRequest>>);

#[cfg(feature = "python")]
fn peer_request_error(status: NcclResult) -> PyErr {
    let detail = take_last_error();
    pyo3::exceptions::PyRuntimeError::new_err(if detail.is_empty() {
        format!("Plait peer request error {status}")
    } else {
        format!("Plait peer request error {status}: {detail}")
    })
}

#[cfg(feature = "python")]
#[pymethods]
impl PyPeerRequest {
    fn is_completed(&self) -> bool {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .is_none_or(|request| request.ready())
    }

    fn wait(
        &self,
        py: Python<'_>,
        owner: &CommHandle,
        target: u64,
        bytes: usize,
        stream: u64,
    ) -> PyResult<()> {
        self.deliver_to(py, owner, target, bytes, stream, native::Delivery::Wait)
            .map_err(peer_request_error)
    }

    fn try_enqueue(
        &self,
        py: Python<'_>,
        owner: &CommHandle,
        target: u64,
        bytes: usize,
        stream: u64,
    ) -> PyResult<bool> {
        match self.deliver_to(py, owner, target, bytes, stream, native::Delivery::Enqueue) {
            Ok(()) => Ok(true),
            Err(native::PLAIT_PEER_BUSY) => Ok(false),
            Err(status) => Err(peer_request_error(status)),
        }
    }
}

#[cfg(feature = "python")]
impl PyPeerRequest {
    fn deliver_to(
        &self,
        py: Python<'_>,
        owner: &CommHandle,
        target: u64,
        bytes: usize,
        stream: u64,
        delivery: native::Delivery,
    ) -> Result<(), NcclResult> {
        py.allow_threads(|| {
            let comm = unsafe { &*owner.pointer() };
            let (request, group) = {
                let mut slot = self.0.lock().unwrap();
                let group = slot
                    .as_mut()
                    .ok_or(NCCL_INVALID_USAGE)?
                    .prepare_delivery(comm, target, bytes, stream, delivery)?;
                (slot.take().expect("validated peer request"), group)
            };
            request.deliver(comm, group, target, stream, delivery)
        })
    }
}

#[cfg(feature = "python")]
fn all_reduce_fp8(ptr: *mut Comm, send: u64, recv: u64, count: usize) -> NcclResult {
    let comm = unsafe { &*ptr };
    if let Transport::Peers(group) = &comm.transport {
        return execute_peer_collective(
            comm,
            group,
            Collective::AllReduceFp8ToF32,
            send as _,
            recv as _,
            count,
            std::ptr::null_mut(),
        );
    }
    if count == 0 {
        return NCCL_SUCCESS;
    }
    let mut host = vec![0u8; count];
    if device_to_host(comm.runtime.as_ref(), send, &mut host).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let result = match all_reduce_fp8_host(comm, &host) {
        Ok(result) => result,
        Err(error) => return error,
    };
    if host_to_device(comm.runtime.as_ref(), recv, &result).is_err() {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    NCCL_SUCCESS
}

#[cfg(feature = "python")]
#[pyclass(name = "PeerListener")]
struct PyPeerListener(Option<PeerListener>);

#[cfg(feature = "python")]
#[pymethods]
impl PyPeerListener {
    #[new]
    #[pyo3(signature = (address, ticket, version=None, *, replicated_egress_bytes=None))]
    fn new(
        address: &str,
        ticket: [u8; 16],
        version: Option<&str>,
        replicated_egress_bytes: Option<u64>,
    ) -> PyResult<Self> {
        let address = address.parse().map_err(|error: std::net::AddrParseError| {
            pyo3::exceptions::PyValueError::new_err(error.to_string())
        })?;
        let listener = match version {
            None => PeerListener::bind(address, ticket),
            Some(version) => PeerListener::bind_in_epoch(
                address,
                ticket,
                python_control::parse_version(version)?,
            ),
        };
        listener
            .map(|mut listener| {
                if let Some(bytes) = replicated_egress_bytes {
                    listener.set_replicated_egress_bytes(bytes);
                }
                Self(Some(listener))
            })
            .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
    }

    fn endpoint(&self) -> PyResult<String> {
        self.0
            .as_ref()
            .map(|listener| listener.endpoint().address.to_string())
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("peer listener already used"))
    }

    fn connect(
        &mut self,
        py: Python<'_>,
        members: Vec<(String, [u8; 16])>,
        slot: usize,
        device: usize,
        timeout_ms: u32,
    ) -> PyResult<CommHandle> {
        let members = members
            .into_iter()
            .map(|(address, ticket)| {
                address
                    .parse()
                    .map(|address| PeerEndpoint { address, ticket })
            })
            .collect::<Result<Vec<_>, std::net::AddrParseError>>()
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let listener = self.0.take().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("peer listener already used")
        })?;
        py.allow_threads(move || {
            Comm::connect_peers(
                listener,
                members,
                slot,
                device,
                Duration::from_millis(timeout_ms.into()),
            )
            .map(|comm| CommHandle {
                ptr: Box::into_raw(comm),
            })
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }
}

#[cfg(feature = "python")]
#[pyfunction]
fn take_last_error() -> String {
    LAST_ERROR.with(|error| {
        std::mem::take(&mut *error.borrow_mut())
            .to_string_lossy()
            .into_owned()
    })
}

#[cfg(feature = "python")]
impl Drop for CommHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            ncclCommAbort(self.ptr);
        }
    }
}

#[cfg(feature = "python")]
fn id_from_bytes(bytes: &[u8]) -> PyResult<NcclUniqueId> {
    if bytes.len() != 128 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "group id must be 128 bytes",
        ));
    }
    let mut internal = [0u8; 128];
    internal.copy_from_slice(bytes);
    Ok(NcclUniqueId { internal })
}

#[cfg(feature = "python")]
#[pyfunction]
fn unique_id(port: u16) -> Vec<u8> {
    unique_id_for_port(port).internal.to_vec()
}

#[cfg(feature = "python")]
#[pyfunction]
fn new_group(world: usize, port: u16) -> Vec<u8> {
    unique_id_for_group(port, world).internal.to_vec()
}

#[cfg(feature = "python")]
#[pyfunction]
fn join_root(id: &[u8], device: usize) -> PyResult<CommHandle> {
    let id = id_from_bytes(id)?;
    let ptr =
        join_group(&id, Some(device), true).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    Ok(CommHandle { ptr })
}

#[cfg(feature = "python")]
#[pyfunction]
fn join(id: &[u8], device: usize) -> PyResult<CommHandle> {
    let id = id_from_bytes(id)?;
    let ptr =
        join_group(&id, Some(device), false).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    Ok(CommHandle { ptr })
}

#[cfg(feature = "python")]
#[pymodule]
fn _plait_nccl(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CommHandle>()?;
    module.add_class::<PyPeerRequest>()?;
    module.add_class::<PyPeerListener>()?;
    module.add_function(wrap_pyfunction!(
        python_control::join_versioned_group,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        python_control::join_versioned_model_group,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        python_control::join_versioned_decode_context_group,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        python_control::join_versioned_context_group,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        python_control::join_versioned_expert_group,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(take_last_error, module)?)?;
    module.add_function(wrap_pyfunction!(unique_id, module)?)?;
    module.add_function(wrap_pyfunction!(new_group, module)?)?;
    module.add_function(wrap_pyfunction!(join_root, module)?)?;
    module.add_function(wrap_pyfunction!(join, module)?)?;
    module.add("SUCCESS", NCCL_SUCCESS)?;
    module.add("UNHANDLED_CUDA_ERROR", NCCL_UNHANDLED_CUDA_ERROR)?;
    module.add("INVALID_USAGE", NCCL_INVALID_USAGE)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect()
    }

    #[test]
    fn reduces_float32_sum_and_average() {
        let buffers = vec![f32_bytes(&[1.0, 2.0]), f32_bytes(&[3.0, 4.0])];
        let sum = reduce_bytes(ReduceOp::Sum, DataType::Float32, &buffers);
        assert_eq!(sum, f32_bytes(&[4.0, 6.0]));
        let average = reduce_bytes(ReduceOp::Avg, DataType::Float32, &buffers);
        assert_eq!(average, f32_bytes(&[2.0, 3.0]));
        let product = reduce_bytes(
            ReduceOp::Prod,
            DataType::Float32,
            &[f32_bytes(&[2.0, 3.0]), f32_bytes(&[4.0, 5.0])],
        );
        assert_eq!(product, f32_bytes(&[8.0, 15.0]));
    }

    #[test]
    fn reduces_bfloat16_sum() {
        let left: Vec<u8> = [1.0f32, 2.0]
            .iter()
            .flat_map(|value| bf16::from_f32(*value).to_bits().to_ne_bytes())
            .collect();
        let right: Vec<u8> = [3.0f32, 4.0]
            .iter()
            .flat_map(|value| bf16::from_f32(*value).to_bits().to_ne_bytes())
            .collect();
        let sum = reduce_bytes(ReduceOp::Sum, DataType::Bfloat16, &[left, right]);
        let expected: Vec<u8> = [4.0f32, 6.0]
            .iter()
            .flat_map(|value| bf16::from_f32(*value).to_bits().to_ne_bytes())
            .collect();
        assert_eq!(sum, expected);
    }

    #[test]
    fn bulk_half_sum_matches_scalar_bits_in_slot_order() {
        for (dtype, exponent) in [(DataType::Float16, 0x7c00), (DataType::Bfloat16, 0x7f80)] {
            let words: Vec<_> = (0..=u16::MAX)
                .filter(|word| word & exponent != exponent)
                .collect();
            // A partial conversion block also has to retain the slot order.
            let elements = words.len() - 1;
            let bytes = elements * 2;
            let mut buffers: Vec<Vec<u8>> = (0..16)
                .map(|slot| {
                    (0..elements)
                        .flat_map(|index| words[(index + slot * 173) % words.len()].to_ne_bytes())
                        .collect()
                })
                .collect();
            // Reordering these four contributions would change the rounded sum.
            for (buffer, value) in
                buffers
                    .iter_mut()
                    .zip([32768.0, 2f32.powi(-24), -32768.0, 2f32.powi(-24)])
            {
                let word = match dtype {
                    DataType::Float16 => f16::from_f32(value).to_bits(),
                    DataType::Bfloat16 => bf16::from_f32(value).to_bits(),
                    _ => unreachable!(),
                };
                buffer[..2].copy_from_slice(&word.to_ne_bytes());
            }
            let check = |buffers: &[Vec<u8>], finite| {
                for count in [2, 3, 4, 8, 16] {
                    let peers = &buffers[..count];
                    let slices: Vec<_> = peers.iter().map(Vec::as_slice).collect();
                    let fast = match dtype {
                        DataType::Float16 => host_reduce::sum_fp16(&slices),
                        DataType::Bfloat16 => host_reduce::sum_bf16(&slices),
                        _ => unreachable!(),
                    };
                    assert_eq!(fast.is_some(), finite);
                    let expected: Vec<_> = (0..bytes)
                        .step_by(256)
                        .flat_map(|offset| {
                            let end = (offset + 256).min(bytes);
                            let chunk: Vec<_> =
                                peers.iter().map(|peer| &peer[offset..end]).collect();
                            reduce_slices(ReduceOp::Sum, dtype, &chunk)
                        })
                        .collect();
                    assert_eq!(reduce_slices(ReduceOp::Sum, dtype, &slices), expected);
                }
            };
            check(&buffers, true);

            buffers[1][..2].copy_from_slice(&(exponent | 3).to_ne_bytes());
            check(&buffers, false);
        }
    }

    #[test]
    fn fp8_e4m3_roundtrips_within_quantization_error() {
        for value in [0.0f32, 1.0, -1.0, 0.1, -0.1, 448.0, -448.0] {
            let bits = f32_to_fp8_e4m3(value);
            let decoded = fp8_e4m3_to_f32(bits);
            let tolerance = value.abs().max(1.0) * 0.07;
            assert!(
                (decoded - value).abs() <= tolerance,
                "{value} -> {bits:#04x} -> {decoded}"
            );
        }
        assert!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(448.0)).is_finite());
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
    }

    #[test]
    fn reduces_fp8_e4m3_in_float32_accumulator() {
        let left: Vec<u8> = [1.0f32, 2.0].iter().map(|v| f32_to_fp8_e4m3(*v)).collect();
        let right: Vec<u8> = [3.0f32, 4.0].iter().map(|v| f32_to_fp8_e4m3(*v)).collect();
        let sum = reduce_bytes(ReduceOp::Sum, DataType::Float8e4m3, &[left, right]);
        let decoded: Vec<f32> = sum.iter().map(|bits| fp8_e4m3_to_f32(*bits)).collect();
        assert!((decoded[0] - 4.0).abs() < 0.3);
        assert!((decoded[1] - 6.0).abs() < 0.4);
    }

    #[test]
    fn unique_id_encodes_port_and_magic() {
        let id = NcclUniqueId { internal: [0; 128] };
        let mut bytes = id.internal;
        bytes[..4].copy_from_slice(b"PLNC");
        bytes[4..6].copy_from_slice(&35000u16.to_le_bytes());
        assert_eq!(&bytes[..4], b"PLNC");
        assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 35000);
    }

    #[test]
    fn successive_nccl_ids_have_distinct_nonces() {
        let mut first = NcclUniqueId { internal: [0; 128] };
        let mut second = first;
        assert_eq!(ncclGetUniqueId(&mut first), NCCL_SUCCESS);
        assert_eq!(ncclGetUniqueId(&mut second), NCCL_SUCCESS);
        assert_ne!(first.internal[10..26], second.internal[10..26]);
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;

    #[test]
    fn group_id_carries_port_and_world() {
        let id = unique_id_for_group(35123, 8);
        assert_eq!(&id.internal[..4], b"PLNC");
        assert_eq!(port_from_id(&id), 35123);
        assert_eq!(world_from_id(&id), Some(8));
    }

    #[test]
    fn legacy_unique_id_has_no_world() {
        let id = NcclUniqueId { internal: [0; 128] };
        assert_eq!(world_from_id(&id), None);
    }
}
