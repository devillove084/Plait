//! Compatibility lifecycle for communicators created through the scalable C API.
//! The bootstrap coordinates the next membership. Collective data uses direct peers.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use cudarc::driver::sys;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::compatibility::{blocking_config, current_cuda_device};
use crate::{
    BackendKind, Comm, DeviceRuntime, NCCL_INVALID_ARGUMENT, NCCL_INVALID_USAGE, NCCL_SUCCESS,
    NCCL_SYSTEM_ERROR, NCCL_UNHANDLED_CUDA_ERROR, NcclResult, NcclUniqueId, PeerEndpoint,
    PeerListener, backend_from_env, create_runtime, master_addr, p2p_group, port_from_id,
    set_error,
};

const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_FRAME: usize = 4 << 20;
type Ticket = [u8; 16];
type Outcome<T> = Result<T, NcclResult>;

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Member {
    data: PeerEndpoint,
    control: SocketAddr,
}

struct LocalMember {
    data: PeerListener,
    control: TcpListener,
    device: usize,
    runtime: Box<dyn DeviceRuntime>,
}

pub(crate) struct Lifecycle {
    members: Vec<Member>,
    listener: TcpListener,
    change: Mutex<()>,
    pending_growth: Mutex<Option<PendingGrowth>>,
}

struct PendingGrowth {
    token: Growth,
    listener: TcpListener,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Growth {
    address: SocketAddr,
    old_width: usize,
    ticket: Ticket,
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
enum Operation {
    Init(Ticket, usize),
    Split(Ticket),
    Shrink(Ticket, Vec<usize>),
    Grow(Ticket, usize),
    Finalize(Ticket),
}

fn unexpected(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn pack<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    bincode::serialize(value).map_err(io::Error::other)
}

fn unpack<T: DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(MAX_FRAME as u64)
        .deserialize(bytes)
        .map_err(io::Error::other)
}

fn write_frame<T: Serialize>(stream: &mut TcpStream, value: &T) -> io::Result<()> {
    let data = pack(value)?;
    if data.len() > MAX_FRAME {
        return Err(unexpected("membership frame too large"));
    }
    stream.write_all(&(data.len() as u32).to_be_bytes())?;
    stream.write_all(&data)
}

fn read_frame<T: DeserializeOwned>(stream: &mut TcpStream) -> io::Result<T> {
    let mut length = [0; 4];
    stream.read_exact(&mut length)?;
    let length = u32::from_be_bytes(length) as usize;
    if length > MAX_FRAME {
        return Err(unexpected("membership frame too large"));
    }
    let mut data = vec![0; length];
    stream.read_exact(&mut data)?;
    unpack(&data)
}

fn connect(address: SocketAddr, deadline: Instant) -> io::Result<TcpStream> {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        match TcpStream::connect_timeout(&address, remaining.min(Duration::from_millis(250))) {
            Ok(stream) => return Ok(stream),
            Err(error)
                if !matches!(
                    error.kind(),
                    io::ErrorKind::TimedOut
                        | io::ErrorKind::ConnectionRefused
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::Interrupted
                ) =>
            {
                return Err(error);
            }
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

fn accept(listener: &TcpListener, deadline: Instant) -> io::Result<TcpStream> {
    while Instant::now() < deadline {
        match listener.accept() {
            Ok((stream, _)) => return Ok(stream),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error),
        }
    }
    Err(io::ErrorKind::TimedOut.into())
}

fn exchange<T, R>(
    listener: Option<&TcpListener>,
    address: SocketAddr,
    operation: Operation,
    expected: &[usize],
    rank: usize,
    local: T,
    decide: impl FnOnce(BTreeMap<usize, T>) -> io::Result<BTreeMap<usize, R>>,
) -> io::Result<R>
where
    T: Serialize + DeserializeOwned,
    R: Serialize + DeserializeOwned,
{
    let deadline = Instant::now() + TIMEOUT;
    let Some(listener) = listener else {
        let mut stream = connect(address, deadline)?;
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        write_frame(&mut stream, &(operation, rank, local))?;
        return read_frame(&mut stream);
    };
    listener.set_nonblocking(true)?;
    let mut requests = BTreeMap::from([(rank, local)]);
    let mut callers = Vec::with_capacity(expected.len().saturating_sub(1));
    while requests.len() < expected.len() {
        let mut stream = accept(listener, deadline)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        stream.set_read_timeout(Some(remaining.max(Duration::from_millis(1))))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        let Ok((tag, slot, request)) = read_frame::<(Operation, usize, T)>(&mut stream) else {
            continue;
        };
        if tag != operation
            || expected.binary_search(&slot).is_err()
            || requests.contains_key(&slot)
        {
            continue;
        }
        requests.insert(slot, request);
        callers.push((slot, stream));
    }
    let mut replies = decide(requests)?;
    for (slot, mut stream) in callers {
        write_frame(
            &mut stream,
            replies
                .get(&slot)
                .ok_or_else(|| unexpected("missing membership reply"))?,
        )?;
    }
    replies
        .remove(&rank)
        .ok_or_else(|| unexpected("missing local membership reply"))
}

impl LocalMember {
    fn bind(ip: IpAddr, device: usize) -> io::Result<Self> {
        let socket = SocketAddr::new(ip, 0);
        let runtime = create_runtime(BackendKind::Cuda, device).map_err(io::Error::other)?;
        Ok(Self {
            data: PeerListener::bind(socket, *plait_core::NodeId::random().as_bytes())?,
            control: TcpListener::bind(socket)?,
            device,
            runtime,
        })
    }

    fn member(&self) -> io::Result<Member> {
        Ok(Member {
            data: self.data.endpoint(),
            control: self.control.local_addr()?,
        })
    }

    fn connect(self, rank: usize, members: Vec<Member>) -> io::Result<Box<Comm>> {
        let world = members.len();
        let endpoints = members.iter().map(|m| m.data).collect();
        let group = self.data.connect(rank, endpoints, TIMEOUT)?;
        let mut comm = Box::new(Comm::with_peers(
            group,
            rank,
            world,
            self.device,
            self.runtime,
        ));
        comm.compatibility.lifecycle = Some(Lifecycle {
            members,
            listener: self.control,
            change: Mutex::new(()),
            pending_growth: Mutex::new(None),
        });
        Ok(comm)
    }
}

impl Lifecycle {
    fn ticket(&self) -> Ticket {
        self.members[0].data.ticket
    }

    fn exchange<T, R>(
        &self,
        operation: Operation,
        expected: &[usize],
        rank: usize,
        value: T,
        decide: impl FnOnce(BTreeMap<usize, T>) -> io::Result<BTreeMap<usize, R>>,
    ) -> io::Result<R>
    where
        T: Serialize + DeserializeOwned,
        R: Serialize + DeserializeOwned,
    {
        let coordinator = expected[0];
        exchange(
            (rank == coordinator).then_some(&self.listener),
            self.members[coordinator].control,
            operation,
            expected,
            rank,
            value,
            decide,
        )
    }
}

fn broadcast<T>(ranks: impl IntoIterator<Item = usize>, value: T) -> BTreeMap<usize, T>
where
    T: Clone,
{
    ranks
        .into_iter()
        .map(|rank| (rank, value.clone()))
        .collect()
}

fn route_ip(address: SocketAddr) -> io::Result<IpAddr> {
    let unspecified = if address.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    };
    let socket = UdpSocket::bind(unspecified)?;
    socket.connect(address)?;
    Ok(socket.local_addr()?.ip())
}

fn bootstrap(
    address: SocketAddr,
    ticket: Ticket,
    world: usize,
    rank: usize,
    device: usize,
    reserved: Option<TcpListener>,
) -> io::Result<Box<Comm>> {
    let ip = if rank == 0 {
        address.ip()
    } else {
        route_ip(address)?
    };
    let local = LocalMember::bind(ip, device)?;
    let listener = match (rank, reserved) {
        (0, Some(listener)) => Some(listener),
        (0, None) => Some(TcpListener::bind(address)?),
        _ => None,
    };
    let expected: Vec<_> = (0..world).collect();
    let members = exchange(
        listener.as_ref(),
        address,
        Operation::Init(ticket, world),
        &expected,
        rank,
        local.member()?,
        |requests| {
            let members: Vec<_> = requests.into_values().collect();
            Ok(broadcast(0..world, members))
        },
    )?;
    local.connect(rank, members)
}

fn finish(output: *mut *mut Comm, result: io::Result<Box<Comm>>) -> NcclResult {
    match result {
        Ok(comm) => {
            unsafe { output.write(Box::into_raw(comm)) };
            NCCL_SUCCESS
        }
        Err(error) => {
            set_error(format!("communicator lifecycle: {error}"));
            NCCL_SYSTEM_ERROR
        }
    }
}

fn prepare_output(output: *mut *mut Comm, config: *const c_void) -> Outcome<()> {
    if output.is_null() {
        return Err(NCCL_INVALID_ARGUMENT);
    }
    unsafe { output.write(ptr::null_mut()) };
    blocking_config(config)
}

fn current_device() -> Outcome<usize> {
    match backend_from_env() {
        Ok(BackendKind::Cuda) => current_cuda_device(),
        _ => Err(NCCL_INVALID_USAGE),
    }
}

fn initial_address(id: &NcclUniqueId) -> io::Result<SocketAddr> {
    (master_addr().as_str(), port_from_id(id))
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| unexpected("communicator bootstrap address did not resolve"))
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommInitRankScalable(
    output: *mut *mut Comm,
    world: i32,
    rank: i32,
    id_count: i32,
    ids: *const NcclUniqueId,
    config: *const c_void,
) -> NcclResult {
    if let Err(status) = prepare_output(output, config) {
        return status;
    }
    if rank < 0 || rank >= world || id_count <= 0 || id_count > world || ids.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    // Every caller receives the same ordered IDs. The first bootstraps the
    // membership, then all data links are established directly.
    let id = unsafe { ids.read_unaligned() };
    if &id.internal[..4] != b"PLNC" {
        return NCCL_INVALID_ARGUMENT;
    }
    let device = match current_device() {
        Ok(device) => device,
        Err(status) => return status,
    };
    let output = output.expose_provenance();
    let init = move || {
        let result = initial_address(&id).and_then(|address| {
            bootstrap(
                address,
                id.internal[10..26].try_into().unwrap(),
                world as usize,
                rank as usize,
                device,
                None,
            )
        });
        finish(ptr::with_exposed_provenance_mut(output), result)
    };
    if p2p_group::active() {
        p2p_group::defer(output, init)
    } else {
        init()
    }
}

fn lifecycle(comm: &Comm) -> Outcome<&Lifecycle> {
    if comm.compatibility.finalized.load(Ordering::Acquire) || p2p_group::active() {
        return Err(NCCL_INVALID_USAGE);
    }
    comm.compatibility
        .lifecycle
        .as_ref()
        .ok_or(NCCL_INVALID_USAGE)
}

#[derive(Serialize, Deserialize)]
struct SplitRequest {
    color: i32,
    key: i32,
    member: Member,
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommSplit(
    parent: *mut Comm,
    color: i32,
    key: i32,
    output: *mut *mut Comm,
    config: *const c_void,
) -> NcclResult {
    if let Err(status) = prepare_output(output, config) {
        return status;
    }
    if parent.is_null() || color < -1 {
        return NCCL_INVALID_ARGUMENT;
    }
    let parent = unsafe { &*parent };
    let state = match lifecycle(parent) {
        Ok(state) => state,
        Err(status) => return status,
    };
    let _change = state.change.lock().unwrap();
    let run = || -> io::Result<Option<Box<Comm>>> {
        let local = LocalMember::bind(state.members[parent.rank].data.address.ip(), parent.device)?;
        let expected: Vec<_> = (0..parent.world).collect();
        let reply = state.exchange(
            Operation::Split(state.ticket()),
            &expected,
            parent.rank,
            SplitRequest {
                color,
                key,
                member: local.member()?,
            },
            |requests| {
                let mut colors = BTreeMap::<i32, Vec<_>>::new();
                let mut replies = BTreeMap::new();
                for (rank, request) in requests {
                    if request.color == -1 {
                        replies.insert(rank, None);
                    } else {
                        colors.entry(request.color).or_default().push((
                            request.key,
                            rank,
                            request.member,
                        ));
                    }
                }
                for mut entries in colors.into_values() {
                    entries.sort_unstable_by_key(|&(key, rank, _)| (key, rank));
                    let members: Vec<_> = entries.iter().map(|&(_, _, member)| member).collect();
                    for (position, (_, rank, _)) in entries.into_iter().enumerate() {
                        replies.insert(rank, Some((position, members.clone())));
                    }
                }
                Ok(replies)
            },
        )?;
        reply
            .map(|(rank, members)| local.connect(rank, members))
            .transpose()
    };
    match run() {
        Ok(None) => NCCL_SUCCESS,
        Ok(Some(comm)) => finish(output, Ok(comm)),
        Err(error) => finish(output, Err(error)),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommShrink(
    parent: *mut Comm,
    excluded: *const i32,
    count: i32,
    output: *mut *mut Comm,
    config: *const c_void,
    flags: i32,
) -> NcclResult {
    if let Err(status) = prepare_output(output, config) {
        return status;
    }
    if parent.is_null()
        || count < 0
        || (count != 0 && excluded.is_null())
        || !matches!(flags, 0 | 1)
    {
        return NCCL_INVALID_ARGUMENT;
    }
    let parent = unsafe { &*parent };
    if count as usize >= parent.world {
        return NCCL_INVALID_ARGUMENT;
    }
    let excluded = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(excluded, count as usize) }
    };
    let removed: BTreeSet<_> = excluded.iter().map(|&rank| rank as usize).collect();
    if removed.len() != count as usize
        || removed
            .iter()
            .any(|&rank| rank >= parent.world || rank == parent.rank)
    {
        return NCCL_INVALID_ARGUMENT;
    }
    let state = match lifecycle(parent) {
        Ok(state) => state,
        Err(status) => return status,
    };
    let _change = state.change.lock().unwrap();
    if flags == 1 {
        parent.cancel_peers();
    } else if parent.peers_failed() == Some(true) {
        return crate::NCCL_REMOTE_ERROR;
    }
    let survivors: Vec<_> = (0..parent.world)
        .filter(|rank| !removed.contains(rank))
        .collect();
    let next_rank = survivors.binary_search(&parent.rank).unwrap();
    let result = (|| {
        let local = LocalMember::bind(state.members[parent.rank].data.address.ip(), parent.device)?;
        let members = state.exchange(
            Operation::Shrink(state.ticket(), survivors.clone()),
            &survivors,
            parent.rank,
            local.member()?,
            |requests| {
                Ok(broadcast(
                    survivors.iter().copied(),
                    requests.into_values().collect(),
                ))
            },
        )?;
        local.connect(next_rank, members)
    })();
    finish(output, result)
}

fn encode_growth(growth: Growth) -> io::Result<NcclUniqueId> {
    let payload = pack(&growth)?;
    let mut id = NcclUniqueId { internal: [0; 128] };
    if payload.len() > 122 {
        return Err(unexpected("grow ID too large"));
    }
    id.internal[..4].copy_from_slice(b"PLNG");
    id.internal[4..6].copy_from_slice(&(payload.len() as u16).to_be_bytes());
    id.internal[6..6 + payload.len()].copy_from_slice(&payload);
    Ok(id)
}

fn read_growth(id: *const NcclUniqueId) -> Outcome<Growth> {
    if id.is_null() {
        return Err(NCCL_INVALID_ARGUMENT);
    }
    let id = unsafe { &*id };
    let length = u16::from_be_bytes(id.internal[4..6].try_into().unwrap()) as usize;
    if &id.internal[..4] != b"PLNG" || length > 122 {
        return Err(NCCL_INVALID_ARGUMENT);
    }
    unpack(&id.internal[6..6 + length]).map_err(|_| NCCL_INVALID_ARGUMENT)
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommGetUniqueId(parent: *mut Comm, output: *mut NcclUniqueId) -> NcclResult {
    if parent.is_null() || output.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let parent = unsafe { &*parent };
    if parent.rank != 0 {
        return NCCL_INVALID_ARGUMENT;
    }
    let state = match lifecycle(parent) {
        Ok(state) => state,
        Err(status) => return status,
    };
    let _change = state.change.lock().unwrap();
    let mut pending = state.pending_growth.lock().unwrap();
    if pending.is_some() {
        return NCCL_INVALID_USAGE;
    }
    let (address, listener) = match TcpListener::bind((state.members[0].control.ip(), 0))
        .and_then(|listener| Ok((listener.local_addr()?, listener)))
    {
        Ok(reservation) => reservation,
        Err(error) => return set_error(format!("reserve grow bootstrap: {error}")),
    };
    let growth = Growth {
        address,
        old_width: parent.world,
        ticket: *plait_core::NodeId::random().as_bytes(),
    };
    match encode_growth(growth) {
        Ok(id) => {
            *pending = Some(PendingGrowth {
                token: growth,
                listener,
            });
            unsafe { output.write(id) };
            NCCL_SUCCESS
        }
        Err(error) => set_error(error.to_string()),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommGrow(
    parent: *mut Comm,
    world: i32,
    unique: *const NcclUniqueId,
    rank: i32,
    output: *mut *mut Comm,
    config: *const c_void,
) -> NcclResult {
    if let Err(status) = prepare_output(output, config) {
        return status;
    }
    if world <= 0 {
        return NCCL_INVALID_ARGUMENT;
    }
    let world = world as usize;
    if parent.is_null() {
        let growth = match read_growth(unique) {
            Ok(growth) => growth,
            Err(status) => return status,
        };
        if rank < 0 || (rank as usize) < growth.old_width || rank as usize >= world {
            return NCCL_INVALID_ARGUMENT;
        }
        let device = match current_device() {
            Ok(device) => device,
            Err(status) => return status,
        };
        return finish(
            output,
            bootstrap(
                growth.address,
                growth.ticket,
                world,
                rank as usize,
                device,
                None,
            ),
        );
    }
    let parent = unsafe { &*parent };
    if rank != -1 || world <= parent.world {
        return NCCL_INVALID_ARGUMENT;
    }
    let state = match lifecycle(parent) {
        Ok(state) => state,
        Err(status) => return status,
    };
    let _change = state.change.lock().unwrap();
    let (offered, reserved) = if parent.rank == 0 {
        let growth = match read_growth(unique) {
            Ok(growth) => growth,
            Err(status) => return status,
        };
        let pending = state.pending_growth.lock().unwrap();
        let Some(pending) = pending.as_ref().filter(|pending| pending.token == growth) else {
            return NCCL_INVALID_USAGE;
        };
        let listener = match pending.listener.try_clone() {
            Ok(listener) => listener,
            Err(error) => return set_error(format!("clone grow bootstrap: {error}")),
        };
        (Some(growth), Some(listener))
    } else {
        (None, None)
    };
    let expected: Vec<_> = (0..parent.world).collect();
    let result = state
        .exchange(
            Operation::Grow(state.ticket(), world),
            &expected,
            parent.rank,
            offered,
            |mut requests| {
                let growth = requests
                    .remove(&0)
                    .flatten()
                    .ok_or_else(|| unexpected("missing grow ID"))?;
                Ok(broadcast(expected.iter().copied(), growth))
            },
        )
        .and_then(|growth| {
            bootstrap(
                growth.address,
                growth.ticket,
                world,
                parent.rank,
                parent.device,
                reserved,
            )
        });
    if result.is_ok() && parent.rank == 0 {
        state.pending_growth.lock().unwrap().take();
    }
    finish(output, result)
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommFinalize(comm: *mut Comm) -> NcclResult {
    if comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    if p2p_group::active() {
        return NCCL_INVALID_USAGE;
    }
    let comm = unsafe { &*comm };
    let state = comm.compatibility.lifecycle.as_ref();
    let _change = state.map(|state| state.change.lock().unwrap());
    if comm.compatibility.finalized.load(Ordering::Acquire) {
        return NCCL_SUCCESS;
    }
    if let Some(context) = comm.runtime.cuda_context() {
        let mut previous = ptr::null_mut();
        if unsafe { sys::cuCtxGetCurrent(&mut previous) } != sys::CUresult::CUDA_SUCCESS
            || context.bind_to_thread().is_err()
        {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
        let synchronized = unsafe { sys::cuCtxSynchronize() };
        let restored = unsafe { sys::cuCtxSetCurrent(previous) };
        if synchronized != sys::CUresult::CUDA_SUCCESS || restored != sys::CUresult::CUDA_SUCCESS {
            return NCCL_UNHANDLED_CUDA_ERROR;
        }
    } else if let Err(error) = comm.runtime.synchronize_stream(0) {
        return comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR);
    }
    #[cfg(target_os = "linux")]
    if let crate::Transport::Peers(group) = &comm.transport
        && let Err(error) = group.retire_ascend_lane()
    {
        return set_error(format!("communicator finalize: {error}"));
    }
    if let Some(state) = state {
        let expected: Vec<_> = (0..comm.world).collect();
        if let Err(error) = state.exchange(
            Operation::Finalize(state.ticket()),
            &expected,
            comm.rank,
            (),
            |requests| Ok(requests),
        ) {
            set_error(format!("communicator finalize: {error}"));
            return NCCL_SYSTEM_ERROR;
        }
    }
    comm.compatibility.finalized.store(true, Ordering::Release);
    NCCL_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrink_exchanges_membership_without_the_original_coordinator() {
        let listeners: Vec<_> = (0..3)
            .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let members: Vec<_> = listeners
            .iter()
            .map(|listener| {
                let address = listener.local_addr().unwrap();
                Member {
                    data: PeerEndpoint {
                        address,
                        ticket: [41; 16],
                    },
                    control: address,
                }
            })
            .collect();
        let mut listeners = listeners.into_iter();
        drop(listeners.next().unwrap());
        thread::scope(|scope| {
            let workers: Vec<_> = listeners
                .enumerate()
                .map(|(index, listener)| {
                    let members = members.clone();
                    scope.spawn(move || {
                        let state = Lifecycle {
                            members,
                            listener,
                            change: Mutex::new(()),
                            pending_growth: Mutex::new(None),
                        };
                        let survivors = vec![1, 2];
                        state
                            .exchange(
                                Operation::Shrink(state.ticket(), survivors.clone()),
                                &survivors,
                                index + 1,
                                index + 10,
                                |requests| {
                                    Ok(broadcast(
                                        survivors.iter().copied(),
                                        requests.into_values().collect::<Vec<_>>(),
                                    ))
                                },
                            )
                            .unwrap()
                    })
                })
                .collect();
            for worker in workers {
                assert_eq!(worker.join().unwrap(), [10, 11]);
            }
        });
    }
}
