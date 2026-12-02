use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;

use crate::{
    Comm, DataType, NCCL_INTERNAL_ERROR, NCCL_INVALID_ARGUMENT, NCCL_INVALID_USAGE, NCCL_SUCCESS,
    NCCL_UNHANDLED_CUDA_ERROR, NcclResult, Transport, check_comm_live, set_error,
    synchronize_stream,
};

#[derive(Clone, Copy)]
enum Buffer {
    Send(*const c_void),
    Receive(*mut c_void),
}

impl Buffer {
    fn is_null(self) -> bool {
        match self {
            Self::Send(buffer) => buffer.is_null(),
            Self::Receive(buffer) => buffer.is_null(),
        }
    }
}

struct Call {
    comm: *const Comm,
    peer: usize,
    dtype: DataType,
    bytes: usize,
    stream: *mut c_void,
    buffer: Buffer,
    scope: usize,
}

#[derive(Default)]
struct Group {
    scopes: Vec<usize>,
    next_scope: usize,
    calls: Vec<Call>,
    deferred: Vec<Deferred>,
    error: Option<NcclResult>,
}

type Deferred = (usize, Box<dyn FnOnce() -> NcclResult + Send>);

thread_local! {
    static GROUP: RefCell<Group> = RefCell::new(Group::default());
}

pub(crate) fn start() -> NcclResult {
    GROUP.with(|group| {
        let mut group = group.borrow_mut();
        let scope = group.next_scope;
        group.scopes.push(scope);
        group.next_scope += 1;
    });
    NCCL_SUCCESS
}

pub(crate) fn active() -> bool {
    GROUP.with(|group| !group.borrow().scopes.is_empty())
}

pub(crate) fn forget(comm: *const Comm) {
    GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if group.calls.iter().any(|call| call.comm == comm)
            || group.deferred.iter().any(|(key, _)| *key == comm.addr())
        {
            group.calls.clear();
            group.deferred.clear();
            group.error = Some(NCCL_INVALID_USAGE);
        }
    });
}

pub(crate) fn end() -> NcclResult {
    let batch = GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if group.scopes.pop().is_none() {
            return Err(NCCL_INVALID_USAGE);
        }
        if !group.scopes.is_empty() {
            return Ok(None);
        }
        let batch = std::mem::take(&mut *group);
        batch.error.map_or(Ok(Some(batch)), Err)
    });
    match batch {
        Err(status) => status,
        Ok(None) => NCCL_SUCCESS,
        Ok(Some(batch)) if batch.deferred.is_empty() => execute_grouped_calls(batch.calls),
        Ok(Some(batch)) => execute_deferred(batch.deferred),
    }
}

pub(crate) fn defer(key: usize, call: impl FnOnce() -> NcclResult + Send + 'static) -> NcclResult {
    GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if group.scopes.is_empty() {
            return NCCL_INVALID_USAGE;
        }
        if !group.calls.is_empty() {
            group.error = Some(NCCL_INVALID_USAGE);
        }
        if let Some(status) = group.error {
            return status;
        }
        group.deferred.push((key, Box::new(call)));
        NCCL_SUCCESS
    })
}

pub(crate) fn defer_collective(
    comm: *mut Comm,
    send: *const c_void,
    recv: *mut c_void,
    stream: *mut c_void,
    call: impl FnOnce(*mut Comm, *const c_void, *mut c_void, *mut c_void) -> NcclResult + Send + 'static,
) -> NcclResult {
    // The C caller keeps these objects live through the outermost GroupEnd.
    let (comm, send, recv, stream) = (
        comm.expose_provenance(),
        send.expose_provenance(),
        recv.expose_provenance(),
        stream.expose_provenance(),
    );
    defer(comm, move || {
        call(
            std::ptr::with_exposed_provenance_mut(comm),
            std::ptr::with_exposed_provenance(send),
            std::ptr::with_exposed_provenance_mut(recv),
            std::ptr::with_exposed_provenance_mut(stream),
        )
    })
}

fn execute_deferred(calls: Vec<Deferred>) -> NcclResult {
    let mut lanes = BTreeMap::<_, Vec<_>>::new();
    for (key, call) in calls {
        lanes.entry(key).or_default().push(call);
    }
    if lanes.len() == 1 {
        return execute_lane(lanes.into_values().next().unwrap());
    }
    std::thread::scope(|scope| {
        let workers: Vec<_> = lanes
            .into_values()
            .map(|calls| {
                scope.spawn(move || {
                    let status = execute_lane(calls);
                    let error = (status != NCCL_SUCCESS)
                        .then(|| crate::LAST_ERROR.with(|error| error.borrow().clone()));
                    (status, error)
                })
            })
            .collect();
        let mut status = NCCL_SUCCESS;
        for worker in workers {
            let (result, error) = worker
                .join()
                .unwrap_or((NCCL_INTERNAL_ERROR, Default::default()));
            if status == NCCL_SUCCESS && result != NCCL_SUCCESS {
                status = result;
                crate::LAST_ERROR.with(|slot| *slot.borrow_mut() = error.unwrap_or_default());
            }
        }
        status
    })
}

fn execute_lane(calls: Vec<Box<dyn FnOnce() -> NcclResult + Send>>) -> NcclResult {
    for call in calls {
        let status = call();
        if status != NCCL_SUCCESS {
            return status;
        }
    }
    NCCL_SUCCESS
}

fn invalid_argument() -> NcclResult {
    GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if !group.scopes.is_empty() {
            group.error = Some(NCCL_INVALID_ARGUMENT);
        }
    });
    NCCL_INVALID_ARGUMENT
}

fn submit(mut calls: Vec<Call>) -> NcclResult {
    let accepted = GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if !group.deferred.is_empty() {
            group.error = Some(NCCL_INVALID_USAGE);
        }
        if let Some(status) = group.error {
            return Err(status);
        }
        if let Some(&scope) = group.scopes.last() {
            for call in &mut calls {
                call.scope = scope;
            }
            group.calls.append(&mut calls);
        }
        Ok(())
    });
    accepted.map_or_else(|status| status, |()| execute(calls))
}

fn reads_previous_receive(calls: &[Call]) -> bool {
    let Some(first) = calls.first() else {
        return false;
    };
    if calls.iter().all(|call| call.scope == first.scope) {
        return false;
    }
    let mut receives = BTreeMap::<_, Vec<_>>::new();
    for call in calls {
        let prior = receives
            .entry((call.comm.addr(), call.stream.addr()))
            .or_default();
        match call.buffer {
            Buffer::Receive(target) => {
                prior.push((
                    call.scope,
                    target.addr()..target.addr().saturating_add(call.bytes),
                ));
            }
            Buffer::Send(source) => {
                let start = source.addr();
                let end = start.saturating_add(call.bytes);
                if prior.iter().any(|(scope, target)| {
                    *scope != call.scope && start < target.end && target.start < end
                }) {
                    return true;
                }
            }
        }
    }
    false
}

fn execute_grouped_calls(calls: Vec<Call>) -> NcclResult {
    if !reads_previous_receive(&calls) {
        return execute(calls);
    }
    // Nested exchange rounds can consume earlier receives on the same stream.
    // Every round publishes before any later round stages its sends.
    let mut lanes = BTreeMap::<_, (usize, usize)>::new();
    let mut rounds: Vec<Vec<Call>> = Vec::new();
    for call in calls {
        let (scope, round) = lanes.entry(call.comm.addr()).or_insert((call.scope, 0));
        if *scope != call.scope {
            *scope = call.scope;
            *round += 1;
        }
        if *round == rounds.len() {
            rounds.push(Vec::new());
        }
        rounds[*round].push(call);
    }
    for round in rounds {
        let status = execute(round);
        if status != NCCL_SUCCESS {
            return status;
        }
    }
    NCCL_SUCCESS
}

fn point_to_point(
    buffer: Buffer,
    count: usize,
    datatype: i32,
    peer: i32,
    comm: *const Comm,
    stream: *mut c_void,
) -> NcclResult {
    if buffer.is_null() || comm.is_null() {
        return invalid_argument();
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return invalid_argument();
    };
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return invalid_argument();
    };
    let world = unsafe { &*comm }.world;
    if peer < 0 || peer as usize >= world {
        return invalid_argument();
    }
    submit(vec![Call {
        comm,
        peer: peer as usize,
        dtype,
        bytes,
        stream,
        buffer,
        scope: 0,
    }])
}

pub(crate) fn send(
    buffer: *const c_void,
    count: usize,
    datatype: i32,
    peer: i32,
    comm: *const Comm,
    stream: *mut c_void,
) -> NcclResult {
    point_to_point(Buffer::Send(buffer), count, datatype, peer, comm, stream)
}

pub(crate) fn recv(
    buffer: *mut c_void,
    count: usize,
    datatype: i32,
    peer: i32,
    comm: *const Comm,
    stream: *mut c_void,
) -> NcclResult {
    point_to_point(Buffer::Receive(buffer), count, datatype, peer, comm, stream)
}

pub(crate) fn all_to_all(
    send: *const c_void,
    recv: *mut c_void,
    count: usize,
    datatype: i32,
    comm: *const Comm,
    stream: *mut c_void,
) -> NcclResult {
    if send.is_null() || recv.is_null() || comm.is_null() {
        return invalid_argument();
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return invalid_argument();
    };
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return invalid_argument();
    };
    let world = unsafe { &*comm }.world;
    if bytes.checked_mul(world).is_none() {
        return invalid_argument();
    }
    // Every send is staged before any receive is published, including aliases.
    let mut calls = Vec::new();
    if bytes > 0 {
        for peer in 0..world {
            let offset = peer * bytes;
            for buffer in [
                Buffer::Send(send.cast::<u8>().wrapping_add(offset).cast()),
                Buffer::Receive(recv.cast::<u8>().wrapping_add(offset).cast()),
            ] {
                calls.push(Call {
                    comm,
                    peer,
                    dtype,
                    bytes,
                    stream,
                    buffer,
                    scope: 0,
                });
            }
        }
    }
    submit(calls)
}

#[derive(Clone, Copy)]
pub(crate) enum RootedExchange {
    Gather,
    Scatter,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rooted_exchange(
    exchange: RootedExchange,
    send: *const c_void,
    recv: *mut c_void,
    count: usize,
    datatype: i32,
    root: i32,
    comm: *const Comm,
    stream: *mut c_void,
) -> NcclResult {
    if comm.is_null() || root < 0 {
        return invalid_argument();
    }
    let Some(dtype) = DataType::from_raw(datatype) else {
        return invalid_argument();
    };
    let Some(bytes) = count.checked_mul(dtype.bytes()) else {
        return invalid_argument();
    };
    let root = root as usize;
    let state = unsafe { &*comm };
    if root >= state.world || bytes.checked_mul(state.world).is_none() {
        return invalid_argument();
    }
    if bytes == 0 {
        return submit(Vec::new());
    }
    let is_root = state.rank == root;
    let mut calls = Vec::new();
    let mut add = |peer, buffer| {
        calls.push(Call {
            comm,
            peer,
            dtype,
            bytes,
            stream,
            buffer,
            scope: 0,
        });
    };
    match exchange {
        RootedExchange::Gather => {
            if send.is_null() || (is_root && recv.is_null()) {
                return invalid_argument();
            }
            add(root, Buffer::Send(send));
            if is_root {
                for peer in 0..state.world {
                    add(peer, Buffer::Receive(recv.wrapping_byte_add(peer * bytes)));
                }
            }
        }
        RootedExchange::Scatter => {
            if recv.is_null() || (is_root && send.is_null()) {
                return invalid_argument();
            }
            if is_root {
                for peer in 0..state.world {
                    add(peer, Buffer::Send(send.wrapping_byte_add(peer * bytes)));
                }
            }
            add(root, Buffer::Receive(recv));
        }
    }
    submit(calls)
}

struct SendData {
    dtype: DataType,
    payload: Vec<u8>,
}

struct ReceiveData {
    dtype: DataType,
    bytes: usize,
    target: u64,
    payload: Vec<u8>,
}

#[derive(Default)]
struct Channel {
    sends: Vec<SendData>,
    receives: Vec<ReceiveData>,
}

struct Batch<'a> {
    comm: &'a Comm,
    channels: BTreeMap<usize, Channel>,
}

// All caller-owned pointers must remain valid for the returned batches.
unsafe fn prepare<'a>(calls: Vec<Call>) -> Result<Vec<Batch<'a>>, NcclResult> {
    let mut batches: Vec<Batch<'_>> = Vec::new();
    for call in calls {
        // The C caller keeps each communicator and buffer valid through GroupEnd.
        let comm = unsafe { &*call.comm };
        let index = batches
            .iter()
            .position(|batch| std::ptr::eq(batch.comm, comm))
            .unwrap_or_else(|| {
                batches.push(Batch {
                    comm,
                    channels: BTreeMap::new(),
                });
                batches.len() - 1
            });
        let channel = batches[index].channels.entry(call.peer).or_default();
        synchronize_stream(comm, call.stream)?;
        match call.buffer {
            Buffer::Send(buffer) => {
                let mut payload = vec![0; call.bytes];
                comm.runtime
                    .copy_device_to_host(buffer as u64, &mut payload)
                    .map_err(|error| comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR))?;
                channel.sends.push(SendData {
                    dtype: call.dtype,
                    payload,
                });
            }
            Buffer::Receive(buffer) => channel.receives.push(ReceiveData {
                dtype: call.dtype,
                bytes: call.bytes,
                target: buffer as u64,
                payload: Vec::new(),
            }),
        }
    }
    for batch in &batches {
        if let Some(local) = batch.channels.get(&batch.comm.rank) {
            if local.sends.len() != local.receives.len()
                || local.sends.iter().zip(&local.receives).any(|(send, recv)| {
                    send.dtype != recv.dtype || send.payload.len() != recv.bytes
                })
            {
                return Err(NCCL_INVALID_ARGUMENT);
            }
        }
    }
    Ok(batches)
}

fn transfer(
    transport: &Transport,
    rank: usize,
    channels: &mut BTreeMap<usize, Channel>,
) -> Result<(), String> {
    // Both endpoints visit the same total order on unordered rank pairs.
    // Within each pair, opposite endpoints start in opposite directions.
    for (&peer, channel) in channels {
        if rank == peer {
            for (sent, received) in channel.sends.drain(..).zip(&mut channel.receives) {
                received.payload = sent.payload;
            }
            continue;
        }
        let mut sends = channel.sends.drain(..);
        let mut receives = channel.receives.iter_mut();
        let exchanges = sends.len().max(receives.len());
        let mut send = || {
            if let Some(data) = sends.next() {
                match transport {
                    Transport::Star { p2p, .. } => p2p
                        .lock()
                        .unwrap()
                        .send(peer as u32, &data.payload)
                        .map_err(|error| error.to_string())?,
                    Transport::Peers(group) => group
                        .send(peer, data.dtype, data.payload)
                        .map_err(|error| error.to_string())?,
                }
            }
            Ok::<_, String>(())
        };
        let mut recv = || {
            if let Some(data) = receives.next() {
                data.payload = match transport {
                    Transport::Star { p2p, .. } => p2p
                        .lock()
                        .unwrap()
                        .recv(peer as u32, data.bytes)
                        .map_err(|error| error.to_string())?,
                    Transport::Peers(group) => group
                        .recv(peer, data.dtype, data.bytes)
                        .map_err(|error| error.to_string())?,
                };
            }
            Ok::<_, String>(())
        };
        for _ in 0..exchanges {
            if rank < peer {
                send()?;
                recv()?;
            } else {
                recv()?;
                send()?;
            }
        }
    }
    Ok(())
}

fn execute(calls: Vec<Call>) -> NcclResult {
    if calls.is_empty() {
        return NCCL_SUCCESS;
    }
    let mut batches = match unsafe { prepare(calls) } {
        Ok(batches) => batches,
        Err(status) => return status,
    };
    let io_result = if let [batch] = batches.as_mut_slice() {
        transfer(&batch.comm.transport, batch.comm.rank, &mut batch.channels)
    } else {
        // Local ranks can share a calling thread. Only host transport work
        // crosses threads; device accesses stay in the calling context.
        std::thread::scope(|scope| {
            let tasks: Vec<_> = batches
                .iter_mut()
                .map(|batch| {
                    let Batch { comm, channels } = batch;
                    let (transport, rank) = (&comm.transport, comm.rank);
                    scope.spawn(move || transfer(transport, rank, channels))
                })
                .collect();
            tasks.into_iter().try_for_each(|task| task.join().unwrap())
        })
    };
    if let Err(error) = io_result {
        return set_error(format!("p2p exchange: {error}"));
    }
    for batch in batches {
        for channel in batch.channels.into_values() {
            for data in channel.receives {
                // A result may have been staged before a peer was withdrawn.
                if let Err(error) = check_comm_live(batch.comm) {
                    return error;
                }
                if let Err(error) = batch
                    .comm
                    .runtime
                    .copy_host_to_device(data.target, &data.payload)
                {
                    return batch.comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR);
                }
            }
        }
    }
    NCCL_SUCCESS
}
