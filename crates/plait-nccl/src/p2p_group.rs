use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;

use crate::{
    Comm, DataType, NCCL_INVALID_ARGUMENT, NCCL_INVALID_USAGE, NCCL_SUCCESS,
    NCCL_UNHANDLED_CUDA_ERROR, NcclResult, Transport, set_error, synchronize_stream,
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
}

#[derive(Default)]
struct Group {
    depth: usize,
    calls: Vec<Call>,
    error: Option<NcclResult>,
    immediate: bool,
}

thread_local! {
    static GROUP: RefCell<Group> = RefCell::new(Group::default());
}

pub(crate) fn start() -> NcclResult {
    GROUP.with(|group| {
        group.borrow_mut().depth += 1;
    });
    NCCL_SUCCESS
}

pub(crate) fn active() -> bool {
    GROUP.with(|group| group.borrow().depth > 0)
}

pub(crate) fn before_immediate() -> Result<(), NcclResult> {
    GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if let Some(status) = group.error {
            return Err(status);
        }
        if !group.calls.is_empty() {
            group.error = Some(NCCL_INVALID_USAGE);
            return Err(NCCL_INVALID_USAGE);
        }
        if group.depth > 0 {
            group.immediate = true;
        }
        Ok(())
    })
}

pub(crate) fn forget(comm: *const Comm) {
    GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if group.calls.iter().any(|call| call.comm == comm) {
            group.calls.clear();
            group.error = Some(NCCL_INVALID_USAGE);
        }
    });
}

pub(crate) fn end() -> NcclResult {
    let batch = GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if group.depth == 0 {
            return Err(NCCL_INVALID_USAGE);
        }
        group.depth -= 1;
        if group.depth > 0 {
            return Ok(Vec::new());
        }
        let batch = std::mem::take(&mut *group);
        batch.error.map_or(Ok(batch.calls), Err)
    });
    batch.map_or_else(|status| status, execute)
}

fn invalid_argument() -> NcclResult {
    GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if group.depth > 0 {
            group.error = Some(NCCL_INVALID_ARGUMENT);
        }
    });
    NCCL_INVALID_ARGUMENT
}

fn submit(mut calls: Vec<Call>) -> NcclResult {
    let accepted = GROUP.with(|group| {
        let mut group = group.borrow_mut();
        if group.immediate {
            group.error = Some(NCCL_INVALID_USAGE);
        }
        if let Some(status) = group.error {
            return Err(status);
        }
        if group.depth > 0 {
            group.calls.append(&mut calls);
        }
        Ok(())
    });
    accepted.map_or_else(|status| status, |()| execute(calls))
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
    if send.is_null() || recv.is_null() || comm.is_null() || send == recv.cast_const() {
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
                });
            }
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
                        .send_grouped(peer, data.dtype, data.payload)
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
