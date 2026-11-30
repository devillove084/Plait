//! Host-side compatibility entry points used by programs built with NCCL headers.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, sys};
use half::{bf16, f16};

use crate::{
    BackendKind, Collective, Comm, DataType, NCCL_INTERNAL_ERROR, NCCL_INVALID_ARGUMENT,
    NCCL_INVALID_USAGE, NCCL_SUCCESS, NCCL_SYSTEM_ERROR, NCCL_UNHANDLED_CUDA_ERROR, NcclResult,
    NcclUniqueId, ReduceOp, Transport, all_reduce_host, backend_from_env, f32_to_fp8_e4m3,
    f32_to_fp8_e5m2, fp8_e4m3_to_f32, fp8_e5m2_to_f32, initialize_comm, p2p_group, profile::Timer,
    set_error, synchronize_stream,
};

#[derive(Default)]
pub(crate) struct State {
    registrations: Mutex<HashMap<usize, (usize, usize)>>,
    operators: Mutex<HashMap<i32, PreMulSum>>,
    pub(crate) lifecycle: Option<crate::communicator::Lifecycle>,
    pub(crate) finalized: AtomicBool,
}

#[derive(Clone, Copy)]
enum Scalar {
    Host([u8; 8]),
    Device(u64),
}

#[derive(Clone, Copy)]
struct PreMulSum {
    datatype: DataType,
    scalar: Scalar,
}

#[repr(C)]
struct ConfigHeader {
    size: usize,
    magic: u32,
    version: u32,
}

pub(crate) fn blocking_config(config: *const c_void) -> Result<(), NcclResult> {
    if config.is_null() {
        return Ok(());
    }
    let size = unsafe { config.cast::<usize>().read_unaligned() };
    if size < std::mem::size_of::<ConfigHeader>() + std::mem::size_of::<i32>() {
        return Err(NCCL_INVALID_ARGUMENT);
    }
    let header = unsafe { config.cast::<ConfigHeader>().read_unaligned() };
    if header.magic != 0xcafe_beef {
        return Err(NCCL_INVALID_ARGUMENT);
    }
    let blocking = unsafe {
        config
            .byte_add(std::mem::size_of::<ConfigHeader>())
            .cast::<i32>()
            .read_unaligned()
    };
    match blocking {
        i32::MIN | 1 => Ok(()),
        0 => Err(NCCL_INVALID_USAGE),
        _ => Err(NCCL_INVALID_ARGUMENT),
    }
}

fn cuda_ok(status: sys::CUresult) -> Result<(), NcclResult> {
    if status == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(NCCL_UNHANDLED_CUDA_ERROR)
    }
}

pub(crate) fn current_cuda_device() -> Result<usize, NcclResult> {
    cuda_ok(unsafe { sys::cuInit(0) })?;
    let mut device = 0;
    match unsafe { sys::cuCtxGetDevice(&mut device) } {
        sys::CUresult::CUDA_SUCCESS => usize::try_from(device).map_err(|_| NCCL_INTERNAL_ERROR),
        sys::CUresult::CUDA_ERROR_INVALID_CONTEXT => Ok(0),
        _ => Err(NCCL_UNHANDLED_CUDA_ERROR),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommInitRankConfig(
    comm: *mut *mut Comm,
    nranks: i32,
    id: NcclUniqueId,
    rank: i32,
    config: *const c_void,
) -> NcclResult {
    if let Err(error) = blocking_config(config) {
        return error;
    }
    if comm.is_null() || nranks <= 0 || rank < 0 || rank >= nranks {
        return NCCL_INVALID_ARGUMENT;
    }
    let device = match backend_from_env() {
        Ok(BackendKind::Cuda) => match current_cuda_device() {
            Ok(device) => Some(device),
            Err(error) => return error,
        },
        Ok(_) => None,
        Err(_) => return NCCL_INVALID_USAGE,
    };
    initialize_comm(comm, nranks, id, rank, device)
}

fn allocations() -> &'static Mutex<HashMap<u64, Arc<CudaContext>>> {
    static ALLOCATIONS: OnceLock<Mutex<HashMap<u64, Arc<CudaContext>>>> = OnceLock::new();
    ALLOCATIONS.get_or_init(Mutex::default)
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclMemAlloc(buffer: *mut *mut c_void, size: usize) -> NcclResult {
    if buffer.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    unsafe { buffer.write(ptr::null_mut()) };
    if size == 0 {
        return NCCL_SUCCESS;
    }
    if backend_from_env() != Ok(BackendKind::Cuda) {
        return NCCL_INVALID_USAGE;
    }
    let device = match current_cuda_device() {
        Ok(device) => device,
        Err(error) => return error,
    };
    let Ok(context) = CudaContext::new(device) else {
        return NCCL_UNHANDLED_CUDA_ERROR;
    };
    let mut address = 0;
    if context.bind_to_thread().is_err()
        || cuda_ok(unsafe { sys::cuMemAlloc_v2(&mut address, size) }).is_err()
    {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    allocations().lock().unwrap().insert(address, context);
    unsafe { buffer.write(ptr::without_provenance_mut(address as usize)) };
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclMemFree(buffer: *mut c_void) -> NcclResult {
    if buffer.is_null() {
        return NCCL_SUCCESS;
    }
    let address = buffer.addr() as u64;
    let mut owned = allocations().lock().unwrap();
    let Some(context) = owned.get(&address) else {
        return NCCL_INVALID_ARGUMENT;
    };
    let mut caller_context = ptr::null_mut();
    if cuda_ok(unsafe { sys::cuCtxGetCurrent(&mut caller_context) }).is_err()
        || context.bind_to_thread().is_err()
    {
        return NCCL_UNHANDLED_CUDA_ERROR;
    }
    let freed = cuda_ok(unsafe { sys::cuMemFree_v2(address) });
    if freed.is_ok() {
        // Dropping the last CudaContext owner can bind its context again.
        owned.remove(&address);
    }
    let restored = cuda_ok(unsafe { sys::cuCtxSetCurrent(caller_context) });
    freed.and(restored).err().unwrap_or(NCCL_SUCCESS)
}

/// Register a region for this communicator. The host-staged transport uses
/// synchronous device copies and does not require a device data-plane window.
#[unsafe(no_mangle)]
pub extern "C" fn ncclCommRegister(
    comm: *mut Comm,
    buffer: *mut c_void,
    size: usize,
    handle: *mut *mut c_void,
) -> NcclResult {
    if comm.is_null()
        || buffer.is_null()
        || handle.is_null()
        || size == 0
        || buffer.addr().checked_add(size).is_none()
    {
        return NCCL_INVALID_ARGUMENT;
    }
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(1);
    let Ok(id) =
        NEXT_HANDLE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
    else {
        return NCCL_INTERNAL_ERROR;
    };
    let comm = unsafe { &*comm };
    comm.compatibility
        .registrations
        .lock()
        .unwrap()
        .insert(id, (buffer.addr(), size));
    unsafe { handle.write(ptr::without_provenance_mut(id)) };
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclCommDeregister(comm: *mut Comm, handle: *mut c_void) -> NcclResult {
    if comm.is_null() || handle.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let comm = unsafe { &*comm };
    let registered = comm
        .compatibility
        .registrations
        .lock()
        .unwrap()
        .remove(&handle.addr());
    if registered.is_some() {
        NCCL_SUCCESS
    } else {
        NCCL_INVALID_ARGUMENT
    }
}

#[repr(C)]
pub struct NcclTeam {
    ranks: i32,
    rank: i32,
    stride: i32,
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclTeamLsa(comm: *const Comm) -> NcclTeam {
    // Host-staged peers cannot dereference one another's device allocations.
    NcclTeam {
        ranks: i32::from(!comm.is_null()),
        rank: 0,
        stride: i32::from(!comm.is_null()),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclRedOpCreatePreMulSum(
    op: *mut i32,
    scalar: *const c_void,
    datatype: i32,
    residence: i32,
    comm: *mut Comm,
) -> NcclResult {
    let Some(datatype) = DataType::from_raw(datatype) else {
        return NCCL_INVALID_ARGUMENT;
    };
    if scalar.is_null() || op.is_null() || comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let scalar = match residence {
        0 => Scalar::Device(scalar.addr() as u64),
        1 => {
            let mut value = [0; 8];
            unsafe {
                ptr::copy_nonoverlapping(scalar.cast::<u8>(), value.as_mut_ptr(), datatype.bytes());
            }
            Scalar::Host(value)
        }
        _ => return NCCL_INVALID_ARGUMENT,
    };
    static NEXT_OP: AtomicI32 = AtomicI32::new(5);
    let Ok(id) = NEXT_OP.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
    else {
        return NCCL_INTERNAL_ERROR;
    };
    let comm = unsafe { &*comm };
    comm.compatibility
        .operators
        .lock()
        .unwrap()
        .insert(id, PreMulSum { datatype, scalar });
    unsafe { op.write(id) };
    NCCL_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn ncclRedOpDestroy(op: i32, comm: *mut Comm) -> NcclResult {
    if comm.is_null() {
        return NCCL_INVALID_ARGUMENT;
    }
    let comm = unsafe { &*comm };
    let operator = comm.compatibility.operators.lock().unwrap().remove(&op);
    if operator.is_some() {
        NCCL_SUCCESS
    } else {
        NCCL_INVALID_ARGUMENT
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Reduction {
    All,
    Scatter,
    Root(usize),
}

/// Apply the local pre-operation in the declared element type, then use sum.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pre_mul_sum(
    comm: &Comm,
    op: i32,
    datatype: DataType,
    count: usize,
    send: *const c_void,
    recv: *mut c_void,
    stream: *mut c_void,
    reduction: Reduction,
) -> NcclResult {
    let Some(operator) = comm
        .compatibility
        .operators
        .lock()
        .unwrap()
        .get(&op)
        .copied()
        .filter(|value| value.datatype == datatype)
    else {
        return NCCL_INVALID_ARGUMENT;
    };
    if p2p_group::active() {
        // The caller can destroy the operator after enqueueing this call.
        return p2p_group::defer_collective(
            ptr::from_ref(comm).cast_mut(),
            send,
            recv,
            stream,
            move |comm, send, recv, stream| {
                try_pre_mul_sum(
                    unsafe { &*comm },
                    operator,
                    count,
                    send,
                    recv,
                    stream,
                    reduction,
                )
                .err()
                .unwrap_or(NCCL_SUCCESS)
            },
        );
    }
    try_pre_mul_sum(comm, operator, count, send, recv, stream, reduction)
        .err()
        .unwrap_or(NCCL_SUCCESS)
}

#[allow(clippy::too_many_arguments)]
fn try_pre_mul_sum(
    comm: &Comm,
    operator: PreMulSum,
    count: usize,
    send: *const c_void,
    recv: *mut c_void,
    stream: *mut c_void,
    reduction: Reduction,
) -> Result<(), NcclResult> {
    let datatype = operator.datatype;
    let elements = if matches!(reduction, Reduction::Scatter) {
        count.checked_mul(comm.world).ok_or(NCCL_INVALID_ARGUMENT)?
    } else {
        count
    };
    let bytes = elements
        .checked_mul(datatype.bytes())
        .ok_or(NCCL_INVALID_ARGUMENT)?;
    synchronize_stream(comm, stream)?;
    let scalar = match operator.scalar {
        Scalar::Host(value) => value,
        Scalar::Device(address) => {
            let mut value = [0; 8];
            comm.runtime
                .copy_device_to_host(address, &mut value[..datatype.bytes()])
                .map_err(|error| comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR))?;
            value
        }
    };
    let mut input = Vec::new();
    input
        .try_reserve_exact(bytes)
        .map_err(|_| NCCL_SYSTEM_ERROR)?;
    input.resize(bytes, 0);
    if bytes != 0 {
        comm.runtime
            .copy_device_to_host(send.addr() as u64, &mut input)
            .map_err(|error| comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR))?;
    }
    scale_input(datatype, &mut input, scalar);
    let collective = match reduction {
        Reduction::All => Collective::AllReduce(datatype, ReduceOp::Sum),
        Reduction::Scatter => Collective::ReduceScatter(datatype, ReduceOp::Sum),
        Reduction::Root(rank) => Collective::Reduce(datatype, ReduceOp::Sum, rank),
    };
    let output = match &comm.transport {
        Transport::Peers(group) => group
            .execute_timed(
                collective,
                &input,
                &mut Timer::new(false),
                &mut Timer::new(false),
            )
            .map_err(|error| set_error(error.to_string()))?,
        Transport::Star { .. } => all_reduce_host(comm, &input, datatype, ReduceOp::Sum)?,
    };
    if let Reduction::Root(rank) = reduction
        && rank != comm.rank
    {
        return Ok(());
    }
    let output = if matches!(reduction, Reduction::Scatter)
        && matches!(comm.transport, Transport::Star { .. })
    {
        let width = count * datatype.bytes();
        let offset = comm.rank * width;
        &output[offset..offset + width]
    } else {
        &output
    };
    if output.is_empty() {
        return Ok(());
    }
    if let Transport::Peers(group) = &comm.transport {
        group.live().map_err(|error| set_error(error.to_string()))?;
    }
    comm.runtime
        .copy_host_to_device(recv.addr() as u64, output)
        .map_err(|error| comm.device_error(error, NCCL_UNHANDLED_CUDA_ERROR))
}

fn scale_input(datatype: DataType, input: &mut [u8], scalar: [u8; 8]) {
    macro_rules! scale {
        ($num:ty, $multiply:expr) => {{
            let width = std::mem::size_of::<$num>();
            let factor = <$num>::from_ne_bytes(scalar[..width].try_into().unwrap());
            for word in input.chunks_exact_mut(width) {
                let value = <$num>::from_ne_bytes(word.try_into().unwrap());
                word.copy_from_slice(&($multiply)(value, factor).to_ne_bytes());
            }
        }};
    }
    match datatype {
        DataType::Int8 | DataType::Uint8 => scale!(u8, u8::wrapping_mul),
        DataType::Int32 | DataType::Uint32 => scale!(u32, u32::wrapping_mul),
        DataType::Int64 | DataType::Uint64 => scale!(u64, u64::wrapping_mul),
        DataType::Float32 => scale!(f32, |a, b| a * b),
        DataType::Float64 => scale!(f64, |a, b| a * b),
        DataType::Float16 => scale!(u16, |a, b| {
            f16::from_f32(f16::from_bits(a).to_f32() * f16::from_bits(b).to_f32()).to_bits()
        }),
        DataType::Bfloat16 => scale!(u16, |a, b| {
            bf16::from_f32(bf16::from_bits(a).to_f32() * bf16::from_bits(b).to_f32()).to_bits()
        }),
        DataType::Float8e4m3 => scale!(u8, |a, b| {
            f32_to_fp8_e4m3(fp8_e4m3_to_f32(a) * fp8_e4m3_to_f32(b))
        }),
        DataType::Float8e5m2 => scale!(u8, |a, b| {
            f32_to_fp8_e5m2(fp8_e5m2_to_f32(a) * fp8_e5m2_to_f32(b))
        }),
    }
}
