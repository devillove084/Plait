//! CUDA IPC peer regions for cross-process GPU collectives.
//!
//! The region owns a real `cuMemAlloc` allocation. `handle()` exports the CUDA
//! IPC handle; `open()` imports it into another process. Peer copies use
//! `cuMemcpyPeerAsync`, and the add kernel is loaded from the same image as the
//! single-process collective path. No host staging is used after setup.

use std::ffi::{CString, c_void};
use std::sync::Arc;

use cudarc::driver::sys;
use cudarc::driver::{CudaContext, DriverError};

#[cfg(plait_collective_image)]
use crate::COLLECTIVE_IMAGE;
use crate::{CollectiveError, Result};

/// 64-byte CUDA IPC memory handle, serializable as hex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpcHandle(pub [u8; 64]);

impl IpcHandle {
    pub fn to_hex(self) -> String {
        let mut output = String::with_capacity(128);
        for byte in self.0 {
            use std::fmt::Write as _;
            write!(output, "{byte:02x}").expect("hex write");
        }
        output
    }

    pub fn from_hex(text: &str) -> Result<Self> {
        if text.len() != 128 {
            return Err(CollectiveError::new("IPC handle must be 128 hex digits"));
        }
        let mut bytes = [0u8; 64];
        for (index, slot) in bytes.iter_mut().enumerate() {
            let offset = index * 2;
            *slot = u8::from_str_radix(&text[offset..offset + 2], 16)
                .map_err(|error| CollectiveError::new(format!("IPC handle hex: {error}")))?;
        }
        Ok(Self(bytes))
    }
}

/// A CUDA allocation that can be exported to another process.
pub struct PeerRegion {
    context: Arc<CudaContext>,
    raw_context: sys::CUcontext,
    ptr: sys::CUdeviceptr,
    bytes: usize,
    imported: bool,
}

// The CUDA context and allocation are owned for the lifetime of the region.
// Access is serialized by the caller (one collective owner).
unsafe impl Send for PeerRegion {}

impl PeerRegion {
    pub fn alloc(device: usize, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(CollectiveError::new("peer region cannot be empty"));
        }
        let context = CudaContext::new(device)
            .map_err(|error| CollectiveError::new(format!("CUDA context {device}: {error}")))?;
        context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        let mut raw_context = std::ptr::null_mut();
        check(
            unsafe { sys::cuCtxGetCurrent(&mut raw_context) },
            "cuCtxGetCurrent",
        )?;
        let mut ptr = 0;
        check(unsafe { sys::cuMemAlloc_v2(&mut ptr, bytes) }, "cuMemAlloc")?;
        Ok(Self {
            context,
            raw_context,
            ptr,
            bytes,
            imported: false,
        })
    }

    pub fn open(handle: IpcHandle, device: usize, bytes: usize) -> Result<Self> {
        let context = CudaContext::new(device)
            .map_err(|error| CollectiveError::new(format!("CUDA context {device}: {error}")))?;
        context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        let mut raw_context = std::ptr::null_mut();
        check(
            unsafe { sys::cuCtxGetCurrent(&mut raw_context) },
            "cuCtxGetCurrent",
        )?;
        let raw_handle = unsafe { std::mem::transmute::<[u8; 64], sys::CUipcMemHandle>(handle.0) };
        let mut ptr = 0;
        check(
            unsafe {
                sys::cuIpcOpenMemHandle_v2(
                    &mut ptr,
                    raw_handle,
                    sys::CUipcMem_flags_enum::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS as u32,
                )
            },
            "cuIpcOpenMemHandle",
        )?;
        Ok(Self {
            context,
            raw_context,
            ptr,
            bytes,
            imported: true,
        })
    }

    pub fn handle(&self) -> Result<IpcHandle> {
        let mut handle = sys::CUipcMemHandle { reserved: [0; 64] };
        check(
            unsafe { sys::cuIpcGetMemHandle(&mut handle, self.ptr) },
            "cuIpcGetMemHandle",
        )?;
        Ok(IpcHandle(unsafe {
            std::mem::transmute::<sys::CUipcMemHandle, [u8; 64]>(handle)
        }))
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr as *mut u8
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    pub fn write_bytes(&self, values: &[u8]) -> Result<()> {
        if values.len() > self.bytes {
            return Err(CollectiveError::new("host write exceeds region"));
        }
        self.context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        check(
            unsafe {
                sys::cuMemcpyHtoD_v2(self.ptr, values.as_ptr().cast::<c_void>(), values.len())
            },
            "cuMemcpyHtoD",
        )
    }

    pub fn write_host(&self, values: &[f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        if bytes > self.bytes {
            return Err(CollectiveError::new("host write exceeds region"));
        }
        self.bind()?;
        check(
            unsafe { sys::cuMemcpyHtoD_v2(self.ptr, values.as_ptr().cast::<c_void>(), bytes) },
            "cuMemcpyHtoD",
        )
    }

    pub fn read_host(&self, count: usize) -> Result<Vec<f32>> {
        let bytes = count * std::mem::size_of::<f32>();
        if bytes > self.bytes {
            return Err(CollectiveError::new("host read exceeds region"));
        }
        let mut values = vec![0.0f32; count];
        self.bind()?;
        check(
            unsafe { sys::cuMemcpyDtoH_v2(values.as_mut_ptr().cast::<c_void>(), self.ptr, bytes) },
            "cuMemcpyDtoH",
        )?;
        Ok(values)
    }

    /// Copy bytes from this region into a peer region without host staging.
    pub fn copy_from_device(&self, source: u64, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            return Err(CollectiveError::new("device copy exceeds region"));
        }
        self.bind()?;
        check(
            unsafe { sys::cuMemcpyDtoDAsync_v2(self.ptr, source, bytes, std::ptr::null_mut()) },
            "cuMemcpyDtoDAsync",
        )?;
        self.sync()
    }

    pub fn copy_to_device(&self, destination: u64, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            return Err(CollectiveError::new("device copy exceeds region"));
        }
        self.bind()?;
        check(
            unsafe {
                sys::cuMemcpyDtoDAsync_v2(destination, self.ptr, bytes, std::ptr::null_mut())
            },
            "cuMemcpyDtoDAsync",
        )?;
        self.sync()
    }

    pub fn copy_to(&self, destination: &PeerRegion, bytes: usize) -> Result<()> {
        if bytes > self.bytes || bytes > destination.bytes {
            return Err(CollectiveError::new("peer copy exceeds region"));
        }
        check(
            unsafe {
                sys::cuMemcpyPeerAsync(
                    destination.ptr,
                    destination.raw_context,
                    self.ptr,
                    self.raw_context,
                    bytes,
                    std::ptr::null_mut(),
                )
            },
            "cuMemcpyPeerAsync",
        )?;
        destination.sync()
    }

    pub fn sync(&self) -> Result<()> {
        self.bind()?;
        check(unsafe { sys::cuCtxSynchronize() }, "cuCtxSynchronize")
    }

    fn bind(&self) -> Result<()> {
        self.context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))
    }
}

impl Drop for PeerRegion {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        let _ = self.bind();
        unsafe {
            if self.imported {
                let _ = sys::cuIpcCloseMemHandle(self.ptr);
            } else {
                let _ = sys::cuMemFree_v2(self.ptr);
            }
        }
    }
}

/// Add kernel loaded from the collective CUDA image.
pub struct AddKernel {
    context: Arc<CudaContext>,
    module: sys::CUmodule,
    function: sys::CUfunction,
}

impl AddKernel {
    #[cfg(plait_collective_image)]
    pub fn current(device: usize) -> Result<Self> {
        let context = CudaContext::new(device)
            .map_err(|error| CollectiveError::new(format!("CUDA context {device}: {error}")))?;
        context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        let mut module = std::ptr::null_mut();
        check(
            unsafe {
                sys::cuModuleLoadData(&mut module, COLLECTIVE_IMAGE.as_ptr().cast::<c_void>())
            },
            "cuModuleLoadData",
        )?;
        let name = CString::new("plait_add_inplace").expect("kernel name");
        let mut function = std::ptr::null_mut();
        check(
            unsafe { sys::cuModuleGetFunction(&mut function, module, name.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(Self {
            context,
            module,
            function,
        })
    }

    #[cfg(not(plait_collective_image))]
    pub fn current(_device: usize) -> Result<Self> {
        Err(CollectiveError::new(
            "cross-process add kernel requires a compiled collective CUDA image",
        ))
    }

    fn add_with(
        &self,
        function: sys::CUfunction,
        destination: &PeerRegion,
        source: &PeerRegion,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        let mut dst = destination.ptr;
        let mut src = source.ptr;
        let mut n = count as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut dst as *mut sys::CUdeviceptr).cast::<c_void>(),
            (&mut src as *mut sys::CUdeviceptr).cast::<c_void>(),
            (&mut n as *mut i32).cast::<c_void>(),
        ];
        let blocks = count.div_ceil(256) as u32;
        check(
            unsafe {
                sys::cuLaunchKernel(
                    function,
                    blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )?;
        check(unsafe { sys::cuCtxSynchronize() }, "cuCtxSynchronize")
    }

    /// `destination += source` over `count` f32 values.
    pub fn add(&self, destination: &PeerRegion, source: &PeerRegion, count: usize) -> Result<()> {
        self.add_with(self.function, destination, source, count)
    }

    pub fn add_bf16(
        &self,
        destination: &PeerRegion,
        source: &PeerRegion,
        count: usize,
    ) -> Result<()> {
        let name = CString::new("plait_add_bf16").expect("kernel name");
        let mut function = std::ptr::null_mut();
        check(
            unsafe { sys::cuModuleGetFunction(&mut function, self.module, name.as_ptr()) },
            "cuModuleGetFunction bf16",
        )?;
        self.add_with(function, destination, source, count)
    }

    pub fn add_f16(
        &self,
        destination: &PeerRegion,
        source: &PeerRegion,
        count: usize,
    ) -> Result<()> {
        let name = CString::new("plait_add_f16").expect("kernel name");
        let mut function = std::ptr::null_mut();
        check(
            unsafe { sys::cuModuleGetFunction(&mut function, self.module, name.as_ptr()) },
            "cuModuleGetFunction f16",
        )?;
        self.add_with(function, destination, source, count)
    }
}

impl Drop for AddKernel {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = sys::cuModuleUnload(self.module);
            }
        }
    }
}

/// A slot-ordered sum over GPU mappings held by the caller.
pub struct PeerSumKernel {
    context: Arc<CudaContext>,
    module: sys::CUmodule,
    functions: [sys::CUfunction; 3],
    bf16_packed: sys::CUfunction,
    bf16_four: sys::CUfunction,
    replay_functions: [sys::CUfunction; 3],
    replay_bf16_packed: sys::CUfunction,
    gather_signal: sys::CUfunction,
    gather_wait: sys::CUfunction,
}

#[derive(Clone, Copy)]
pub enum PeerSumType {
    Float32,
    Float16,
    Bfloat16,
}

impl PeerSumType {
    fn index(self) -> usize {
        match self {
            Self::Float32 => 0,
            Self::Float16 => 1,
            Self::Bfloat16 => 2,
        }
    }
}

/// The replay window contains a cleared control page followed by payload.
pub const PEER_REPLAY_CONTROL_BYTES: usize = 64 * 1024;
pub const PEER_REPLAY_MAX_BYTES: usize = 256 * 1024;

pub struct PeerReplayLaunch<'a> {
    pub regions: &'a [u64],
    pub slot: i32,
    pub output: u64,
    pub input: u64,
    pub count: i32,
    pub status: u64,
    pub timeout_ns: u64,
    pub stream: sys::CUstream,
}

pub struct PeerGatherLaunch<'a> {
    pub inputs: &'a [u64],
    pub signals: &'a [u64],
    pub output: u64,
    pub bytes: u32,
    pub generation: u64,
    pub status: u64,
    pub timeout_ns: u64,
    pub stream: sys::CUstream,
}

// SAFETY: CUDA module handles are thread-independent and own their context.
unsafe impl Send for PeerSumKernel {}
unsafe impl Sync for PeerSumKernel {}

impl PeerSumKernel {
    pub fn current(context: Arc<CudaContext>) -> Result<Self> {
        #[cfg(not(plait_collective_image))]
        {
            drop(context);
            Err(CollectiveError::new(
                "peer sum requires a compiled collective CUDA image",
            ))
        }
        #[cfg(plait_collective_image)]
        {
            context.bind_to_thread().map_err(_driver_error)?;
            let mut module = std::ptr::null_mut();
            check(
                unsafe { sys::cuModuleLoadData(&mut module, COLLECTIVE_IMAGE.as_ptr().cast()) },
                "cuModuleLoadData peer sum",
            )?;
            let mut kernel = Self {
                context,
                module,
                functions: [std::ptr::null_mut(); 3],
                bf16_packed: std::ptr::null_mut(),
                bf16_four: std::ptr::null_mut(),
                replay_functions: [std::ptr::null_mut(); 3],
                replay_bf16_packed: std::ptr::null_mut(),
                gather_signal: std::ptr::null_mut(),
                gather_wait: std::ptr::null_mut(),
            };
            let names = [
                c"plait_peer_sum_f32",
                c"plait_peer_sum_f16",
                c"plait_peer_sum_bf16",
            ];
            for (function, name) in kernel.functions.iter_mut().zip(names) {
                check(
                    unsafe { sys::cuModuleGetFunction(function, module, name.as_ptr()) },
                    "cuModuleGetFunction peer sum",
                )?;
            }
            check(
                unsafe {
                    sys::cuModuleGetFunction(
                        &mut kernel.bf16_packed,
                        module,
                        c"plait_peer_sum_bf16_packed".as_ptr(),
                    )
                },
                "cuModuleGetFunction packed BF16 peer sum",
            )?;
            check(
                unsafe {
                    sys::cuModuleGetFunction(
                        &mut kernel.bf16_four,
                        module,
                        c"plait_peer_sum_bf16_four".as_ptr(),
                    )
                },
                "cuModuleGetFunction four-peer BF16 sum",
            )?;
            let names = [
                c"plait_peer_replay_f32",
                c"plait_peer_replay_f16",
                c"plait_peer_replay_bf16",
            ];
            for (function, name) in kernel.replay_functions.iter_mut().zip(names) {
                check(
                    unsafe { sys::cuModuleGetFunction(function, module, name.as_ptr()) },
                    "cuModuleGetFunction replay sum",
                )?;
            }
            check(
                unsafe {
                    sys::cuModuleGetFunction(
                        &mut kernel.replay_bf16_packed,
                        module,
                        c"plait_peer_replay_bf16_packed".as_ptr(),
                    )
                },
                "cuModuleGetFunction packed replay sum",
            )?;
            for (function, name) in [
                (&mut kernel.gather_signal, c"plait_peer_gather_signal"),
                (&mut kernel.gather_wait, c"plait_peer_gather_wait"),
            ] {
                check(
                    unsafe { sys::cuModuleGetFunction(function, module, name.as_ptr()) },
                    "cuModuleGetFunction peer gather",
                )?;
            }
            Ok(kernel)
        }
    }

    /// # Safety
    /// The addresses must be accessible to this context for the requested
    /// elements, and the stream and mappings must outlive the kernel execution.
    pub unsafe fn launch(
        &self,
        dtype: PeerSumType,
        inputs: &[u64],
        mut output: u64,
        mut count: i32,
        stream: sys::CUstream,
    ) -> std::result::Result<(), DriverError> {
        let mut pointers = [0u64; 16];
        if inputs.is_empty() || inputs.len() > pointers.len() || count <= 0 {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        self.context.bind_to_thread()?;
        pointers[..inputs.len()].copy_from_slice(inputs);
        let mut peers = inputs.len() as i32;
        let mut args = [
            std::ptr::from_mut(&mut output).cast::<c_void>(),
            std::ptr::from_mut(&mut pointers).cast::<c_void>(),
            std::ptr::from_mut(&mut peers).cast::<c_void>(),
            std::ptr::from_mut(&mut count).cast::<c_void>(),
        ];
        let index = dtype.index();
        let alignment_bits = inputs
            .iter()
            .copied()
            .fold(output, |mask, pointer| mask | pointer);
        let (function, elements, block) = if matches!(dtype, PeerSumType::Bfloat16)
            && count >= 16 * 1024
            && alignment_bits.is_multiple_of(8)
        {
            if inputs.len() == 4 && alignment_bits.is_multiple_of(16) {
                (self.bf16_four, (count as u32).div_ceil(8), 128)
            } else {
                (self.bf16_packed, (count as u32).div_ceil(4), 128)
            }
        } else {
            (self.functions[index], count as u32, 256)
        };
        let result = unsafe {
            sys::cuLaunchKernel(
                function,
                elements.div_ceil(block),
                1,
                1,
                block,
                1,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(DriverError(result));
        }
        Ok(())
    }

    /// Enqueue the GPU synchronization and reduction as one capturable kernel.
    ///
    /// # Safety
    /// The input, output, status and initialized peer windows must be mapped
    /// for this context until all executions finish. Each peer must submit
    /// the same operations in order.
    pub unsafe fn launch_replay(
        &self,
        dtype: PeerSumType,
        launch: PeerReplayLaunch<'_>,
    ) -> std::result::Result<(), DriverError> {
        let mut regions = [0u64; 16];
        let mut peers = launch.regions.len() as i32;
        let mut slot = launch.slot;
        let mut count = launch.count;
        let scalar_bytes = if matches!(dtype, PeerSumType::Float32) {
            4
        } else {
            2
        };
        if !(2..=regions.len() as i32).contains(&peers)
            || !(0..peers).contains(&slot)
            || !(1..=(PEER_REPLAY_MAX_BYTES / scalar_bytes) as i32).contains(&count)
        {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        regions[..launch.regions.len()].copy_from_slice(launch.regions);
        let mut input = launch.input;
        let mut output = launch.output;
        let mut status = launch.status;
        let mut timeout = launch.timeout_ns;
        let blocks = (count as u32 * scalar_bytes as u32)
            .div_ceil(16 * 512)
            .min(4);
        self.context.bind_to_thread()?;
        let mut args = [
            std::ptr::from_mut(&mut output).cast(),
            std::ptr::from_mut(&mut input).cast(),
            std::ptr::from_mut(&mut regions).cast(),
            std::ptr::from_mut(&mut slot).cast(),
            std::ptr::from_mut(&mut peers).cast(),
            std::ptr::from_mut(&mut count).cast(),
            std::ptr::from_mut(&mut status).cast(),
            std::ptr::from_mut(&mut timeout).cast(),
        ];
        let function = if matches!(dtype, PeerSumType::Bfloat16) && peers != 4 {
            self.replay_bf16_packed
        } else {
            self.replay_functions[dtype.index()]
        };
        let result = unsafe {
            sys::cuLaunchKernel(
                function,
                blocks,
                1,
                1,
                512,
                1,
                1,
                0,
                launch.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(DriverError(result));
        }
        Ok(())
    }

    /// # Safety
    /// The signal is an aligned local device word held until this stream
    /// finishes. Payload writes precede this launch in the same stream.
    pub unsafe fn signal_gather(
        &self,
        mut signal: u64,
        mut generation: u64,
        stream: sys::CUstream,
    ) -> std::result::Result<(), DriverError> {
        self.context.bind_to_thread()?;
        let mut args = [
            std::ptr::from_mut(&mut signal).cast(),
            std::ptr::from_mut(&mut generation).cast(),
        ];
        let result = unsafe {
            sys::cuLaunchKernel(
                self.gather_signal,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(DriverError(result));
        }
        Ok(())
    }

    /// # Safety
    /// The inputs are aligned peer banks. The signals, status, destination
    /// and bank mappings must outlive all work queued on this stream.
    pub unsafe fn launch_gather(
        &self,
        mut launch: PeerGatherLaunch<'_>,
    ) -> std::result::Result<(), DriverError> {
        let mut inputs = [0u64; 16];
        let mut signals = [0u64; 16];
        let mut peers = launch.inputs.len() as i32;
        if !(2..=inputs.len() as i32).contains(&peers)
            || launch.signals.len() != launch.inputs.len()
            || launch.bytes == 0
        {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        inputs[..launch.inputs.len()].copy_from_slice(launch.inputs);
        signals[..launch.signals.len()].copy_from_slice(launch.signals);
        self.context.bind_to_thread()?;
        let mut args = [
            std::ptr::from_mut(&mut launch.output).cast(),
            std::ptr::from_mut(&mut inputs).cast(),
            std::ptr::from_mut(&mut signals).cast(),
            std::ptr::from_mut(&mut peers).cast(),
            std::ptr::from_mut(&mut launch.bytes).cast(),
            std::ptr::from_mut(&mut launch.generation).cast(),
            std::ptr::from_mut(&mut launch.status).cast(),
            std::ptr::from_mut(&mut launch.timeout_ns).cast(),
        ];
        let result = unsafe {
            sys::cuLaunchKernel(
                self.gather_wait,
                launch.bytes.div_ceil(32 * 1024).min(16),
                peers as u32,
                1,
                256,
                1,
                1,
                0,
                launch.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(DriverError(result));
        }
        Ok(())
    }
}

impl Drop for PeerSumKernel {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        unsafe {
            let _ = sys::cuModuleUnload(self.module);
        }
    }
}

fn check(result: sys::CUresult, operation: &'static str) -> Result<()> {
    if result == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CollectiveError::new(format!(
            "{operation} failed: {result:?}"
        )))
    }
}

fn _driver_error(error: DriverError) -> CollectiveError {
    CollectiveError::new(error.to_string())
}

/// VMM allocation exported as a POSIX file descriptor.
///
/// This is the path for allocations that cannot use legacy CUDA IPC, and the
/// path that can later be registered with GPUDirect RDMA.
pub struct VmmRegion {
    context: Arc<CudaContext>,
    ptr: sys::CUdeviceptr,
    bytes: usize,
    handle: sys::CUmemGenericAllocationHandle,
    mapped: bool,
}

impl VmmRegion {
    pub fn alloc(device: usize, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(CollectiveError::new("VMM region cannot be empty"));
        }
        let context = CudaContext::new(device)
            .map_err(|error| CollectiveError::new(format!("CUDA context {device}: {error}")))?;
        context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;

        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.requestedHandleTypes =
            sys::CUmemAllocationHandleType_enum::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        prop.location = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            __bindgen_anon_1: sys::CUmemLocation_st__bindgen_ty_1 { id: device as i32 },
        };
        let mut granularity = 0usize;
        check(
            unsafe {
                sys::cuMemGetAllocationGranularity(
                    &mut granularity,
                    &prop,
                    sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            },
            "cuMemGetAllocationGranularity",
        )?;
        let bytes = bytes.div_ceil(granularity) * granularity;
        let mut handle = 0;
        check(
            unsafe { sys::cuMemCreate(&mut handle, bytes, &prop, 0) },
            "cuMemCreate",
        )?;
        Self::map(context, handle, bytes, granularity, prop.location, true)
    }

    fn map(
        context: Arc<CudaContext>,
        handle: sys::CUmemGenericAllocationHandle,
        bytes: usize,
        granularity: usize,
        location: sys::CUmemLocation,
        writable: bool,
    ) -> Result<Self> {
        let mut region = Self {
            context,
            ptr: 0,
            bytes,
            handle,
            mapped: false,
        };
        let mut ptr = 0;
        check(
            unsafe { sys::cuMemAddressReserve(&mut ptr, bytes, granularity, 0, 0) },
            "cuMemAddressReserve",
        )?;
        region.ptr = ptr;
        check(
            unsafe { sys::cuMemMap(ptr, bytes, 0, handle, 0) },
            "cuMemMap",
        )?;
        region.mapped = true;
        let access = sys::CUmemAccessDesc {
            location,
            flags: if writable {
                sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            } else {
                sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READ
            },
        };
        check(
            unsafe { sys::cuMemSetAccess(ptr, bytes, &access, 1) },
            "cuMemSetAccess",
        )?;
        Ok(region)
    }

    pub fn export_fd(&self) -> Result<i32> {
        self.context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        let mut fd = 0i32;
        check(
            unsafe {
                sys::cuMemExportToShareableHandle(
                    (&mut fd as *mut i32).cast::<c_void>(),
                    self.handle,
                    sys::CUmemAllocationHandleType_enum::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                    0,
                )
            },
            "cuMemExportToShareableHandle",
        )?;
        Ok(fd)
    }

    pub fn import_fd(fd: i32, device: usize, bytes: usize) -> Result<Self> {
        Self::import_fd_with_access(fd, device, bytes, true)
    }

    pub fn import_read_only(fd: i32, device: usize, bytes: usize) -> Result<Self> {
        Self::import_fd_with_access(fd, device, bytes, false)
    }

    fn import_fd_with_access(fd: i32, device: usize, bytes: usize, writable: bool) -> Result<Self> {
        let context = CudaContext::new(device)
            .map_err(|error| CollectiveError::new(format!("CUDA context {device}: {error}")))?;
        context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        let mut handle = 0;
        check(
            unsafe {
                sys::cuMemImportFromShareableHandle(
                    &mut handle,
                    fd as *mut c_void,
                    sys::CUmemAllocationHandleType_enum::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                )
            },
            "cuMemImportFromShareableHandle",
        )?;
        let granularity = match Self::import_granularity(handle) {
            Ok(granularity) => granularity,
            Err(error) => {
                unsafe {
                    let _ = sys::cuMemRelease(handle);
                }
                return Err(error);
            }
        };
        let location = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            __bindgen_anon_1: sys::CUmemLocation_st__bindgen_ty_1 { id: device as i32 },
        };
        Self::map(
            context,
            handle,
            bytes.div_ceil(granularity) * granularity,
            granularity,
            location,
            writable,
        )
    }

    fn import_granularity(handle: sys::CUmemGenericAllocationHandle) -> Result<usize> {
        let mut granularity = 0;
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        check(
            unsafe { sys::cuMemGetAllocationPropertiesFromHandle(&mut prop, handle) },
            "cuMemGetAllocationPropertiesFromHandle",
        )?;
        check(
            unsafe {
                sys::cuMemGetAllocationGranularity(
                    &mut granularity,
                    &prop,
                    sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            },
            "cuMemGetAllocationGranularity",
        )?;
        Ok(granularity)
    }

    pub fn device_address(&self) -> u64 {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr as *mut u8
    }

    pub fn write_bytes(&self, values: &[u8]) -> Result<()> {
        if values.len() > self.bytes {
            return Err(CollectiveError::new("host write exceeds region"));
        }
        self.context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        check(
            unsafe {
                sys::cuMemcpyHtoD_v2(self.ptr, values.as_ptr().cast::<c_void>(), values.len())
            },
            "cuMemcpyHtoD",
        )
    }

    pub fn write_host(&self, values: &[f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        if bytes > self.bytes {
            return Err(CollectiveError::new("VMM write exceeds region"));
        }
        self.context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        check(
            unsafe { sys::cuMemcpyHtoD_v2(self.ptr, values.as_ptr().cast::<c_void>(), bytes) },
            "cuMemcpyHtoD",
        )
    }

    pub fn read_host(&self, count: usize) -> Result<Vec<f32>> {
        let bytes = count * std::mem::size_of::<f32>();
        if bytes > self.bytes {
            return Err(CollectiveError::new("VMM read exceeds region"));
        }
        let mut values = vec![0.0f32; count];
        self.context
            .bind_to_thread()
            .map_err(|error| CollectiveError::new(format!("bind context: {error}")))?;
        check(
            unsafe { sys::cuMemcpyDtoH_v2(values.as_mut_ptr().cast::<c_void>(), self.ptr, bytes) },
            "cuMemcpyDtoH",
        )?;
        Ok(values)
    }
}

impl Drop for VmmRegion {
    fn drop(&mut self) {
        let _ = self.context.bind_to_thread();
        unsafe {
            if self.mapped {
                let _ = sys::cuMemUnmap(self.ptr, self.bytes);
            }
            if self.ptr != 0 {
                let _ = sys::cuMemAddressFree(self.ptr, self.bytes);
            }
            let _ = sys::cuMemRelease(self.handle);
        }
    }
}
