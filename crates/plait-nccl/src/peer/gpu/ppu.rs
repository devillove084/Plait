//! HGGC VMM bindings for the native PPU runtime.

use std::ffi::{c_int, c_void};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;

use libloading::Library;
use plait_collective::ipc::PeerSumType;

use super::{Backend, Buffers, Mapping, Mode};
use crate::BackendError;

const DEVICE_LOCATION: c_int = 1;
const PINNED_ALLOCATION: c_int = 1;
const POSIX_HANDLE: c_int = 1;
const READ_WRITE: c_int = 3;
const ATTRIBUTE_VMM: c_int = 102;
const UNCORRECTABLE_ECC: c_int = 214;

// These structs mirror the version-one HGGC driver declarations. The eight
// flag bytes and the platform metadata pointer are left at their defaults.
#[repr(C)]
#[derive(Clone, Copy)]
struct Location {
    kind: c_int,
    device: c_int,
}

#[repr(C)]
struct AllocationProperties {
    kind: c_int,
    handle_types: c_int,
    location: Location,
    metadata: *mut c_void,
    flags: [u8; 8],
}

#[repr(C)]
struct Access {
    location: Location,
    flags: c_int,
}

type Handle = u64;
type Address = u64;
type Raw = *mut c_void;
type Status = c_int;

struct Api {
    _library: Library,
    init: unsafe extern "C" fn(u32) -> Status,
    device: unsafe extern "C" fn(*mut c_int, c_int) -> Status,
    attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Status,
    retain_context: unsafe extern "C" fn(*mut Raw, c_int) -> Status,
    release_context: unsafe extern "C" fn(c_int) -> Status,
    set_context: unsafe extern "C" fn(Raw) -> Status,
    stream_context: unsafe extern "C" fn(Raw, *mut Raw) -> Status,
    synchronize: unsafe extern "C" fn(Raw) -> Status,
    reserve_address: unsafe extern "C" fn(*mut Address, usize, usize, Address, u64) -> Status,
    free_address: unsafe extern "C" fn(Address, usize) -> Status,
    create: unsafe extern "C" fn(*mut Handle, usize, *const AllocationProperties, u64) -> Status,
    map: unsafe extern "C" fn(Address, usize, usize, Handle, u64) -> Status,
    unmap: unsafe extern "C" fn(Address, usize) -> Status,
    access: unsafe extern "C" fn(Address, usize, *const Access, usize) -> Status,
    granularity: unsafe extern "C" fn(*mut usize, *const AllocationProperties, c_int) -> Status,
    properties: unsafe extern "C" fn(*mut AllocationProperties, Handle) -> Status,
    release: unsafe extern "C" fn(Handle) -> Status,
    export: unsafe extern "C" fn(*mut c_int, Handle, c_int, u64) -> Status,
    import: unsafe extern "C" fn(*mut Handle, Raw, c_int) -> Status,
    copy: unsafe extern "C" fn(Address, Address, usize, Raw) -> Status,
    load_module: unsafe extern "C" fn(*mut Raw, *const c_void) -> Status,
    unload_module: unsafe extern "C" fn(Raw) -> Status,
    function: unsafe extern "C" fn(*mut Raw, Raw, *const libc::c_char) -> Status,
    launch: unsafe extern "C" fn(
        Raw,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        Raw,
        *mut Raw,
        *mut Raw,
    ) -> Status,
}

impl Api {
    fn load() -> io::Result<Self> {
        let path = std::env::var_os("PLAIT_PPU_HGGC_LIB").unwrap_or_else(|| "libhggc.so".into());
        let library = unsafe { Library::new(path) }.map_err(io::Error::other)?;
        macro_rules! symbol {
            ($name:literal) => {
                // SAFETY: the HGGC prototype for each name matches the field type.
                *unsafe { library.get(concat!($name, "\0").as_bytes()) }
                    .map_err(io::Error::other)?
            };
        }
        Ok(Self {
            init: symbol!("hgInit"),
            device: symbol!("hgDeviceGet"),
            attribute: symbol!("hgDeviceGetAttribute"),
            retain_context: symbol!("hgDevicePrimaryCtxRetain"),
            release_context: symbol!("hgDevicePrimaryCtxRelease_v2"),
            set_context: symbol!("hgCtxSetCurrent"),
            stream_context: symbol!("hgStreamGetCtx"),
            synchronize: symbol!("hgStreamSynchronize"),
            reserve_address: symbol!("hgMemAddressReserve"),
            free_address: symbol!("hgMemAddressFree"),
            create: symbol!("hgMemCreate"),
            map: symbol!("hgMemMap"),
            unmap: symbol!("hgMemUnmap"),
            access: symbol!("hgMemSetAccess"),
            granularity: symbol!("hgMemGetAllocationGranularity"),
            properties: symbol!("hgMemGetAllocationPropertiesFromHandle"),
            release: symbol!("hgMemRelease"),
            export: symbol!("hgMemExportToShareableHandle"),
            import: symbol!("hgMemImportFromShareableHandle"),
            copy: symbol!("hgMemcpyDtoDAsync_v2"),
            load_module: symbol!("hgModuleLoadData"),
            unload_module: symbol!("hgModuleUnload"),
            function: symbol!("hgModuleGetFunction"),
            launch: symbol!("hgLaunchKernel"),
            _library: library,
        })
    }

    fn granularity(&self, properties: &AllocationProperties) -> io::Result<usize> {
        let mut bytes = 0;
        check("allocation granularity", unsafe {
            (self.granularity)(&mut bytes, properties, 0)
        })?;
        if bytes == 0 {
            return Err(io::Error::other("PPU allocation granularity is zero"));
        }
        Ok(bytes)
    }
}

struct Context {
    api: Api,
    device: c_int,
    // Opaque driver handles may be used across threads. Each thread binds the
    // retained primary context before using a mapping or kernel.
    primary: usize,
}

impl Context {
    fn new(ordinal: usize) -> io::Result<Self> {
        let ordinal = c_int::try_from(ordinal).map_err(io::Error::other)?;
        let api = Api::load()?;
        check("initialize", unsafe { (api.init)(0) })?;
        let mut device = 0;
        check("get device", unsafe { (api.device)(&mut device, ordinal) })?;
        let mut available = 0;
        check("query VMM", unsafe {
            (api.attribute)(&mut available, ATTRIBUTE_VMM, device)
        })?;
        if available == 0 {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "PPU device VMM"));
        }
        let mut primary = std::ptr::null_mut();
        check("retain primary context", unsafe {
            (api.retain_context)(&mut primary, device)
        })?;
        Ok(Self {
            api,
            device,
            primary: primary as usize,
        })
    }

    fn location(&self) -> Location {
        Location {
            kind: DEVICE_LOCATION,
            device: self.device,
        }
    }

    fn bind(&self) -> Result<(), BackendError> {
        self.execution(
            "bind primary context",
            unsafe { (self.api.set_context)(self.primary as Raw) },
            0,
        )
    }

    fn wait(&self, stream: u64) -> Result<(), BackendError> {
        self.execution(
            "synchronize stream",
            unsafe { (self.api.synchronize)(stream as Raw) },
            stream,
        )
    }

    fn execution(&self, operation: &str, code: Status, stream: u64) -> Result<(), BackendError> {
        if code == 0 {
            return Ok(());
        }
        let error = format!("PPU {operation}: driver status {code}");
        if code == UNCORRECTABLE_ECC {
            let mut context: Raw = std::ptr::null_mut();
            if stream == 0
                || (unsafe { (self.api.stream_context)(stream as Raw, &mut context) } == 0
                    && context as usize == self.primary)
            {
                return Err(BackendError::WorkerUnavailable(error));
            }
        }
        Err(BackendError::Operation(error))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { (self.api.release_context)(self.device) };
    }
}

struct Region {
    context: Arc<Context>,
    allocation: Handle,
    bytes: usize,
    address: Address,
    mapped: bool,
}

impl Region {
    fn new(context: Arc<Context>, allocation: Handle, bytes: usize) -> Self {
        Self {
            context,
            allocation,
            bytes,
            address: 0,
            mapped: false,
        }
    }

    fn map(mut self) -> io::Result<Self> {
        let api = &self.context.api;
        check("reserve address", unsafe {
            (api.reserve_address)(&mut self.address, self.bytes, 0, 0, 0)
        })?;
        check("map allocation", unsafe {
            (api.map)(self.address, self.bytes, 0, self.allocation, 0)
        })?;
        self.mapped = true;
        // This driver rejects a read-only mapping. The caller gets a scoped
        // capability for this allocation, and the reduction only reads it.
        let access = Access {
            location: self.context.location(),
            flags: READ_WRITE,
        };
        check("set VMM access", unsafe {
            (api.access)(self.address, self.bytes, &access, 1)
        })?;
        Ok(self)
    }
}

impl Mapping for Region {
    fn address(&self) -> u64 {
        self.address
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if self.context.bind().is_err() {
            return;
        }
        let api = &self.context.api;
        unsafe {
            if self.mapped {
                (api.unmap)(self.address, self.bytes);
            }
            if self.address != 0 {
                (api.free_address)(self.address, self.bytes);
            }
            (api.release)(self.allocation);
        }
    }
}

pub(super) struct Ppu {
    context: Arc<Context>,
    module: usize,
    kernels: [usize; 3],
}

impl Ppu {
    pub(super) fn new(device: usize) -> io::Result<Self> {
        #[cfg(plait_ppu_peer_image)]
        const IMAGE: &[u8] = include_bytes!(env!("PLAIT_PPU_PEER_IMAGE"));
        #[cfg(not(plait_ppu_peer_image))]
        const IMAGE: &[u8] = &[];
        if IMAGE.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "PPU peer kernel image unavailable",
            ));
        }

        let context = Arc::new(Context::new(device)?);
        context.bind().map_err(io::Error::other)?;
        let mut module = std::ptr::null_mut();
        check("load peer sum", unsafe {
            (context.api.load_module)(&mut module, IMAGE.as_ptr().cast())
        })?;
        let mut backend = Self {
            context,
            module: module as usize,
            kernels: [0; 3],
        };
        let names = [
            c"plait_peer_sum_f32",
            c"plait_peer_sum_f16",
            c"plait_peer_sum_bf16",
        ];
        for (output, name) in backend.kernels.iter_mut().zip(names) {
            let mut function = std::ptr::null_mut();
            check("lookup peer sum", unsafe {
                (backend.context.api.function)(&mut function, module, name.as_ptr())
            })?;
            *output = function as usize;
        }
        Ok(backend)
    }
}

impl Backend for Ppu {
    fn mode(&self) -> Mode {
        Mode::PpuReadWrite
    }

    fn allocate(&self, bytes: usize) -> io::Result<(Box<dyn Mapping>, OwnedFd)> {
        self.context.bind().map_err(io::Error::other)?;
        let properties = AllocationProperties {
            kind: PINNED_ALLOCATION,
            handle_types: POSIX_HANDLE,
            location: self.context.location(),
            metadata: std::ptr::null_mut(),
            flags: [0; 8],
        };
        let granularity = self.context.api.granularity(&properties)?;
        let bytes = aligned(bytes, granularity)?;
        let mut allocation = 0;
        check("create peer allocation", unsafe {
            (self.context.api.create)(&mut allocation, bytes, &properties, 0)
        })?;
        let region = Region::new(self.context.clone(), allocation, bytes).map()?;
        let mut fd = -1;
        check("export peer allocation", unsafe {
            (self.context.api.export)(&mut fd, allocation, POSIX_HANDLE, 0)
        })?;
        // SAFETY: the driver returns a new descriptor on successful export.
        Ok((Box::new(region), unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    fn import(&self, fd: OwnedFd, bytes: usize) -> io::Result<Box<dyn Mapping>> {
        self.context.bind().map_err(io::Error::other)?;
        let mut allocation = 0;
        check("import peer allocation", unsafe {
            (self.context.api.import)(&mut allocation, fd.as_raw_fd() as Raw, POSIX_HANDLE)
        })?;
        let mut region = Region::new(self.context.clone(), allocation, 0);
        // SAFETY: zero is valid for every field and the function initializes it.
        let mut properties = unsafe { std::mem::zeroed::<AllocationProperties>() };
        check("read imported allocation properties", unsafe {
            (self.context.api.properties)(&mut properties, allocation)
        })?;
        region.bytes = aligned(bytes, self.context.api.granularity(&properties)?)?;
        Ok(Box::new(region.map()?))
    }

    fn copy(&self, target: u64, input: u64, bytes: usize, stream: u64) -> Result<(), BackendError> {
        self.context.bind()?;
        let result = unsafe { (self.context.api.copy)(target, input, bytes, stream as Raw) };
        self.context.execution("copy peer data", result, stream)
    }

    fn wait(&self, stream: u64) -> Result<(), BackendError> {
        self.context.wait(stream)
    }

    fn reduce(
        &self,
        dtype: PeerSumType,
        mut count: i32,
        inputs: &[u64],
        buffers: Buffers,
    ) -> Result<(), BackendError> {
        let index = match dtype {
            PeerSumType::Float32 => 0,
            PeerSumType::Float16 => 1,
            PeerSumType::Bfloat16 => 2,
        };
        self.context.bind()?;
        let mut pointers = [0u64; 16];
        pointers[..inputs.len()].copy_from_slice(inputs);
        let mut output = buffers.output;
        let mut peers = inputs.len() as i32;
        let mut arguments = [
            std::ptr::from_mut(&mut output).cast(),
            std::ptr::from_mut(&mut pointers).cast(),
            std::ptr::from_mut(&mut peers).cast(),
            std::ptr::from_mut(&mut count).cast(),
        ];
        // The caller keeps the output and all imported mappings live while
        // the peer kernel runs on this stream.
        let result = unsafe {
            (self.context.api.launch)(
                self.kernels[index] as Raw,
                (count as u32).div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                buffers.stream as Raw,
                arguments.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.context
            .execution("launch peer sum", result, buffers.stream)?;
        self.context.wait(buffers.stream)
    }
}

impl Drop for Ppu {
    fn drop(&mut self) {
        if self.context.bind().is_ok() {
            unsafe { (self.context.api.unload_module)(self.module as Raw) };
        }
    }
}

fn aligned(bytes: usize, granularity: usize) -> io::Result<usize> {
    bytes
        .div_ceil(granularity)
        .checked_mul(granularity)
        .ok_or_else(|| io::Error::other("PPU peer allocation size overflow"))
}

fn check(operation: &str, status: Status) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "PPU {operation}: driver status {status}"
        )))
    }
}
