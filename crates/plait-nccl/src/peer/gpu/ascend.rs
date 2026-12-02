use std::ffi::c_void;
use std::io;
use std::sync::Arc;
use std::time::Duration;

use plait_collective::ipc::PeerSumType;

use super::{Backend, Buffers, Lane, Link, Mapping, Mode, Scratch, local};
use crate::{BackendError, backend::acl_execution_status};

type Pointer = *mut c_void;

struct Api {
    _library: libloading::Library,
    identity: unsafe extern "C" fn(i32, *mut i32, *mut i32, *mut u32) -> i32,
    allocate:
        unsafe extern "C" fn(i32, usize, *mut Pointer, *mut Pointer, *mut u64, *mut usize) -> i32,
    authorize: unsafe extern "C" fn(i32, u64, i32) -> i32,
    import: unsafe extern "C" fn(i32, i32, u64, usize, *mut Pointer, *mut Pointer) -> i32,
    close: unsafe extern "C" fn(Pointer),
    copy: unsafe extern "C" fn(i32, Pointer, *const c_void, usize, Pointer) -> i32,
    wait: unsafe extern "C" fn(i32, Pointer) -> i32,
    reduce: unsafe extern "C" fn(i32, u32, Pointer, Pointer, Pointer, u32, Pointer) -> i32,
}

impl Api {
    fn load() -> io::Result<Self> {
        let path = std::env::var_os("PLAIT_ASCEND_PEER_LIBRARY")
            .ok_or_else(|| io::Error::other("Ascend peer collective library is not configured"))?;
        // The operator configures a local library built with the device SDK.
        let library = unsafe { libloading::Library::new(path) }.map_err(io::Error::other)?;
        macro_rules! symbol {
            ($name:ident) => {{
                let name = concat!("plait_ascend_peer_", stringify!($name), "_v1\0");
                // The versioned symbols use the ABI in peer_sum_host.c.
                *unsafe { library.get(name.as_bytes()) }.map_err(io::Error::other)?
            }};
        }
        Ok(Self {
            identity: symbol!(identity),
            allocate: symbol!(allocate),
            authorize: symbol!(authorize),
            import: symbol!(import),
            close: symbol!(close),
            copy: symbol!(copy),
            wait: symbol!(wait),
            reduce: symbol!(reduce),
            _library: library,
        })
    }
}

#[derive(Clone, Copy)]
struct Identity {
    pid: i32,
    physical_device: i32,
}

impl Identity {
    fn decode(bytes: &[u8]) -> Self {
        Self {
            pid: i32::from_le_bytes(bytes[..4].try_into().unwrap()),
            physical_device: i32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        }
    }

    fn valid(self) -> bool {
        self.pid > 0 && self.physical_device >= 0
    }
}

struct Region {
    api: Arc<Api>,
    owner: usize,
    address: u64,
}

impl Mapping for Region {
    fn address(&self) -> u64 {
        self.address
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // The lane waits for stream completion before releasing mappings.
        unsafe { (self.api.close)(self.owner as Pointer) };
    }
}

struct Ascend {
    api: Arc<Api>,
    device: i32,
    cores: u32,
}

pub(super) struct Offer {
    backend: Ascend,
    identity: Identity,
    region: Region,
    handle: u64,
    mapped_bytes: usize,
}

impl Offer {
    pub(super) fn new(device: usize, bytes: usize) -> io::Result<Self> {
        let api = Arc::new(Api::load()?);
        let device = i32::try_from(device).map_err(io::Error::other)?;
        let mut identity = Identity {
            pid: 0,
            physical_device: -1,
        };
        let mut cores = 0;
        let status = unsafe {
            (api.identity)(
                device,
                &mut identity.pid,
                &mut identity.physical_device,
                &mut cores,
            )
        };
        setup_status("query Ascend peer identity", status)?;
        if !identity.valid() || cores == 0 {
            return Err(io::Error::other("invalid Ascend peer identity"));
        }
        let mut owner = std::ptr::null_mut();
        let mut address = std::ptr::null_mut();
        let mut handle = 0;
        let mut mapped_bytes = 0;
        let status = unsafe {
            (api.allocate)(
                device,
                bytes,
                &mut owner,
                &mut address,
                &mut handle,
                &mut mapped_bytes,
            )
        };
        setup_status("allocate Ascend peer VMM", status)?;
        let region = Region {
            api: api.clone(),
            owner: owner as usize,
            address: address as u64,
        };
        if mapped_bytes < bytes {
            return Err(io::Error::other(
                "Ascend VMM allocation is shorter than its logical banks",
            ));
        }
        Ok(Self {
            backend: Ascend { api, device, cores },
            identity,
            region,
            handle,
            mapped_bytes,
        })
    }

    pub(super) fn encode_identity(&self, output: &mut [u8]) {
        output[..4].copy_from_slice(&self.identity.pid.to_le_bytes());
        output[4..8].copy_from_slice(&self.identity.physical_device.to_le_bytes());
    }

    pub(super) fn open(
        self,
        slot: usize,
        links: &[Option<Link>],
        peer_offer: &[u8],
        bank_bytes: usize,
        timeout: Duration,
    ) -> io::Result<Lane> {
        let peer = Identity::decode(peer_offer);
        let authorization = if !peer.valid()
            || peer.pid == self.identity.pid
            || peer.physical_device == self.identity.physical_device
        {
            Err(io::Error::other(
                "Ascend IPC needs two distinct processes and devices",
            ))
        } else {
            let status =
                unsafe { (self.backend.api.authorize)(self.backend.device, self.handle, peer.pid) };
            setup_status("authorize Ascend peer allocation", status)
        };
        // Always finish this round so either local failure produces a group
        // fallback. Send a handle only after the driver accepted the PID.
        let mut offer = [0; 17];
        if authorization.is_ok() {
            offer[0] = 1;
            offer[1..9].copy_from_slice(&self.handle.to_le_bytes());
            offer[9..].copy_from_slice(&(self.mapped_bytes as u64).to_le_bytes());
        }
        let received = local::exchange(links, &offer, *b"PLAIT-ASCEND-MEM-OFFER-2", timeout)?;
        authorization?;
        let incoming = &received[1 - slot];
        if incoming[0] != 1 {
            return Err(io::Error::other(
                "Ascend peer declined the allocation exchange",
            ));
        }
        let handle = u64::from_le_bytes(incoming[1..9].try_into().unwrap());
        let mapped_bytes = usize::try_from(u64::from_le_bytes(incoming[9..].try_into().unwrap()))
            .ok()
            .filter(|&bytes| bytes >= 2 * bank_bytes)
            .ok_or_else(|| {
                io::Error::other("Ascend peer mapping is shorter than its logical banks")
            })?;
        let imported = self.backend.import_region(peer, handle, mapped_bytes)?;
        let own: Box<dyn Mapping> = Box::new(self.region);
        let imported: Box<dyn Mapping> = Box::new(imported);
        let regions = if slot == 0 {
            [own, imported]
        } else {
            [imported, own]
        };
        Ok(Lane {
            backend: Box::new(self.backend),
            regions: Arc::from(regions),
            replay: None,
            slot,
            bank_bytes,
            gather_when_ready: false,
        })
    }
}

impl Ascend {
    fn import_region(&self, peer: Identity, handle: u64, bytes: usize) -> io::Result<Region> {
        let mut owner = std::ptr::null_mut();
        let mut address = std::ptr::null_mut();
        let status = unsafe {
            (self.api.import)(
                self.device,
                peer.physical_device,
                handle,
                bytes,
                &mut owner,
                &mut address,
            )
        };
        setup_status("import Ascend peer VMM", status)?;
        Ok(Region {
            api: self.api.clone(),
            owner: owner as usize,
            address: address as u64,
        })
    }
}

impl Backend for Ascend {
    fn mode(&self) -> Mode {
        Mode::AscendReadWrite
    }

    fn copy(&self, target: u64, input: u64, bytes: usize, stream: u64) -> Result<(), BackendError> {
        let status = unsafe {
            (self.api.copy)(
                self.device,
                target as Pointer,
                input as *const c_void,
                bytes,
                stream as Pointer,
            )
        };
        acl_execution_status("Ascend peer staging copy", status)
    }

    fn wait(&self, stream: u64) -> Result<(), BackendError> {
        let status = unsafe { (self.api.wait)(self.device, stream as Pointer) };
        acl_execution_status("Ascend peer stream synchronization", status)
    }

    fn reduce(
        &self,
        dtype: PeerSumType,
        count: i32,
        inputs: &[u64],
        buffers: Buffers,
        _scratch: Option<Scratch>,
    ) -> Result<(), BackendError> {
        let [left, right] = inputs else {
            return Err(BackendError::Operation(
                "Ascend peer sum requires two inputs".into(),
            ));
        };
        if !matches!(dtype, PeerSumType::Bfloat16) || count <= 0 || count % 16 != 0 {
            return Err(BackendError::Operation(
                "invalid Ascend BF16 peer sum".into(),
            ));
        }
        let status = unsafe {
            (self.api.reduce)(
                self.device,
                self.cores,
                *left as Pointer,
                *right as Pointer,
                buffers.output as Pointer,
                count as u32,
                buffers.stream as Pointer,
            )
        };
        acl_execution_status("Ascend BF16 peer sum", status)
    }
}

fn setup_status(operation: &str, status: i32) -> io::Result<()> {
    acl_execution_status(operation, status).map_err(io::Error::other)
}
