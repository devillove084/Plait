//! Opt-in phase timings for peer collectives and point-to-point transfers.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::DataType;
use crate::peer::{Collective, PeerGroup};

static LOG: OnceLock<Option<File>> = OnceLock::new();
static ASYNC_LOG: OnceLock<Option<File>> = OnceLock::new();
static INPUT_STAGE_LOG: OnceLock<Option<File>> = OnceLock::new();
static SHARD_LOG: OnceLock<Option<File>> = OnceLock::new();
static DIRECT_LOG: OnceLock<Option<File>> = OnceLock::new();

pub(crate) fn log() -> Option<&'static File> {
    LOG.get_or_init(|| open_log("PLAIT_NCCL_PHASE_LOG"))
        .as_ref()
}

pub(crate) fn async_log() -> Option<&'static File> {
    ASYNC_LOG
        .get_or_init(|| open_log("PLAIT_NCCL_ASYNC_PHASE_LOG"))
        .as_ref()
}

pub(crate) fn input_stage_log() -> Option<&'static File> {
    INPUT_STAGE_LOG
        .get_or_init(|| open_log("PLAIT_NCCL_INPUT_STAGE_LOG"))
        .as_ref()
}

pub(crate) fn record_input_stage(
    mut log: &File,
    group: &PeerGroup,
    operation: Collective,
    bytes: usize,
    [sync, allocation, download]: [Duration; 3],
) {
    let (kind, dtype, _, _) = operation.wire();
    let line = format!(
        "{}\t{:032x}\t{}\t{kind}\t{}\t{bytes}\t{}\t{}\t{}\n",
        std::process::id(),
        group.profile_group(),
        group.slot(),
        dtype as u8,
        sync.as_nanos(),
        allocation.as_nanos(),
        download.as_nanos(),
    );
    let _ = log.write_all(line.as_bytes());
}

pub(crate) fn shard_log() -> Option<&'static File> {
    SHARD_LOG
        .get_or_init(|| open_log("PLAIT_NCCL_SHARD_PHASE_LOG"))
        .as_ref()
}

pub(crate) fn direct_log() -> Option<&'static File> {
    DIRECT_LOG
        .get_or_init(|| open_log("PLAIT_NCCL_P2P_PHASE_LOG"))
        .as_ref()
}

pub(crate) fn record_direct(
    mut output: &File,
    (group, slot, peer): (u128, usize, usize),
    phase: &str,
    dtype: DataType,
    bytes: usize,
    [first, second, third]: [Duration; 3],
) {
    let line = format!(
        "{}\t{group:032x}\t{slot}\t{peer}\t{phase}\t{}\t{bytes}\t{}\t{}\t{}\n",
        std::process::id(),
        dtype as u8,
        first.as_nanos(),
        second.as_nanos(),
        third.as_nanos(),
    );
    let _ = output.write_all(line.as_bytes());
}

fn open_log(variable: &str) -> Option<File> {
    let path = std::env::var_os(variable).filter(|path| !path.is_empty())?;
    match OpenOptions::new().create(true).append(true).open(path) {
        Ok(file) => Some(file),
        Err(error) => {
            eprintln!("Plait collective phase log ({variable}): {error}");
            None
        }
    }
}

pub(crate) struct Timer {
    enabled: bool,
    elapsed: Duration,
}

impl Timer {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            elapsed: Duration::ZERO,
        }
    }

    pub(crate) fn measure<T>(&mut self, work: impl FnOnce() -> T) -> T {
        let started = self.enabled.then(Instant::now);
        let result = work();
        if let Some(started) = started {
            self.elapsed += started.elapsed();
        }
        result
    }

    pub(crate) fn elapsed(&self) -> Duration {
        self.elapsed
    }

    pub(crate) fn fresh(&self) -> Self {
        Self::new(self.enabled)
    }

    pub(crate) fn merge_max(&mut self, other: Self) {
        self.elapsed = self.elapsed.max(other.elapsed);
    }
}

pub(crate) struct Phases {
    pub(crate) sync: Timer,
    pub(crate) download: Timer,
    pub(crate) collective: Timer,
    pub(crate) wire: Timer,
    pub(crate) fold: Timer,
    pub(crate) upload: Timer,
}

impl Phases {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            sync: Timer::new(enabled),
            download: Timer::new(enabled),
            collective: Timer::new(enabled),
            wire: Timer::new(enabled),
            fold: Timer::new(enabled),
            upload: Timer::new(enabled),
        }
    }

    pub(crate) fn record(
        &self,
        mut output: &File,
        slot: usize,
        world: usize,
        operation: Collective,
        bytes: usize,
    ) {
        let (kind, dtype, _, _) = operation.wire();
        let line = format!(
            "{}\t{slot}\t{world}\t{kind}\t{}\t{bytes}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            std::process::id(),
            dtype as u8,
            self.sync.elapsed.as_nanos(),
            self.download.elapsed.as_nanos(),
            self.collective.elapsed.as_nanos(),
            self.wire.elapsed.as_nanos(),
            self.fold.elapsed.as_nanos(),
            self.upload.elapsed.as_nanos(),
        );
        // One append per row, including when multiple worker processes share a log.
        let _ = output.write_all(line.as_bytes());
    }

    pub(crate) fn record_async(
        &self,
        mut output: &File,
        group: &PeerGroup,
        sequence: u64,
        operation: Collective,
        bytes: usize,
        queued: Duration,
    ) {
        let (kind, dtype, _, _) = operation.wire();
        let line = format!(
            "{}\t{:032x}\t{}\t{}\t{sequence}\t{kind}\t{}\t{bytes}\t{}\t{}\t{}\t{}\n",
            std::process::id(),
            group.profile_group(),
            group.slot(),
            group.world(),
            dtype as u8,
            queued.as_nanos(),
            self.collective.elapsed.as_nanos(),
            self.wire.elapsed.as_nanos(),
            self.fold.elapsed.as_nanos(),
        );
        let _ = output.write_all(line.as_bytes());
    }
}
