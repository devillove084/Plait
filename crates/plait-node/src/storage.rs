//! Local replica journal. Only the final, incomplete frame can be discarded.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bincode::Options as _;
use plait_consensus::{
    AcceptorState, HandoffState, HandoffUpdate, InstanceId, Phase, Record, Replica, ReplicaDelta,
    Snapshot, StateMachine,
};
use plait_core::NodeId;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::JoinTarget;

mod compaction;

const MAGIC: &[u8] = b"PLAIT-WAL\x01";
const HEADER_BYTES: u64 = 16;
const CHECKSUM_BYTES: u64 = 32;
const COMPACT_GROWTH_BYTES: u64 = 64 * 1024 * 1024;
const WAL_NAME: &str = "replica.wal";
const CHECKPOINT_NAME: &str = "replica.wal.next";
const BACKGROUND_NAME: &str = "replica.wal.background";
const COMPACTION_RETRY: Duration = Duration::from_secs(1);

#[derive(Clone, Debug)]
pub enum StorageMode {
    Initialize(PathBuf),
    Resume(PathBuf),
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Image {
    pub id: NodeId,
    pub snapshot: Snapshot,
    pub peers: BTreeMap<NodeId, String>,
    /// Present until a joining replica has durably installed its first cluster image.
    pub pending_join: Option<JoinTarget>,
}

#[derive(Serialize, Deserialize)]
enum Frame {
    Image(Image),
    Delta(ReplicaDelta),
    RecoveryDelta {
        delta: Option<ReplicaDelta>,
        acceptor: AcceptorState,
    },
    Checkpoint(Checkpoint),
    HandoffDelta {
        delta: Option<ReplicaDelta>,
        acceptor: AcceptorState,
        handoff: Box<HandoffState>,
    },
    HandoffCheckpoint {
        checkpoint: Checkpoint,
        handoff: Box<HandoffState>,
    },
    Retired {
        old_version: u64,
        successor_version: u64,
    },
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    image: Image,
    acceptor: AcceptorState,
}

pub(crate) struct Recovered {
    pub image: Image,
    pub acceptor: AcceptorState,
    pub handoff: Option<HandoffState>,
}

pub(crate) struct Journal {
    dir: PathBuf,
    file: File,
    _lock: File,
    id: NodeId,
    peers: BTreeMap<NodeId, String>,
    pending_join: Option<JoinTarget>,
    bytes: u64,
    image_bytes: u64,
    compaction: Option<compaction::Pending>,
    retry_compaction_at: Option<Instant>,
}

impl Journal {
    pub fn open(mode: StorageMode, id: NodeId) -> io::Result<(Self, Option<Recovered>)> {
        let (dir, initialize) = match mode {
            StorageMode::Initialize(path) => (path, true),
            StorageMode::Resume(path) => (path, false),
        };
        if initialize {
            make_state_directory(&dir)?;
        }
        let lock = lock_directory(&dir)?;
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .create_new(initialize)
            .open(dir.join(WAL_NAME))?;
        let mut journal = Self {
            dir,
            file,
            _lock: lock,
            id,
            peers: BTreeMap::new(),
            pending_join: None,
            bytes: MAGIC.len() as u64,
            image_bytes: MAGIC.len() as u64,
            compaction: None,
            retry_compaction_at: None,
        };
        let image = if initialize {
            journal.file.write_all(MAGIC)?;
            // Make the newly created file discoverable on restart.
            File::open(&journal.dir)?.sync_all()?;
            None
        } else {
            let saved = journal.replay()?;
            journal.remember_peers(&saved.image);
            // Interrupted compactions can only leave unpublished files.
            remove_unpublished(&journal.dir.join(CHECKPOINT_NAME))?;
            remove_unpublished(&journal.dir.join(BACKGROUND_NAME))?;
            Some(saved)
        };
        Ok((journal, image))
    }

    pub fn install(&mut self, image: Image) -> io::Result<()> {
        self.cancel_compaction();
        self.remember_peers(&image);
        self.append(&Frame::Image(image))?;
        self.image_bytes = self.bytes;
        Ok(())
    }

    pub fn record<S: StateMachine>(&mut self, replica: &mut Replica<S>) -> io::Result<()> {
        self.record_with_compaction_threshold(replica, COMPACT_GROWTH_BYTES)
    }

    /// Publish the terminal fence before this voter exits.
    pub fn retire(&mut self, old_version: u64, successor_version: u64) -> io::Result<()> {
        if old_version.checked_add(1) != Some(successor_version) {
            return Err(invalid("invalid retirement epoch"));
        }
        self.cancel_compaction();
        self.append(&Frame::Retired {
            old_version,
            successor_version,
        })?;
        Ok(())
    }

    fn record_with_compaction_threshold<S: StateMachine>(
        &mut self,
        replica: &mut Replica<S>,
        min_growth: u64,
    ) -> io::Result<()> {
        let handoff = replica.take_handoff_update();
        if matches!(handoff, Some(HandoffUpdate::Checkpoint)) {
            return self.compact(replica);
        }
        self.poll_compaction()?;
        let delta = replica.take_delta();
        let acceptor = replica.take_acceptor_delta();
        if delta.is_none() && acceptor.is_empty() && handoff.is_none() {
            return Ok(());
        }
        if let Some(HandoffUpdate::State(handoff)) = handoff {
            self.append(&Frame::HandoffDelta {
                delta,
                acceptor,
                handoff: Box::new(handoff),
            })?;
        } else if !acceptor.is_empty() {
            self.append(&Frame::RecoveryDelta { delta, acceptor })?;
        } else if let Some(delta) = delta {
            self.append(&Frame::Delta(delta))?;
        }
        // Require at least a checkpoint's worth of new bytes. This keeps
        // rebuilding the image amortized as the replica state grows.
        if self.compaction.is_none()
            && self.bytes - self.image_bytes >= min_growth.max(self.image_bytes)
            && self
                .retry_compaction_at
                .is_none_or(|at| Instant::now() >= at)
            && let Err(error) = self.start_compaction()
        {
            self.defer_compaction(error);
        }
        Ok(())
    }

    fn remember_peers(&mut self, image: &Image) {
        self.peers.clone_from(&image.peers);
        self.pending_join.clone_from(&image.pending_join);
    }

    fn append(&mut self, frame: &Frame) -> io::Result<u64> {
        let size = write_frame(&mut self.file, frame)?;
        self.file.sync_all()?;
        self.bytes += size;
        if let Some(compaction) = &self.compaction {
            compaction.advance(self.bytes);
        }
        Ok(size)
    }

    fn compact<S: StateMachine>(&mut self, replica: &mut Replica<S>) -> io::Result<()> {
        self.cancel_compaction();
        let (snapshot, acceptor) = replica.durable_snapshot();
        let frame = checkpoint_frame(Recovered {
            image: Image {
                id: self.id,
                snapshot,
                peers: self.peers.clone(),
                pending_join: self.pending_join.clone(),
            },
            acceptor,
            handoff: replica.handoff_state(),
        });
        let staged = self.dir.join(CHECKPOINT_NAME);
        let mut replacement = OpenOptions::new()
            .read(true)
            .append(true)
            .create_new(true)
            .open(&staged)?;
        replacement.write_all(MAGIC)?;
        let size = MAGIC.len() as u64 + write_frame(&mut replacement, &frame)?;
        replacement.sync_all()?;
        // The writer lock is on a separate file and outlives both descriptors.
        std::fs::rename(staged, self.dir.join(WAL_NAME))?;
        self.adopt_checkpoint(replacement, size, size)?;
        replica.track_deltas();
        Ok(())
    }

    fn adopt_checkpoint(
        &mut self,
        replacement: File,
        bytes: u64,
        image_bytes: u64,
    ) -> io::Result<()> {
        self.file = replacement;
        self.bytes = bytes;
        self.image_bytes = image_bytes;
        File::open(&self.dir)?.sync_all()
    }

    fn replay(&mut self) -> io::Result<Recovered> {
        let bytes = self.file.metadata()?.len();
        let (saved, offset, image_bytes) = scan(&self.file, self.id, bytes, || false)?;
        if offset < bytes {
            self.file.set_len(offset)?;
            self.file.sync_all()?;
        }
        self.bytes = offset;
        self.image_bytes = image_bytes;
        Ok(saved)
    }
}

impl Drop for Journal {
    fn drop(&mut self) {
        self.cancel_compaction();
    }
}

fn checkpoint_frame(saved: Recovered) -> Frame {
    let checkpoint = Checkpoint {
        image: saved.image,
        acceptor: saved.acceptor,
    };
    match saved.handoff {
        Some(handoff) => Frame::HandoffCheckpoint {
            checkpoint,
            handoff: Box::new(handoff),
        },
        None => Frame::Checkpoint(checkpoint),
    }
}

fn remove_unpublished(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn scan(
    file: &File,
    id: NodeId,
    bytes: u64,
    cancelled: impl Fn() -> bool,
) -> io::Result<(Recovered, u64, u64)> {
    let mut reader = BufReader::new(file.take(bytes));
    let mut magic = [0; MAGIC.len()];
    reader.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(invalid("unknown replica journal format"));
    }
    let mut offset = MAGIC.len() as u64;
    let mut image_bytes = offset;
    let mut replay: Option<Replay> = None;
    while bytes - offset >= HEADER_BYTES {
        if cancelled() {
            return Err(io::Error::other("replica checkpoint cancelled"));
        }
        let mut header = [0; HEADER_BYTES as usize];
        reader.read_exact(&mut header)?;
        let length = u64::from_le_bytes(header[..8].try_into().unwrap());
        let inverse = u64::from_le_bytes(header[8..].try_into().unwrap());
        if length == 0 || length != !inverse {
            return Err(invalid("invalid journal frame header"));
        }
        let available = bytes - offset - HEADER_BYTES;
        if available < CHECKSUM_BYTES || length > available - CHECKSUM_BYTES {
            break;
        }
        let capacity = usize::try_from(length).map_err(invalid)?;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(capacity)
            .map_err(io::Error::other)?;
        payload.resize(capacity, 0);
        reader.read_exact(&mut payload)?;
        let mut checksum = [0; CHECKSUM_BYTES as usize];
        reader.read_exact(&mut checksum)?;
        if checksum != <[u8; 32]>::from(Sha256::digest(&payload)) {
            return Err(invalid("replica journal checksum mismatch"));
        }
        match codec()
            .with_limit(length)
            .deserialize(&payload)
            .map_err(invalid)?
        {
            Frame::Image(image) => {
                let (acceptor, handoff) = replay
                    .take()
                    .map(|replica| (replica.acceptor, replica.handoff))
                    .unwrap_or_default();
                replay = Some(Replay::new(image, acceptor, handoff, id)?);
                image_bytes = offset + HEADER_BYTES + length + CHECKSUM_BYTES;
            }
            Frame::Delta(delta) => replay
                .as_mut()
                .ok_or_else(|| invalid("delta before image"))?
                .apply(delta),
            Frame::RecoveryDelta { delta, acceptor } => {
                let replica = replay
                    .as_mut()
                    .ok_or_else(|| invalid("promise before image"))?;
                if let Some(delta) = delta {
                    replica.apply(delta);
                }
                replica.apply_acceptor_delta(acceptor)?;
            }
            Frame::Checkpoint(saved) => {
                if offset != MAGIC.len() as u64 {
                    return Err(invalid("checkpoint must be the first journal frame"));
                }
                replay = Some(Replay::new(saved.image, saved.acceptor, None, id)?);
                image_bytes = offset + HEADER_BYTES + length + CHECKSUM_BYTES;
            }
            Frame::HandoffDelta {
                delta,
                acceptor,
                handoff,
            } => {
                let replica = replay
                    .as_mut()
                    .ok_or_else(|| invalid("handoff before image"))?;
                if let Some(delta) = delta {
                    replica.apply(delta);
                }
                replica.apply_acceptor_delta(acceptor)?;
                replica.handoff = Some(*handoff);
            }
            Frame::HandoffCheckpoint {
                checkpoint,
                handoff,
            } => {
                if offset != MAGIC.len() as u64 {
                    return Err(invalid("checkpoint must be the first journal frame"));
                }
                replay = Some(Replay::new(
                    checkpoint.image,
                    checkpoint.acceptor,
                    Some(*handoff),
                    id,
                )?);
                image_bytes = offset + HEADER_BYTES + length + CHECKSUM_BYTES;
            }
            Frame::Retired {
                old_version,
                successor_version,
            } => {
                if replay.as_ref().is_none_or(|state| {
                    state.image.snapshot.config.version() != old_version
                        || !state.image.snapshot.config.is_voter(id)
                }) || old_version.checked_add(1) != Some(successor_version)
                {
                    return Err(invalid("retirement does not match the saved electorate"));
                }
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("voter retired by configuration {successor_version}"),
                ));
            }
        }
        offset += HEADER_BYTES + length + CHECKSUM_BYTES;
    }
    let saved = replay
        .ok_or_else(|| invalid("replica journal has no complete initial image"))?
        .finish();
    Ok((saved, offset, image_bytes))
}

struct Replay {
    image: Image,
    records: BTreeMap<InstanceId, Record>,
    acceptor: AcceptorState,
    handoff: Option<HandoffState>,
}

impl Replay {
    fn new(
        mut image: Image,
        mut acceptor: AcceptorState,
        handoff: Option<HandoffState>,
        id: NodeId,
    ) -> io::Result<Self> {
        if image.id != id {
            return Err(invalid("replica journal belongs to a different node ID"));
        }
        let records: BTreeMap<_, _> = std::mem::take(&mut image.snapshot.records)
            .into_iter()
            .collect();
        acceptor.initial_votes.retain(|id, _| {
            records
                .get(id)
                .is_some_and(|record| is_unresolved(record.phase))
        });
        Ok(Self {
            image,
            records,
            acceptor,
            handoff,
        })
    }

    fn apply(&mut self, delta: ReplicaDelta) {
        self.image.snapshot.config = delta.config;
        self.image.snapshot.counters = delta.counters;
        self.image
            .snapshot
            .executed_order
            .extend(delta.executed_tail);
        for (id, record) in delta.records {
            if !is_unresolved(record.phase) {
                self.acceptor.initial_votes.remove(&id);
            }
            self.records.insert(id, record);
        }
    }

    fn apply_acceptor_delta(&mut self, updates: AcceptorState) -> io::Result<()> {
        for (instance, ballot) in updates.promises {
            let previous = self.acceptor.promises.entry(instance).or_insert(ballot);
            if ballot < *previous {
                return Err(invalid("recovery promise regressed"));
            }
            *previous = ballot;
        }
        for (instance, vote) in updates.initial_votes {
            if self
                .acceptor
                .initial_votes
                .get(&instance)
                .is_some_and(|previous| previous != &vote)
            {
                return Err(invalid("initial preaccept vote changed"));
            }
            self.acceptor.initial_votes.insert(instance, vote);
        }
        Ok(())
    }

    fn finish(mut self) -> Recovered {
        self.image.snapshot.records = self.records.into_iter().collect();
        Recovered {
            image: self.image,
            acceptor: self.acceptor,
            handoff: self.handoff,
        }
    }
}

fn is_unresolved(phase: Phase) -> bool {
    matches!(phase, Phase::PreAccepted | Phase::Accepted)
}

fn write_frame(file: &mut File, frame: &Frame) -> io::Result<u64> {
    let payload = codec().serialize(frame).map_err(invalid)?;
    let length = payload.len() as u64;
    file.write_all(&length.to_le_bytes())?;
    file.write_all(&(!length).to_le_bytes())?;
    file.write_all(&payload)?;
    file.write_all(&Sha256::digest(&payload))?;
    Ok(HEADER_BYTES + length + CHECKSUM_BYTES)
}

fn codec() -> impl bincode::Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

fn make_state_directory(path: &Path) -> io::Result<()> {
    let path = std::env::current_dir()?.join(path);
    let mut parents = Vec::new();
    for directory in path.ancestors() {
        if directory.try_exists()? {
            break;
        }
        if let Some(parent) = directory.parent() {
            parents.push(parent);
        }
    }
    std::fs::create_dir_all(&path)?;
    for parent in parents {
        File::open(parent)?.sync_all()?;
    }
    Ok(())
}

#[cfg(unix)]
fn lock_directory(dir: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("writer.lock"))?;
    // SAFETY: the descriptor remains owned by `file` until the journal closes.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(file)
}

#[cfg(not(unix))]
fn lock_directory(_dir: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "replica journal requires an OS file lock",
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use plait_consensus::{
        Attrs, Ballot, HandoffCut, HandoffError, HandoffPlan, InitialVote, Message, Options, Phase,
        ProposeError, Replica, Value,
    };
    use plait_core::{ClusterConfig, Command, MembershipChange, QuorumPolicy};
    use plait_fabric::Runtime;

    use super::*;

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!("plait-journal-{}", NodeId::random())))
        }

        fn resume(&self) -> StorageMode {
            StorageMode::Resume(self.0.clone())
        }

        fn initialize(&self, replica: &Replica<Runtime>) -> Journal {
            let (mut journal, _) =
                Journal::open(StorageMode::Initialize(self.0.clone()), replica.id()).unwrap();
            journal
                .install(Image {
                    id: replica.id(),
                    snapshot: replica.snapshot(),
                    peers: BTreeMap::new(),
                    pending_join: None,
                })
                .unwrap();
            journal
        }

        fn reopen(&self, id: NodeId) -> (Journal, Replica<Runtime>) {
            let (journal, saved) = Journal::open(self.resume(), id).unwrap();
            let saved = saved.unwrap();
            let mut replica = Replica::from_snapshot(id, saved.image.snapshot, Options::default());
            replica.restore_acceptor_state(saved.acceptor);
            if let Some(handoff) = saved.handoff {
                replica.restore_handoff_state(handoff).unwrap();
            }
            replica.track_deltas();
            (journal, replica)
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn await_prepared(journal: &Journal) {
        let until = Instant::now() + Duration::from_secs(10);
        while !journal.compaction.as_ref().unwrap().is_finished() {
            assert!(Instant::now() < until, "checkpoint worker timed out");
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }

    fn finish_compaction(journal: &mut Journal) {
        while journal.compaction.is_some() {
            await_prepared(journal);
            journal.poll_compaction().unwrap();
        }
    }

    #[test]
    fn sealed_handoff_keeps_the_ballot_and_freezes_after_restart() {
        let trace = std::env::var_os("PLAIT_TLC_DURABLE_HANDOFF_TRACE").is_some();
        let [left, right, removed] = ["left", "right", "removed"].map(NodeId::derive);
        let mut config = ClusterConfig::bootstrap([left, right, removed]);
        config
            .apply(&MembershipChange::StageRemove { node: removed })
            .unwrap();
        config
            .apply(&MembershipChange::StageRemove { node: right })
            .unwrap();
        let replica = |id| Replica::new(id, config.clone(), Runtime::new(), Options::default());
        let (mut a, mut b) = (replica(left), replica(right));
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&a);
        a.track_deltas();
        let seal = a.seal_durable_epoch(0).unwrap();
        journal.record(&mut a).unwrap();
        if trace {
            eprintln!(
                "PLAIT_TLC_DURABLE_HANDOFF_TRACE [event |-> \"seal_written\", version |-> {}, voters |-> {}]",
                seal.config_version,
                seal.voters.len()
            );
        }
        drop(journal);

        let (mut journal, mut a) = dir.reopen(left);
        assert_eq!(a.seal_durable_epoch(0), Ok(seal.clone()));
        let old = InstanceId {
            proposer: right,
            counter: 1,
        };
        a.handle(
            right,
            Message::PreAccept {
                id: old,
                command: Command::Nop,
                attrs: Attrs::default(),
                ballot: Ballot::zero(right),
                quorum: QuorumPolicy::majority(config.voters()),
                config_version: 0,
            },
            1,
        );
        assert!(a.take_outbox().is_empty());
        let blocked = a.propose(Command::Nop, 1);
        assert_eq!(blocked, Err(ProposeError::EpochSealed(0)));
        if trace {
            eprintln!(
                "PLAIT_TLC_DURABLE_HANDOFF_TRACE [event |-> \"seal_replayed\", oldRecords |-> {}, proposed |-> {}]",
                a.snapshot().records.len(),
                usize::from(blocked.is_ok())
            );
        }

        let cut =
            HandoffCut::from_reports(&config, [seal, b.seal_volatile_epoch(0).unwrap()]).unwrap();
        let alternate = HandoffPlan::new(&config, right, cut.clone()).unwrap();
        let plan = HandoffPlan::new(&config, removed, cut).unwrap();
        let ballot = Ballot::new(9, left);
        let promises = [
            a.prepare_handoff(0, ballot).unwrap(),
            b.prepare_handoff(0, ballot).unwrap(),
        ];
        let selected = a.select_handoff(ballot, plan, promises).unwrap();
        a.accept_handoff(&selected).unwrap();
        journal.record(&mut a).unwrap();
        drop(journal);

        let (mut journal, mut a) = dir.reopen(left);
        let low = Ballot::new(8, left);
        let delayed = a.prepare_handoff(0, low);
        assert_eq!(delayed, Err(HandoffError::HigherPromise(ballot)));
        let same = a.select_handoff(ballot, alternate.clone(), []).unwrap();
        assert_eq!(same, selected);
        let next = Ballot::new(10, right);
        let promises = [
            a.prepare_handoff(0, next).unwrap(),
            b.prepare_handoff(0, next).unwrap(),
        ];
        let selected_again = b.select_handoff(next, alternate, promises).unwrap();
        assert_eq!(selected_again.plan(), selected.plan());
        if trace {
            eprintln!(
                "PLAIT_TLC_DURABLE_HANDOFF_TRACE [event |-> \"ballot_replayed\", floor |-> {}, delayed |-> {}, acceptedPlanPreserved |-> {}]",
                ballot.round,
                low.round,
                if selected_again.plan() == selected.plan() {
                    "TRUE"
                } else {
                    "FALSE"
                }
            );
        }
        let chosen = selected_again
            .certify([
                a.accept_handoff(&selected_again).unwrap(),
                b.accept_handoff(&selected_again).unwrap(),
            ])
            .unwrap();
        a.install_handoff(chosen.clone()).unwrap();
        b.install_handoff(chosen.clone()).unwrap();
        let ready = a.mark_handoff_ready().unwrap();
        let certificate = chosen
            .certify_successor([ready.clone(), b.mark_handoff_ready().unwrap()])
            .unwrap();
        journal.start_compaction().unwrap();
        journal.compact(&mut a).unwrap();
        assert!(!dir.0.join(BACKGROUND_NAME).exists());
        drop(journal);

        let (mut journal, mut a) = dir.reopen(left);
        assert_eq!(a.mark_handoff_ready(), Ok(ready.clone()));
        let decision = InstanceId {
            proposer: right,
            counter: 2,
        };
        a.handle(
            right,
            Message::CommitInVersion {
                id: decision,
                value: Value {
                    command: Command::Nop,
                    attrs: Attrs::default(),
                    ballot: Ballot::zero(right),
                },
                config_version: 1,
            },
            2,
        );
        journal.record(&mut a).unwrap();
        assert_eq!(a.executed_count(), 0);

        // An activation lost before the journal replacement must come back sealed.
        assert!(a.activate_handoff(&certificate).unwrap());
        drop(journal);
        let (mut journal, mut a) = dir.reopen(left);
        assert_eq!(a.config().version(), 0);
        assert_eq!(a.mark_handoff_ready(), Ok(ready));
        let early_applied = a.executed_count();
        assert_eq!(early_applied, 0);
        assert!(a.activate_handoff(&certificate).unwrap());
        journal.record(&mut a).unwrap();
        drop(journal);
        let (_, mut a) = dir.reopen(left);
        assert_eq!(a.config(), certificate.successor());
        assert_eq!(a.activate_handoff(&certificate), Ok(false));
        assert_eq!(a.snapshot().executed_order, [decision]);
        if trace {
            eprintln!(
                "PLAIT_TLC_DURABLE_HANDOFF_TRACE [event |-> \"activation_replayed\", version |-> {}, earlyApplied |-> {early_applied}, newApplied |-> {}]",
                a.config().version(),
                a.executed_count()
            );
        }
    }

    #[test]
    fn successor_checkpoint_does_not_resurrect_abandoned_records_or_promises() {
        let [a, b, c, lagging, removed] = ["a", "b", "c", "lagging", "removed"].map(NodeId::derive);
        let mut config = ClusterConfig::bootstrap([a, b, c, lagging, removed]);
        config
            .apply(&MembershipChange::StageRemove { node: removed })
            .unwrap();
        let new_replica = |id| Replica::new(id, config.clone(), Runtime::new(), Options::default());
        let mut local = new_replica(lagging);
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&local);
        local.track_deltas();
        let abandoned = local.propose(Command::Nop, 1).unwrap();
        local.handle(
            a,
            Message::Recover {
                id: abandoned,
                ballot: Ballot::new(4, a),
                config_version: 0,
            },
            2,
        );
        assert!(!local.durable_snapshot().1.promises.is_empty());
        journal.record(&mut local).unwrap();

        let mut old = [a, b, c].map(new_replica);
        let reports = old.each_mut().map(|r| r.seal_volatile_epoch(0).unwrap());
        let cut = HandoffCut::from_reports(&config, reports).unwrap();
        let plan = HandoffPlan::new(&config, removed, cut).unwrap();
        let ballot = Ballot::new(1, a);
        let promises = old
            .each_mut()
            .map(|r| r.prepare_handoff(0, ballot).unwrap());
        let selected = old[0].select_handoff(ballot, plan, promises).unwrap();
        let votes = old.each_mut().map(|r| r.accept_handoff(&selected).unwrap());
        let chosen = selected.certify(votes).unwrap();
        let receipts = old.each_mut().map(|r| {
            r.install_handoff(chosen.clone()).unwrap();
            r.mark_handoff_ready().unwrap()
        });
        let certificate = chosen.certify_successor(receipts).unwrap();
        local.seal_durable_epoch(0).unwrap();
        local.install_handoff(chosen).unwrap();
        local.mark_handoff_ready().unwrap();
        journal.record(&mut local).unwrap();
        assert!(local.activate_handoff(&certificate).unwrap());
        journal.record(&mut local).unwrap();
        drop(journal);

        let (mut journal, mut local) = dir.reopen(lagging);
        assert_eq!(local.config().version(), 1);
        assert!(local.snapshot().records.is_empty());
        assert!(local.durable_snapshot().1.is_empty());
        let next = local.propose(Command::Nop, 3).unwrap();
        assert_eq!(next.counter, abandoned.counter + 1);
        journal.record(&mut local).unwrap();
        drop(journal);
        let (_, local) = dir.reopen(lagging);
        assert_eq!(
            local
                .snapshot()
                .records
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            [next]
        );
    }

    #[tokio::test]
    async fn resumed_control_node_refuses_client_proposals_in_the_sealed_epoch() {
        let [local, other, removed] = ["tcp-local", "tcp-other", "tcp-removed"].map(NodeId::derive);
        let mut config = ClusterConfig::bootstrap([local, other, removed]);
        config
            .apply(&MembershipChange::StageRemove { node: removed })
            .unwrap();
        let mut replica = Replica::new(local, config, Runtime::new(), Options::default());
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        replica.seal_durable_epoch(0).unwrap();
        journal.record(&mut replica).unwrap();
        drop(journal);

        let mut config = crate::NodeConfig::bootstrap(local, "127.0.0.1:0", BTreeMap::new());
        config.advertise_devices = false;
        let running = crate::RunningNode::start_durable(config, dir.resume())
            .await
            .unwrap();
        let mut client = crate::Client::new().await.unwrap();
        client.add_peer(local, running.addr());
        let refused = client.submit(local, Command::Nop).await.unwrap_err();
        assert_eq!(
            refused.to_string(),
            ProposeError::EpochSealed(0).to_string()
        );
    }

    fn trace_acceptor(label: &str, witness: Option<&InitialVote>, stored: &Attrs) {
        if std::env::var_os("PLAIT_TLC_ACCEPTOR_TRACE").is_none() {
            return;
        }
        let encoded_attrs = |attrs: &Attrs| {
            let deps = attrs
                .deps
                .iter()
                .map(|id| format!("\"{}#{}\"", id.proposer.to_hex(), id.counter))
                .collect::<Vec<_>>()
                .join(", ");
            format!("[seq |-> {}, deps |-> {{{deps}}}]", attrs.seq)
        };
        let initial = witness.map_or_else(
            || "[seq |-> 0, deps |-> {}]".to_owned(),
            |vote| encoded_attrs(&vote.attrs),
        );
        let matched = if witness.is_some_and(|vote| vote.matched) {
            "TRUE"
        } else {
            "FALSE"
        };
        println!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> {label:?}, initial |-> {initial}, matched |-> {matched}, stored |-> {}]",
            encoded_attrs(stored)
        );
    }

    #[test]
    fn restart_preserves_an_uncommitted_acceptor_vote_and_proposer_counter() {
        let id = NodeId::derive("durable-local");
        let peer = NodeId::derive("durable-peer");
        let config = ClusterConfig::bootstrap([id, peer]);
        let quorum = config.quorum_for(&Command::Nop).unwrap();
        let mut replica = Replica::new(id, config, Runtime::new(), Options::default());
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        let own = replica.propose(Command::Nop, 42_000).unwrap();
        let remote = InstanceId {
            proposer: peer,
            counter: 1,
        };
        let accept = |round| Message::Accept {
            id: remote,
            command: Command::Nop,
            attrs: Attrs::new(1, Default::default()),
            ballot: Ballot::new(round, peer),
            quorum: quorum.clone(),
            config_version: 0,
        };
        replica.handle(peer, accept(7), 42_000);
        journal.record(&mut replica).unwrap();
        assert!(replica.take_delta().is_none());
        assert!(Journal::open(dir.resume(), id).is_err());
        drop(journal);

        let (_, image) = Journal::open(dir.resume(), id).unwrap();
        let image = image.unwrap().image.snapshot;
        assert!(
            image
                .records
                .iter()
                .any(|(instance, record)| *instance == remote && record.phase == Phase::Accepted)
        );
        let mut replica = Replica::<Runtime>::from_snapshot(id, image, Options::default());
        replica.handle(peer, accept(6), 10);
        assert!(replica.take_outbox().iter().any(|reply| matches!(reply.message,
            Message::AcceptReply {id, accepted: false, ballot, ..} if id == remote && ballot.round == 7
        )));
        assert!(replica.propose(Command::Nop, 11).unwrap().counter > own.counter);
    }

    #[test]
    fn restart_preserves_a_recovery_promise_without_a_value() {
        let id = NodeId::derive("durable-acceptor");
        let old_proposer = NodeId::derive("durable-proposer");
        let recoverer = NodeId::derive("durable-recoverer");
        let config = ClusterConfig::bootstrap([id, old_proposer, recoverer]);
        let quorum = config.quorum_for(&Command::Nop).unwrap();
        let instance = InstanceId {
            proposer: old_proposer,
            counter: 1,
        };
        let promised = Ballot::new(5, recoverer);
        let mut replica = Replica::new(id, config, Runtime::new(), Options::default());
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        replica.handle(
            recoverer,
            Message::Recover {
                id: instance,
                ballot: promised,
                config_version: 0,
            },
            1,
        );
        assert!(replica.take_delta().is_none());
        journal.record(&mut replica).unwrap();
        drop(journal);

        let (_journal, saved) = Journal::open(dir.resume(), id).unwrap();
        let saved = saved.unwrap();
        assert!(saved.image.snapshot.records.is_empty());
        let mut restarted =
            Replica::<Runtime>::from_snapshot(id, saved.image.snapshot, Options::default());
        restarted.restore_acceptor_state(saved.acceptor);
        restarted.handle(
            old_proposer,
            Message::Accept {
                id: instance,
                command: Command::Nop,
                attrs: Attrs::new(1, Default::default()),
                ballot: Ballot::new(4, old_proposer),
                quorum,
                config_version: 0,
            },
            1,
        );
        assert!(restarted.take_outbox().iter().any(|reply| matches!(
            reply.message,
            Message::AcceptReply { accepted: false, ballot, .. } if ballot == promised
        )));
        assert!(restarted.snapshot().records.is_empty());
    }

    #[test]
    fn initial_vote_survives_recovery_probes_compaction_and_restart() {
        let id = NodeId::derive("vote-witness");
        let owner = NodeId::derive("vote-owner");
        let config = ClusterConfig::bootstrap([id, owner]);
        let quorum = config.quorum_for(&Command::Nop).unwrap();
        let mut replica = Replica::new(id, config, Runtime::new(), Options::default());
        let instance = InstanceId {
            proposer: owner,
            counter: 1,
        };
        let dependency = InstanceId {
            proposer: id,
            counter: 1,
        };
        let initial = Attrs::new(1, [dependency].into_iter().collect());
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        replica.handle(
            owner,
            Message::PreAccept {
                id: instance,
                command: Command::Nop,
                attrs: initial.clone(),
                ballot: Ballot::zero(owner),
                quorum: quorum.clone(),
                config_version: 0,
            },
            1,
        );
        journal.record(&mut replica).unwrap();
        drop(journal);

        let (mut journal, saved) = Journal::open(dir.resume(), id).unwrap();
        let saved = saved.unwrap();
        trace_acceptor(
            "initial",
            saved.acceptor.initial_votes.get(&instance),
            &saved.image.snapshot.records[0].1.value.attrs,
        );
        let mut replica =
            Replica::<Runtime>::from_snapshot(id, saved.image.snapshot, Options::default());
        replica.restore_acceptor_state(saved.acceptor);
        replica.track_deltas();
        let mut probe_attrs = initial.clone();
        probe_attrs.seq = 9;
        probe_attrs.deps.insert(InstanceId {
            proposer: id,
            counter: 2,
        });
        replica.handle(
            owner,
            Message::TryPreAccept {
                id: instance,
                command: Command::Nop,
                attrs: probe_attrs.clone(),
                ballot: Ballot::new(2, owner),
                quorum,
                config_version: 0,
            },
            2,
        );
        journal
            .record_with_compaction_threshold(&mut replica, 1)
            .unwrap();
        finish_compaction(&mut journal);
        assert_eq!(journal.bytes, journal.image_bytes);
        drop(journal);

        let (mut journal, saved) = Journal::open(dir.resume(), id).unwrap();
        let saved = saved.unwrap();
        let mut membership_copy =
            Replica::<Runtime>::from_snapshot(id, saved.image.snapshot.clone(), Options::default());
        let prepare = Message::Recover {
            id: instance,
            ballot: Ballot::new(3, owner),
            config_version: 0,
        };
        membership_copy.handle(owner, prepare.clone(), 3);
        let transferred = membership_copy.take_outbox();
        let transferred = transferred
            .iter()
            .find_map(|message| match &message.message {
                Message::RecoveryVote { report, .. } => Some(report),
                _ => None,
            })
            .unwrap();
        assert!(transferred.initial.is_none());
        trace_acceptor(
            "transfer",
            transferred.initial.as_ref(),
            &transferred.state.as_ref().unwrap().value.attrs,
        );

        let mut resumed =
            Replica::<Runtime>::from_snapshot(id, saved.image.snapshot, Options::default());
        resumed.restore_acceptor_state(saved.acceptor);
        resumed.track_deltas();
        resumed.handle(owner, prepare, 3);
        let report = resumed
            .take_outbox()
            .into_iter()
            .find_map(|message| match message.message {
                Message::RecoveryVote { report, .. } => Some(report),
                _ => None,
            })
            .unwrap();
        trace_acceptor(
            "local_restart",
            report.initial.as_ref(),
            &report.state.as_ref().unwrap().value.attrs,
        );
        let witness = report.initial.unwrap();
        assert_eq!(witness.attrs, initial);
        assert!(witness.matched);
        let state = report.state.unwrap();
        assert_eq!(state.value.attrs, probe_attrs);

        resumed.handle(
            owner,
            Message::Commit {
                id: instance,
                value: state.value,
            },
            4,
        );
        journal.record(&mut resumed).unwrap();
        drop(journal);
        let (_, saved) = Journal::open(dir.resume(), id).unwrap();
        let saved = saved.unwrap();
        assert!(saved.acceptor.initial_votes.is_empty());
        trace_acceptor(
            "commit",
            saved.acceptor.initial_votes.get(&instance),
            &saved.image.snapshot.records[0].1.value.attrs,
        );
    }

    #[test]
    fn compaction_replaces_history_and_keeps_snapshot_promises_and_later_deltas() {
        let id = NodeId::derive("compact-local");
        let peer = NodeId::derive("compact-peer");
        let mut replica = Replica::new(
            id,
            ClusterConfig::bootstrap([id, peer]),
            Runtime::new(),
            Options::default(),
        );
        let dir = TestDirectory::new();
        let (mut journal, _) = Journal::open(StorageMode::Initialize(dir.0.clone()), id).unwrap();
        let peers = BTreeMap::from([(peer, "127.0.0.1:8100".to_owned())]);
        journal
            .install(Image {
                id,
                snapshot: replica.snapshot(),
                peers: peers.clone(),
                pending_join: None,
            })
            .unwrap();
        replica.track_deltas();
        for time in 1..=16 {
            let instance = replica.propose(Command::Nop, time).unwrap();
            journal.record(&mut replica).unwrap();
            replica.handle(
                peer,
                Message::PreAcceptReply {
                    id: instance,
                    attrs: Attrs::new(1, Default::default()),
                    ballot: Ballot::zero(id),
                    state: None,
                    config_version: 0,
                },
                time,
            );
            journal.record(&mut replica).unwrap();
        }
        assert_eq!(replica.executed_count(), 16);

        let high = Ballot::new(11, peer);
        let absent = InstanceId {
            proposer: peer,
            counter: 9,
        };
        replica.handle(
            peer,
            Message::Recover {
                id: absent,
                ballot: high,
                config_version: 0,
            },
            20,
        );
        let before = journal.bytes;
        journal
            .record_with_compaction_threshold(&mut replica, 1)
            .unwrap();
        finish_compaction(&mut journal);
        assert!(journal.bytes < before);
        assert_eq!(journal.bytes, journal.image_bytes);
        assert_eq!(journal.file.metadata().unwrap().len(), journal.bytes);
        assert!(!dir.0.join(CHECKPOINT_NAME).exists());
        assert!(Journal::open(dir.resume(), id).is_err());

        let last = replica.propose(Command::Nop, 30).unwrap();
        journal.record(&mut replica).unwrap();
        assert!(journal.bytes > journal.image_bytes);
        let (expected, _) = replica.durable_snapshot();
        drop(journal);

        let (journal, recovered) = Journal::open(dir.resume(), id).unwrap();
        let recovered = recovered.unwrap();
        assert_eq!(recovered.image.peers, peers);
        assert_eq!(recovered.acceptor.promises.get(&absent), Some(&high));
        assert_eq!(
            codec().serialize(&recovered.image.snapshot).unwrap(),
            codec().serialize(&expected).unwrap()
        );
        assert_eq!(journal.file.metadata().unwrap().len(), journal.bytes);
        let mut resumed =
            Replica::<Runtime>::from_snapshot(id, recovered.image.snapshot, Options::default());
        resumed.restore_acceptor_state(recovered.acceptor);
        assert!(resumed.propose(Command::Nop, 31).unwrap().counter > last.counter);
        let quorum = resumed.config().quorum_for(&Command::Nop).unwrap();
        resumed.handle(
            peer,
            Message::Accept {
                id: absent,
                command: Command::Nop,
                attrs: Attrs::new(1, Default::default()),
                ballot: Ballot::new(10, peer),
                quorum,
                config_version: 0,
            },
            32,
        );
        assert!(resumed.take_outbox().iter().any(|outbound| matches!(
            outbound.message,
            Message::AcceptReply { id, accepted: false, ballot, .. } if id == absent && ballot == high
        )));
    }

    #[test]
    fn restart_ignores_an_unpublished_checkpoint_and_keeps_the_old_journal() {
        let id = NodeId::derive("restart-compact");
        let mut replica = Replica::new(
            id,
            ClusterConfig::bootstrap([id]),
            Runtime::new(),
            Options::default(),
        );
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        let committed = replica.propose(Command::Nop, 1).unwrap();
        journal.record(&mut replica).unwrap();
        let published = dir.0.join(WAL_NAME);
        let previous = std::fs::read(&published).unwrap();
        let synchronous = dir.0.join(CHECKPOINT_NAME);
        std::fs::write(&synchronous, b"incomplete checkpoint").unwrap();
        replica.propose(Command::Nop, 2).unwrap();
        assert!(journal.compact(&mut replica).is_err());
        let unpublished = dir.0.join(BACKGROUND_NAME);
        journal.start_compaction().unwrap();
        await_prepared(&journal);

        // A process loss can leave the staged file complete but unpublished.
        drop(journal.compaction.take());
        assert_eq!(std::fs::read(&published).unwrap(), previous);
        drop(journal);

        let (_journal, recovered) = Journal::open(dir.resume(), id).unwrap();
        assert_eq!(
            recovered.unwrap().image.snapshot.executed_order,
            [committed]
        );
        assert_eq!(std::fs::read(published).unwrap(), previous);
        assert!(!unpublished.exists());
        assert!(!synchronous.exists());
    }

    #[test]
    fn background_checkpoint_catches_up_large_batches_before_publishing_a_small_tail() {
        use plait_core::{ShardId, TensorId, TensorKey};

        let id = NodeId::derive("checkpoint-catchup");
        let mut replica = Replica::new(
            id,
            ClusterConfig::bootstrap([id]),
            Runtime::new(),
            Options::default(),
        );
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        replica.propose(Command::Nop, 1).unwrap();
        journal.record(&mut replica).unwrap();
        journal.start_compaction().unwrap();
        await_prepared(&journal);
        let cut = journal.bytes;
        replica
            .propose(
                Command::Publish {
                    key: TensorKey::new(TensorId(7), ShardId(0)),
                    version: 1,
                    values: vec![4.0; 64 * 1024],
                },
                2,
            )
            .unwrap();
        journal
            .append(&Frame::Delta(replica.take_delta().unwrap()))
            .unwrap();
        assert!(journal.bytes - cut > compaction::MAX_PUBLISH_TAIL);
        journal.poll_compaction().unwrap();
        assert!(
            journal.compaction.is_some(),
            "the large tail must stay off the writer"
        );
        await_prepared(&journal);

        let missing = InstanceId {
            proposer: id,
            counter: 100,
        };
        let promised = Ballot::new(12, id);
        journal
            .append(&Frame::RecoveryDelta {
                delta: None,
                acceptor: AcceptorState {
                    promises: BTreeMap::from([(missing, promised)]),
                    ..AcceptorState::default()
                },
            })
            .unwrap();
        journal.poll_compaction().unwrap();
        assert!(journal.compaction.is_none());
        assert!(!dir.0.join(BACKGROUND_NAME).exists());
        drop(journal);

        let (_, saved) = Journal::open(dir.resume(), id).unwrap();
        let saved = saved.unwrap();
        assert_eq!(saved.acceptor.promises.get(&missing), Some(&promised));
        assert_eq!(
            codec().serialize(&saved.image.snapshot).unwrap(),
            codec().serialize(&replica.snapshot()).unwrap(),
        );
    }

    #[test]
    fn retirement_cancels_a_prepared_background_checkpoint() {
        let id = NodeId::derive("checkpoint-retired-voter");
        let replica = Replica::new(
            id,
            ClusterConfig::bootstrap([id]),
            Runtime::new(),
            Options::default(),
        );
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        journal.start_compaction().unwrap();
        await_prepared(&journal);
        journal.retire(0, 1).unwrap();
        journal.poll_compaction().unwrap();
        assert!(!dir.0.join(BACKGROUND_NAME).exists());
        drop(journal);

        let error = Journal::open(dir.resume(), id).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            error
                .to_string()
                .contains("voter retired by configuration 1")
        );
    }

    #[test]
    fn repairs_an_incomplete_tail_but_rejects_corruption_of_a_complete_frame() {
        let id = NodeId::derive("durable-replay");
        let mut replica = Replica::new(
            id,
            ClusterConfig::bootstrap([id]),
            Runtime::new(),
            Options::default(),
        );
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        let instance = replica.propose(Command::Nop, 10).unwrap();
        journal.record(&mut replica).unwrap();
        let length = journal.file.metadata().unwrap().len();
        journal.file.write_all(&32u64.to_le_bytes()).unwrap();
        journal.file.write_all(&(!32u64).to_le_bytes()).unwrap();
        journal.file.write_all(b"torn tail").unwrap();
        drop(journal);

        assert!(Journal::open(dir.resume(), NodeId::derive("other")).is_err());
        let (mut journal, image) = Journal::open(dir.resume(), id).unwrap();
        assert_eq!(image.unwrap().image.snapshot.executed_order, [instance]);
        assert_eq!(journal.file.metadata().unwrap().len(), length);
        journal.file.write_all(&1u64.to_le_bytes()).unwrap();
        journal.file.write_all(&(!1u64).to_le_bytes()).unwrap();
        journal.file.write_all(&[0; 33]).unwrap();
        drop(journal);
        assert!(Journal::open(dir.resume(), id).is_err());
    }

    #[tokio::test]
    async fn retired_decoder_history_replays_without_admitting_new_operations() {
        use plait_core::OpId;
        use plait_core::group::{GroupAction, GroupOperation, HostMemory};
        use plait_core::serving::{ServingAction, ServingLookup, ServingOperation, ServingView};

        use crate::{Client, NodeConfig, RunningNode};

        let id = NodeId::derive("durable-legacy-decoder");
        let action = ServingAction::PublishDecoderRoutes {
            model: "legacy".into(),
            expected_revision: 0,
            paths: Vec::new(),
            activate: None,
        };
        let previous = ServingOperation {
            id: OpId::new(id, 1),
            action: action.clone(),
        };
        let mut replica = Replica::new(
            id,
            ClusterConfig::bootstrap([id]),
            Runtime::new(),
            Options::default(),
        );
        let dir = TestDirectory::new();
        let mut journal = dir.initialize(&replica);
        replica.track_deltas();
        replica
            .propose(Command::Serving(Box::new(previous.clone())), 1)
            .unwrap();
        let receipt = replica.machine().serving_receipt(previous.id).unwrap();
        let expected = receipt.result.clone();
        assert!(expected.is_ok());
        journal.record(&mut replica).unwrap();
        drop(journal);

        let mut config = NodeConfig::bootstrap(id, "127.0.0.1:0", BTreeMap::new());
        config.advertise_devices = false;
        let node = RunningNode::start_durable(config, dir.resume())
            .await
            .unwrap();
        let mut client = Client::new().await.unwrap();
        client.add_peer(id, node.addr());
        assert_eq!(client.apply_serving(id, &previous).await.unwrap(), expected);

        let new = ServingOperation {
            id: OpId::new(id, 2),
            action,
        };
        let rejected = client.apply_serving(id, &new).await.unwrap_err();
        assert!(rejected.to_string().contains("native decoder is retired"));
        assert_eq!(
            client
                .query_serving(id, ServingLookup::Operation(new.id))
                .await
                .unwrap(),
            ServingView::Operation(None)
        );
        let register = GroupOperation {
            id: OpId::new(id, 3),
            action: GroupAction::SetHostMemory {
                host: id,
                capacity: HostMemory {
                    bytes: 64,
                    pinned_bytes: 8,
                },
            },
        };
        assert!(client.apply_group(id, &register).await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn observation_reply_survives_a_replica_restart() {
        use plait_core::OpId;
        use plait_core::serving::{
            GroupId, ServingAction, ServingError, ServingLookup, ServingOperation, ServingReceipt,
            ServingView,
        };

        use crate::{Client, NodeConfig, RunningNode};

        let id = NodeId::derive("durable-observer");
        let group = GroupId(NodeId::derive("durable-observed-group"));
        let mut config = NodeConfig::bootstrap(id, "127.0.0.1:0", BTreeMap::new());
        config.advertise_devices = false;
        let dir = TestDirectory::new();
        let mut node =
            RunningNode::start_durable(config.clone(), StorageMode::Initialize(dir.0.clone()))
                .await
                .unwrap();
        let mut client = Client::new().await.unwrap();
        client.add_peer(id, node.addr());
        let operation = OpId::new(NodeId::derive("durable-observation"), 1);
        assert_eq!(
            client
                .observe_serving_group(id, operation, group, None)
                .await
                .unwrap(),
            Err(ServingError::NoActiveGroup(group))
        );
        node.stop.notify_one();
        node.wait().await.unwrap();

        let node = RunningNode::start_durable(config, dir.resume())
            .await
            .unwrap();
        let mut client = Client::new().await.unwrap();
        client.add_peer(id, node.addr());
        assert_eq!(
            client
                .query_serving(id, ServingLookup::Operation(operation))
                .await
                .unwrap(),
            ServingView::Operation(Some(ServingReceipt {
                operation: ServingOperation {
                    id: operation,
                    action: ServingAction::ObserveGroup { group, epoch: None },
                },
                result: Err(ServingError::NoActiveGroup(group)),
            }))
        );
        assert_eq!(
            client
                .observe_serving_group(id, operation, group, Some(1))
                .await
                .unwrap(),
            Err(ServingError::OperationIdReused)
        );
    }
}
