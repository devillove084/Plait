use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use plait_core::{Access, ClusterConfig, Command, Key, Mode, NodeId, QuorumPolicy};

mod recovery;
mod successor;

use crate::execution::ExecutionGraph;
use crate::handoff::{
    ChosenHandoff, HandoffError, HandoffPlan, HandoffPromise, HandoffState, HandoffUpdate,
    HandoffVote, PreparedHandoff, SealReport,
};
use crate::types::{
    AcceptorState, Attrs, Ballot, InitialVote, InstanceId, Message, Options, Outbound, Phase,
    ProposeError, Record, RecoveryReport, ReplicaDelta, Snapshot, ValidationConflicts, Value,
    ValueState,
};

/// The replicated state machine. The consensus layer is generic over it so the
/// same protocol can drive tensor fusion, placement metadata, or a future
/// device-control plane.
pub trait StateMachine: Send + Sync {
    fn apply(&mut self, instance: InstanceId, command: &Command);

    /// Reconcile membership metadata after a certified handoff or snapshot install.
    fn reconcile_membership(&mut self, _config: &ClusterConfig) {}

    /// Whether independent SCC batches may run concurrently. A state machine
    /// that returns true must implement `fork_batch`/`merge_batch` so the final
    /// state is the same as sequential execution in batch order.
    fn supports_parallel(&self) -> bool {
        false
    }

    fn fork_batch(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    fn merge_batch(&mut self, _other: Self)
    where
        Self: Sized,
    {
    }
}

#[derive(Clone, Debug)]
struct Active {
    quorum: QuorumPolicy,
    config_version: u64,
    ballot: Ballot,
    phase: ActivePhase,
    deadline_ms: u64,
    attempts: u32,
}

#[derive(Clone, Debug)]
enum ActivePhase {
    PreAccept {
        value: Value,
        replies: BTreeMap<NodeId, Attrs>,
    },
    Accept {
        value: Value,
        acks: BTreeSet<NodeId>,
    },
    TryPreAccept {
        value: Value,
        replies: BTreeMap<NodeId, Attrs>,
    },
    Recover {
        retry_floor: Ballot,
        replies: BTreeMap<NodeId, RecoveryReport>,
    },
    Validate {
        value: Value,
        voters: BTreeSet<NodeId>,
        replies: BTreeMap<NodeId, ValidationConflicts>,
        outside_voters_required: bool,
    },
    RecoveryBackoff {
        floor: Ballot,
    },
}

struct DeltaCursor {
    records: BTreeSet<InstanceId>,
    promises: BTreeSet<InstanceId>,
    initial_votes: BTreeSet<InstanceId>,
    executed: usize,
    handoff_changed: bool,
    checkpoint_required: bool,
}

#[derive(Default)]
struct AppliedAccesses {
    last_write: Option<InstanceId>,
    subsequent_reads: BTreeSet<InstanceId>,
}

/// One Plait ordering replica. There is no distinguished replica: [`propose`] works on
/// every voter, and every replica runs the same recovery watchdog.
pub struct Replica<S: StateMachine> {
    id: NodeId,
    config: ClusterConfig,
    machine: S,
    options: Options,
    records: BTreeMap<InstanceId, Record>,
    acceptor: AcceptorState,
    handoff: Option<HandoffState>,
    record_index: BTreeMap<Key, BTreeSet<InstanceId>>,
    applied_accesses: BTreeMap<Key, AppliedAccesses>,
    indexed: BTreeSet<InstanceId>,
    executed: BTreeSet<InstanceId>,
    execution: ExecutionGraph,
    executed_order: Vec<InstanceId>,
    counters: BTreeMap<NodeId, u64>,
    active: BTreeMap<InstanceId, Active>,
    outbox: Vec<Outbound>,
    violations: Vec<String>,
    clock_ms: u64,
    next_dependency_fetch_ms: u64,
    delta: Option<DeltaCursor>,
}

impl<S: StateMachine> Replica<S> {
    pub fn new(id: NodeId, config: ClusterConfig, machine: S, options: Options) -> Self {
        Self {
            id,
            config,
            machine,
            options,
            records: BTreeMap::new(),
            acceptor: AcceptorState::default(),
            handoff: None,
            record_index: BTreeMap::new(),
            applied_accesses: BTreeMap::new(),
            indexed: BTreeSet::new(),
            executed: BTreeSet::new(),
            execution: ExecutionGraph::new(),
            executed_order: Vec::new(),
            counters: BTreeMap::new(),
            active: BTreeMap::new(),
            outbox: Vec::new(),
            violations: Vec::new(),
            clock_ms: 0,
            next_dependency_fetch_ms: 0,
            delta: None,
        }
    }

    pub fn id(&self) -> NodeId {
        self.id
    }

    pub fn config(&self) -> &ClusterConfig {
        &self.config
    }

    pub fn machine(&self) -> &S {
        &self.machine
    }

    pub fn machine_mut(&mut self) -> &mut S {
        &mut self.machine
    }

    pub fn executed_count(&self) -> usize {
        self.executed.len()
    }

    pub fn violations(&self) -> &[String] {
        &self.violations
    }

    pub fn take_outbox(&mut self) -> Vec<Outbound> {
        std::mem::take(&mut self.outbox)
    }

    /// Stop voting in the old configuration and return its stable seal report.
    /// Volatile voters retire this voting identity when the process restarts.
    pub fn seal_volatile_epoch(&mut self, version: u64) -> Result<SealReport, HandoffError> {
        if self.delta.is_some() {
            return Err(HandoffError::RestartableVoter);
        }
        self.seal_epoch(version)
    }

    /// Seal a journaled replica. Flush all pending journal work before publishing
    /// the result of this or any subsequent handoff operation.
    pub fn seal_durable_epoch(&mut self, version: u64) -> Result<SealReport, HandoffError> {
        if self.delta.is_none() {
            return Err(HandoffError::JournalRequired);
        }
        self.seal_epoch(version)
    }

    fn seal_epoch(&mut self, version: u64) -> Result<SealReport, HandoffError> {
        if version != self.config.version() {
            return Err(HandoffError::ConfigurationChanged);
        }
        if !self.config.is_voter(self.id) {
            return Err(HandoffError::NotVoter(self.id));
        }
        if self.config.staged_remove().is_empty() {
            return Err(HandoffError::NoRemovalIntent);
        }
        if let Some(seal) = &self.handoff
            && seal.report.config_version == version
        {
            return Ok(seal.report.clone());
        }
        let mut instances = BTreeSet::new();
        for (id, record) in &self.records {
            if record.config_version == version {
                instances.insert(*id);
                instances.extend(
                    record
                        .value
                        .attrs
                        .deps
                        .iter()
                        .filter(|dep| !self.executed.contains(dep)),
                );
            }
        }
        let report = SealReport {
            voter: self.id,
            config_version: version,
            voters: self.config.voters().clone(),
            instances,
        };
        self.active.clear();
        self.handoff = Some(HandoffState::new(report.clone()));
        self.mark_handoff_changed();
        Ok(report)
    }

    pub fn prepare_handoff(
        &mut self,
        version: u64,
        ballot: Ballot,
    ) -> Result<HandoffPromise, HandoffError> {
        let promise = self.handoff_seal(version)?.prepare(ballot)?;
        self.mark_handoff_changed();
        Ok(promise)
    }

    pub fn select_handoff(
        &mut self,
        ballot: Ballot,
        candidate: HandoffPlan,
        promises: impl IntoIterator<Item = HandoffPromise>,
    ) -> Result<PreparedHandoff, HandoffError> {
        candidate.validate(&self.config)?;
        let proposal = self
            .handoff_seal(candidate.version())?
            .select(ballot, candidate, promises)?;
        self.mark_handoff_changed();
        Ok(proposal)
    }

    pub fn accept_handoff(
        &mut self,
        proposal: &PreparedHandoff,
    ) -> Result<HandoffVote, HandoffError> {
        proposal.plan().validate(&self.config)?;
        let vote = self
            .handoff_seal(proposal.plan().version())?
            .accept(proposal)?;
        self.mark_handoff_changed();
        Ok(vote)
    }

    /// Allow recovery of the chosen cut on this sealed voter.
    pub fn install_handoff(&mut self, chosen: ChosenHandoff) -> Result<(), HandoffError> {
        chosen.validate(&self.config)?;
        let seal = self.handoff_seal(chosen.plan().version())?;
        if let Some(previous) = &seal.chosen {
            return if previous.plan() == chosen.plan() {
                Ok(())
            } else {
                Err(HandoffError::ConflictingPlan)
            };
        }
        seal.chosen = Some(chosen);
        self.mark_handoff_changed();
        Ok(())
    }

    /// The chosen instances that still need to execute before this voter can
    /// supply a recovered snapshot.
    pub fn handoff_remaining(&self) -> Result<BTreeSet<InstanceId>, HandoffError> {
        let plan = self
            .installed_handoff()
            .ok_or(HandoffError::PlanNotInstalled)?;
        Ok(plan
            .cut()
            .instances()
            .iter()
            .filter(|id| !self.executed.contains(id))
            .copied()
            .collect())
    }

    fn handoff_seal(&mut self, version: u64) -> Result<&mut HandoffState, HandoffError> {
        if version != self.config.version() {
            return Err(HandoffError::ConfigurationChanged);
        }
        self.handoff
            .as_mut()
            .filter(|seal| seal.report.config_version == version)
            .ok_or(HandoffError::EpochNotSealed)
    }

    pub fn epoch_sealed(&self) -> bool {
        self.handoff
            .as_ref()
            .is_some_and(|seal| seal.report.config_version == self.config.version())
    }

    pub fn has_unapplied_decisions(&self) -> bool {
        !self.execution.is_empty()
    }

    fn installed_handoff(&self) -> Option<&HandoffPlan> {
        let plan = self.handoff.as_ref()?.chosen.as_ref()?.plan();
        (plan.version() == self.config.version()).then_some(plan)
    }

    fn allows_handoff_message(&self, from: NodeId, message: &Message) -> bool {
        let Some(plan) = self.installed_handoff() else {
            return false;
        };
        let Some((id, version)) = message.handoff_recovery_scope(from) else {
            return false;
        };
        plan.version() == version
            && plan.cut().instances().contains(&id)
            && self.config.is_voter(from)
    }

    /// Propose a command from this node. Every voter may do this; the counter
    /// is local to this node's identity, not a global rank.
    pub fn propose(&mut self, command: Command, now_ms: u64) -> Result<InstanceId, ProposeError> {
        self.clock_ms = now_ms;
        if !self.config.is_voter(self.id) {
            return Err(ProposeError::NotVoter(self.id));
        }
        if self.epoch_sealed() {
            return Err(ProposeError::EpochSealed(self.config.version()));
        }
        let quorum = self.config.quorum_for(&command)?;
        let counter = self
            .counters
            .get(&self.id)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(ProposeError::CounterOverflow(self.id))?;
        self.counters.insert(self.id, counter);
        let id = InstanceId {
            proposer: self.id,
            counter,
        };
        let attrs = self.merge_attrs(Attrs::new(1, BTreeSet::new()), &command, id);
        let ballot = Ballot::zero(self.id);
        let value = Value {
            command: command.clone(),
            attrs: attrs.clone(),
            ballot,
        };
        let record = Record {
            value: value.clone(),
            phase: Phase::PreAccepted,
            quorum: quorum.clone(),
            config_version: self.config.version(),
            updated_ms: now_ms,
        };
        self.insert_record(id, record);
        self.record_initial_vote(id, attrs.clone(), true);

        let mut replies = BTreeMap::new();
        if quorum.is_voter(self.id) {
            replies.insert(self.id, attrs.clone());
        }
        self.active.insert(
            id,
            Active {
                quorum: quorum.clone(),
                config_version: self.config.version(),
                ballot,
                phase: ActivePhase::PreAccept {
                    value: value.clone(),
                    replies,
                },
                deadline_ms: now_ms + self.options.fast_timeout_ms,
                attempts: 0,
            },
        );
        self.send_preaccept(id, &value, &quorum, self.config.version());
        self.evaluate_preaccept(id, now_ms);
        Ok(id)
    }

    pub fn handle(&mut self, from: NodeId, message: Message, now_ms: u64) {
        self.clock_ms = now_ms;
        let message = match message {
            Message::HandoffRecovery(message) => {
                if !self.allows_handoff_message(from, &message) {
                    self.serve_previous_handoff_read(from, &message);
                    return;
                }
                *message
            }
            Message::HandoffLookup { .. } | Message::HandoffHint { .. } => return,
            message if self.epoch_sealed() => match message {
                Message::Commit { .. }
                | Message::CommitInVersion { .. }
                | Message::RecoverReply { .. } => message,
                Message::Recover { ballot, .. } if ballot == Ballot::zero(from) => message,
                Message::Recover {
                    id,
                    ballot,
                    config_version,
                } if ballot.round > 0
                    && ballot.node == from
                    && config_version == self.config.version()
                    && self.config.is_voter(from) =>
                {
                    // An unstaged survivor may have lost the removal decision.
                    // Let it learn decisions already known here without voting.
                    if self.records.get(&id).is_some_and(|record| {
                        matches!(record.phase, Phase::Committed | Phase::Executed)
                    }) {
                        self.reply_with_decision(from, id);
                    }
                    return;
                }
                _ => return,
            },
            message => message,
        };
        if self.handoff_frozen() {
            // Lagging voters may read the decisions they still need. No
            // message can change the history already acknowledged here.
            match message {
                Message::Recover { id, .. } if self.config.is_voter(from) => {
                    self.reply_with_decision(from, id);
                }
                Message::HandoffLookup { id, config_version } => {
                    self.on_handoff_lookup(from, id, config_version);
                }
                Message::CommitInVersion {
                    id,
                    value,
                    config_version,
                } => {
                    self.defer_successor_commit(from, id, value, config_version);
                }
                _ => {}
            }
            return;
        }
        match message {
            Message::PreAccept {
                id,
                command,
                attrs,
                ballot,
                quorum,
                config_version,
            } => self.on_preaccept(
                from,
                id,
                command,
                attrs,
                ballot,
                quorum,
                config_version,
                now_ms,
            ),
            Message::PreAcceptReply {
                id,
                attrs,
                ballot,
                state,
                config_version,
            } => self.on_preaccept_reply(from, id, attrs, ballot, state, config_version, now_ms),
            Message::Accept {
                id,
                command,
                attrs,
                ballot,
                quorum,
                config_version,
            } => self.on_accept(
                from,
                id,
                command,
                attrs,
                ballot,
                quorum,
                config_version,
                now_ms,
            ),
            Message::AcceptReply {
                id,
                accepted,
                ballot,
                state,
                config_version,
            } => self.on_accept_reply(from, id, accepted, ballot, state, config_version, now_ms),
            Message::TryPreAccept {
                id,
                command,
                attrs,
                ballot,
                quorum,
                config_version,
            } => self.on_try_preaccept(
                from,
                id,
                command,
                attrs,
                ballot,
                quorum,
                config_version,
                now_ms,
            ),
            Message::TryPreAcceptReply {
                id,
                attrs,
                ballot,
                state,
                config_version,
            } => {
                self.on_try_preaccept_reply(from, id, attrs, ballot, state, config_version, now_ms)
            }
            Message::Commit { id, value } => self.on_commit(from, id, value, 0, now_ms),
            Message::CommitInVersion {
                id,
                value,
                config_version,
            } => {
                self.on_commit(from, id, value, config_version, now_ms);
            }
            Message::Recover {
                id,
                ballot,
                config_version,
            } => self.on_recover(from, id, ballot, config_version),
            Message::RecoverReply {
                id,
                state,
                config_version,
            } => {
                // A surviving voter may still be on the previous membership
                // version. Learning an already committed dependency preserves
                // the original decision across the handoff.
                if config_version <= self.config.version()
                    && self.config.is_voter(from)
                    && self.needs_decision(id)
                {
                    self.learn_decision(id, state.as_ref(), config_version, now_ms);
                }
            }
            Message::RecoveryVote {
                id,
                ballot,
                promised,
                report,
                config_version,
            } => self.on_recovery_vote(from, id, ballot, promised, report, config_version, now_ms),
            Message::ValidateRecovery {
                id,
                value,
                quorum,
                config_version,
            } => self.on_validate_recovery(from, id, value, quorum, config_version, now_ms),
            Message::RecoveryValidation {
                id,
                ballot,
                conflicts,
                config_version,
            } => self.on_recovery_validation(from, id, ballot, conflicts, config_version, now_ms),
            Message::HandoffLookup { id, config_version } => {
                self.on_handoff_lookup(from, id, config_version);
            }
            Message::HandoffHint {
                id,
                command,
                ballot,
                config_version,
            } => {
                self.on_handoff_hint(id, &command, ballot, config_version, now_ms);
            }
            Message::HandoffRecovery(_) => unreachable!("nested envelopes are rejected"),
        }
    }

    pub fn tick(&mut self, now_ms: u64) {
        self.clock_ms = now_ms;
        if self.handoff_frozen() {
            return;
        }
        if self.epoch_sealed() && self.installed_handoff().is_none() {
            self.fetch_missing_dependencies(now_ms);
            return;
        }
        let ids: Vec<InstanceId> = self.active.keys().copied().collect();
        for id in ids {
            let Some(active) = self.active.get(&id).cloned() else {
                continue;
            };
            if now_ms < active.deadline_ms {
                continue;
            }
            match &active.phase {
                ActivePhase::PreAccept { .. } => {
                    if active.attempts >= self.options.retries_before_recovery {
                        self.start_recovery(id, now_ms);
                    } else {
                        self.retry_preaccept(id, now_ms);
                    }
                }
                ActivePhase::Accept { .. } => {
                    if active.attempts >= self.options.retries_before_recovery {
                        self.start_recovery(id, now_ms);
                    } else {
                        self.retry_accept(id, now_ms);
                    }
                }
                ActivePhase::TryPreAccept { .. } => {
                    if active.attempts >= self.options.retries_before_recovery {
                        self.start_recovery(id, now_ms);
                    } else {
                        self.retry_try_preaccept(id, now_ms);
                    }
                }
                ActivePhase::Recover { .. } => {
                    self.retry_recover(id, now_ms);
                }
                ActivePhase::Validate { .. } => {
                    self.retry_validation(id, now_ms);
                }
                ActivePhase::RecoveryBackoff { .. } => {
                    self.start_recovery(id, now_ms);
                }
            }
        }

        // Any replica may rescue an instance that stopped making progress.
        // Jitter avoids a synchronized recovery stampede without assigning a
        // privileged recovery leader.
        let handoff = self.installed_handoff();
        let stale: Vec<InstanceId> = self
            .records
            .iter()
            .filter(|(id, record)| {
                matches!(record.phase, Phase::PreAccepted | Phase::Accepted)
                    && !self.executed.contains(*id)
                    && !self.active.contains_key(*id)
                    && handoff.is_none_or(|plan| plan.cut().instances().contains(id))
                    && now_ms.saturating_sub(record.updated_ms)
                        >= self.options.recovery_after_ms + self.recovery_jitter(**id)
            })
            .map(|(id, _)| *id)
            .collect();
        for id in stale {
            self.start_recovery(id, now_ms);
        }
        self.fetch_missing_dependencies(now_ms);
    }

    fn fetch_missing_dependencies(&mut self, now_ms: u64) {
        if now_ms < self.next_dependency_fetch_ms {
            return;
        }
        let cut = self.installed_handoff().map(|plan| plan.cut().instances());
        let missing: BTreeMap<_, _> = self
            .execution
            .unresolved_dependencies()
            .chain(cut.into_iter().flatten().copied())
            .filter(|id| !self.records.contains_key(id) && !self.executed.contains(id))
            .map(|id| (id, cut.is_some_and(|cut| cut.contains(&id))))
            .collect();
        if missing.is_empty() {
            return;
        }
        self.next_dependency_fetch_ms = now_ms.saturating_add(self.options.retry_ms);
        let voters = self.config.voters().clone();
        for (id, in_cut) in missing {
            let config_version = self.config.version();
            let message = if in_cut {
                Message::HandoffLookup { id, config_version }
            } else {
                Message::Recover {
                    id,
                    ballot: Ballot::zero(self.id),
                    config_version,
                }
            };
            for &voter in &voters {
                if voter != self.id {
                    self.send(voter, message.clone());
                }
            }
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            config: self.config.clone(),
            counters: self.counters.clone(),
            records: self
                .records
                .iter()
                .map(|(id, record)| (*id, record.clone()))
                .collect(),
            executed_order: self.executed_order.clone(),
        }
    }

    /// Scan one donor-local page. Decisions from earlier configurations are
    /// installed by membership recovery and omitted from this exchange.
    pub fn decision_inventory(
        &self,
        offset: usize,
        limit: usize,
    ) -> Option<(Vec<InstanceId>, usize, bool)> {
        let end = offset.saturating_add(limit).min(self.executed_order.len());
        let ids = self.executed_order.get(offset..end)?;
        let current = ids
            .iter()
            .copied()
            .filter(|id| self.records[id].config_version == self.config.version())
            .collect();
        Some((current, end, end == self.executed_order.len()))
    }

    pub fn has_decision(&self, id: InstanceId) -> bool {
        self.records
            .get(&id)
            .is_some_and(|record| matches!(record.phase, Phase::Committed | Phase::Executed))
    }

    pub fn applied_current_decision(&self, id: InstanceId) -> Option<&Value> {
        self.records.get(&id).and_then(|record| {
            (record.phase == Phase::Executed && record.config_version == self.config.version())
                .then_some(&record.value)
        })
    }

    pub fn learn_current_decision(
        &mut self,
        from: NodeId,
        version: u64,
        id: InstanceId,
        value: Value,
        now_ms: u64,
    ) -> bool {
        if version != self.config.version()
            || from == self.id
            || !self.config.is_voter(from)
            || !self.config.is_voter(self.id)
            || self.epoch_sealed()
        {
            return false;
        }
        // Replay the original dependency edges through the execution graph.
        // Backfill is read-only on the donor and need not trigger a new broadcast.
        self.record_decision(id, &value, version, now_ms);
        self.execute_ready(now_ms);
        true
    }

    /// A local checkpoint includes evidence belonging to this acceptor.
    pub fn durable_snapshot(&self) -> (Snapshot, AcceptorState) {
        (self.snapshot(), self.acceptor.clone())
    }

    /// Track mutations after the caller has durably installed this replica image.
    pub fn track_deltas(&mut self) {
        self.delta = Some(DeltaCursor {
            records: BTreeSet::new(),
            promises: BTreeSet::new(),
            initial_votes: BTreeSet::new(),
            executed: self.executed_order.len(),
            handoff_changed: false,
            checkpoint_required: false,
        });
    }

    fn mark_handoff_changed(&mut self) {
        if let Some(cursor) = &mut self.delta {
            cursor.handoff_changed = true;
        }
    }

    pub fn handoff_state(&self) -> Option<HandoffState> {
        self.handoff.clone()
    }

    pub fn handoff_evidence(&self) -> Option<&HandoffState> {
        self.handoff.as_ref()
    }

    /// Drain this before ordinary deltas. Activation replaces the replica image
    /// atomically because it also deletes abandoned records and old promises.
    pub fn take_handoff_update(&mut self) -> Option<HandoffUpdate> {
        let cursor = self.delta.as_mut()?;
        if cursor.checkpoint_required {
            return Some(HandoffUpdate::Checkpoint);
        }
        if std::mem::take(&mut cursor.handoff_changed) {
            return self.handoff.clone().map(HandoffUpdate::State);
        }
        None
    }

    /// Consume the pending changes. If writing them fails, the caller must stop
    /// serving the replica before replying or sending any consensus messages.
    pub fn take_delta(&mut self) -> Option<ReplicaDelta> {
        let cursor = self.delta.as_mut()?;
        if cursor.records.is_empty() && cursor.executed == self.executed_order.len() {
            return None;
        }
        let records = std::mem::take(&mut cursor.records)
            .into_iter()
            .map(|id| (id, self.records[&id].clone()))
            .collect();
        let executed_tail = self.executed_order[cursor.executed..].to_vec();
        cursor.executed = self.executed_order.len();
        Some(ReplicaDelta {
            config: self.config.clone(),
            counters: self.counters.clone(),
            records,
            executed_tail,
        })
    }

    /// Write this with the replica delta before sending any protocol messages.
    pub fn take_acceptor_delta(&mut self) -> AcceptorState {
        let Some(cursor) = self.delta.as_mut() else {
            return AcceptorState::default();
        };
        AcceptorState {
            promises: std::mem::take(&mut cursor.promises)
                .into_iter()
                .map(|id| (id, self.acceptor.promises[&id]))
                .collect(),
            initial_votes: std::mem::take(&mut cursor.initial_votes)
                .into_iter()
                .filter_map(|id| {
                    self.acceptor
                        .initial_votes
                        .get(&id)
                        .map(|vote| (id, vote.clone()))
                })
                .collect(),
        }
    }

    /// Restore evidence from this node's journal before receiving messages.
    pub fn restore_acceptor_state(&mut self, acceptor: AcceptorState) {
        self.acceptor = acceptor;
    }

    fn record_initial_vote(&mut self, id: InstanceId, attrs: Attrs, matched: bool) {
        self.acceptor
            .initial_votes
            .insert(id, InitialVote { attrs, matched });
        if let Some(cursor) = self.delta.as_mut() {
            cursor.initial_votes.insert(id);
        }
    }

    fn record_recovery_promise(&mut self, id: InstanceId, ballot: Ballot) {
        if self.superseding_promise(id, ballot).is_some()
            || self.acceptor.promises.get(&id) == Some(&ballot)
        {
            return;
        }
        self.acceptor.promises.insert(id, ballot);
        if let Some(cursor) = self.delta.as_mut() {
            cursor.promises.insert(id);
        }
    }

    fn superseding_promise(&self, id: InstanceId, ballot: Ballot) -> Option<Ballot> {
        self.acceptor
            .promises
            .get(&id)
            .copied()
            .filter(|promised| *promised > ballot)
    }

    fn recovery_jitter(&self, id: InstanceId) -> u64 {
        if self.options.retry_ms == 0 {
            return 0;
        }
        let bytes = self.id.as_bytes();
        let node = u64::from(bytes[0]) << 8 | u64::from(bytes[1]);
        (id.counter.wrapping_mul(31).wrapping_add(node)) % self.options.retry_ms
    }

    fn send(&mut self, to: NodeId, message: Message) {
        if to == self.id {
            return;
        }
        let message = if self.allows_handoff_message(self.id, &message) {
            Message::HandoffRecovery(Box::new(message))
        } else {
            message
        };
        self.outbox.push(Outbound { to, message });
    }

    fn send_preaccept(
        &mut self,
        id: InstanceId,
        value: &Value,
        quorum: &QuorumPolicy,
        config_version: u64,
    ) {
        for voter in &quorum.voters {
            if *voter == self.id {
                continue;
            }
            self.send(
                *voter,
                Message::PreAccept {
                    id,
                    command: value.command.clone(),
                    attrs: value.attrs.clone(),
                    ballot: value.ballot,
                    quorum: quorum.clone(),
                    config_version,
                },
            );
        }
    }

    fn send_accept(
        &mut self,
        id: InstanceId,
        value: &Value,
        quorum: &QuorumPolicy,
        config_version: u64,
    ) {
        for voter in &quorum.voters {
            if *voter == self.id {
                continue;
            }
            self.send(
                *voter,
                Message::Accept {
                    id,
                    command: value.command.clone(),
                    attrs: value.attrs.clone(),
                    ballot: value.ballot,
                    quorum: quorum.clone(),
                    config_version,
                },
            );
        }
    }

    fn send_try_preaccept(
        &mut self,
        id: InstanceId,
        value: &Value,
        quorum: &QuorumPolicy,
        config_version: u64,
    ) {
        for voter in &quorum.voters {
            if *voter == self.id {
                continue;
            }
            self.send(
                *voter,
                Message::TryPreAccept {
                    id,
                    command: value.command.clone(),
                    attrs: value.attrs.clone(),
                    ballot: value.ballot,
                    quorum: quorum.clone(),
                    config_version,
                },
            );
        }
    }

    fn broadcast_commit(&mut self, id: InstanceId, value: &Value) {
        let mut recipients: BTreeSet<NodeId> = self.config.voters().clone();
        recipients.extend(self.config.staged_add().iter().copied());
        recipients.extend(self.config.staged_remove().iter().copied());
        for node in recipients {
            if node == self.id {
                continue;
            }
            self.send(
                node,
                Message::decision(id, value.clone(), self.config.version()),
            );
        }
    }

    fn insert_record(&mut self, id: InstanceId, record: Record) {
        let keys: Vec<Key> = record
            .value
            .command
            .accesses()
            .iter()
            .map(|access| access.key)
            .collect();
        self.records.insert(id, record);
        if let Some(cursor) = &mut self.delta {
            cursor.records.insert(id);
        }
        if self.indexed.insert(id) {
            for key in keys {
                self.record_index.entry(key).or_default().insert(id);
            }
        }
    }

    fn record_mut(&mut self, id: InstanceId) -> Option<&mut Record> {
        let record = self.records.get_mut(&id)?;
        if let Some(cursor) = &mut self.delta {
            cursor.records.insert(id);
        }
        Some(record)
    }

    /// Merge conflicts from pending records and the applied frontier on each key.
    /// An applied conflict still orders work proposed by a replica missing its commit.
    fn merge_attrs(&self, mut base: Attrs, command: &Command, exclude: InstanceId) -> Attrs {
        let mut candidates: BTreeSet<InstanceId> = BTreeSet::new();
        for access in command.accesses() {
            if let Some(applied) = self.applied_accesses.get(&access.key) {
                candidates.extend(applied.last_write);
                if access.mode != Mode::Read {
                    candidates.extend(&applied.subsequent_reads);
                }
            }
            let Some(ids) = self.record_index.get(&access.key) else {
                continue;
            };
            for candidate in ids {
                if *candidate == exclude || self.executed.contains(candidate) {
                    continue;
                }
                let Some(record) = self.records.get(candidate) else {
                    continue;
                };
                if Self::conflicts_on(&record.value.command, &access) {
                    candidates.insert(*candidate);
                }
            }
        }

        candidates.remove(&exclude);
        for candidate in candidates {
            base.deps.insert(candidate);
            if let Some(record) = self.records.get(&candidate) {
                base.seq = base.seq.max(record.value.attrs.seq.saturating_add(1));
            }
        }
        base
    }

    fn index_applied_accesses(&mut self, id: InstanceId, command: &Command) {
        for access in command.accesses() {
            if let std::collections::btree_map::Entry::Occupied(mut pending) =
                self.record_index.entry(access.key)
            {
                pending.get_mut().remove(&id);
                if pending.get().is_empty() {
                    pending.remove();
                }
            }
            let applied = self.applied_accesses.entry(access.key).or_default();
            if access.mode == Mode::Read {
                applied.subsequent_reads.insert(id);
            } else {
                applied.last_write = Some(id);
                applied.subsequent_reads.clear();
            }
        }
    }

    fn conflicts_on(command: &Command, access: &Access) -> bool {
        if access.mode != Mode::Read {
            command
                .accesses()
                .iter()
                .any(|candidate| candidate.key == access.key)
        } else {
            command
                .accesses()
                .iter()
                .any(|candidate| candidate.key == access.key && candidate.mode != Mode::Read)
        }
    }

    fn reply_state(&self, id: InstanceId) -> Option<ValueState> {
        self.records.get(&id).map(|record| ValueState {
            value: record.value.clone(),
            phase: match record.phase {
                Phase::Executed => Phase::Committed,
                other => other,
            },
        })
    }

    fn recovery_report(&self, id: InstanceId) -> RecoveryReport {
        RecoveryReport {
            state: self.reply_state(id),
            initial: self.acceptor.initial_votes.get(&id).cloned(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_preaccept(
        &mut self,
        from: NodeId,
        id: InstanceId,
        command: Command,
        attrs: Attrs,
        ballot: Ballot,
        quorum: QuorumPolicy,
        config_version: u64,
        now_ms: u64,
    ) {
        if from != id.proposer || ballot != Ballot::zero(from) {
            return;
        }
        if config_version != self.config.version() || !quorum.is_voter(self.id) {
            self.send(
                from,
                Message::PreAcceptReply {
                    id,
                    attrs,
                    ballot,
                    state: None,
                    config_version: self.config.version(),
                },
            );
            return;
        }

        if let Some(promised) = self.superseding_promise(id, ballot) {
            self.send(
                from,
                Message::PreAcceptReply {
                    id,
                    attrs,
                    ballot: promised,
                    state: self.reply_state(id),
                    config_version,
                },
            );
            return;
        }
        let existing = self.records.get(&id).cloned();
        let (merged, state) = match existing {
            Some(record) if matches!(record.phase, Phase::Committed | Phase::Executed) => (
                record.value.attrs.clone(),
                Some(ValueState {
                    value: record.value,
                    phase: record.phase,
                }),
            ),
            Some(record) if record.value.ballot > ballot => (
                record.value.attrs.clone(),
                Some(ValueState {
                    value: record.value,
                    phase: record.phase,
                }),
            ),
            Some(record) if record.phase == Phase::Accepted => (
                record.value.attrs.clone(),
                Some(ValueState {
                    value: record.value,
                    phase: record.phase,
                }),
            ),
            Some(record) => {
                if record.value.command != command {
                    self.violations
                        .push(format!("{id:?}: conflicting commands for one instance"));
                    (
                        record.value.attrs.clone(),
                        Some(ValueState {
                            value: record.value,
                            phase: record.phase,
                        }),
                    )
                } else {
                    // A lost reply may already have contributed to a fast decision.
                    // Retries must return the original vote after observing other commands.
                    (record.value.attrs, None)
                }
            }
            None => {
                let merged = self.merge_attrs(attrs.clone(), &command, id);
                let matched = attrs == merged;
                self.record_initial_vote(id, attrs, matched);
                let record = Record {
                    value: Value {
                        command,
                        attrs: merged.clone(),
                        ballot,
                    },
                    phase: Phase::PreAccepted,
                    quorum,
                    config_version,
                    updated_ms: now_ms,
                };
                self.insert_record(id, record);
                (merged, None)
            }
        };

        let record = self.records.get(&id).expect("record was just inserted");
        self.send(
            from,
            Message::PreAcceptReply {
                id,
                attrs: merged,
                ballot: record.value.ballot,
                state,
                config_version: self.config.version(),
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn on_preaccept_reply(
        &mut self,
        from: NodeId,
        id: InstanceId,
        attrs: Attrs,
        ballot: Ballot,
        state: Option<ValueState>,
        config_version: u64,
        now_ms: u64,
    ) {
        if config_version != self.config.version() {
            return;
        }
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        if !active.quorum.is_voter(from) {
            return;
        }
        if let Some(state) = state {
            match state.phase {
                Phase::Committed | Phase::Executed => {
                    self.commit_value(id, state.value, config_version, now_ms);
                    return;
                }
                Phase::Accepted if matches!(active.phase, ActivePhase::PreAccept { .. }) => {
                    // Somebody accepted a value while we were preaccepting.
                    // Let the recovery path pick the highest ballot instead of
                    // guessing.
                    self.defer_recovery(id, ballot.max(state.value.ballot), now_ms);
                    return;
                }
                Phase::PreAccepted | Phase::Accepted => {}
            }
        }
        if ballot > active.ballot {
            // A recovery raised the ballot. A fast commit at our lower ballot
            // could race a higher-ballot decision, so abandon the fast path.
            self.defer_recovery(id, ballot, now_ms);
            return;
        }
        if ballot != active.ballot {
            return;
        }
        let ActivePhase::PreAccept { replies, .. } = &mut self
            .active
            .get_mut(&id)
            .expect("active checked above")
            .phase
        else {
            return;
        };
        replies.insert(from, attrs);
        self.evaluate_preaccept(id, now_ms);
    }

    fn evaluate_preaccept(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        if self.superseding_promise(id, active.ballot).is_some() {
            return;
        }
        let ActivePhase::PreAccept { value, replies } = &active.phase else {
            return;
        };
        let count = replies
            .keys()
            .filter(|node| active.quorum.is_voter(**node))
            .count();
        if count < active.quorum.fast_acks {
            return;
        }
        let all_equal = replies.values().all(|attrs| attrs == &value.attrs);
        if all_equal {
            self.commit_value(id, value.clone(), active.config_version, now_ms);
        } else {
            let mut merged = Attrs {
                seq: 1,
                deps: BTreeSet::new(),
            };
            for attrs in replies.values() {
                merged.merge(attrs);
            }
            let merged = self.merge_attrs(merged, &value.command, id);
            self.begin_accept(id, value.command.clone(), merged, active.ballot, now_ms);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_accept(
        &mut self,
        from: NodeId,
        id: InstanceId,
        command: Command,
        attrs: Attrs,
        ballot: Ballot,
        quorum: QuorumPolicy,
        config_version: u64,
        now_ms: u64,
    ) {
        if config_version != self.config.version() || !quorum.is_voter(self.id) {
            self.send(
                from,
                Message::AcceptReply {
                    id,
                    accepted: false,
                    ballot,
                    state: None,
                    config_version: self.config.version(),
                },
            );
            return;
        }
        if let Some(promised) = self.superseding_promise(id, ballot) {
            self.send(
                from,
                Message::AcceptReply {
                    id,
                    accepted: false,
                    ballot: promised,
                    state: self.reply_state(id),
                    config_version,
                },
            );
            return;
        }
        let existing = self.records.get(&id).cloned();
        let reply = match existing {
            Some(record) if matches!(record.phase, Phase::Committed | Phase::Executed) => {
                Message::AcceptReply {
                    id,
                    accepted: true,
                    ballot: record.value.ballot,
                    state: Some(ValueState {
                        value: record.value,
                        phase: record.phase,
                    }),
                    config_version: self.config.version(),
                }
            }
            Some(record) if record.value.ballot > ballot => Message::AcceptReply {
                id,
                accepted: false,
                ballot: record.value.ballot,
                state: Some(ValueState {
                    value: record.value,
                    phase: record.phase,
                }),
                config_version: self.config.version(),
            },
            Some(record) if record.phase == Phase::Accepted && record.value.ballot == ballot => {
                let accepted = record.value.command == command && record.value.attrs == attrs;
                if !accepted {
                    self.violations
                        .push(format!("{id:?}: conflicting values in one accept ballot"));
                }
                Message::AcceptReply {
                    id,
                    accepted,
                    ballot,
                    state: (!accepted).then_some(ValueState {
                        value: record.value,
                        phase: Phase::Accepted,
                    }),
                    config_version,
                }
            }
            Some(mut record) => {
                if record.value.command != command {
                    self.violations
                        .push(format!("{id:?}: accept for a different command"));
                }
                record.value = Value {
                    command,
                    attrs,
                    ballot,
                };
                record.phase = Phase::Accepted;
                record.quorum = quorum;
                record.config_version = config_version;
                record.updated_ms = now_ms;
                *self.record_mut(id).expect("known acceptor record") = record;
                Message::AcceptReply {
                    id,
                    accepted: true,
                    ballot,
                    state: None,
                    config_version: self.config.version(),
                }
            }
            None => {
                let record = Record {
                    value: Value {
                        command,
                        attrs,
                        ballot,
                    },
                    phase: Phase::Accepted,
                    quorum,
                    config_version,
                    updated_ms: now_ms,
                };
                self.insert_record(id, record);
                Message::AcceptReply {
                    id,
                    accepted: true,
                    ballot,
                    state: None,
                    config_version: self.config.version(),
                }
            }
        };
        self.send(from, reply);
    }

    fn begin_accept(
        &mut self,
        id: InstanceId,
        command: Command,
        attrs: Attrs,
        ballot: Ballot,
        now_ms: u64,
    ) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        if let Some(higher) = self.superseding_promise(id, ballot) {
            self.defer_recovery(id, higher, now_ms);
            return;
        }
        let quorum = active.quorum.clone();
        let config_version = active.config_version;
        if let Some(record) = self.records.get(&id)
            && record.value.ballot > ballot
        {
            self.defer_recovery(id, record.value.ballot, now_ms);
            return;
        }
        let value = Value {
            command,
            attrs,
            ballot,
        };
        if let Some(record) = self.record_mut(id) {
            if !matches!(record.phase, Phase::Committed | Phase::Executed) {
                record.value = value.clone();
                record.phase = Phase::Accepted;
                record.quorum = quorum.clone();
                record.updated_ms = now_ms;
            }
        } else {
            let record = Record {
                value: value.clone(),
                phase: Phase::Accepted,
                quorum: quorum.clone(),
                config_version,
                updated_ms: now_ms,
            };
            self.insert_record(id, record);
        }
        let mut acks = BTreeSet::new();
        if quorum.is_voter(self.id) {
            acks.insert(self.id);
        }
        if let Some(active) = self.active.get_mut(&id) {
            active.phase = ActivePhase::Accept {
                value: value.clone(),
                acks,
            };
            active.attempts = 0;
            active.ballot = ballot;
            active.deadline_ms = now_ms + self.options.retry_ms;
        }
        self.send_accept(id, &value, &quorum, config_version);
        self.check_accept_quorum(id, now_ms);
    }

    fn check_accept_quorum(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::Accept { value, acks } = active.phase else {
            return;
        };
        if active.quorum.acked(&acks) {
            self.commit_value(id, value, active.config_version, now_ms);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_accept_reply(
        &mut self,
        from: NodeId,
        id: InstanceId,
        accepted: bool,
        ballot: Ballot,
        state: Option<ValueState>,
        config_version: u64,
        now_ms: u64,
    ) {
        if config_version != self.config.version() {
            return;
        }
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        if !active.quorum.is_voter(from) {
            return;
        }
        if self.learn_decision(id, state.as_ref(), config_version, now_ms)
            || !matches!(active.phase, ActivePhase::Accept { .. })
        {
            return;
        }
        if ballot > active.ballot {
            self.defer_recovery(id, ballot, now_ms);
            return;
        }
        if accepted
            && ballot == active.ballot
            && let Some(Active {
                phase: ActivePhase::Accept { acks, .. },
                ..
            }) = self.active.get_mut(&id)
        {
            acks.insert(from);
            self.check_accept_quorum(id, now_ms);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_try_preaccept(
        &mut self,
        from: NodeId,
        id: InstanceId,
        command: Command,
        attrs: Attrs,
        ballot: Ballot,
        quorum: QuorumPolicy,
        config_version: u64,
        now_ms: u64,
    ) {
        if config_version != self.config.version() || !quorum.is_voter(self.id) {
            self.send(
                from,
                Message::TryPreAcceptReply {
                    id,
                    attrs,
                    ballot,
                    state: None,
                    config_version: self.config.version(),
                },
            );
            return;
        }
        if let Some(promised) = self.superseding_promise(id, ballot) {
            self.send(
                from,
                Message::TryPreAcceptReply {
                    id,
                    attrs,
                    ballot: promised,
                    state: self.reply_state(id),
                    config_version,
                },
            );
            return;
        }
        let existing = self.records.get(&id).cloned();
        let (merged, state) = match existing {
            Some(record) if matches!(record.phase, Phase::Committed | Phase::Executed) => (
                record.value.attrs.clone(),
                Some(ValueState {
                    value: record.value,
                    phase: record.phase,
                }),
            ),
            Some(record) if record.phase == Phase::Accepted => (
                record.value.attrs.clone(),
                Some(ValueState {
                    value: record.value,
                    phase: record.phase,
                }),
            ),
            Some(record) if record.value.ballot > ballot => (
                record.value.attrs.clone(),
                Some(ValueState {
                    value: record.value,
                    phase: record.phase,
                }),
            ),
            Some(record) => {
                if record.value.command != command {
                    self.violations
                        .push(format!("{id:?}: try-preaccept for a different command"));
                }
                let mut base = record.value.attrs.clone();
                base.merge(&attrs);
                let merged = self.merge_attrs(base, &command, id);
                if let Some(record) = self.record_mut(id) {
                    record.value.attrs = merged.clone();
                    record.value.ballot = record.value.ballot.max(ballot);
                    record.phase = Phase::PreAccepted;
                    record.updated_ms = now_ms;
                }
                (merged, None)
            }
            None => {
                let merged = self.merge_attrs(attrs, &command, id);
                let record = Record {
                    value: Value {
                        command,
                        attrs: merged.clone(),
                        ballot,
                    },
                    phase: Phase::PreAccepted,
                    quorum,
                    config_version,
                    updated_ms: now_ms,
                };
                self.insert_record(id, record);
                (merged, None)
            }
        };
        let record = self.records.get(&id).expect("record exists");
        self.send(
            from,
            Message::TryPreAcceptReply {
                id,
                attrs: merged,
                ballot: record.value.ballot,
                state,
                config_version: self.config.version(),
            },
        );
    }

    fn begin_try_preaccept(
        &mut self,
        id: InstanceId,
        command: Command,
        attrs: Attrs,
        ballot: Ballot,
        now_ms: u64,
    ) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        if let Some(higher) = self.superseding_promise(id, ballot) {
            self.defer_recovery(id, higher, now_ms);
            return;
        }
        let attrs = self.merge_attrs(attrs, &command, id);
        let quorum = active.quorum.clone();
        let config_version = active.config_version;
        let value = Value {
            command,
            attrs: attrs.clone(),
            ballot,
        };
        if let Some(record) = self.record_mut(id) {
            if !matches!(record.phase, Phase::Committed | Phase::Executed) {
                record.value = value.clone();
                record.phase = Phase::PreAccepted;
                record.quorum = quorum.clone();
                record.updated_ms = now_ms;
            }
        } else {
            let record = Record {
                value: value.clone(),
                phase: Phase::PreAccepted,
                quorum: quorum.clone(),
                config_version,
                updated_ms: now_ms,
            };
            self.insert_record(id, record);
        }
        let mut replies = BTreeMap::new();
        if quorum.is_voter(self.id) {
            replies.insert(self.id, attrs.clone());
        }
        if let Some(active) = self.active.get_mut(&id) {
            active.phase = ActivePhase::TryPreAccept {
                value: value.clone(),
                replies,
            };
            active.attempts = 0;
            active.ballot = ballot;
            active.deadline_ms = now_ms + self.options.retry_ms;
        }
        self.send_try_preaccept(id, &value, &quorum, config_version);
        self.evaluate_try_preaccept(id, now_ms);
    }

    #[allow(clippy::too_many_arguments)]
    fn on_try_preaccept_reply(
        &mut self,
        from: NodeId,
        id: InstanceId,
        attrs: Attrs,
        ballot: Ballot,
        state: Option<ValueState>,
        config_version: u64,
        now_ms: u64,
    ) {
        if config_version != self.config.version() {
            return;
        }
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        if !active.quorum.is_voter(from) {
            return;
        }
        if self.learn_decision(id, state.as_ref(), config_version, now_ms)
            || !matches!(active.phase, ActivePhase::TryPreAccept { .. })
        {
            return;
        }
        if ballot > active.ballot {
            self.defer_recovery(id, ballot, now_ms);
            return;
        }
        if ballot != active.ballot {
            return;
        }
        if state.is_some_and(|state| state.phase == Phase::Accepted) {
            self.defer_recovery(id, ballot, now_ms);
            return;
        }
        if let Some(Active {
            phase: ActivePhase::TryPreAccept { replies, .. },
            ..
        }) = self.active.get_mut(&id)
        {
            replies.insert(from, attrs);
            self.evaluate_try_preaccept(id, now_ms);
        }
    }

    fn evaluate_try_preaccept(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        if self.superseding_promise(id, active.ballot).is_some() {
            return;
        }
        let ActivePhase::TryPreAccept { value, replies } = &active.phase else {
            return;
        };
        let count = replies
            .keys()
            .filter(|node| active.quorum.is_voter(**node))
            .count();
        if count < active.quorum.ack_required {
            return;
        }
        let mut merged = value.attrs.clone();
        for attrs in replies.values() {
            merged.merge(attrs);
        }
        let merged = self.merge_attrs(merged, &value.command, id);
        self.begin_accept(id, value.command.clone(), merged, active.ballot, now_ms);
    }

    fn on_commit(&mut self, from: NodeId, id: InstanceId, value: Value, version: u64, now_ms: u64) {
        if version == self.config.version() && self.config.is_member(from) {
            self.commit_value(id, value, version, now_ms);
        } else if version > self.config.version() {
            self.defer_successor_commit(from, id, value, version);
        }
    }

    fn commit_value(&mut self, id: InstanceId, value: Value, config_version: u64, now_ms: u64) {
        if self.record_decision(id, &value, config_version, now_ms)
            && config_version == self.config.version()
        {
            self.broadcast_commit(id, &value);
        }
        self.execute_ready(now_ms);
    }

    fn record_decision(
        &mut self,
        id: InstanceId,
        value: &Value,
        config_version: u64,
        now_ms: u64,
    ) -> bool {
        if let Some(record) = self.records.get(&id)
            && matches!(record.phase, Phase::Committed | Phase::Executed)
        {
            if record.value.command != value.command {
                self.violations
                    .push(format!("{id:?}: conflicting committed commands"));
            } else if record.value.attrs != value.attrs {
                self.violations
                    .push(format!("{id:?}: conflicting committed ordering attributes"));
            }
            return false;
        }
        if let Some(record) = self.record_mut(id) {
            record.value = value.clone();
            record.phase = Phase::Committed;
            record.config_version = config_version;
            record.updated_ms = now_ms;
        } else {
            let record = Record {
                value: value.clone(),
                phase: Phase::Committed,
                quorum: QuorumPolicy::majority(self.config.voters()),
                config_version,
                updated_ms: now_ms,
            };
            self.insert_record(id, record);
        }
        self.active.remove(&id);
        self.acceptor.initial_votes.remove(&id);
        if id.proposer == self.id {
            let counter = self.counters.entry(self.id).or_default();
            *counter = (*counter).max(id.counter);
        }
        self.execution.commit(
            id,
            value.command.clone(),
            value.attrs.seq,
            &value.attrs.deps,
        );
        true
    }

    fn retry_preaccept(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::PreAccept { value, replies } = &active.phase else {
            return;
        };
        for voter in &active.quorum.voters {
            if *voter == self.id {
                continue;
            }
            if replies.contains_key(voter) {
                continue;
            }
            self.send(
                *voter,
                Message::PreAccept {
                    id,
                    command: value.command.clone(),
                    attrs: value.attrs.clone(),
                    ballot: active.ballot,
                    quorum: active.quorum.clone(),
                    config_version: active.config_version,
                },
            );
        }
        if let Some(active) = self.active.get_mut(&id) {
            active.attempts += 1;
            active.deadline_ms = now_ms + self.options.retry_ms;
        }
    }

    fn retry_accept(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::Accept { value, .. } = &active.phase else {
            return;
        };
        self.send_accept(id, value, &active.quorum, active.config_version);
        if let Some(active) = self.active.get_mut(&id) {
            active.attempts += 1;
            active.deadline_ms = now_ms + self.options.retry_ms;
        }
    }

    fn retry_try_preaccept(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::TryPreAccept { value, .. } = &active.phase else {
            return;
        };
        self.send_try_preaccept(id, value, &active.quorum, active.config_version);
        if let Some(active) = self.active.get_mut(&id) {
            active.attempts += 1;
            active.deadline_ms = now_ms + self.options.retry_ms;
        }
    }

    fn execute_ready(&mut self, now_ms: u64) {
        loop {
            let batches = self.execution.ready_batches_for(self.id);
            if batches.is_empty() {
                return;
            }
            if batches.len() > 1
                && self.machine.supports_parallel()
                && !batches.iter().flatten().any(|id| {
                    self.records
                        .get(id)
                        .map(|record| record.value.command.is_membership())
                        .unwrap_or(false)
                })
            {
                self.execute_batches_parallel(batches, now_ms);
            } else {
                for batch in batches {
                    for id in batch {
                        self.execute_instance(id, now_ms);
                    }
                }
            }
        }
    }

    fn execute_batches_parallel(&mut self, batches: Vec<Vec<InstanceId>>, now_ms: u64)
    where
        S: Send + Sync,
    {
        let commands: Vec<Vec<(InstanceId, Command)>> = batches
            .iter()
            .map(|batch| {
                batch
                    .iter()
                    .filter_map(|id| {
                        self.execution
                            .command(*id)
                            .cloned()
                            .map(|command| (*id, command))
                    })
                    .collect()
            })
            .collect();
        let results: Vec<(Vec<InstanceId>, S)> = commands
            .into_par_iter()
            .map(|commands| {
                let mut machine = self
                    .machine
                    .fork_batch()
                    .expect("supports_parallel implies fork_batch");
                for (id, command) in &commands {
                    machine.apply(*id, command);
                }
                (commands.iter().map(|(id, _)| *id).collect(), machine)
            })
            .collect();
        for (batch, machine) in results {
            self.machine.merge_batch(machine);
            for id in batch {
                self.finish_instance(id, now_ms);
            }
        }
    }

    fn execute_instance(&mut self, id: InstanceId, now_ms: u64) {
        if self.executed.contains(&id) {
            return;
        }
        let Some(record) = self.records.get(&id) else {
            return;
        };
        let command = record.value.command.clone();
        self.apply_membership(id, &command);
        self.machine.apply(id, &command);
        self.index_applied_accesses(id, &command);
        self.mark_instance_executed(id, now_ms);
    }

    fn finish_instance(&mut self, id: InstanceId, now_ms: u64) {
        if self.executed.contains(&id) {
            return;
        }
        let Some(record) = self.records.get(&id) else {
            return;
        };
        let command = record.value.command.clone();
        self.apply_membership(id, &command);
        self.index_applied_accesses(id, &command);
        self.mark_instance_executed(id, now_ms);
    }

    fn apply_membership(&mut self, id: InstanceId, command: &Command) {
        if let Some(change) = command.membership() {
            if let Err(error) = self.config.apply(change) {
                self.violations
                    .push(format!("{id:?}: membership apply failed: {error}"));
            }
            // Proposals that used the old configuration cannot be counted
            // against the new quorum. They stay in the log and can recover
            // under their recorded quorum.
            let version = self.config.version();
            self.active
                .retain(|_, active| active.config_version == version);
        }
    }

    fn mark_instance_executed(&mut self, id: InstanceId, now_ms: u64) {
        if let Some(record) = self.record_mut(id) {
            record.phase = Phase::Executed;
            record.updated_ms = now_ms;
        }
        self.executed.insert(id);
        self.execution.mark_executed(id);
        self.executed_order.push(id);
        self.active.remove(&id);
    }
}

impl<S: StateMachine + Default> Replica<S> {
    pub fn from_snapshot(id: NodeId, snapshot: Snapshot, options: Options) -> Self {
        let mut replica = Self::new(id, snapshot.config, S::default(), options);
        replica.counters = snapshot.counters;
        for (instance, mut record) in snapshot.records {
            // Recovery timers use this process's monotonic clock.
            record.updated_ms = 0;
            if instance.proposer == id {
                let counter = replica.counters.entry(id).or_default();
                *counter = (*counter).max(instance.counter);
            }
            replica.insert_record(instance, record);
        }
        replica.executed = snapshot.executed_order.iter().copied().collect();
        replica.executed_order = snapshot.executed_order;
        for instance in replica.executed_order.clone() {
            replica.execution.mark_executed(instance);
            let Some(record) = replica.records.get(&instance) else {
                replica.violations.push(format!(
                    "{instance:?}: executed snapshot entry has no record"
                ));
                continue;
            };
            let command = record.value.command.clone();
            replica.machine.apply(instance, &command);
            replica.index_applied_accesses(instance, &command);
            if let Some(record) = replica.records.get_mut(&instance) {
                record.phase = Phase::Executed;
            }
        }
        // Seed the executed set before building the pending graph. Rebuilding
        // the history as live SCCs and then removing it repeatedly scans edges
        // that cannot participate in another decision.
        for (&instance, record) in &replica.records {
            if !replica.executed.contains(&instance)
                && matches!(record.phase, Phase::Committed | Phase::Executed)
            {
                replica.execution.commit(
                    instance,
                    record.value.command.clone(),
                    record.value.attrs.seq,
                    &record.value.attrs.deps,
                );
            }
        }
        replica.machine.reconcile_membership(&replica.config);
        replica
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct ParallelProbe {
        seen: BTreeSet<InstanceId>,
        current: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        max: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl StateMachine for ParallelProbe {
        fn apply(&mut self, instance: InstanceId, _command: &Command) {
            use std::sync::atomic::Ordering;
            let current = self.current.fetch_add(1, Ordering::SeqCst) + 1;
            self.max.fetch_max(current, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(20));
            self.seen.insert(instance);
            self.current.fetch_sub(1, Ordering::SeqCst);
        }

        fn supports_parallel(&self) -> bool {
            true
        }

        fn fork_batch(&self) -> Option<Self> {
            Some(self.clone())
        }

        fn merge_batch(&mut self, other: Self) {
            self.seen.extend(other.seen);
        }
    }

    #[test]
    fn independent_sccs_run_in_parallel() {
        let node = NodeId::derive("parallel-probe");
        let voters = BTreeSet::from([node]);
        let config = ClusterConfig::bootstrap(voters.iter().copied());
        let instance = |counter| InstanceId {
            proposer: node,
            counter,
        };
        let command = |value: f64, tensor: u128| Command::Publish {
            key: plait_core::TensorKey::new(plait_core::TensorId(tensor), plait_core::ShardId(0)),
            version: 1,
            values: vec![value],
        };
        let records = vec![
            (
                instance(1),
                Record {
                    value: Value {
                        command: command(1.0, 1),
                        attrs: Attrs::new(1, BTreeSet::new()),
                        ballot: Ballot::zero(node),
                    },
                    phase: Phase::Committed,
                    quorum: QuorumPolicy::majority(&voters),
                    config_version: 0,
                    updated_ms: 1,
                },
            ),
            (
                instance(2),
                Record {
                    value: Value {
                        command: command(2.0, 2),
                        attrs: Attrs::new(2, BTreeSet::new()),
                        ballot: Ballot::zero(node),
                    },
                    phase: Phase::Committed,
                    quorum: QuorumPolicy::majority(&voters),
                    config_version: 0,
                    updated_ms: 1,
                },
            ),
        ];
        let mut replica: Replica<ParallelProbe> = Replica::from_snapshot(
            node,
            Snapshot {
                config,
                counters: BTreeMap::new(),
                records,
                executed_order: Vec::new(),
            },
            Options::default(),
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("test pool");
        pool.install(|| replica.execute_ready(2));
        assert_eq!(replica.executed_count(), 2);
        assert!(
            replica
                .machine()
                .max
                .load(std::sync::atomic::Ordering::SeqCst)
                >= 2,
            "independent SCCs should overlap"
        );
    }

    #[test]
    fn fast_quorum_intersects_majority() {
        for n in 1usize..=9 {
            let voters: BTreeSet<NodeId> = (0..n)
                .map(|index| NodeId::derive(&format!("quorum-{index}")))
                .collect();
            let quorum = QuorumPolicy::majority(&voters);
            assert!(quorum.fast_acks + quorum.ack_required > n);
        }
    }
}
