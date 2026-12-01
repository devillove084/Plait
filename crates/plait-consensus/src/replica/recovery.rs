//! Recover accepted values and validate possible initial fast decisions.

use std::collections::{BTreeMap, BTreeSet};

use plait_core::{Command, NodeId, QuorumPolicy};

use crate::types::{
    Attrs, Ballot, InstanceId, Message, Phase, Record, RecoveryReport, ValidationConflicts, Value,
    ValueState,
};

use super::{Active, ActivePhase, Replica, StateMachine};

impl<S: StateMachine> Replica<S> {
    pub(super) fn on_recover(
        &mut self,
        from: NodeId,
        id: InstanceId,
        ballot: Ballot,
        config_version: u64,
    ) {
        if ballot == Ballot::zero(from) {
            self.reply_with_decision(from, id);
            return;
        }
        if ballot.node != from
            || ballot.round == 0
            || config_version != self.config.version()
            || !self.config.is_voter(from)
            || !self.config.is_member(self.id)
        {
            return;
        }
        let state = self.reply_state(id);
        let mut promised = ballot;
        if let Some(previous) = self.superseding_promise(id, ballot) {
            promised = previous;
        }
        if let Some(state) = &state {
            promised = promised.max(state.value.ballot);
        }
        if promised == ballot {
            self.record_recovery_promise(id, ballot);
        }
        let report = RecoveryReport {
            state,
            initial: self.acceptor.initial_votes.get(&id).cloned(),
        };
        self.send(
            from,
            Message::RecoveryVote {
                id,
                ballot,
                promised,
                report,
                config_version,
            },
        );
    }

    pub(super) fn defer_recovery(&mut self, id: InstanceId, floor: Ballot, now_ms: u64) {
        let delay = self
            .options
            .retry_ms
            .saturating_add(self.recovery_jitter(id));
        let Some(active) = self.active.get_mut(&id) else {
            return;
        };
        if let ActivePhase::RecoveryBackoff { floor: known } = &mut active.phase {
            *known = (*known).max(floor);
            return;
        }
        // Stop counting votes from this ballot. Sending another Prepare from
        // a rejection handler immediately can livelock competing proposers.
        active.phase = ActivePhase::RecoveryBackoff { floor };
        active.deadline_ms = now_ms.saturating_add(delay);
    }

    pub(super) fn start_recovery(&mut self, id: InstanceId, now_ms: u64) {
        let record = self.records.get(&id);
        if record.is_some_and(|record| matches!(record.phase, Phase::Committed | Phase::Executed)) {
            return;
        }
        let (quorum, config_version, prior_ballot) = match (self.active.get(&id), record) {
            (Some(active), _) => {
                let floor = match active.phase {
                    ActivePhase::Recover { .. } => return,
                    ActivePhase::RecoveryBackoff { floor } => active.ballot.max(floor),
                    _ => active.ballot,
                };
                (active.quorum.clone(), active.config_version, floor)
            }
            (None, Some(record)) => (
                record.quorum.clone(),
                record.config_version,
                record.value.ballot,
            ),
            (None, None) => return,
        };
        let floor = record.map_or(prior_ballot, |record| prior_ballot.max(record.value.ballot));
        self.begin_recovery(id, quorum, config_version, floor, now_ms);
    }

    pub(super) fn reply_with_decision(&mut self, from: NodeId, id: InstanceId) {
        let state = self
            .reply_state(id)
            .filter(|state| state.phase == Phase::Committed);
        let config_version = if state.is_some() {
            self.records[&id].config_version
        } else {
            self.config.version()
        };
        self.send(
            from,
            Message::RecoverReply {
                id,
                state,
                config_version,
            },
        );
    }

    pub(super) fn on_handoff_lookup(&mut self, from: NodeId, id: InstanceId, version: u64) {
        let Some(record) = self.records.get(&id) else {
            return;
        };
        if matches!(record.phase, Phase::Committed | Phase::Executed) {
            self.reply_with_decision(from, id);
        } else if record.config_version == version {
            self.send(
                from,
                Message::HandoffHint {
                    id,
                    command: record.value.command.clone(),
                    ballot: record.value.ballot,
                    config_version: version,
                },
            );
        }
    }

    pub(super) fn on_handoff_hint(
        &mut self,
        id: InstanceId,
        command: &Command,
        floor: Ballot,
        config_version: u64,
        now_ms: u64,
    ) {
        if self.records.contains_key(&id)
            || self.active.contains_key(&id)
            || self.executed.contains(&id)
        {
            return;
        }
        let Ok(quorum) = self.config.quorum_for(command) else {
            return;
        };
        // The hint supplies the quorum and starting round but no local value.
        // Only the prepare replies can supply a value to the recovery ballot.
        self.begin_recovery(id, quorum, config_version, floor, now_ms);
    }

    fn begin_recovery(
        &mut self,
        id: InstanceId,
        quorum: QuorumPolicy,
        config_version: u64,
        floor: Ballot,
        now_ms: u64,
    ) {
        if config_version != self.config.version() || !self.config.is_voter(self.id) {
            return;
        }
        let ballot = self
            .superseding_promise(id, floor)
            .unwrap_or(floor)
            .next(self.id);
        let mut replies = BTreeMap::new();
        if quorum.is_voter(self.id) {
            self.record_recovery_promise(id, ballot);
            replies.insert(self.id, self.recovery_report(id));
        }
        self.active.insert(
            id,
            Active {
                quorum: quorum.clone(),
                config_version,
                ballot,
                phase: ActivePhase::Recover {
                    retry_floor: ballot,
                    replies,
                },
                deadline_ms: now_ms + self.options.retry_ms,
                attempts: 0,
            },
        );
        for voter in &quorum.voters {
            if *voter == self.id {
                continue;
            }
            self.send(
                *voter,
                Message::Recover {
                    id,
                    ballot,
                    config_version,
                },
            );
        }
        self.evaluate_recovery(id, now_ms);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn on_recovery_vote(
        &mut self,
        from: NodeId,
        id: InstanceId,
        ballot: Ballot,
        promised: Ballot,
        report: RecoveryReport,
        config_version: u64,
        now_ms: u64,
    ) {
        if config_version != self.config.version() {
            return;
        }
        let Some(active) = self.active.get(&id).cloned() else {
            if self.config.is_voter(from) && self.execution.is_unresolved(id) {
                self.learn_decision(id, report.state.as_ref(), config_version, now_ms);
            }
            return;
        };
        if !active.quorum.is_voter(from) || config_version != active.config_version {
            return;
        }
        if self.learn_decision(id, report.state.as_ref(), config_version, now_ms)
            || ballot != active.ballot
        {
            return;
        }
        let Some(Active {
            phase:
                ActivePhase::Recover {
                    retry_floor,
                    replies,
                },
            ..
        }) = self.active.get_mut(&id)
        else {
            return;
        };
        if promised != ballot {
            *retry_floor = (*retry_floor).max(promised);
            return;
        }
        if let (Some(initial), Some(state)) = (&report.initial, &report.state)
            && state.phase == Phase::PreAccepted
            && state.value.ballot == Ballot::zero(id.proposer)
            && initial.matched != (state.value.attrs == initial.attrs)
        {
            self.violations.push(format!(
                "{id:?}: inconsistent initial vote in recovery reply from {from}"
            ));
            return;
        }
        replies.insert(from, report);
        self.evaluate_recovery(id, now_ms);
    }

    pub(super) fn learn_decision(
        &mut self,
        id: InstanceId,
        state: Option<&ValueState>,
        config_version: u64,
        now_ms: u64,
    ) -> bool {
        let Some(state) = state else {
            return false;
        };
        if !matches!(state.phase, Phase::Committed | Phase::Executed) {
            return false;
        }
        self.commit_value(id, state.value.clone(), config_version, now_ms);
        true
    }

    fn evaluate_recovery(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::Recover { replies, .. } = &active.phase else {
            return;
        };
        let ballot = active.ballot;
        if self.superseding_promise(id, ballot).is_some() {
            return;
        }
        let count = replies
            .keys()
            .filter(|node| active.quorum.is_voter(**node))
            .count();
        if count < active.quorum.ack_required {
            return;
        }

        let mut accepted = Vec::new();
        let mut command = None;
        let mut merged = Attrs::new(1, BTreeSet::new());
        for state in replies.values().filter_map(|report| report.state.as_ref()) {
            match state.phase {
                Phase::Committed | Phase::Executed => {
                    self.commit_value(id, state.value.clone(), active.config_version, now_ms);
                    return;
                }
                Phase::Accepted => accepted.push(&state.value),
                Phase::PreAccepted => {
                    if command
                        .as_ref()
                        .is_some_and(|known| known != &state.value.command)
                    {
                        self.violations.push(format!(
                            "{id:?}: inconsistent proposals reported during recovery"
                        ));
                        return;
                    }
                    command.get_or_insert_with(|| state.value.command.clone());
                    merged.merge(&state.value.attrs);
                }
            }
        }

        if let Some(value) = accepted.iter().copied().max_by_key(|value| value.ballot) {
            if accepted
                .iter()
                .any(|other| other.ballot == value.ballot && *other != value)
            {
                self.violations.push(format!(
                    "{id:?}: recovery found different values at one accepted ballot"
                ));
                return;
            }
            self.begin_accept(
                id,
                value.command.clone(),
                value.attrs.clone(),
                ballot,
                now_ms,
            );
            return;
        }
        let Some(command) = command else {
            self.active.remove(&id);
            return;
        };

        // The instance owner has promised this round and would have reported
        // a prior decision. It can no longer finish the original fast path.
        if replies.contains_key(&id.proposer) {
            self.begin_try_preaccept(id, command, merged, ballot, now_ms);
            return;
        }

        let required = (count + active.quorum.fast_acks)
            .saturating_sub(active.quorum.voters.len())
            .max(1);
        let mut original = None;
        let mut matching = 0;
        let mut unknown = 0;
        for report in replies.values() {
            if let Some(initial) = &report.initial {
                let attrs = original.get_or_insert(&initial.attrs);
                if *attrs != &initial.attrs {
                    self.violations
                        .push(format!("{id:?}: inconsistent original recovery attributes"));
                    return;
                }
                matching += usize::from(initial.matched);
            } else if report.state.is_some() {
                // A historical or transferred record cannot attest its initial vote.
                unknown += 1;
            }
        }
        if matching + unknown < required {
            self.begin_try_preaccept(id, command, merged, ballot, now_ms);
        } else if matching >= required
            && let Some(attrs) = original
        {
            let value = Value {
                command,
                attrs: attrs.clone(),
                ballot,
            };
            self.begin_validation(
                id,
                value,
                replies.keys().copied().collect(),
                matching == required && unknown == 0,
                now_ms,
            );
        }
    }

    pub(super) fn on_validate_recovery(
        &mut self,
        from: NodeId,
        id: InstanceId,
        value: Value,
        quorum: QuorumPolicy,
        config_version: u64,
        now_ms: u64,
    ) {
        let ballot = value.ballot;
        if ballot.node != from
            || config_version != self.config.version()
            || !self.config.is_voter(from)
        {
            return;
        }
        if let Some(state) = self.reply_state(id)
            && state.phase == Phase::Committed
        {
            self.send(
                from,
                Message::decision(id, state.value, self.records[&id].config_version),
            );
        } else if let Some(conflicts) =
            self.validate_recovery(id, &value, quorum, config_version, now_ms)
        {
            self.send(
                from,
                Message::RecoveryValidation {
                    id,
                    ballot,
                    conflicts,
                    config_version,
                },
            );
        }
    }

    pub(super) fn on_recovery_validation(
        &mut self,
        from: NodeId,
        id: InstanceId,
        ballot: Ballot,
        conflicts: ValidationConflicts,
        config_version: u64,
        now_ms: u64,
    ) {
        if let Some(active) = self.active.get_mut(&id)
            && active.ballot == ballot
            && active.config_version == config_version
            && let ActivePhase::Validate {
                voters, replies, ..
            } = &mut active.phase
            && voters.contains(&from)
        {
            replies.entry(from).or_insert(conflicts);
            self.evaluate_validation(id, now_ms);
        }
    }

    fn validate_recovery(
        &mut self,
        id: InstanceId,
        value: &Value,
        quorum: QuorumPolicy,
        config_version: u64,
        now_ms: u64,
    ) -> Option<ValidationConflicts> {
        if config_version != self.config.version()
            || self.acceptor.promises.get(&id) != Some(&value.ballot)
            || !quorum.is_voter(self.id)
            || self.config.quorum_for(&value.command).ok().as_ref() != Some(&quorum)
        {
            return None;
        }
        if let Some(record) = self.records.get(&id) {
            if record.value.command != value.command || record.value.ballot > value.ballot {
                return None;
            }
            if self
                .acceptor
                .initial_votes
                .get(&id)
                .is_some_and(|initial| initial.attrs != value.attrs)
            {
                return None;
            }
        } else {
            // Register the candidate for subsequent conflict detection without
            // claiming that this voter took part in its original ballot.
            self.record_initial_vote(id, value.attrs.clone(), false);
            self.insert_record(
                id,
                Record {
                    value: value.clone(),
                    phase: Phase::PreAccepted,
                    quorum,
                    config_version,
                    updated_ms: now_ms,
                },
            );
        }
        let accesses = value.command.accesses();
        let mut conflicts = ValidationConflicts::default();
        if accesses.is_empty() {
            return Some(conflicts);
        }
        for (other_id, other) in &self.records {
            if *other_id == id
                || value.attrs.deps.contains(other_id)
                || !accesses
                    .iter()
                    .any(|access| Self::conflicts_on(&other.value.command, access))
            {
                continue;
            }
            if matches!(other.phase, Phase::Committed | Phase::Executed) {
                if !other.value.attrs.deps.contains(&id) {
                    conflicts.committed.insert(*other_id);
                }
            } else {
                let initial = self.acceptor.initial_votes.get(other_id);
                if initial.is_none_or(|vote| !vote.attrs.deps.contains(&id)) {
                    conflicts.pending.insert(*other_id, initial.is_some());
                }
            }
        }
        Some(conflicts)
    }

    fn begin_validation(
        &mut self,
        id: InstanceId,
        value: Value,
        voters: BTreeSet<NodeId>,
        outside_voters_required: bool,
        now_ms: u64,
    ) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let mut replies = BTreeMap::new();
        if voters.contains(&self.id)
            && let Some(conflicts) = self.validate_recovery(
                id,
                &value,
                active.quorum.clone(),
                active.config_version,
                now_ms,
            )
        {
            replies.insert(self.id, conflicts);
        }
        let current = self.active.get_mut(&id).expect("recovery is active");
        current.phase = ActivePhase::Validate {
            value,
            voters,
            replies,
            outside_voters_required,
        };
        current.attempts = 0;
        self.retry_validation(id, now_ms);
    }

    pub(super) fn needs_decision(&self, id: InstanceId) -> bool {
        self.active.contains_key(&id) || self.execution.is_unresolved(id)
            || (!self.executed.contains(&id) && self.installed_handoff().is_some_and(|plan|
                plan.cut().instances().contains(&id)
            ))
            || self.active.values().any(|active| {
                matches!(&active.phase, ActivePhase::Validate { replies, .. } if replies.values().any(|conflicts|
                    conflicts.pending.contains_key(&id) || conflicts.committed.contains(&id)
                ))
            })
    }

    fn evaluate_validation(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::Validate {
            value,
            voters,
            replies,
            outside_voters_required,
        } = &active.phase
        else {
            return;
        };
        if replies.len() != voters.len() || self.superseding_promise(id, active.ballot).is_some() {
            return;
        }
        let mut attrs = value.attrs.clone();
        let accesses = value.command.accesses();
        let mut blocked = false;
        for conflicts in replies.values() {
            for other in conflicts.committed.iter().chain(conflicts.pending.keys()) {
                let record = self.records.get(other);
                let invalidates_candidate = if let Some(record) = record
                    && matches!(record.phase, Phase::Committed | Phase::Executed)
                {
                    !record.value.attrs.deps.contains(&id)
                        && accesses
                            .iter()
                            .any(|access| Self::conflicts_on(&record.value.command, access))
                } else if *outside_voters_required
                    && conflicts.pending.get(other) == Some(&true)
                    && !voters.contains(&other.proposer)
                {
                    // Every voter outside the prepare quorum would have had
                    // to support the fast decision. This conflicting owner
                    // had neither an incoming nor an outgoing dependency.
                    true
                } else {
                    blocked = true;
                    false
                };
                if invalidates_candidate {
                    attrs.deps.insert(*other);
                    if let Some(record) = record {
                        attrs.seq = attrs.seq.max(record.value.attrs.seq.saturating_add(1));
                    }
                }
            }
        }
        if attrs != value.attrs {
            // The conflicting observation ruled out the original fast
            // decision. Discover dependencies again with the full payload.
            self.begin_try_preaccept(id, value.command.clone(), attrs, active.ballot, now_ms);
        } else if !blocked {
            self.begin_accept(id, value.command.clone(), attrs, active.ballot, now_ms);
        }
    }

    pub(super) fn retry_validation(&mut self, id: InstanceId, now_ms: u64) {
        self.evaluate_validation(id, now_ms);
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::Validate {
            value,
            voters,
            replies,
            ..
        } = &active.phase
        else {
            return;
        };
        if self.superseding_promise(id, active.ballot).is_some()
            || (replies.len() != voters.len()
                && active.attempts > self.options.retries_before_recovery)
        {
            self.start_recovery(id, now_ms);
            return;
        }
        for &voter in voters {
            if voter != self.id && !replies.contains_key(&voter) {
                self.send(
                    voter,
                    Message::ValidateRecovery {
                        id,
                        value: value.clone(),
                        quorum: active.quorum.clone(),
                        config_version: active.config_version,
                    },
                );
            }
        }
        let pending: BTreeSet<_> = replies
            .values()
            .flat_map(|conflicts| conflicts.pending.keys().chain(&conflicts.committed))
            .filter(|other| {
                !self.records.get(other).is_some_and(|record| {
                    matches!(record.phase, Phase::Committed | Phase::Executed)
                })
            })
            .copied()
            .collect();
        for other in pending {
            for &voter in &active.quorum.voters {
                self.send(
                    voter,
                    Message::Recover {
                        id: other,
                        ballot: Ballot::zero(self.id),
                        config_version: active.config_version,
                    },
                );
            }
        }
        if let Some(active) = self.active.get_mut(&id) {
            active.deadline_ms = now_ms + self.options.retry_ms;
            active.attempts = active.attempts.saturating_add(1);
        }
    }

    pub(super) fn retry_recover(&mut self, id: InstanceId, now_ms: u64) {
        let Some(active) = self.active.get(&id).cloned() else {
            return;
        };
        let ActivePhase::Recover { retry_floor, .. } = active.phase else {
            return;
        };
        let floor = self
            .superseding_promise(id, retry_floor)
            .unwrap_or(retry_floor);
        let ballot = floor.next(self.id);
        let mut replies = BTreeMap::new();
        if active.quorum.is_voter(self.id) {
            self.record_recovery_promise(id, ballot);
            replies.insert(self.id, self.recovery_report(id));
        }
        if let Some(active) = self.active.get_mut(&id) {
            active.ballot = ballot;
            active.phase = ActivePhase::Recover {
                retry_floor: ballot,
                replies,
            };
        }
        for voter in &active.quorum.voters {
            if *voter == self.id {
                continue;
            }
            self.send(
                *voter,
                Message::Recover {
                    id,
                    ballot,
                    config_version: active.config_version,
                },
            );
        }
        if let Some(active) = self.active.get_mut(&id) {
            active.deadline_ms = now_ms + self.options.retry_ms;
            active.attempts += 1;
        }
    }
}
