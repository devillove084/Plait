use std::collections::BTreeMap;

use plait_core::{Key, Mode, NodeId};
use sha2::{Digest, Sha256};

use crate::handoff::{
    HandoffError, HandoffPlan, HandoffReady, HandoffState, SuccessorCertificate, hash_value,
};
use crate::{AcceptorState, InstanceId, Message, Phase, Value};

use super::{Replica, StateMachine};

impl<S: StateMachine> Replica<S> {
    /// Install a certified successor on a voter with the same frozen history.
    /// A journaled voter must publish the replacement checkpoint before serving.
    pub fn activate_handoff(
        &mut self,
        certificate: &SuccessorCertificate,
    ) -> Result<bool, HandoffError> {
        if !certificate.successor().is_voter(self.id) {
            return Err(HandoffError::NotSuccessorVoter(self.id));
        }
        let ready = self
            .handoff
            .as_ref()
            .and_then(|seal| seal.ready.as_ref())
            .ok_or(HandoffError::LocalReadinessRequired)?;
        if !certificate.matches(ready) || !certificate.has_quorum() {
            return Err(HandoffError::MismatchedReadiness);
        }
        let version = self.config.version();
        if version == certificate.successor().version() {
            return Ok(false);
        }
        if !self.handoff_frozen()
            || version.checked_add(1) != Some(certificate.successor().version())
        {
            return Err(HandoffError::ConfigurationChanged);
        }

        let seal = self.handoff.as_mut().expect("a frozen replica has a seal");
        seal.activated = Some(certificate.clone());
        let queued = std::mem::take(&mut seal.successor_commits);
        // The certified history covers every old decision. Uncommitted records
        // outside the cut must not become dependencies of successor proposals.
        self.records.retain(|id, _| self.executed.contains(id));
        self.indexed.retain(|id| self.executed.contains(id));
        self.record_index.retain(|_, ids| {
            ids.retain(|id| self.executed.contains(id));
            !ids.is_empty()
        });
        self.acceptor = AcceptorState::default();
        self.outbox.clear();
        self.config = certificate.successor().clone();
        self.machine.reconcile_membership(&self.config);
        if let Some(cursor) = &mut self.delta {
            cursor.records.retain(|id| self.records.contains_key(id));
            cursor.initial_votes.clear();
            cursor.promises.clear();
            cursor.checkpoint_required = true;
        }
        let version = self.config.version();
        for (id, value) in queued {
            self.commit_value(id, value, version, self.clock_ms);
        }
        Ok(true)
    }

    pub(super) fn defer_successor_commit(
        &mut self,
        from: NodeId,
        id: InstanceId,
        value: Value,
        version: u64,
    ) {
        let Some(plan) = self.installed_handoff() else {
            return;
        };
        if plan.version().checked_add(1) != Some(version)
            || plan.removed_voter() == from
            || !self.config.is_voter(from)
        {
            return;
        }
        let seal = self.handoff.as_mut().expect("installed handoff has a seal");
        if let std::collections::btree_map::Entry::Vacant(entry) = seal.successor_commits.entry(id)
        {
            entry.insert(value);
            self.mark_handoff_changed();
        }
    }

    pub(super) fn serve_previous_handoff_read(&mut self, from: NodeId, message: &Message) {
        if !matches!(
            message,
            Message::Recover { .. } | Message::HandoffLookup { .. }
        ) || !self.config.is_voter(from)
        {
            return;
        }
        let Some((id, version)) = message.handoff_recovery_scope(from) else {
            return;
        };
        let Some(seal) = &self.handoff else {
            return;
        };
        if self.config.version() > version
            && seal.activated.is_some()
            && seal.chosen.as_ref().is_some_and(|chosen| {
                chosen.plan().version() == version && chosen.plan().cut().instances().contains(&id)
            })
            && self.executed.contains(&id)
        {
            self.reply_with_decision(from, id);
        }
    }

    /// Freeze the recovered old history and issue a receipt for the successor.
    /// A sealed voter can still answer read-only lookups after this point.
    pub fn mark_handoff_ready(&mut self) -> Result<HandoffReady, HandoffError> {
        let plan = self
            .installed_handoff()
            .ok_or(HandoffError::PlanNotInstalled)?;
        if let Some(ready) = self.handoff.as_ref().and_then(|seal| seal.ready.as_ref()) {
            return Ok(ready.clone());
        }
        let ready = self.readiness_for(plan)?;
        self.active.clear();
        self.handoff
            .as_mut()
            .expect("installed handoff has a seal")
            .ready = Some(ready.clone());
        self.mark_handoff_changed();
        Ok(ready)
    }

    /// Restore this voter's own handoff evidence before starting journal tracking or receiving messages.
    pub fn restore_handoff_state(&mut self, state: HandoffState) -> Result<(), HandoffError> {
        if self.delta.is_some() || self.handoff.is_some() || !self.active.is_empty() {
            return Err(HandoffError::InvalidHistory);
        }
        state.validate_restored(self.id, &self.config)?;
        if let Some(ready) = &state.ready {
            let plan = state
                .chosen
                .as_ref()
                .ok_or(HandoffError::InvalidHistory)?
                .plan();
            if state.activated.is_none() && &self.readiness_for(plan)? != ready {
                return Err(HandoffError::InvalidHistory);
            }
            if !plan.cut().instances().is_subset(&self.executed) {
                return Err(HandoffError::InvalidHistory);
            }
        }
        self.handoff = Some(state);
        Ok(())
    }

    fn readiness_for(&self, plan: &HandoffPlan) -> Result<HandoffReady, HandoffError> {
        let successor = plan.successor(&self.config)?;
        if !successor.is_voter(self.id) {
            return Err(HandoffError::NotSuccessorVoter(self.id));
        }
        if !plan.cut().instances().is_subset(&self.executed) || !self.execution.is_empty() {
            return Err(HandoffError::CutIncomplete);
        }
        Ok(HandoffReady {
            voter: self.id,
            plan: plan.digest()?,
            successor,
            history: self.handoff_history()?,
        })
    }

    pub(super) fn handoff_frozen(&self) -> bool {
        self.epoch_sealed()
            && self
                .handoff
                .as_ref()
                .is_some_and(|seal| seal.ready.is_some())
    }

    fn handoff_history(&self) -> Result<[u8; 32], HandoffError> {
        if !self.violations.is_empty() || self.executed_order.len() != self.executed.len() {
            return Err(HandoffError::InvalidHistory);
        }
        let mut digest = Sha256::new_with_prefix(b"plait-handoff-history-v1");
        hash_value(&mut digest, &self.config)?;
        hash_value(&mut digest, &(self.executed.len() as u64))?;
        for id in &self.executed {
            let record = self
                .records
                .get(id)
                .filter(|record| record.phase == Phase::Executed)
                .ok_or(HandoffError::InvalidHistory)?;
            hash_value(
                &mut digest,
                &(id, &record.value.command, &record.value.attrs),
            )?;
        }

        // Only the order of conflicting accesses affects replay. Normalize
        // consecutive readers so independent operations can execute in either
        // order on different replicas.
        let mut per_key = BTreeMap::<Key, Vec<(bool, InstanceId)>>::new();
        for &id in &self.executed_order {
            let record = self.records.get(&id).ok_or(HandoffError::InvalidHistory)?;
            let mut modes = BTreeMap::new();
            for access in record.value.command.accesses() {
                *modes.entry(access.key).or_insert(false) |= access.mode != Mode::Read;
            }
            for (key, write) in modes {
                per_key.entry(key).or_default().push((write, id));
            }
        }
        for (key, mut accesses) in per_key {
            for reads in accesses.chunk_by_mut(|left, right| !left.0 && !right.0) {
                if !reads[0].0 {
                    reads.sort_unstable_by_key(|(_, id)| *id);
                }
            }
            hash_value(&mut digest, &(key, accesses))?;
        }
        Ok(digest.finalize().into())
    }
}

#[cfg(test)]
mod tests {
    use plait_core::{ClusterConfig, Command, ShardId, TensorId, TensorKey};

    use crate::{Attrs, Ballot, Options, Replica, StateMachine, Value};

    use super::{InstanceId, NodeId};

    #[derive(Default)]
    struct Sink;

    impl StateMachine for Sink {
        fn apply(&mut self, _id: InstanceId, _command: &Command) {}
    }

    fn history(order: [u64; 3]) -> [u8; 32] {
        let node = NodeId::derive("handoff-history-replay");
        let mut replica = Replica::new(
            node,
            ClusterConfig::bootstrap([node]),
            Sink,
            Options::default(),
        );
        for counter in order {
            let tensor = if counter == 2 {
                TensorId(2)
            } else {
                TensorId(1)
            };
            replica.commit_value(
                InstanceId {
                    proposer: node,
                    counter,
                },
                Value {
                    command: Command::Publish {
                        key: TensorKey::new(tensor, ShardId(0)),
                        version: 1,
                        values: vec![counter as f64],
                    },
                    attrs: Attrs::default(),
                    ballot: Ballot::zero(node),
                },
                0,
                0,
            );
        }
        replica.handoff_history().unwrap()
    }

    #[test]
    fn readiness_digest_preserves_conflict_order_and_normalizes_independent_work() {
        assert_eq!(history([1, 2, 3]), history([2, 1, 3]));
        assert_ne!(history([1, 2, 3]), history([2, 3, 1]));
    }
}
