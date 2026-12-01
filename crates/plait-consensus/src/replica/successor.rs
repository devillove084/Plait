use std::collections::BTreeMap;

use plait_core::{Key, Mode};
use sha2::{Digest, Sha256};

use crate::handoff::{HandoffError, HandoffReady, hash_value};
use crate::{InstanceId, Phase};

use super::{Replica, StateMachine};

impl<S: StateMachine> Replica<S> {
    /// Freeze the recovered old history and issue a receipt for the successor.
    /// A sealed voter can still answer read-only lookups after this point.
    pub fn mark_handoff_ready(&mut self) -> Result<HandoffReady, HandoffError> {
        if self.delta.is_some() {
            return Err(HandoffError::RestartableVoter);
        }
        let plan = self
            .installed_handoff()
            .ok_or(HandoffError::PlanNotInstalled)?;
        if let Some(ready) = self
            .volatile_seal
            .as_ref()
            .and_then(|seal| seal.ready.as_ref())
        {
            return Ok(ready.clone());
        }
        let successor = plan.successor(&self.config)?;
        if !successor.is_voter(self.id) {
            return Err(HandoffError::NotSuccessorVoter(self.id));
        }
        if !plan.cut().instances().is_subset(&self.executed) || !self.execution.is_empty() {
            return Err(HandoffError::CutIncomplete);
        }
        let ready = HandoffReady {
            voter: self.id,
            plan: plan.digest()?,
            successor,
            history: self.handoff_history()?,
        };
        self.active.clear();
        self.volatile_seal
            .as_mut()
            .expect("installed handoff has a seal")
            .ready = Some(ready.clone());
        Ok(ready)
    }

    pub(super) fn handoff_frozen(&self) -> bool {
        self.epoch_sealed()
            && self
                .volatile_seal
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
    use plait_core::{ClusterConfig, Command, NodeId, ShardId, TensorId, TensorKey};

    use crate::{Attrs, Ballot, Options, Replica, StateMachine, Value};

    use super::InstanceId;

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
