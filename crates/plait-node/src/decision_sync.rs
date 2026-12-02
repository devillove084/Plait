use std::collections::{BTreeMap, BTreeSet};

use plait_consensus::{InstanceId, Replica};
use plait_core::NodeId;
use plait_fabric::Runtime;
use plait_net::{DecisionSync, HistoryCursor};

const PAGE_SIZE: usize = 64;
const FETCH_SIZE: usize = 8;
const RETRY_MS: u64 = 500;

#[derive(Default)]
struct Donor {
    cursor: Option<HistoryCursor>,
    pending: BTreeSet<InstanceId>,
    fetching: BTreeSet<InstanceId>,
    end: bool,
    retry_at: u64,
}

pub(super) struct Driver {
    session: NodeId,
    resume_version: Option<u64>,
    donors: BTreeMap<NodeId, Donor>,
    pub(super) outbox: Vec<(NodeId, DecisionSync)>,
}

impl Driver {
    pub(super) fn new(replica: &Replica<Runtime>, resumed: bool) -> Self {
        let config = replica.config();
        let resume_version = (resumed && config.is_voter(replica.id())).then_some(config.version());
        let donors = if resume_version.is_some() {
            config
                .voters()
                .iter()
                .filter(|&&id| id != replica.id())
                .map(|&id| (id, Donor::default()))
                .collect()
        } else {
            BTreeMap::new()
        };
        Self {
            session: NodeId::random(),
            resume_version,
            donors,
            outbox: Vec::new(),
        }
    }

    pub(super) fn tick(&mut self, replica: &Replica<Runtime>, now: u64) {
        let Some(version) = self.resume_version else {
            return;
        };
        if !self.catching_up(replica) {
            self.donors.clear();
            self.resume_version = None;
            return;
        }
        self.donors.retain(|_, donor| {
            donor.pending.retain(|id| !replica.has_decision(*id));
            if !donor.fetching.is_empty() {
                donor.fetching.retain(|id| donor.pending.contains(id));
                if donor.fetching.is_empty() {
                    donor.retry_at = now;
                }
            }
            !donor.end || !donor.pending.is_empty()
        });
        for (&peer, donor) in &mut self.donors {
            if now < donor.retry_at {
                continue;
            }
            donor.retry_at = now.saturating_add(RETRY_MS);
            let message = if donor.pending.is_empty() {
                DecisionSync::Inventory {
                    version,
                    requester: self.session,
                    cursor: donor.cursor,
                }
            } else {
                donor.fetching = donor.pending.iter().copied().take(FETCH_SIZE).collect();
                DecisionSync::Fetch {
                    version,
                    requester: self.session,
                    cursor: donor.cursor.expect("pending IDs came from a page"),
                    ids: donor.fetching.iter().copied().collect(),
                }
            };
            self.outbox.push((peer, message));
        }
        if self.donors.is_empty() && !replica.has_unapplied_decisions() {
            self.resume_version = None;
        }
    }

    pub(super) fn catching_up(&self, replica: &Replica<Runtime>) -> bool {
        self.resume_version == Some(replica.config().version()) && !replica.epoch_sealed()
    }

    pub(super) fn receive(
        &mut self,
        replica: &mut Replica<Runtime>,
        from: NodeId,
        message: DecisionSync,
        now: u64,
    ) {
        let config = replica.config();
        if from == replica.id() || !config.is_voter(from) || !config.is_voter(replica.id()) {
            return;
        }
        let version = config.version();
        match message {
            DecisionSync::Inventory {
                version: requested,
                requester,
                cursor,
            } if requested == version => {
                self.send_page(replica, from, requester, cursor);
            }
            DecisionSync::Fetch {
                version: requested,
                requester,
                cursor,
                ids,
            } if requested == version && ids.len() <= FETCH_SIZE => {
                if cursor.session != self.session {
                    self.send_page(replica, from, requester, Some(cursor));
                } else {
                    for id in ids {
                        if let Some(value) = replica.applied_current_decision(id) {
                            self.outbox.push((
                                from,
                                DecisionSync::Decision {
                                    version,
                                    requester,
                                    id,
                                    value: value.clone(),
                                },
                            ));
                        }
                    }
                }
            }
            DecisionSync::Page {
                version: supplied,
                requester,
                requested,
                next,
                end,
                ids,
            } if supplied == version
                && self.resume_version == Some(version)
                && requester == self.session =>
            {
                let Some(donor) = self.donors.get_mut(&from) else {
                    return;
                };
                let continued = requested.filter(|cursor| cursor.session == next.session);
                let start = continued.map_or(0, |cursor| cursor.offset);
                if donor.cursor != requested
                    || (continued.is_some() && (donor.end || !donor.pending.is_empty()))
                    || ids.len() > PAGE_SIZE
                    || next.offset < start
                    || next.offset - start > PAGE_SIZE as u64
                    || next.offset - start < ids.len() as u64
                    || (!end && next.offset == start)
                {
                    return;
                }
                donor.cursor = Some(next);
                donor.end = end;
                donor.fetching.clear();
                donor.pending.clear();
                donor
                    .pending
                    .extend(ids.into_iter().filter(|id| !replica.has_decision(*id)));
                donor.retry_at = now;
            }
            DecisionSync::Decision {
                version: supplied,
                requester,
                id,
                value,
            } if supplied == version
                && self.resume_version == Some(version)
                && requester == self.session =>
            {
                if let Some(donor) = self.donors.get_mut(&from)
                    && donor.pending.contains(&id)
                    && replica.learn_current_decision(from, version, id, value, now)
                {
                    donor.pending.remove(&id);
                    if donor.fetching.remove(&id) && donor.fetching.is_empty() {
                        donor.retry_at = now;
                    }
                }
            }
            _ => {}
        }
    }

    fn send_page(
        &mut self,
        replica: &Replica<Runtime>,
        from: NodeId,
        requester: NodeId,
        cursor: Option<HistoryCursor>,
    ) {
        let offset = cursor
            .filter(|cursor| cursor.session == self.session)
            .and_then(|cursor| usize::try_from(cursor.offset).ok())
            .unwrap_or(0);
        if let Some((ids, next, end)) = replica.decision_inventory(offset, PAGE_SIZE) {
            self.outbox.push((
                from,
                DecisionSync::Page {
                    version: replica.config().version(),
                    requester,
                    requested: cursor,
                    next: HistoryCursor {
                        session: self.session,
                        offset: next as u64,
                    },
                    end,
                    ids,
                },
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use plait_consensus::{AcceptorState, Attrs, Ballot, Message, Value};
    use plait_core::{ClusterConfig, Command};

    use super::*;

    #[test]
    fn retries_a_gap_after_donor_restart_and_preserves_the_original_order() {
        let learner_id = NodeId::derive("sync-learner");
        let donor_id = NodeId::derive("sync-donor");
        let config = ClusterConfig::new([learner_id, donor_id]).unwrap();
        let version = config.version();
        let mut learner = Replica::new(
            learner_id,
            config.clone(),
            Runtime::new(),
            Default::default(),
        );
        let mut donor = Replica::new(donor_id, config, Runtime::new(), Default::default());
        let first = InstanceId {
            proposer: donor_id,
            counter: 1,
        };
        let second = InstanceId {
            proposer: donor_id,
            counter: 9,
        };
        let value = |seq, deps| Value {
            command: Command::Nop,
            attrs: Attrs::new(seq, deps),
            ballot: Ballot::new(2, donor_id),
        };
        let original = value(7, BTreeSet::from([first]));
        for (id, decision) in [
            (first, value(1, BTreeSet::new())),
            (second, original.clone()),
        ] {
            donor.handle(
                learner_id,
                Message::CommitInVersion {
                    id,
                    value: decision,
                    config_version: version,
                },
                0,
            );
        }
        assert_eq!(donor.executed_count(), 2);
        let promises = AcceptorState {
            promises: BTreeMap::from([(second, Ballot::new(3, learner_id))]),
            ..Default::default()
        };
        learner.restore_acceptor_state(promises.clone());

        let mut receiver = Driver::new(&learner, true);
        let mut sender = Driver::new(&donor, false);
        receiver.tick(&learner, 0);
        receiver.outbox.clear(); // Drop the first inventory request.
        receiver.tick(&learner, RETRY_MS - 1);
        assert!(receiver.outbox.is_empty());
        receiver.tick(&learner, RETRY_MS);
        let (_, inventory) = receiver.outbox.pop().unwrap();
        sender.receive(&mut donor, learner_id, inventory, RETRY_MS);
        let (_, old_page) = sender.outbox.pop().unwrap();
        receiver.receive(&mut learner, donor_id, old_page.clone(), RETRY_MS);
        receiver.tick(&learner, RETRY_MS);
        let (_, fetch) = receiver.outbox.pop().unwrap();

        // A restarted donor must reset the old process's offset before serving a batch.
        let mut restarted = Driver::new(&donor, false);
        restarted.receive(&mut donor, learner_id, fetch, RETRY_MS);
        let (_, reset_page) = restarted.outbox.pop().unwrap();
        assert!(
            matches!(&reset_page, DecisionSync::Page { next, .. } if next.session == restarted.session)
        );
        receiver.receive(&mut learner, donor_id, reset_page, RETRY_MS);
        receiver.receive(&mut learner, donor_id, old_page, RETRY_MS);
        receiver.tick(&learner, RETRY_MS);
        let (_, fetch) = receiver.outbox.pop().unwrap();
        assert!(
            matches!(&fetch, DecisionSync::Fetch { cursor, .. } if cursor.session == restarted.session)
        );
        restarted.receive(&mut donor, learner_id, fetch, RETRY_MS);
        let (_, dependent) = restarted.outbox.pop().unwrap();
        restarted.outbox.clear(); // Drop the dependency and deliver its dependent first.
        let stale = DecisionSync::Decision {
            version,
            requester: sender.session,
            id: second,
            value: original.clone(),
        };
        receiver.receive(&mut learner, donor_id, stale, RETRY_MS);
        let wrong_version = DecisionSync::Decision {
            version: version + 1,
            requester: receiver.session,
            id: second,
            value: original.clone(),
        };
        receiver.receive(&mut learner, donor_id, wrong_version, RETRY_MS);
        receiver.receive(&mut learner, NodeId::random(), dependent.clone(), RETRY_MS);
        assert!(!learner.has_decision(second));
        receiver.receive(&mut learner, donor_id, dependent.clone(), RETRY_MS);
        receiver.receive(&mut learner, donor_id, dependent, RETRY_MS);
        assert!(learner.has_decision(second));
        assert_eq!(learner.executed_count(), 0);

        receiver.tick(&learner, RETRY_MS * 2);
        let (_, retry) = receiver.outbox.pop().unwrap();
        assert!(matches!(&retry, DecisionSync::Fetch { ids, .. } if ids == &[first]));
        restarted.receive(&mut donor, learner_id, retry, RETRY_MS * 2);
        let (_, dependency) = restarted.outbox.pop().unwrap();
        receiver.receive(&mut learner, donor_id, dependency, RETRY_MS * 2);
        receiver.tick(&learner, RETRY_MS * 2);
        assert!(receiver.donors.is_empty());
        let (history, local_votes) = learner.durable_snapshot();
        assert_eq!(history.executed_order, [first, second]);
        assert_eq!(history.records[1].1.value, original);
        assert_eq!(local_votes.promises, promises.promises);
        assert!(learner.take_outbox().is_empty());
        assert!(learner.violations().is_empty());
    }
}
