use std::collections::{BTreeMap, BTreeSet};

use plait_consensus::{
    Ballot, HandoffCut, HandoffError, HandoffPlan, HandoffPromise, HandoffReady, HandoffVote,
    PreparedHandoff, Replica, SealReport, SuccessorCertificate,
};
use plait_core::{NodeId, QuorumPolicy};
use plait_fabric::Runtime;
use plait_net::HandoffMessage;

#[derive(Default)]
pub(super) struct Driver {
    election: Option<Election>,
    ready: BTreeMap<NodeId, HandoffReady>,
    activation: Option<SuccessorCertificate>,
    next_poll: u64,
    resume: Option<ResumeCheck>,
    pub(super) outbox: Vec<(NodeId, HandoffMessage)>,
}

struct ResumeCheck {
    version: u64,
    confirmed: BTreeSet<NodeId>,
    next_probe: u64,
}

struct Election {
    version: u64,
    removed: NodeId,
    ballot: Ballot,
    promises: BTreeMap<NodeId, (SealReport, HandoffPromise)>,
    proposal: Option<PreparedHandoff>,
    votes: BTreeMap<NodeId, HandoffVote>,
    yield_until: u64,
}

impl Election {
    fn restart(&mut self, floor: Ballot) {
        if let Some(round) = floor.round.checked_add(1) {
            self.ballot = Ballot::new(round, self.ballot.node);
            self.promises.clear();
            self.votes.clear();
            self.proposal = None;
        }
    }
}

impl Driver {
    pub(super) fn resumed(version: u64, local: NodeId) -> Self {
        Self {
            resume: Some(ResumeCheck {
                version,
                confirmed: BTreeSet::from([local]),
                next_probe: 0,
            }),
            ..Self::default()
        }
    }

    pub(super) fn begin(
        &mut self,
        replica: &mut Replica<Runtime>,
        removed: NodeId,
    ) -> Result<(), HandoffError> {
        let version = replica.config().version();
        if replica.handoff_evidence().is_some_and(|state| {
            state.activation().is_some()
                && state
                    .chosen()
                    .is_some_and(|chosen| chosen.plan().removed_voter() == removed)
                && !replica.config().is_voter(removed)
        }) {
            return Ok(());
        }
        if replica.id() == removed || !replica.config().staged_remove().contains(&removed) {
            return Err(HandoffError::NoRemovalIntent);
        }
        if self
            .election
            .as_ref()
            .is_some_and(|election| election.version == version && election.removed == removed)
        {
            return Ok(());
        }
        replica.seal_durable_epoch(version)?;
        let state = replica.handoff_evidence().expect("sealed replica");
        if state.chosen().is_some() {
            return Ok(());
        }
        let round = state
            .promised()
            .map_or(Some(1), |ballot| ballot.round.checked_add(1))
            .ok_or(HandoffError::InvalidBallot)?;
        self.election = Some(Election {
            version,
            removed,
            ballot: Ballot::new(round, replica.id()),
            promises: BTreeMap::new(),
            proposal: None,
            votes: BTreeMap::new(),
            yield_until: 0,
        });
        self.ready.clear();
        self.activation = None;
        self.next_poll = 0;
        Ok(())
    }

    pub(super) fn receive(
        &mut self,
        replica: &mut Replica<Runtime>,
        from: NodeId,
        message: HandoffMessage,
        now: u64,
        retry: u64,
    ) {
        let version = replica.config().version();
        if let HandoffMessage::Probe { version: requested } = message {
            if from != replica.id() && replica.config().is_voter(replica.id()) {
                self.answer_probe(replica, from, requested);
            }
            return;
        }
        if !replica.config().is_voter(from)
            || !replica.config().is_voter(replica.id())
            || from == replica.id()
        {
            return;
        }
        match message {
            HandoffMessage::EpochStatus { version: confirmed } if confirmed == version => {
                if let Some(check) = &mut self.resume
                    && check.version == version
                {
                    check.confirmed.insert(from);
                }
            }
            HandoffMessage::Prepare {
                version: old,
                removed,
                ballot,
            } if old == version
                && ballot.node == from
                && ballot.round > 0
                && replica.config().staged_remove().contains(&removed) =>
            {
                let Ok(seal) = replica.seal_durable_epoch(version) else {
                    return;
                };
                let reply = match replica.prepare_handoff(version, ballot) {
                    Ok(promise) => {
                        if let Some(election) = &mut self.election
                            && election.version == version
                            && election.ballot < ballot
                        {
                            election.yield_until = now.saturating_add(retry.saturating_mul(3));
                        }
                        HandoffMessage::Promise { seal, promise }
                    }
                    Err(HandoffError::HigherPromise(floor)) => HandoffMessage::HigherPromise {
                        version,
                        attempted: ballot,
                        floor,
                    },
                    Err(_) => return,
                };
                self.outbox.push((from, reply));
            }
            HandoffMessage::Promise { seal, promise }
                if seal.voter == from
                    && promise.voter() == from
                    && seal.config_version == version
                    && &seal.voters == replica.config().voters() =>
            {
                if let Some(election) = &mut self.election
                    && election.version == version
                    && election.ballot == promise.ballot()
                    && election.proposal.is_none()
                {
                    election.promises.entry(from).or_insert((seal, promise));
                }
            }
            HandoffMessage::HigherPromise {
                version: old,
                attempted,
                floor,
            } if old == version && floor > attempted && replica.config().is_voter(floor.node) => {
                if let Some(election) = &mut self.election
                    && election.ballot == attempted
                    && election.version == version
                {
                    election.restart(floor);
                    election.yield_until = now.saturating_add(retry.saturating_mul(2));
                }
            }
            HandoffMessage::Accept(proposal)
                if proposal.ballot().node == from
                    && proposal.plan().validate(replica.config()).is_ok() =>
            {
                if replica.seal_durable_epoch(version).is_err() {
                    return;
                }
                let reply = match replica.accept_handoff(&proposal) {
                    Ok(vote) => HandoffMessage::Vote(vote),
                    Err(HandoffError::HigherPromise(floor)) => HandoffMessage::HigherPromise {
                        version,
                        attempted: proposal.ballot(),
                        floor,
                    },
                    Err(_) => return,
                };
                self.outbox.push((from, reply));
            }
            HandoffMessage::Vote(vote) if vote.voter() == from => {
                if let Some(election) = &mut self.election
                    && election.version == version
                    && election.proposal.as_ref() == Some(vote.proposal())
                {
                    election.votes.entry(from).or_insert(vote);
                }
            }
            HandoffMessage::Chosen(chosen) if chosen.validate(replica.config()).is_ok() => {
                if replica.seal_durable_epoch(version).is_ok()
                    && replica.install_handoff(chosen).is_ok()
                {
                    self.election = None;
                }
            }
            HandoffMessage::Ready(ready)
                if ready.voter() == from
                    && Some(ready.successor_version()) == version.checked_add(1) =>
            {
                self.ready.insert(from, ready);
            }
            HandoffMessage::Activated(certificate)
                if certificate.successor().is_voter(from)
                    && Some(certificate.successor().version()) == version.checked_add(1) =>
            {
                self.activation = Some(certificate);
            }
            _ => {}
        }
    }

    pub(super) fn tick(&mut self, replica: &mut Replica<Runtime>, now: u64, retry: u64) {
        self.probe_after_resume(replica, now, retry);
        let Some(state) = replica.handoff_evidence() else {
            return;
        };
        let version = replica.config().version();
        if state.report().config_version != version || now < self.next_poll {
            return;
        }
        self.next_poll = now.saturating_add(retry);
        if let Some(chosen) = state.chosen().cloned() {
            self.election = None;
            let removed = chosen.plan().removed_voter();
            if let Ok(ready) = replica.mark_handoff_ready() {
                let receipts = self
                    .ready
                    .values()
                    .filter(|receipt| ready.matches_history(receipt))
                    .cloned()
                    .chain(std::iter::once(ready.clone()));
                let certificate = chosen
                    .certify_successor(receipts)
                    .ok()
                    .or_else(|| self.activation.take());
                if let Some(certificate) = certificate
                    && replica
                        .activate_handoff(&certificate)
                        .is_ok_and(|changed| changed)
                {
                    self.send_to_voters(replica, removed, HandoffMessage::Activated(certificate));
                    self.ready.clear();
                    return;
                }
                self.send_to_voters(replica, removed, HandoffMessage::Ready(ready));
            }
            self.send_to_voters(replica, removed, HandoffMessage::Probe { version });
        } else if let Some(mut election) = self.election.take()
            && election.version == version
        {
            if now >= election.yield_until && self.drive_election(replica, &mut election) {
                return;
            }
            self.election = Some(election);
        } else {
            let targets: Vec<_> = replica
                .config()
                .voters()
                .iter()
                .copied()
                .filter(|voter| {
                    *voter != replica.id() && !replica.config().staged_remove().contains(voter)
                })
                .collect();
            for voter in targets {
                self.outbox.push((voter, HandoffMessage::Probe { version }));
            }
        }
    }

    fn probe_after_resume(&mut self, replica: &Replica<Runtime>, now: u64, retry: u64) {
        let Some(check) = &mut self.resume else {
            return;
        };
        let config = replica.config();
        if check.version != config.version()
            || !config.is_voter(replica.id())
            || QuorumPolicy::majority(config.voters()).acked(&check.confirmed)
        {
            self.resume = None;
        } else if now >= check.next_probe {
            check.next_probe = now.saturating_add(retry);
            for voter in config.voters().difference(&check.confirmed) {
                self.outbox.push((
                    *voter,
                    HandoffMessage::Probe {
                        version: check.version,
                    },
                ));
            }
        }
    }

    fn answer_probe(&mut self, replica: &Replica<Runtime>, from: NodeId, version: u64) {
        let config = replica.config();
        if config.is_voter(from) {
            if version == config.version() {
                self.outbox
                    .push((from, HandoffMessage::EpochStatus { version }));
            }
            self.send_evidence(replica, from, version);
        } else if let Some(state) = replica.handoff_evidence()
            && state.report().config_version == version
            && let (Some(chosen), Some(certificate)) = (state.chosen(), state.activation())
            && chosen.plan().removed_voter() == from
            && certificate.successor().is_voter(replica.id())
        {
            self.outbox.push((
                from,
                HandoffMessage::Retired {
                    chosen: chosen.clone(),
                    certificate: certificate.clone(),
                },
            ));
        }
    }

    fn drive_election(&mut self, replica: &mut Replica<Runtime>, election: &mut Election) -> bool {
        if let Some(floor) = replica
            .handoff_evidence()
            .and_then(|state| state.promised())
            && floor > election.ballot
        {
            election.restart(floor);
        }
        let id = replica.id();
        let version = election.version;
        let ballot = election.ballot;
        let quorum = QuorumPolicy::majority(replica.config().voters());
        if election.proposal.is_none() {
            if let std::collections::btree_map::Entry::Vacant(entry) = election.promises.entry(id) {
                let Ok(seal) = replica.seal_durable_epoch(version) else {
                    return false;
                };
                let Ok(promise) = replica.prepare_handoff(version, ballot) else {
                    return false;
                };
                entry.insert((seal, promise));
            }
            if election.promises.len() < quorum.ack_required {
                let message = HandoffMessage::Prepare {
                    version,
                    removed: election.removed,
                    ballot,
                };
                for voter in quorum.voters.iter().filter(|voter| {
                    **voter != election.removed && !election.promises.contains_key(voter)
                }) {
                    self.outbox.push((*voter, message.clone()));
                }
                return false;
            }
            let Ok(cut) = HandoffCut::from_reports(
                replica.config(),
                election.promises.values().map(|(seal, _)| seal.clone()),
            ) else {
                return false;
            };
            let Ok(plan) = HandoffPlan::new(replica.config(), election.removed, cut) else {
                return false;
            };
            let Ok(proposal) = replica.select_handoff(
                ballot,
                plan,
                election
                    .promises
                    .values()
                    .map(|(_, promise)| promise.clone()),
            ) else {
                return false;
            };
            let Ok(vote) = replica.accept_handoff(&proposal) else {
                return false;
            };
            election.votes.insert(id, vote);
            election.proposal = Some(proposal);
        }
        let proposal = election.proposal.as_ref().expect("prepared election");
        if election.votes.len() >= quorum.ack_required {
            let Ok(chosen) = proposal.certify(election.votes.values().cloned()) else {
                return false;
            };
            if replica.install_handoff(chosen.clone()).is_ok() {
                self.send_to_voters(replica, election.removed, HandoffMessage::Chosen(chosen));
                return true;
            }
        } else {
            let message = HandoffMessage::Accept(proposal.clone());
            for voter in quorum
                .voters
                .iter()
                .filter(|voter| **voter != election.removed && !election.votes.contains_key(voter))
            {
                self.outbox.push((*voter, message.clone()));
            }
        }
        false
    }

    fn send_evidence(&mut self, replica: &Replica<Runtime>, to: NodeId, version: u64) {
        let Some(state) = replica.handoff_evidence().filter(|state| {
            state.report().config_version == version && state.report().voters.contains(&to)
        }) else {
            return;
        };
        if let Some(chosen) = state.chosen() {
            self.outbox
                .push((to, HandoffMessage::Chosen(chosen.clone())));
        }
        if let Some(ready) = state.ready() {
            self.outbox.push((to, HandoffMessage::Ready(ready.clone())));
        }
        if let Some(certificate) = state.activation() {
            self.outbox
                .push((to, HandoffMessage::Activated(certificate.clone())));
        }
    }

    fn send_to_voters(
        &mut self,
        replica: &Replica<Runtime>,
        removed: NodeId,
        message: HandoffMessage,
    ) {
        let self_id = replica.id();
        let voters: &BTreeSet<_> = replica.config().voters();
        for &voter in voters
            .iter()
            .filter(|&&voter| voter != self_id && voter != removed)
        {
            self.outbox.push((voter, message.clone()));
        }
    }
}
