use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use plait_core::{ClusterConfig, MembershipChange, NodeId, QuorumPolicy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Ballot, InstanceId, Value};

/// The records present when a voter stopped admitting votes in an epoch.
/// The transport must bind the sender to the reported voting identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealReport {
    pub voter: NodeId,
    pub config_version: u64,
    pub voters: BTreeSet<NodeId>,
    pub instances: BTreeSet<InstanceId>,
}

/// A candidate cut assembled from a majority of sealed old voters. Successor
/// selection and recovery must agree on a cut before any new voter activates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffCut {
    config_version: u64,
    voters: BTreeSet<NodeId>,
    signers: BTreeSet<NodeId>,
    instances: BTreeSet<InstanceId>,
}

impl HandoffCut {
    pub fn from_reports(
        config: &ClusterConfig,
        reports: impl IntoIterator<Item = SealReport>,
    ) -> Result<Self, HandoffError> {
        let mut sealed = BTreeMap::new();
        for report in reports {
            if report.config_version != config.version() || &report.voters != config.voters() {
                return Err(HandoffError::ConfigurationChanged);
            }
            if !config.is_voter(report.voter) {
                return Err(HandoffError::NotVoter(report.voter));
            }
            match sealed.entry(report.voter) {
                Entry::Vacant(entry) => {
                    entry.insert(report.instances);
                }
                Entry::Occupied(entry) if entry.get() != &report.instances => {
                    return Err(HandoffError::ConflictingReports(report.voter));
                }
                Entry::Occupied(_) => {}
            }
        }
        let signers = sealed.keys().copied().collect();
        if !QuorumPolicy::majority(config.voters()).acked(&signers) {
            return Err(HandoffError::MissingMajority);
        }
        Ok(Self {
            config_version: config.version(),
            voters: config.voters().clone(),
            signers,
            instances: sealed.into_values().flatten().collect(),
        })
    }

    pub fn signers(&self) -> &BTreeSet<NodeId> {
        &self.signers
    }

    pub fn instances(&self) -> &BTreeSet<InstanceId> {
        &self.instances
    }
}

/// The successor and exact set of old instances to recover.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffPlan {
    remove: NodeId,
    cut: HandoffCut,
}

impl HandoffPlan {
    pub fn new(
        config: &ClusterConfig,
        remove: NodeId,
        cut: HandoffCut,
    ) -> Result<Self, HandoffError> {
        let plan = Self { remove, cut };
        plan.validate(config)?;
        Ok(plan)
    }

    pub fn removed_voter(&self) -> NodeId {
        self.remove
    }

    pub fn cut(&self) -> &HandoffCut {
        &self.cut
    }

    pub fn version(&self) -> u64 {
        self.cut.config_version
    }

    pub fn validate(&self, config: &ClusterConfig) -> Result<(), HandoffError> {
        self.validate_epoch(config)?;
        if !config.staged_remove().contains(&self.remove) {
            return Err(HandoffError::NoRemovalIntent);
        }
        Ok(())
    }

    fn validate_epoch(&self, config: &ClusterConfig) -> Result<(), HandoffError> {
        if self.version() != config.version()
            || &self.cut.voters != config.voters()
            || !config.is_voter(self.remove)
            || !self.cut.signers.is_subset(config.voters())
            || !QuorumPolicy::majority(config.voters()).acked(&self.cut.signers)
        {
            return Err(HandoffError::ConfigurationChanged);
        }
        Ok(())
    }

    pub(crate) fn successor(&self, config: &ClusterConfig) -> Result<ClusterConfig, HandoffError> {
        self.validate(config)?;
        let next = self
            .version()
            .checked_add(1)
            .ok_or(HandoffError::ConfigurationChanged)?;
        let mut successor = config.clone();
        successor
            .apply(&MembershipChange::CommitRemove { node: self.remove })
            .map_err(|_| HandoffError::ConfigurationChanged)?;
        if successor.version() != next {
            return Err(HandoffError::ConfigurationChanged);
        }
        Ok(successor)
    }

    pub(crate) fn digest(&self) -> Result<[u8; 32], HandoffError> {
        let mut digest = Sha256::new_with_prefix(b"plait-handoff-plan-v1");
        hash_value(&mut digest, self)?;
        Ok(digest.finalize().into())
    }
}

pub(crate) fn hash_value(digest: &mut Sha256, value: &impl Serialize) -> Result<(), HandoffError> {
    digest.update(bincode::serialize(value).map_err(|_| HandoffError::InvalidHistory)?);
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedHandoff {
    ballot: Ballot,
    plan: HandoffPlan,
}

impl PreparedHandoff {
    pub fn ballot(&self) -> Ballot {
        self.ballot
    }

    pub fn plan(&self) -> &HandoffPlan {
        &self.plan
    }

    pub fn confirm(
        &self,
        votes: impl IntoIterator<Item = HandoffVote>,
    ) -> Result<BTreeSet<NodeId>, HandoffError> {
        let mut signers = BTreeSet::new();
        for vote in votes {
            if vote.proposal != *self || !self.plan.cut.voters.contains(&vote.voter) {
                return Err(HandoffError::MismatchedVote);
            }
            signers.insert(vote.voter);
        }
        let quorum = QuorumPolicy::majority(&self.plan.cut.voters);
        if !quorum.acked(&signers) {
            return Err(HandoffError::MissingMajority);
        }
        Ok(signers)
    }

    pub fn certify(
        &self,
        votes: impl IntoIterator<Item = HandoffVote>,
    ) -> Result<ChosenHandoff, HandoffError> {
        let signers = self.confirm(votes)?;
        Ok(ChosenHandoff {
            plan: self.plan.clone(),
            signers,
        })
    }
}

/// A handoff plan selected by a majority of the old configuration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChosenHandoff {
    plan: HandoffPlan,
    signers: BTreeSet<NodeId>,
}

impl ChosenHandoff {
    pub fn plan(&self) -> &HandoffPlan {
        &self.plan
    }

    pub fn signers(&self) -> &BTreeSet<NodeId> {
        &self.signers
    }

    pub fn validate(&self, config: &ClusterConfig) -> Result<(), HandoffError> {
        self.plan.validate(config)?;
        self.validate_signers(config)
    }

    fn validate_signers(&self, config: &ClusterConfig) -> Result<(), HandoffError> {
        if !self.signers.is_subset(config.voters())
            || !QuorumPolicy::majority(config.voters()).acked(&self.signers)
        {
            return Err(HandoffError::MissingMajority);
        }
        Ok(())
    }

    /// Check a retirement notice against the recipient's old voter set.
    /// A partitioned voter may have missed the staged intent and its history.
    pub fn certifies_retirement(
        &self,
        config: &ClusterConfig,
        retired: NodeId,
        witness: NodeId,
        certificate: &SuccessorCertificate,
    ) -> bool {
        if self.plan.removed_voter() != retired
            || self.plan.validate_epoch(config).is_err()
            || self.validate_signers(config).is_err()
            || self.plan.digest().ok() != Some(certificate.plan)
            || config.version().checked_add(1) != Some(certificate.successor().version())
            || !certificate.successor().is_voter(witness)
            || certificate.successor().is_member(retired)
            || !certificate.has_quorum()
        {
            return false;
        }
        let mut expected = config.voters().clone();
        expected.remove(&retired);
        certificate.successor().voters() == &expected
    }

    /// Confirm one identical, frozen history on a majority of successor voters.
    pub fn certify_successor(
        &self,
        receipts: impl IntoIterator<Item = HandoffReady>,
    ) -> Result<SuccessorCertificate, HandoffError> {
        let mut receipts = receipts.into_iter();
        let first = receipts
            .next()
            .ok_or(HandoffError::MissingSuccessorMajority)?;
        let expected_plan = self.plan.digest()?;
        let mut expected_voters = self.plan.cut.voters.clone();
        expected_voters.remove(&self.plan.remove);
        let version = self.plan.version().checked_add(1);
        if first.plan != expected_plan
            || Some(first.successor.version()) != version
            || first.successor.voters() != &expected_voters
        {
            return Err(HandoffError::MismatchedReadiness);
        }
        if !expected_voters.contains(&first.voter) {
            return Err(HandoffError::NotSuccessorVoter(first.voter));
        }
        let mut signers = BTreeSet::from([first.voter]);
        for receipt in receipts {
            if receipt.plan != expected_plan
                || receipt.successor != first.successor
                || receipt.history != first.history
            {
                return Err(HandoffError::MismatchedReadiness);
            }
            if !expected_voters.contains(&receipt.voter) {
                return Err(HandoffError::NotSuccessorVoter(receipt.voter));
            }
            signers.insert(receipt.voter);
        }
        if !QuorumPolicy::majority(&expected_voters).acked(&signers) {
            return Err(HandoffError::MissingSuccessorMajority);
        }
        Ok(SuccessorCertificate {
            plan: expected_plan,
            history: first.history,
            successor: first.successor,
            signers,
        })
    }
}

/// An authenticated survivor's receipt for a recovered, frozen history.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffReady {
    pub(crate) voter: NodeId,
    pub(crate) plan: [u8; 32],
    pub(crate) successor: ClusterConfig,
    pub(crate) history: [u8; 32],
}

impl HandoffReady {
    pub fn voter(&self) -> NodeId {
        self.voter
    }

    pub fn successor_version(&self) -> u64 {
        self.successor.version()
    }

    pub fn matches_history(&self, other: &Self) -> bool {
        self.plan == other.plan
            && self.successor == other.successor
            && self.history == other.history
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuccessorCertificate {
    plan: [u8; 32],
    history: [u8; 32],
    successor: ClusterConfig,
    signers: BTreeSet<NodeId>,
}

impl SuccessorCertificate {
    pub fn successor(&self) -> &ClusterConfig {
        &self.successor
    }

    pub fn signers(&self) -> &BTreeSet<NodeId> {
        &self.signers
    }

    pub(crate) fn matches(&self, ready: &HandoffReady) -> bool {
        self.plan == ready.plan
            && self.history == ready.history
            && self.successor == ready.successor
    }

    pub(crate) fn has_quorum(&self) -> bool {
        let voters = self.successor.voters();
        self.signers.is_subset(voters) && QuorumPolicy::majority(voters).acked(&self.signers)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffPromise {
    voter: NodeId,
    config_version: u64,
    voters: BTreeSet<NodeId>,
    ballot: Ballot,
    accepted: Option<PreparedHandoff>,
}

impl HandoffPromise {
    pub fn voter(&self) -> NodeId {
        self.voter
    }

    pub fn ballot(&self) -> Ballot {
        self.ballot
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffVote {
    voter: NodeId,
    proposal: PreparedHandoff,
}

impl HandoffVote {
    pub fn voter(&self) -> NodeId {
        self.voter
    }

    pub fn proposal(&self) -> &PreparedHandoff {
        &self.proposal
    }
}

impl HandoffState {
    pub fn report(&self) -> &SealReport {
        &self.report
    }

    pub fn chosen(&self) -> Option<&ChosenHandoff> {
        self.chosen.as_ref()
    }

    pub fn ready(&self) -> Option<&HandoffReady> {
        self.ready.as_ref()
    }

    pub fn activation(&self) -> Option<&SuccessorCertificate> {
        self.activated.as_ref()
    }

    pub fn promised(&self) -> Option<Ballot> {
        self.promised
    }
}

/// Local handoff evidence for the replica journal. Restore only from this voter's own journal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HandoffState {
    pub(crate) report: SealReport,
    pub(crate) chosen: Option<ChosenHandoff>,
    pub(crate) ready: Option<HandoffReady>,
    pub(crate) successor_commits: BTreeMap<InstanceId, Value>,
    pub(crate) activated: Option<SuccessorCertificate>,
    promised: Option<Ballot>,
    accepted: Option<PreparedHandoff>,
    issued: Option<PreparedHandoff>,
}

impl HandoffState {
    pub(crate) fn new(report: SealReport) -> Self {
        Self {
            report,
            chosen: None,
            ready: None,
            successor_commits: BTreeMap::new(),
            activated: None,
            promised: None,
            accepted: None,
            issued: None,
        }
    }

    pub(crate) fn validate_restored(
        &self,
        voter: NodeId,
        config: &ClusterConfig,
    ) -> Result<(), HandoffError> {
        let old = self.report.config_version;
        let voters = &self.report.voters;
        let quorum = QuorumPolicy::majority(voters);
        let matches_epoch = |plan: &HandoffPlan| {
            plan.version() == old
                && &plan.cut.voters == voters
                && voters.contains(&plan.remove)
                && plan.cut.signers.is_subset(voters)
                && quorum.acked(&plan.cut.signers)
        };
        let valid_ballot = |ballot: Ballot| ballot.round != 0 && voters.contains(&ballot.node);
        if self.report.voter != voter
            || !voters.contains(&voter)
            || old > config.version()
            || (old == config.version() && voters != config.voters())
            || self.promised.is_some_and(|ballot| !valid_ballot(ballot))
        {
            return Err(HandoffError::InvalidHistory);
        }
        for prepared in [&self.accepted, &self.issued].into_iter().flatten() {
            if !matches_epoch(&prepared.plan)
                || !valid_ballot(prepared.ballot)
                || self.promised.is_none_or(|ballot| ballot < prepared.ballot)
            {
                return Err(HandoffError::InvalidHistory);
            }
        }
        if self
            .issued
            .as_ref()
            .is_some_and(|proposal| proposal.ballot.node != voter)
        {
            return Err(HandoffError::InvalidHistory);
        }
        if let Some(chosen) = &self.chosen
            && (!matches_epoch(chosen.plan())
                || !chosen.signers.is_subset(voters)
                || !quorum.acked(&chosen.signers))
        {
            return Err(HandoffError::InvalidHistory);
        }
        if let Some(ready) = &self.ready {
            let plan = self
                .chosen
                .as_ref()
                .ok_or(HandoffError::InvalidHistory)?
                .plan();
            let mut successor = voters.clone();
            successor.remove(&plan.remove);
            if ready.voter != voter
                || ready.plan != plan.digest()?
                || Some(ready.successor.version()) != old.checked_add(1)
                || ready.successor.voters() != &successor
                || !successor.contains(&voter)
                || (self.activated.is_none() && old != config.version())
            {
                return Err(HandoffError::InvalidHistory);
            }
        }
        if let Some(activated) = &self.activated
            && (self
                .ready
                .as_ref()
                .is_none_or(|ready| !activated.matches(ready))
                || !activated.has_quorum()
                || config.version() < activated.successor.version()
                || (config.version() == activated.successor.version()
                    && config.voters() != activated.successor.voters())
                || !self.successor_commits.is_empty())
        {
            return Err(HandoffError::InvalidHistory);
        }
        Ok(())
    }

    fn check_ballot(&self, ballot: Ballot) -> Result<(), HandoffError> {
        if ballot.round == 0 || !self.report.voters.contains(&ballot.node) {
            return Err(HandoffError::InvalidBallot);
        }
        if let Some(promised) = self.promised
            && promised > ballot
        {
            return Err(HandoffError::HigherPromise(promised));
        }
        Ok(())
    }

    pub(crate) fn prepare(&mut self, ballot: Ballot) -> Result<HandoffPromise, HandoffError> {
        self.check_ballot(ballot)?;
        self.promised = Some(ballot);
        Ok(HandoffPromise {
            voter: self.report.voter,
            config_version: self.report.config_version,
            voters: self.report.voters.clone(),
            ballot,
            accepted: self.accepted.clone(),
        })
    }

    pub(crate) fn select(
        &mut self,
        ballot: Ballot,
        candidate: HandoffPlan,
        promises: impl IntoIterator<Item = HandoffPromise>,
    ) -> Result<PreparedHandoff, HandoffError> {
        if ballot.node != self.report.voter {
            return Err(HandoffError::InvalidBallot);
        }
        self.check_ballot(ballot)?;
        if let Some(issued) = &self.issued
            && issued.ballot == ballot
        {
            return Ok(issued.clone());
        }
        let mut signers = BTreeMap::new();
        for promise in promises {
            if promise.config_version != self.report.config_version
                || promise.voters != self.report.voters
            {
                return Err(HandoffError::ConfigurationChanged);
            }
            if promise.ballot != ballot || !self.report.voters.contains(&promise.voter) {
                return Err(HandoffError::MismatchedVote);
            }
            match signers.entry(promise.voter) {
                Entry::Vacant(entry) => {
                    entry.insert(promise.accepted);
                }
                Entry::Occupied(entry) if entry.get() != &promise.accepted => {
                    return Err(HandoffError::MismatchedVote);
                }
                Entry::Occupied(_) => {}
            }
        }
        let quorum = QuorumPolicy::majority(&self.report.voters);
        if signers.len() < quorum.ack_required {
            return Err(HandoffError::MissingMajority);
        }
        let mut accepted: Vec<_> = signers.into_values().flatten().collect();
        accepted.sort_unstable_by_key(|proposal| proposal.ballot);
        let plan = if let Some(highest) = accepted.pop() {
            if accepted
                .iter()
                .any(|vote| vote.ballot == highest.ballot && vote.plan != highest.plan)
            {
                return Err(HandoffError::ConflictingPlan);
            }
            highest.plan
        } else {
            candidate
        };
        let proposal = PreparedHandoff { ballot, plan };
        self.promised = Some(ballot);
        self.issued = Some(proposal.clone());
        Ok(proposal)
    }

    pub(crate) fn accept(
        &mut self,
        proposal: &PreparedHandoff,
    ) -> Result<HandoffVote, HandoffError> {
        self.check_ballot(proposal.ballot)?;
        if self
            .chosen
            .as_ref()
            .is_some_and(|chosen| chosen.plan() != proposal.plan())
        {
            return Err(HandoffError::ConflictingPlan);
        }
        if let Some(previous) = &self.accepted
            && previous.ballot == proposal.ballot
            && previous != proposal
        {
            return Err(HandoffError::ConflictingPlan);
        }
        self.promised = Some(proposal.ballot);
        self.accepted = Some(proposal.clone());
        Ok(HandoffVote {
            voter: self.report.voter,
            proposal: proposal.clone(),
        })
    }
}

/// Journal work to complete before publishing handoff evidence or consensus messages.
pub enum HandoffUpdate {
    State(HandoffState),
    Checkpoint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandoffError {
    ConfigurationChanged,
    NotVoter(NodeId),
    NoRemovalIntent,
    ConflictingReports(NodeId),
    MissingMajority,
    EpochNotSealed,
    PlanNotInstalled,
    InvalidBallot,
    HigherPromise(Ballot),
    MismatchedVote,
    ConflictingPlan,
    CutIncomplete,
    LocalReadinessRequired,
    InvalidHistory,
    NotSuccessorVoter(NodeId),
    MismatchedReadiness,
    MissingSuccessorMajority,
    RestartableVoter,
    JournalRequired,
}

impl std::fmt::Display for HandoffError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ConfigurationChanged => f.write_str("membership changed during handoff"),
            Self::NotVoter(node) => write!(f, "{node} does not vote in the old configuration"),
            Self::NoRemovalIntent => f.write_str("there is no executed removal intent"),
            Self::ConflictingReports(node) => write!(f, "conflicting seal reports from {node}"),
            Self::MissingMajority => f.write_str("handoff requires an old majority"),
            Self::EpochNotSealed => f.write_str("the old configuration has not sealed here"),
            Self::PlanNotInstalled => f.write_str("the chosen handoff plan is not installed"),
            Self::InvalidBallot => f.write_str("invalid handoff ballot"),
            Self::HigherPromise(ballot) => {
                write!(f, "voter already promised handoff ballot {ballot:?}")
            }
            Self::MismatchedVote => f.write_str("handoff vote does not match the requested ballot"),
            Self::ConflictingPlan => f.write_str("conflicting handoff plans in one ballot"),
            Self::CutIncomplete => f.write_str("the old cut still has unapplied decisions"),
            Self::LocalReadinessRequired => {
                f.write_str("the local replica has not frozen the certified history")
            }
            Self::InvalidHistory => f.write_str("the replica has no consistent replay history"),
            Self::NotSuccessorVoter(node) => write!(f, "{node} does not vote in the successor"),
            Self::MismatchedReadiness => {
                f.write_str("readiness receipts disagree on the handoff or history")
            }
            Self::MissingSuccessorMajority => f.write_str("handoff requires a successor majority"),
            Self::RestartableVoter => f.write_str("a restartable voter needs a durable epoch seal"),
            Self::JournalRequired => {
                f.write_str("durable handoff needs an installed replica journal")
            }
        }
    }
}

impl std::error::Error for HandoffError {}
