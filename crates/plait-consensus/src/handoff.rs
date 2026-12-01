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
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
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
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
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

    pub(crate) fn version(&self) -> u64 {
        self.cut.config_version
    }

    pub(crate) fn validate(&self, config: &ClusterConfig) -> Result<(), HandoffError> {
        if self.version() != config.version() || &self.cut.voters != config.voters() {
            return Err(HandoffError::ConfigurationChanged);
        }
        if !config.staged_remove().contains(&self.remove) {
            return Err(HandoffError::NoRemovalIntent);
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedHandoff {
    ballot: Ballot,
    plan: HandoffPlan,
}

impl PreparedHandoff {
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffReady {
    pub(crate) voter: NodeId,
    pub(crate) plan: [u8; 32],
    pub(crate) successor: ClusterConfig,
    pub(crate) history: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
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
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffPromise {
    voter: NodeId,
    config_version: u64,
    voters: BTreeSet<NodeId>,
    ballot: Ballot,
    accepted: Option<PreparedHandoff>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffVote {
    voter: NodeId,
    proposal: PreparedHandoff,
}

pub(crate) struct SealedEpoch {
    pub report: SealReport,
    pub chosen: Option<ChosenHandoff>,
    pub ready: Option<HandoffReady>,
    pub successor_commits: BTreeMap<InstanceId, Value>,
    promised: Option<Ballot>,
    accepted: Option<PreparedHandoff>,
    issued: Option<PreparedHandoff>,
}

impl SealedEpoch {
    pub fn new(report: SealReport) -> Self {
        Self {
            report,
            chosen: None,
            ready: None,
            successor_commits: BTreeMap::new(),
            promised: None,
            accepted: None,
            issued: None,
        }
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

    pub fn prepare(&mut self, ballot: Ballot) -> Result<HandoffPromise, HandoffError> {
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

    pub fn select(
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

    pub fn accept(&mut self, proposal: &PreparedHandoff) -> Result<HandoffVote, HandoffError> {
        self.check_ballot(proposal.ballot)?;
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
        }
    }
}

impl std::error::Error for HandoffError {}
