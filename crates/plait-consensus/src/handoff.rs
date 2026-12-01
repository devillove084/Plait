use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use plait_core::{ClusterConfig, NodeId, QuorumPolicy};
use serde::{Deserialize, Serialize};

use crate::{Ballot, InstanceId};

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
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    promised: Option<Ballot>,
    accepted: Option<PreparedHandoff>,
    issued: Option<PreparedHandoff>,
}

impl SealedEpoch {
    pub fn new(report: SealReport) -> Self {
        Self {
            report,
            chosen: None,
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
        }
    }
}

impl std::error::Error for HandoffError {}
