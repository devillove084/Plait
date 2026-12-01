//! Leaderless Plait ordering replication.
//!
//! Every voter can propose, every voter can recover, and no operation depends
//! on a distinguished rank. The only privileged thing in the protocol is a
//! ballot, which any node may raise.

pub mod execution;
mod handoff;
pub mod replica;
pub mod types;

pub use execution::{EdgeKinds, ExecutionGraph};
pub use handoff::{
    ChosenHandoff, HandoffCut, HandoffError, HandoffPlan, HandoffPromise, HandoffReady,
    HandoffState, HandoffUpdate, HandoffVote, PreparedHandoff, SealReport, SuccessorCertificate,
};
pub use replica::{Replica, StateMachine};
pub use types::{
    AcceptorState, Attrs, Ballot, InitialVote, InstanceId, Message, Options, Outbound, Phase,
    ProposeError, Record, RecoveryReport, ReplicaDelta, Snapshot, ValidationConflicts, Value,
    ValueState,
};
