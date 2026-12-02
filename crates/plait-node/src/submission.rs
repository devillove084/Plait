use std::collections::BTreeMap;
use std::io;

use plait_consensus::ProposeError;
use plait_core::{Command, NodeId};
use plait_fabric::runtime::SubmissionValidation;
use plait_net::Wire;

use crate::{NodeState, retired_decoder_action};

const WAIT_MS: u64 = 2_000;
const MAX_PENDING: usize = 64;
const MAX_PENDING_BYTES: u64 = 4 * 1024 * 1024;

struct Pending {
    version: u64,
    expires_at: u64,
    bytes: u64,
    command: Command,
}

#[derive(Default)]
pub(super) struct PendingSubmissions {
    entries: BTreeMap<(NodeId, u64), Pending>,
    bytes: u64,
    applied: usize,
}

enum Admission {
    Propose,
    Replay,
    WaitForState(String),
    Reject(String),
}

impl NodeState {
    pub(super) async fn receive_submission(
        &mut self,
        from: NodeId,
        request: u64,
        command: Command,
        now: u64,
    ) -> io::Result<()> {
        let key = (from, request);
        if self.pending_submissions.entries.contains_key(&key) {
            return Ok(());
        }
        let admission = self.check_submission(&command);
        let wire = if matches!(admission, Admission::WaitForState(_))
            && self.decision_sync.catching_up(&self.replica)
        {
            let bytes = bincode::serialized_size(&command).unwrap_or(u64::MAX);
            let pending = &mut self.pending_submissions;
            if pending.entries.len() < MAX_PENDING && bytes <= MAX_PENDING_BYTES - pending.bytes {
                pending.bytes += bytes;
                pending.entries.insert(
                    key,
                    Pending {
                        version: self.replica.config().version(),
                        expires_at: now.saturating_add(WAIT_MS),
                        bytes,
                        command,
                    },
                );
                return Ok(());
            }
            retry(request, "replica catch-up queue is full")
        } else {
            self.admit_submission(request, command, admission, now)
        };
        self.persist()?;
        let _ = self.transport.send(from, wire).await;
        Ok(())
    }

    pub(super) async fn drive_submissions(&mut self, now: u64) -> io::Result<()> {
        if self.pending_submissions.entries.is_empty() {
            return Ok(());
        }
        let version = self.replica.config().version();
        let sealed = self.replica.epoch_sealed();
        let catching_up = self.decision_sync.catching_up(&self.replica);
        let applied = self.replica.executed_count();
        let history_changed = applied != self.pending_submissions.applied;
        self.pending_submissions.applied = applied;
        let runtime = self.replica.machine();
        let ready: Vec<_> = self
            .pending_submissions
            .entries
            .iter()
            .filter_map(|(&key, pending)| {
                (pending.version != version
                    || sealed
                    || pending.expires_at <= now
                    || !catching_up
                    || (history_changed
                        && !matches!(
                            runtime.validate_submission(&pending.command),
                            Err(SubmissionValidation::ReplicaState(_))
                        )))
                .then_some(key)
            })
            .collect();
        if ready.is_empty() {
            return Ok(());
        }
        let replies: Vec<_> = ready
            .into_iter()
            .map(|(from, request)| {
                let pending = self
                    .pending_submissions
                    .entries
                    .remove(&(from, request))
                    .expect("ready submission remains queued");
                self.pending_submissions.bytes -= pending.bytes;
                let wire = if pending.version != self.replica.config().version() {
                    retry(
                        request,
                        "configuration changed while waiting for replica state",
                    )
                } else if pending.expires_at <= now {
                    retry(request, "timed out waiting for replica state")
                } else {
                    let admission = self.check_submission(&pending.command);
                    self.admit_submission(request, pending.command, admission, now)
                };
                (from, wire)
            })
            .collect();
        self.persist()?;
        for (from, wire) in replies {
            let _ = self.transport.send(from, wire).await;
        }
        Ok(())
    }

    fn check_submission(&self, command: &Command) -> Admission {
        if !self.joined || !self.replica.config().is_voter(self.id) {
            return Admission::Reject("this node is not a voter".to_owned());
        }
        let runtime = self.replica.machine();
        if let Command::Serving(operation) = command
            && retired_decoder_action(&operation.action)
        {
            // A receipt may still be read after the decoder is retired.
            return match runtime.serving_receipt(operation.id) {
                Some(receipt) if receipt.operation == **operation => Admission::Replay,
                Some(_) => {
                    Admission::Reject("serving operation id already used for another action".into())
                }
                None => Admission::Reject(
                    "the native decoder is retired. Submit inference to the engine".into(),
                ),
            };
        }
        if self.replica.epoch_sealed() {
            return Admission::Reject(
                ProposeError::EpochSealed(self.replica.config().version()).to_string(),
            );
        }
        match runtime.validate_submission(command) {
            Ok(()) => Admission::Propose,
            Err(SubmissionValidation::Invalid(reason)) => Admission::Reject(reason),
            Err(SubmissionValidation::ReplicaState(reason)) => Admission::WaitForState(reason),
        }
    }

    fn admit_submission(
        &mut self,
        request: u64,
        command: Command,
        admission: Admission,
        now: u64,
    ) -> Wire {
        let result = match admission {
            Admission::Propose => self
                .replica
                .propose(command, now)
                .map(|_| ())
                .map_err(|error| error.to_string()),
            Admission::Replay => Ok(()),
            Admission::WaitForState(reason) | Admission::Reject(reason) => Err(reason),
        };
        Wire::Ack {
            request,
            ok: result.is_ok(),
            message: result.err().unwrap_or_default(),
        }
    }
}

fn retry(request: u64, reason: &str) -> Wire {
    Wire::SubmitRetry {
        request,
        reason: reason.to_owned(),
    }
}
