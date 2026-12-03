use std::collections::{BTreeMap, BTreeSet, VecDeque};

use plait_consensus::{
    Attrs, Ballot, HandoffCut, HandoffError, HandoffPlan, InstanceId, Message, Options, Phase,
    PreparedHandoff, ProposeError, Record, RecoveryReport, Replica, Snapshot, StateMachine, Value,
};
use plait_core::{
    ClusterConfig, Command, MembershipChange, NodeId, QuorumPolicy, ShardId, TensorId, TensorKey,
};

#[derive(Default, Clone)]
struct Book {
    value: i64,
    applied: BTreeSet<InstanceId>,
    order: Vec<InstanceId>,
}

impl StateMachine for Book {
    fn apply(&mut self, instance: InstanceId, command: &Command) {
        if !self.applied.insert(instance) {
            return;
        }
        if let Command::Publish { values, .. } = command {
            self.value = values.first().copied().unwrap_or_default() as i64;
        }
        self.order.push(instance);
    }
}

struct Sim {
    nodes: BTreeMap<NodeId, Replica<Book>>,
    queue: VecDeque<(NodeId, NodeId, Message)>,
    blocked: BTreeSet<(NodeId, NodeId)>,
    now: u64,
    accepts: usize,
    recovers: usize,
    actions: Vec<&'static str>,
    options: Options,
}

impl Sim {
    fn new(ids: &[NodeId]) -> Self {
        let options = Options {
            fast_timeout_ms: 20,
            retry_ms: 30,
            recovery_after_ms: 100,
            retries_before_recovery: 2,
        };
        let config = ClusterConfig::bootstrap(ids.iter().copied());
        let nodes = ids
            .iter()
            .map(|id| {
                (
                    *id,
                    Replica::new(*id, config.clone(), Book::default(), options.clone()),
                )
            })
            .collect();
        Self {
            nodes,
            queue: VecDeque::new(),
            blocked: BTreeSet::new(),
            now: 1,
            accepts: 0,
            recovers: 0,
            actions: Vec::new(),
            options,
        }
    }

    fn drain_outbox(&mut self) {
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for from in ids {
            if let Some(replica) = self.nodes.get_mut(&from) {
                for outbound in replica.take_outbox() {
                    if matches!(outbound.message, Message::Accept { .. }) {
                        self.accepts += 1;
                    }
                    if matches!(outbound.message, Message::Recover { .. }) {
                        self.recovers += 1;
                    }
                    self.actions.push(match &outbound.message {
                        Message::PreAccept { .. } => "PreAccept",
                        Message::PreAcceptReply { .. } => "PreAcceptReply",
                        Message::Accept { .. } => "Accept",
                        Message::AcceptReply { .. } => "AcceptReply",
                        Message::Commit { .. } | Message::CommitInVersion { .. } => "Commit",
                        Message::Recover { .. } => "Recover",
                        Message::RecoverReply { .. } => "RecoverReply",
                        Message::RecoveryVote { .. } => "RecoverReply",
                        Message::ValidateRecovery { .. } => "ValidateRecovery",
                        Message::RecoveryValidation { .. } => "RecoveryValidation",
                        Message::TryPreAccept { .. } => "TryPreAccept",
                        Message::TryPreAcceptReply { .. } => "TryPreAcceptReply",
                        Message::HandoffRecovery(_) => "HandoffRecovery",
                        Message::HandoffLookup { .. } => "HandoffLookup",
                        Message::HandoffHint { .. } => "HandoffHint",
                    });
                    self.queue.push_back((from, outbound.to, outbound.message));
                }
            }
        }
    }

    fn propose(&mut self, node: NodeId, command: Command) -> InstanceId {
        self.now += 1;
        let id = self
            .nodes
            .get_mut(&node)
            .expect("node exists")
            .propose(command, self.now)
            .expect("proposal accepted");
        self.drain_outbox();
        id
    }

    fn deliver(&mut self, from: NodeId, to: NodeId, message: Message) {
        if self.blocked.contains(&(from, to)) {
            return;
        }
        if let Some(replica) = self.nodes.get_mut(&to) {
            replica.handle(from, message, self.now);
        }
    }

    fn pump(&mut self) {
        let mut steps = 0usize;
        while let Some((from, to, message)) = self.queue.pop_front() {
            self.deliver(from, to, message);
            self.drain_outbox();
            steps += 1;
            assert!(steps < 200_000, "message loop did not quiesce");
        }
    }

    fn deliver_where(&mut self, mut predicate: impl FnMut(&NodeId, &NodeId, &Message) -> bool) {
        let mut kept = VecDeque::new();
        while let Some((from, to, message)) = self.queue.pop_front() {
            if predicate(&from, &to, &message) {
                self.deliver(from, to, message);
                self.drain_outbox();
            } else {
                kept.push_back((from, to, message));
            }
        }
        self.queue = kept;
    }

    fn tick_all(&mut self, delta_ms: u64) {
        self.now += delta_ms;
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for id in ids {
            self.nodes.get_mut(&id).expect("node exists").tick(self.now);
        }
        self.drain_outbox();
    }

    fn book(&self, node: NodeId) -> &Book {
        self.nodes.get(&node).expect("node exists").machine()
    }

    fn assert_consistent(&self, expected_applied: usize) {
        let mut books = self.nodes.values().map(|replica| replica.machine());
        let first = books.next().expect("at least one node");
        assert_eq!(first.order.len(), expected_applied);
        for book in books {
            assert_eq!(book.order, first.order, "execution orders diverged");
            assert_eq!(book.value, first.value, "state diverged");
        }
        for (id, replica) in &self.nodes {
            assert!(
                replica.violations().is_empty(),
                "{id}: {:?}",
                replica.violations()
            );
        }
    }
}

fn node(label: &str) -> NodeId {
    NodeId::derive(label)
}

fn publish(value: i64) -> Command {
    Command::Publish {
        key: TensorKey::new(TensorId(42), ShardId(0)),
        version: value.unsigned_abs(),
        values: vec![value as f64],
    }
}

#[test]
fn single_proposal_commits_everywhere_without_accept() {
    let ids = [node("a"), node("b"), node("c")];
    let mut sim = Sim::new(&ids);
    sim.propose(ids[0], publish(7));
    sim.pump();
    sim.assert_consistent(1);
    assert_eq!(sim.book(ids[0]).value, 7);
    assert_eq!(
        sim.accepts, 0,
        "uncontended proposal should take the fast path"
    );
}

#[test]
fn concurrent_conflicting_proposals_converge() {
    let ids = [node("a"), node("b"), node("c")];
    let mut sim = Sim::new(&ids);
    for (index, id) in ids.iter().enumerate() {
        sim.propose(*id, publish(index as i64 + 1));
    }
    sim.pump();
    sim.assert_consistent(3);
    assert!(sim.accepts > 0, "conflicts should force the slow path");
    let value = sim.book(ids[0]).value;
    assert!((1..=3).contains(&value));
    assert!(ids.iter().all(|id| sim.book(*id).value == value));
}

#[test]
fn a_restarted_voter_orders_a_lagging_proposal_after_an_applied_conflict() {
    let first_voter = node("applied-first");
    let recovered_voter = node("applied-recovered");
    let lagging_voter = node("applied-lagging");
    let mut sim = Sim::new(&[first_voter, recovered_voter, lagging_voter]);
    let first = sim.propose(first_voter, publish(1));
    sim.deliver_where(|_, to, _| *to != lagging_voter);
    assert_eq!(sim.book(first_voter).order, [first]);
    assert_eq!(sim.book(recovered_voter).order, [first]);
    assert!(sim.book(lagging_voter).order.is_empty());

    let snapshot = sim.nodes[&recovered_voter].snapshot();
    sim.nodes.insert(
        recovered_voter,
        Replica::from_snapshot(recovered_voter, snapshot, sim.options.clone()),
    );
    let second = sim.propose(lagging_voter, publish(2));
    sim.deliver_where(|from, to, message| {
        *from != first_voter
            && *to != first_voter
            && !matches!(message, Message::Commit { id, .. } | Message::PreAccept { id, .. } if *id == first)
    });
    assert_eq!(sim.book(recovered_voter).order, [first, second]);
    assert!(sim.book(lagging_voter).order.is_empty());

    // Drop the original delivery. The lagging voter must fetch the decision.
    sim.queue.retain(|(_, to, message)| {
        *to != lagging_voter
            || !matches!(message, Message::Commit { id, .. } | Message::PreAccept { id, .. } if *id == first)
    });
    sim.tick_all(10);
    sim.pump();
    sim.assert_consistent(2);
    assert_eq!(sim.book(lagging_voter).order, [first, second]);
}

#[test]
fn minority_cannot_commit_but_majority_can() {
    let ids = [node("a"), node("b"), node("c"), node("d"), node("e")];
    let mut sim = Sim::new(&ids);
    sim.propose(ids[0], publish(9));

    // A's fast quorum needs three replicas. Cut A off from C, D, and E, so
    // only B's leg counts and no decision is possible.
    for peer in [ids[2], ids[3], ids[4]] {
        sim.blocked.insert((ids[0], peer));
    }
    sim.pump();
    assert_eq!(sim.nodes[&ids[0]].executed_count(), 0);
    assert_eq!(sim.accepts, 0);

    // Restore the link. A's retry reaches C, supplying the third fast-quorum
    // reply.
    for peer in [ids[2], ids[3], ids[4]] {
        sim.blocked.remove(&(ids[0], peer));
    }
    sim.tick_all(25);
    sim.pump();
    sim.assert_consistent(1);
    assert_eq!(sim.book(ids[0]).value, 9);
}

#[test]
fn recovery_after_proposer_stops() {
    let ids = [node("a"), node("b"), node("c")];
    let mut sim = Sim::new(&ids);
    let proposal = sim.propose(ids[0], publish(11));
    let trace = std::env::var_os("PLAIT_TLC_PARTITION_TRACE").is_some();
    let observe = |event, sim: &Sim| {
        if trace {
            let [a, b, c] = ids.map(|id| sim.book(id).order.len());
            let [value_a, value_b, value_c] =
                ids.map(|id| sim.nodes[&id].applied_current_decision(proposal));
            let boolean = |value| if value { "TRUE" } else { "FALSE" };
            let survivors_match = boolean(value_b.is_some() && value_b == value_c);
            let origin_matches = boolean(value_b.is_some() && value_b == value_a);
            println!(
                "PLAIT_TLC_PARTITION_TRACE [event |-> \"{event}\", applied |-> <<{a}, {b}, {c}>>, linksBlocked |-> {}, survivorsMatch |-> {survivors_match}, originMatches |-> {origin_matches}, survivorValue |-> {}]",
                sim.blocked.len(),
                sim.book(ids[1]).value
            );
        }
    };

    // Only B receives the preaccept before A is isolated from B and C.
    sim.deliver_where(|from, to, message| {
        *from == ids[0] && *to == ids[1] && matches!(message, Message::PreAccept { .. })
    });
    sim.blocked.insert((ids[0], ids[1]));
    sim.blocked.insert((ids[1], ids[0]));
    sim.blocked.insert((ids[0], ids[2]));
    sim.blocked.insert((ids[2], ids[0]));
    observe("partitioned", &sim);

    for _ in 0..6 {
        sim.tick_all(120);
        sim.pump();
    }
    assert_eq!(sim.book(ids[1]).value, 11, "B must recover the value");
    assert_eq!(sim.book(ids[1]).order.len(), 1);
    assert_eq!(sim.book(ids[2]).order.len(), 1);
    assert!(sim.book(ids[0]).order.is_empty());
    assert!(sim.recovers > 0);
    let decision = sim.nodes[&ids[1]]
        .applied_current_decision(proposal)
        .unwrap()
        .clone();
    assert_eq!(
        sim.nodes[&ids[2]].applied_current_decision(proposal),
        Some(&decision)
    );
    observe("majority_recovered", &sim);

    // Heal A. Its own watchdog should discover the committed value.
    sim.blocked.clear();
    sim.tick_all(1_000);
    sim.pump();
    sim.assert_consistent(1);
    assert_eq!(sim.book(ids[0]).value, 11);
    assert_eq!(
        sim.nodes[&ids[0]].applied_current_decision(proposal),
        Some(&decision)
    );
    observe("healed", &sim);

    sim.tick_all(1_000);
    sim.pump();
    sim.assert_consistent(1);
    for replica in sim.nodes.values() {
        assert_eq!(replica.applied_current_decision(proposal), Some(&decision));
    }
    observe("quiescent", &sim);
}

#[test]
fn membership_add_uses_snapshot_and_promotes_to_voter() {
    let ids = [node("a"), node("b"), node("c")];
    let joining = node("d");
    let mut sim = Sim::new(&ids);

    sim.propose(
        ids[0],
        Command::Membership(MembershipChange::StageAdd {
            node: joining,
            addr: "127.0.0.1:9004".to_owned(),
        }),
    );
    sim.pump();
    for id in &ids {
        assert!(sim.nodes[id].config().staged_add().contains(&joining));
        assert!(!sim.nodes[id].config().is_voter(joining));
    }

    // A snapshot carries the stage and the executed prefix.
    let snapshot = sim.nodes[&ids[0]].snapshot();
    let joined = Replica::<Book>::from_snapshot(joining, snapshot, sim.options.clone());
    sim.nodes.insert(joining, joined);

    sim.propose(
        ids[0],
        Command::Membership(MembershipChange::CommitAdd { node: joining }),
    );
    sim.pump();
    for id in &ids {
        assert!(sim.nodes[id].config().is_voter(joining));
    }
    assert!(sim.nodes[&joining].config().is_voter(joining));

    // The new voter can propose; four voters require a three-node quorum.
    sim.propose(joining, publish(5));
    sim.pump();
    sim.assert_consistent(3);
    assert_eq!(sim.book(joining).value, 5);
}

#[test]
fn membership_remove_excludes_node_from_quorum() {
    let ids = [node("a"), node("b"), node("c")];
    let mut sim = Sim::new(&ids);

    sim.propose(
        ids[0],
        Command::Membership(MembershipChange::StageRemove { node: ids[2] }),
    );
    sim.pump();
    sim.propose(
        ids[0],
        Command::Membership(MembershipChange::CommitRemove { node: ids[2] }),
    );
    sim.pump();

    for id in [ids[0], ids[1]] {
        assert!(!sim.nodes[&id].config().is_voter(ids[2]));
    }
    assert!(!sim.nodes[&ids[2]].config().is_voter(ids[2]));

    sim.propose(ids[1], publish(3));
    sim.pump();
    assert_eq!(sim.book(ids[0]).value, 3);
    assert_eq!(sim.book(ids[1]).value, 3);
    // The removed node was not part of the quorum and receives no commit.
    assert_eq!(sim.book(ids[2]).order.len(), 2);
}

#[test]
fn removal_intent_can_commit_when_the_target_is_unreachable() {
    let ids = [node("intent-a"), node("intent-b"), node("intent-c")];
    let mut sim = Sim::new(&ids);
    let target = ids[2];
    for survivor in [ids[0], ids[1]] {
        sim.blocked.insert((survivor, target));
        sim.blocked.insert((target, survivor));
    }
    let intent = sim.propose(
        ids[0],
        Command::Membership(MembershipChange::StageRemove { node: target }),
    );
    sim.pump();
    for survivor in [ids[0], ids[1]] {
        let replica = &sim.nodes[&survivor];
        assert!(sim.book(survivor).applied.contains(&intent));
        assert!(replica.config().staged_remove().contains(&target));
        assert!(replica.config().is_voter(target));
        assert_eq!(replica.config().version(), 0);
    }
    sim.propose(ids[1], publish(7));
    sim.pump();
    assert_eq!(sim.book(ids[0]).value, 7);
    assert_eq!(sim.book(ids[1]).value, 7);
}

#[test]
fn a_sealed_majority_reports_a_delayed_decision_and_refuses_new_votes() {
    let [target, first, second] = [
        node("fence-target"),
        node("fence-first"),
        node("fence-second"),
    ];
    let mut sim = Sim::new(&[target, first, second]);
    assert_eq!(
        sim.nodes.get_mut(&first).unwrap().seal_volatile_epoch(0),
        Err(HandoffError::NoRemovalIntent)
    );
    let intent = sim.propose(
        first,
        Command::Membership(MembershipChange::StageRemove { node: target }),
    );
    sim.pump();
    assert!(sim.book(first).applied.contains(&intent));

    let decided = sim.propose(target, publish(9));
    // The old proposer receives the vote that decides this instance. The
    // surviving voters have yet to receive its commit message.
    sim.deliver_where(|from, to, message| {
        (from == &target
            && to == &first
            && matches!(message, Message::PreAccept { id, .. } if *id == decided))
            || (from == &first
                && to == &target
                && matches!(message, Message::PreAcceptReply { id, .. } if *id == decided))
    });
    let delayed_commit = sim
        .queue
        .iter()
        .find_map(|(_, _, message)| match message {
            Message::Commit { id, .. } if *id == decided => Some(message.clone()),
            _ => None,
        })
        .expect("the old quorum made a decision");
    sim.queue.clear();
    assert!(sim.book(target).applied.contains(&decided));
    assert!(!sim.book(first).applied.contains(&decided));
    assert!(!sim.book(second).applied.contains(&decided));

    let first_report = sim
        .nodes
        .get_mut(&first)
        .unwrap()
        .seal_volatile_epoch(0)
        .unwrap();
    let second_report = sim
        .nodes
        .get_mut(&second)
        .unwrap()
        .seal_volatile_epoch(0)
        .unwrap();
    assert_eq!(
        sim.nodes.get_mut(&first).unwrap().seal_volatile_epoch(1),
        Err(HandoffError::ConfigurationChanged)
    );
    assert!(first_report.instances.contains(&decided));
    assert!(!second_report.instances.contains(&decided));

    let config = sim.nodes[&first].config();
    assert_eq!(
        HandoffCut::from_reports(config, [first_report.clone(), first_report.clone()]),
        Err(HandoffError::MissingMajority),
    );
    let mut stale = second_report.clone();
    stale.config_version += 1;
    assert_eq!(
        HandoffCut::from_reports(config, [first_report.clone(), stale]),
        Err(HandoffError::ConfigurationChanged),
    );
    let mut inconsistent = second_report.clone();
    inconsistent.instances.insert(decided);
    assert_eq!(
        HandoffCut::from_reports(config, [second_report.clone(), inconsistent]),
        Err(HandoffError::ConflictingReports(second)),
    );
    let cut = HandoffCut::from_reports(config, [first_report, second_report.clone()]).unwrap();
    assert_eq!(cut.signers(), &BTreeSet::from([first, second]));
    assert!(cut.instances().contains(&decided));

    assert_eq!(
        sim.nodes
            .get_mut(&first)
            .unwrap()
            .propose(publish(11), sim.now),
        Err(ProposeError::EpochSealed(0))
    );
    let fresh = sim.propose(target, publish(12));
    sim.pump();
    let attrs = Attrs::new(1, BTreeSet::new());
    let ballot = Ballot::new(1, target);
    let quorum = QuorumPolicy::majority(sim.nodes[&target].config().voters());
    for to in [first, second] {
        for message in [
            Message::Recover {
                id: fresh,
                ballot,
                config_version: 0,
            },
            Message::TryPreAccept {
                id: fresh,
                command: publish(12),
                attrs: attrs.clone(),
                ballot,
                quorum: quorum.clone(),
                config_version: 0,
            },
            Message::Accept {
                id: fresh,
                command: publish(12),
                attrs: attrs.clone(),
                ballot,
                quorum: quorum.clone(),
                config_version: 0,
            },
        ] {
            sim.deliver(target, to, message);
        }
        let replica = sim.nodes.get_mut(&to).unwrap();
        assert!(replica.take_outbox().is_empty());
        let (snapshot, acceptor) = replica.durable_snapshot();
        assert!(!acceptor.promises.contains_key(&fresh));
        assert!(!snapshot.records.iter().any(|(id, _)| *id == fresh));
        sim.deliver(target, to, delayed_commit.clone());
    }
    sim.tick_all(500);
    sim.pump();
    for voter in [first, second] {
        assert_eq!(sim.book(voter).value, 9);
        assert!(!sim.book(voter).applied.contains(&fresh));
        assert!(sim.nodes[&voter].violations().is_empty());
    }
    assert!(!sim.book(target).applied.contains(&fresh));
    sim.deliver(
        target,
        first,
        Message::Recover {
            id: decided,
            ballot: Ballot::zero(target),
            config_version: 0,
        },
    );
    assert!(sim.nodes.get_mut(&first).unwrap().take_outbox().iter().any(
        |reply| matches!(&reply.message,
            Message::RecoverReply { id, state: Some(state), .. }
            if *id == decided && state.phase == Phase::Committed
        )
    ));
    assert_eq!(
        sim.nodes.get_mut(&second).unwrap().seal_volatile_epoch(0),
        Ok(second_report),
        "the original seal report stays stable across retries"
    );
}

#[test]
fn chosen_cut_recovers_a_pending_instance_after_its_proposer_crashes() {
    let trace = std::env::var_os("PLAIT_TLC_ACCEPTOR_TRACE").is_some();
    let successor_trace = std::env::var_os("PLAIT_TLC_SUCCESSOR_TRACE").is_some();
    let activation_trace = std::env::var_os("PLAIT_TLC_ACTIVATION_TRACE").is_some();
    let [target, first, second] = [node("cut-target"), node("cut-first"), node("cut-second")];
    let mut sim = Sim::new(&[target, first, second]);
    sim.propose(
        first,
        Command::Membership(MembershipChange::StageRemove { node: target }),
    );
    sim.pump();

    let mut restartable =
        Replica::<Book>::from_snapshot(first, sim.nodes[&first].snapshot(), sim.options.clone());
    restartable.track_deltas();
    assert_eq!(
        restartable.seal_volatile_epoch(0),
        Err(HandoffError::RestartableVoter)
    );

    let pending = sim.propose(target, publish(15));
    sim.deliver_where(|from, to, message| {
        *from == target
            && *to == first
            && matches!(message, Message::PreAccept { id, .. } if *id == pending)
    });
    sim.queue.clear();
    assert!(!sim.book(target).applied.contains(&pending));
    sim.nodes.remove(&target);
    let reports = [first, second].map(|node| {
        sim.nodes
            .get_mut(&node)
            .unwrap()
            .seal_volatile_epoch(0)
            .unwrap()
    });
    assert!(reports[0].instances.contains(&pending));
    assert!(!reports[1].instances.contains(&pending));
    if trace {
        let live = trace_nodes(&sim.nodes.keys().copied().collect());
        let old = trace_nodes(&reports[0].voters);
        let witnesses = reports
            .iter()
            .filter(|report| report.instances.contains(&pending))
            .count();
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"old_proposer_crashed\", id |-> \"{pending:?}\", proposer |-> \"{target}\", old |-> {{{old}}}, live |-> {{{live}}}, witnesses |-> {witnesses}]",
        );
    }
    let config = sim.nodes[&first].config();
    let plan = HandoffPlan::new(
        config,
        target,
        HandoffCut::from_reports(config, reports).unwrap(),
    )
    .unwrap();
    let ballot = Ballot::new(1, first);
    let promises = [first, second].map(|node| {
        sim.nodes
            .get_mut(&node)
            .unwrap()
            .prepare_handoff(0, ballot)
            .unwrap()
    });
    let proposal = sim
        .nodes
        .get_mut(&first)
        .unwrap()
        .select_handoff(ballot, plan, promises)
        .unwrap();
    let votes = [first, second].map(|node| {
        sim.nodes
            .get_mut(&node)
            .unwrap()
            .accept_handoff(&proposal)
            .unwrap()
    });
    assert_eq!(
        proposal.certify([votes[0].clone()]),
        Err(HandoffError::MissingMajority)
    );
    let chosen = proposal.certify(votes).unwrap();
    assert_eq!(chosen.signers(), &BTreeSet::from([first, second]));
    if trace {
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"cut_certified\", voters |-> {{{}}}, cut |-> {{{}}}, remove |-> \"{}\"]",
            trace_nodes(chosen.signers()),
            trace_instances(chosen.plan().cut().instances()),
            chosen.plan().removed_voter(),
        );
    }

    let delayed_ballot = Ballot::new(99, first);
    let prepare = Message::Recover {
        id: pending,
        ballot: delayed_ballot,
        config_version: 0,
    };
    sim.deliver(
        first,
        second,
        Message::HandoffRecovery(Box::new(prepare.clone())),
    );
    let premature_votes = sim.nodes.get_mut(&second).unwrap().take_outbox().len();
    assert_eq!(premature_votes, 0);
    assert_eq!(
        sim.nodes[&second].handoff_remaining(),
        Err(HandoffError::PlanNotInstalled)
    );
    for voter in [first, second] {
        sim.nodes
            .get_mut(&voter)
            .unwrap()
            .install_handoff(chosen.clone())
            .unwrap();
        assert_eq!(
            sim.nodes[&voter].handoff_remaining(),
            Ok(BTreeSet::from([pending]))
        );
        let rejected = sim.nodes.get_mut(&voter).unwrap().mark_handoff_ready();
        assert_eq!(rejected, Err(HandoffError::CutIncomplete));
        if successor_trace {
            eprintln!(
                "PLAIT_TLC_SUCCESSOR_TRACE [event |-> \"waiting_for_cut\", voter |-> \"{voter}\", pending |-> \"{pending:?}\", receipts |-> {}]",
                usize::from(rejected.is_ok()),
            );
        }
    }

    // Reject a delayed pre-seal prepare for a real cut member and a tagged
    // prepare for an instance or sender outside the authorized scope.
    let outside = InstanceId {
        counter: pending.counter + 1,
        ..pending
    };
    sim.deliver(first, second, prepare.clone());
    sim.deliver(target, second, Message::HandoffRecovery(Box::new(prepare)));
    sim.deliver(
        first,
        second,
        Message::HandoffRecovery(Box::new(Message::Recover {
            id: outside,
            ballot: delayed_ballot,
            config_version: 0,
        })),
    );
    let unscoped_votes = sim.nodes.get_mut(&second).unwrap().take_outbox().len();
    assert_eq!(unscoped_votes, 0);
    assert!(sim.nodes[&second].durable_snapshot().1.promises.is_empty());
    assert_eq!(
        sim.nodes
            .get_mut(&second)
            .unwrap()
            .propose(publish(16), sim.now),
        Err(ProposeError::EpochSealed(0))
    );

    sim.tick_all(500);
    let dropped = sim
        .queue
        .iter()
        .filter(|(from, to, message)| {
            *from == first && *to == second && matches!(message, Message::HandoffRecovery(_))
        })
        .count();
    assert_eq!(dropped, 1);
    sim.queue.clear();
    assert!(!sim.book(first).applied.contains(&pending));
    assert!(!sim.book(second).applied.contains(&pending));
    if trace {
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"first_prepare_dropped\", dropped |-> {dropped}, premature_votes |-> {premature_votes}, unscoped_votes |-> {unscoped_votes}, outside |-> \"{outside:?}\"]",
        );
    }
    sim.tick_all(60);
    sim.pump();
    assert!(sim.actions.contains(&"HandoffRecovery"));
    for voter in [first, second] {
        assert_eq!(sim.nodes[&voter].handoff_remaining(), Ok(BTreeSet::new()));
        assert!(sim.book(voter).applied.contains(&pending));
        assert_eq!(sim.book(voter).value, 15);
        assert_eq!(sim.nodes[&voter].config().version(), 0);
    }
    sim.assert_consistent(2);
    if trace {
        let finished = [first, second]
            .into_iter()
            .filter(|voter| {
                sim.book(*voter).applied.contains(&pending)
                    && sim.nodes[voter].handoff_remaining() == Ok(BTreeSet::new())
            })
            .collect();
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"cut_executed\", id |-> \"{pending:?}\", voters |-> {{{}}}, version |-> {}]",
            trace_nodes(&finished),
            sim.nodes[&first].config().version(),
        );
    }
    let ready = sim
        .nodes
        .get_mut(&first)
        .unwrap()
        .mark_handoff_ready()
        .unwrap();
    let duplicate = chosen.certify_successor([ready.clone(), ready.clone()]);
    assert_eq!(duplicate, Err(HandoffError::MissingSuccessorMajority));

    // A lagging voter can get the recovered decision from a frozen voter.
    let executed = sim.nodes[&first].executed_count();
    let before = sim.nodes[&first].durable_snapshot().1.promises.clone();
    sim.deliver(
        second,
        first,
        Message::HandoffRecovery(Box::new(Message::Recover {
            id: pending,
            ballot: Ballot::new(100, second),
            config_version: 0,
        })),
    );
    let replies = sim.nodes.get_mut(&first).unwrap().take_outbox().into_iter().filter(|out| {
        out.to == second && matches!(out.message, Message::RecoverReply { id, state: Some(_), .. } if id == pending)
    }).count();
    assert_eq!(replies, 1);
    assert_eq!(sim.nodes[&first].durable_snapshot().1.promises, before);
    sim.deliver(
        target,
        first,
        Message::Commit {
            id: outside,
            value: Value {
                command: publish(16),
                attrs: Attrs::default(),
                ballot: Ballot::zero(target),
            },
        },
    );
    assert_eq!(sim.book(first).value, 15);
    assert_eq!(
        sim.nodes.get_mut(&first).unwrap().mark_handoff_ready(),
        Ok(ready.clone())
    );
    if successor_trace {
        eprintln!(
            "PLAIT_TLC_SUCCESSOR_TRACE [event |-> \"frozen\", voter |-> \"{first}\", lookup |-> \"{pending:?}\", late |-> \"{outside:?}\", readReplies |-> {replies}, executedBefore |-> {executed}, executedAfter |-> {}, promisesUnchanged |-> {}, duplicateCertificates |-> {}]",
            sim.nodes[&first].executed_count(),
            if sim.nodes[&first].durable_snapshot().1.promises == before {
                "TRUE"
            } else {
                "FALSE"
            },
            usize::from(duplicate.is_ok()),
        );
    }

    let mut divergent =
        Replica::<Book>::from_snapshot(second, sim.nodes[&second].snapshot(), sim.options.clone());
    divergent.seal_volatile_epoch(0).unwrap();
    divergent.install_handoff(chosen.clone()).unwrap();
    divergent.handle(
        target,
        Message::Commit {
            id: outside,
            value: Value {
                command: publish(16),
                attrs: Attrs::default(),
                ballot: Ballot::zero(target),
            },
        },
        sim.now,
    );
    let mixed = chosen.certify_successor([ready.clone(), divergent.mark_handoff_ready().unwrap()]);
    assert_eq!(mixed, Err(HandoffError::MismatchedReadiness));

    let ready_second = sim
        .nodes
        .get_mut(&second)
        .unwrap()
        .mark_handoff_ready()
        .unwrap();
    let certificate = chosen
        .certify_successor([ready.clone(), ready_second.clone()])
        .unwrap();
    assert_eq!(
        chosen.certify_successor([ready_second, ready]),
        Ok(certificate.clone())
    );
    let successor = BTreeSet::from([first, second]);
    assert_eq!(certificate.signers(), &successor);
    assert_eq!(certificate.successor().voters(), &successor);
    assert_eq!(certificate.successor().version(), 1);
    if successor_trace {
        eprintln!(
            "PLAIT_TLC_SUCCESSOR_TRACE [event |-> \"certified\", old |-> {{{}}}, selectedBy |-> {{{}}}, cut |-> {{{}}}, removed |-> \"{target}\", ready |-> {{{}}}, successor |-> {{{}}}, mixedCertificates |-> {}, oldVersion |-> {}, nextVersion |-> {}]",
            trace_nodes(&BTreeSet::from([target, first, second])),
            trace_nodes(chosen.signers()),
            trace_instances(chosen.plan().cut().instances()),
            trace_nodes(certificate.signers()),
            trace_nodes(certificate.successor().voters()),
            usize::from(mixed.is_ok()),
            sim.nodes[&first].config().version(),
            certificate.successor().version(),
        );
    }
    assert_eq!(
        divergent.activate_handoff(&certificate),
        Err(HandoffError::MismatchedReadiness)
    );
    let lagging = sim.nodes[&second].snapshot();
    let mut unready = Replica::<Book>::from_snapshot(second, lagging, sim.options.clone());
    assert_eq!(
        unready.activate_handoff(&certificate),
        Err(HandoffError::LocalReadinessRequired)
    );
    assert_eq!(
        sim.nodes
            .get_mut(&first)
            .unwrap()
            .activate_handoff(&certificate),
        Ok(true)
    );
    assert_eq!(
        sim.nodes
            .get_mut(&first)
            .unwrap()
            .activate_handoff(&certificate),
        Ok(false)
    );
    assert_eq!(sim.nodes[&second].config().version(), 0);
    if activation_trace {
        eprintln!(
            "PLAIT_TLC_ACTIVATION_TRACE [event |-> \"first_active\", old |-> {{{}}}, removed |-> \"{target}\", signers |-> {{{}}}, active |-> {{\"{first}\"}}, firstVersion |-> {}, secondVersion |-> {}]",
            trace_nodes(&BTreeSet::from([target, first, second])),
            trace_nodes(certificate.signers()),
            sim.nodes[&first].config().version(),
            sim.nodes[&second].config().version(),
        );
    }

    sim.deliver(
        second,
        first,
        Message::HandoffRecovery(Box::new(Message::Recover {
            id: pending,
            ballot: Ballot::new(101, second),
            config_version: 0,
        })),
    );
    let replies = sim.nodes.get_mut(&first).unwrap().take_outbox().into_iter().filter(|out| {
        out.to == second && matches!(out.message, Message::RecoverReply { id, state: Some(_), config_version: 0 } if id == pending)
    }).count();
    assert_eq!(replies, 1);
    let old_message = Message::Commit {
        id: outside,
        value: Value {
            command: publish(16),
            attrs: Attrs::default(),
            ballot: Ballot::zero(target),
        },
    };
    // A surviving sender can still have an old announcement in flight.
    sim.deliver(second, first, old_message.clone());
    assert!(!sim.book(first).applied.contains(&outside));
    let command = sim.propose(first, publish(20));
    sim.pump();
    let early_applied = successor
        .iter()
        .filter(|&&id| sim.book(id).applied.contains(&command))
        .count();
    assert_eq!(early_applied, 0);
    if activation_trace {
        eprintln!(
            "PLAIT_TLC_ACTIVATION_TRACE [event |-> \"fenced\", oldReadReplies |-> {replies}, earlyApplied |-> {early_applied}, oldCommitsApplied |-> {}]",
            usize::from(sim.book(first).applied.contains(&outside))
        );
    }
    assert_eq!(
        sim.nodes
            .get_mut(&second)
            .unwrap()
            .activate_handoff(&certificate),
        Ok(true)
    );
    if activation_trace {
        eprintln!(
            "PLAIT_TLC_ACTIVATION_TRACE [event |-> \"second_active\", active |-> {{{}}}, version |-> {}]",
            trace_nodes(&successor),
            sim.nodes[&second].config().version()
        );
    }
    sim.tick_all(35);
    sim.pump();
    sim.assert_consistent(3);
    let mut restarted =
        Replica::<Book>::from_snapshot(first, sim.nodes[&first].snapshot(), sim.options.clone());
    restarted.handle(second, old_message, sim.now);
    assert!(!restarted.machine().applied.contains(&outside));
    assert_eq!(restarted.machine().value, 20);
    if activation_trace {
        let applied = successor
            .iter()
            .filter(|&&id| sim.book(id).applied.contains(&command))
            .copied()
            .collect();
        eprintln!(
            "PLAIT_TLC_ACTIVATION_TRACE [event |-> \"committed\", applied |-> {{{}}}, version |-> {}, restartOldCommitsApplied |-> {}]",
            trace_nodes(&applied),
            sim.nodes[&first].config().version(),
            usize::from(restarted.machine().applied.contains(&outside))
        );
    }
}

#[test]
fn late_successor_replays_queued_decisions_and_discards_unchosen_work() {
    let [removed, a, b, c, lagging] = [
        node("unused-old-voter"),
        node("cut-a"),
        node("cut-b"),
        node("cut-c"),
        node("lagging-successor"),
    ];
    let mut sim = Sim::new(&[removed, a, b, c, lagging]);
    sim.propose(
        a,
        Command::Membership(MembershipChange::StageRemove { node: removed }),
    );
    sim.pump();

    // Only the survivor outside the old seal quorum stored this proposal.
    let abandoned = sim.propose(lagging, publish(7));
    sim.queue.clear();
    sim.nodes.remove(&removed);
    let quorum = [a, b, c];
    let reports = quorum.map(|id| {
        sim.nodes
            .get_mut(&id)
            .unwrap()
            .seal_volatile_epoch(0)
            .unwrap()
    });
    let config = sim.nodes[&a].config();
    let cut = HandoffCut::from_reports(config, reports).unwrap();
    assert!(!cut.instances().contains(&abandoned));
    let plan = HandoffPlan::new(config, removed, cut).unwrap();
    let ballot = Ballot::new(1, a);
    let promises = quorum.map(|id| {
        sim.nodes
            .get_mut(&id)
            .unwrap()
            .prepare_handoff(0, ballot)
            .unwrap()
    });
    let prepared = sim
        .nodes
        .get_mut(&a)
        .unwrap()
        .select_handoff(ballot, plan, promises)
        .unwrap();
    let votes = quorum.map(|id| {
        sim.nodes
            .get_mut(&id)
            .unwrap()
            .accept_handoff(&prepared)
            .unwrap()
    });
    let chosen = prepared.certify(votes).unwrap();
    let lagging_replica = sim.nodes.get_mut(&lagging).unwrap();
    assert!(
        lagging_replica
            .seal_volatile_epoch(0)
            .unwrap()
            .instances
            .contains(&abandoned)
    );
    for replica in sim.nodes.values_mut() {
        replica.install_handoff(chosen.clone()).unwrap();
    }
    let receipts = quorum.map(|id| {
        sim.nodes
            .get_mut(&id)
            .unwrap()
            .mark_handoff_ready()
            .unwrap()
    });
    let certificate = chosen.certify_successor(receipts).unwrap();
    for id in quorum {
        assert!(
            sim.nodes
                .get_mut(&id)
                .unwrap()
                .activate_handoff(&certificate)
                .unwrap()
        );
    }
    let already_committed = sim.propose(a, publish(5));
    sim.pump();
    assert!(
        quorum
            .iter()
            .all(|&id| sim.book(id).applied.contains(&already_committed))
    );
    assert!(!sim.book(lagging).applied.contains(&already_committed));
    let lagging_replica = sim.nodes.get_mut(&lagging).unwrap();
    lagging_replica.mark_handoff_ready().unwrap();
    assert!(lagging_replica.activate_handoff(&certificate).unwrap());
    assert!(
        lagging_replica
            .machine()
            .applied
            .contains(&already_committed)
    );
    assert!(
        !sim.nodes[&lagging]
            .snapshot()
            .records
            .iter()
            .any(|(id, _)| *id == abandoned)
    );
    let next = sim.propose(lagging, publish(8));
    assert_eq!(next.counter, abandoned.counter + 1);
    assert!(sim.queue.iter().any(|(_, _, message)| {
        matches!(message, Message::PreAccept { id, attrs, config_version: 1, .. }
            if *id == next && !attrs.deps.contains(&abandoned))
    }));
    sim.pump();
    sim.assert_consistent(3);
}

#[test]
fn an_unstaged_survivor_can_learn_the_removal_decision_from_a_sealed_voter() {
    let [left, right, removed] = [
        node("stage-left"),
        node("stage-right"),
        node("stage-departed"),
    ];
    let mut sim = Sim::new(&[left, right, removed]);
    let intent = sim.propose(
        left,
        Command::Membership(MembershipChange::StageRemove { node: removed }),
    );
    sim.deliver_where(|from, to, message| {
        (*from == left
            && *to == right
            && matches!(message, Message::PreAccept { id, .. } if *id == intent))
            || (*from == right
                && *to == left
                && matches!(message, Message::PreAcceptReply { id, .. } if *id == intent))
    });
    assert!(sim.nodes[&left].config().staged_remove().contains(&removed));
    assert!(
        !sim.nodes[&right]
            .config()
            .staged_remove()
            .contains(&removed)
    );
    sim.queue.clear();
    sim.nodes.remove(&removed);
    sim.nodes
        .get_mut(&left)
        .unwrap()
        .seal_volatile_epoch(0)
        .unwrap();
    let promises = sim.nodes[&left].durable_snapshot().1.promises;
    sim.tick_all(500);
    sim.pump();
    assert!(
        sim.nodes[&right]
            .config()
            .staged_remove()
            .contains(&removed)
    );
    assert_eq!(sim.nodes[&left].durable_snapshot().1.promises, promises);
    assert!(
        sim.nodes
            .get_mut(&right)
            .unwrap()
            .seal_volatile_epoch(0)
            .is_ok()
    );
}

#[test]
fn handoff_recovers_a_dependency_missing_at_the_new_proposer() {
    let trace = std::env::var_os("PLAIT_TLC_ACCEPTOR_TRACE").is_some();
    let [target, witness, proposer] = [
        node("missing-owner"),
        node("missing-witness"),
        node("missing-proposer"),
    ];
    let mut sim = Sim::new(&[target, witness, proposer]);
    let intent = sim.propose(
        witness,
        Command::Membership(MembershipChange::StageRemove { node: target }),
    );
    sim.pump();

    let dependency = sim.propose(target, publish(7));
    sim.deliver_where(|from, to, message| {
        *from == target
            && *to == witness
            && matches!(message, Message::PreAccept { id, .. } if *id == dependency)
    });
    sim.queue.clear();
    let dependent = sim.propose(target, publish(9));
    sim.deliver_where(|from, to, message| match message {
        Message::PreAccept { id, .. } => *from == target && *to == proposer && *id == dependent,
        Message::PreAcceptReply { id, .. } => {
            *from == proposer && *to == target && *id == dependent
        }
        _ => false,
    });
    let late_decision = sim
        .queue
        .iter()
        .find_map(|(_, _, message)| {
            matches!(message, Message::Commit { id, .. } if *id == dependent)
                .then(|| message.clone())
        })
        .expect("the dependent instance was decided by the old quorum");
    let Message::Commit { value, .. } = &late_decision else {
        unreachable!()
    };
    assert!(value.attrs.deps.contains(&dependency));
    sim.deliver(target, proposer, late_decision.clone());
    sim.queue.clear();
    sim.nodes.remove(&target);
    assert_eq!(sim.book(proposer).order, [intent]);
    assert!(
        !sim.nodes[&proposer]
            .snapshot()
            .records
            .iter()
            .any(|(id, _)| *id == dependency)
    );

    let reports = [witness, proposer].map(|node| {
        sim.nodes
            .get_mut(&node)
            .unwrap()
            .seal_volatile_epoch(0)
            .unwrap()
    });
    assert!(
        reports[1].instances.contains(&dependency),
        "the missing dependency is in the seal"
    );
    let config = sim.nodes[&proposer].config();
    let plan = HandoffPlan::new(
        config,
        target,
        HandoffCut::from_reports(config, reports).unwrap(),
    )
    .unwrap();
    let ballot = Ballot::new(1, proposer);
    let promises = [witness, proposer].map(|node| {
        sim.nodes
            .get_mut(&node)
            .unwrap()
            .prepare_handoff(0, ballot)
            .unwrap()
    });
    let prepared = sim
        .nodes
        .get_mut(&proposer)
        .unwrap()
        .select_handoff(ballot, plan, promises)
        .unwrap();
    let votes = [witness, proposer].map(|node| {
        sim.nodes
            .get_mut(&node)
            .unwrap()
            .accept_handoff(&prepared)
            .unwrap()
    });
    let chosen = prepared.certify(votes).unwrap();
    if trace {
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"missing_at_seal\", dependency |-> \"{dependency:?}\", dependent |-> \"{dependent:?}\", cut |-> {{{}}}, deps |-> {{{}}}]",
            trace_instances(chosen.plan().cut().instances()),
            trace_instances(&value.attrs.deps),
        );
    }
    for node in [witness, proposer] {
        sim.nodes
            .get_mut(&node)
            .unwrap()
            .install_handoff(chosen.clone())
            .unwrap();
    }

    // Only the replica missing the command runs its watchdog.
    sim.now += 500;
    sim.nodes.get_mut(&proposer).unwrap().tick(sim.now);
    sim.drain_outbox();
    let is_lookup = |from: &NodeId, to: &NodeId, message: &Message| {
        *from == proposer
            && *to == witness
            && matches!(message,
                Message::HandoffRecovery(inner)
                    if matches!(inner.as_ref(), Message::HandoffLookup { id, .. } if *id == dependency))
    };
    let dropped = sim
        .queue
        .iter()
        .filter(|(from, to, msg)| is_lookup(from, to, msg))
        .count();
    assert_eq!(dropped, 1);
    sim.queue.clear();
    sim.now += sim.options.retry_ms;
    sim.nodes.get_mut(&proposer).unwrap().tick(sim.now);
    sim.drain_outbox();
    let before = sim.nodes[&witness].durable_snapshot().1;
    sim.deliver_where(is_lookup);
    let after = sim.nodes[&witness].durable_snapshot().1;
    assert_eq!(before.promises, after.promises);
    assert_eq!(before.initial_votes, after.initial_votes);
    let hint = sim
        .queue
        .iter()
        .find_map(|(from, to, message)| match message {
            Message::HandoffRecovery(inner) if *from == witness && *to == proposer => {
                matches!(inner.as_ref(), Message::HandoffHint { id, .. } if *id == dependency)
                    .then(|| inner.as_ref().clone())
            }
            _ => None,
        })
        .expect("the witness replied without voting");
    sim.queue.clear();
    sim.deliver(witness, proposer, hint.clone());
    assert!(
        sim.nodes
            .get_mut(&proposer)
            .unwrap()
            .take_outbox()
            .is_empty()
    );

    // A hint with the same quorum but a different payload must never become
    // a proposal. The original command is selected from recovery votes.
    let Message::HandoffHint {
        id,
        ballot,
        command: Command::Publish {
            version: original_version,
            ..
        },
        ..
    } = hint
    else {
        unreachable!()
    };
    if trace {
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"read_only_hint\", id |-> \"{id:?}\", dropped |-> {dropped}, original_value |-> {original_version}, new_promises |-> {}]",
            after.promises.len() - before.promises.len(),
        );
    }
    let hinted_version = 999;
    let hint = Message::HandoffHint {
        id,
        command: publish(hinted_version as i64),
        ballot,
        config_version: 0,
    };
    sim.deliver(witness, proposer, Message::HandoffRecovery(Box::new(hint)));
    let (snapshot, acceptor) = sim.nodes[&proposer].durable_snapshot();
    assert!(acceptor.promises.contains_key(&dependency));
    assert!(!snapshot.records.iter().any(|(id, _)| *id == dependency));
    assert_eq!(sim.book(proposer).order, [intent]);
    sim.drain_outbox();
    if trace {
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"recovery_promised\", id |-> \"{dependency:?}\", ballot_round |-> {}, hint_value |-> {hinted_version}, local_records |-> {}]",
            acceptor.promises[&dependency].round,
            snapshot
                .records
                .iter()
                .filter(|(id, _)| *id == dependency)
                .count(),
        );
    }
    sim.pump();
    assert_eq!(sim.book(proposer).order, [intent, dependency, dependent]);
    assert_eq!(sim.book(proposer).value, 9);
    sim.deliver(proposer, witness, late_decision);
    sim.drain_outbox();
    sim.pump();
    let mut chosen_values = BTreeSet::new();
    for voter in [witness, proposer] {
        let (snapshot, _) = sim.nodes[&voter].durable_snapshot();
        let (_, record) = snapshot
            .records
            .iter()
            .find(|(id, _)| *id == dependency)
            .unwrap();
        assert_eq!(record.value.command, publish(7));
        if let Command::Publish { version, .. } = record.value.command {
            chosen_values.insert(version);
        }
        assert_eq!(sim.nodes[&voter].handoff_remaining(), Ok(BTreeSet::new()));
    }
    sim.assert_consistent(3);
    if trace {
        let order = sim
            .book(proposer)
            .order
            .iter()
            .skip(1)
            .map(|id| format!("\"{id:?}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let values = chosen_values
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"dependent_executed\", order |-> <<{order}>>, chosen_values |-> {{{values}}}]",
        );
    }
}

#[test]
fn overlapping_majorities_choose_one_handoff_plan() {
    let [a, b, c] = [node("choice-a"), node("choice-b"), node("choice-c")];
    let mut sim = Sim::new(&[a, b, c]);
    let first_ballot = Ballot::new(1, a);
    assert_eq!(
        sim.nodes
            .get_mut(&a)
            .unwrap()
            .prepare_handoff(0, first_ballot),
        Err(HandoffError::EpochNotSealed)
    );
    for remove in [a, c] {
        sim.propose(
            b,
            Command::Membership(MembershipChange::StageRemove { node: remove }),
        );
        sim.pump();
    }
    let [report_a, report_b, report_c] = [a, b, c].map(|voter| {
        sim.nodes
            .get_mut(&voter)
            .unwrap()
            .seal_volatile_epoch(0)
            .unwrap()
    });
    let config = sim.nodes[&a].config();
    let plan1 = HandoffPlan::new(
        config,
        c,
        HandoffCut::from_reports(config, [report_a, report_b.clone()]).unwrap(),
    )
    .unwrap();
    let plan2 = HandoffPlan::new(
        config,
        a,
        HandoffCut::from_reports(config, [report_b, report_c]).unwrap(),
    )
    .unwrap();
    let promises = [a, b].map(|voter| {
        sim.nodes
            .get_mut(&voter)
            .unwrap()
            .prepare_handoff(0, first_ballot)
            .unwrap()
    });
    assert_eq!(
        sim.nodes.get_mut(&a).unwrap().select_handoff(
            first_ballot,
            plan1.clone(),
            [promises[0].clone(), promises[0].clone()],
        ),
        Err(HandoffError::MissingMajority),
    );
    let first = sim
        .nodes
        .get_mut(&a)
        .unwrap()
        .select_handoff(first_ballot, plan1.clone(), promises)
        .unwrap();
    assert_eq!(
        sim.nodes
            .get_mut(&a)
            .unwrap()
            .select_handoff(first_ballot, plan2.clone(), [])
            .unwrap(),
        first,
    );
    let votes1 = [a, b].map(|voter| {
        sim.nodes
            .get_mut(&voter)
            .unwrap()
            .accept_handoff(&first)
            .unwrap()
    });
    let first_signers = first.confirm(votes1.clone()).unwrap();
    assert_eq!(first_signers, BTreeSet::from([a, b]));
    trace_handoff_confirmation("first_confirmation", first_ballot, &first, &first_signers);

    let later = Ballot::new(2, c);
    let promises = [b, c].map(|voter| {
        sim.nodes
            .get_mut(&voter)
            .unwrap()
            .prepare_handoff(0, later)
            .unwrap()
    });
    let second = sim
        .nodes
        .get_mut(&c)
        .unwrap()
        .select_handoff(later, plan2, promises)
        .unwrap();
    assert_eq!(second.plan(), &plan1);
    assert_eq!(second.plan().removed_voter(), c);
    assert_eq!(second.plan().cut().signers(), &BTreeSet::from([a, b]));
    let HandoffError::HigherPromise(floor) = sim
        .nodes
        .get_mut(&b)
        .unwrap()
        .accept_handoff(&first)
        .unwrap_err()
    else {
        panic!("the stale accept must be fenced by a promise");
    };
    assert_eq!(floor, later);
    if std::env::var_os("PLAIT_TLC_ACCEPTOR_TRACE").is_some() {
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"stale_accept\", requested |-> {}, promised |-> {}]",
            first_ballot.round, floor.round,
        );
    }
    let votes2 = [b, c].map(|voter| {
        sim.nodes
            .get_mut(&voter)
            .unwrap()
            .accept_handoff(&second)
            .unwrap()
    });
    assert_eq!(
        second.confirm([votes1[0].clone(), votes2[0].clone()]),
        Err(HandoffError::MismatchedVote)
    );
    if std::env::var_os("PLAIT_TLC_ACCEPTOR_TRACE").is_some() {
        eprintln!(
            "PLAIT_TLC_ACCEPTOR_TRACE [event |-> \"mixed_confirmation\", ballots |-> {{{}, {}}}, rejected |-> TRUE]",
            first_ballot.round, later.round,
        );
    }
    let second_signers = second.confirm(votes2).unwrap();
    assert_eq!(second_signers, BTreeSet::from([b, c]));
    trace_handoff_confirmation("second_confirmation", later, &second, &second_signers);
}

fn trace_handoff_confirmation(
    event: &str,
    ballot: Ballot,
    proposal: &PreparedHandoff,
    signers: &BTreeSet<NodeId>,
) {
    if std::env::var_os("PLAIT_TLC_ACCEPTOR_TRACE").is_none() {
        return;
    }
    let plan = proposal.plan();
    let instances = trace_instances(plan.cut().instances());
    eprintln!(
        "PLAIT_TLC_ACCEPTOR_TRACE [event |-> {event:?}, round |-> {}, remove |-> \"{}\", cut_signers |-> {{{}}}, instances |-> {{{instances}}}, voters |-> {{{}}}]",
        ballot.round,
        plan.removed_voter(),
        trace_nodes(plan.cut().signers()),
        trace_nodes(signers),
    );
}

fn trace_nodes(nodes: &BTreeSet<NodeId>) -> String {
    nodes
        .iter()
        .map(|node| format!("\"{node}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

fn trace_instances(instances: &BTreeSet<InstanceId>) -> String {
    instances
        .iter()
        .map(|id| format!("\"{id:?}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

#[test]
fn restart_rebuilds_a_pending_cycle_that_depends_on_executed_history() {
    let [local, sender] = [node("snapshot-local"), node("snapshot-sender")];
    let config = ClusterConfig::bootstrap([local, sender]);
    let options = Options::default();
    let mut replica = Replica::new(local, config, Book::default(), options.clone());
    let instance = |counter| InstanceId {
        proposer: sender,
        counter,
    };
    let [first, second, third] = [instance(1), instance(2), instance(3)];
    let commit = |id, value, deps| Message::Commit {
        id,
        value: Value {
            command: publish(value),
            attrs: Attrs::new(id.counter, deps),
            ballot: Ballot::zero(sender),
        },
    };
    replica.handle(sender, commit(first, 10, BTreeSet::new()), 1);
    replica.handle(
        sender,
        commit(second, 20, BTreeSet::from([first, third])),
        2,
    );
    assert_eq!(replica.machine().order, [first]);

    let mut restored = Replica::<Book>::from_snapshot(local, replica.snapshot(), options);
    assert_eq!(restored.machine().order, [first]);

    let close_cycle = commit(third, 30, BTreeSet::from([first, second]));
    replica.handle(sender, close_cycle.clone(), 3);
    restored.handle(sender, close_cycle, 3);

    assert_eq!(restored.machine().order, [first, second, third]);
    assert_eq!(restored.machine().order, replica.machine().order);
    assert_eq!(restored.machine().value, 30);
    assert!(restored.violations().is_empty());
}

#[test]
fn dependency_lookup_learns_a_decision_from_a_surviving_voter_in_the_previous_epoch() {
    let [requester, survivor, removed] = [node("requester"), node("survivor"), node("removed")];
    let old = ClusterConfig::bootstrap([requester, survivor, removed]);
    let mut new = old.clone();
    new.apply(&MembershipChange::StageRemove { node: removed })
        .unwrap();
    new.apply(&MembershipChange::CommitRemove { node: removed })
        .unwrap();

    let mut lagging = Replica::new(survivor, old, Book::default(), Options::default());
    let first = InstanceId {
        proposer: removed,
        counter: 1,
    };
    let second = InstanceId {
        proposer: survivor,
        counter: 1,
    };
    let first_value = Value {
        command: publish(10),
        attrs: Attrs::new(1, BTreeSet::new()),
        ballot: Ballot::zero(removed),
    };
    lagging.handle(
        removed,
        Message::Commit {
            id: first,
            value: first_value,
        },
        1,
    );
    lagging.take_outbox();

    let mut current = Replica::new(requester, new, Book::default(), Options::default());
    let value = Value {
        command: publish(20),
        attrs: Attrs::new(2, BTreeSet::from([first])),
        ballot: Ballot::zero(survivor),
    };
    current.handle(
        survivor,
        Message::CommitInVersion {
            id: second,
            value,
            config_version: 1,
        },
        2,
    );
    assert!(current.machine().order.is_empty());
    current.tick(3);
    let probe =
        current
            .take_outbox()
            .into_iter()
            .find_map(|outbound| {
                (outbound.to == survivor && matches!(
            outbound.message, Message::Recover { id, config_version: 1, .. } if id == first
        )).then_some(outbound.message)
            })
            .expect("current replica asked the surviving voter to resolve the dependency");
    lagging.handle(requester, probe, 4);
    let reply = lagging
        .take_outbox()
        .into_iter()
        .find_map(|outbound| {
            (outbound.to == requester && matches!(
            outbound.message, Message::RecoverReply { id, config_version: 0, .. } if id == first
        )).then_some(outbound.message)
        })
        .expect("the lagging replica already knows the old decision");
    let mut non_decision = reply.clone();
    if let Message::RecoverReply {
        state: Some(state), ..
    } = &mut non_decision
    {
        state.phase = Phase::Accepted;
    } else {
        panic!("dependency probe should return the chosen value");
    }
    current.handle(survivor, non_decision, 5);
    current.handle(removed, reply.clone(), 6);
    let mut future = reply.clone();
    if let Message::RecoverReply { config_version, .. } = &mut future {
        *config_version = 2;
    }
    current.handle(survivor, future, 7);
    assert!(current.machine().order.is_empty());

    current.handle(survivor, reply, 8);
    assert_eq!(current.config().version(), 1);
    assert_eq!(current.machine().order, [first, second]);
    assert_eq!(current.machine().value, 20);
    assert!(current.violations().is_empty());
}

#[test]
fn duplicate_initial_preaccept_returns_the_original_vote() {
    let [owner, voter, other] = [node("owner"), node("voter"), node("other")];
    let config = ClusterConfig::bootstrap([owner, voter, other]);
    let quorum = QuorumPolicy::majority(config.voters());
    let mut replica = Replica::new(voter, config, Book::default(), Options::default());
    let id = InstanceId {
        proposer: owner,
        counter: 1,
    };
    let attrs = Attrs::new(1, BTreeSet::new());
    let preaccept = Message::PreAccept {
        id,
        command: publish(4),
        attrs: attrs.clone(),
        ballot: Ballot::zero(owner),
        quorum,
        config_version: 0,
    };
    replica.handle(owner, preaccept.clone(), 1);
    replica.take_outbox();
    let conflict = replica.propose(publish(9), 2).unwrap();
    assert_ne!(conflict, id);
    replica.take_outbox();

    replica.handle(owner, preaccept, 3);
    let outbox = replica.take_outbox();
    assert!(outbox.iter().any(|outbound| matches!(
        &outbound.message,
        Message::PreAcceptReply { attrs: reply_attrs, .. } if reply_attrs == &attrs
    )));
}

#[test]
fn a_proposer_cannot_fast_commit_after_promising_a_higher_ballot() {
    let [owner, voter, recoverer] = [node("owner"), node("voter"), node("recoverer")];
    let config = ClusterConfig::bootstrap([owner, voter, recoverer]);
    let mut replica = Replica::new(owner, config, Book::default(), Options::default());
    let id = replica.propose(Command::Nop, 1).unwrap();
    replica.take_outbox();

    replica.handle(
        recoverer,
        Message::Recover {
            id,
            ballot: Ballot::new(1, recoverer),
            config_version: 0,
        },
        2,
    );
    replica.take_outbox();
    replica.handle(
        voter,
        Message::PreAcceptReply {
            id,
            attrs: Attrs::new(1, BTreeSet::new()),
            ballot: Ballot::zero(owner),
            state: None,
            config_version: 0,
        },
        3,
    );
    assert!(replica.take_outbox().is_empty());
    assert_eq!(replica.executed_count(), 0);
}

#[test]
fn conflicting_commit_is_detected_even_when_the_command_matches() {
    let [owner, voter, recoverer] = [node("owner"), node("voter"), node("recoverer")];
    let config = ClusterConfig::bootstrap([owner, voter, recoverer]);
    let mut replica = Replica::new(voter, config, Book::default(), Options::default());
    let id = InstanceId {
        proposer: owner,
        counter: 1,
    };
    let initial = Value {
        command: publish(4),
        attrs: Attrs::new(1, BTreeSet::new()),
        ballot: Ballot::zero(owner),
    };
    replica.handle(
        owner,
        Message::Commit {
            id,
            value: initial.clone(),
        },
        1,
    );
    let mut recovered = Value {
        ballot: Ballot::new(1, recoverer),
        ..initial
    };
    replica.handle(
        recoverer,
        Message::Commit {
            id,
            value: recovered.clone(),
        },
        2,
    );
    assert!(replica.violations().is_empty());
    recovered.attrs.seq += 1;
    replica.handle(
        recoverer,
        Message::Commit {
            id,
            value: recovered,
        },
        3,
    );
    assert_eq!(replica.violations().len(), 1);
    assert!(replica.violations()[0].contains("conflicting committed ordering attributes"));
    assert_eq!(replica.executed_count(), 1);
}

#[test]
fn accept_retransmission_cannot_replace_a_value_in_the_same_ballot() {
    let [owner, voter, other] = [node("owner"), node("voter"), node("other")];
    let config = ClusterConfig::bootstrap([owner, voter, other]);
    let quorum = QuorumPolicy::majority(config.voters());
    let mut replica = Replica::new(voter, config, Book::default(), Options::default());
    let id = InstanceId {
        proposer: owner,
        counter: 1,
    };
    let ballot = Ballot::new(2, owner);
    let accept = |seq| Message::Accept {
        id,
        command: Command::Nop,
        attrs: Attrs::new(seq, BTreeSet::new()),
        ballot,
        quorum: quorum.clone(),
        config_version: 0,
    };
    for (time, seq, expected) in [(1, 7, true), (2, 7, true), (3, 8, false)] {
        replica.handle(owner, accept(seq), time);
        let outbox = replica.take_outbox();
        assert_eq!(outbox.len(), 1);
        assert!(matches!(
            outbox[0].message,
            Message::AcceptReply { accepted, .. } if accepted == expected
        ));
    }
    let (_, record) = &replica.snapshot().records[0];
    assert_eq!(record.value.attrs.seq, 7);
    assert_eq!(record.value.ballot, ballot);
}

#[test]
fn recovery_promise_rejects_a_delayed_accept_without_a_record() {
    let [proposer, recoverer, acceptor] = [node("owner"), node("recoverer"), node("acceptor")];
    let config = ClusterConfig::bootstrap([proposer, recoverer, acceptor]);
    let quorum = QuorumPolicy::majority(config.voters());
    let mut replica = Replica::new(acceptor, config, Book::default(), Options::default());
    let id = InstanceId {
        proposer,
        counter: 1,
    };
    let promised = Ballot::new(3, recoverer);
    replica.handle(
        recoverer,
        Message::Recover {
            id,
            ballot: promised,
            config_version: 0,
        },
        1,
    );
    replica.take_outbox();
    replica.handle(
        proposer,
        Message::Accept {
            id,
            command: Command::Nop,
            attrs: Attrs::new(1, BTreeSet::new()),
            ballot: Ballot::new(2, proposer),
            quorum,
            config_version: 0,
        },
        2,
    );
    let outbox = replica.take_outbox();
    assert!(
        outbox.iter().any(|reply| matches!(
            reply.message,
            Message::AcceptReply { accepted: false, ballot, .. } if ballot == promised
        )),
        "unexpected response: {outbox:?}"
    );
    assert!(replica.snapshot().records.is_empty());
}

#[test]
fn recovery_ignores_votes_from_an_earlier_round() {
    let [owner, peer, other] = [node("owner"), node("peer"), node("other")];
    let config = ClusterConfig::bootstrap([owner, peer, other]);
    let options = Options {
        fast_timeout_ms: 1,
        retry_ms: 2,
        retries_before_recovery: 0,
        ..Options::default()
    };
    let mut replica = Replica::new(owner, config, Book::default(), options);
    let id = replica.propose(Command::Nop, 1).unwrap();
    replica.take_outbox();
    let recovery_round = |replica: &mut Replica<Book>, now| {
        replica.tick(now);
        replica
            .take_outbox()
            .into_iter()
            .find_map(|outbound| {
                if let Message::Recover { ballot, .. } = outbound.message {
                    Some(ballot)
                } else {
                    None
                }
            })
            .expect("recovery round started")
    };
    let old = recovery_round(&mut replica, 3);
    let new = recovery_round(&mut replica, 6);
    assert!(new > old);
    let vote = |ballot| Message::RecoveryVote {
        id,
        ballot,
        promised: ballot,
        report: RecoveryReport::default(),
        config_version: 0,
    };
    replica.handle(peer, vote(old), 7);
    replica.handle(
        other,
        Message::RecoverReply {
            id,
            state: None,
            config_version: 0,
        },
        7,
    );
    assert!(replica.take_outbox().is_empty());

    replica.handle(peer, vote(new), 7);
    assert!(replica.take_outbox().iter().any(|outbound| matches!(
        outbound.message, Message::TryPreAccept { ballot, .. } if ballot == new
    )));
}

#[test]
fn recovery_cannot_commit_with_an_accept_ack_from_an_earlier_ballot() {
    let [owner, peer, other] = [node("owner"), node("peer"), node("other")];
    let config = ClusterConfig::bootstrap([owner, peer, other]);
    let options = Options {
        retry_ms: 2,
        retries_before_recovery: 0,
        ..Options::default()
    };
    let mut replica = Replica::new(owner, config, Book::default(), options);
    let id = replica.propose(Command::Nop, 1).unwrap();
    replica.take_outbox();
    replica.handle(
        peer,
        Message::PreAcceptReply {
            id,
            attrs: Attrs::new(2, BTreeSet::new()),
            ballot: Ballot::zero(owner),
            state: None,
            config_version: 0,
        },
        2,
    );
    let old = replica
        .take_outbox()
        .into_iter()
        .find_map(|outbound| match outbound.message {
            Message::Accept { ballot, .. } => Some(ballot),
            _ => None,
        })
        .expect("slow path started");

    replica.tick(5);
    let new = replica
        .take_outbox()
        .into_iter()
        .find_map(|outbound| match outbound.message {
            Message::Recover { ballot, .. } => Some(ballot),
            _ => None,
        })
        .expect("recovery started");
    assert!(new > old);
    replica.handle(
        peer,
        Message::RecoveryVote {
            id,
            ballot: new,
            promised: new,
            report: RecoveryReport::default(),
            config_version: 0,
        },
        6,
    );
    assert!(replica.take_outbox().iter().any(|outbound| matches!(
        outbound.message, Message::Accept { ballot, .. } if ballot == new
    )));
    let ack = |ballot| Message::AcceptReply {
        id,
        accepted: true,
        ballot,
        state: None,
        config_version: 0,
    };
    replica.handle(peer, ack(old), 7);
    assert!(replica.take_outbox().is_empty());
    assert_eq!(replica.executed_count(), 0);
    replica.handle(peer, ack(new), 8);
    assert_eq!(replica.executed_count(), 1);
}

#[test]
fn recovery_preserves_an_accepted_value() {
    let ids = [node("a"), node("b"), node("c")];
    let config = ClusterConfig::bootstrap(ids.iter().copied());
    let instance = InstanceId {
        proposer: ids[0],
        counter: 1,
    };
    let value = Value {
        command: publish(42),
        attrs: Attrs::new(1, BTreeSet::new()),
        ballot: Ballot::zero(ids[0]),
    };
    let record = Record {
        value,
        phase: Phase::Accepted,
        quorum: QuorumPolicy::majority(config.voters()),
        config_version: 0,
        updated_ms: 0,
    };
    let snapshot = Snapshot {
        config,
        counters: BTreeMap::from([(ids[0], 1)]),
        records: vec![(instance, record)],
        executed_order: Vec::new(),
    };
    let mut sim = Sim::new(&ids);
    sim.nodes.clear();
    for id in ids {
        sim.nodes.insert(
            id,
            Replica::<Book>::from_snapshot(id, snapshot.clone(), sim.options.clone()),
        );
    }
    for _ in 0..8 {
        sim.tick_all(200);
        sim.pump();
    }
    sim.assert_consistent(1);
    assert_eq!(sim.book(ids[0]).value, 42);
    assert!(sim.accepts > 0);
}

#[test]
fn recovery_keeps_fast_decided_attributes_when_a_conflicting_voter_survives() {
    let [original, matching, conflicting] = [
        node("fast-origin"),
        node("fast-match"),
        node("fast-conflict"),
    ];
    let mut sim = Sim::new(&[original, matching, conflicting]);

    // This proposal is known only to C, so it only changes C's PreAccept vote.
    let conflict = sim.propose(conflicting, publish(9));
    let id = sim.propose(original, publish(4));
    sim.deliver_where(|from, to, message| match message {
        Message::PreAccept { id: instance, .. } => *from == original && *instance == id,
        Message::PreAcceptReply { id: instance, .. } => {
            *from == matching && *to == original && *instance == id
        }
        _ => false,
    });
    let record_at = |sim: &Sim, at| {
        sim.nodes[&at]
            .snapshot()
            .records
            .into_iter()
            .find(|(instance, _)| *instance == id)
            .expect("instance recorded")
            .1
    };
    let decided = record_at(&sim, original);
    assert_eq!(decided.phase, Phase::Executed);
    trace_recovery_decision("original", id, &decided);
    assert_eq!(record_at(&sim, matching).phase, Phase::PreAccepted);
    assert_eq!(record_at(&sim, matching).value.attrs, decided.value.attrs);
    assert!(
        record_at(&sim, conflicting)
            .value
            .attrs
            .deps
            .contains(&conflict)
    );
    assert_eq!(sim.accepts, 0);

    // Lose the original coordinator and its undelivered commit broadcast.
    let delayed = sim
        .queue
        .drain(..)
        .find(|(from, to, message)| {
            *from == conflicting
                && *to == matching
                && matches!(message, Message::PreAccept { id, .. } if *id == conflict)
        })
        .expect("conflicting preaccept held for later delivery");
    sim.nodes.remove(&original);
    sim.now += 200;
    sim.nodes.get_mut(&matching).unwrap().tick(sim.now);
    sim.drain_outbox();
    sim.pump();

    assert_eq!(record_at(&sim, matching).phase, Phase::PreAccepted);
    assert!(sim.actions.contains(&"ValidateRecovery"));
    trace_recovery_decision("waiting", id, &record_at(&sim, matching));

    // The real conflicting proposal still progresses. It must learn the
    // earlier command from the validator, so it reports the reverse edge.
    sim.deliver(delayed.0, delayed.1, delayed.2);
    sim.drain_outbox();
    sim.pump();
    for _ in 0..4 {
        sim.now += 35;
        sim.nodes.get_mut(&matching).unwrap().tick(sim.now);
        sim.drain_outbox();
        sim.pump();
    }

    let recovered = record_at(&sim, matching);
    assert!(matches!(
        recovered.phase,
        Phase::Committed | Phase::Executed
    ));
    assert_eq!(recovered.value.attrs, decided.value.attrs);
    assert_eq!(sim.book(matching).order, [id, conflict]);
    let conflicting_decision = sim.nodes[&matching]
        .snapshot()
        .records
        .into_iter()
        .find(|(instance, _)| *instance == conflict)
        .unwrap()
        .1;
    trace_recovery_decision("conflict", conflict, &conflicting_decision);
    trace_recovery_decision("recovered", id, &recovered);
    sim.assert_consistent(2);
}

fn trace_recovery_decision(event: &str, instance: InstanceId, record: &Record) {
    if std::env::var_os("PLAIT_TLC_ACCEPTOR_TRACE").is_none() {
        return;
    }
    let attrs = &record.value.attrs;
    let deps = attrs
        .deps
        .iter()
        .map(|dep| format!("\"{dep:?}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let phase = format!("{:?}", record.phase);
    println!(
        "PLAIT_TLC_ACCEPTOR_TRACE [event |-> {event:?}, instance |-> \"{instance:?}\", phase |-> {phase:?}, seq |-> {}, deps |-> {{{deps}}}]",
        attrs.seq
    );
}

#[test]
fn stress_recovery_across_reordered_messages_and_restart() {
    for n in [3, 5, 7] {
        for seed in 0..32u64 {
            let nodes: Vec<_> = (0..n).map(|i| node(&format!("chaos-{i}"))).collect();
            let mut sim = Sim::new(&nodes);
            for j in 0..n + 2 {
                sim.propose(nodes[j % n], publish((j + 10) as i64));
            }
            let mut random = seed.wrapping_add(1);
            for step in 0..250 {
                if step == 40 {
                    let victim = nodes[(seed as usize) % n];
                    let (snapshot, promises) = sim.nodes[&victim].durable_snapshot();
                    let mut recovered =
                        Replica::<Book>::from_snapshot(victim, snapshot, sim.options.clone());
                    recovered.restore_acceptor_state(promises);
                    sim.nodes.insert(victim, recovered);
                }
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                if step % 19 == 0 {
                    sim.now += 21;
                    let target = nodes[(random >> 32) as usize % n];
                    sim.nodes.get_mut(&target).unwrap().tick(sim.now);
                    sim.drain_outbox();
                }
                if !sim.queue.is_empty() {
                    let selected = (random >> 32) as usize % sim.queue.len();
                    let (from, to, message) = sim.queue.remove(selected).unwrap();
                    if (random >> 32) % 7 != 0 {
                        sim.deliver(from, to, message);
                        sim.drain_outbox();
                    }
                }
            }
            sim.pump();
            for step in 0..150 {
                sim.now += 23;
                sim.nodes.get_mut(&nodes[step % n]).unwrap().tick(sim.now);
                sim.drain_outbox();
                sim.pump();
            }
            let mut decided = BTreeMap::new();
            for replica in sim.nodes.values() {
                for (id, record) in replica.snapshot().records {
                    if matches!(record.phase, Phase::Committed | Phase::Executed) {
                        if let Some(prior) = decided.insert(id, record.value.attrs.clone()) {
                            assert_eq!(prior, record.value.attrs, "n={n} seed={seed}, id={id:?}");
                        }
                    }
                }
                assert!(
                    replica.violations().is_empty(),
                    "n={n} seed={seed}: {:?}",
                    replica.violations()
                );
                assert_eq!(replica.executed_count(), n + 2, "n={n} seed={seed}");
                assert_eq!(
                    replica.machine().order,
                    sim.book(nodes[0]).order,
                    "n={n} seed={seed}"
                );
            }
        }
    }
}

#[test]
fn recovery_progresses_when_two_conflicting_original_proposers_disappear() {
    let ids = [
        node("lost-a"),
        node("lost-b"),
        node("survives-c"),
        node("survives-d"),
        node("survives-e"),
    ];
    let [a, b, c, d, e] = ids;
    let mut sim = Sim::new(&ids);
    let first = sim.propose(a, publish(71));
    let second = sim.propose(b, publish(72));
    sim.deliver_where(|from, to, message| {
        matches!(message, Message::PreAccept { .. })
            && ((*from == a && *to == c) || (*from == b && *to == d))
    });
    assert_eq!(sim.book(a).order.len(), 0);
    assert_eq!(sim.book(b).order.len(), 0);
    sim.queue.clear();
    sim.nodes.remove(&a);
    sim.nodes.remove(&b);
    for step in 0..60 {
        sim.now += 41;
        let voter = [c, d, e][step % 3];
        sim.nodes.get_mut(&voter).unwrap().tick(sim.now);
        sim.drain_outbox();
        sim.pump();
    }
    assert!(sim.actions.contains(&"ValidateRecovery"));
    sim.assert_consistent(2);
    assert!(
        sim.nodes[&c]
            .snapshot()
            .records
            .iter()
            .any(
                |(id, r)| (*id == first && r.value.attrs.deps.contains(&second))
                    || (*id == second && r.value.attrs.deps.contains(&first))
            )
    );
}

#[test]
fn ordering_message_trace_maps_to_tla_actions() {
    let ids = [node("trace-a"), node("trace-b"), node("trace-c")];
    let mut sim = Sim::new(&ids);
    sim.propose(ids[0], publish(7));

    sim.pump();
    sim.assert_consistent(1);
    let actions = &sim.actions;
    assert!(actions.contains(&"PreAccept"));
    assert!(actions.contains(&"PreAcceptReply"));
    assert!(actions.contains(&"Commit"));
    assert!(!actions.contains(&"Accept"));
    assert!(!actions.contains(&"Recover"));
}
#[test]
fn ordering_slow_path_trace_maps_to_tla_actions() {
    let ids = [node("slow-a"), node("slow-b"), node("slow-c")];
    let mut sim = Sim::new(&ids);
    sim.propose(ids[0], publish(1));
    sim.propose(ids[1], publish(2));
    sim.pump();
    sim.assert_consistent(2);
    assert!(sim.actions.contains(&"Accept"));
    assert!(sim.actions.contains(&"AcceptReply"));
    assert!(sim.actions.contains(&"Commit"));
}

#[test]
fn ordering_recovery_trace_maps_to_tla_actions() {
    let ids = [node("recover-a"), node("recover-b"), node("recover-c")];
    let mut sim = Sim::new(&ids);
    sim.propose(ids[0], publish(11));
    sim.deliver_where(|from, to, message| {
        *from == ids[0] && *to == ids[1] && matches!(message, Message::PreAccept { .. })
    });
    sim.blocked.insert((ids[0], ids[1]));
    sim.blocked.insert((ids[1], ids[0]));
    sim.blocked.insert((ids[0], ids[2]));
    sim.blocked.insert((ids[2], ids[0]));
    for _ in 0..6 {
        sim.tick_all(120);
        sim.pump();
    }
    assert!(sim.actions.contains(&"Recover"));
    assert!(sim.actions.contains(&"RecoverReply"));
    assert!(sim.actions.contains(&"Commit"));
}
