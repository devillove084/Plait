#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -n "${PLAIT_TLC_EVIDENCE_DIR:-}" ]]; then
    mkdir -p -- "$PLAIT_TLC_EVIDENCE_DIR"
    evidence_parent=$(cd -- "$PLAIT_TLC_EVIDENCE_DIR" && pwd -P)
    scratch=$(mktemp -d "$evidence_parent/observed-traces.XXXXXXXX")
    printf 'Trace evidence directory %s\n' "$scratch"
else
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
fi

check_trace() {
    local spec=$1 invariants=$2
    shift 2
    local evidence="$scratch/$spec"
    local marker=${PLAIT_TLC_TRACE_MARKER:-PLAIT_TLC_ACCEPTOR_TRACE}
    mkdir "$evidence"
    if ! env "$marker=1" cargo test "$@" \
        -- --exact --nocapture >"$evidence/test.log" 2>&1; then
        cat "$evidence/test.log"
        return 1
    fi

    local trace=()
    local observation
    while IFS= read -r observation; do
        trace+=("$observation")
    done < <(sed -n "s/^.*$marker //p" "$evidence/test.log")
    if [[ "${#trace[@]}" -ne 4 ]]; then
        printf '%s expected four observations, got %s\n' "$spec" "${#trace[@]}" >&2
        return 1
    fi

    cp "specs/$spec.tla" "$evidence/"
    cat >"$evidence/ObservedTrace.tla" <<TLA
---- MODULE ObservedTrace ----
EXTENDS $spec
Observed == <<
    ${trace[0]},
    ${trace[1]},
    ${trace[2]},
    ${trace[3]}
>>
====
TLA
    cat >"$evidence/ObservedTrace.cfg" <<CFG
SPECIFICATION Spec
CONSTANT Trace <- Observed
INVARIANTS $invariants
CHECK_DEADLOCK FALSE
CFG
    (
        cd "$evidence"
        "${TLC:-tlc}" -deadlock -config ObservedTrace.cfg ObservedTrace.tla 2>&1 | tee tlc.log
    )
}

# These node traces use memory, local storage and TCP only.
node_args=(-p plait-node --no-default-features)
check_trace PlaitAcceptorTrace "TraceOrder OriginalVoteStable" \
    "${node_args[@]}" --lib storage::tests::initial_vote_survives_recovery_probes_compaction_and_restart
check_trace PlaitRecoveredDecisionTrace "TraceOrder StableDecision" \
    -p plait-consensus --test ordering recovery_keeps_fast_decided_attributes_when_a_conflicting_voter_survives
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_PARTITION_TRACE check_trace PlaitPartitionRecoveryTrace \
    "ExpectedEvents MinorityFenced StableDecisionAfterHealing" \
    -p plait-consensus --test ordering recovery_after_proposer_stops
check_trace PlaitHandoffTrace "TraceOrder StableHandoff BallotsFenced" \
    -p plait-consensus --test ordering overlapping_majorities_choose_one_handoff_plan
check_trace PlaitHandoffRecoveryTrace "TraceOrder CertifiedCut OnlyCertifiedRecovery" \
    -p plait-consensus --test ordering chosen_cut_recovers_a_pending_instance_after_its_proposer_crashes
check_trace PlaitHandoffLookupTrace "TraceOrder ReadOnlyDiscovery DependencyDecision" \
    -p plait-consensus --test ordering handoff_recovers_a_dependency_missing_at_the_new_proposer
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_SUCCESSOR_TRACE check_trace PlaitHandoffSuccessorTrace \
    "ExpectedEvents RecoveryBeforeReceipt FrozenReadOnly SuccessorQuorum" \
    -p plait-consensus --test ordering chosen_cut_recovers_a_pending_instance_after_its_proposer_crashes
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_ACTIVATION_TRACE check_trace PlaitHandoffActivationTrace \
    "ExpectedEvents FencedActivation" \
    -p plait-consensus --test ordering chosen_cut_recovers_a_pending_instance_after_its_proposer_crashes
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_DURABLE_HANDOFF_TRACE check_trace PlaitDurableHandoffTrace \
    "ExpectedEvents PersistedFences" \
    "${node_args[@]}" --lib storage::tests::sealed_handoff_keeps_the_ballot_and_freezes_after_restart
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_TCP_HANDOFF_TRACE check_trace PlaitTcpHandoffTrace \
    "ExpectedEvents ProcessHandoff" \
    "${node_args[@]}" --test cluster durable_tcp_handoff_removes_a_dead_voter_after_the_initiator_restarts
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_DECISION_SYNC_TRACE check_trace PlaitDecisionSyncTrace \
    "ExpectedEvents SameHistoryAfterRestart" \
    "${node_args[@]}" --test cluster durable_voter_learns_decisions_made_during_its_absence
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_RESUME_ADMISSION_TRACE check_trace PlaitResumeAdmissionTrace \
    "ExpectedEvents AdmissionWaitsForHistory ExpiredSubmissionDoesNotApply" \
    "${node_args[@]}" --test cluster restarted_voter_waits_for_missing_state_before_admitting_a_submission
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_PCI_RELOAD_TRACE check_trace PlaitPciReloadTrace \
    "ExpectedEvents FaultIsScoped FencedReadmission" \
    "${node_args[@]}" --bin plait-node pci_watch::tests::watcher_withdraws_a_readmitted_worker_after_live_reload
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_ACTIVE_SET_TRACE check_trace PlaitConcurrentActiveSetTrace \
    "ExpectedEvents ActiveSetsAreAtomic PriorGrantsRemainReserved" \
    "${node_args[@]}" --test cluster overlapping_peer_switches_commit_one_complete_active_set
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_PROBE_CLOCK_TRACE check_trace PlaitProbeClockTrace \
    "ExpectedEvents RebasedProbeAge RevisionIgnoresClockSteps" \
    "${node_args[@]}" --bin plait-node hosted_probe::tests::probe_observations_keep_link_revision_across_clock_steps
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_ECC_GRANT_TRACE check_trace PlaitEccGrantTrace \
    "ExpectedEvents FailedGrantClosesBeforeRelease NeighborRetainsGrant" \
    -p plait-nccl --features control --lib control::tests::uncorrectable_ecc_revokes_only_its_grant_and_keeps_the_device_fenced
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_P2P_DELIVERY_TRACE check_trace PlaitPeerDeliveryTrace \
    "ExpectedEvents UploadBeforeCancellation CancellationFencesNextUpload" \
    -p plait-nccl --lib peer::tests::grouped_point_to_point_does_not_publish_after_cancellation
PLAIT_TLC_TRACE_MARKER=PLAIT_TLC_P2P_METADATA_TRACE check_trace PlaitPeerMetadataTrace \
    "ExpectedEvents BoundedAdmission MetadataThenTensor FallbackAndRevocation" \
    -p plait-nccl --lib peer::tests::direct_metadata_and_tensors_share_the_same_fifo
