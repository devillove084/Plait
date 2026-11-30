---- MODULE PlaitColdSurvivorRebuild ----
EXTENDS Naturals, FiniteSets

CONSTANTS WaitForStop, WaitForRetirement, ExcludeFailed, MatchReleaseGrant,
          GateActivation

Affected == 1..4
Healthy == 5..6
Devices == Affected \cup Healthy
Stages == 1..3
OldGrant == "A@1"
NewGrant == "A@2"
HealthyGrant == "B@1"
Free == "free"
NoLayout == [stage \in Stages |-> 0]
Members(layout) == {layout[stage] : stage \in Stages}
Layouts == {layout \in [Stages -> Affected] : Cardinality(Members(layout)) = 3}

VARIABLES oldPhase, newPhase, failed, owner, stopped, placement,
          ready, warmed, healthyCompleted

vars == <<oldPhase, newPhase, failed, owner, stopped, placement,
          ready, warmed, healthyCompleted>>

Init ==
    /\ oldPhase = "Active" /\ newPhase = "Absent"
    /\ failed = 0 /\ stopped = FALSE /\ placement = NoLayout
    /\ owner = [device \in Devices |->
        IF device \in Affected THEN OldGrant ELSE HealthyGrant]
    /\ ready = {} /\ warmed = FALSE /\ healthyCompleted = FALSE

Report(device) ==
    /\ oldPhase = "Active" /\ owner[device] = OldGrant
    /\ oldPhase' = "Revoked" /\ failed' = device
    /\ UNCHANGED <<newPhase, owner, stopped, placement, ready, warmed,
                  healthyCompleted>>

ReportFailure == \E device \in Affected : Report(device)

StopOld ==
    /\ oldPhase = "Revoked" /\ ~stopped
    /\ stopped' = TRUE
    /\ UNCHANGED <<oldPhase, newPhase, failed, owner, placement, ready,
                  warmed, healthyCompleted>>

ReleaseOld(device) ==
    /\ oldPhase \in {"Revoked", "Retired"} /\ owner[device] # Free
    /\ WaitForStop => stopped
    /\ MatchReleaseGrant => owner[device] = OldGrant
    /\ owner' = [owner EXCEPT ![device] = Free]
    /\ oldPhase' = IF \A member \in Affected : owner'[member] # OldGrant
                   THEN "Retired" ELSE oldPhase
    /\ UNCHANGED <<newPhase, failed, stopped, placement, ready, warmed,
                  healthyCompleted>>

Prepare(layout) ==
    /\ newPhase = "Absent" /\ oldPhase # "Active"
    /\ WaitForRetirement => oldPhase = "Retired"
    /\ ExcludeFailed => failed \notin Members(layout)
    /\ \A device \in Members(layout) : owner[device] = Free
    /\ newPhase' = "Preparing" /\ placement' = layout
    /\ owner' = [device \in Devices |->
        IF device \in Members(layout) THEN NewGrant ELSE owner[device]]
    /\ UNCHANGED <<oldPhase, failed, stopped, ready, warmed, healthyCompleted>>

PrepareNext == \E layout \in Layouts : Prepare(layout)

Ready(device) ==
    /\ newPhase = "Preparing" /\ device \in Members(placement) \ ready
    /\ owner[device] = NewGrant
    /\ ready' = ready \cup {device}
    /\ UNCHANGED <<oldPhase, newPhase, failed, owner, stopped, placement,
                  warmed, healthyCompleted>>

Warm ==
    /\ newPhase = "Preparing" /\ ready = Members(placement) /\ ~warmed
    /\ warmed' = TRUE
    /\ UNCHANGED <<oldPhase, newPhase, failed, owner, stopped, placement,
                  ready, healthyCompleted>>

Activate ==
    /\ newPhase = "Preparing"
    /\ GateActivation => (ready = Members(placement) /\ warmed)
    /\ newPhase' = "Active"
    /\ UNCHANGED <<oldPhase, failed, owner, stopped, placement, ready, warmed,
                  healthyCompleted>>

CompleteHealthy ==
    /\ ~healthyCompleted
    /\ \A device \in Healthy : owner[device] = HealthyGrant
    /\ healthyCompleted' = TRUE
    /\ UNCHANGED <<oldPhase, newPhase, failed, owner, stopped, placement,
                  ready, warmed>>

Next ==
    \/ ReportFailure \/ StopOld \/ PrepareNext \/ Warm \/ Activate
    \/ CompleteHealthy
    \/ \E device \in Affected : ReleaseOld(device) \/ Ready(device)

Spec ==
    /\ Init /\ [][Next]_vars
    /\ WF_vars(ReportFailure) /\ WF_vars(StopOld) /\ WF_vars(PrepareNext)
    /\ WF_vars(Warm) /\ WF_vars(Activate) /\ WF_vars(CompleteHealthy)
    /\ \A device \in Affected : WF_vars(ReleaseOld(device)) /\ WF_vars(Ready(device))

TypeOK ==
    /\ oldPhase \in {"Active", "Revoked", "Retired"}
    /\ newPhase \in {"Absent", "Preparing", "Active"}
    /\ failed \in Affected \cup {0}
    /\ owner \in [Devices -> {OldGrant, NewGrant, HealthyGrant, Free}]
    /\ placement \in Layouts \cup {NoLayout}
    /\ ready \subseteq Affected
    /\ stopped \in BOOLEAN /\ warmed \in BOOLEAN /\ healthyCompleted \in BOOLEAN

ReleasedAfterStop == ~stopped => \A device \in Affected : owner[device] = OldGrant
PreparedAfterRetirement == newPhase # "Absent" => oldPhase = "Retired"
SuccessorUsesSurvivors ==
    newPhase # "Absent" => Members(placement) = Affected \ {failed}
SuccessorKeepsGrants ==
    newPhase # "Absent" => \A device \in Members(placement) : owner[device] = NewGrant
ActivatedAfterReadiness == newPhase = "Active" => ready = Members(placement) /\ warmed
HealthyKeepsGrants == \A device \in Healthy : owner[device] = HealthyGrant
RecoveryCompletes == <>(newPhase = "Active" /\ healthyCompleted)

====
