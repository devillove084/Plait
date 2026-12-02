---- MODULE PlaitPciReloadTrace ----
EXTENDS Naturals, Sequences

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event] =
       <<"directory_unreadable", "first_revocation", "replacement_ready", "replacement_revocation">>

FaultIsScoped ==
    /\ IF step < 1 THEN TRUE
       ELSE /\ Trace[1].phase = "Active"
            /\ Trace[1].held = 1
    /\ IF step < 2 THEN TRUE
       ELSE /\ Trace[2].phase = "Revoked"
            /\ Trace[2].held = Trace[1].held
            /\ Trace[2].neighbor = "Active"
    /\ IF step < 4 THEN TRUE
       ELSE /\ Trace[4].phase = "Revoked"
            /\ Trace[4].held = 1
            /\ Trace[4].neighbor = Trace[2].neighbor
            /\ Trace[4].sameNeighborGrant
            /\ Trace[4].distinctDrain

FencedReadmission ==
    IF step < 3 THEN TRUE
    ELSE /\ Trace[3].phase = "Active"
         /\ Trace[3].priorPhase = "Retired"
         /\ Trace[3].priorReleased = Trace[2].held
         /\ Trace[3].incarnation > Trace[2].incarnation
         /\ Trace[3].fence > Trace[2].fence
         /\ Trace[3].rejectedStaleReport
====
