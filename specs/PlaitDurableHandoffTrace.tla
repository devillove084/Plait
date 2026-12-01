---- MODULE PlaitDurableHandoffTrace ----
EXTENDS Naturals, Sequences

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event]
       = <<"seal_written", "seal_replayed", "ballot_replayed", "activation_replayed">>

PersistedFences ==
    /\ IF step < 2 THEN TRUE
       ELSE /\ Trace[1].voters >= 2
            /\ Trace[2].oldRecords = 0
            /\ Trace[2].proposed = 0
    /\ IF step < 3 THEN TRUE
       ELSE /\ Trace[3].floor > Trace[3].delayed
            /\ Trace[3].acceptedPlanPreserved
    /\ IF step < 4 THEN TRUE
       ELSE /\ Trace[4].version = Trace[1].version + 1
            /\ Trace[4].earlyApplied = 0
            /\ Trace[4].newApplied = 1
====
