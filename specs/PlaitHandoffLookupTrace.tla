---- MODULE PlaitHandoffLookupTrace ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

TraceOrder ==
    /\ Len(Trace) = 4
    /\ <<Trace[1].event, Trace[2].event, Trace[3].event, Trace[4].event>>
       = <<"missing_at_seal", "read_only_hint", "recovery_promised", "dependent_executed">>

ReadOnlyDiscovery ==
    /\ IF step < 2 THEN TRUE
       ELSE /\ Trace[2].id = Trace[1].dependency
            /\ Trace[2].dropped = 1
            /\ Trace[2].new_promises = 0
    /\ IF step < 3 THEN TRUE
       ELSE /\ Trace[3].id = Trace[1].dependency
            /\ Trace[3].id \in Trace[1].cut
            /\ Trace[3].ballot_round > 0
            /\ Trace[3].local_records = 0

DependencyDecision ==
    IF step < 4 THEN TRUE
    ELSE /\ Trace[1].dependency \in Trace[1].deps
         /\ Trace[1].dependent \in Trace[1].cut
         /\ Trace[3].hint_value # Trace[2].original_value
         /\ Trace[4].chosen_values = {Trace[2].original_value}
         /\ Trace[4].order = <<Trace[1].dependency, Trace[1].dependent>>
====
