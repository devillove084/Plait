---- MODULE PlaitHandoffRecoveryTrace ----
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
        = <<"old_proposer_crashed", "cut_certified", "first_prepare_dropped", "cut_executed">>

CertifiedCut ==
    IF step < 2 THEN TRUE
    ELSE LET crash == Trace[1]
             certified == Trace[2]
         IN  /\ crash.live = crash.old \ {crash.proposer}
             /\ crash.witnesses = 1
             /\ certified.remove = crash.proposer
             /\ certified.voters \subseteq crash.live
             /\ Cardinality(certified.voters) >= Cardinality(crash.old) \div 2 + 1
             /\ crash.id \in certified.cut

OnlyCertifiedRecovery ==
    /\ IF step < 3 THEN TRUE
       ELSE /\ Trace[3].premature_votes = 0
            /\ Trace[3].unscoped_votes = 0
            /\ Trace[3].dropped = 1
            /\ Trace[3].outside \notin Trace[2].cut
    /\ IF step < 4 THEN TRUE
       ELSE /\ Trace[4].id = Trace[1].id
            /\ Trace[4].voters = Trace[2].voters
            /\ Trace[4].version = 0
====
