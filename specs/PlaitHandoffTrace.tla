---- MODULE PlaitHandoffTrace ----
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
        = <<"first_confirmation", "stale_accept", "mixed_confirmation", "second_confirmation">>

StableHandoff ==
    IF step < 4 THEN TRUE
    ELSE LET first == Trace[1]
             second == Trace[4]
             old == first.voters \cup second.voters
             majority == Cardinality(old) \div 2 + 1
         IN  /\ first.round < second.round
             /\ first.remove = second.remove
             /\ first.remove \in old
             /\ first.cut_signers = second.cut_signers
             /\ first.cut_signers \subseteq old
             /\ first.instances = second.instances
             /\ first.instances # {}
             /\ Cardinality(first.cut_signers) >= majority
             /\ Cardinality(first.voters) >= majority
             /\ Cardinality(second.voters) >= majority

BallotsFenced ==
    /\ IF step < 2 THEN TRUE
       ELSE /\ Trace[2].requested = Trace[1].round
            /\ Trace[2].requested < Trace[2].promised
    /\ IF step < 4 THEN TRUE
       ELSE /\ Trace[2].promised = Trace[4].round
            /\ Trace[3].ballots = {Trace[1].round, Trace[4].round}
            /\ Trace[3].rejected
====
