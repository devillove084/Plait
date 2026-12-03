---- MODULE PlaitPartitionRecoveryTrace ----
EXTENDS Naturals, Sequences

CONSTANT Trace

VARIABLE checked

Init == checked = 0
Next == /\ checked < Len(Trace)
        /\ checked' = checked + 1
Spec == Init /\ [][Next]_checked

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event] =
        <<"partitioned", "majority_recovered", "healed", "quiescent">>

MinorityFenced ==
    /\ checked >= 1 => /\ Trace[1].linksBlocked = 4
                       /\ Trace[1].applied = <<0, 0, 0>>
    /\ checked >= 2 => /\ Trace[2].linksBlocked = 4
                       /\ Trace[2].applied = <<0, 1, 1>>
                       /\ ~Trace[2].originMatches

StableDecisionAfterHealing ==
    /\ \A i \in 2..checked :
        /\ Trace[i].survivorsMatch
        /\ Trace[i].survivorValue = 11
    /\ \A i \in 3..checked :
        /\ Trace[i].linksBlocked = 0
        /\ Trace[i].applied = <<1, 1, 1>>
        /\ Trace[i].originMatches

====
