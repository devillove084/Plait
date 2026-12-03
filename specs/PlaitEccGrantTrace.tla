---- MODULE PlaitEccGrantTrace ----
EXTENDS Naturals, Sequences

CONSTANT Trace

VARIABLE checked

Init == checked = 0
Next == /\ checked < Len(Trace)
        /\ checked' = checked + 1
Spec == Init /\ [][Next]_checked

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event] = <<"running", "ecc", "neighbor", "release">>

FailedGrantClosesBeforeRelease ==
    /\ checked >= 1 => /\ Trace[1].phase = "Active"
                       /\ Trace[1].fence > 0
    /\ checked >= 2 =>
        /\ Trace[2].phase = "Revoked"
        /\ Trace[2].grant = "Ended"
        /\ Trace[2].reservations = 1
        /\ Trace[2].status = 5
        /\ Trace[2].asyncStatus = 6
        /\ Trace[2].output = 165
    /\ checked >= 4 => /\ Trace[4].reservations = 0
                       /\ Trace[4].reuse = "denied"

NeighborRetainsGrant ==
    checked >= 3 =>
        /\ Trace[3].phase = "Active"
        /\ Trace[3].grant = "Held"
        /\ Trace[3].output = 42

====
