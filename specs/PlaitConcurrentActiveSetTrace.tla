---- MODULE PlaitConcurrentActiveSetTrace ----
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
        <<"before", "concurrent_read", "receipts", "final">>

Prior == <<1, 1, 1>>
Left == <<2, 2, 1>>
Right == <<1, 2, 2>>

ActiveSetsAreAtomic ==
    /\ checked >= 1 => Trace[1].active = Prior
    /\ checked >= 2 => Trace[2].active \in {Prior, Left, Right}
    /\ checked >= 3 => /\ Trace[3].winner \in {"left", "right"}
                       /\ Trace[3].rejectedEpoch = 2
    /\ checked >= 4 =>
        LET committed == IF Trace[3].winner = "left" THEN Left ELSE Right
        IN /\ Trace[4].active = committed
           /\ Trace[2].active \in {Prior, committed}

PriorGrantsRemainReserved ==
    checked >= 4 => /\ Trace[4].draining = 2
                    /\ Trace[4].held = 3

====
