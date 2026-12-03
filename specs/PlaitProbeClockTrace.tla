---- MODULE PlaitProbeClockTrace ----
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
        <<"observer_ahead", "observer_rollback", "source_rollback", "age_underflow">>

RebasedProbeAge ==
    \A i \in 1..checked :
        LET row == Trace[i]
            transitAge == row.age + row.rtt
        IN IF row.now >= transitAge
            THEN /\ row.accepted
                 /\ row.observedAt = row.now - transitAge
            ELSE /\ ~row.accepted
                 /\ row.observedAt = 0
                 /\ row.revision = 0

RevisionIgnoresClockSteps ==
    /\ \A i \in 1..checked : Trace[i].accepted => Trace[i].revision = Trace[i].sourceRevision
    /\ checked >= 2 =>
        /\ Trace[2].now < Trace[1].now
        /\ Trace[2].revision = Trace[1].revision
    /\ checked >= 3 =>
        /\ Trace[3].sourceWall < Trace[2].sourceWall
        /\ Trace[3].revision > Trace[2].revision

====
