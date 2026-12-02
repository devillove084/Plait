---- MODULE PlaitDecisionSyncTrace ----
EXTENDS Naturals, Integers, Sequences

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event] = <<"lost", "majority", "repaired", "restarted">>

SameHistoryAfterRestart ==
    LET lost == Trace[1]
        majority == Trace[2]
        repaired == Trace[3]
        restarted == Trace[4]
    IN /\ IF step < 2 THEN TRUE
          ELSE /\ lost.signal = 9
               /\ Len(majority.applied) > lost.voters \div 2
               /\ majority.applied[1] > lost.prefix + 64
               /\ majority.applied[1] = majority.applied[2]
               /\ majority.output[1] = majority.output[2]
       /\ IF step < 3 THEN TRUE
          ELSE /\ repaired.applied = majority.applied[1]
               /\ repaired.output = majority.output[1]
               /\ repaired.nextApplied = repaired.applied + 1
       /\ IF step < 4 THEN TRUE
          ELSE /\ restarted.liveDonors = 0
               /\ restarted.applied = repaired.nextApplied
               /\ restarted.output = repaired.output
               /\ restarted.dependent = repaired.dependent
====
