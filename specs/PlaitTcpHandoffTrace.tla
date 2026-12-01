---- MODULE PlaitTcpHandoffTrace ----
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
       = <<"voter_lost", "sealed_restart", "successor_active", "successor_decided">>

ProcessHandoff ==
    /\ IF step < 2 THEN TRUE
       ELSE /\ Trace[1].signal = 9
            /\ Trace[2].oldVoters = Trace[1].oldVoters
            /\ Trace[2].competingReplicas = 0
    /\ IF step < 3 THEN TRUE
       ELSE /\ Trace[3].newVoters = Trace[1].oldVoters - 1
            /\ Trace[3].active > Trace[3].newVoters \div 2
    /\ IF step < 4 THEN TRUE
       ELSE /\ Trace[4].matching = Trace[3].active
            /\ Trace[4].retiredExited = 1
            /\ Trace[4].restartRefused = 1
====
