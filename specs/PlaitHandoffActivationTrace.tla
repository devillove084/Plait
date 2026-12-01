---- MODULE PlaitHandoffActivationTrace ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event]
       = <<"first_active", "fenced", "second_active", "committed">>

FencedActivation ==
    /\ IF step < 2 THEN TRUE
       ELSE LET a == Trace[1] IN
            /\ a.signers \subseteq a.old \ {a.removed}
            /\ a.active \subseteq a.signers
            /\ Cardinality(a.active) <= Cardinality(a.old \ {a.removed}) \div 2
            /\ a.firstVersion = a.secondVersion + 1
            /\ Trace[2].oldReadReplies = 1
            /\ Trace[2].oldCommitsApplied = 0
            /\ Trace[2].earlyApplied = 0
    /\ IF step < 4 THEN TRUE
       ELSE /\ Trace[3].active = Trace[1].signers
            /\ Cardinality(Trace[3].active) > Cardinality(Trace[1].old \ {Trace[1].removed}) \div 2
            /\ Trace[4].applied = Trace[3].active
            /\ Trace[4].version = Trace[3].version
            /\ Trace[4].version = Trace[1].firstVersion
            /\ Trace[4].restartOldCommitsApplied = 0
====
