---- MODULE PlaitHandoffSuccessorTrace ----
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
       = <<"waiting_for_cut", "waiting_for_cut", "frozen", "certified">>

RecoveryBeforeReceipt ==
    /\ \A i \in 1..2 : step >= i => Trace[i].receipts = 0
    /\ IF step < 4 THEN TRUE
       ELSE /\ \A i \in 1..2 : Trace[i].pending \in Trace[4].cut
            /\ {Trace[1].voter, Trace[2].voter} = Trace[4].ready

FrozenReadOnly ==
    IF step < 3 THEN TRUE
    ELSE /\ Trace[3].readReplies = 1
         /\ Trace[3].executedBefore = Trace[3].executedAfter
         /\ Trace[3].promisesUnchanged
         /\ Trace[3].duplicateCertificates = 0

SuccessorQuorum ==
    IF step < 4 THEN TRUE
    ELSE LET c == Trace[4] IN
         /\ c.selectedBy \subseteq c.old
         /\ Cardinality(c.selectedBy) > Cardinality(c.old) \div 2
         /\ c.successor = c.old \ {c.removed}
         /\ c.ready \subseteq c.successor
         /\ Cardinality(c.ready) > Cardinality(c.successor) \div 2
         /\ c.mixedCertificates = 0
         /\ c.nextVersion = c.oldVersion + 1
         /\ Trace[3].lookup \in c.cut
         /\ Trace[3].late \notin c.cut
         /\ Trace[3].voter \in c.ready
====
