---- MODULE PlaitDurableHandoff ----
EXTENDS Naturals

\* One voter's local persistence contract. The chosen cut and successor
\* quorum are checked separately before the voter advances to readiness.
CONSTANT PersistFirst

VARIABLES memory, journal, published
vars == <<memory, journal, published>>

Initial == [phase |-> 0, ballot |-> 0]
Init == /\ memory = Initial
        /\ journal = Initial
        /\ published = Initial

Seal ==
    /\ memory.phase = 0
    /\ memory' = [memory EXCEPT !.phase = 1]
    /\ UNCHANGED <<journal, published>>

Promise(ballot) ==
    /\ memory.phase = 1
    /\ ballot > memory.ballot
    /\ memory' = [memory EXCEPT !.ballot = ballot]
    /\ UNCHANGED <<journal, published>>

Freeze ==
    /\ memory.phase = 1
    /\ memory.ballot > 0
    /\ memory' = [memory EXCEPT !.phase = 2]
    /\ UNCHANGED <<journal, published>>

Activate ==
    /\ memory.phase = 2
    /\ memory' = [memory EXCEPT !.phase = 3]
    /\ UNCHANGED <<journal, published>>

Persist ==
    /\ journal # memory
    /\ journal' = memory
    /\ UNCHANGED <<memory, published>>

Publish ==
    /\ published # memory
    /\ (~PersistFirst \/ journal = memory)
    /\ published' = memory
    /\ UNCHANGED <<memory, journal>>

Crash ==
    /\ memory # journal
    /\ memory' = journal
    /\ UNCHANGED <<journal, published>>

Next == Seal \/ Freeze \/ Activate
        \/ \E ballot \in 1..2 : Promise(ballot)
        \/ Persist \/ Publish \/ Crash

Spec == Init /\ [][Next]_vars

PublishedIsDurable ==
    /\ published.phase <= journal.phase
    /\ published.ballot <= journal.ballot

RestartKeepsFences ==
    /\ published.phase <= memory.phase
    /\ published.ballot <= memory.ballot
====
