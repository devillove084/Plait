---- MODULE PlaitPeerDeferredOutput ----
EXTENDS Naturals, FiniteSets

CONSTANTS Workers, LastSequence, DrainOutput

VARIABLES calls, phase, written, published, reduced, pending, failed

vars == <<calls, phase, written, published, reduced, pending, failed>>
Seq == 0..LastSequence
Banks == {0, 1}
Bank(s) == s % 2

Init ==
    /\ calls = [w \in Workers |-> 0]
    /\ phase = [w \in Workers |-> "Idle"]
    /\ written = [w \in Workers |-> [b \in Banks |-> 0]]
    /\ published = [w \in Workers |-> [b \in Banks |-> 0]]
    /\ reduced = [w \in Workers |-> [b \in Banks |-> 0]]
    /\ pending = [w \in Workers |-> {}]
    /\ failed = FALSE

Enter(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Idle" /\ s \in Seq
       /\ phase' = [phase EXCEPT ![w] = "Publish"]
       /\ written' = [written EXCEPT ![w][Bank(s)] = s + 1]
       /\ UNCHANGED <<calls, published, reduced, pending, failed>>

Publish(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Publish"
       /\ DrainOutput => pending[w] = {}
       /\ published' = [published EXCEPT ![w][Bank(s)] = s + 1]
       /\ phase' = [phase EXCEPT ![w] = "Reduce"]
       /\ UNCHANGED <<calls, written, reduced, pending, failed>>

Reduce(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Reduce"
       /\ \A p \in Workers : published[p][Bank(s)] >= s + 1
       /\ reduced' = [reduced EXCEPT ![w][Bank(s)] = s + 1]
       /\ phase' = [phase EXCEPT ![w] = "Gather"]
       /\ UNCHANGED <<calls, written, published, pending, failed>>

Return(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Gather"
       /\ \A p \in Workers : reduced[p][Bank(s)] >= s + 1
       /\ pending' = [pending EXCEPT ![w] = @ \cup {s}]
       /\ calls' = [calls EXCEPT ![w] = @ + 1]
       /\ phase' = [phase EXCEPT ![w] = "Idle"]
       /\ UNCHANGED <<written, published, reduced, failed>>

Finish(w, s) ==
    /\ s \in pending[w]
    /\ pending' = [pending EXCEPT ![w] = @ \ {s}]
    /\ UNCHANGED <<calls, phase, written, published, reduced, failed>>

Cancel ==
    /\ ~failed /\ failed' = TRUE
    /\ UNCHANGED <<calls, phase, written, published, reduced, pending>>

Next ==
    \/ \E w \in Workers : Enter(w) \/ Publish(w) \/ Reduce(w) \/ Return(w)
                           \/ \E s \in pending[w] : Finish(w, s)
    \/ Cancel

Spec == Init /\ [][Next]_vars

PendingReadsKeepTheirBank ==
    \A w \in Workers :
        \A s \in pending[w], p \in Workers :
            /\ written[p][Bank(s)] = s + 1
            /\ reduced[p][Bank(s)] = s + 1

OutputWaitBeforePublication ==
    \A w \in Workers : phase[w] \in {"Reduce", "Gather"} => pending[w] = {}
====
