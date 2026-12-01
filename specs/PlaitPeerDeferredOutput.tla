---- MODULE PlaitPeerDeferredOutput ----
EXTENDS Naturals, FiniteSets

CONSTANTS Workers, LastSequence, DrainOutput, RequireReduced

VARIABLES calls, phase, written, published, reduced, issued, pending, failed

vars == <<calls, phase, written, published, reduced, issued, pending, failed>>
Seq == 0..LastSequence
Banks == {0, 1}
Bank(s) == s % 2

Init ==
    /\ calls = [w \in Workers |-> 0]
    /\ phase = [w \in Workers |-> "Idle"]
    /\ written = [w \in Workers |-> [b \in Banks |-> 0]]
    /\ published = [w \in Workers |-> [b \in Banks |-> 0]]
    /\ reduced = [w \in Workers |-> [b \in Banks |-> 0]]
    /\ issued = [w \in Workers |-> {}]
    /\ pending = [w \in Workers |-> {}]
    /\ failed = FALSE

Enter(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Idle" /\ s \in Seq
       /\ phase' = [phase EXCEPT ![w] = "Publish"]
       /\ written' = [written EXCEPT ![w][Bank(s)] = s + 1]
       /\ UNCHANGED <<calls, published, reduced, issued, pending, failed>>

Publish(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Publish"
       /\ DrainOutput => pending[w] = {}
       /\ published' = [published EXCEPT ![w][Bank(s)] = s + 1]
       /\ phase' = [phase EXCEPT ![w] = "Reduce"]
       /\ UNCHANGED <<calls, written, reduced, issued, pending, failed>>

Reduce(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Reduce"
       /\ \A p \in Workers : published[p][Bank(s)] >= s + 1
       \* Sharded CUDA Sum can overwrite its own inactive bank for input staging.
       /\ written' = [written EXCEPT ![w][1 - Bank(s)] = 0]
       /\ reduced' = [reduced EXCEPT ![w][Bank(s)] = s + 1]
       /\ phase' = [phase EXCEPT ![w] = "Gather"]
       /\ UNCHANGED <<calls, published, issued, pending, failed>>

\* A copy reads just its source's reduced shard. It can be in flight
\* while other owners are still reducing their disjoint shards.
IssueRead(w, source) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Gather"
       /\ source \notin issued[w]
       /\ RequireReduced => reduced[source][Bank(s)] >= s + 1
       /\ issued' = [issued EXCEPT ![w] = @ \cup {source}]
       /\ UNCHANGED <<calls, written, published, reduced, phase, pending, failed>>

Return(w) ==
    LET s == calls[w]
    IN /\ ~failed /\ phase[w] = "Gather"
       /\ issued[w] = Workers
       /\ issued' = [issued EXCEPT ![w] = {}]
       /\ pending' = [pending EXCEPT ![w] = @ \cup {s}]
       /\ calls' = [calls EXCEPT ![w] = @ + 1]
       /\ phase' = [phase EXCEPT ![w] = "Idle"]
       /\ UNCHANGED <<written, published, reduced, failed>>

Finish(w, s) ==
    /\ s \in pending[w]
    /\ pending' = [pending EXCEPT ![w] = @ \ {s}]
    /\ UNCHANGED <<calls, phase, written, published, reduced, issued, failed>>

Cancel ==
    /\ ~failed /\ failed' = TRUE
    /\ UNCHANGED <<calls, phase, written, published, reduced, issued, pending>>

Next ==
    \/ \E w \in Workers : Enter(w) \/ Publish(w) \/ Reduce(w) \/ Return(w)
                           \/ (\E p \in Workers : IssueRead(w, p))
                           \/ (\E s \in pending[w] : Finish(w, s))
    \/ Cancel

Spec == Init /\ [][Next]_vars

IssuedReadsKeepTheirBank ==
    \A w, p \in Workers : p \in issued[w] =>
        LET s == calls[w]
        IN /\ written[p][Bank(s)] = s + 1
           /\ reduced[p][Bank(s)] = s + 1

PendingReadsKeepTheirBank ==
    \A w \in Workers :
        \A s \in pending[w], p \in Workers :
            /\ written[p][Bank(s)] = s + 1
            /\ reduced[p][Bank(s)] = s + 1

OutputWaitBeforePublication ==
    \A w \in Workers : phase[w] \in {"Reduce", "Gather"} => pending[w] = {}
====
