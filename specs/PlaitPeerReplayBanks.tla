---- MODULE PlaitPeerReplayBanks ----
EXTENDS Naturals

CONSTANTS Peers, Rounds, CheckReady
VARIABLES consumed, written, ready, phase

vars == <<consumed, written, ready, phase>>
Banks == 1..2
Round(p) == consumed[p] + 1
Bank(n) == ((n - 1) % 2) + 1

Init == /\ consumed = [p \in Peers |-> 0]
        /\ written = [p \in Peers |-> [b \in Banks |-> 0]]
        /\ ready = written
        /\ phase = [p \in Peers |-> "Idle"]

Stage(p) ==
    LET n == Round(p) IN
    /\ phase[p] = "Idle"
    /\ n <= Rounds
    /\ written' = [written EXCEPT ![p][Bank(n)] = n]
    /\ phase' = [phase EXCEPT ![p] = "Staged"]
    /\ UNCHANGED <<consumed, ready>>

Publish(p) ==
    LET n == Round(p) IN
    /\ phase[p] = "Staged"
    /\ ready' = [ready EXCEPT ![p][Bank(n)] = n]
    /\ phase' = [phase EXCEPT ![p] = "Published"]
    /\ UNCHANGED <<consumed, written>>

Read(p) ==
    LET n == Round(p) IN
    /\ phase[p] = "Published"
    /\ CheckReady => \A q \in Peers : ready[q][Bank(n)] = n
    /\ phase' = [phase EXCEPT ![p] = "Reading"]
    /\ UNCHANGED <<consumed, written, ready>>

Complete(p) ==
    /\ phase[p] = "Reading"
    /\ consumed' = [consumed EXCEPT ![p] = Round(p)]
    /\ phase' = [phase EXCEPT ![p] = "Idle"]
    /\ UNCHANGED <<written, ready>>

Stop(p) ==
    /\ phase[p] # "Stopped"
    /\ phase' = [phase EXCEPT ![p] = "Stopped"]
    /\ UNCHANGED <<consumed, written, ready>>

Next == \E p \in Peers : Stage(p) \/ Publish(p) \/ Read(p) \/ Complete(p) \/ Stop(p)
Spec == Init /\ [][Next]_vars

ReadsSeeTheirGeneration ==
    \A p \in Peers : phase[p] = "Reading" =>
        \A q \in Peers : written[q][Bank(Round(p))] = Round(p)

\* A replay may stage n only after its own n-1 has consumed. Its n-1
\* acquired every peer's n-1 publication. Each producer had already
\* consumed n-2 when it issued that publication.
ReuseFollowsConsumption ==
    \A p \in Peers, b \in Banks, q \in Peers :
        written[p][b] > 2 => consumed[q] >= written[p][b] - 2
====
