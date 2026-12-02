---- MODULE PlaitPeerPinnedHostBanks ----
EXTENDS Naturals

CONSTANTS Peers, Rounds, PinnedRounds, CheckRetirement
VARIABLES sequence, phase, written, done, open

vars == <<sequence, phase, written, done, open>>
Banks == 1..2
Bank(n) == ((n - 1) % 2) + 1

Init == /\ sequence = [p \in Peers |-> 1]
        /\ phase = [p \in Peers |-> "Idle"]
        /\ written = [p \in Peers |-> [b \in Banks |-> 0]]
        /\ done = written
        /\ open = TRUE

\* A transport operation can advance the sequence without touching this arena.
Bypass(p) ==
    /\ open
    /\ phase[p] = "Idle"
    /\ sequence[p] \in (1..Rounds) \ PinnedRounds
    /\ sequence' = [sequence EXCEPT ![p] = @ + 1]
    /\ UNCHANGED <<phase, written, done, open>>

Publish(p) ==
    LET n == sequence[p] IN
    /\ open
    /\ phase[p] = "Idle"
    /\ n \in PinnedRounds
    /\ written' = [written EXCEPT ![p][Bank(n)] = n]
    /\ phase' = [phase EXCEPT ![p] = "Published"]
    /\ UNCHANGED <<sequence, done, open>>

StartRead(p) ==
    LET n == sequence[p] IN
    /\ open
    /\ phase[p] = "Published"
    /\ \A q \in Peers : written[q][Bank(n)] = n
    /\ phase' = [phase EXCEPT ![p] = "Reading"]
    /\ UNCHANGED <<sequence, written, done, open>>

FinishRead(p) ==
    LET n == sequence[p] IN
    /\ phase[p] = "Reading"
    /\ done' = [done EXCEPT ![p][Bank(n)] = n]
    /\ phase' = [phase EXCEPT ![p] = "Retired"]
    /\ UNCHANGED <<sequence, written, open>>

Return(p) ==
    LET n == sequence[p] IN
    /\ open
    /\ phase[p] = "Retired"
    /\ CheckRetirement => \A q \in Peers : done[q][Bank(n)] >= n
    /\ sequence' = [sequence EXCEPT ![p] = n + 1]
    /\ phase' = [phase EXCEPT ![p] = "Idle"]
    /\ UNCHANGED <<written, done, open>>

Cancel ==
    /\ open
    /\ open' = FALSE
    /\ UNCHANGED <<sequence, phase, written, done>>

Next == Cancel \/
    \E p \in Peers : Bypass(p) \/ Publish(p) \/ StartRead(p) \/ FinishRead(p) \/ Return(p)
Spec == Init /\ [][Next]_vars

ReadsSeeTheirGeneration ==
    \A p \in Peers : phase[p] = "Reading" =>
        \A q \in Peers : written[q][Bank(sequence[p])] = sequence[p]

ReuseFollowsBothReaders ==
    \A p, q \in Peers : \A b \in Banks :
        (written[p][b] >= 3 /\ written[p][b] - 2 \in PinnedRounds)
        => done[q][b] >= written[p][b] - 2
====
