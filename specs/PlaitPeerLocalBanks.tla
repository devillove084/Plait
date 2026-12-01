---- MODULE PlaitPeerLocalBanks ----
EXTENDS Naturals, FiniteSets

CONSTANTS Workers, HostWorker, LastSequence, Banks, RequireReduced

ASSUME /\ HostWorker \in Workers
       /\ Cardinality(Workers) >= 2
       /\ LastSequence \in Nat
       /\ Banks \in Nat \ {0}
       /\ RequireReduced \in BOOLEAN

VARIABLES sequence, phase, written, published, advertised, aborted, lost, wrongRoute, reduced

vars == <<sequence, phase, written, published, advertised, aborted, lost, wrongRoute, reduced>>
Sequences == 0..LastSequence
BankIds == 0..(Banks - 1)
Bank(seq) == seq % Banks
Sharded(seq) == seq >= 2
Offer(worker, seq) == IF seq = 1 /\ worker = HostWorker THEN "TCP" ELSE "CUDA"
PlannedRoute(seq) == IF seq = 1 THEN "TCP" ELSE "CUDA"

Init ==
    /\ sequence = [p \in Workers |-> 0]
    /\ phase = [p \in Workers |-> "Idle"]
    /\ written = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ published = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ advertised = [p \in Workers |-> [b \in BankIds |-> "None"]]
    /\ reduced = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ aborted = FALSE
    /\ lost = {}
    /\ wrongRoute = FALSE

\* A producer may overwrite its bank during the copy, before publishing readiness.
Stage(p) ==
    LET seq == sequence[p]
        bank == Bank(seq)
    IN /\ ~aborted /\ p \notin lost
       /\ seq \in Sequences /\ phase[p] = "Idle"
       /\ phase' = [phase EXCEPT ![p] = "Staging"]
       /\ written' = IF Offer(p, seq) = "CUDA"
                       THEN [written EXCEPT ![p][bank] = seq + 1]
                       ELSE written
       /\ UNCHANGED <<sequence, published, advertised, aborted, lost, wrongRoute, reduced>>

\* Release publication follows completion of the device copy on that stream.
Publish(p) ==
    LET seq == sequence[p]
        bank == Bank(seq)
    IN /\ ~aborted /\ p \notin lost
       /\ phase[p] = "Staging"
       /\ phase' = [phase EXCEPT ![p] = "Published"]
       /\ published' = [published EXCEPT ![p][bank] = seq + 1]
       /\ advertised' = [advertised EXCEPT ![p][bank] = Offer(p, seq)]
       /\ UNCHANGED <<sequence, written, aborted, lost, wrongRoute, reduced>>

\* The implementation permits a native reduction only after every offer agrees.
StartReduction(p) ==
    LET seq == sequence[p]
        bank == Bank(seq)
        route == IF \A q \in Workers : advertised[q][bank] = "CUDA"
                 THEN "CUDA" ELSE "TCP"
    IN /\ ~aborted /\ p \notin lost
       /\ phase[p] = "Published"
       /\ \A q \in Workers : published[q][bank] >= seq + 1
       /\ phase' = [phase EXCEPT ![p] = route]
       /\ wrongRoute' = (wrongRoute \/ route # PlannedRoute(seq))
       /\ UNCHANGED <<sequence, written, published, advertised, aborted, lost, reduced>>

\* A worker reduces its shard in place on the shared bank. Other workers
\* work on disjoint shard offsets, and the stream is synchronized first.
PublishReduced(p) ==
    LET seq == sequence[p]
    IN /\ ~aborted /\ p \notin lost
       /\ Sharded(seq) /\ phase[p] = "CUDA"
       /\ reduced' = [reduced EXCEPT ![p][Bank(seq)] = seq + 1]
       /\ phase' = [phase EXCEPT ![p] = "GatherWait"]
       /\ UNCHANGED <<sequence, written, published, advertised, aborted, lost, wrongRoute>>

StartGather(p) ==
    LET seq == sequence[p]
    IN /\ ~aborted /\ p \notin lost
       /\ phase[p] = "GatherWait"
       /\ RequireReduced => \A q \in Workers : reduced[q][Bank(seq)] >= seq + 1
       /\ phase' = [phase EXCEPT ![p] = "Gather"]
       /\ UNCHANGED <<sequence, written, published, advertised, aborted, lost, wrongRoute, reduced>>

\* Completion includes stream synchronization, so only this step enables the
\* next sequence for this participant. Current reads may finish after failure.
Complete(p) ==
    /\ p \notin lost
    /\ \/ phase[p] \in {"Gather", "TCP"}
       \/ phase[p] = "CUDA" /\ ~Sharded(sequence[p])
    /\ phase' = [phase EXCEPT ![p] = "Idle"]
    /\ sequence' = [sequence EXCEPT ![p] = @ + 1]
    /\ UNCHANGED <<written, published, advertised, aborted, lost, wrongRoute, reduced>>

Lose(p) ==
    /\ ~aborted /\ lost = {}
    /\ lost' = {p}
    /\ phase' = [phase EXCEPT ![p] = "Stopped"]
    /\ UNCHANGED <<sequence, written, published, advertised, aborted, wrongRoute, reduced>>

ObserveLoss ==
    /\ ~aborted /\ lost # {}
    /\ aborted' = TRUE
    /\ UNCHANGED <<sequence, phase, written, published, advertised, lost, wrongRoute, reduced>>

Next ==
    \/ \E p \in Workers : Stage(p) \/ Publish(p) \/ StartReduction(p)
                          \/ PublishReduced(p) \/ StartGather(p) \/ Complete(p) \/ Lose(p)
    \/ ObserveLoss

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ sequence \in [Workers -> 0..(LastSequence + 1)]
    /\ phase \in [Workers -> {"Idle", "Staging", "Published", "CUDA", "TCP", "GatherWait", "Gather", "Stopped"}]
    /\ written \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ published \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ advertised \in [Workers -> [BankIds -> {"None", "CUDA", "TCP"}]]
    /\ reduced \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ aborted \in BOOLEAN /\ lost \subseteq Workers /\ wrongRoute \in BOOLEAN

CanonicalRoute == ~wrongRoute

ReadBankStaysAtSequence ==
    \A p \in Workers :
        phase[p] \in {"CUDA", "Gather"} =>
            \A q \in Workers : written[q][Bank(sequence[p])] = sequence[p] + 1

PublishedDeviceWriteFinished ==
    \A p \in Workers :
        phase[p] = "Published" /\ Offer(p, sequence[p]) = "CUDA" =>
            written[p][Bank(sequence[p])] = sequence[p] + 1
GatherReadsOnlyReducedSlices ==
    \A p \in Workers :
        phase[p] = "Gather" =>
            \A q \in Workers : reduced[q][Bank(sequence[p])] = sequence[p] + 1
====
