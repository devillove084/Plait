---- MODULE PlaitPeerLocalBanks ----
EXTENDS Naturals, FiniteSets

CONSTANTS Workers, HostWorker, LastSequence, Banks

ASSUME /\ HostWorker \in Workers
       /\ Cardinality(Workers) >= 2
       /\ LastSequence \in Nat
       /\ Banks \in Nat \ {0}

VARIABLES sequence, phase, written, published, advertised, aborted, lost, wrongRoute

vars == <<sequence, phase, written, published, advertised, aborted, lost, wrongRoute>>
Sequences == 0..LastSequence
BankIds == 0..(Banks - 1)
Bank(seq) == seq % Banks
Offer(worker, seq) == IF seq = 1 /\ worker = HostWorker THEN "TCP" ELSE "CUDA"
PlannedRoute(seq) == IF seq = 1 THEN "TCP" ELSE "CUDA"

Init ==
    /\ sequence = [p \in Workers |-> 0]
    /\ phase = [p \in Workers |-> "Idle"]
    /\ written = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ published = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ advertised = [p \in Workers |-> [b \in BankIds |-> "None"]]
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
       /\ UNCHANGED <<sequence, published, advertised, aborted, lost, wrongRoute>>

\* Release publication follows completion of the device copy on that stream.
Publish(p) ==
    LET seq == sequence[p]
        bank == Bank(seq)
    IN /\ ~aborted /\ p \notin lost
       /\ phase[p] = "Staging"
       /\ phase' = [phase EXCEPT ![p] = "Published"]
       /\ published' = [published EXCEPT ![p][bank] = seq + 1]
       /\ advertised' = [advertised EXCEPT ![p][bank] = Offer(p, seq)]
       /\ UNCHANGED <<sequence, written, aborted, lost, wrongRoute>>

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
       /\ UNCHANGED <<sequence, written, published, advertised, aborted, lost>>

\* Completion includes stream synchronization, so only this step enables the
\* next sequence for this participant. Current reads may finish after failure.
Complete(p) ==
    /\ p \notin lost
    /\ phase[p] \in {"CUDA", "TCP"}
    /\ phase' = [phase EXCEPT ![p] = "Idle"]
    /\ sequence' = [sequence EXCEPT ![p] = @ + 1]
    /\ UNCHANGED <<written, published, advertised, aborted, lost, wrongRoute>>

Lose(p) ==
    /\ ~aborted /\ lost = {}
    /\ lost' = {p}
    /\ phase' = [phase EXCEPT ![p] = "Stopped"]
    /\ UNCHANGED <<sequence, written, published, advertised, aborted, wrongRoute>>

ObserveLoss ==
    /\ ~aborted /\ lost # {}
    /\ aborted' = TRUE
    /\ UNCHANGED <<sequence, phase, written, published, advertised, lost, wrongRoute>>

Next ==
    \/ \E p \in Workers : Stage(p) \/ Publish(p) \/ StartReduction(p) \/ Complete(p) \/ Lose(p)
    \/ ObserveLoss

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ sequence \in [Workers -> 0..(LastSequence + 1)]
    /\ phase \in [Workers -> {"Idle", "Staging", "Published", "CUDA", "TCP", "Stopped"}]
    /\ written \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ published \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ advertised \in [Workers -> [BankIds -> {"None", "CUDA", "TCP"}]]
    /\ aborted \in BOOLEAN /\ lost \subseteq Workers /\ wrongRoute \in BOOLEAN

CanonicalRoute == ~wrongRoute

ReadBankStaysAtSequence ==
    \A p \in Workers :
        phase[p] = "CUDA" =>
            \A q \in Workers : written[q][Bank(sequence[p])] = sequence[p] + 1

PublishedDeviceWriteFinished ==
    \A p \in Workers :
        phase[p] = "Published" /\ Offer(p, sequence[p]) = "CUDA" =>
            written[p][Bank(sequence[p])] = sequence[p] + 1
====
