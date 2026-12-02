---- MODULE PlaitPeerLocalBanks ----
EXTENDS Naturals, FiniteSets

CONSTANTS Workers, HostWorker, LastSequence, Banks, RequireReduced, PublishBeforeReady, RequireInputReady

ASSUME /\ HostWorker \in Workers
       /\ Cardinality(Workers) >= 2
       /\ LastSequence \in Nat
       /\ Banks \in Nat \ {0}
       /\ RequireReduced \in BOOLEAN
       /\ PublishBeforeReady \in BOOLEAN
       /\ RequireInputReady \in BOOLEAN

VARIABLES sequence, phase, written, inputReady, published, advertised, aborted, lost, wrongRoute, reduced, pending

vars == <<sequence, phase, written, inputReady, published, advertised, aborted, lost, wrongRoute, reduced, pending>>
Sequences == 0..LastSequence
NoPending == LastSequence + 1
BankIds == 0..(Banks - 1)
Bank(seq) == seq % Banks
Sharded(seq) == seq >= 2
NeverShard(seq) == FALSE
EarlyInput(seq) == PublishBeforeReady /\ ~Sharded(seq)
Offer(worker, seq) == IF seq = 1 /\ worker = HostWorker THEN "TCP" ELSE "CUDA"
PlannedRoute(seq) == IF seq = 1 THEN "TCP" ELSE "CUDA"

Init ==
    /\ sequence = [p \in Workers |-> 0]
    /\ phase = [p \in Workers |-> "Idle"]
    /\ written = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ inputReady = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ published = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ advertised = [p \in Workers |-> [b \in BankIds |-> "None"]]
    /\ reduced = [p \in Workers |-> [b \in BankIds |-> 0]]
    /\ pending = [p \in Workers |-> NoPending]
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
       /\ UNCHANGED <<sequence, inputReady, published, advertised, aborted, lost, wrongRoute, reduced, pending>>

\* The proposed early route publishes the descriptor while the GPU copy
\* is queued. Completion uses a separate generation in the device bank.
FinishInput(p) ==
    LET seq == sequence[p]
        bank == Bank(seq)
    IN /\ p \notin lost /\ EarlyInput(seq) /\ Offer(p, seq) = "CUDA"
       /\ phase[p] \in {"Staging", "Published"}
       /\ inputReady[p][bank] # seq + 1
       /\ inputReady' = [inputReady EXCEPT ![p][bank] = seq + 1]
       /\ UNCHANGED <<sequence, phase, written, published, advertised, aborted, lost, wrongRoute, reduced, pending>>

\* On the synchronous route, publishing also attests copy completion.
Publish(p) ==
    LET seq == sequence[p]
        bank == Bank(seq)
    IN /\ ~aborted /\ p \notin lost
       /\ phase[p] = "Staging"
       /\ pending[p] = NoPending
       /\ phase' = [phase EXCEPT ![p] = "Published"]
       /\ published' = [published EXCEPT ![p][bank] = seq + 1]
       /\ advertised' = [advertised EXCEPT ![p][bank] = Offer(p, seq)]
       /\ inputReady' = IF ~EarlyInput(seq) /\ Offer(p, seq) = "CUDA"
                        THEN [inputReady EXCEPT ![p][bank] = seq + 1]
                        ELSE inputReady
       /\ UNCHANGED <<sequence, written, aborted, lost, wrongRoute, reduced, pending>>

\* Every offer must agree before a device read. TCP fallback only needs the
\* local producer to finish its staged copy before reading its input.
ReadyFor(p, seq, route) ==
    LET bank == Bank(seq)
    IN IF route = "CUDA"
       THEN \A q \in Workers : inputReady[q][bank] = seq + 1
       ELSE Offer(p, seq) # "CUDA" \/ inputReady[p][bank] = seq + 1

StartReduction(p) ==
    LET seq == sequence[p]
        bank == Bank(seq)
        route == IF \A q \in Workers : advertised[q][bank] = "CUDA"
                 THEN "CUDA" ELSE "TCP"
    IN /\ ~aborted /\ p \notin lost
       /\ phase[p] = "Published"
       /\ \A q \in Workers : published[q][bank] >= seq + 1
       /\ RequireInputReady => ReadyFor(p, seq, route)
       /\ phase' = [phase EXCEPT ![p] = route]
       /\ wrongRoute' = (wrongRoute \/ route # PlannedRoute(seq))
       /\ UNCHANGED <<sequence, written, inputReady, published, advertised, aborted, lost, reduced, pending>>

\* A worker reduces its shard in place on the shared bank. Other workers
\* work on disjoint shard offsets, and the stream is synchronized first.
PublishReduced(p) ==
    LET seq == sequence[p]
    IN /\ ~aborted /\ p \notin lost
       /\ Sharded(seq) /\ phase[p] = "CUDA"
       /\ reduced' = [reduced EXCEPT ![p][Bank(seq)] = seq + 1]
       /\ phase' = [phase EXCEPT ![p] = "GatherWait"]
       /\ UNCHANGED <<sequence, written, inputReady, published, advertised, aborted, lost, wrongRoute, pending>>

StartGather(p) ==
    LET seq == sequence[p]
    IN /\ ~aborted /\ p \notin lost
       /\ phase[p] = "GatherWait"
       /\ RequireReduced => \A q \in Workers : reduced[q][Bank(seq)] >= seq + 1
       /\ phase' = [phase EXCEPT ![p] = "Gather"]
       /\ UNCHANGED <<sequence, written, inputReady, published, advertised, aborted, lost, wrongRoute, reduced, pending>>

\* Replicated AllReduce and direct AllGather read the published input.
DeviceOutput(p) == phase[p] = "Gather" \/ (phase[p] = "CUDA" /\ ~Sharded(sequence[p]))

\* Completion includes stream synchronization, so only this step enables the
\* next sequence for this participant. Current reads may finish after failure.
Complete(p) ==
    /\ p \notin lost
    /\ phase[p] = "TCP" \/ DeviceOutput(p)
    /\ phase' = [phase EXCEPT ![p] = "Idle"]
    /\ sequence' = [sequence EXCEPT ![p] = @ + 1]
    /\ UNCHANGED <<written, inputReady, published, advertised, aborted, lost, wrongRoute, reduced, pending>>

\* Recording an event allows the next input to stage in the other bank.
\* Advertise that input only after the previous peer reads have finished.
DeferOutput(p) ==
    /\ p \notin lost /\ DeviceOutput(p) /\ pending[p] = NoPending
    /\ pending' = [pending EXCEPT ![p] = sequence[p]]
    /\ phase' = [phase EXCEPT ![p] = "Idle"]
    /\ sequence' = [sequence EXCEPT ![p] = @ + 1]
    /\ UNCHANGED <<written, inputReady, published, advertised, aborted, lost, wrongRoute, reduced>>

DrainOutput(p) ==
    /\ p \notin lost /\ pending[p] # NoPending
    /\ pending' = [pending EXCEPT ![p] = NoPending]
    /\ UNCHANGED <<sequence, phase, written, inputReady, published, advertised, aborted, lost, wrongRoute, reduced>>

Lose(p) ==
    /\ ~aborted /\ lost = {}
    /\ lost' = {p}
    /\ phase' = [phase EXCEPT ![p] = "Stopped"]
    /\ UNCHANGED <<sequence, written, inputReady, published, advertised, aborted, wrongRoute, reduced, pending>>

ObserveLoss ==
    /\ ~aborted /\ lost # {}
    /\ aborted' = TRUE
    /\ UNCHANGED <<sequence, phase, written, inputReady, published, advertised, lost, wrongRoute, reduced, pending>>

Next ==
    \/ \E p \in Workers : Stage(p) \/ FinishInput(p) \/ Publish(p) \/ StartReduction(p)
                          \/ PublishReduced(p) \/ StartGather(p) \/ Complete(p)
                          \/ DeferOutput(p) \/ DrainOutput(p) \/ Lose(p)
    \/ ObserveLoss

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ sequence \in [Workers -> 0..(LastSequence + 1)]
    /\ phase \in [Workers -> {"Idle", "Staging", "Published", "CUDA", "TCP", "GatherWait", "Gather", "Stopped"}]
    /\ written \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ inputReady \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ published \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ advertised \in [Workers -> [BankIds -> {"None", "CUDA", "TCP"}]]
    /\ reduced \in [Workers -> [BankIds -> 0..(LastSequence + 1)]]
    /\ pending \in [Workers -> Sequences \cup {NoPending}]
    /\ aborted \in BOOLEAN /\ lost \subseteq Workers /\ wrongRoute \in BOOLEAN

CanonicalRoute == ~wrongRoute

ReadBankStaysAtSequence ==
    \A p \in Workers :
        /\ phase[p] \in {"CUDA", "Gather"} =>
               \A q \in Workers : written[q][Bank(sequence[p])] = sequence[p] + 1
        /\ pending[p] # NoPending =>
               \A q \in Workers : written[q][Bank(pending[p])] = pending[p] + 1

PublishedDeviceWriteStarted ==
    \A p \in Workers :
        phase[p] = "Published" /\ Offer(p, sequence[p]) = "CUDA" =>
            written[p][Bank(sequence[p])] = sequence[p] + 1

ReadFollowsInputCompletion ==
    \A p \in Workers :
        /\ phase[p] \in {"CUDA", "Gather"} => ReadyFor(p, sequence[p], "CUDA")
        /\ phase[p] = "TCP" => ReadyFor(p, sequence[p], "TCP")
        /\ pending[p] # NoPending => ReadyFor(p, pending[p], "CUDA")

GatherReadsOnlyReducedSlices ==
    \A p \in Workers :
        /\ phase[p] = "Gather" =>
               \A q \in Workers : reduced[q][Bank(sequence[p])] = sequence[p] + 1
        /\ pending[p] # NoPending /\ Sharded(pending[p]) =>
               \A q \in Workers : reduced[q][Bank(pending[p])] = pending[p] + 1
====
