---- MODULE PlaitGraphSendSnapshot ----
EXTENDS Naturals

CONSTANTS RequestCount, SlotCount, StreamOrdered, WaitForCopy, HoldThroughReadback,
          WaitToRelease

ASSUME /\ RequestCount \in Nat
       /\ SlotCount \in 1..RequestCount

Requests == 1..RequestCount
Slots == 0..(SlotCount - 1)
Slot(t) == (t - 1) % SlotCount

VARIABLES admitted, written, copied, reading, readbacks, sent, snapshots, wire,
          delivered, closing, released
vars == <<admitted, written, copied, reading, readbacks, sent, snapshots, wire,
         delivered, closing, released>>

Init ==
    /\ admitted = 0 /\ written = 0 /\ copied = 0
    /\ reading = 0 /\ readbacks = 0 /\ sent = 0 /\ wire = 0
    /\ snapshots = [s \in Slots |-> 0]
    /\ delivered = [t \in Requests |-> 0]
    /\ closing = FALSE /\ released = FALSE

Submit ==
    /\ ~closing /\ admitted < RequestCount
    /\ admitted - (IF HoldThroughReadback THEN readbacks ELSE copied) < SlotCount
    /\ admitted' = admitted + 1
    /\ UNCHANGED <<written, copied, reading, readbacks, sent, snapshots, wire,
                   delivered, closing, released>>

Replay ==
    /\ written < admitted
    /\ StreamOrdered => written = copied
    /\ written' = written + 1
    /\ UNCHANGED <<admitted, copied, reading, readbacks, sent, snapshots, wire,
                   delivered, closing, released>>

Copy ==
    /\ copied < written
    /\ snapshots' = [snapshots EXCEPT ![Slot(copied + 1)] = written]
    /\ copied' = copied + 1
    /\ UNCHANGED <<admitted, written, reading, readbacks, sent, wire, delivered,
                   closing, released>>

BeginReadback ==
    /\ ~closing /\ reading = 0
    /\ readbacks < admitted /\ readbacks = sent
    /\ WaitForCopy => readbacks < copied
    /\ reading' = readbacks + 1
    /\ UNCHANGED <<admitted, written, copied, readbacks, sent, snapshots, wire,
                   delivered, closing, released>>

FinishReadback ==
    /\ reading # 0
    /\ wire' = snapshots[Slot(reading)]
    /\ readbacks' = reading /\ reading' = 0
    /\ UNCHANGED <<admitted, written, copied, sent, snapshots, delivered,
                   closing, released>>

Send ==
    /\ ~closing /\ sent < readbacks
    /\ delivered' = [delivered EXCEPT ![sent + 1] = wire]
    /\ sent' = sent + 1
    /\ UNCHANGED <<admitted, written, copied, reading, readbacks, snapshots, wire,
                   closing, released>>

Cancel ==
    /\ ~closing
    /\ closing' = TRUE
    /\ UNCHANGED <<admitted, written, copied, reading, readbacks, sent, snapshots,
                   wire, delivered, released>>

Release ==
    /\ closing /\ ~released
    /\ WaitToRelease => (copied = admitted /\ reading = 0)
    /\ released' = TRUE
    /\ UNCHANGED <<admitted, written, copied, reading, readbacks, sent, snapshots,
                   wire, delivered, closing>>

Next == Submit \/ Replay \/ Copy \/ BeginReadback \/ FinishReadback \/ Send
        \/ Cancel \/ Release
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

LiveCopiesMatchTickets ==
    \A t \in (readbacks + 1)..copied : snapshots[Slot(t)] = t

SentValuesMatch == \A t \in 1..sent : delivered[t] = t
ReleaseAfterAccess == released => (copied = admitted /\ reading = 0)
Completes == <>(sent = RequestCount \/ released)
====
