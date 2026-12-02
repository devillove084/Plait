---- MODULE PlaitGraphSendSnapshot ----
EXTENDS Naturals

CONSTANTS RequestCount, SlotCount, StreamOrdered, WaitForCopy, HoldThroughReadback

ASSUME /\ RequestCount \in Nat
       /\ SlotCount \in 1..RequestCount

Requests == 1..RequestCount
Slots == 0..(SlotCount - 1)
Slot(t) == (t - 1) % SlotCount

VARIABLES admitted, written, copied, readbacks, sent, snapshots, wire, delivered
vars == <<admitted, written, copied, readbacks, sent, snapshots, wire, delivered>>

Init ==
    /\ admitted = 0 /\ written = 0 /\ copied = 0
    /\ readbacks = 0 /\ sent = 0 /\ wire = 0
    /\ snapshots = [s \in Slots |-> 0]
    /\ delivered = [t \in Requests |-> 0]

Submit ==
    /\ admitted < RequestCount
    /\ admitted - (IF HoldThroughReadback THEN readbacks ELSE copied) < SlotCount
    /\ admitted' = admitted + 1
    /\ UNCHANGED <<written, copied, readbacks, sent, snapshots, wire, delivered>>

Replay ==
    /\ written < admitted
    /\ StreamOrdered => written = copied
    /\ written' = written + 1
    /\ UNCHANGED <<admitted, copied, readbacks, sent, snapshots, wire, delivered>>

Copy ==
    /\ copied < written
    /\ snapshots' = [snapshots EXCEPT ![Slot(copied + 1)] = written]
    /\ copied' = copied + 1
    /\ UNCHANGED <<admitted, written, readbacks, sent, wire, delivered>>

Readback ==
    /\ readbacks < admitted /\ readbacks = sent
    /\ WaitForCopy => readbacks < copied
    /\ wire' = snapshots[Slot(readbacks + 1)]
    /\ readbacks' = readbacks + 1
    /\ UNCHANGED <<admitted, written, copied, sent, snapshots, delivered>>

Send ==
    /\ sent < readbacks
    /\ delivered' = [delivered EXCEPT ![sent + 1] = wire]
    /\ sent' = sent + 1
    /\ UNCHANGED <<admitted, written, copied, readbacks, snapshots, wire>>

Next == Submit \/ Replay \/ Copy \/ Readback \/ Send
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

LiveCopiesMatchTickets ==
    \A t \in (readbacks + 1)..copied : snapshots[Slot(t)] = t

SentValuesMatch == \A t \in 1..sent : delivered[t] = t
Completes == <>(sent = RequestCount)
====
