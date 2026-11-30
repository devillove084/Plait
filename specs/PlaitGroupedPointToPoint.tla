---- MODULE PlaitGroupedPointToPoint ----
EXTENDS Naturals

CONSTANTS SlotCount, ReverseSlot
VARIABLES sent, published
vars == <<sent, published>>

Slots == 1..SlotCount

\* Matched counts may differ in the two directions. Every remote pair has
\* at least one message and every slot has one local copy.
Count(from, to) ==
    IF from = to THEN 1
    ELSE IF from < to THEN 1 + ((from + to) % 2)
    ELSE (from + to) % 3

Init ==
    /\ sent = [from \in Slots |-> [to \in Slots |-> 0]]
    /\ published = {}

Pending(slot, peer) ==
    \/ sent[slot][peer] < Count(slot, peer)
    \/ sent[peer][slot] < Count(peer, slot)

FirstPeer(slot, peer) ==
    /\ Pending(slot, peer)
    /\ \A other \in Slots :
        Pending(slot, other)
        => IF slot = ReverseSlot THEN peer >= other ELSE peer <= other

SendFirst(lower, upper) ==
    /\ sent[lower][upper] < Count(lower, upper)
    /\ \/ sent[upper][lower] = Count(upper, lower)
       \/ sent[lower][upper] <= sent[upper][lower]

CopySelf(slot) ==
    /\ FirstPeer(slot, slot)
    /\ sent' = [sent EXCEPT ![slot][slot] = @ + 1]
    /\ UNCHANGED published

Exchange(lower, upper) ==
    /\ lower < upper
    /\ FirstPeer(lower, upper) /\ FirstPeer(upper, lower)
    /\ sent' = IF SendFirst(lower, upper)
               THEN [sent EXCEPT ![lower][upper] = @ + 1]
               ELSE [sent EXCEPT ![upper][lower] = @ + 1]
    /\ UNCHANGED published

LocalComplete(slot) == \A peer \in Slots : ~Pending(slot, peer)

Publish(slot) ==
    /\ slot \notin published /\ LocalComplete(slot)
    /\ published' = published \cup {slot}
    /\ UNCHANGED sent

Next ==
    \/ \E slot \in Slots : CopySelf(slot) \/ Publish(slot)
    \/ \E lower, upper \in Slots : Exchange(lower, upper)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

TypeOK ==
    /\ published \subseteq Slots
    /\ \A from, to \in Slots : sent[from][to] \in 0..Count(from, to)

NoEarlyPublish == \A slot \in published : LocalComplete(slot)
Done == published = Slots
NoStall == Done \/ ENABLED Next
BatchCompletes == <>Done
====
