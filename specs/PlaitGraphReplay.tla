---- MODULE PlaitGraphReplay ----
EXTENDS Naturals

CONSTANTS EdgeCount, ReplayCount, BufferCount,
          MatchReplay, WaitForVisibility, DrainBeforeReuse

ASSUME /\ EdgeCount \in Nat /\ EdgeCount >= 2
       /\ ReplayCount \in Nat /\ ReplayCount >= 2
       /\ BufferCount \in 1..ReplayCount

Epochs == 1..2
Replays == 1..ReplayCount
Edges == 1..EdgeCount
Buffers == 0..(BufferCount - 1)
Ticket(e, r, n) == [epoch |-> e, replay |-> r, edge |-> n]
Tickets == {Ticket(e, r, n) : e \in Epochs, r \in Replays, n \in Edges}
Buffer(t) == (t.replay - 1) % BufferCount
Empty == Ticket(0, 0, 0)

VARIABLES epoch, closing, admitted, posted, visible, cancelled, ready,
          contents, reader, consumed, earlyRead, oldWrite

vars == <<epoch, closing, admitted, posted, visible, cancelled, ready,
          contents, reader, consumed, earlyRead, oldWrite>>

Init ==
    /\ epoch = 1 /\ closing = FALSE
    /\ admitted = [e \in Epochs |-> {}]
    /\ posted = {} /\ visible = {} /\ cancelled = {} /\ ready = {}
    /\ contents = [n \in Edges |-> [b \in Buffers |-> Empty]]
    /\ reader = [t \in Tickets |-> Empty]
    /\ consumed = {}
    /\ earlyRead = FALSE /\ oldWrite = FALSE

PendingWrites == posted \ (visible \cup cancelled)
PendingReads == {t \in Tickets :
    reader[t] # Empty /\ t \notin (consumed \cup cancelled)}
SameBuffer(t, u) == t.edge = u.edge /\ Buffer(t) = Buffer(u)
ValueAt(t) == contents[t.edge][Buffer(t)]

Admit(r) ==
    /\ ~closing /\ r \notin admitted[epoch]
    /\ r = 1 \/ r - 1 \in admitted[epoch]
    /\ admitted' = [admitted EXCEPT ![epoch] = @ \cup {r}]
    /\ UNCHANGED <<epoch, closing, posted, visible, cancelled, ready,
                   contents, reader, consumed, earlyRead, oldWrite>>

\* Each edge crosses a native graph boundary. The middle backend can post
\* its next edge only after its local consumer has finished the previous one.
Post(t) ==
    /\ t.epoch = epoch /\ ~closing /\ t.replay \in admitted[epoch]
    /\ t \notin posted
    /\ t.edge = 1 \/ Ticket(epoch, t.replay, t.edge - 1) \in consumed
    /\ t.replay = 1 \/ Ticket(epoch, t.replay - 1, t.edge) \in posted
    /\ \A u \in posted :
           (u.epoch = epoch /\ SameBuffer(t, u)) => u \in consumed
    /\ posted' = posted \cup {t}
    /\ UNCHANGED <<epoch, closing, admitted, visible, cancelled, ready,
                   contents, reader, consumed, earlyRead, oldWrite>>

\* Notification and destination visibility are independent. A duplicated
\* notification is a stutter. Late copies remain possible until verified stop.
Notify(t) ==
    /\ t \in posted /\ t \notin ready
    /\ ready' = ready \cup {t}
    /\ UNCHANGED <<epoch, closing, admitted, posted, visible, cancelled,
                   contents, reader, consumed, earlyRead, oldWrite>>

MakeVisible(t) ==
    /\ t \in PendingWrites
    /\ contents' = [contents EXCEPT ![t.edge][Buffer(t)] = t]
    /\ visible' = visible \cup {t}
    /\ oldWrite' = (oldWrite \/ t.epoch # epoch)
    /\ UNCHANGED <<epoch, closing, admitted, posted, cancelled, ready,
                   reader, consumed, earlyRead>>

StartRead(t, signal) ==
    /\ t.epoch = epoch /\ ~closing /\ t.replay \in admitted[epoch]
    /\ reader[t] = Empty
    /\ signal \in ready /\ SameBuffer(t, signal)
    /\ MatchReplay => signal = t
    /\ WaitForVisibility => ValueAt(t) = signal
    /\ reader' = [reader EXCEPT ![t] = signal]
    /\ earlyRead' = (earlyRead \/ ValueAt(t) # signal)
    /\ UNCHANGED <<epoch, closing, admitted, posted, visible, cancelled,
                   ready, contents, consumed, oldWrite>>

FinishRead(t) ==
    /\ t \in PendingReads
    /\ consumed' = consumed \cup {t}
    /\ UNCHANGED <<epoch, closing, admitted, posted, visible, cancelled,
                   ready, contents, reader, earlyRead, oldWrite>>

Close ==
    /\ epoch = 1 /\ ~closing /\ closing' = TRUE
    /\ UNCHANGED <<epoch, admitted, posted, visible, cancelled, ready,
                   contents, reader, consumed, earlyRead, oldWrite>>

\* The backend has confirmed that the DMA or native consumer has stopped.
VerifyAccessStopped(t) ==
    /\ t \in PendingWrites \cup PendingReads /\ closing /\ t.epoch = epoch
    /\ cancelled' = cancelled \cup {t}
    /\ UNCHANGED <<epoch, closing, admitted, posted, visible, ready,
                   contents, reader, consumed, earlyRead, oldWrite>>

Reuse ==
    /\ closing /\ epoch = 1
    /\ DrainBeforeReuse => PendingWrites \cup PendingReads = {}
    /\ epoch' = 2 /\ closing' = FALSE
    /\ contents' = [n \in Edges |-> [b \in Buffers |-> Empty]]
    /\ UNCHANGED <<admitted, posted, visible, cancelled, ready,
                   reader, consumed, earlyRead, oldWrite>>

Next ==
    \/ \E r \in Replays : Admit(r)
    \/ \E t \in Tickets :
           Post(t) \/ Notify(t) \/ MakeVisible(t) \/ FinishRead(t)
           \/ VerifyAccessStopped(t)
           \/ (\E signal \in Tickets : StartRead(t, signal))
    \/ Close \/ Reuse

Spec == Init /\ [][Next]_vars

MatchingTicket == \A t \in Tickets : reader[t] \in {Empty, t}
ReadAfterVisibility == ~earlyRead
LiveReadsKeepTheirBuffer == \A t \in PendingReads : ValueAt(t) = t
NoWriteAfterReuse == ~oldWrite
NoAccessAfterReuse == \A t \in PendingReads \cup PendingWrites : t.epoch = epoch

\* A negative invariant used to find a witness for pipelining. Replay 2
\* can transfer edge 1 while replay 1 still has an active read on edge 2.
NoPipeline ==
    \A e \in Epochs :
        ~(Ticket(e, 2, 1) \in PendingWrites /\ Ticket(e, 1, 2) \in PendingReads)

ProgressSpec ==
    /\ Spec
    /\ \A t \in Tickets :
        /\ WF_vars(Post(t))
        /\ WF_vars(Notify(t))
        /\ WF_vars(MakeVisible(t))
        /\ WF_vars(StartRead(t, t))
        /\ WF_vars(FinishRead(t))

HealthyReplayProgress ==
    \A e \in Epochs, r \in Replays :
        (epoch = e /\ ~closing /\ r \in admitted[e])
          ~> (Ticket(e, r, EdgeCount) \in consumed \/ closing \/ epoch # e)
====
