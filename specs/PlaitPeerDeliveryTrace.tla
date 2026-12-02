---- MODULE PlaitPeerDeliveryTrace ----
EXTENDS Naturals, Sequences

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event]
       = <<"staged_calls", "uploaded", "cancelled", "group_end">>

UploadBeforeCancellation ==
    \/ step < 3
    \/ /\ ~Trace[2].failed
       /\ Trace[2].value = Trace[1].first
       /\ Trace[2].value # Trace[1].firstBefore
       /\ Trace[3].failed

CancellationFencesNextUpload ==
    \/ step < 4
    \/ /\ Trace[4].status = 5
       /\ Trace[4].first = Trace[2].value
       /\ Trace[4].second = Trace[1].secondBefore
       /\ Trace[4].second # Trace[1].second
====
