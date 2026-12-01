---- MODULE PlaitWalCheckpoint ----
EXTENDS Naturals

CONSTANTS LastRecord, LastEpoch, RequireFullTail, CancelOnHandoff

VARIABLES primary, previous, durable, candidate, building, prepared, switching

vars == <<primary, previous, durable, candidate, building, prepared, switching>>
Image == [epoch : 0..LastEpoch, last : 0..LastRecord]
Empty == [epoch |-> 0, last |-> 0]

Init == /\ primary = Empty
        /\ previous = Empty
        /\ durable = Empty
        /\ candidate = Empty
        /\ building = FALSE /\ prepared = FALSE /\ switching = FALSE

\* Each frame included in durable has already finished its file sync.
Append == /\ ~switching /\ durable.last < LastRecord
          /\ durable' = [durable EXCEPT !.last = @ + 1]
          /\ primary' = durable'
          /\ UNCHANGED <<previous, candidate, building, prepared, switching>>

Start == /\ ~building /\ ~switching
         /\ building' = TRUE /\ prepared' = FALSE
         /\ candidate' = primary
         /\ UNCHANGED <<primary, previous, durable, switching>>

FinishImage == /\ building /\ ~prepared
               /\ prepared' = TRUE
               /\ UNCHANGED <<primary, previous, durable, candidate, building, switching>>

\* A worker may write and sync any complete prefix of the appended tail.
CatchUp == /\ prepared /\ candidate.epoch = primary.epoch
           /\ \E end \in (candidate.last + 1)..primary.last :
                candidate' = [candidate EXCEPT !.last = end]
           /\ UNCHANGED <<primary, previous, durable, building, prepared, switching>>

Rename == /\ prepared /\ ~switching
          /\ RequireFullTail => candidate.last = durable.last
          /\ previous' = primary
          /\ primary' = candidate
          /\ switching' = TRUE /\ building' = FALSE /\ prepared' = FALSE
          /\ UNCHANGED <<durable, candidate>>

SyncDirectory == /\ switching
                 /\ switching' = FALSE
                 /\ previous' = primary
                 /\ UNCHANGED <<primary, durable, candidate, building, prepared>>

\* A mandatory, certified handoff is itself durably published before it
\* becomes visible. Cancellation detaches the old worker's staged inode.
Handoff == /\ ~switching /\ durable.epoch < LastEpoch
           /\ durable' = [durable EXCEPT !.epoch = @ + 1]
           /\ primary' = durable'
           /\ previous' = durable'
           /\ building' = IF CancelOnHandoff THEN FALSE ELSE building
           /\ prepared' = IF CancelOnHandoff THEN FALSE ELSE prepared
           /\ UNCHANGED <<candidate, switching>>

\* Before the directory sync, a restart can find either published name.
\* An unpublished background file is never a replay source.
Crash == /\ primary' \in IF switching THEN {primary, previous} ELSE {primary}
         /\ previous' = primary'
         /\ candidate' = Empty
         /\ building' = FALSE /\ prepared' = FALSE /\ switching' = FALSE
         /\ UNCHANGED durable

Next == Append \/ Start \/ FinishImage \/ CatchUp \/ Rename \/ SyncDirectory \/ Handoff \/ Crash
Spec == Init /\ [][Next]_vars

TypeOK == /\ primary \in Image /\ previous \in Image
          /\ durable \in Image /\ candidate \in Image
          /\ building \in BOOLEAN /\ prepared \in BOOLEAN /\ switching \in BOOLEAN
          /\ prepared => building

PreservesDurableState == /\ primary = durable
                         /\ switching => previous = durable

====
