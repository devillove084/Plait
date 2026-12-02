---- MODULE PlaitPeerMetadataTrace ----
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
        = <<"queued", "metadata", "tensor", "revoked">>

BoundedAdmission ==
    \/ step < 1
    \/ /\ Trace[1].metadataBytes = 65536
       /\ Trace[1].oversizeRejected

MetadataThenTensor ==
    /\ (step >= 2 => /\ Trace[2].bytes = Trace[1].metadataBytes
                     /\ Trace[2].firstByte = 7)
    /\ (step >= 3 => /\ Trace[3].bytes = Trace[1].tensorBytes
                     /\ Trace[3].firstByte = 1)

FallbackAndRevocation ==
    \/ step < 4
    \/ /\ Trace[4].fallbackBytes = 0
       /\ Trace[4].readRejected
====
