---- MODULE PlaitPlannedLayoutReuse ----
EXTENDS Naturals, FiniteSets

CONSTANTS CheckDrain, VerifyExit, MatchGrant, GateActivation

Devices == 1..4
Epochs == 1..3
OldEpochs == 1..2
Successors == 2..3
Layout == [e \in Epochs |-> IF e = 2 THEN <<1, 4>> ELSE <<2, 2>>]

VARIABLES phase, gate, stream, paused, exited, returned, owner, ready, warmed

vars == <<phase, gate, stream, paused, exited, returned, owner, ready, warmed>>

Init ==
    /\ phase = [e \in Epochs |-> IF e = 1 THEN "Active" ELSE "Absent"]
    /\ gate = [e \in Epochs |-> e = 1]
    /\ stream = [e \in Epochs |-> "Absent"]
    /\ paused = {}
    /\ exited = {}
    /\ returned = [e \in Epochs |-> {}]
    /\ owner = [d \in Devices |-> 1]
    /\ ready = [e \in Epochs |-> IF e = 1 THEN Devices ELSE {}]
    /\ warmed = {1}

Admit(e) ==
    /\ gate[e] /\ phase[e] \in {"Active", "Draining"} /\ stream[e] = "Absent"
    /\ stream' = [stream EXCEPT ![e] = "Running"]
    /\ UNCHANGED <<phase, gate, paused, exited, returned, owner, ready, warmed>>

Finish(e) ==
    /\ stream[e] = "Running" /\ phase[e] \in {"Active", "Draining"}
    /\ stream' = [stream EXCEPT ![e] = "Completed"]
    /\ UNCHANGED <<phase, gate, paused, exited, returned, owner, ready, warmed>>

\* The ordered drain and the local API admission fence are separate steps.
BeginDrain(e) ==
    /\ phase[e] = "Active"
    /\ phase' = [phase EXCEPT ![e] = "Draining"]
    /\ UNCHANGED <<gate, stream, paused, exited, returned, owner, ready, warmed>>

Close(e) ==
    /\ phase[e] = "Draining" /\ gate[e]
    /\ gate' = [gate EXCEPT ![e] = FALSE]
    /\ UNCHANGED <<phase, stream, paused, exited, returned, owner, ready, warmed>>

Pause(e) ==
    /\ phase[e] = "Draining" /\ ~gate[e] /\ stream[e] # "Running"
    /\ e \notin paused /\ paused' = paused \cup {e}
    /\ UNCHANGED <<phase, gate, stream, exited, returned, owner, ready, warmed>>

Revoke(e) ==
    /\ phase[e] = "Draining"
    /\ CheckDrain => e \in paused
    /\ phase' = [phase EXCEPT ![e] = "Revoked"]
    /\ UNCHANGED <<gate, stream, paused, exited, returned, owner, ready, warmed>>

VerifyProcessExit(e) ==
    /\ phase[e] = "Revoked" /\ e \notin exited
    /\ exited' = exited \cup {e}
    /\ UNCHANGED <<phase, gate, stream, paused, returned, owner, ready, warmed>>

\* Return requests may be delayed or repeated after the next layout starts.
Return(e, d) ==
    /\ phase[e] \in {"Revoked", "Retired"} /\ owner[d] # 0
    /\ VerifyExit => e \in exited
    /\ MatchGrant => owner[d] = e
    /\ owner' = [owner EXCEPT ![d] = 0]
    /\ returned' = [returned EXCEPT ![e] = @ \cup {d}]
    /\ phase' = [phase EXCEPT ![e] = IF returned'[e] = Devices THEN "Retired" ELSE @]
    /\ UNCHANGED <<gate, stream, paused, exited, ready, warmed>>

Prepare(e) ==
    /\ phase[e - 1] = "Retired" /\ phase[e] = "Absent"
    /\ \A d \in Devices : owner[d] = 0
    /\ phase' = [phase EXCEPT ![e] = "Preparing"]
    /\ owner' = [d \in Devices |-> e]
    /\ UNCHANGED <<gate, stream, paused, exited, returned, ready, warmed>>

Ready(e, d) ==
    /\ phase[e] = "Preparing" /\ owner[d] = e /\ d \notin ready[e]
    /\ ready' = [ready EXCEPT ![e] = @ \cup {d}]
    /\ UNCHANGED <<phase, gate, stream, paused, exited, returned, owner, warmed>>

Warm(e) ==
    /\ phase[e] = "Preparing" /\ ready[e] = Devices /\ e \notin warmed
    /\ warmed' = warmed \cup {e}
    /\ UNCHANGED <<phase, gate, stream, paused, exited, returned, owner, ready>>

Activate(e) ==
    /\ phase[e] = "Preparing"
    /\ GateActivation => (ready[e] = Devices /\ e \in warmed)
    /\ phase' = [phase EXCEPT ![e] = "Active"]
    /\ gate' = [gate EXCEPT ![e] = TRUE]
    /\ UNCHANGED <<stream, paused, exited, returned, owner, ready, warmed>>

Next ==
    \/ \E e \in Epochs : Admit(e) \/ Finish(e)
    \/ \E e \in OldEpochs : BeginDrain(e) \/ Close(e) \/ Pause(e)
                           \/ Revoke(e) \/ VerifyProcessExit(e)
    \/ \E e \in OldEpochs, d \in Devices : Return(e, d)
    \/ \E e \in Successors : Prepare(e) \/ Warm(e) \/ Activate(e)
    \/ \E e \in Successors, d \in Devices : Ready(e, d)

Fairness ==
    /\ \A e \in Epochs : WF_vars(Finish(e))
    /\ \A e \in OldEpochs : WF_vars(BeginDrain(e)) /\ WF_vars(Close(e))
                            /\ WF_vars(Pause(e)) /\ WF_vars(Revoke(e))
                            /\ WF_vars(VerifyProcessExit(e))
    /\ \A e \in OldEpochs, d \in Devices : WF_vars(Return(e, d))
    /\ \A e \in Successors : WF_vars(Prepare(e)) /\ WF_vars(Warm(e))
                             /\ WF_vars(Activate(e))
    /\ \A e \in Successors, d \in Devices : WF_vars(Ready(e, d))

Spec == Init /\ [][Next]_vars /\ Fairness

DrainedBeforeRevoke ==
    \A e \in OldEpochs : phase[e] \in {"Revoked", "Retired"} =>
        (e \in paused /\ ~gate[e] /\ stream[e] # "Running")

ReleasedAfterExit ==
    \A e \in OldEpochs : returned[e] # {} => e \in exited

LiveLayoutOwnsDevices ==
    \A e \in Epochs : phase[e] \in {"Preparing", "Active", "Draining"} =>
        /\ (\A d \in Devices : owner[d] = e)
        /\ Layout[e][1] * Layout[e][2] = Cardinality(Devices)

SuccessorReadyAtActivation ==
    \A e \in Successors : phase[e] \in {"Active", "Draining", "Revoked", "Retired"} =>
        (ready[e] = Devices /\ e \in warmed /\ phase[e - 1] = "Retired")

RoundTripCompletes == <>(phase[3] = "Active")
====
