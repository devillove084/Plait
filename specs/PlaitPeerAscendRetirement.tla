---- MODULE PlaitPeerAscendRetirement ----
EXTENDS FiniteSets

CONSTANTS Members, RequireDrain, RequirePeerAck
VARIABLES reading, closing, sent, observed, released, disconnected

vars == <<reading, closing, sent, observed, released, disconnected>>

Init ==
    /\ reading = Members
    /\ closing = {}
    /\ sent = {}
    /\ observed = [p \in Members |-> {}]
    /\ released = {}
    /\ disconnected = FALSE

\* Study the last replicated reduction after it has acquired both banks.
\* The host can enter destruction while its own output event is pending.
BeginClose(p) ==
    /\ p \notin closing
    /\ closing' = closing \cup {p}
    /\ UNCHANGED <<reading, sent, observed, released, disconnected>>

FinishRead(p) ==
    /\ p \in reading
    /\ reading' = reading \ {p}
    /\ UNCHANGED <<closing, sent, observed, released, disconnected>>

SendRetirement(p) ==
    /\ ~disconnected
    /\ p \in closing \ sent
    /\ RequireDrain => p \notin reading
    /\ sent' = sent \cup {p}
    /\ UNCHANGED <<reading, closing, observed, released, disconnected>>

ReceiveRetirement(p, q) ==
    /\ p \in sent
    /\ q \in sent \ ({p} \cup observed[p])
    /\ observed' = [observed EXCEPT ![p] = @ \cup {q}]
    /\ UNCHANGED <<reading, closing, sent, released, disconnected>>

Release(p) ==
    /\ p \in sent \ released
    /\ RequirePeerAck => observed[p] = Members \ {p}
    /\ released' = released \cup {p}
    /\ UNCHANGED <<reading, closing, sent, observed, disconnected>>

Disconnect ==
    /\ ~disconnected
    /\ disconnected' = TRUE
    /\ UNCHANGED <<reading, closing, sent, observed, released>>

Next ==
    \/ \E p \in Members : BeginClose(p) \/ FinishRead(p) \/ SendRetirement(p) \/ Release(p)
                       \/ (\E q \in Members : ReceiveRetirement(p, q))
    \/ Disconnect

Spec == Init /\ [][Next]_vars

NoReleaseWhileDeviceReads == reading = {} \/ released = {}

====
