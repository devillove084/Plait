---- MODULE PlaitDirectTcpStripes ----
EXTENDS Naturals

CONSTANTS StripeCount, RequireEveryRange

VARIABLES received, delivered, failed, partial
vars == <<received, delivered, failed, partial>>

\* A large message, a small one, and another large message share the
\* direct FIFO. The primary lane carries three headers and three ranges.
\* Extra lanes carry the ranges of the first and last message.
Lanes == 0..(StripeCount - 1)
Messages == 1..3
WireLength(lane) == IF lane = 0 THEN 6 ELSE 2
NeededThrough(message, lane) ==
    IF lane = 0 THEN 2 * message
    ELSE IF message = 3 THEN 2 ELSE 1

Init ==
    /\ received = [lane \in Lanes |-> 0]
    /\ delivered = 0
    /\ failed = FALSE
    /\ partial = FALSE

Arrive(lane) ==
    /\ ~failed
    /\ received[lane] < WireLength(lane)
    /\ received' = [received EXCEPT ![lane] = @ + 1]
    /\ UNCHANGED <<delivered, failed, partial>>

Ready(message) ==
    \A lane \in Lanes : received[lane] >= NeededThrough(message, lane)

Publish ==
    /\ ~failed
    /\ delivered + 1 \in Messages
    /\ LET message == delivered + 1 IN
        /\ \A lane \in (IF RequireEveryRange THEN Lanes ELSE {0}) :
            received[lane] >= NeededThrough(message, lane)
        /\ delivered' = message
        /\ partial' = (partial \/ ~Ready(message))
    /\ UNCHANGED <<received, failed>>

CloseLane ==
    /\ ~failed
    /\ failed' = TRUE
    /\ UNCHANGED <<received, delivered, partial>>

Next ==
    \/ \E lane \in Lanes : Arrive(lane)
    \/ Publish
    \/ CloseLane

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ received \in [Lanes -> 0..6]
    /\ \A lane \in Lanes : received[lane] <= WireLength(lane)
    /\ delivered \in 0..3
    /\ failed \in BOOLEAN
    /\ partial \in BOOLEAN

WholeFrameDelivery == ~partial

====
