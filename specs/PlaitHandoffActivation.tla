---- MODULE PlaitHandoffActivation ----
EXTENDS Naturals, FiniteSets

\* The old cut has been selected and frozen on the certified successor
\* quorum. The certificate is delivered separately to each survivor.
CONSTANTS Voters, Certified, CheckDecisionEpoch

ASSUME /\ Certified \subseteq Voters
       /\ Cardinality(Certified) > Cardinality(Voters) \div 2
       /\ CheckDecisionEpoch \in BOOLEAN

VARIABLES active, acks, decided, applied, buffered
vars == <<active, acks, decided, applied, buffered>>

Init ==
    /\ active = {}
    /\ acks = {}
    /\ decided = FALSE
    /\ applied = {}
    /\ buffered = {}

Activate(v) ==
    /\ v \in Certified \ active
    /\ active' = active \cup {v}
    /\ applied' = IF v \in buffered THEN applied \cup {<<v, 1>>} ELSE applied
    /\ buffered' = buffered \ {v}
    /\ UNCHANGED <<acks, decided>>

Vote(v) ==
    /\ v \in active \ acks
    /\ acks' = acks \cup {v}
    /\ UNCHANGED <<active, decided, applied, buffered>>

Decide ==
    /\ ~decided
    /\ Cardinality(acks) > Cardinality(Voters) \div 2
    /\ decided' = TRUE
    /\ UNCHANGED <<active, acks, applied, buffered>>

\* An earlier announcement can arrive even after the new quorum decides.
\* Receiving a new announcement on a still-frozen voter also cannot apply it.
Deliver(v, epoch) ==
    /\ v \in Certified
    /\ <<v, epoch>> \notin applied
    /\ epoch = 0 \/ decided
    /\ (~CheckDecisionEpoch \/ (v \in active /\ epoch = 1))
    /\ applied' = applied \cup {<<v, epoch>>}
    /\ UNCHANGED <<active, acks, decided, buffered>>

Buffer(v) ==
    /\ decided
    /\ v \in Certified \ (active \cup buffered)
    /\ buffered' = buffered \cup {v}
    /\ UNCHANGED <<active, acks, decided, applied>>

Next ==
    \/ \E v \in Voters : Activate(v) \/ Vote(v) \/ Buffer(v)
    \/ Decide
    \/ \E v \in Voters, epoch \in 0..1 : Deliver(v, epoch)

Spec == Init /\ [][Next]_vars

OnlyReadyVote == acks \subseteq active /\ active \subseteq Certified
NewRequiresQuorum == decided => Cardinality(acks) > Cardinality(Voters) \div 2
OnlyActiveApply ==
    /\ buffered \subseteq Certified \ active
    /\ (buffered # {} => decided)
    /\ \A delivery \in applied :
        /\ delivery[1] \in active
        /\ delivery[2] = 1
        /\ decided
====
