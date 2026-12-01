---- MODULE PlaitHandoffSuccessor ----
EXTENDS Naturals, FiniteSets

\* One already chosen old cut. Each completed history stands for its
\* canonical replay digest. A retired volatile identity cannot vote again.
CONSTANTS Old, Removed, Cut, Instances, Freeze, MatchHistory

ASSUME /\ Removed \in Old
       /\ Cardinality(Old) >= 2
       /\ Cut \subseteq Instances
       /\ Freeze \in BOOLEAN
       /\ MatchHistory \in BOOLEAN

Voters == Old \ {Removed}
Quorums == {q \in SUBSET Voters : Cardinality(q) >= Cardinality(Voters) \div 2 + 1}

VARIABLES histories, receipts, certificates, retired
vars == <<histories, receipts, certificates, retired>>

Init ==
    /\ histories = [v \in Voters |-> {}]
    /\ receipts = [v \in Voters |-> [issued |-> FALSE, image |-> {}]]
    /\ certificates = {}
    /\ retired = {}

Learn(v, instance) ==
    /\ v \notin retired
    /\ instance \notin histories[v]
    /\ (~Freeze \/ ~receipts[v].issued)
    /\ histories' = [histories EXCEPT ![v] = @ \cup {instance}]
    /\ UNCHANGED <<receipts, certificates, retired>>

Acknowledge(v) ==
    /\ v \notin retired
    /\ ~receipts[v].issued
    /\ Cut \subseteq histories[v]
    /\ receipts' = [receipts EXCEPT ![v] = [issued |-> TRUE, image |-> histories[v]]]
    /\ UNCHANGED <<histories, certificates, retired>>

Certify(q, image) ==
    /\ \A v \in q : receipts[v].issued
    /\ \E v \in q : receipts[v].image = image
    /\ (~MatchHistory \/ \A v \in q : receipts[v].image = image)
    /\ [signers |-> q, image |-> image] \notin certificates
    /\ certificates' = certificates \cup {[signers |-> q, image |-> image]}
    /\ UNCHANGED <<histories, receipts, retired>>

Retire(v) ==
    /\ v \notin retired
    /\ retired' = retired \cup {v}
    /\ UNCHANGED <<histories, receipts, certificates>>

Next ==
    \/ \E v \in Voters : Acknowledge(v) \/ Retire(v)
    \/ \E v \in Voters, i \in Instances : Learn(v, i)
    \/ \E q \in Quorums, image \in SUBSET Instances : Certify(q, image)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ histories \in [Voters -> SUBSET Instances]
    /\ receipts \in [Voters -> [issued : BOOLEAN, image : SUBSET Instances]]
    /\ certificates \subseteq [signers : Quorums, image : SUBSET Instances]
    /\ retired \subseteq Voters

FrozenReceipts ==
    \A v \in Voters : receipts[v].issued =>
        /\ receipts[v].image = histories[v]
        /\ Cut \subseteq receipts[v].image

MatchingQuorum ==
    \A c \in certificates :
        /\ c.signers \in Quorums
        /\ \A v \in c.signers : receipts[v].issued /\ receipts[v].image = c.image

OneSuccessorImage ==
    Cardinality({c.image : c \in certificates}) <= 1
====
