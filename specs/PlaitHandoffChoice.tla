---- MODULE PlaitHandoffChoice ----
EXTENDS Naturals, FiniteSets

\* Each plan identifies a successor and a candidate cut backed by an old
\* majority. A ballot has one owner and carries one immutable proposal.
CONSTANTS Voters, Plans, None, Rounds, Restartable, KeepHighest

ASSUME /\ Rounds \subseteq Nat \ {0}
       /\ None \notin Plans
       /\ Restartable \subseteq Voters
       /\ KeepHighest \in BOOLEAN

VARIABLES sealed, retired, promised, last, heard, reports, proposed, votes

vars == <<sealed, retired, promised, last, heard, reports, proposed, votes>>
majority == Cardinality(Voters) \div 2 + 1
empty == [round |-> 0, plan |-> None]
Accepted == [round : Rounds \cup {0}, plan : Plans \cup {None}]

Init ==
    /\ sealed = {} /\ retired = {}
    /\ promised = [v \in Voters |-> 0]
    /\ last = [v \in Voters |-> empty]
    /\ heard = [r \in Rounds |-> {}]
    /\ reports = [r \in Rounds |-> [v \in Voters |-> empty]]
    /\ proposed = [r \in Rounds |-> None]
    /\ votes = [r \in Rounds |-> {}]

Seal(v) ==
    /\ v \in Voters \ (sealed \cup retired)
    /\ sealed' = sealed \cup {v}
    /\ UNCHANGED <<retired, promised, last, heard, reports, proposed, votes>>

Retire(v) ==
    /\ v \in Restartable \ retired
    /\ retired' = retired \cup {v}
    /\ UNCHANGED <<sealed, promised, last, heard, reports, proposed, votes>>

Prepare(v, r) ==
    /\ v \in sealed \ (retired \cup heard[r])
    /\ promised[v] <= r
    /\ promised' = [promised EXCEPT ![v] = r]
    /\ heard' = [heard EXCEPT ![r] = @ \cup {v}]
    /\ reports' = [reports EXCEPT ![r][v] = last[v]]
    /\ UNCHANGED <<sealed, retired, last, proposed, votes>>

HighestReported(r, quorum) ==
    CHOOSE n \in {reports[r][v].round : v \in quorum} :
        \A v \in quorum : reports[r][v].round <= n

Choose(r, quorum, candidate) ==
    /\ proposed[r] = None
    /\ quorum \subseteq heard[r]
    /\ Cardinality(quorum) >= majority
    /\ LET highest == HighestReported(r, quorum) IN
           \/ ~KeepHighest
           \/ highest = 0
           \/ \E v \in quorum :
                  /\ reports[r][v].round = highest
                  /\ reports[r][v].plan = candidate
    /\ proposed' = [proposed EXCEPT ![r] = candidate]
    /\ UNCHANGED <<sealed, retired, promised, last, heard, reports, votes>>

Accept(v, r) ==
    /\ v \in sealed \ (retired \cup votes[r])
    /\ proposed[r] \in Plans
    /\ promised[v] <= r
    /\ promised' = [promised EXCEPT ![v] = r]
    /\ last' = [last EXCEPT ![v] = [round |-> r, plan |-> proposed[r]]]
    /\ votes' = [votes EXCEPT ![r] = @ \cup {v}]
    /\ UNCHANGED <<sealed, retired, heard, reports, proposed>>

Next ==
    \/ \E v \in Voters : Seal(v) \/ Retire(v)
    \/ \E r \in Rounds, v \in Voters : Prepare(v, r) \/ Accept(v, r)
    \/ \E r \in Rounds, quorum \in SUBSET Voters, plan \in Plans :
           Choose(r, quorum, plan)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ sealed \subseteq Voters /\ retired \subseteq Restartable
    /\ promised \in [Voters -> Rounds \cup {0}]
    /\ last \in [Voters -> Accepted]
    /\ heard \in [Rounds -> SUBSET Voters]
    /\ reports \in [Rounds -> [Voters -> Accepted]]
    /\ proposed \in [Rounds -> Plans \cup {None}]
    /\ votes \in [Rounds -> SUBSET Voters]
    /\ \A v \in Voters : last[v].round <= promised[v]

ChosenPlans == {proposed[r] : r \in {b \in Rounds : Cardinality(votes[b]) >= majority}}
OneChosenPlan == Cardinality(ChosenPlans) <= 1
====
