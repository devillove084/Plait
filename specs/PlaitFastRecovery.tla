---- MODULE PlaitFastRecovery ----
\* One instance at its initial ballot and one prepared recovery ballot.
\* A conflicting local observation can extend the initial ordering attributes.
\* Prepare saves the current vote before fencing later initial-ballot votes.
\* The model checks value selection. It abstracts validation of interference
\* between distinct instances and competition between recovery coordinators.
EXTENDS Naturals, FiniteSets

CONSTANTS PreserveMatchingVote

Replicas == 0..2
Proposer == 0
Initial == [seq |-> 1, deps |-> {}]
Extended == [seq |-> 2, deps |-> {"conflict"}]
Values == {Initial, Extended}
NoVote == [seq |-> 0, deps |-> {}]
Majorities == {q \in SUBSET Replicas : Cardinality(q) = 2}
FastQuorums == {q \in Majorities : Proposer \in q}

VARIABLES votes, promises, replies, originalAlive, decision, recoveryValue,
          recoveredVotes, recoveredDecision

vars == <<votes, promises, replies, originalAlive, decision, recoveryValue,
          recoveredVotes, recoveredDecision>>

Init ==
    /\ votes = [r \in Replicas |-> NoVote]
    /\ promises = {}
    /\ replies = [r \in Replicas |-> NoVote]
    /\ originalAlive = TRUE
    /\ decision = NoVote
    /\ recoveryValue = NoVote
    /\ recoveredVotes = {}
    /\ recoveredDecision = NoVote

InitialVote(r, value) ==
    /\ r \notin promises
    /\ votes[r] = NoVote
    /\ IF r = Proposer THEN originalAlive /\ value = Initial
       ELSE votes[Proposer] = Initial
    /\ votes' = [votes EXCEPT ![r] = value]
    /\ UNCHANGED <<promises, replies, originalAlive, decision, recoveryValue,
                   recoveredVotes, recoveredDecision>>

DecideFast ==
    /\ originalAlive
    /\ Proposer \notin promises
    /\ decision = NoVote
    /\ \E q \in FastQuorums : \A r \in q : votes[r] = Initial
    /\ decision' = Initial
    /\ UNCHANGED <<votes, promises, replies, originalAlive, recoveryValue,
                   recoveredVotes, recoveredDecision>>

LoseProposer ==
    /\ originalAlive
    /\ originalAlive' = FALSE
    /\ UNCHANGED <<votes, promises, replies, decision, recoveryValue,
                   recoveredVotes, recoveredDecision>>

Prepare(r) ==
    /\ r \notin promises
    /\ r # Proposer \/ originalAlive
    /\ promises' = promises \cup {r}
    /\ replies' = [replies EXCEPT ![r] = votes[r]]
    /\ UNCHANGED <<votes, originalAlive, decision, recoveryValue,
                   recoveredVotes, recoveredDecision>>

Select(q) ==
    LET reported == {replies[r] : r \in q} \ {NoVote}
    IN /\ q \subseteq promises
       /\ recoveryValue = NoVote
       /\ reported # {}
       /\ recoveryValue' =
           IF PreserveMatchingVote /\ Initial \in reported
           THEN Initial
           ELSE IF Extended \in reported THEN Extended ELSE Initial
       /\ UNCHANGED <<votes, promises, replies, originalAlive, decision,
                      recoveredVotes, recoveredDecision>>

AcceptRecovery(r) ==
    /\ recoveryValue \in Values
    /\ r \notin recoveredVotes
    /\ r # Proposer \/ originalAlive
    /\ recoveredVotes' = recoveredVotes \cup {r}
    /\ UNCHANGED <<votes, promises, replies, originalAlive, decision,
                   recoveryValue, recoveredDecision>>

DecideRecovery ==
    /\ recoveredDecision = NoVote
    /\ Cardinality(recoveredVotes) >= 2
    /\ recoveredDecision' = recoveryValue
    /\ UNCHANGED <<votes, promises, replies, originalAlive, decision,
                   recoveryValue, recoveredVotes>>

Next ==
    \/ \E r \in Replicas, value \in Values : InitialVote(r, value)
    \/ DecideFast
    \/ LoseProposer
    \/ \E r \in Replicas : Prepare(r)
    \/ \E q \in Majorities : Select(q)
    \/ \E r \in Replicas : AcceptRecovery(r)
    \/ DecideRecovery

Spec == Init /\ [][Next]_vars

PromisesPreserveVotes == \A r \in promises : replies[r] = votes[r]

SameDecision ==
    decision # NoVote /\ recoveredDecision # NoVote => decision = recoveredDecision

====
