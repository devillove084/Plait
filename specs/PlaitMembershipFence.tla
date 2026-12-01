---- MODULE PlaitMembershipFence ----
EXTENDS Naturals, FiniteSets

\* A finite handoff model for one committed successor configuration. Each
\* entry represents an old-epoch instance. The cut identifies the instances
\* that must be closed under their old quorum before importing the checkpoint.
\* Selecting a command and recovering its dependency graph are separate steps.

CONSTANTS Old, New, Unavailable, Entries, SealThreshold, PersistFence,
          Restartable, RetireOnRestart

ASSUME /\ Cardinality(Old) >= 3 /\ Cardinality(New) >= 3
       /\ Unavailable \subseteq Old
       /\ Restartable \subseteq Old \ Unavailable
       /\ SealThreshold \in 1..Cardinality(Old)
       /\ PersistFence \in BOOLEAN /\ RetireOnRestart \in BOOLEAN
       /\ ~(PersistFence /\ RetireOnRestart)

VARIABLES accepted, learnedOld, frozen, durable, retired, report, signers, cut, installed, active

vars == <<accepted, learnedOld, frozen, durable, retired, report, signers, cut, installed, active>>
Majority(set) == Cardinality(set) \div 2 + 1
LiveOld == Old \ Unavailable
CanVoteOld == LiveOld \ (frozen \cup retired)

Init ==
    /\ accepted = [v \in Old |-> {}]
    /\ learnedOld = {}
    /\ frozen = {} /\ durable = {} /\ retired = {}
    /\ report = [v \in Old |-> {}]
    /\ signers = {} /\ cut = {}
    /\ installed = {} /\ active = FALSE

OldAccept(v, entry) ==
    /\ v \in CanVoteOld
    /\ entry \notin accepted[v]
    /\ accepted' = [accepted EXCEPT ![v] = @ \cup {entry}]
    /\ UNCHANGED <<learnedOld, frozen, durable, retired, report, signers, cut, installed, active>>

\* Old acknowledgements can be assembled after the epoch changes. Preserve
\* their decided instances even if no client saw the result before sealing.
LearnOld(entry) ==
    /\ entry \notin learnedOld
    /\ Cardinality({v \in Old : entry \in accepted[v]}) >= Majority(Old)
    /\ learnedOld' = learnedOld \cup {entry}
    /\ UNCHANGED <<accepted, frozen, durable, retired, report, signers, cut, installed, active>>

\* A seal report is sent after the identity stops voting in the old epoch.
Freeze(v) ==
    /\ v \in CanVoteOld
    /\ signers = {}
    /\ frozen' = frozen \cup {v}
    /\ durable' = IF PersistFence THEN durable \cup {v} ELSE durable
    /\ report' = [report EXCEPT ![v] = accepted[v]]
    /\ UNCHANGED <<accepted, learnedOld, retired, signers, cut, installed, active>>

\* Previously issued votes and seal reports can still be delivered after
\* restart. In the learner variant the replacement has a fresh identity,
\* so it cannot add votes to either configuration modeled here.
Restart(v) ==
    /\ v \in Restartable
    /\ IF RetireOnRestart THEN v \notin retired ELSE v \in frozen
    /\ frozen' = (frozen \ {v}) \cup (durable \cap {v})
    /\ retired' = IF RetireOnRestart THEN retired \cup {v} ELSE retired
    /\ UNCHANGED <<accepted, learnedOld, durable, report, signers, cut, installed, active>>

FormCertificate(quorum) ==
    /\ signers = {}
    /\ quorum \subseteq frozen
    /\ Cardinality(quorum) >= SealThreshold
    /\ signers' = quorum
    /\ cut' = UNION {report[v] : v \in quorum}
    /\ UNCHANGED <<accepted, learnedOld, frozen, durable, retired, report, installed, active>>

\* Installing the recovered cut on a successor precedes activation.
Install(v) ==
    /\ signers # {}
    /\ v \in New \ (Unavailable \cup installed \cup retired)
    /\ installed' = installed \cup {v}
    /\ UNCHANGED <<accepted, learnedOld, frozen, durable, retired, report, signers, cut, active>>

Activate ==
    /\ ~active /\ signers # {}
    /\ Cardinality(installed \ retired) >= Majority(New)
    /\ active' = TRUE
    /\ UNCHANGED <<accepted, learnedOld, frozen, durable, retired, report, signers, cut, installed>>

FreezeSome == \E v \in Old : Freeze(v)
FormSeal == \E quorum \in SUBSET Old : FormCertificate(quorum)
InstallSome == \E v \in New : Install(v)

Next ==
    \/ \E v \in Old, entry \in Entries : OldAccept(v, entry)
    \/ \E entry \in Entries : LearnOld(entry)
    \/ \E v \in Old : Restart(v)
    \/ FreezeSome \/ FormSeal \/ InstallSome \/ Activate

Spec ==
    /\ Init /\ [][Next]_vars
    /\ WF_vars(FreezeSome) /\ WF_vars(FormSeal)
    /\ WF_vars(InstallSome) /\ WF_vars(Activate)

TypeOK ==
    /\ accepted \in [Old -> SUBSET Entries]
    /\ learnedOld \subseteq Entries
    /\ durable \subseteq frozen /\ frozen \subseteq LiveOld
    /\ retired \subseteq Restartable /\ retired \cap frozen = {}
    /\ report \in [Old -> SUBSET Entries]
    /\ signers \subseteq LiveOld /\ cut \subseteq Entries
    /\ installed \subseteq New \ Unavailable
    /\ active \in BOOLEAN

NoOldDecisionOmitted == active => learnedOld \subseteq cut
ActivationHasInstalledQuorum == active => Cardinality(installed) >= Majority(New)
OldQuorumFenced == signers # {} => Cardinality(CanVoteOld) < Majority(Old)
EventuallyActive == <>active
====
