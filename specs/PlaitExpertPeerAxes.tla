---- MODULE PlaitExpertPeerAxes ----
EXTENDS Naturals, Sequences, FiniteSets

\* Geometry of the overlapping handles in connect_model_scopes.
\* Device order is DP, PP, PCP, TP. DCP uses PCP as its inner axis.
CONSTANT MaxAxis
VARIABLE layout

Layouts == [tp : 1..MaxAxis, pp : 1..MaxAxis, pcp : 1..MaxAxis,
            dp : 1..MaxAxis, dcp : 1..(MaxAxis * MaxAxis)]

Valid(g) ==
    IF g.pcp = 1 THEN g.tp % g.dcp = 0
    ELSE g.dcp \in {1, g.pcp, g.tp * g.pcp}

Init == layout \in {g \in Layouts : Valid(g)}
Next == UNCHANGED layout
Spec == Init /\ [][Next]_layout

Axes == {"TP", "PP", "DCP", "PCP", "DP", "EP"}
StageWidth == layout.pcp * layout.tp
ReplicaWidth == layout.pp * StageWidth
Workers == 0..(layout.dp * ReplicaWidth - 1)

Replica(w) == w \div ReplicaWidth
Stage(w) == (w % ReplicaWidth) \div StageWidth
Prefill(w) == (w % StageWidth) \div layout.tp
Tensor(w) == w % layout.tp
Decode(w) == Tensor(w) * layout.pcp + Prefill(w)
StageStart(w) == Replica(w) * ReplicaWidth + Stage(w) * StageWidth

Slots(axis, w) ==
    CASE axis = "TP" ->
          [i \in 1..layout.tp |-> w - Tensor(w) + i - 1]
      [] axis = "PP" ->
          [i \in 1..layout.pp |->
              Replica(w) * ReplicaWidth + (w % StageWidth) + (i - 1) * StageWidth]
      [] axis = "DCP" ->
          LET start == Decode(w) - (Decode(w) % layout.dcp)
          IN [i \in 1..layout.dcp |->
              LET index == start + i - 1
              IN StageStart(w) + (index % layout.pcp) * layout.tp
                               + (index \div layout.pcp)]
      [] axis = "PCP" ->
          [i \in 1..layout.pcp |-> StageStart(w) + (i - 1) * layout.tp + Tensor(w)]
      [] axis = "DP" ->
          [i \in 1..layout.dp |-> (i - 1) * ReplicaWidth + (w % ReplicaWidth)]
      [] axis = "EP" ->
          [i \in 1..(layout.dp * StageWidth) |->
              ((i - 1) \div StageWidth) * ReplicaWidth + Stage(w) * StageWidth
              + ((i - 1) % StageWidth)]

\* Compare the slot sequences with independent equivalence classes.
Color(axis, w) ==
    CASE axis = "TP"  -> <<Replica(w), Stage(w), Prefill(w)>>
      [] axis = "PP"  -> <<Replica(w), Prefill(w), Tensor(w)>>
      [] axis = "DCP" -> <<Replica(w), Stage(w), Decode(w) \div layout.dcp>>
      [] axis = "PCP" -> <<Replica(w), Stage(w), Tensor(w)>>
      [] axis = "DP"  -> <<Stage(w), Prefill(w), Tensor(w)>>
      [] axis = "EP"  -> Stage(w)

Position(axis, w) ==
    CASE axis = "TP"  -> Tensor(w)
      [] axis = "PP"  -> Stage(w)
      [] axis = "DCP" -> Decode(w) % layout.dcp
      [] axis = "PCP" -> Prefill(w)
      [] axis = "DP"  -> Replica(w)
      [] axis = "EP"  -> Replica(w) * StageWidth + (w % StageWidth)

CompleteMembership ==
    \A axis \in Axes, w \in Workers :
        LET peers == Slots(axis, w)
        IN {peers[i] : i \in 1..Len(peers)} =
            {other \in Workers : Color(axis, other) = Color(axis, w)}

AgreedSlotOrder ==
    \A axis \in Axes, w \in Workers :
        LET peers == Slots(axis, w)
        IN /\ peers[Position(axis, w) + 1] = w
           /\ \A i \in 1..Len(peers) :
                 /\ Slots(axis, peers[i]) = peers
                 /\ Position(axis, peers[i]) + 1 = i

ReplicaIsolation ==
    \A axis \in {"TP", "PP", "DCP", "PCP"}, w \in Workers :
        \A i \in 1..Len(Slots(axis, w)) : Replica(Slots(axis, w)[i]) = Replica(w)
====
