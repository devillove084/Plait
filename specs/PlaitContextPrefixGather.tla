---- MODULE PlaitContextPrefixGather ----
EXTENDS Naturals, FiniteSets

\* Model the eager dense MLA path. A virtual row identifies the same
\* request and chunk ordinal on both PCP participants.
CONSTANTS MaxPrefix, SharedPlan
PCPSlots == 0..1
DCPSlots == 0..1
Rows == 0..1
VARIABLES prefixes, interleave
vars == <<prefixes, interleave>>

Init ==
    /\ prefixes \in [PCPSlots -> [Rows -> 0..MaxPrefix]]
    /\ interleave \in 1..2
Next == UNCHANGED vars
Spec == Init /\ [][Next]_vars

Maximum(s) == CHOOSE n \in s : \A m \in s : m <= n
PlanLength(p, row) ==
    IF SharedPlan
    THEN Maximum({prefixes[peer][row] : peer \in PCPSlots})
    ELSE prefixes[p][row]

Window == 2 * interleave
Chunks(p, row) ==
    {chunk \in 0..MaxPrefix : chunk * Window < PlanLength(p, row)}
Tokens(p, row, chunk) ==
    {token \in 0..MaxPrefix :
       /\ chunk * Window <= token /\ token < (chunk + 1) * Window
       /\ token < PlanLength(p, row)}
Shard(s, d) == {token \in s : (token \div interleave) % 2 = d}
Visible(p, row, chunk) ==
    {token \in Tokens(p, row, chunk) : token < prefixes[p][row]}

SharedRounds ==
    \A p, q \in PCPSlots, row \in Rows :
        /\ Chunks(p, row) = Chunks(q, row)
        /\ \A chunk \in Chunks(p, row) :
            Tokens(p, row, chunk) = Tokens(q, row, chunk)

FitsPaddedShard ==
    \A p \in PCPSlots, row \in Rows :
        \A chunk \in Chunks(p, row), d \in DCPSlots :
            Cardinality(Shard(Tokens(p, row, chunk), d)) <= interleave

ExactVisiblePrefix ==
    \A p \in PCPSlots, row \in Rows :
        LET observed == UNION {Visible(p, row, chunk) : chunk \in Chunks(p, row)}
        IN observed = {token \in 0..MaxPrefix : token < prefixes[p][row]}
====
