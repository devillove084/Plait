---- MODULE PlaitAcceptorTrace ----
\* Validate actual acceptor observations emitted by the WAL recovery test.
EXTENDS Naturals, Sequences

CONSTANT Trace
VARIABLE step

NoVote == [seq |-> 0, deps |-> {}]
Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

TraceOrder ==
    Len(Trace) = 4 /\
    <<Trace[1].event, Trace[2].event, Trace[3].event, Trace[4].event>>
        = <<"initial", "transfer", "local_restart", "commit">>

OriginalVoteStable ==
    IF step = 0 THEN TRUE
    ELSE LET initial == Trace[1].initial
             current == Trace[step]
         IN CASE step = 1 ->
                    /\ current.matched
                    /\ initial = current.stored
                    /\ initial.deps # {}
              [] step = 2 ->
                    /\ current.initial = NoVote
                    /\ ~current.matched
                    /\ current.stored.seq > initial.seq
                    /\ initial.deps \subseteq current.stored.deps
                    /\ initial.deps # current.stored.deps
              [] step = 3 ->
                    /\ current.initial = initial
                    /\ current.matched
                    /\ current.stored = Trace[2].stored
              [] step = 4 ->
                    /\ current.initial = NoVote
                    /\ ~current.matched
                    /\ current.stored = Trace[3].stored
              [] OTHER -> FALSE

====
