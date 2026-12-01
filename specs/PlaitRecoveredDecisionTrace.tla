---- MODULE PlaitRecoveredDecisionTrace ----
\* Check the projected decisions of the three-voter Rust recovery simulation.
EXTENDS Naturals, Sequences

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

TraceOrder ==
    Len(Trace) = 4 /\
    <<Trace[1].event, Trace[2].event, Trace[3].event, Trace[4].event>>
        = <<"original", "waiting", "conflict", "recovered">>

StableDecision ==
    IF step = 0 THEN TRUE
    ELSE LET original == Trace[1]
             observation == Trace[step]
         IN CASE step = 1 ->
                    /\ original.phase = "Executed"
                    /\ original.deps = {}
              [] step = 2 ->
                    /\ observation.instance = original.instance
                    /\ observation.phase = "PreAccepted"
              [] step = 3 ->
                    /\ observation.instance # original.instance
                    /\ observation.phase = "Executed"
                    /\ original.instance \in observation.deps
              [] step = 4 ->
                    /\ observation.instance = original.instance
                    /\ observation.phase = "Executed"
                    /\ observation.seq = original.seq
                    /\ observation.deps = original.deps
              [] OTHER -> FALSE

====
