---- MODULE PlaitResumeAdmissionTrace ----
EXTENDS Naturals, Sequences

CONSTANT Trace
VARIABLE step

Init == step = 0
Next == /\ step < Len(Trace)
        /\ step' = step + 1
Spec == Init /\ [][Next]_step

ExpectedEvents ==
    /\ Len(Trace) = 4
    /\ [i \in 1..4 |-> Trace[i].event] = <<"issued", "admitted", "expired", "retried">>

AdmissionWaitsForHistory ==
    IF step < 2 THEN TRUE
    ELSE /\ ~Trace[1].declared
         /\ ~Trace[1].answeredEarly
         /\ Trace[2].applied = Trace[1].applied + 2
         /\ Trace[2].output = 5

ExpiredSubmissionDoesNotApply ==
    /\ IF step < 3 THEN TRUE
       ELSE /\ Trace[3].retryable
            /\ Trace[3].applied = Trace[2].applied
    /\ IF step < 4 THEN TRUE
       ELSE /\ Trace[4].appliedBeforeRetry = Trace[3].applied + 1
            /\ ~Trace[4].outputBeforeRetry
            /\ Trace[4].applied = Trace[4].appliedBeforeRetry + 1
            /\ Trace[4].output = 5
====
