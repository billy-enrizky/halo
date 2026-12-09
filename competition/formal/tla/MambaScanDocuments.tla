---------------------------- MODULE MambaScanDocuments ----------------------------
\* Per-document state carry for the chunked selective scan.
\*
\* Docs is a finite set of documents. Each document has Total tokens. A[d][k] and
\* B[d][k] are its k-th recurrence coefficients. A token step updates only its own
\* document's state and appends [doc |-> d, idx |-> k] to the emitted sequence.
\*
\* Checked:
\*  - StateIsolation: every document's state equals its own recurrence, never a
\*    neighbour's.
\*  - EmittedUnique: no token is emitted twice.
\*  - EmittedPrefix: every processed token of every document is emitted.
\*  - NoExtra: no token outside a document's processed prefix is emitted.
\*  - AllEmitted: at termination every token of every document is emitted.
EXTENDS Naturals, Integers, Sequences, FiniteSets

CONSTANTS Docs, Total, A, B

ASSUME NonEmpty == Docs # {}
ASSUME TotalPositive == Total > 0
ASSUME DataOK == \A d \in Docs :
  /\ A[d] \in Seq(Int)
  /\ B[d] \in Seq(Int)
  /\ Len(A[d]) = Total
  /\ Len(B[d]) = Total

VARIABLES pos, state, emitted

RECURSIVE Scan(_, _)
Scan(d, n) == IF n = 0 THEN 0 ELSE Scan(d, n - 1) * A[d][n] + B[d][n]

Init == /\ pos = [d \in Docs |-> 0]
        /\ state = [d \in Docs |-> 0]
        /\ emitted = <<>>

Step(d) == /\ d \in Docs
           /\ pos[d] < Total
           /\ LET k == pos[d] + 1
              IN /\ state' = [state EXCEPT ![d] = state[d] * A[d][k] + B[d][k]]
                 /\ pos' = [pos EXCEPT ![d] = pos[d] + 1]
                 /\ emitted' = Append(emitted, [doc |-> d, idx |-> k])

Next == \E d \in Docs : Step(d)
Spec == Init /\ [][Next]_<<pos, state, emitted>>

TypeOK == /\ pos \in [Docs -> 0..Total]
          /\ state \in [Docs -> Int]
          /\ emitted \in Seq([doc : Docs, idx : 1..Total])

StateIsolation == \A d \in Docs : state[d] = Scan(d, pos[d])

EmittedUnique == \A i, j \in 1..Len(emitted) : i # j => emitted[i] # emitted[j]

EmittedPrefix == \A d \in Docs :
  \A k \in 1..pos[d] :
    \E i \in 1..Len(emitted) : emitted[i] = [doc |-> d, idx |-> k]

NoExtra == \A i \in 1..Len(emitted) :
  emitted[i].doc \in Docs /\ emitted[i].idx \in 1..pos[emitted[i].doc]

AllEmitted ==
  (\A d \in Docs : pos[d] = Total) =>
    (\A d \in Docs : \A k \in 1..Total :
      \E i \in 1..Len(emitted) : emitted[i] = [doc |-> d, idx |-> k])

=============================================================================
