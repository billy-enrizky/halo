---------------------------- MODULE MultiTensorAdamW ----------------------------
\* Multi-tensor AdamW launch/step partition, checked with TLC.
\*
\* Model of the Triton host index table and the per-program step loop:
\*  - TensorIds: finite set of tensors.
\*  - NumBlocks[t]: number of 1024-element blocks of tensor t.
\*  - Progs[t]: programs per tensor, each stepping at most 16 blocks.
\*  - First[t]: cumulative first-program offset (monotone table).
\*  - Flat program id p in 0..TotalProgs-1 looks up its tensor slot from First
\*    (binary search; uniqueness checked by BinarySearchOK) and steps its
\*    block range Covers(p).
\*
\* Checked:
\*  - BinarySearchOK: every flat program id has exactly one owning tensor.
\*  - Partition: every block is in exactly one program's range.
\*  - CountBound: no block is ever stepped twice.
\*  - AllStepped: on termination every block has been stepped exactly once.
EXTENDS Naturals, Integers, Sequences, FiniteSets

CONSTANTS TensorIds, NumBlocks, Progs, First, TensorOrder

ASSUME NonEmpty == TensorIds # {}
ASSUME OrderOK == /\ TensorOrder \in Seq(TensorIds)
                   /\ Len(TensorOrder) = Cardinality(TensorIds)
                   /\ \A i, j \in 1..Len(TensorOrder) : i # j => TensorOrder[i] # TensorOrder[j]
                   /\ \A t \in TensorIds : \E k \in 1..Len(TensorOrder) : TensorOrder[k] = t
ASSUME ProgsOK == \A t \in TensorIds : /\ Progs[t] = (NumBlocks[t] + 15) \div 16
                                       /\ NumBlocks[t] > 0
ASSUME FirstOK == /\ First[TensorOrder[1]] = 0
                  /\ \A i \in 1 .. (Len(TensorOrder) - 1) :
                       First[TensorOrder[i+1]] = First[TensorOrder[i]] + Progs[TensorOrder[i]]

Last == TensorOrder[Len(TensorOrder)]
TotalProgs == First[Last] + Progs[Last]

Blocks == UNION { {[tt |-> t, bb |-> b] : b \in 0 .. (NumBlocks[t] - 1)} : t \in TensorIds }
Programs == 0 .. (TotalProgs - 1)

Slot(p) == CHOOSE t \in TensorIds : First[t] <= p /\ p < First[t] + Progs[t]
LocalProg(p) == p - First[Slot(p)]
Min2(a, b) == IF a < b THEN a ELSE b

Covers(p) == {[tt |-> Slot(p), bb |-> b] :
                b \in (LocalProg(p) * 16) .. (Min2(LocalProg(p) * 16 + 16, NumBlocks[Slot(p)]) - 1)}

VARIABLES done, count

Init == /\ done = {}
        /\ count = [bl \in Blocks |-> 0]

Step(p) == /\ p \in Programs \ done
           /\ done' = done \cup {p}
           /\ count' = [bl \in Blocks |-> count[bl] + (IF bl \in Covers(p) THEN 1 ELSE 0)]

Next == \E p \in Programs : Step(p)

Spec == Init /\ [][Next]_<<done, count>> /\ WF_<<done, count>>(Next)

TypeOK == /\ done \subseteq Programs
          /\ count \in [Blocks -> Nat]

BinarySearchOK == \A p \in Programs :
    Cardinality({t \in TensorIds : First[t] <= p /\ p < First[t] + Progs[t]}) = 1

Partition == \A bl \in Blocks :
    Cardinality({p \in Programs : bl \in Covers(p)}) = 1

CountBound == \A bl \in Blocks : count[bl] <= 1

AllStepped == done = Programs => \A bl \in Blocks : count[bl] = 1

=============================================================================
