---------------------------- MODULE MultiTensorAdamWMC ----------------------------
\* Concrete small instance: 4 tensors with 1, 17, 33, 5 blocks (56 blocks,
\* 7 programs). Progs and First follow the host formulas.
EXTENDS Naturals, Sequences

VARIABLES done, count

MC_TensorIds == {"t1", "t2", "t3", "t4"}
MC_NumBlocks == [t1 |-> 1, t2 |-> 17, t3 |-> 33, t4 |-> 5]
MC_Progs == [t1 |-> 1, t2 |-> 2, t3 |-> 3, t4 |-> 1]
MC_First == [t1 |-> 0, t2 |-> 1, t3 |-> 3, t4 |-> 6]
MC_TensorOrder == <<"t1", "t2", "t3", "t4">>

INSTANCE MultiTensorAdamW
  WITH TensorIds <- MC_TensorIds,
       NumBlocks <- MC_NumBlocks,
       Progs <- MC_Progs,
       First <- MC_First,
       TensorOrder <- MC_TensorOrder
=============================================================================
