---------------------------- MODULE MambaScanDocumentsMC ----------------------------
\* Concrete instance: two documents, four tokens each, at a chunk boundary.
EXTENDS Naturals, Sequences

VARIABLES pos, state, emitted

MC_Docs == {"d1", "d2"}
MC_Total == 4
MC_A == [d1 |-> <<1, 1, 1, 1>>, d2 |-> <<2, 2, 2, 2>>]
MC_B == [d1 |-> <<1, 2, 3, 4>>, d2 |-> <<5, 6, 7, 8>>]

INSTANCE MambaScanDocuments
  WITH Docs <- MC_Docs,
       Total <- MC_Total,
       A <- MC_A,
       B <- MC_B,
       pos <- pos,
       state <- state,
       emitted <- emitted
=============================================================================
