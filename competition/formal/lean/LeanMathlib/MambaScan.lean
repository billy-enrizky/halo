/- Copyright (c) 2026 Halo Competition contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Billy Enrizky Brillian
-/

/-
The chunked selective scan used by Nemotron-H, proved at the level of the recurrence.

Model, mirroring the fused scan's algebra (one scalar state coordinate; a vector is the same
argument applied pointwise):
* a step is `(a, b, c, d)`, with state `s' = a*s + b` and emitted value `y = c*s' + d`.
* a chunk is a list of steps; a chunked scan runs each chunk from the state the previous chunk
  left and appends its emitted values.
* a document is one chunk sequence; a row is a list of documents, each started from state zero.

Proved:
* `scanState_append`: running two sequences is running the first, then the second from its state.
* `scanEmit_append`: emitted values concatenate in the same way.
* `scanChunksPair_flatten`: the chunked scan equals the sequential scan of the concatenated steps.
* `scanDocuments_independent`: each document's output depends only on that document and starts at 0.
* `flatten_splitDocuments`: any length split whose lengths sum to the row length reconstructs the
  row exactly, so document splitting neither drops nor duplicates a token.

This is an algebraic proof of the scan and document partition. It does not prove the Triton or PTX
implementation bit-for-bit; the recorded output and gradient parity runs cover that layer, and
TensorLean's public release cannot yet generate a certificate for this kernel family.
-/
import Mathlib

namespace HaloFormal

/-- One selective-scan step: `a` scales the previous state, `b` is the input, `c` reads the new
state and `d` is the direct residual. -/
structure ScanStep where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ

namespace ScanStep

/-- The next state after one step. -/
def next (p : ScanStep) (s : ℝ) : ℝ := p.a * s + p.b

/-- The value emitted by one step, from the state after the update. -/
def out (p : ScanStep) (s : ℝ) : ℝ := p.c * p.next s + p.d

end ScanStep

/-- The state after a sequence of steps. -/
def scanState : List ScanStep → ℝ → ℝ
  | [], s => s
  | p :: ps, s => scanState ps (p.next s)

/-- The values emitted over a sequence of steps. -/
def scanEmit : List ScanStep → ℝ → List ℝ
  | [], _ => []
  | p :: ps, s => p.out s :: scanEmit ps (p.next s)

@[simp]
theorem scanState_nil (s : ℝ) : scanState [] s = s := rfl

@[simp]
theorem scanState_cons (p : ScanStep) (ps : List ScanStep) (s : ℝ) :
    scanState (p :: ps) s = scanState ps (p.next s) := rfl

@[simp]
theorem scanEmit_nil (s : ℝ) : scanEmit [] s = [] := rfl

@[simp]
theorem scanEmit_cons (p : ScanStep) (ps : List ScanStep) (s : ℝ) :
    scanEmit (p :: ps) s = p.out s :: scanEmit ps (p.next s) := rfl

/-- Running two sequences is running the first, then the second from the state the first left. -/
theorem scanState_append (xs ys : List ScanStep) (s : ℝ) :
    scanState (xs ++ ys) s = scanState ys (scanState xs s) := by
  induction xs generalizing s with
  | nil => simp
  | cons p ps ih => simp [ih]

/-- Emitted values concatenate with the same state carry. -/
theorem scanEmit_append (xs ys : List ScanStep) (s : ℝ) :
    scanEmit (xs ++ ys) s = scanEmit xs s ++ scanEmit ys (scanState xs s) := by
  induction xs generalizing s with
  | nil => simp
  | cons p ps ih => simp [ih]

/-- The number of emitted values is the number of steps. -/
@[simp]
theorem scanEmit_length (xs : List ScanStep) (s : ℝ) : (scanEmit xs s).length = xs.length := by
  induction xs generalizing s with
  | nil => simp
  | cons p ps ih => simp [ih]

/-- A chunked scan, as an accumulator of the emitted values and the carried state. -/
def scanChunksPair (chunks : List (List ScanStep)) (s : ℝ) : List ℝ × ℝ :=
  chunks.foldl
    (fun acc chunk => (acc.1 ++ scanEmit chunk acc.2, scanState chunk acc.2))
    ([], s)

/-- The chunked scan's accumulator, generalised over an already emitted prefix. -/
theorem scanChunksPair_aux (chunks : List (List ScanStep)) (pre : List ℝ) (s : ℝ) :
    chunks.foldl
        (fun acc chunk => (acc.1 ++ scanEmit chunk acc.2, scanState chunk acc.2))
        (pre, s) =
      (pre ++ scanEmit chunks.flatten s, scanState chunks.flatten s) := by
  induction chunks generalizing pre s with
  | nil => simp [scanChunksPair]
  | cons chunk rest ih =>
      simp only [List.foldl_cons, List.flatten_cons, scanState_append, scanEmit_append]
      rw [ih]
      simp [List.append_assoc]

/-- The chunked scan equals the sequential scan of all the steps in order. -/
theorem scanChunksPair_flatten (chunks : List (List ScanStep)) (s : ℝ) :
    scanChunksPair chunks s = (scanEmit chunks.flatten s, scanState chunks.flatten s) := by
  simpa [scanChunksPair] using scanChunksPair_aux chunks [] s

/-- In a row of documents, each document starts from state zero. -/
def scanDocuments (documents : List (List ScanStep)) : List (List ℝ) :=
  documents.map (fun document => scanEmit document 0)

/-- The emitted values of one document depend only on that document and start from zero, not on any
neighbouring document. -/
theorem scanDocuments_independent (documents : List (List ScanStep)) (i : Nat) :
    (scanDocuments documents)[i]? = (documents[i]?).map (fun document => scanEmit document 0) := by
  simp [scanDocuments, List.getElem?_map]

/-- Every document emits exactly its own number of steps. -/
theorem scanDocuments_flatten_length (documents : List (List ScanStep)) :
    (scanDocuments documents).flatten.length = documents.flatten.length := by
  induction documents with
  | nil => simp [scanDocuments]
  | cons document rest ih =>
      simp only [scanDocuments, List.map_cons, List.flatten_cons, List.length_append,
        scanEmit_length]
      have h : (List.map (fun document => scanEmit document 0) rest).flatten.length
          = rest.flatten.length := by
        simpa [scanDocuments] using ih
      rw [h]

/-- Split a row at a list of document lengths. -/
def splitDocuments (lengths : List Nat) (row : List ScanStep) : List (List ScanStep) :=
  match lengths with
  | [] => []
  | n :: ns => row.take n :: splitDocuments ns (row.drop n)

/-- A length split whose lengths sum to the row length reconstructs the row exactly: no token is
dropped and none is duplicated. -/
theorem flatten_splitDocuments (lengths : List Nat) (row : List ScanStep)
    (h : lengths.sum = row.length) :
    (splitDocuments lengths row).flatten = row := by
  induction lengths generalizing row with
  | nil =>
      simp only [List.sum_nil] at h
      simpa [splitDocuments] using (List.eq_nil_of_length_eq_zero h.symm)
  | cons n ns ih =>
      simp only [List.sum_cons] at h
      have hn : n ≤ row.length := by omega
      have hrest : ns.sum = (row.drop n).length := by
        rw [List.length_drop]
        omega
      simp only [splitDocuments, List.flatten_cons]
      rw [ih (row.drop n) hrest]
      exact List.take_append_drop n row

end HaloFormal
