/-
Multi-tensor AdamW launch/step partition (ghost Axon benchmark entry).

Host code groups 240 adapter tensors into a table of "first program" offsets:
  blocks(t) = (numel(t) + 1023) / 1024
  progs(t)  = (blocks(t) + 15) / 16
  first(0)  = 0,  first(i+1) = first(i) + progs(i)
Each program uses a binary search over `first` to find its tensor slot, then
steps block range [q*16, min (q*16+16, blocks)).  We prove:

* `bsearchFuel_spec`: the binary search over a monotone table returns the unique
  slot `i` with `first i ≤ p < first (i+1)`.
* `program_partition`: every flat program id `p < first(n)` belongs to exactly
  one tensor `i < n` at exactly one local program `q < progs(i)`.
* `element_covered_once`: every element of every tensor is covered by exactly
  one flat program id, with its 16384-element range.

Combined with `Partition.program_covered_once` (per-element chunking), this
gives: no element skipped, no element stepped twice.
-/
import Mathlib
import LeanMathlib.Partition

namespace HaloFormal

/-- Blocks per tensor. -/
def blocksOf (numel : Nat) : Nat := (numel + 1023) / 1024

/-- Programs per tensor: 16 blocks per program. -/
def progsOf (numel : Nat) : Nat := (blocksOf numel + 15) / 16

theorem blocksOf_pos {n : Nat} (h : 0 < n) : 0 < blocksOf n := by
  unfold blocksOf
  apply Nat.div_pos _ (by norm_num)
  omega

theorem progsOf_pos {n : Nat} (h : 0 < n) : 0 < progsOf n := by
  unfold progsOf
  apply Nat.div_pos _ (by norm_num)
  have := blocksOf_pos h
  omega

/-- Cumulative first-program table. -/
def firsts (S : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => firsts S i + progsOf (S i)

theorem firsts_succ (S : Nat → Nat) (i : Nat) :
    firsts S (i + 1) = firsts S i + progsOf (S i) := by
  simp [firsts]

theorem firsts_lt_succ {S : Nat → Nat} {i : Nat} (h : 0 < S i) :
    firsts S i < firsts S (i + 1) := by
  rw [firsts_succ]
  have := progsOf_pos h
  omega

theorem firsts_mono (S : Nat → Nat) {n : Nat} (hS : ∀ k, k < n → 0 < S k) :
    ∀ i j, i ≤ j → j ≤ n → firsts S i ≤ firsts S j := by
  intro i j hij
  induction j, hij using Nat.le_induction with
  | base => intro _; exact Nat.le_refl _
  | succ k hik ih =>
      intro hkn
      have hk : k < n := by omega
      have h1 : firsts S i ≤ firsts S k := ih (by omega)
      have h2 : firsts S k < firsts S (k + 1) := firsts_lt_succ (hS k hk)
      omega

/-- Fuel-driven binary search over a monotone first-program table. -/
def bsearchFuel (F : Nat → Nat) (p : Nat) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | fuel + 1, lo, hi =>
      if h : lo + 1 < hi then
        if F (lo + (hi - lo) / 2) ≤ p then
          bsearchFuel F p fuel (lo + (hi - lo) / 2) hi
        else
          bsearchFuel F p fuel lo (lo + (hi - lo) / 2)
      else lo

/-- One-step unfolding of the fuel recursion (definitional). -/
theorem bsearchFuel_succ (F : Nat → Nat) (p fuel lo hi : Nat) :
    bsearchFuel F p (fuel + 1) lo hi =
      (if h : lo + 1 < hi then
        (if F (lo + (hi - lo) / 2) ≤ p then
          bsearchFuel F p fuel (lo + (hi - lo) / 2) hi
        else bsearchFuel F p fuel lo (lo + (hi - lo) / 2))
      else lo) := rfl

/-- Correctness of the binary search: on a strictly increasing table and
`F lo ≤ p < F hi`, it returns a slot `r` with `F r ≤ p < F (r+1)` and `r < hi`. -/
theorem bsearchFuel_spec (F : Nat → Nat) (p : Nat) :
    ∀ fuel lo hi : Nat, hi - lo ≤ fuel →
      (∀ i, i < hi → F i < F (i + 1)) →
      F lo ≤ p → p < F hi → lo < hi →
      F (bsearchFuel F p fuel lo hi) ≤ p ∧
      p < F (bsearchFuel F p fuel lo hi + 1) ∧
      bsearchFuel F p fuel lo hi < hi := by
  intro fuel
  induction fuel with
  | zero =>
      intro lo hi hle _hstep _hlo _hhi hlohi
      exfalso
      omega
  | succ fuel ih =>
      intro lo hi hle hstep hlo hhi hlohi
      rw [bsearchFuel_succ]
      split
      · rename_i hlt
        have hdiv : (hi - lo) / 2 < hi - lo :=
          Nat.div_lt_self (by omega) (by norm_num)
        have hdpos : 0 < (hi - lo) / 2 := Nat.div_pos (by omega) (by norm_num)
        have hmid_lt : lo + (hi - lo) / 2 < hi := by omega
        split
        · rename_i hmidle
          have hle' : hi - (lo + (hi - lo) / 2) ≤ fuel := by omega
          exact ih (lo + (hi - lo) / 2) hi hle' hstep hmidle hhi hmid_lt
        · rename_i hmidgt
          have hpm : p < F (lo + (hi - lo) / 2) := by omega
          have hle' : (lo + (hi - lo) / 2) - lo ≤ fuel := by omega
          have hstep' : ∀ i, i < lo + (hi - lo) / 2 → F i < F (i + 1) :=
            fun i hi' => hstep i (by omega)
          obtain ⟨h1, h2, h3⟩ := ih lo (lo + (hi - lo) / 2) hle' hstep' hlo hpm (by omega)
          exact ⟨h1, h2, by omega⟩
      · rename_i hnot
        have hhi' : hi = lo + 1 := by omega
        subst hhi'
        exact ⟨hlo, hhi, by omega⟩

/-- Binary search with exactly enough fuel. -/
def bsearch (F : Nat → Nat) (p lo hi : Nat) : Nat :=
  bsearchFuel F p (hi - lo) lo hi

theorem bsearch_spec (F : Nat → Nat) (p lo hi : Nat)
    (hstep : ∀ i, i < hi → F i < F (i + 1))
    (hlo : F lo ≤ p) (hhi : p < F hi) (hlohi : lo < hi) :
    F (bsearch F p lo hi) ≤ p ∧ p < F (bsearch F p lo hi + 1) ∧
      bsearch F p lo hi < hi :=
  bsearchFuel_spec F p (hi - lo) lo hi (Nat.le_refl _) hstep hlo hhi hlohi

/-- Every flat program id belongs to exactly one (tensor, local program) slot. -/
theorem program_partition (S : Nat → Nat) (n : Nat) (hS : ∀ i, i < n → 0 < S i) :
    ∀ p : Nat, p < firsts S n →
      ∃! iq : Nat × Nat,
        iq.1 < n ∧ iq.2 < progsOf (S iq.1) ∧ firsts S iq.1 + iq.2 = p := by
  intro p hp
  have hstep : ∀ i, i < n → firsts S i < firsts S (i + 1) :=
    fun i hi => firsts_lt_succ (hS i hi)
  have h0 : firsts S 0 ≤ p := by
    simp [firsts]
  have hn : 0 < n := by
    rcases Nat.eq_zero_or_pos n with h | h
    · subst h
      simp [firsts] at hp
    · exact h
  obtain ⟨hle, hlt, hrslot⟩ := bsearch_spec (firsts S) p 0 n hstep h0 hp hn
  generalize hidx : bsearch (firsts S) p 0 n = i at hle hlt hrslot
  have hsucc : firsts S (i + 1) = firsts S i + progsOf (S i) := firsts_succ S i
  refine ⟨(i, p - firsts S i), ⟨?_, ?_, ?_⟩, ?_⟩
  · dsimp only
    omega
  · dsimp only
    rw [hsucc] at hlt
    omega
  · dsimp only
    omega
  · intro ⟨i', q'⟩ hmem
    dsimp only at hmem
    obtain ⟨hi'n, hq'P, heq'⟩ := hmem
    have hle' : firsts S i' ≤ p := by omega
    have hlt' : p < firsts S (i' + 1) := by
      rw [firsts_succ]
      omega
    have hii : i' = i := by
      rcases Nat.lt_trichotomy i' i with h | h | h
      · have hm : firsts S (i' + 1) ≤ firsts S i :=
          firsts_mono S hS (i' + 1) i (by omega) (by omega)
        omega
      · exact h
      · have hm : firsts S (i + 1) ≤ firsts S i' :=
          firsts_mono S hS (i + 1) i' (by omega) (by omega)
        omega
    rw [hii] at heq'
    have hq : q' = p - firsts S i := by omega
    subst hq
    rw [hii]

/-- Every element of every tensor is covered by exactly one flat program id,
with the program's 16384-element range containing the element. -/
theorem element_covered_once (S : Nat → Nat) (n i e : Nat)
    (hS : ∀ k, k < n → 0 < S k) (hi : i < n) (he : e < S i) :
    ∃! p : Nat,
      p < firsts S n ∧
      firsts S i ≤ p ∧ p < firsts S (i + 1) ∧
      (p - firsts S i) * 16384 ≤ e ∧ e < (p - firsts S i + 1) * 16384 := by
  obtain ⟨q, ⟨hqP, hqlo, hqhi⟩, hquniq⟩ :=
    program_covered_once (S i) e (hS i hi) he
  have hqP' : q < progsOf (S i) := by
    simpa [progsOf, blocksOf] using hqP
  have hsucc : firsts S (i + 1) = firsts S i + progsOf (S i) := firsts_succ S i
  have hlt : firsts S (i + 1) ≤ firsts S n :=
    firsts_mono S hS (i + 1) n (by omega) (by omega)
  refine ⟨firsts S i + q, ⟨?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · rw [hsucc] at hlt
    omega
  · omega
  · rw [hsucc]
    omega
  · have h1 : firsts S i + q - firsts S i = q := by omega
    rw [h1]
    exact hqlo
  · have h1 : firsts S i + q - firsts S i + 1 = q + 1 := by omega
    rw [h1]
    exact hqhi
  · intro p' hp'
    obtain ⟨_hp'n, hle_i, hlt_i, hcov_lo, hcov_hi⟩ := hp'
    have hq'P : p' - firsts S i < progsOf (S i) := by
      rw [hsucc] at hlt_i
      omega
    have hq_eq : p' - firsts S i = q :=
      hquniq (p' - firsts S i) ⟨hq'P, hcov_lo, hcov_hi⟩
    omega

end HaloFormal
