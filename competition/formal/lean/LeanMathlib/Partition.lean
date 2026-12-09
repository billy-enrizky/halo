/-
Coverage/exactly-once proof for the multi-tensor AdamW block partition
(ghost Axon benchmark entry).

Model, mirroring the host code and the Triton kernel:
* Tensor `i` has `numel i > 0` elements.
* Its elements are split into `(numel + 1023) / 1024` blocks of 1024 elements.
* Blocks are grouped 16 at a time into programs: `((numel+1023)/1024 + 15) / 16`
  programs per tensor.
* Program `q` of a tensor steps block range
  `[q*16, min (q*16+16) blocks)`, i.e. element range `[q*16384, (q+1)*16384)`.

Proved here:
* `cover_unique`: for any chunk size `B > 0` and any `n ≤ P * B`, every element
  `e < n` lies in the range of exactly one chunk `q < P`.
* `block_covered_once`: specialization to 1024-element blocks.
* `program_covered_once`: specialization to 16-block (16384-element) programs.
-/
import Mathlib

namespace HaloFormal

/-- Every element `e < n`, with `n ≤ P * B`, lies in exactly one chunk
`q < P` of size `B`: `q * B ≤ e < (q + 1) * B`. -/
theorem cover_unique (B P n e : Nat) (hB : 0 < B) (he : e < n) (hnP : n ≤ P * B) :
    ∃! q : Nat, q < P ∧ q * B ≤ e ∧ e < (q + 1) * B := by
  have hePB : e < P * B := Nat.lt_of_lt_of_le he hnP
  obtain ⟨q, r, hr, heq⟩ : ∃ q r : Nat, r < B ∧ e = q * B + r := by
    refine ⟨e / B, e % B, Nat.mod_lt e hB, ?_⟩
    have h := Nat.div_add_mod e B
    rw [Nat.mul_comm] at h
    exact h.symm
  subst heq
  have hq_lt : q < P :=
    Nat.lt_of_mul_lt_mul_right (lt_of_le_of_lt (Nat.le_add_right (q * B) r) hePB)
  refine ⟨q, ⟨hq_lt, Nat.le_add_right _ _, ?_⟩, ?_⟩
  · have hstep : q * B + r < q * B + B := by omega
    calc q * B + r < q * B + B := hstep
      _ = (q + 1) * B := by ring
  · intro q' hq'
    obtain ⟨hq'P, hq'le, hq'lt⟩ := hq'
    have h1 : q' ≤ q := by
      by_contra hcon
      have hge : q + 1 ≤ q' := by omega
      have hm : (q + 1) * B ≤ q' * B := Nat.mul_le_mul_right B hge
      have hb : (q + 1) * B = q * B + B := by ring
      have hm2 : q * B + B ≤ q' * B := by rw [← hb]; exact hm
      omega
    have h2 : q < q' + 1 := by
      have hlt : q * B < (q' + 1) * B :=
        lt_of_le_of_lt (Nat.le_add_right (q * B) r) hq'lt
      exact Nat.lt_of_mul_lt_mul_right hlt
    omega

/-- Ceil-division bound: `n ≤ (n + 1023) / 1024 * 1024`. -/
theorem ceil_div_1024_mul (n : Nat) : n ≤ (n + 1023) / 1024 * 1024 := by
  have h := Nat.div_add_mod (n + 1023) 1024
  rw [Nat.mul_comm] at h
  have hr := Nat.mod_lt (n + 1023) (by norm_num : 0 < 1024)
  omega

/-- Ceil-division bound: `c ≤ (c + 15) / 16 * 16`. -/
theorem ceil_div_16_mul (c : Nat) : c ≤ (c + 15) / 16 * 16 := by
  have h := Nat.div_add_mod (c + 15) 16
  rw [Nat.mul_comm] at h
  have hr := Nat.mod_lt (c + 15) (by norm_num : 0 < 16)
  omega

/-- Blocks: every element `e < n` lies in exactly one 1024-element block
`b < (n + 1023) / 1024`. -/
theorem block_covered_once (n e : Nat) (_hn : 0 < n) (he : e < n) :
    ∃! b : Nat, b < (n + 1023) / 1024 ∧ b * 1024 ≤ e ∧ e < (b + 1) * 1024 :=
  cover_unique 1024 ((n + 1023) / 1024) n e (by norm_num) he (ceil_div_1024_mul n)

/-- Programs: every element `e < n` lies in exactly one program
`q < ((n + 1023) / 1024 + 15) / 16` of 16 blocks (16384 elements). -/
theorem program_covered_once (n e : Nat) (_hn : 0 < n) (he : e < n) :
    ∃! q : Nat,
      q < ((n + 1023) / 1024 + 15) / 16 ∧ q * 16384 ≤ e ∧ e < (q + 1) * 16384 := by
  have hc : n ≤ (n + 1023) / 1024 * 1024 := ceil_div_1024_mul n
  have hP : (n + 1023) / 1024 ≤ ((n + 1023) / 1024 + 15) / 16 * 16 :=
    ceil_div_16_mul ((n + 1023) / 1024)
  have hnP : n ≤ ((n + 1023) / 1024 + 15) / 16 * 16384 := by
    have hm := Nat.mul_le_mul_right 1024 hP
    calc n ≤ (n + 1023) / 1024 * 1024 := hc
      _ ≤ (((n + 1023) / 1024 + 15) / 16 * 16) * 1024 := hm
      _ = ((n + 1023) / 1024 + 15) / 16 * 16384 := by ring
  exact cover_unique 16384 _ n e (by norm_num) he hnP

end HaloFormal
