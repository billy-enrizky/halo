# Halo Competition: Formal Verification Report

Date: 2026-12-09. Workspace: `/tmp/halo-formal` (no repo under /Users/billy/Documents was modified).

Scope: formal evidence for the two kernel claims in the opt-inkling patch, plus a feasibility verdict on TensorLean.

## Artifact inventory

| Path | Content |
| --- | --- |
| `lean-mathlib/LeanMathlib/SwigluDeriv.lean` | Real-analysis proof of the SwiGLU backward partial derivatives |
| `lean-mathlib/LeanMathlib/Partition.lean` | Per-tensor block/program exactly-once partition |
| `lean-mathlib/LeanMathlib/MultiTensor.lean` | Binary search correctness + multi-tensor program partition + element coverage |
| `lean-mathlib/CheckAxioms.lean` | `#print axioms` audit |
| `tla/MultiTensorAdamW.tla` | Launch/step state machine spec |
| `tla/MultiTensorAdamWMC.tla` + `.cfg` | Concrete 4-tensor / 56-block instance |
| `TensorLean/` | Upstream clone, commit `6d255d5dcb2ecf30fdbe3d6a91edb3d5ff33c6a2`, proofs submodule `948dc9e985b96bd908e6a716c627393b2a728504` |

Toolchain: elan at `/tmp/halo-formal/.elan`, Lean `leanprover/lean4:v4.37.0-rc2`, mathlib rev `v4.37.0-rc2`
(the mathlib cache was already populated on this machine; the library build needed 18365 jobs).

## Part 1: SwiGLU backward derivative identities (Lean, proven)

`lake build` tail:

```
Build completed successfully (18365 jobs).
```

No `sorry`, `admit`, or new `axiom` occurs in the sources.

Definitions (LeanMathlib/SwigluDeriv.lean):

```lean
def sigmoid (x : ℝ) : ℝ := (1 + Real.exp (-x))⁻¹
def swigluOut (g u : ℝ) : ℝ :=
  (Real.tanh (g / 4) * 4) * sigmoid g * (Real.tanh (u / 25) * 25)
def dgateKernel (dout g u : ℝ) : ℝ :=
  dout * (Real.tanh (u / 25) * 25) *
    ((1 - Real.tanh (g / 4) ^ 2) * sigmoid g +
      (Real.tanh (g / 4) * 4) * sigmoid g * (1 - sigmoid g))
def dupKernel (dout g u : ℝ) : ℝ :=
  dout * (Real.tanh (g / 4) * 4) * sigmoid g * (1 - Real.tanh (u / 25) ^ 2)
```

Theorems (all fully proved):

```lean
theorem hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x
theorem hasDerivAt_sigmoid (x : ℝ) :
    HasDerivAt sigmoid (sigmoid x * (1 - sigmoid x)) x
theorem hasDerivAt_swiglu_g (g u : ℝ) :
    HasDerivAt (fun x => swigluOut x u) (dgateKernel 1 g u) g
theorem hasDerivAt_swiglu_u (g u : ℝ) :
    HasDerivAt (fun y => swigluOut g y) (dupKernel 1 g u) u
theorem deriv_swiglu_g (g u : ℝ) :
    deriv (fun x => swigluOut x u) g = dgateKernel 1 g u
theorem deriv_swiglu_u (g u : ℝ) :
    deriv (fun y => swigluOut g y) u = dupKernel 1 g u
theorem deriv_swiglu_g_upstream (dout g u : ℝ) :
    deriv (fun x => dout * swigluOut x u) g = dgateKernel dout g u
theorem deriv_swiglu_u_upstream (dout g u : ℝ) :
    deriv (fun y => dout * swigluOut g y) u = dupKernel dout g u
```

Proof structure: `tanh' = 1 - tanh^2` is proved from `sinh`/`cosh` (`Real.hasDerivAt_sinh`,
`Real.hasDerivAt_cosh`, quotient rule, `Real.cosh_sq_sub_sinh_sq`). `sigmoid' = s(1-s)` is proved
with the inverse rule on `x ↦ 1 + exp(-x)`. The two kernel formulas are then obtained by the product
rule (`HasDerivAt.mul`, `.const_mul`) and `congr_deriv`.

Axiom audit (`lake env lean CheckAxioms.lean`):

```
'HaloFormal.deriv_swiglu_g' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.deriv_swiglu_u' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.deriv_swiglu_g_upstream' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.deriv_swiglu_u_upstream' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.block_covered_once' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.program_covered_once' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.bsearch_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.program_partition' depends on axioms: [propext, Classical.choice, Quot.sound]
'HaloFormal.element_covered_once' depends on axioms: [propext, Classical.choice, Quot.sound]
```

`propext`, `Classical.choice`, `Quot.sound` are Lean's three standard axioms; nothing else.

## Part 2: Multi-tensor AdamW partition (Lean, proven)

Model, mirroring the documented host code and kernel: `blocks(n) = (n + 1023) / 1024`,
`progs(n) = (blocks(n) + 15) / 16`, `first(0) = 0`, `first(i+1) = first(i) + progs(i)`; program `q`
of a tensor steps block range `[q*16, min(q*16+16, blocks))`, i.e. element range
`[q*16384, (q+1)*16384)`.

Theorems (all fully proved):

```lean
theorem cover_unique (B P n e : Nat) (hB : 0 < B) (he : e < n) (hnP : n ≤ P * B) :
    ∃! q : Nat, q < P ∧ q * B ≤ e ∧ e < (q + 1) * B

theorem block_covered_once (n e : Nat) (_hn : 0 < n) (he : e < n) :
    ∃! b : Nat, b < (n + 1023) / 1024 ∧ b * 1024 ≤ e ∧ e < (b + 1) * 1024

theorem program_covered_once (n e : Nat) (_hn : 0 < n) (he : e < n) :
    ∃! q : Nat, q < ((n + 1023) / 1024 + 15) / 16 ∧
      q * 16384 ≤ e ∧ e < (q + 1) * 16384

theorem bsearchFuel_spec (F : Nat → Nat) (p : Nat) :
    ∀ fuel lo hi : Nat, hi - lo ≤ fuel →
      (∀ i, i < hi → F i < F (i + 1)) →
      F lo ≤ p → p < F hi → lo < hi →
      F (bsearchFuel F p fuel lo hi) ≤ p ∧
      p < F (bsearchFuel F p fuel lo hi + 1) ∧
      bsearchFuel F p fuel lo hi < hi

theorem bsearch_spec (F : Nat → Nat) (p lo hi : Nat)
    (hstep : ∀ i, i < hi → F i < F (i + 1))
    (hlo : F lo ≤ p) (hhi : p < F hi) (hlohi : lo < hi) :
    F (bsearch F p lo hi) ≤ p ∧ p < F (bsearch F p lo hi + 1) ∧ bsearch F p lo hi < hi

theorem program_partition (S : Nat → Nat) (n : Nat) (hS : ∀ i, i < n → 0 < S i) :
    ∀ p : Nat, p < firsts S n →
      ∃! iq : Nat × Nat,
        iq.1 < n ∧ iq.2 < progsOf (S iq.1) ∧ firsts S iq.1 + iq.2 = p

theorem element_covered_once (S : Nat → Nat) (n i e : Nat)
    (hS : ∀ k, k < n → 0 < S k) (hi : i < n) (he : e < S i) :
    ∃! p : Nat,
      p < firsts S n ∧
      firsts S i ≤ p ∧ p < firsts S (i + 1) ∧
      (p - firsts S i) * 16384 ≤ e ∧ e < (p - firsts S i + 1) * 16384
```

Meaning: (i) every element of every tensor lies in exactly one 1024-element block and exactly one
16-block program; (ii) the fuel-driven binary search over the strictly increasing first-program
table returns the unique slot with `first i ≤ p < first (i+1)`; (iii) every flat program id
`p < first(n)` belongs to exactly one tensor at exactly one local program; (iv) every element of
every tensor is covered by exactly one flat program id. No element skipped, no element stepped
twice. The 240-tensor launch fits one 256-entry launch table; the 256 cap itself is host-side
bookkeeping outside the proven arithmetic.

Domain note: the proofs are about the arithmetic model above. That this model is exactly what the
Triton host and kernel compute is established by code inspection and the recorded A/B runs, not by
machine-checked refinement.

## Part 3: TLA+ launch/step state machine (TLC, checked)

`tla/MultiTensorAdamW.tla` models tensors, blocks, programs, the monotone `First` table, the
spec-level slot lookup `CHOOSE t : First[t] <= p < First[t] + Progs[t]`, and a `Step(p)` action that
marks every block in `Covers(p)`. `BinarySearchOK` asserts every flat program id has exactly one
owning tensor; `Partition` asserts every block is in exactly one program's range; `CountBound`
asserts no block is ever stepped twice; `AllStepped` asserts that on termination every block has
count exactly 1.

Concrete instance: 4 tensors with 1, 17, 33, 5 blocks (56 blocks, 7 programs),
`First = [t1|->0, t2|->1, t3|->3, t4|->6]`.

Command:

```
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -config MultiTensorAdamWMC.cfg MultiTensorAdamWMC.tla
```

Tail:

```
Model checking completed. No error has been found.
449 states generated, 128 distinct states found, 0 states left on queue.
The depth of the complete state graph search is 8.
```

`BinarySearchOK` and `Partition` are constant-level and TLC reports both evaluate to TRUE;
`CountBound` and `AllStepped` are checked in every one of the 128 reachable states.
`CHECK_DEADLOCK FALSE` is set because `done = Programs` is the intended terminal state.

## Part 4: TensorLean feasibility verdict

Inspected: `TensorLean` at `6d255d5d`, proofs submodule at `948dc9e9`. TensorLean verifies PTX:
given a tensor-level `Spec.KernelSpec` (a pure `f_math`/`f_machine` with a precondition `Pre`), it
proves data-race freedom, termination, structural safety, concrete PTX correspondence, functional
correctness, and floating-point tolerance for the compiled kernel.

Triton support: yes in principle, and explicitly designed for. The spec DSL models Triton builtins
(`triton.cdiv` in `Spec/TensorOps/Indexing.lean`, Triton's Philox RNG in `Spec/TensorOps/Random.lean`,
`triton.next_power_of_2` in `Spec/Lowering/Layout.lean`), and `Spec/Lowering/Binding.lean` documents
that "a Triton kernel is its one entry" when binding a spec to PTX. The project reports found bugs in
Triton, TileLang and TileOPs kernels, so Triton-compiled PTX is within its verification envelope.

Existing GLU/SwiGLU/CE spec: none. `Spec/TensorOps` contains Indexing, Linalg, NN (rotary
embeddings only), Pointwise, Random, Reduction, Sorting, Tensor; no sigmoid/tanh/silu/swiglu/GELU or
cross-entropy op exists. The shipped kernel specs cover only FlashAttention-2/3/4 and DeepGEMM
(24 kernels, 169 verified instances, 33 bug disproofs). We would have to write the SwiGLU spec
(`f_math` over `Tensor`, plus `Pre`) ourselves.

Exact command sequence to verify one existing spec (from `proofs/README.md`):

```
git clone --recurse-submodules https://github.com/TensorLean/TensorLean.git
cd TensorLean
lake -d lean exe cache get
lake -d proofs build FA2.flash_bwd_convert_dq_kernel.sm90_0a3cf1ea0b.Goal
python3 proofs/tools/verify.py --build
```

What we ran here: the proofs submodule cloned (948dc9e9, 5.6 GB), elan installed Lean v4.34.1,
`lake update` fetched mathlib v4.34.1 and lean-smt with its cache (8908 files), `lake exe cache get`
reported everything cached, and the README's single-Goal build command completed inside a 12-minute
cap:

```
lake -d proofs build FA2.flash_bwd_convert_dq_kernel.sm90_0a3cf1ea0b.Goal
info: ... FA_2.flash_bwd_convert_dq_kernel.«0a3cf1ea0b».Numerics.write_fits :
  PtxSem.Symbolic.Reconstruct.Numerics.KernelNumericsSummary.WriteErrorsFit ...
Build completed successfully (2849 jobs).
```

So one shipped, fully verified kernel instance rebuilds and type-checks from the clean clone here.
The release-boundary check also passes:

```
python3 proofs/tools/verify.py
Found 169 Goal.lean and 33 BugDisproof.lean modules.
Static verification PASSED (0 forbidden imports/tokens, 0 unresolved local imports, 0 broken include_str).
```

Blocker and cost: the heavy lifting is not in the public repo. The public per-instance proofs are
~35 lines of `#check`s over generated modules; the proof bodies live in generated artifacts
(`proofs/Lowered`, 4.4 MB for the shipped kernels) produced by a pipeline that is not in this
repository. `proofs/tools/verify.py` only checks the release boundary (no `sorry`/`admit`/`Check`/`Smt`
tokens, import resolution) and optionally builds. Building the framework is a mathlib + lean-smt +
PTX-semantics compile on its own pinned toolchain.

Verdict: TensorLean is a credible long-term track for the Triton kernels, but it is not a
one-day add-on for the competition. Verifying the Inkling SwiGLU backward would require writing a
new KernelSpec, compiling the Triton kernel to PTX, binding entry and constexprs, and producing the
six proof bundles per SM target. Without the generation pipeline, the effort is weeks of proof
engineering; with it, it is days per kernel. For the Dec 2026 submission the Lean derivative
theorems plus the recorded numerical parity tests are the defensible evidence; TensorLean should be
scheduled as post-competition work.

## Writeup section (paste-ready)

> We machine-checked the mathematical core of both kernel claims in Lean 4 (mathlib). First, the
> eager softcapped SwiGLU output `(4 tanh(g/4)) sigmoid(g) (25 tanh(u/25))` has partial derivatives
> exactly equal to the two formulas the Triton backward computes, at unit and at arbitrary upstream
> gradient (`HaloFormal.deriv_swiglu_g`, `deriv_swiglu_u`, `deriv_swiglu_g_upstream`,
> `deriv_swiglu_u_upstream`), proved over the reals with only Lean's three standard axioms. Second,
> for any table of tensors with positive element counts, the 1024-element block partition, the
> 16-block program partition, the binary search over the monotone first-program table, and the flat
> program assignment are all proved to cover every element exactly once
> (`HaloFormal.program_partition`, `HaloFormal.element_covered_once`), and a TLA+ model of the
> launch/step state machine passes TLC with no block skipped or stepped twice. These are proofs
> about the real-valued math and the index arithmetic; the floating-point behaviour of the Triton
> kernels and their bit-level parity with the eager reference remain verified by the recorded loss
> and gradient tests, not by the proof assistant.

## Reproduce

```
export ELAN_HOME=/tmp/halo-formal/.elan PATH=/tmp/halo-formal/.elan/bin:$PATH
cd /tmp/halo-formal/lean-mathlib && lake build
lake env lean CheckAxioms.lean
cd /tmp/halo-formal/tla && java -cp ../tla2tools.jar tlc2.TLC -config MultiTensorAdamWMC.cfg MultiTensorAdamWMC.tla
```
