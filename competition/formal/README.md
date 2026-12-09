# Formal verification of the opt-inkling kernel claims

Two machine-checked artifacts accompany the measured result. They cover the mathematics and the index
arithmetic, not the floating-point behaviour of the Triton kernels; the recorded loss, gradient and
bitwise parity runs remain the evidence for that layer. `REPORT.md` has the full inventory and proofs.

## Lean 4: the softcapped SwiGLU backward is the derivative

`lean/LeanMathlib/SwigluDeriv.lean` defines the eager output over the reals,

```
swigluOut g u = (tanh(g/4)*4) * sigmoid(g) * (tanh(u/25)*25)
```

and proves that the two formulas the Triton backward computes are its partial derivatives, at unit and
at an arbitrary upstream gradient:

```
HaloFormal.deriv_swiglu_g
HaloFormal.deriv_swiglu_u
HaloFormal.deriv_swiglu_g_upstream
HaloFormal.deriv_swiglu_u_upstream
```

No `sorry`, `admit` or new axiom; `CheckAxioms.lean` shows only Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`).

```
cd competition/formal/lean
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

## Lean 4: the multi-tensor AdamW step covers every element exactly once

`MultiTensor.lean` and `Partition.lean` model the host arithmetic: 1,024-element blocks, 16-block
programs, the monotone first-program table, and the binary search over it. Proved theorems:

```
HaloFormal.cover_unique
HaloFormal.block_covered_once
HaloFormal.program_covered_once
HaloFormal.bsearch_spec
HaloFormal.program_partition
HaloFormal.element_covered_once
```

Meaning: every element of every tensor lies in exactly one block and exactly one program, the binary
search returns the unique owning slot, and the flat program assignment skips no element and steps none
twice. The 240-adapter step fits one 256-entry launch table; the cap itself is host bookkeeping outside
the arithmetic.

## TLA+: the launch/step state machine

`tla/MultiTensorAdamW.tla` models tensors, blocks, programs and a `Step(p)` action; the concrete
instance is 4 tensors and 56 blocks. TLC checks `CountBound` (no block stepped twice) and `AllStepped`
(none skipped) in every reachable state.

```
cd competition/formal/tla
curl -L -o tla2tools.jar https://github.com/tlaplus/tlaplus/releases/latest/download/tla2tools.jar
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -config MultiTensorAdamWMC.cfg MultiTensorAdamWMC.tla
```

Result: 449 states generated, 128 distinct, no error.

## TensorLean: inspected, not claimed

TensorLean (`https://github.com/TensorLean/TensorLean`, commit `6d255d5d`) verifies PTX against a
tensor-level `KernelSpec`; Triton is in scope. Its shipped specs cover FlashAttention-2/3/4 and
DeepGEMM only. There is no GLU, SwiGLU, sigmoid, tanh or cross-entropy spec, and the public proofs are
thin `#check` bundles over generated artifacts whose generation pipeline is not in the repository.
Verifying this kernel would need a new `KernelSpec`, a PTX compile, entry/constexpr binding, and six
proof bundles per SM target. We rebuilt one shipped FA2 goal and passed the release-boundary check to
confirm the tool works, but we do not claim TensorLean verification of our kernel; it is post-competition
work. This report names that boundary rather than blurring it.
