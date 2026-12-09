# Nemotron fused scan: formal verification report

Date: 2026-12-09. All artifacts are committed under `competition/formal/`.

Scope: the algebra and document partition around the fused Triton selective scan submitted on
`opt-nemotron`. This is not a bit-level proof of the Triton or PTX implementation; the recorded output,
gradient and loss-parity runs cover that layer.

## Lean 4: chunk composition and document isolation

`lean/LeanMathlib/MambaScan.lean` models one scalar state coordinate of the selective scan. A step is
`(a,b,c,d)`, with `s' = a*s + b` and emitted value `y = c*s' + d`; a vector is the same argument applied
pointwise. The following are proved over the reals:

```
HaloFormal.scanState_append
HaloFormal.scanEmit_append
HaloFormal.scanChunksPair_flatten
HaloFormal.scanDocuments_independent
HaloFormal.scanDocuments_flatten_length
HaloFormal.flatten_splitDocuments
```

Meaning:

- running two step sequences is running the first, then the second from its carried state;
- emitted values concatenate in the same order;
- a chunked scan that carries each chunk's final state and appends its outputs equals the sequential
  scan of the concatenated steps;
- each document's output depends only on that document and starts from state zero;
- a length split whose lengths sum to the row length reconstructs the row exactly, so document
  splitting neither drops nor duplicates a token.

No `sorry`, `admit` or new axiom. `CheckAxioms.lean` prints only Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`).

Command:

```bash
cd competition/formal/lean
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

The build completed successfully (18,359 jobs). The axiom audit covers every theorem above.

## TLA+: the interleaved per-document state machine

`tla/MambaScanDocuments.tla` models a finite set of documents, a per-document processed prefix and state,
and an emitted sequence. `MambaScanDocumentsMC.tla` instantiates two documents with four tokens each.

TLC checks:

- `StateIsolation`: every document's state equals its own recurrence, never a neighbour's;
- `EmittedUnique`: no token is emitted twice;
- `EmittedPrefix`: every processed token of every document is emitted;
- `NoExtra`: no token outside a document's processed prefix is emitted;
- `AllEmitted`: at termination every token of every document is emitted.

Command:

```bash
cd competition/formal/tla
curl -L -o tla2tools.jar https://github.com/tlaplus/tlaplus/releases/latest/download/tla2tools.jar
java -cp tla2tools.jar tlc2.TLC -config MambaScanDocumentsMC.cfg MambaScanDocumentsMC.tla
```

Observed result:

```
Model checking completed. No error has been found.
251 states generated, 251 distinct states found, 0 states left on queue.
The depth of the complete state graph search is 9.
```

## TensorLean boundary

TensorLean verifies PTX against a tensor-level `KernelSpec`. Triton is in scope, but the public release
ships specs for FlashAttention-2/3/4 and DeepGEMM only; it has no selective-scan spec and its proof bodies
need a generation pipeline that is not in the public repository. We did not claim TensorLean
verification of this kernel. The Lean and TLA+ artifacts above cover the scan algebra, state carry and
document partition; the recorded numerical parity runs cover the implementation.

## What is not proved

- The Triton kernel's floating-point error bound and bit-level equivalence to the reference.
- The PTX data-race and termination properties.
- The host-to-kernel refinement from the Python `fused_chunk_scan` call to the scalar model.

Those gaps are named rather than blurred. The implemented path is accepted only after its output,
gradient and full-step loss parity records pass.
