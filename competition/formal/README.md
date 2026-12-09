# Formal verification of the Nemotron Mamba scan

Two machine-checked artifacts accompany the measured fused-scan result. They cover the scan algebra and
the document partition, not the Triton bit-level behaviour; the recorded output, gradient and loss-parity
runs remain the evidence for that layer.

## Lean 4

`lean/LeanMathlib/MambaScan.lean` proves:

```
HaloFormal.scanState_append
HaloFormal.scanEmit_append
HaloFormal.scanChunksPair_flatten
HaloFormal.scanDocuments_independent
HaloFormal.scanDocuments_flatten_length
HaloFormal.flatten_splitDocuments
```

Chunked state carry equals the sequential scan, each document depends only on itself and starts from
zero, and a length split whose lengths sum to the row length reconstructs the row exactly.

```bash
cd competition/formal/lean
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

## TLA+

`tla/MambaScanDocuments.tla` and `MambaScanDocumentsMC.tla`/`.cfg` model two documents with four tokens
each. TLC checks per-document state isolation, no duplicate emission, no skipped processed token, no
extra token, and full emission at termination.

```bash
cd competition/formal/tla
curl -L -o tla2tools.jar https://github.com/tlaplus/tlaplus/releases/latest/download/tla2tools.jar
java -cp tla2tools.jar tlc2.TLC -config MambaScanDocumentsMC.cfg MambaScanDocumentsMC.tla
```

Result: 251 states generated, 251 distinct, no error. The Lean build completed successfully and the
axiom audit prints only Lean's three standard axioms.

## TensorLean

TensorLean is inspected as a long-term route for PTX-level verification, but it is not claimed for this
kernel family: its public specs cover FlashAttention-2/3/4 and DeepGEMM, and its public proofs are thin
`#check` bundles over generated artifacts whose generation pipeline is not in the repository. The Lean
algebra and TLA+ state machine above are the formal evidence this entry ships.
