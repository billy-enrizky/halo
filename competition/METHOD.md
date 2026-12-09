# What Halo did not have before: Nemotron 3.5 Lightning

Two findings, each with the measurement behind it and the place in Halo it belongs. Every number is held by a
record under `competition/results/`, measured on 8x H200.

## 1. The Mamba selective scan belongs in one fused kernel

**The finding.** The reference selective scan is a chain of elementwise kernels. A torch-profiler capture of the
unpatched 8,192-token step measured 516.39 ms of 3,064.29 ms of step kernel time in the scan, 16.85 percent,
with 76 percent of that scan in elementwise work. A fused Triton SSD scan replaces the chain for single-document
rows, and the grouped scan stays for packed multi-document rows, where the kernel has no tested segment boundary.

**The measurement.** The one-block probe matches the reference within output relative L2 3.0e-3 and gradient
relative L2 2.5e-4 to 6.7e-3. The chunk-64 full-step A/B measured 1.0399x at 8,192 tokens batch 1 and 1.0328x
at batch 6. With the fused scan alone, the eleven-point sweep measured a geometric mean of 1.4053x from 6,559.3
to 9,217.9 tokens/s/GPU. Records: `nemotron-layer-profile.json`, `nemotron-chunk64-ab.json`,
`nemotron-fused-scan-8k-ab.json`, `nemotron-fused-scan-sweep.json`.

**Where it lives.** `halo/kernels/nemotron_scan.py` (the `fused_ssd_scan` entry point), `halo/kernels/mamba_ssm/`
(vendored Apache-2.0 Triton kernels) and `halo/models/families/nemotron_h.py` (the single-document route).
`HALO_NEMOTRON_FUSED_SCAN=0` restores the reference path.

## 2. Recompute is a shape lever

**The finding.** At batch 1 the block activations fit, so reentrant checkpointing replays work the step does not
need to replay. A layer class attribute, `_halo_gc_max_tokens`, skips reentrant checkpointing when its block
call is at most 8,192 tokens. The largest batches keep checkpointing, where the activations do not fit.

**The measurement.** Same-job batch-1 A/Bs on code commit `4c245ee1`: 2,593.5 to 3,350.1 tokens/s/GPU at 1k
(1.2917x), 4,408.5 to 5,667.8 at 2k (1.2856x), 6,727.1 to 11,576.7 at 4k (1.7209x) and 7,293.3 to 14,438.1 at
8k (1.9796x). The 8,192-token batch-1 peak is 76.56 GiB allocated against 22.76 GiB base, so it is a
memory-for-time trade. Records: `nemotron-gc-ab-1k8k.json`, `nemotron-gc-ab-2k4k.json`,
`nemotron-gc-probe.json`.

**Where it lives.** `halo/models/gradient_checkpointing.py` reads the attribute, and
`halo/models/families/nemotron_h.py` sets it (`HALO_NEMOTRON_GC_MAX_TOKENS=0` disables it).

## 3. The scan chunk is a tuned shape, not a default

**The finding.** A chunk 64/128/256 probe at the official shapes kept 128 as the default. With the fused scan
and the shape-aware recompute policy together, the composite eleven-point record is **1.5428x**, from 6,451.9 to
9,954.2 tokens/s/GPU. Record: `nemotron-shape-policy-sweep.json`.

## Formal checks

Lean 4 proves the chunk composition, state carry, document independence and length-split reconstruction of the
scan (`competition/formal/lean/LeanMathlib/MambaScan.lean`, 18,359 jobs, only the three standard axioms). TLA+
checks the interleaved two-document state machine (251 states, no error). TensorLean was inspected but ships no
matching KernelSpec, so it is not claimed.
