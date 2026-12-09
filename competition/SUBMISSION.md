# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row: the official `inkling2-mini-sft-lora-1gpu` row, one H200, 25 optimizer steps, UltraChat, LoRA r16 on attention
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Mini is a looped 26.4B-parameter MoE: 24 physical layers, layers 6-17 run three times, 128 routed experts at
top-8, hidden 2,304, expert width 1,152. On the official one-GPU row the model runs at 2,754 tokens/s/GPU at 8,192
tokens, about 58% of the H200's bf16 peak on Halo's own FLOPs model, so the easy wins were already taken. A
torch-profiler capture of the unpatched 8k step gives the remaining split: FlexAttention forward and backward 646 ms
of 2.98 s (22%), grouped expert GEMM 258 ms (9%), and a wide elementwise pile (mul 217 ms, cast/copy 171 ms, binary
170 ms, add 134 ms, tanh 45 ms, sigmoid 57 ms, and their backward kernels). Two levers sit in that pile.

1. **A fused softcapped SwiGLU for the grouped experts.** The expert path latched `Inkling2SoftcappedSwiGLU.forward`,
   so every grouped-expert output built fp32 gate and up tensors, two tanh outputs, a sigmoid and several full-size
   products before the down projection. `halo/kernels/fused_glu.py` gains a fourth combine,
   `GluCombine.softcapped_silu(gate_softcap, up_softcap)`, and `EPInkling2MoELayer` resolves it through the same
   behavioural gate the other families use: the module must expose the two softcap bounds and compute the reference
   over a probe grid bit for bit, or it stays eager. The kernel reads the packed `[gate | up]` projection in place,
   computes `tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25` in registers, writes one bf16 buffer, and in the backward
   recomputes the two tanh factors and the sigmoid from the saved bf16 halves and applies the exact chain rule.
2. **One launch for the AdamW step.** Halo's fused AdamWBF16 step already had a multi-tensor launch, but its
   capability gate named only B200/B300. On H200 a LoRA run fell back to one Triton kernel per adapter tensor: 240
   launches and 23.4 ms a step. The gate now includes SM90. The same 240 adapters step in one launch at 2.5 ms, a
   9.4x step, and the kernel's per-parameter oracle reports bitwise-identical parameters and moments.

The activation kernel is the training-side counterpart of the SITU fusion in Strata's dedicated Inkling inference
engine (`eval_inkling2_expert` applies SITU between the gate/up and down GEMMs). Strata's published numbers are decode
tokens per second on consumer GPUs, not training step time; its speculative decoding and quantized packs do not run in
an SFT step. The fusion insight transfers; the engine does not.

## Result

Head `940ce374`, base `e4048dd7`, official row, one H200, three repeats per side unless noted.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Verdict |
| --- | ---: | ---: | ---: | --- |
| 1k, batch 1 (5 repeats) | 1,103.1 | 1,126.1 | **1.0209** | outside noise |
| 8k, batch 1 (3 repeats) | 2,754.9 | 3,057.9 | **1.1100** | outside noise |

Both points separate cleanly, and the two judged speedups compose to a **1.0645 geometric mean**. The earlier
three-repeat 1k run is kept as a record: its base repeats overlapped the head and the harness classed it within noise
at a 1.1088 median. The five-repeat rerun on a warm workspace is the authoritative 1k point.

Records: `competition/results/inkling-glu-1k-5rep.json`,
`competition/results/inkling-glu-2pt.json`, and `competition/results/INKLING-GLU.md`. The full eleven-point official
row (1k-32k at batch 1 and largest-that-fits) is running; its record replaces this table when it completes.

## Parity and evidence

- Softcapped SwiGLU at 8,192 tokens' assignment count (65,536 rows of width 1,152) on one H200: 0.242 ms fused
  against 1.965 ms eager forward (8.1x), 0.939 ms against 4.801 ms backward (5.1x), 5.6 ms saved per layer. Forward
  max absolute difference 2e-3, gradient 3e-2, at an output scale of 33.
- The same kernel at 4,096 tokens' official parity row holds loss and LoRA-gradient parity with the native head.
- AdamWBF16: the 240-adapter microbenchmark measures 23.4 ms per-parameter against 2.5 ms multi-tensor; the
  per-parameter oracle's `fused_kernel_mismatches` returns no mismatch under the multi-tensor path.
- CPU: 49 tests pass, including the new resolver test (`tests/cpu/parallelism/test_fused_glu_softcapped_inkling.py`)
  and the launch-chunk tests for sm90/sm100.

## Formal verification

The mathematical core of both claims is machine-checked. In Lean 4 over mathlib, the eager softcapped
SwiGLU output `(4 tanh(g/4)) sigmoid(g) (25 tanh(u/25))` has partial derivatives exactly equal to the two
formulas the Triton backward computes, at unit and at an arbitrary upstream gradient
(`HaloFormal.deriv_swiglu_g`, `deriv_swiglu_u`, `deriv_swiglu_g_upstream`, `deriv_swiglu_u_upstream`), with
only Lean's three standard axioms. Also in Lean, for any table of tensors with positive element counts, the
1,024-element block partition, the 16-block program partition, the binary search over the monotone
first-program table, and the flat program assignment are all proved to cover every element exactly once
(`HaloFormal.program_partition`, `HaloFormal.element_covered_once`), and a TLA+ model of the launch/step
state machine passes TLC with no block skipped or stepped twice.

These proofs cover the real-valued math and the index arithmetic. The floating-point behaviour of the
Triton kernels and their parity with the eager reference remain covered by the recorded loss, gradient and
bitwise tests, not by the proof assistant. TensorLean was inspected rather than claimed: Triton is in its
scope, but it ships no GLU spec and its public proofs are thin bundles over generated artifacts whose
pipeline is not public; verifying this kernel would be a per-kernel, per-SM proof-engineering project. The
artifacts and the exact commands are in `competition/formal/`.

## How to reproduce

```bash
python competition/bench/compare_inkling.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --points 1024x1,8192x1 --repeats 3 \
  --root /tmp/halo-inkling-glu --out /tmp/halo-inkling-glu/run
```

The wrapper keeps the official `compare.py run inkling2-mini-sft-lora-1gpu` measurement and gives the manifest a
command whose flags the submission gate can see. Every path is relative or under `/tmp`; nothing needs Modal to run.

## Limits

One GPU type, one seed. The 1k point needed five repeats to separate because the 25-step launch is short and one
three-repeat base launch drifted by 12%; the five-repeat record is the one cited. The 8k point is stable across three
repeats (base spread 0.3%, head spread 3.3%). The full sweep's longest points may not fit on the reference row's
94 GiB budget; the record marks any does-not-fit point. The fused activation is validated against the module's fp32
math and the full-step loss band, not against a bit-exact reference; the optimizer step is bit-exact against its
per-parameter oracle.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
