# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): Halo's `inkling2-mini-sft-lora-1gpu` reference config; the participant package supplies no measured reference row
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Mini has a 200,058-token unpadded vocabulary and a 30.0 tanh logit softcap. Its stock head builds the full `[tokens x 200058]` plane, casts it to fp32, applies the softcap, and only then computes cross entropy.

Halo's Liger applier previously dropped `fused_linear_cross_entropy` for `inkling2_loop`: the family spec declared no causal-LM head, so the request was logged as unsupported and the run trained with the native head. The earlier 1.03x at 4,096 tokens was the native RMSNorm kernel, not a fused loss.

The patch adds a hidden-state fused path. `halo/model_loading/liger/cross_entropy.py` now sends a head with a softcap or vocabulary cut through `fused_head_ce_sum`, which applies both inside Liger's fused linear cross-entropy. `halo/model_loading/liger/family_specs.py` declares the four Inkling 2 head classes: `Inkling2ForCausalLM`, `Inkling2ForConditionalGeneration`, `Inkling2LoopForCausalLM` and `Inkling2LoopForConditionalGeneration`. `HeadTransform.project` can upcast before the logit scale and softcap, matching the family's own head order on the unfused branch. The change is reusable for any family with a declared softcap or vocabulary cut, not just Inkling.

CPU tests cover the native-head loss and gradient parity for the text and composite Mini models, the vocabulary cut, the normalization, and the applier's offered flags. The GPU parity run at 4,096 tokens has native and fused loss both 2.099186420440674, peak 72.82 to 64.43 GiB, LoRA gradient cosine 0.9999546, and maximum absolute gradient delta 3.33e-05.

## Result

The required sweep is three repeats per side on one H200, LoRA r16 on attention, `inkling2_relative_flex`, gradient checkpointing, exact-length FineWeb-Edu rows, and four optimizer steps per launch.

- Batch 1: 0.9971x, 1.0260x, 1.0344x, 1.0464x and 0.9882x at 1k, 2k, 4k, 8k and 16k; both sides OOM at 32k.
- Largest batch the base fits: 1.0484x at 1k x16, 1.0467x at 2k x8, 1.0478x at 4k x4 and 1.0440x at 8k x2; both sides OOM at 16k x2.
- The nine defined required points give a geometric mean of 1.0308x.
- Additional three-repeat probes give 1.0458x at 1k x8, 1.0422x at 2k x4 and 1.0461x at 4k x2. Including them, the twelve defined speedups give 1.0342x.
- Peak allocation at 16,384 tokens falls from 131.30 to 95.62 GiB, a 35.68 GiB reduction.
- At 1,024 x20 the base is OOM while the fused head completes at 7.2167 s and 107.20 GiB.

The 16,384-token batch-1 point is a 1.2% slowdown on the steady launches: 5.8450 s head against 5.9150 s base. The raw all-launch mean is 0.9658x, but the required three-repeat protocol discards the first launch on each side. The base already fits at 131.30 GiB, and at that shape the fused kernel costs more time than the plane it removes. It is reported rather than omitted. The model's routed-expert and looped-layer step dominates, so the win is 1.0260x to 1.0484x at the other defined points, not a 30B-style head-dominated gain.

## How to reproduce

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 1 --attn sdpa \
  --config examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml \
  --data competition/data/inkling-fineweb-1048576 \
  --data-rel competition/data/inkling-fineweb-1048576
```

The harness runs inside the Halo 1.3.0 Hopper image, materializes the base and head trees from Git, copies the same recipe and token slice into both, pins each launch's `PYTHONPATH` to its own tree, and runs paired launches. It downloads only public models and data and installs nothing. Per-launch records are in `competition/results/inkling-s*.json`; the parity record is `competition/results/inkling-parity-4096.json`.

## What it builds on

- thinkingmachines/Inkling-2-Mini
- Liger Kernel 0.8.4 fused linear cross-entropy with softcap
- Halo 1.3.0 competition branch, `inkling2-mini-sft-lora-1gpu` reference config
- HuggingFaceFW/fineweb-edu sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

## Limits

One GPU type is measured: H200. The 16,384-token batch-1 point is slower on the fused side; the fused path's benefit there is memory, not time. Both sides run out of memory at 32,768 tokens batch 1 and at 16,384 tokens with batch 2, and at 2k batch 16, 4k batch 8 and 8k batch 4. The 1,024 batch-20 point is head-only because the base OOMs. The largest batch was probed upward until it failed at 1k x20, 2k x16, 4k x8 and 8k x4.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
