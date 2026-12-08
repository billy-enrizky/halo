# Inkling-2-Mini: a fused softcapped head for a 200k-vocabulary looped model

## The problem

Inkling-2-Mini has a 200,058-token unpadded vocabulary and a 30.0 tanh logit softcap. Its stock head builds the full `[tokens x 200058]` plane, casts it to fp32, applies the softcap, and only then computes cross entropy. At long sequence lengths that plane and its softcap temporaries dominate the head.

Halo's Liger applier previously dropped `fused_linear_cross_entropy` for `inkling2_loop`: the family spec declared no causal-LM head, so the request was logged as unsupported and the run trained with the native head. The earlier 1.03x at 4,096 tokens was the native RMSNorm kernel, not a fused loss.

## The change

`halo/model_loading/liger/cross_entropy.py` now sends a head with a softcap or vocabulary cut through `fused_head_ce_sum`, which applies both inside Liger's fused linear cross-entropy. `halo/model_loading/liger/family_specs.py` declares the four Inkling 2 head classes: `Inkling2ForCausalLM`, `Inkling2ForConditionalGeneration`, `Inkling2LoopForCausalLM` and `Inkling2LoopForConditionalGeneration`. `HeadTransform.project` can upcast before the logit scale and softcap, matching the family's own head order on the unfused branch.

The change is reusable for any family with a declared softcap or vocabulary cut, not just Inkling. CPU tests cover the native-head loss and gradient parity for the text and composite Mini models, the vocabulary cut, the normalization, and the applier's offered flags. The GPU parity run at 4,096 tokens has native and fused loss both 2.099186420440674, peak 72.82 to 64.43 GiB, LoRA gradient cosine 0.9999546, and maximum absolute gradient delta 3.33e-05.

## Measurement

Three repeats per side on one H200, LoRA r16 on attention, `inkling2_relative_flex`, gradient checkpointing, exact-length FineWeb-Edu rows, and four optimizer steps per launch.

| Shape | Base seconds | Fused seconds | Speedup |
| --- | ---: | ---: | ---: |
| 1k, batch 1 | 1.1500 | 1.1533 | 0.9971x |
| 2k, batch 1 | 1.3133 | 1.2800 | 1.0260x |
| 4k, batch 1 | 1.7033 | 1.6467 | 1.0344x |
| 8k, batch 1 | 3.0800 | 2.9433 | 1.0464x |
| 16k, batch 1 | 5.9150 | 5.8450 | 0.9882x |
| 1k, batch 16 | 5.6300 | 5.3700 | 1.0484x |
| 2k, batch 8 | 5.7533 | 5.4967 | 1.0467x |
| 4k, batch 4 | 5.7733 | 5.5100 | 1.0478x |
| 8k, batch 2 | 6.0133 | 5.7600 | 1.0440x |

The nine defined points give a geometric mean of 1.0308x. Additional three-repeat probes give 1.0458x at 1k batch 8, 1.0422x at 2k batch 4 and 1.0461x at 4k batch 2; including them, the twelve defined speedups give 1.0342x.

Peak allocation at 16,384 tokens falls from 131.30 to 95.62 GiB, a 35.68 GiB reduction. At 1,024 batch 20 the base is OOM while the fused head completes at 7.2167 s and 107.20 GiB. Both sides are OOM at 32,768 tokens batch 1 and at 16,384 tokens batch 2, and at 2k batch 16, 4k batch 8 and 8k batch 4. There is no head-only result at 16k batch 2 or 32k batch 2.

## Why the gain is modest

The 16,384-token batch-1 point is a 1.2% slowdown on the steady launches: 5.8450 s head against 5.9150 s base. The raw all-launch mean is 0.9658x, but the required three-repeat protocol discards the first launch on each side. The base already fits at 131.30 GiB, and at that shape the fused kernel costs more time than the plane it removes. It is reported rather than omitted. The model's routed-expert and looped-layer step dominates, so the win is 1.0260x to 1.0484x at the other defined points, not a 30B-dense-style head-dominated gain.

## Reproduce

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 1 --attn sdpa \
  --config examples/sft/inkling2/inkling2-mini-fineweb-lora.yaml \
  --data competition/data/inkling-fineweb-1048576 \
  --data-rel competition/data/inkling-fineweb-1048576
```

The harness runs inside the Halo 1.3.0 Hopper image, materializes the base and head trees from Git, copies the same recipe and token slice into both, pins each launch's `PYTHONPATH` to its own tree, and runs paired launches. It downloads only public models and data and installs nothing. Per-launch records are in `competition/results/inkling-s*.json`; the parity record is `competition/results/inkling-parity-4096.json`.

## Limits

One GPU type is measured: H200. The 16,384-token batch-1 point is slower on the fused side; the fused path's benefit there is memory, not time. The model's expert and looped-layer compute dominates the step. The nine-point and twelve-point geometric means are reported separately because the extra probes are not part of the required nine. The largest batch was probed upward until it failed at 1k batch 20, 2k batch 16, 4k batch 8 and 8k batch 4.

## What Halo did not have before

A generic fused-head cross-entropy path that applies a declared softcap and vocabulary cut inside the kernel, declares the four Inkling 2 head classes, and ships CPU loss and gradient parity tests plus a GPU parity record. The path is not tied to Inkling: any family with a declared softcap or vocabulary cut can use it.
