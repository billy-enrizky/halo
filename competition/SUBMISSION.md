# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row: the official `inkling2-mini-sft-lora-1gpu` row, one H200, 25 optimizer steps, three repeats per side, UltraChat
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Inkling-2-Mini has a 200,058-token unpadded vocabulary and a 30.0 tanh logit softcap. Its stock head builds the full `[tokens x 200058]` plane, casts it to fp32, applies the softcap, and only then computes cross entropy.

Halo's Liger applier previously dropped `fused_linear_cross_entropy` for `inkling2_loop`: the family spec declared no causal-LM head, so the request was logged as unsupported and the run trained with the native head. The earlier 1.03x at 4,096 tokens was the native RMSNorm kernel, not a fused loss.

The patch adds a hidden-state fused path. `halo/model_loading/liger/cross_entropy.py` now sends a head with a softcap or vocabulary cut through `fused_head_ce_sum`, which applies both inside Liger's fused linear cross-entropy. `halo/model_loading/liger/family_specs.py` declares the four Inkling 2 head classes: `Inkling2ForCausalLM`, `Inkling2ForConditionalGeneration`, `Inkling2LoopForCausalLM` and `Inkling2LoopForConditionalGeneration`. `HeadTransform.project` can upcast before the logit scale and softcap, matching the family's own head order on the unfused branch. The change is reusable for any family with a declared softcap or vocabulary cut, not just Inkling.

CPU tests cover the native-head loss and gradient parity for the text and composite Mini models, the vocabulary cut, the normalization, and the applier's offered flags. The GPU parity run at 4,096 tokens has native and fused loss both 2.099186420440674, peak 72.82 to 64.43 GiB, LoRA gradient cosine 0.9999546, and maximum absolute gradient delta 3.33e-05.

## Result: the official row is flat

The official row is `inkling2-mini-sft-lora-1gpu`, one H200, 25 optimizer steps, three repeats per side, UltraChat, LoRA r16 on attention. Four batch-1 points were measured:

| Point | Base tokens/s/GPU | Fused tokens/s/GPU | Speedup |
| --- | ---: | ---: | ---: |
| 1k, batch 1 | 1196.0 | 1206.3 | 1.0086x |
| 2k, batch 1 | 2200.3 | 2213.8 | 1.0062x |
| 4k, batch 1 | 2682.9 | 2683.6 | 1.0002x |
| 8k, batch 1 | 2754.1 | 2757.2 | 1.0011x |

The geometric mean is 2099.9 to 2108.4 tokens/s/GPU, a 1.0040x ratio. `compare.py` reports **gain 1.0 with zero points outside noise** and `pass: true`. The official row shows no step-time win.

The largest-batch, 16k and 32k official points were not measured in this run. The custom harness's largest-batch ratios are not official numbers.

## The custom four-step harness is a negative

The branch was originally measured with `competition/bench/compare_muse.py`, four optimizer steps, and the FineWeb-Edu recipe. That harness reported 1.0335x over nine points, including 1.0464x at 8k batch 1. The official 25-step UltraChat row reports 1.0011x at the same 8k batch-1 shape, so the 1.0335x is a harness and data artifact, not a real step-time gain. It is recorded in `competition/results/INKLING-OFFICIAL.md` as a negative and is not cited as the track result.

The patch's real effect on the custom recipe is memory: at 16,384 tokens, peak allocation falls from 131.30 to 95.62 GiB, a 35.68 GiB reduction. That is a memory result, not a speed claim.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --points 1024x1,2048x1,4096x1,8192x1 --repeats 3 \
  --root /mnt/halo/inkling-official --out /mnt/halo/inkling-official/run
```

The official record is `competition/results/inkling-official-4pt.json`; the summary is `competition/results/INKLING-OFFICIAL.md`. The custom harness and its per-launch records remain in the branch as the negative result.

## What it builds on

- thinkingmachines/Inkling-2-Mini at revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
- Liger Kernel 0.8.4 fused linear cross-entropy with softcap
- Halo 1.3.0 competition branch, `inkling2-mini-sft-lora-1gpu` official reference row
- HuggingFaceH4/ultrachat_200k, the official row's dataset

## Limits

One GPU type, one seed, three repeats. The official row measures only the four batch-1 points; the largest-batch, 16k and 32k official points are not measured. The custom four-step FineWeb harness's 1.0335x is not reproducible on the official 25-step UltraChat row. The official result is flat, within noise: 1.0086x, 1.0062x, 1.0002x and 1.0011x, geometric mean 1.0040x, `compare.py` gain 1.0. The opt-inkling track has no credible first-place thesis on the official protocol and is recorded as a blocked/negative entry.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
