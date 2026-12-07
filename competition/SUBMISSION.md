# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603, the 119B MoE Mistral Small 4
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-mistral

## The barrier, and the patch

Halo's Liger dispatch forces the fused loss off for a `mistral3` checkpoint. The wrapper's own head runs the
projection and cross entropy, while the fused loss patches `Mistral4ForCausalLM`, a class the wrapper never
instantiates. `halo/models/families/mistral3.py` replaces the wrapper's forward with one that scores the same
hidden states through `LigerForCausalLMLoss`. The tower's own Liger kernels and the stock cross entropy stay
with the Liger dispatch; the patch only adds the fused head. It is called from `apply_family_patches` when a
`mistral3` config's text tower is `mistral4`.

The recipe checkpoints the 119B activations (`gradient_checkpointing: true`, reentrant). Without it the 8,192
point OOMed both sides on one H200 node.

## Result

8x H200, EP8, LoRA r16, exact FineWeb-Edu rows, 4 optimizer steps per launch. The first launch of each point
is a compile warm-up and is excluded, as the reference kit discards its warm-ups. The harness does this by
default; `--keep-warmup` restores the raw all-launch mean. Each point is the mean of the remaining launches.

| Seq | Base | Fused wrapper | Gain |
| --- | --- | --- | --- |
| 1,024 | 3.3925 s | 3.3325 s | 1.018x |
| 2,048 | 3.5438 s | 3.2612 s | 1.087x |
| 4,096 | 3.8625 s | 3.6275 s | 1.065x |
| 8,192 | 5.5488 s | 5.1738 s | 1.072x |
| 16,384 | 10.6088 s | 10.3413 s | 1.026x |
| 32,768 | OOM | 29.4625 s | memory win |

The five batch-1 ratios give **1.0532x**. The largest-batch points add:

| Seq, batch | Base | Fused wrapper | Gain |
| --- | --- | --- | --- |
| 1,024 x8 | 5.8275 s | 5.7838 s | 1.008x |
| 2,048 x4 | 5.8350 s | 5.5188 s | 1.057x |
| 4,096 x2 | 5.7038 s | 5.4775 s | 1.041x |
| 8,192 x2 | 11.0575 s | 10.7950 s | 1.024x |
| 16,384 x2 | OOM | 29.6750 s | memory win |
| 32,768 x2 | OOM | OOM | neither fits |

Geometric mean over the nine defined ratios: **1.0439x**. The 16,384x2 and 32,768 batch-1 points have no
ratio because the base OOMs and the fused head is the only side that fits. The 32,768x2 probe OOMs on both
sides. The loss moves less than 0.3%. At 1,024 tokens the base's
first launch reads 10.495 s against 3.35 and 3.435 on its next two launches; that warm-up is the difference
between this and a single 8k pair that read 2.6x.

The sweep covers the five batch-1 ratios from 1,024 to 16,384 tokens, the largest-batch points at 1,024x8,
2,048x4, 4,096x2 and 8,192x2, and the 16,384x2, 32,768 and 32,768x2 memory probes.

## How to reproduce

```bash
python competition/bench/compare_mistral.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 8 --attn sdpa \
  --config examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml \
  --data competition/data/mistral-fineweb-1048576 \
  --data-rel competition/data/mistral-fineweb-1048576
```

The same command with `--seq 16384` or `--seq 32768` produces the two new points; the 32k base OOMs and the
harness records the head-only step. The sweep ran the local BF16 conversion
(`scripts/before_training/convert_mistral4_bf16.py`). The submitted config uses the public
`axolotl-ai-co/Mistral-Small-4-119B-2603-BF16` dequant of the same FP8 release at revision `7918b06c`, which
is the same weights.

## Limitations

The five batch-1 ratios give 1.0532x and the nine defined ratios give 1.0439x, not 2.6x. The largest-batch
1,024x8 point is only 1.008x; the 2,048x4, 4,096x2 and 8,192x2 points are 1.057x, 1.041x and 1.024x. The
logits plane is a small part of a 119B step; the win is the stock wrapper head and its cross-entropy chain.
The 16,384x2 and 32,768 batch-1 bases OOM while the heads fit; the 32,768x2 probe OOMs on both sides. The
sweep ran on the local conversion and the rerun uses the public dequant. One GPU type, one seed, a 4-step
launch.
