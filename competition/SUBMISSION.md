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
is a compile warm-up and is excluded, as the reference kit discards its warm-ups. Each point is the mean of
the remaining launches.

| Seq | Base | Fused wrapper | Gain |
| --- | --- | --- | --- |
| 1,024 | 3.3925 s | 3.3325 s | 1.018x |
| 2,048 | 3.5438 s | 3.2612 s | 1.087x |
| 4,096 | 3.8625 s | 3.6275 s | 1.065x |
| 8,192 | 5.5488 s | 5.1975 s | 1.068x |

Geometric mean over these four points: **1.0589x**. The loss moves less than 0.3%. At 1,024 tokens the base's
first launch reads 10.495 s against 3.35 and 3.435 on its next two launches; that warm-up is the difference
between this and a single 8k pair that read 2.6x.

The sweep covers the four batch-1 points from 1,024 to 8,192 tokens. The 16k, 32k and largest-batch
points did not complete, are not claimed, and are listed as a limitation below.

## How to reproduce

```bash
python competition/bench/compare_mistral.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 8 --attn sdpa \
  --config examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml \
  --data competition/data/mistral-fineweb-1048576 \
  --data-rel competition/data/mistral-fineweb-1048576
```

The sweep ran the local BF16 conversion (`scripts/before_training/convert_mistral4_bf16.py`). The submitted
config uses the public `axolotl-ai-co/Mistral-Small-4-119B-2603-BF16` dequant of the same FP8 release at
revision `7918b06c`, which is the same weights.

## Limitations

The gain is 5 to 9 percent, not 2.6x. The logits plane is a small part of a 119B step; the win is the stock
wrapper head and its cross-entropy chain. The sweep covers 1,024 to 8,192 tokens only; 16k, 32k and the largest-batch points were not measured. Hugging Face Jobs returns HTTP 402 with a prepaid balance error, so extending the sweep needs a credited runner. The
sweep ran on the local conversion and the rerun uses the public dequant. One GPU type, one seed, a 4-step
launch.
