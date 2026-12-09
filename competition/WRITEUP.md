# Liger's fused loss under the mistral3 wrapper, for Mistral Small 4

Public page: <https://huggingface.co/spaces/billyenrizky/halo-opt-mistral>

Track: `opt-mistral`. Source branch: <https://github.com/billy-enrizky/halo/tree/opt-mistral>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

Halo's Liger dispatch forces the fused loss off for a mistral3 checkpoint because the wrapper's own head runs the projection and cross entropy, and the fused loss patches Mistral4ForCausalLM, a class the wrapper never instantiates. A wrapper-level fused forward scores the same hidden states through LigerForCausalLMLoss, removing the [tokens, 131072] logits plane. On the steady-state launches of the public axolotl-ai-co BF16 checkpoint at revision 7918b06c, the five batch-1 ratios are 1.0640x at 1,024, 1.0512x at 2,048, 1.0664x at 4,096, 1.0304x at 8,192 and 1.0349x at 16,384, a geometric mean of 1.0493x. The largest-batch points add 1.0465x at 1,024x8, 1.0397x at 2,048x4, 1.0430x at 4,096x2 and 1.0305x at 8,192x2; together the nine defined ratios give 1.0451x. The 16,384x2 and 32,768x1 bases OOM while the fused heads fit at 29.25 and 29.3875 s; the 32,768x2 probe OOMs on both sides. The first launch of each point is a compile warm-up and is excluded.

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
| 1,024 | 3.2850 s | 3.0875 s | 1.0640x |
| 2,048 | 3.3375 s | 3.1750 s | 1.0512x |
| 4,096 | 3.8137 s | 3.5762 s | 1.0664x |
| 8,192 | 5.3438 s | 5.1862 s | 1.0304x |
| 16,384 | 10.7613 s | 10.3987 s | 1.0349x |
| 32,768 | OOM | 29.3875 s | memory win |

The five batch-1 ratios give **1.0493x**. The largest-batch points add:

| Seq, batch | Base | Fused wrapper | Gain |
| --- | --- | --- | --- |
| 1,024 x8 | 5.3987 s | 5.1587 s | 1.0465x |
| 2,048 x4 | 5.3375 s | 5.1338 s | 1.0397x |
| 4,096 x2 | 5.4025 s | 5.1800 s | 1.0430x |
| 8,192 x2 | 10.6837 s | 10.3675 s | 1.0305x |
| 16,384 x2 | OOM | 29.25 s | memory win |
| 32,768 x2 | OOM | OOM | neither fits |

Geometric mean over the nine defined ratios: **1.0451x**. The 16,384x2 and 32,768 batch-1 points have no
ratio because the base OOMs and the fused head is the only side that fits. The 32,768x2 probe OOMs on both
sides. Loss parity is measured on the public checkpoint, with the largest difference at 0.16 percent. Gradient parity is measured on the same `mistral3` wrapper at 24B: identical loss and a LoRA gradient cosine of 0.999956. At
1,024 tokens the base's first launch reads 12.9225 s against 3.3 and 3.27 on its next two launches; that
warm-up is the difference between this and a single 8k pair that read 2.6x.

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
harness records the head-only step. The sweep ran the public `axolotl-ai-co/Mistral-Small-4-119B-2603-BF16`
dequant of the FP8 release at revision `7918b06c`, recorded in
`competition/results/mistral-public-checkpoint.json`; the recipe pins the same repo and revision.

## Platforms used

- **Modal**: the full 8x H200 batch-1 and largest-batch sweep from 1,024 to 32,768 tokens, including the 1k x8, 2k x4, 4k x2, 8k x2, 16k x2 and 32k x2 probes, plus the 1,024-token gradient-parity probe on the 24B wrapper checkpoint, on the Halo Hopper image. Records: `competition/results/mistral-*.json`.
- **Hugging Face Hub**: the public `axolotl-ai-co/Mistral-Small-4-119B-2603-BF16` checkpoint at revision `7918b06c` and the public FineWeb-Edu sample.
- **Halo**: the framework, and the wrapper-level fused forward, the mistral4 family spec and the harness added here.

## Limitations

The five batch-1 ratios give 1.0493x and the nine defined ratios give 1.0451x, not 2.6x. The largest-batch
1,024x8 point is 1.0465x; the 2,048x4, 4,096x2 and 8,192x2 points are 1.0397x, 1.0430x and 1.0305x. The
logits plane is a small part of a 119B step; the win is the stock wrapper head and its cross-entropy chain.
The 16,384x2 and 32,768 batch-1 bases OOM while the heads fit; the 32,768x2 probe OOMs on both sides. Loss
parity is measured on the public path, with the largest difference at 0.16 percent. Gradient parity is measured on
the same `mistral3` wrapper at 24B; identical loss and a LoRA gradient cosine of 0.999956. One GPU type, one seed, a 4-step launch.

---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
