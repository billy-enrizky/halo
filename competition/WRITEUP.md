# Mistral Small 4: a fused head above the wrapper

## The barrier

Halo's Liger dispatch forces the fused loss off for a `mistral3` checkpoint. The wrapper's own head runs the projection and cross entropy, while the fused loss patches `Mistral4ForCausalLM`, a class the wrapper never instantiates. A 131,072-token head therefore builds and discards its logits plane on every step. At 8,192 tokens the plane is 2.1 GB in BF16 before the loss temporaries.

## The patch

`halo/models/families/mistral3.py` replaces the wrapper's forward with one that scores the same hidden states through `LigerForCausalLMLoss`. The tower's own Liger kernels and the stock cross entropy stay with the Liger dispatch; the patch only adds the fused head. It is called from `apply_family_patches` when a `mistral3` config's text tower is `mistral4`.

The recipe checkpoints the 119B activations (`gradient_checkpointing: true`, reentrant). Without it the 8,192 point OOMed both sides on one H200 node.

## Measurement

8x H200, EP8, LoRA r16, exact FineWeb-Edu rows, four optimizer steps per launch. Three launches per side; the first is a compile warm-up and is discarded, as the reference kit discards its warm-ups. Each point is the mean of the remaining two launches.

| Sequence | Base | Fused wrapper | Gain |
| --- | ---: | ---: | ---: |
| 1,024 | 3.2850 s | 3.0875 s | 1.0640x |
| 2,048 | 3.3375 s | 3.1750 s | 1.0512x |
| 4,096 | 3.8137 s | 3.5762 s | 1.0664x |
| 8,192 | 5.3438 s | 5.1862 s | 1.0304x |
| 16,384 | 10.7613 s | 10.3987 s | 1.0349x |
| 32,768 | OOM | 29.3875 s | memory win |

The five batch-1 ratios give 1.0493x. The largest-batch points add 1.0465x at 1,024 x8, 1.0397x at 2,048 x4, 1.0430x at 4,096 x2 and 1.0305x at 8,192 x2. The nine defined ratios give a geometric mean of 1.0451x. The 16,384 x2 and 32,768 batch-1 points have no ratio because the base OOMs and the fused head is the only side that fits. The 32,768 x2 probe OOMs on both sides.

The 8,192 point shows why the warm-up matters. The raw base launches are 11.3875, 5.3375 and 5.35 s; the raw head launches are 5.1375, 5.175 and 5.1975 s. The harness's default now discards the first launch on each side, so a clean rerun prints the same 5.3438 and 5.1862 s as this table. `--keep-warmup` restores the raw all-launch mean for inspection.

Loss parity is measured on the public checkpoint: the largest difference across the nine ratios is 0.16 percent. Gradient parity is measured on the same `mistral3` wrapper at 24B, where both forwards fit one H200: the loss is identical (1.8651939630508423 both sides) and the LoRA gradient cosine is 0.999956, with a maximum absolute delta of 0.002161.

## Reproduce

```bash
python competition/bench/compare_mistral.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 8 --attn sdpa \
  --config examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml \
  --data competition/data/mistral-fineweb-1048576 \
  --data-rel competition/data/mistral-fineweb-1048576
```

The harness materializes both commits from Git, copies the same recipe and token slice into each, pins each launch's `PYTHONPATH` to its own tree, and runs paired launches. It downloads only public models and data and installs nothing.

## Limits

Two measured launches remain per side after the warm-up. The noise margins are wide, and the 1.0451x is nominal: the five batch-1 points range from 1.0304x to 1.0664x, and the 1,024 x8 point is 1.0465x. One GPU type is measured. The 16,384 x2 and 32,768 batch-1 gains are memory wins, not time ratios. The measured public checkpoint has loss parity; gradient parity is measured on the same wrapper at 24B, not on the 119B checkpoint.

## What Halo did not have before

A wrapper-level fused-head path for the `mistral3` / `mistral4` pair: the checkpoint loads as `Mistral3ForConditionalGeneration`, and the fused head is lifted above the wrapper before it can run. The tower's own Liger kernels stay in place.
