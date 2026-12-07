# GPT-OSS 20B: a measured full-Liger result with the router auxiliary loss intact

## The problem

GPT-OSS 20B's output head is 201,088 wide. Halo's SFT step builds that whole logits plane, computes cross entropy over it, and throws it away. At 32,768 tokens in BF16 the plane alone is 13.2 GB before the loss temporaries, and it is the reason the base model cannot take a larger batch at that length.

## What this entry measures

The candidate config sets `use_liger_kernel: true` and `fused_linear_cross_entropy: true`; the base config sets `use_liger_kernel: false`. The 1.1156x is therefore the full Liger stack against the native stack, not a new kernel. Halo's built-in GPT-OSS applier adds the router auxiliary loss after the fused cross-entropy, so the objective is unchanged. This branch does not add code to that path; it measures it and records the parity.

## Result

8x H200, EP8, LoRA r16 on attention, FA3, exact FineWeb-Edu rows tokenized with the GPT-OSS tokenizer, four optimizer steps per launch, three launches per side.

| Sequence | Batch | Base step (s) | Fused step (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 0.3067 | 0.2833 | 1.0824x |
| 2,048 | 1 | 0.3133 | 0.2933 | 1.0682x |
| 4,096 | 1 | 0.5100 | 0.4667 | 1.0929x |
| 8,192 | 1 | 0.9667 | 0.8600 | 1.1240x |
| 16,384 | 1 | 1.9333 | 1.7200 | 1.1240x |
| 32,768 | 1 | 3.7633 | 3.3367 | 1.1279x |
| 1,024 | 32 | 3.7467 | 3.3067 | 1.1331x |
| 2,048 | 16 | 3.7000 | 3.2700 | 1.1315x |
| 4,096 | 8 | 3.7200 | 3.2900 | 1.1307x |
| 8,192 | 4 | 3.7500 | 3.3133 | 1.1318x |
| 16,384 | 2 | 3.7333 | 3.3100 | 1.1279x |

Eleven defined points, geometric mean 1.1156x, no point below 1.0682x. Peak allocation at 32,768 tokens falls from 105.80 to 40.89 GiB.

Parity at 1,024 tokens: native loss 8.19166374206543, fused loss 8.191665649414062, gradient cosine 0.9997943551, peak 41.84 to 39.90 GiB. The router auxiliary loss is included in both sides.

## How to reproduce

```bash
python competition/bench/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --steps 4 --nproc 8 --attn flash_attention_3 \
  --config examples/sft/gptoss/gptoss-20b-fineweb-lora-ep8.yaml \
  --data competition/data/gptoss-fineweb-1048576 \
  --data-rel competition/data/gptoss-fineweb-1048576
```

Change `--seq` and add `--batch` for the other points. The script runs the base commit and the head commit in the same job and does not resume across a commit change.

## Limits

One GPU type is measured, H200; the Blackwell path is not. The largest batch that fits is represented by the scored points; probes above them are not claimed because their failure records are not in this branch. Every scored point has three launches per side. The gain grows with sequence length because the removed plane does, so the weakest point is 2,048 at batch 1, 1.0682x. The base disables the whole Liger stack, so the gain is the stack, not the fused head alone.

## What Halo did not have before

A measured GPT-OSS 20B full-Liger result at eleven points, with the router auxiliary loss kept in the objective, a loss and gradient parity record at 1,024 tokens, and the 32,768-token memory boundary recorded.
