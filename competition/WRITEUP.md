# GPT-OSS 20B fused output head with the router auxiliary loss preserved

Public page: <https://huggingface.co/spaces/billyenrizky/halo-opt-gpt-oss>

Track: `opt-gpt-oss`. Source branch: <https://github.com/billy-enrizky/halo/tree/opt-gpt-oss>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

GPT-OSS 20B at EP8 keeps its router auxiliary loss while its 201,088-wide output head and its cross entropy run as one fused kernel. Liger's fused linear cross-entropy removes the logits plane, and the router aux term is added on top of the fused loss, so the objective is unchanged: 1.1156x geometric mean over eleven points at three repeats each, and peak allocation at 32,768 tokens falls from 105.80 to 40.89 GiB.

## Track

- Track: opt-gpt-oss
- Model: `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): the EP8 row, run through `competition/bench/compare_reference.py`
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

GPT-OSS 20B's output head is 201,088 wide. Halo's SFT step builds that whole logits plane, computes cross
entropy over it, and throws it away. At 32,768 tokens in BF16 the plane alone is 13.2 GB before the loss
temporaries, and it is the reason the base model OOMs above batch 1 at that length.

Liger's fused linear cross-entropy computes the loss without materializing the plane: the head is a chunked
matmul feeding a streaming softmax, and the logits never reach global memory. GPT-OSS needs one thing the
generic path does not: its router auxiliary loss must survive. Halo's GPT-OSS applier adds that term after the
fused loss, so the objective is mathematically unchanged, and a parity run confirms it.

## Result

8x H200, EP8, LoRA r16 on attention, FA3, exact FineWeb-Edu rows tokenized with the GPT-OSS tokenizer, four
optimizer steps per launch, three launches per side.

| Sequence | Batch | Base step (s) | Fused step (s) | Speedup |
| --- | --- | --- | --- | --- |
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

Eleven defined points, geometric mean **1.1156x**, no point below 1.0682x. Peak allocation at 32,768 tokens
falls from **105.80** to **40.89** GiB.

Parity at 1,024 tokens: native loss 8.19166374206543, fused loss 8.191665649414062, gradient cosine
0.9997943551, peak 41.84 to 39.90 GiB.

## How to reproduce

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --steps 4 --nproc 8 --attn flash_attention_3 \
  --config examples/sft/gptoss/gptoss-20b-fineweb-lora-ep8.yaml \
  --data competition/data/gptoss-fineweb-1048576 \
  --data-rel competition/data/gptoss-fineweb-1048576
```

Change `--seq` and add `--batch` for the other points. The script runs the base commit and the head commit in
the same job and does not resume across a commit change.

## Platforms used

- **Modal**: the parity probe, the batch-1 sweep and the 1,024 x32 largest-batch point, 8x H200 on the Halo
  1.3.0 hopper image, with per-launch JSON written to the `halo-runs` volume.
- **Hugging Face Jobs**: the 2,048 x16, 4,096 x8, 8,192 x4 and 16,384 x2 largest-batch points, same flavor,
  after the Modal workspace reached its spend limit. The four records are committed under
  `competition/results/gptoss-s*.json`.

## Limits

One GPU type is measured, H200; the Blackwell path is not. The largest batch that fits was probed, not solved:
32 at 1k, 16 at 2k, 8 at 4k, 4 at 8k, 2 at 16k, and 1 at 32k where the base OOMs above one. Every scored
point has three launches per side. The largest batch that fits is represented by the eleven scored points;
probes above them are not claimed because their failure records are not in this branch. The gain grows with sequence length because the removed plane does, so the weakest
point is 2,048 at batch 1.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01

---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
