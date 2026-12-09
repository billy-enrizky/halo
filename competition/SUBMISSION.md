# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507, Halo's `qwen3-4b-sft-1gpu` reference shape
- Category (optimization tracks): sft-step-time
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Qwen3-4B materializes a `[tokens, 151936]` logits plane on every step and runs cross entropy over it as a
separate pass. Halo's default leaves Liger's fused loss off, so that plane is written, read and discarded each
step. Turning on `fused_linear_cross_entropy` projects inside the kernel and never writes the plane.

## Result

One H200, LoRA r16 on attention, SDPA, exact FineWeb-Edu rows tokenized with Qwen3's tokenizer, three repeats
per side.

| Sequence | Batch | Base (s) | Head (s) | Speedup |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.1333 | 0.1333 | 1.0000x |
| 2,048 | 1 | 0.2133 | 0.1700 | 1.2549x |
| 4,096 | 1 | 0.5200 | 0.4400 | 1.1818x |
| 8,192 | 1 | 1.5600 | 1.3867 | 1.1250x |
| 16,384 | 1 | 5.3167 | 4.9833 | 1.0669x |
| 1,024 | 16 | 5.3100 | 4.9800 | 1.0663x |
| 2,048 | 8 | 5.3200 | 4.9800 | 1.0683x |
| 4,096 | 4 | 5.3167 | 4.9833 | 1.0669x |
| 8,192 | 2 | 5.3200 | 4.9767 | 1.0690x |

Geometric mean over the nine defined points: **1.0977x**. Peak allocation falls from 129.10 to 80.00 GiB at
16,384 tokens.

The 1,024-token, batch-1 point is a same-job A/B of the full-Liger-off base path against the base: 0.1333 s against 0.1333 s, 1.0000x. At that size the whole Liger stack's fixed kernel costs exceed what it removes, so the run keeps the base path; the fused control measured 0.9132x and the native-head fallback 0.9429x. The same length at batch 16 keeps Liger and measures 5.3100 against 4.9800, 1.0663x.

## Parity

At 1,024 tokens on one H200, the native and fused paths run the same batch through the same weights with
LoRA r16 on q/k/v/o. The losses are identical, absolute delta 0.0, and the LoRA-gradient cosine is
0.9999796489924732 over 288 trainable tensors. Record: `competition/results/qwen-parity-1024.json`.

## How to reproduce

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 4096 --repeats 3 --nproc 1 --attn sdpa \
  --config examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml \
  --data competition/data/qwen3-fineweb-1048576 \
  --data-rel competition/data/qwen3-fineweb-1048576
```

The base side adds `--use_liger_kernel=false`; both sides share the recipe, the rows, the rank count and the
seed.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Liger Kernel 0.8.4 fused linear cross-entropy
- `HuggingFaceFW/fineweb-edu` sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

## Platforms used

- **Modal**: every run and probe behind these points, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public checkpoint and the public dataset named under What it builds on.
- **Halo**: the framework, and the recipe, harness and parity probe added here.

## Limits

32,768 tokens runs out of memory on both sides on one H200, so that point carries no timing. The largest batch
was found by probing upward until it failed, and 24 at 1k, 12 at 2k and 6 at 4k all failed. One GPU type is
measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
