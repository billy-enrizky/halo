# Qwen3-4B: a measured full-Liger result on a 152k head

## The problem

Qwen3-4B materializes a `[tokens, 151936]` logits plane on every step and runs cross entropy over it as a separate pass. Halo's default leaves Liger's fused loss off, so that plane is written, read and discarded each step.

## What this entry measures

The candidate config sets `use_liger_kernel: true` and `fused_linear_cross_entropy: true`; the base config sets `use_liger_kernel: false`. The 1.0867x is therefore the full Liger stack against the native stack, not the fused head alone. There is no Qwen-specific loss or gradient parity record in this branch.

## Result

One H200, LoRA r16 on attention, SDPA, exact FineWeb-Edu rows tokenized with Qwen3's tokenizer, three repeats per side.

| Sequence | Batch | Base (s) | Fused (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 0.1400 | 0.1533 | 0.9132x |
| 2,048 | 1 | 0.2133 | 0.1700 | 1.2549x |
| 4,096 | 1 | 0.5200 | 0.4400 | 1.1818x |
| 8,192 | 1 | 1.5600 | 1.3867 | 1.1250x |
| 16,384 | 1 | 5.3167 | 4.9833 | 1.0669x |
| 1,024 | 16 | 5.3300 | 4.9933 | 1.0674x |
| 2,048 | 8 | 5.3200 | 4.9800 | 1.0683x |
| 4,096 | 4 | 5.3167 | 4.9833 | 1.0669x |
| 8,192 | 2 | 5.3200 | 4.9767 | 1.0690x |

The nine defined points give a geometric mean of 1.0867x. Peak allocation falls from 129.10 to 80.00 GiB at 16,384 tokens.

The 1,024-token batch-1 point is a slowdown and is reported as one: at that size the plane is small enough that the kernel's own cost exceeds what it removes. It is the reason the gain is modest rather than absent.

## How to reproduce

```bash
python competition/bench/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 4096 --repeats 3 --nproc 1 --attn sdpa \
  --config examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml \
  --data competition/data/qwen3-fineweb-1048576 \
  --data-rel competition/data/qwen3-fineweb-1048576
```

The base side adds `--use_liger_kernel=false`; both sides share the recipe, the rows, the rank count and the seed.

## Limits

32,768 tokens runs out of memory on both sides on one H200, so that point carries no timing. The largest batch was found by probing upward until it failed: 24 at 1k, 12 at 2k and 6 at 4k all failed. One GPU type is measured. No Qwen loss or gradient parity record exists, so this entry claims step-time and memory only. The base disables the whole Liger stack, so the gain is the stack.

## What Halo did not have before

A measured Qwen3-4B full-Liger result at nine points, including the small-shape slowdown, the 16,384-token memory boundary and the 32,768 OOM, with an attribution that does not pretend the fused head alone is the whole gain.
