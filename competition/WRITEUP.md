# Gemma 4 26B-A4B: a measured full-Liger result for a softcapped 262k head

## The problem

Gemma 4 26B-A4B applies a 30.0 tanh softcap to a `[tokens, 262144]` logits plane before cross entropy. At 4,096 tokens that plane is 2.0 GB in BF16, and the softcap adds temporaries of the same size. Halo's default leaves Liger's fused loss off, so the plane is built, capped, read and thrown away every step.

## What this entry measures

The candidate config sets `use_liger_kernel: true` and `fused_linear_cross_entropy: true`; the base config sets `use_liger_kernel: false`. The 1.3580x is therefore the full Liger stack against the native stack, not the fused head alone. The fused softcapped loss is the largest single component, but the honest attribution is the stack. There is no Gemma-specific loss or gradient parity record in this branch.

## Result

2x H200, EP2, LoRA r16 on attention, SDPA, exact FineWeb-Edu rows tokenized with Gemma's tokenizer, four optimizer steps per launch, three repeats per side.

| Sequence | Batch | Base step (s) | Fused step (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 0.3100 | 0.3000 | 1.0333x |
| 2,048 | 1 | 0.3700 | 0.3033 | 1.2198x |
| 4,096 | 1 | 0.5733 | 0.3833 | 1.4957x |
| 8,192 | 1 | 0.9767 | 0.6833 | 1.4293x |
| 1,024 | 8 | 0.8867 | 0.5833 | 1.5200x |
| 2,048 | 4 | 0.9633 | 0.6633 | 1.4523x |
| 4,096 | 2 | 1.0167 | 0.7100 | 1.4319x |

The seven defined points give a geometric mean of 1.3580x. Peak allocation falls from 128.50 to 98.92 GiB at 8,192 tokens.

## How to reproduce

```bash
python competition/bench/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 2 --attn sdpa \
  --config examples/sft/gemma4/gemma4-fineweb-lora.yaml \
  --data competition/data/gemma-fineweb-1048576 \
  --data-rel competition/data/gemma-fineweb-1048576
```

The harness materializes both commits from Git, copies the same recipe and token slice into each, pins each launch's `PYTHONPATH` to its own tree, and runs paired launches. The base side adds `--use_liger_kernel=false`; both sides share the rows, the rank count and the seed.

## Limits

At 16,384 and 32,768 tokens both sides run out of memory on two H200 at EP2, at every batch that fits, so those required points carry no timing. The base already peaks at 128.50 of 141 GiB at 8,192. The 16,384 point was also tried on eight H200 at EP8 and fails there too, because expert parallelism shards weights rather than the sequence and this family has no context parallelism in Halo. The largest batch was found by probing upward until it failed: 12 at 1k, 6 at 2k and 4 at 4k all failed. One GPU type is measured. No Gemma loss or gradient parity record exists, so this entry claims step-time and memory only.

## What Halo did not have before

A measured Gemma 4 26B-A4B full-Liger result on the softcapped 262k head, with the two-GPU and eight-GPU OOM boundary recorded, and an attribution that does not pretend the fused head alone is the whole gain.
