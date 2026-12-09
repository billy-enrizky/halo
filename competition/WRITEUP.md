# Gemma 4's softcapped 262k-vocabulary head, fused in Halo

Public page: <https://huggingface.co/spaces/billyenrizky/halo-opt-gemma>

Track: `opt-gemma`. Source branch: <https://github.com/billy-enrizky/halo/tree/opt-gemma>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

Gemma 4 26B-A4B applies tanh softcapping to a 262,144-wide logits plane before cross entropy. Turning on Liger's fused linear cross-entropy with the softcap inside the kernel removes that plane: 1.3580x geometric mean over seven defined points, peak memory down 30 GiB at 8,192 tokens.

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it, Halo's `gemma4-26b-a4b-sft-ep2` path
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): the EP2 row, run through `competition/bench/compare_reference.py`
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Gemma 4 26B-A4B applies a 30.0 tanh softcap to a `[tokens, 262144]` logits plane before cross entropy. At
4,096 tokens that plane is 2.0 GB in BF16, and the softcap adds temporaries of the same size. Halo's default
leaves Liger's fused loss off, so the plane is built, capped, read and thrown away every step.

Turning on `fused_linear_cross_entropy` moves the softcap inside the kernel: the projected logits are never
written to memory, so the step loses a large write, a large read and the temporaries.

## Result

2x H200, EP2, LoRA r16 on attention, SDPA, exact FineWeb-Edu rows tokenized with Gemma's tokenizer, four
optimizer steps per launch, three repeats per side.

| Sequence | Batch | Base step (s) | Fused step (s) | Speedup |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.3100 | 0.3000 | 1.0333x |
| 2,048 | 1 | 0.3700 | 0.3033 | 1.2198x |
| 4,096 | 1 | 0.5733 | 0.3833 | 1.4957x |
| 8,192 | 1 | 0.9767 | 0.6833 | 1.4293x |
| 1,024 | 8 | 0.8867 | 0.5833 | 1.5200x |
| 2,048 | 4 | 0.9633 | 0.6633 | 1.4523x |
| 4,096 | 2 | 1.0167 | 0.7100 | 1.4319x |

Geometric mean over the seven defined points: **1.3580x**. Peak allocation falls from 128.50 to 98.92 GiB at
8,192 tokens.

## Parity

At 1,024 tokens on one H200, the same Gemma 4 FineWeb batch runs through the same bf16 weights twice with
LoRA r16 on the language-model q/k/v/o projections: once with the native head, which builds the
[tokens, 262144] softcapped plane and runs cross entropy, and once through the fused head. The losses are
identical, absolute delta 0.0, and the LoRA-gradient cosine is 0.9989461868024915 over 230 trainable
tensors; the largest absolute gradient delta is 0.011496499180793762. Peak allocation is 57.227375984191895
GiB native and 57.75862646102905 GiB fused. Record: `competition/results/gemma-parity-1024.json`.

## How to reproduce

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 2 --attn sdpa \
  --config examples/sft/gemma4/gemma4-fineweb-lora.yaml \
  --data competition/data/gemma-fineweb-1048576 \
  --data-rel competition/data/gemma-fineweb-1048576
```

It materializes both commits from Git, copies the same recipe and token slice into each, pins each launch's
`PYTHONPATH` to its own tree, and runs paired launches. The base side adds `--use_liger_kernel=false`.

## What it builds on

- `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Liger Kernel 0.8.4 fused linear cross-entropy, with `softcap`
- `HuggingFaceFW/fineweb-edu` sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

## Platforms used

- **Modal**: the 2x H200 sweeps and probes behind every point, on the Halo 1.3.0 Hopper image: the seven defined points, the batch-size probes and the 1,024-token parity probe. Records: `competition/results/gemma-*.json`.
- **Hugging Face Hub**: the public Gemma 4 26B-A4B checkpoint at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` and the public FineWeb-Edu sample-10BT at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.
- **Halo**: the framework, and the Gemma recipe, harness and parity probe added here.

## Limits

At 16,384 and 32,768 tokens both sides run out of memory on two H200 at EP2, at every batch that fits, so
those required points carry no timing: the base already peaks at 128.50 of 141 GiB at 8,192. The 16,384 point
was also tried on eight H200 at EP8 and fails there too, at 135.64 GiB allocated per rank, because expert
parallelism shards weights rather than the sequence and this family has no context parallelism in Halo. The largest
batch was found by probing upward until it failed, and 12 at 1k, 6 at 2k and 4 at 4k all failed. One GPU type
is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01

---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
