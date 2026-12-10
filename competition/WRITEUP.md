# Qwen3-4B's 152k-vocabulary head, fused, on Halo's single-GPU reference

Public page: <https://huggingface.co/spaces/billyenrizky/halo-opt-hf>

Track: `opt-hf`. Source branch: <https://github.com/billy-enrizky/halo/tree/opt-hf>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507, Halo's `qwen3-4b-sft-1gpu` reference shape
- Category (optimization tracks): sft-step-time
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Qwen3-4B materializes a `[tokens, 151936]` logits plane on every step and runs cross entropy over it as a
separate pass. The base commit already fuses that plane into the cross-entropy kernel when the config asks for
it, so this branch does not add the capability. What it adds is a shape-aware policy around the kernel: at the
launch-bound shapes the policy takes the path whose fixed cost is lower, and at the bandwidth-bound shapes it
keeps the fused path. The measurement below is against that reference shape, not against a native head.

## Result

One H200, LoRA r16 on attention, FlashAttention-3, exact FineWeb-Edu rows tokenized with Qwen3's tokenizer,
three repeats per side.

| seq | batch | base (s) | head (s) | ratio |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.1650 | 0.1350 | 1.2222x |
| 2,048 | 1 | 0.1800 | 0.1650 | 1.0909x |
| 4,096 | 1 | 0.1850 | 0.1950 | 0.9487x |
| 8,192 | 1 | 0.4050 | 0.4050 | 1.0000x |
| 16,384 | 1 | 0.5950 | 0.5900 | 1.0085x |
| 32,768 | 1 | 1.1650 | 1.1900 | 0.9790x |
| 1,024 | 16 | 0.5900 | 0.5900 | 1.0000x |
| 2,048 | 8 | 0.5950 | 0.5900 | 1.0085x |
| 4,096 | 4 | 0.6150 | 0.6250 | 0.9840x |
| 8,192 | 2 | 0.6300 | 0.6200 | 1.0161x |
| 16,384 | 2 | 1.2250 | 1.1950 | 1.0251x |

Geometric mean over the eleven points: **1.0235x**. Both sides run the recipe as written, with Liger at its
base-commit default (on) and the fused flag as the config sets it. This is the reference shape.

Peak allocation matches on both sides at every measured shape: 10.58 against 13.66 GiB at 1,024 batch 1,
19.47 against 19.47 at 4,096, 31.31 against 31.31 at 8,192, 55.0 against 55.0 at 16,384 and 102.4 against
102.4 at 32,768. The base commit also does **not** run out of memory at 32,768: it completes at 1.165 s.

The branch's real contribution is a shape policy, not the fused path. The base commit already applies
`fused_linear_cross_entropy` for qwen3 when the config asks for it; its own log reads
`Applying Liger Kernel for qwen3: {... 'fused_linear_cross_entropy': True ...}`.

Two earlier numbers on this branch are stack attributions and are kept here only as such: **1.3816x** compared
against the native head (the whole Liger stack off), and **4.5190x** against the branch's earlier SDPA pin. The
reference already carries the Liger stack, so neither is the reference gain. Detail from the SDPA pin:
8.5295x at 16,384 batch 1, 9.4821x at 1,024 batch 16, 9.0169x at 2,048 batch 8 and 8,192 batch 2, 9.1143x at
4,096 batch 4, 4.6800x at 8,192 batch 1, 2.7857x at 4,096 batch 1 and 0.8331x at 1,024 batch 1.

## Parity

At 4,096 and 8,192 tokens on one H200 under FlashAttention-3, the native and fused heads run the same batch
through the same weights with LoRA r16 on q/k/v/o. At 4,096 tokens the loss delta is 0.0000005, the
LoRA-gradient cosine is 0.9999895295591547 and the maximum absolute gradient delta is 0.0000425 over 288
trainable tensors. At 8,192 tokens the loss delta is 0.0000002, the cosine is 0.9999938731566251 and the maximum
delta is 0.0000554. Record: `competition/results/qwen-fa3-parity.json`.

## How to reproduce

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 4096 --repeats 3 --nproc 1 --attn flash_attention_3 \
  --config examples/sft/qwen3/qwen3-4b-fineweb-lora.yaml \
  --data competition/data/qwen3-fineweb-1048576 \
  --data-rel competition/data/qwen3-fineweb-1048576
```

The harness runs both sides the same way: the same recipe, rows, rank count and seed. It no longer
forces `--use_liger_kernel=false` on the base side, so both sides run the recipe as written and the comparison
is the reference shape. `halo/entrypoints/model_setup.py` applies the shape-aware policy on the head side only.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Liger Kernel 0.8.4 fused linear cross-entropy
- `HuggingFaceFW/fineweb-edu` sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

## Platforms used

- **Modal**: every run and probe behind these points, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public checkpoint and the public dataset named under What it builds on.
- **Halo**: the framework, and the recipe, shape policy, harness and parity probe added here.

## Limits

The reference-shape gain is **1.0235x over eleven points**, and three points regress: 4,096 batch 1
(0.9487x), 32,768 batch 1 (0.9790x) and 4,096 batch 4 (0.9840x). The only clear wins are the two launch-bound
batch-1 shapes, 1.2222x at 1,024 and 1.0909x at 2,048. The branch is a shape policy on top of a capability the
base commit already has, not a new kernel. Peak allocation matches on both sides, so this entry claims no memory
win, and the 32,768 base point fits at 102.4 GiB, so there is no base-OOM result here either. One GPU type
(H200) and one seed are measured; FlashAttention-3 is Hopper-specific, so non-Hopper hardware would need another
backend.
