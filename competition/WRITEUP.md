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
separate pass. Halo's recipe pinned SDPA even though Halo's Hopper default is FlashAttention-3, and it left
Liger's fused loss off. This branch enables the fused linear cross-entropy under FlashAttention-3 and adds a
shape-aware policy: at batch 1 the Liger stack stays off at 1,024 tokens, and under FlashAttention-3 at 2,048,
where its fixed kernel cost exceeds the plane it removes. The largest batches and the long shapes keep it.

## Result

One H200, LoRA r16 on attention, FlashAttention-3, exact FineWeb-Edu rows tokenized with Qwen3's tokenizer,
three repeats per side.

| Sequence | Batch | Base (s) | Head (s) | Speedup |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.1600 | 0.1600 | 1.0000x |
| 2,048 | 1 | 0.1800 | 0.1767 | 1.0189x |
| 4,096 | 1 | 0.2600 | 0.1867 | 1.3929x |
| 8,192 | 1 | 0.4900 | 0.3333 | 1.4700x |
| 16,384 | 1 | 0.9467 | 0.6233 | 1.5187x |
| 1,024 | 16 | 0.8800 | 0.5600 | 1.5714x |
| 2,048 | 8 | 0.9100 | 0.5900 | 1.5424x |
| 4,096 | 4 | 0.9000 | 0.5833 | 1.5429x |
| 8,192 | 2 | 0.9133 | 0.5900 | 1.5480x |

Geometric mean over the nine defined points: **1.3816x**. Peak allocation at 16,384 tokens falls from 104.3 to
55.0 GiB, and at the largest batches from 104.3 to 55.0 GiB. At 32,768 tokens batch 1 the base runs out of memory
and the fused path fits at 102.4 GiB, 1.8900 s per step.

The 1,024- and 2,048-token batch-1 points run the base path on both sides under the shape-aware policy, so they
measure 1.0000x and 1.0189x, parity rather than a kernel gain. Against the branch's earlier SDPA recipe on the nine
points, the final recipe is 4.5190x. The official reference row leaves the backend unset and auto-selects FA3 on
H200, so the reference comparison is the same-recipe 1.3816x. Detail: 8.5295x at 16,384 batch 1, 9.4821x at 1,024 batch 16, 9.0169x at
2,048 batch 8 and 8,192 batch 2, 9.1143x at 4,096 batch 4, 4.6800x at 8,192 batch 1 and 2.7857x at 4,096 batch 1.
The 1,024 batch-1 point is 0.8331x, the one shape where SDPA is faster. At 32,768 tokens the SDPA base runs out of
memory and the FA3 head fits at 1.8900 s.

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

The base side adds `--use_liger_kernel=false`; both sides share the recipe, the rows, the rank count and the
seed. The recipe sets `attn_implementation: flash_attention_3`, and `halo/entrypoints/model_setup.py` applies
the shape-aware policy.

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Liger Kernel 0.8.4 fused linear cross-entropy
- `HuggingFaceFW/fineweb-edu` sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

## Platforms used

- **Modal**: every run and probe behind these points, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public checkpoint and the public dataset named under What it builds on.
- **Halo**: the framework, and the recipe, shape policy, harness and parity probe added here.

## Limits

The 1,024- and 2,048-token batch-1 points run the base path on both sides under the shape-aware policy, so they
measure parity and not a kernel gain; the policy exists because the kernel's fixed cost exceeds the plane it
removes at those shapes. At 32,768 tokens batch 1 the base runs out of memory while the fused path fits at
102.4 GiB and 1.8900 s per step, so that point carries a memory result and no speedup. One GPU type (H200) and
one seed are measured; FlashAttention-3 is Hopper-specific, so non-Hopper hardware would need another backend.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
