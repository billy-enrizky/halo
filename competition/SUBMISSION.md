# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## What this entry does and does not measure

The track's reference row for `opt-mistral` is `mistral-small-4-sft-ep8`: a **full fine-tune**
(`use_peft: false`) of a 119B model at EP8. Run through the official kit on one 8xH200 node at 8,192 batch 1, it
**does not fit**: all four launches, both warm-ups included, fail with `torch.OutOfMemoryError` in
`halo/optimizers/adamw_bf16.py`, 135.46 GiB allocated of 139.81 GiB per GPU, on the base side and the head side
alike. The row's own `rows.yaml` entry records `fits: "Not measured. The docs give no figure for EP8 on 8 GPUs."`
Record: `competition/results/mistral-reference-row-fit.json`.

So the numbers below are measured on the branch's own **LoRA r16** recipe
(`examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml`), with identical flags on both sides. That is a real
same-recipe A/B of the branch's code, and FlashAttention-3 is a genuine code change for Mistral4
(`_supports_flash_attn` is true but the shipped recipe pins SDPA). It is **not** the reference workload the track
names, because the reference workload cannot run at this size on this hardware.

Read the 1.0507x as: on a LoRA r16 recipe of the same model, FlashAttention-3 plus the wrapper-level fused head
beats the SDPA recipe by 1.0507x. Do not read it as a number against the track's full fine-tune reference row.

## Track

- Track: opt-mistral
- Model: Mistral Small 4 119B, the public axolotl-ai-co BF16 dequant, Halo's EP8 reference shape
- Category (optimization tracks): sft-step-time
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Mistral's recipe pinned SDPA even though Halo's Hopper default is FlashAttention-3, and its wrapper head
built a `[tokens, 131072]` logits plane on every step. This branch runs the recipe on FlashAttention-3 and
enables the wrapper-level fused loss. Under FA3 the long shapes become trainable and much faster: the
32,768-token step fits at 7.9687 s where the SDPA head took 29.3875 s, and 16,384 tokens at batch 2 fits at
7.7113 s where SDPA took 29.2500 s.

## Result

8x H200, EP8, LoRA r16, gradient checkpointing, FlashAttention-3 on both sides, three repeats per side, and
the first launch of each point is a compile warm-up that is excluded.

| Sequence | Batch | Base (s) | Head (s) | Speedup |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 3.9162 | 3.8037 | 1.0296x |
| 2,048 | 1 | 3.9787 | 3.8213 | 1.0412x |
| 4,096 | 1 | 4.2025 | 3.9238 | 1.0710x |
| 8,192 | 1 | 4.1137 | 3.9200 | 1.0494x |
| 16,384 | 1 | 6.0075 | 5.9087 | 1.0167x |
| 1,024 | 8 | 4.6450 | 4.4287 | 1.0488x |
| 2,048 | 4 | 4.6775 | 4.4413 | 1.0532x |
| 4,096 | 2 | 4.7087 | 4.4625 | 1.0552x |
| 8,192 | 2 | 6.0600 | 5.5425 | 1.0934x |

Geometric mean over the nine defined points: **1.0507x**. At 32,768 tokens batch 1 the base runs out of
memory and the head steps at 7.9687 s; 32,768 at batch 2 runs out of memory on both sides.

## Against the branch's earlier SDPA recipe

The official reference row leaves the backend unset and auto-selects FA3 on H200, so the reference comparison is
the same-recipe **1.0507x**. Against the branch's earlier SDPA recipe, the same points give **1.2252x**: 1.3632x at 8,192 batch 1, 1.8213x at 16,384 batch 1, 1.9276x at 8,192 batch
2, and the two OOM points become trainable (32,768 batch 1 at 7.9687 s against 29.3875 s, 16,384 batch 2 at
7.7113 s against 29.2500 s). At 1,024 and 2,048 batch 1 FA3 is slower than SDPA, 0.8636x and 0.8734x, and at
4,096 it is 0.9719x; the geomean is carried by the long shapes.

## Parity

At 1,024 tokens on one H200 under FlashAttention-3, the native and fused heads run the same batch through the same
weights with LoRA r16 on q/k/v/o. The losses are identical, absolute delta 0.0, the LoRA-gradient cosine is
0.9999590010572368 over 320 trainable tensors, and the maximum absolute gradient delta is 0.0024836608208715916.
Record: `competition/results/mistral-fa3-parity-1024.json`.

## How to reproduce

```bash
python competition/bench/compare_mistral.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --nproc 8 --attn flash_attention_3 \
  --config examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml \
  --data competition/data/mistral-fineweb-1048576 \
  --data-rel competition/data/mistral-fineweb-1048576
```

The base side adds `--use_liger_kernel=false`; both sides share the recipe, rows, ranks and seed. The recipe
sets `attn_implementation: flash_attention_3`.

## What it builds on

- `axolotl-ai-co/Mistral-Small-4-119B-2603-BF16`, revision `7918b06c0799750ce522f949bcc97dff2dca632a`
- Liger Kernel 0.8.4 fused loss through the mistral3 wrapper patch
- `HuggingFaceFW/fineweb-edu` sample-10BT rows tokenized with Mistral's tokenizer

## Platforms used

- **Modal**: every run and probe behind these points, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public checkpoint and the token rows' source dataset.
- **Halo**: the framework and the wrapper patch, recipe and harness added here.

## Limits

FlashAttention-3 is Hopper-specific. The recipe is slower than SDPA at the short batch-1 shapes, 0.8636x end
to end at 1,024 and 0.8734x at 2,048; the geomean is carried by the 8k and above points. The end-to-end
geomean compares the FA3 head with the SDPA baseline recorded for the prior recipe, not a same-job pair; the
same-recipe table is the same-job measurement. One GPU type, one seed, and a four-step launch.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
