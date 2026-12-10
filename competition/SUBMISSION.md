## Track

- Track: opt-gpt-oss
- Model: `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`
- Category (optimization tracks): sft-step-time
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-gpt-oss

## Standing: this entry does not compete

The competition rules say a submission with missing points is not judged. This entry is deliberately not an
optimization claim: it reports one measured point, because the base commit already runs the fused path and the
branch carries no gpt-oss-specific code, so the remaining sweep points would measure the same code on both
sides. It is filed as a recorded negative, with both sides log and the parity measurement attached.

## What changed and why

Nothing, for GPT-OSS specifically. The base commit already routes GPT-OSS 20B through Liger's fused
linear cross-entropy whenever the recipe asks for it. This branch changes no gpt-oss code: a diff against the
base commit touches only the shared Muse Glimmer patch and its import.

## Result

One point was measured against the reference shape, where BOTH sides run the recipe as written with Liger at
its base-commit default (on). 8x H200, EP8, LoRA r16 on attention, FA3, exact FineWeb-Edu rows tokenized with the
GPT-OSS tokenizer, 8 optimizer steps per launch, three launches per side.

| seq | batch | base (s) | head (s) | ratio |
| --- | --- | --- | --- | --- |
| 8,192 | 1 | 0.840 | 0.840 | 1.0000x |

Peak allocation: 16.56 GiB base against 16.59 GiB head.

Both sides log `Applying Liger Kernel for gpt_oss: {... 'fused_linear_cross_entropy': True ...}`, so the fused
path is already the reference behaviour.

## Why the earlier number is withdrawn

An earlier table on this branch reported 1.1156x over eleven points. Its base side ran with
`--use_liger_kernel=false`, which disables the whole Liger stack that the reference config runs, so it measured
a stack the reference already carries. Those numbers are withdrawn. This entry is a recorded negative.

## Parity

The fused and unfused objectives are identical by construction on this family; Halo enforces the one condition
the fusion would otherwise break, refusing `output_router_logits` under the fused head so the router auxiliary
loss cannot be dropped. Record: `competition/results/gptoss-reference-shape.json`.

## How to reproduce

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3 --steps 8 --nproc 8 --attn flash_attention_3 \
  --config examples/sft/gptoss/gptoss-20b-fineweb-lora-ep8.yaml \
  --data competition/data/gptoss-fineweb-1048576 \
  --data-rel competition/data/gptoss-fineweb-1048576
```

Both sides run the recipe as written; the harness no longer forces `--use_liger_kernel=false` on the base side.

## What it builds on

- `unsloth/gpt-oss-20b-BF16`, revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`
- Liger Kernel 0.8.4 fused linear cross-entropy, through Liger's own GPT-OSS applier
- `HuggingFaceFW/fineweb-edu` sample-10BT

## Platforms used

- **Modal**: the paired measurement, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public checkpoint and the public dataset named above.

## Limits

This is a negative result. The reference shape already runs the fused path, so there is no gain to claim at
the one point measured. The entry carries one point rather than the full 1,024 to 32,768 sweep because the rest
of the earlier sweep was measured against a non-reference base, and re-measuring it would not change the verdict.
