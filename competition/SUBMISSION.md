## Track

- Track: opt-gemma
- Model: `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Category (optimization tracks): sft-step-time
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-gemma

## Standing: this entry does not compete

The competition rules say a submission with missing points is not judged. This entry is deliberately not an
optimization claim: it reports **one** measured point, because the change it set out to make does not run at
all and the other sweep points would measure the same untuned path. It is filed as a **recorded negative and a
named capability gap**, with the measurement and the load-time log that proves the gap. Read it as a negative
result, not as a partial speedup claim.

## What this measures

Gemma 4 26B-A4B applies tanh softcapping to a 262,144-wide logits plane before cross entropy. The intent of this
branch was to fuse that plane into Liger's cross-entropy kernel with the softcap inside, which would remove the
plane and its softcap temporaries from every step.

**It does not happen.** The checkpoint loads as its multimodal wrapper, whose own head runs, so the fused loss
would patch a text-tower class the model never instantiates. Halo says so at load and keeps the unfused path:

```
Liger fused_linear_cross_entropy requested for model_type=gemma4_text, but the checkpoint loads as its
multimodal wrapper, whose own head runs: the fused loss patches the text tower's causal-LM class and would
never engage. Keeping cross_entropy instead.
```

The base commit also refuses this path by design, for a different reason: `_resolve_fused_scoring` raises when
the head transform carries a softcap, because the model-forward kernel would drop it.

## Result

One point was measured against the reference shape, with BOTH sides running the recipe as written and Liger at
its base-commit default. 2x H200, EP2, LoRA r16 on attention, SDPA, 12 optimizer steps per launch, three
launches per side.

| seq | batch | base (s) | head (s) | ratio |
| --- | --- | --- | --- | --- |
| 8,192 | 1 | 0.760 | 0.755 | 1.0066x |

Peak allocation: 98.38 GiB base against 98.35 GiB head. The fused path is not applied on either side.

## Why the earlier number is withdrawn

An earlier table on this branch reported 1.3580x over seven points. Its base side ran with
`--use_liger_kernel=false`, disabling the Liger stack the reference config runs, so it measured that stack rather
than a fused head. The branch also carries no Gemma-specific Halo change: a diff against the base commit touches
only the shared Muse Glimmer patch and its import. Those numbers are withdrawn.

## The capability gap this records

A fused softcapped cross-entropy for a multimodal wrapper's head is genuinely absent from Halo, and it is worth
building: the plane is 262,144 wide, the largest of any track model here. The machinery exists in pieces already
(`fused_head_ce_sum` accepts `softcap`, and `head_token_ce_sum` binds a head path), but the model-forward patch
does not reach a wrapper's head and the softcap guard blocks the path that does exist. That work is not in this
branch.

## How to reproduce

```bash
python competition/bench/compare_reference.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \\
  --seq 8192 --repeats 3 --nproc 2 --attn sdpa \\
  --config examples/sft/gemma4/gemma4-fineweb-lora.yaml \\
  --data competition/data/gemma-fineweb-1048576 \\
  --data-rel competition/data/gemma-fineweb-1048576
```

Both sides run the recipe as written; the harness no longer forces `--use_liger_kernel=false` on the base side.

## What it builds on

- `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Liger Kernel 0.8.4
- `HuggingFaceFW/fineweb-edu` sample-10BT

## Platforms used

- **Modal**: the paired measurement, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public checkpoint and the public dataset named above.

## Limits

This is a negative result with a named gap, not a speedup. The fused softcapped head does not engage on this
checkpoint, so the measured 1.0066x at the one point is noise. The entry carries one point rather than the full
sweep because the rest of the earlier sweep was measured against a non-reference base, and re-measuring it would
not change the verdict.
