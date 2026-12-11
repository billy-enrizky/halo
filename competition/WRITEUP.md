## Track

- Track: opt-gemma
- Model: `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Category (optimization tracks): sft-step-time
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-gemma

## Standing: a memory result, and a step-time negative stated as such

The base commit refuses the fused loss on this checkpoint. It loads as its multimodal wrapper, whose own head
runs, so the fused loss patches a class the model never instantiates, and every step builds the 262,144-wide
logits plane and applies the 30.0 tanh softcap outside the kernel. This branch adds the wrapper-head fused path,
so the same hidden states are scored through Liger's fused linear cross-entropy with the softcap and the full
vocabulary inside the kernel.

Both sides then run the branch LoRA recipe as written, with Liger at its base-commit default:

| point | base s | head s | ratio | base GiB | head GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 x 1 | 0.2568 | 0.3553 | 0.723 | 38.96 | 36.98 |
| 1,024 x 8 | 0.5771 | 0.5732 | 1.007 | 98.95 | 83.38 |
| 2,048 x 1 | 0.3092 | 0.3403 | 0.909 | 48.81 | 44.90 |
| 2,048 x 4 | 0.6453 | 0.6429 | 1.004 | 98.89 | 83.27 |

Three repeats per side, 25 optimizer steps per launch, step time is the mean of steps 6 to 25, and the first
launch of each side is the discarded warm-up. The four-point geometric mean is 0.9026. At the 8,192-token
batches the step is neutral (1.007 and 1.004) and peak allocation falls by 15.57 and 15.62 GiB. At 1,024 and
2,048 tokens the fused kernel's fixed cost makes the head slower (0.723 and 0.909).

**This entry does not compete on step time.** It is filed as a memory result plus a capability fix, and the
slowdowns are reported.

## Why the sweep stops at four points

The official full-SFT row `gemma4-26b-a4b-sft-ep2` does not fit the reference node: the official kit records
`base_fits: false` and `head_fits: false` at 8,192 tokens on 2x H200 (record `gemma-official-row-8k-oom.json`).
The branch LoRA recipe is the workload measured here. The fused head is neutral at 8k-token batches and slower
at short ones, so the remaining points cannot change the sign of the step-time result.

## What the branch does

- `halo/model_loading/liger/dispatch.py`: resolves a `gemma4` multimodal checkpoint to the text tower's toolkit
  applier and installs the wrapper-head fused path.
- `halo/model_loading/liger/family_specs.py`: declares the wrapper head for `gemma4_text`.
- `halo/model_loading/liger/fused_modules.py`: the wrapper forward that scores the hidden states through the
  fused kernel and reuses the checkpoint's own `lm_head` transform.
- `halo/model_loading/liger/cross_entropy.py` and `applier.py`: the softcapped convenience path.
- `tests/cpu/model_loading/`: the wrapper-head spec and static checks.
- `competition/bench/compare_reference.py`: the paired harness, both sides on the recipe as written.
- `examples/sft/gemma4/gemma4-fineweb-lora.yaml`: the measured recipe.

## Parity

At 1,024 tokens, one H200, LoRA r16 on attention: the native and fused paths return an identical loss
(6.238857269287109), the LoRA-gradient cosine is 0.9989461868024915, the maximum absolute gradient delta is
0.011496499180793762, and the gradient norms are 8.50295668801209 and 8.603732850526352 over 230 trainable
tensors. Record: `competition/results/gemma-parity-1024.json`.

## How to reproduce

```bash
python competition/bench/compare_reference.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 1024 --batch 8 --steps 25 --repeats 3 --nproc 2 --attn sdpa \
  --config examples/sft/gemma4/gemma4-fineweb-lora.yaml \
  --data competition/data/gemma-fineweb-1048576 \
  --data-rel competition/data/gemma-fineweb-1048576
```

The four points are the same command at `--seq 1024 --batch 1`, `--seq 1024 --batch 8`, `--seq 2048 --batch 1`
and `--seq 2048 --batch 4`.

Records: `competition/results/gemma-corrected-1024x1.json`, `gemma-corrected-1024x8.json`, `gemma-corrected-2048x1.json` and `gemma-corrected-2048x4.json` hold the harness per-launch outputs; `gemma-corrected-reduced.json` holds the steps 6 to 25 means recomputed from the saved launch logs; `gemma-corrected-summary.json` combines them. The measurement ran at head 1093a139, and the code under `halo/`, `tests/` and `examples/` is unchanged at this head.

## Withdrawn numbers

The earlier 1.3580x compared a base with the whole Liger stack disabled against a Liger-on head, and 1.0066x
measured a tree whose fused head did not engage. Neither is a claim of this entry.

## Limits

Four points are measured, not the full sweep. One GPU type (H200, 2 ranks, EP2), one seed. The result is a
memory and capability result, not a speedup.

## Platforms used

- **Modal**: every launch on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public Gemma checkpoint and the public FineWeb-Edu sample.
- **Halo**: the framework and the wrapper-head fused path added here.
