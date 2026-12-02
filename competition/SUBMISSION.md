# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none; the participant package has no opt-meta Muse row
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: work

## What changed and why

Halo now runs Muse Glimmer 30B text-only SFT through its generic multimodal class, processor, PEFT, and FSDP2 paths. A small Halo family patch makes the text-only output safe for Liger's Muse Glimmer fused forward, and the recipe requests `fused_linear_cross_entropy: true`. Liger 0.8.4 folds `output_multiplier` into the hidden states and passes `final_logit_softcapping` to the fused kernel, removing the `[tokens x 202048]` logits plane and its softcap temporaries. The change is exercised by `tests/cpu/models/test_muse_glimmer_support.py` and by the paired benchmark harness.

## Result

The H200 batch-size-1 sweep covers 1,024 through 32,768 tokens with three repeats per side. The five defined points have a geometric mean step-time speedup of 1.1660x: 1.0199x at 1k, 1.2032x at 2k, 1.2209x at 4k, 1.2262x at 8k, and 1.1732x at 16k. The eager run OOMs at 32,768 tokens while allocating 24.66 GiB in cross-entropy; the fused run completes at 9.78 to 9.81 s per step with 91.37 GiB peak. The measurement records are in `competition/results/`.

## How to reproduce

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3
```

The harness runs inside the Halo 1.3.0 Hopper image on one 8-GPU node, materializes the base and head trees from Git, copies the same config and token slice into both, and runs paired launches. It takes about 15 minutes including the public model download.

## What it builds on

- Liger Kernel 0.8.4 Muse Glimmer applier: https://github.com/linkedin/Liger-Kernel
- transformers 5.24.1 Muse Glimmer implementation
- HuggingFaceFW/fineweb-edu sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

## Limits

The largest-batch points are complete only at 8,192 tokens, where batch 2 fits both sides (1.2309x, 39.53 GiB less peak). The base fits batch 20 at 1k, 8 at 2k, 4 at 4k, 2 at 8k and 1 at 16k, so those are the intended points; each still needs three repeats. The B200 and B300 comparison is not measured. The text-only path does not exercise the vision tower, and the recipe does not yet cover image data. The base head OOMs at 32,768 tokens, so that point is a fit-versus-OOM result.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @billy-enrizky, 2026-12-01
