# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none; the participant package has no opt-meta Muse row
- Best-use tracks: modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: work
- Combined portfolio: `competition/PORTFOLIO.md`; public writeup: https://huggingface.co/spaces/billyenrizky/halo-opt-meta; public portfolio: https://huggingface.co/spaces/billyenrizky/halo-portfolio

## What changed and why

Halo now runs Muse Glimmer 30B text-only SFT through its generic multimodal class, processor, PEFT, and FSDP2 paths. The participant package had no Muse recipe, and the stock head materializes a `[tokens x 202048]` logits plane plus several tanh-softcap temporaries before cross entropy.

Two changes ship. `halo/models/families/muse_glimmer.py` makes the deprecated `image_hidden_states` accessor return `None` on a text-only batch, which Liger's Muse Glimmer fused forward needs; the loader applies it for `model_type=muse_glimmer`. The recipe then turns on `fused_linear_cross_entropy: true`, and Liger 0.8.4 folds `output_multiplier` into the hidden states and passes `final_logit_softcapping` to the fused kernel, so the logits plane is never built. A CPU test covers both the accessor and the dispatch that must keep resolving an applier accepting that flag.

## Result

Twelve required points, three repeats per side, 8x H200, at 1k to 32k. The geometric mean of the nine defined speedups is 1.3212x.

A fused-only A/B at 4,096 tokens keeps Liger on both sides and toggles only `fused_linear_cross_entropy`: 1.4167 to 1.4033 s, 1.0095x, peak 73.27 to 68.76 GiB. The 1.3212x is the full stack; the head alone buys about one percent of step time and 4.51 GiB at 4k. Record: `competition/results/fused-only-s4096-b1.json`.

- Batch 1: 1.0199x, 1.2032x, 1.2209x, 1.2215x, 1.1732x at 1k, 2k, 4k, 8k, 16k; base OOM at 32k, fused 9.8000 s.
- Largest batch that fits: 3.0342x at 1k x20, 1.2380x at 2k x8, 1.2347x at 4k x4, 1.2316x at 8k x2; base OOM at 16k x2 and 32k x2, fused 9.6933 s and 19.5533 s.

Peak allocation at 8,192 x2 falls from 116.70 to 77.17 GiB. The 3.0342x point is an allocator effect: the base peaks at 130.20 of 141 GiB there, so it is reported with that explanation rather than as kernel throughput. Per-launch records are in `competition/results/`.

## Platforms used

Modal ran the optimization jobs behind this entry at 8x H200: the base and candidate SFT A/B, the fused-only head isolation at 4,096 tokens, and the parity probes in `competition/results/`. The public checkpoint and data are on the Hugging Face Hub.

## Combined portfolio

This branch also carries the combined portfolio for the AWS Best Overall award: seven optimization entries
(opt-meta, opt-gemma, opt-hf, opt-inkling, opt-gpt-oss, opt-mistral, opt-nemotron), seven post-training entries
(ft-meta, ft-hf, ft-inkling, ft-gemma, ft-nemotron, ft-mistral, ft-gpt-oss), and the seven best-use rows
(Modal, Baseten, Nebius, OpenRouter, Firecrawl, Lovable, White Circle), plus Daytona as a verification platform.
The public surfaces are the Space and the Secret Review Arena on Lovable. The Inkling entry adds Lean 4 and
TLA+ proofs of its activation gradient and multi-tensor partition under `competition/formal/`. Per-track
records are in `competition/PORTFOLIO.md` and `competition/results/TRACEABILITY.md`.

## How to reproduce

```bash
python competition/bench/compare_muse.py \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --seq 8192 --repeats 3
```

The harness runs inside the Halo 1.3.0 Hopper image on one 8-GPU node, materializes the base and head trees from Git, copies the same recipe and token slice into both, pins each launch's `PYTHONPATH` to its own tree, and runs paired launches. It downloads only public models and data and installs nothing.

## What it builds on

- Liger Kernel 0.8.4 Muse Glimmer applier: https://github.com/linkedin/Liger-Kernel
- transformers 5.24.1 Muse Glimmer implementation
- HuggingFaceFW/fineweb-edu sample-10BT, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

## Limits

One GPU type is measured end to end; H100 has a single confirmation point and B200/B300 are not run. Each largest-batch choice is the last one probed as fitting, with the next step up cleanly failing. The recipe covers text rows and does not train the vision tower.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @billy-enrizky, 2026-12-01
