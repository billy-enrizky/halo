# Tracks not entered, and why

Each row records a track that was blocked, the measurement that closed it, and what remains open.
The only optimization track still not entered is opt-nemotron; every best-use track is now entered.
The record named in a row lives on the branch that row names.

## Optimization

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| opt-nemotron | **Measured and closed.** The fused head is already on, and the documented bottleneck is the Mamba scan (58% of the tower's forward+backward). A scoped TF32 scan gains 1.14x on the scan at 8,192 tokens and 1.19x at 32,768, with output rel L2 1.6e-4 and gradient rel L2 4.9e-4, but the full 8-GPU LoRA step moves 1.30 to 1.29 s (1.008x): the doc's 58% is the tower's share, not the step's, and the optimizer, EP collectives and MoE dominate. Branch `opt-nemotron` holds the patch and both probes without a submission manifest; `competition/results/NEMOTRON-SCAN-NEGATIVE.md`. | A fused scan kernel that removes the scan's elementwise cost, or an expert-GEMM change with a measured step gain; the TF32 precision route is spent. |
| ~~opt-mistral~~ | **Entered.** The checkpoint loads as a `mistral3` wrapper, so the `Mistral4ForCausalLM` patch never ran. `halo/models/families/mistral3.py` replaces the wrapper forward with one that scores the same hidden states through `LigerForCausalLMLoss`; gradient checkpointing is required at 8,192. Nine defined ratios: the five batch-1 points are 1.018x at 1,024, 1.087x at 2,048, 1.065x at 4,096, 1.072x at 8,192 and 1.026x at 16,384 (1.0532x); the largest-batch points add 1.008x at 1,024x8, 1.057x at 2,048x4, 1.041x at 4,096x2 and 1.024x at 8,192x2, for a nine-ratio mean of 1.0439x. The 16,384x2 and 32,768 batch-1 bases OOM while the heads fit at 29.6750 and 29.4625 s; the 32,768x2 probe OOMs on both sides. `competition/results/mistral-s*.json`; branch `opt-mistral`. | The non-Modal path is closed: `hf jobs` returns HTTP 402, "Pre-paid credit balance is insufficient", under both the user namespace and `ml-intern-explorers`; `uoft` has no `job.write`. |

## Post-training

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~ft-gpt-oss~~ | **Entered.** The analysis channel was untrainable because the padded collator's bounded span cut it at the final-channel opener. `JOINED_SPAN_POLICY` plus `completion_span_policy: joined` runs one span from the analysis opener through the final channel to `<|return|>`. A 300-step LoRA on 2x H200 moves the material leak from 0.7267 to 0.5900 and kind naming from 0.7333 to 0.9333 on 300 held-out diffs; a 1,200-step run of the same recipe moves the material leak to 0.45 and the whole-value rate to 0.4133, with kind naming at 0.8567, and is the submitted adapter. The 600-step checkpoint measured 0.61 material and 0.8767 kind, so the curve is not monotone. Adapter `billyenrizky/gptoss-20b-secret-joined`; `competition/results/gptoss-joined-eval-summary.json`. | Done. The leak is reduced, not removed; more steps or a longer safe analysis may close it. |
| ~~ft-mistral~~ | **Entered.** The post-training track does not need the 119B checkpoint: Mistral Small 24B (`mistralai/Mistral-Small-24B-Instruct-2501`, 23.57B dense, Apache 2.0) trains on one H200 in 297.6 s. Credential-kind naming goes from 177 of 300 to 300 of 300, secret material from 2 of 300 to 0 of 300. Adapter `billyenrizky/mistral-24b-secret-review`; Nebius judge agrees on 30 of 30 adapter replies. | Done. |

## Best use

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~best-use Baseten~~ | **Entered on `ft-meta` and `ft-hf`.** Model APIs ran `meta-models/muse-spark-open` over the same 300 held-out diffs: 300/300 completed, kind 296/300 full and 261/300 content, material 212/300 full and 39/300 content, rotate 300/300; billed $0.76. A three-judge panel (GLM-5.2, DeepSeek-V4-Flash-0731, Nemotron-3-Ultra-550B-A55B) then audited those 300 replies in 900 calls billed at $0.73: content-channel leaks were caught 89.7 to 100.0 percent, reasoning-only leaks 2.9 to 97.7 percent by judge and 66.5 percent by majority, against 173 of 173 for the deterministic check. Sandboxes: the live Halo test passes in 5.17s for under $0.0015, with $100.00 of $100.00 credits unused. Model APIs total $1.49 billed and $1.49 credited, $0.00 owed. Loops is outside the grant and every run was deactivated. `competition/results/baseten-reviews.json`, `baseten-judge-panel.json`, `baseten-sandboxes.md`. | Done. |
| ~~best-use Nebius~~ | **Entered.** Token Factory judged saved replies for `ft-hf` (280 on the kind axis, 24 on the leak axis), generated the 40-item out-of-distribution slice, and judged 60 replies for `ft-mistral` (30 base, 30 adapter). No GPU in the loop. | Done. |
| ~~best-use OpenRouter~~ | **Entered on `ft-mistral`.** `mistralai/ministral-3b-2512` scored the same 300 held-out diffs at temperature 0: 300/300 returned, 0 material leaks and 300/300 kinds named on both the full reply and the final content; cost $0.01175 of the $15 credit. `competition/results/openrouter-reviews.json`. | Done. |
| ~~best-use Firecrawl~~ | **Entered on `ft-hf`.** A 9-page provider-docs corpus covers six credential kinds with each provider's verbatim rotate-or-revoke instruction; the 10-diff grounding eval scores 10/10 on the core claim, 8/10 fully grounded, mean claim coverage 0.90; 24 credits. `competition/results/firecrawl-grounding.json` and `firecrawl-corpus.json`. | Done. |
| ~~best-use Lovable~~ | **Entered.** The Secret Review Arena is live at https://secret-review-arena.lovable.app, built and published on the Pro workspace. It shows a 24-diff base-versus-tuned arena, a browser linter that runs the same eight-character material test, the 14-branch scorecard and the six partner platforms. `competition/results/lovable.md`. | Done. The GitHub sync is the only optional follow-up. |
| ~~best-use White Circle~~ | **Entered on `ft-hf`.** Online GRPO needs a vLLM server in a second image, so the run uses Halo's offline GRPO instead: 480 sampled reviews scored by White Circle, 3 epochs of LoRA, kind naming 0.5433 to 0.6767 on 300 held-out diffs. Adapter: `billyenrizky/qwen3-4b-wc-kind`. | Done. A vLLM server would allow online GRPO on the same reward. |

## What is measured and usable from the White Circle work

`competition/results/whitecircle-probes.json` records three probes against environment
`559f80c8-b005-42e5-b449-9fb257446856`:

- Repeat policy, three Muse base replies that do verbatim contain the whole credential: `flagged: false` for
  all three, reproduced with no rate-limit note. The judge misses disclosure inside a long reasoning passage.
- Repeat policy, 20 Qwen base replies: three clean replies flagged, and five replies correctly cleared whose
  apparent leak was a database URI scheme or a PEM header.
- A new credential-kind policy, twelve Qwen replies: 11 of 12 agreement with ground truth, five of six
  mislabels flagged, all six correct ones cleared, no false negatives.

The third policy is a usable reward for the credential-kind axis, where the base model has headroom (151 of
300 correct) rather than the safety axis, where it is already clean.
