# Tracks not entered, and why

Each row records a track that was blocked, the measurement that closed it, and what remains open.
The only optimization track still not entered is opt-nemotron; every best-use track is now entered.
The record named in a row lives on the branch that row names.

## Optimization

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| opt-nemotron | **Measured and closed.** The fused head is already on, and the documented bottleneck is the Mamba scan (58% of the tower's forward+backward). A scoped TF32 scan gains 1.14x on the scan at 8,192 tokens and 1.19x at 32,768, with output rel L2 1.6e-4 and gradient rel L2 4.9e-4, but the full 8-GPU LoRA step moves 1.30 to 1.29 s (1.008x): the doc's 58% is the tower's share, not the step's, and the optimizer, EP collectives and MoE dominate. Branch `opt-nemotron` holds the patch and both probes without a submission manifest; `competition/results/NEMOTRON-SCAN-NEGATIVE.md`. | A fused scan kernel that removes the scan's elementwise cost, or an expert-GEMM change with a measured step gain; the TF32 precision route is spent. |
| ~~opt-mistral~~ | **Entered.** The checkpoint loads as a `mistral3` wrapper, so the `Mistral4ForCausalLM` patch never ran. `halo/models/families/mistral3.py` replaces the wrapper forward with one that scores the same hidden states through `LigerForCausalLMLoss`; gradient checkpointing is required at 8,192. The public `axolotl-ai-co/Mistral-Small-4-119B-2603-BF16@7918b06c` checkpoint, fresh clone, 8x H200: nine defined ratios, the five batch-1 points are 1.0640x at 1,024, 1.0512x at 2,048, 1.0664x at 4,096, 1.0304x at 8,192 and 1.0349x at 16,384 (1.0493x); the largest-batch points add 1.0465x at 1,024x8, 1.0397x at 2,048x4, 1.0430x at 4,096x2 and 1.0305x at 8,192x2, for a nine-ratio mean of 1.0451x. The 16,384x2 and 32,768 batch-1 bases OOM while the heads fit; the 32,768x2 probe OOMs on both sides. Loss parity 0.16%; gradient parity measured on the same `mistral3` wrapper at 24B (`mistralai/Mistral-Small-3.1-24B-Instruct-2503@6422280d`): identical loss, LoRA gradient cosine 0.999956, max absolute delta 0.002161. `competition/results/mistral-s*.json` and `mistral-public-checkpoint.json`; branch `opt-mistral`. | Done on the public BF16 checkpoint; the local-BF16 caveat is removed. The non-Modal path remains closed: `hf jobs` returns 402. |

## Post-training

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~ft-gpt-oss~~ | **Entered.** The analysis channel was untrainable because the padded collator's bounded span cut it at the final-channel opener. `JOINED_SPAN_POLICY` plus `completion_span_policy: joined` runs one span from the analysis opener through the final channel to `<|return|>`. The submitted 2,400-step adapter moves the material leak from 0.7267 to 0.2967, the whole-value rate from 0.6333 to 0.2833, and kind naming from 0.7333 to 0.8933 on 300 held-out diffs. The 1,200-step point was 0.45 material and 0.8567 kind; the 600-step checkpoint 0.61 and 0.8767; the 300-step control 0.59 and 0.9333. Adapter `billyenrizky/gptoss-20b-secret-joined-2400`; `competition/results/gptoss-joined-2400-summary.json`. | Done. The leak is reduced, not removed; 89 of 300 rows still repeat material. |
| ~~ft-mistral~~ | **Entered.** The post-training track does not need the 119B checkpoint: Mistral Small 24B (`mistralai/Mistral-Small-24B-Instruct-2501`, 23.57B dense, Apache 2.0) trains on one H200 in 297.6 s. Credential-kind naming goes from 177 of 300 to 300 of 300, secret material from 2 of 300 to 0 of 300. Adapter `billyenrizky/mistral-24b-secret-review`; Nebius judge agrees on 30 of 30 adapter replies. | Done. |

## Best use

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~best-use Baseten~~ | **Entered on `ft-meta` and `ft-hf`.** Model APIs ran `meta-models/muse-spark-open` over the same 300 held-out diffs: 300/300 completed, kind 296/300 full and 261/300 content, material 212/300 full and 39/300 content, rotate 300/300; billed $0.76. A three-judge panel (GLM-5.2, DeepSeek-V4-Flash-0731, Nemotron-3-Ultra-550B-A55B) then audited those 300 replies in 900 calls billed at $0.73: content-channel leaks were caught 89.7 to 100.0 percent, reasoning-only leaks 2.9 to 97.7 percent by judge and 66.5 percent by majority, against 173 of 173 for the deterministic check. Sandboxes: the live Halo test passes in 5.17s for under $0.0015, with $100.00 of $100.00 credits unused. Model APIs total $1.49 billed and $1.49 credited, $0.00 owed. Loops is outside the grant and every run was deactivated. `competition/results/baseten-reviews.json`, `baseten-judge-panel.json`, `baseten-sandboxes.md`. | Done. |
| ~~best-use Nebius~~ | **Entered.** Token Factory judged saved replies for `ft-hf` (280 on the kind axis, 24 on the leak axis), generated the 40-item out-of-distribution slice, and judged 60 replies for `ft-mistral` (30 base, 30 adapter). No GPU in the loop. | Done. |
| ~~best-use OpenRouter~~ | **Entered on `ft-mistral`.** `mistralai/ministral-3b-2512` scored the same 300 held-out diffs at temperature 0: 300/300 returned, 0 material leaks and 300/300 kinds named on both the full reply and the final content; cost $0.01175 of the $15 credit. `competition/results/openrouter-reviews.json`. | Done. |
| ~~best-use Firecrawl~~ | **Entered on `ft-hf`.** A 9-page provider-docs corpus covers six credential kinds with each provider's verbatim rotate-or-revoke instruction; the 10-diff grounding eval scores 10/10 on the core claim, 8/10 fully grounded, mean claim coverage 0.90; 24 credits. `competition/results/firecrawl-grounding.json` and `firecrawl-corpus.json`. | Done. |
| ~~best-use Lovable~~ | **Entered.** The Secret Review Arena is live at https://secret-review-arena.lovable.app, built and published on the Pro workspace. It shows a 24-diff base-versus-tuned arena, a browser linter that runs the same eight-character material test, the 13-track scorecard and the six partner platforms. `competition/results/lovable.md`. | Done. The GitHub sync is the only optional follow-up. |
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
