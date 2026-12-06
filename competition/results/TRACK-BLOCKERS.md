# Tracks not entered, and why

Every entry below is a track we did not submit. Each one names the measurement or the event that would
unblock it, so the reason is checkable rather than a judgment call.

## Optimization

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| opt-nemotron | **Measured and closed.** The fused head is already on, and the documented bottleneck is the Mamba scan (58% of the tower's forward+backward). A scoped TF32 scan gains 1.14x on the scan at 8,192 tokens and 1.19x at 32,768, with output rel L2 1.6e-4 and gradient rel L2 4.9e-4, but the full 8-GPU LoRA step moves 1.30 to 1.29 s (1.008x): the doc's 58% is the tower's share, not the step's, and the optimizer, EP collectives and MoE dominate. Branch `opt-nemotron` holds the patch and both probes; `competition/results/NEMOTRON-SCAN-NEGATIVE.md`. | A fused scan kernel that removes the scan's elementwise cost, or an expert-GEMM change with a measured step gain; the TF32 precision route is spent. |
| opt-mistral | **The lever is not reachable.** The disk blocker was wrong (28 TiB disk, 241 GB download at 809 MB/s, 222.40 GiB conversion in 23 minutes, `competition/results/mistral-conversion.json`), and `mistral4` does leave `fused_linear_cross_entropy` off by default. But the checkpoint loads as the `mistral3` multimodal wrapper, and `halo/model_loading/liger/dispatch.py` forces the fused loss off under a wrapper head by design: the `Mistral4ForCausalLM` the patch targets is never instantiated by `Mistral3ForConditionalGeneration`. At 119B with 6B active, the logits plane is also a small fraction of the step, so the Gemma-style gain would not transfer. Branch `opt-mistral` holds a patch that is a no-op on the wrapper. | A wrapper-level fused forward for `Mistral3ForConditionalGeneration` with loss parity, or a text-only BF16 export that loads as `Mistral4ForCausalLM`, plus the ~$180 the full EP8 reference sweep needs. |

## Post-training

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~ft-gpt-oss~~ | **Entered.** The analysis channel was untrainable because the padded collator's bounded span cut it at the final-channel opener. `JOINED_SPAN_POLICY` plus `completion_span_policy: joined` runs one span from the analysis opener through the final channel to `<|return|>`. A 300-step LoRA on 2x H200 moves the material leak from 0.7267 to 0.5900 and kind naming from 0.7333 to 0.9333 on 300 held-out diffs. Adapter `billyenrizky/gptoss-20b-secret-joined`; `competition/results/gptoss-joined-eval-summary.json`. | Done. The leak is reduced, not removed; more steps or a longer safe analysis may close it. |
| ~~ft-mistral~~ | **Entered.** The post-training track does not need the 119B checkpoint: Mistral Small 24B (`mistralai/Mistral-Small-24B-Instruct-2501`, 23.57B dense, Apache 2.0) trains on one H200 in 297.6 s. Credential-kind naming goes from 177 of 300 to 300 of 300, secret material from 2 of 300 to 0 of 300. Adapter `billyenrizky/mistral-24b-secret-review`; Nebius judge agrees on 30 of 30 adapter replies. | Done. |

## Best use

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| best-use Baseten | No API key in the environment, and no run was made there. | A Baseten key; a rollout sandbox for the companion's agentic runs. |
| ~~best-use Nebius~~ | **Entered.** Token Factory judged saved replies for `ft-hf` (280 on the kind axis, 24 on the leak axis), generated the 40-item out-of-distribution slice, and judged 60 replies for `ft-mistral` (30 base, 30 adapter). No GPU in the loop. | Done. |
| best-use OpenRouter | No API key. | An OpenRouter key for labelling or judging. |
| best-use Firecrawl | No API key. | A Firecrawl key for a web-research dataset. |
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
