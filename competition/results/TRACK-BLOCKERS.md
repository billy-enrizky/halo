# Tracks not entered, and why

Every entry below is a track we did not submit. Each one names the measurement or the event that would
unblock it, so the reason is checkable rather than a judgment call.

## Optimization

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| opt-nemotron | Checked against the model card: `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` has `model_type: nemotron_h` and no `final_logit_softcapping`, so the fused-softcap lever that produced the Muse Glimmer and Gemma entries does not transfer. Its 131,072-token head already runs Halo's fused cross entropy, and the native RMSNorm and grouped GEMM are defaults. | A measured Mamba selective-scan or expert-grouped GEMM patch with loss and gradient parity. |
| opt-mistral | **The disk blocker was wrong.** A job disk is 28 TiB, the 241 GB FP8 download runs at 809 MB/s, and the conversion writes 222.40 GiB in 23 minutes (`competition/results/mistral-conversion.json`). The lever is real too: `mistral4` leaves `fused_linear_cross_entropy` off by default, unlike Zaya and the Inklings, so its 131,072-token head builds a plane Halo could remove. Branch `opt-mistral` holds the patch and the recipe. | One 8-GPU job that converts, builds the datatrove token slice in a separate venv, and runs the sweep. Two probe attempts died on infrastructure details (a read-only log dir, then datatrove's dependencies) and a third did not schedule. |

## Post-training

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ft-gpt-oss | Five mechanisms, all null. SFT cannot open the analysis channel because Halo's completion-span logic expects every assistant turn to end on the template's terminator. Offline GRPO avoids that logic and does train the reasoning channel: 480 reviews, 86 mixed reward groups, 429,090 completion tokens, and the held-out material leak still moved only 0.6333 to 0.6267. Adapter `billyenrizky/gptoss-20b-secret-rl`; `competition/results/gptoss-rl.json`. | More capacity or steps than LoRA r16 over 120 prompts, or a reward that scores the reasoning channel separately from the answer. |
| ft-mistral | Same mistaken disk blocker as opt-mistral. The model converts; what is missing is the token slice and 8-GPU time. | The same job as opt-mistral, then a companion pass on the converted checkpoint. |

## Best use

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| best-use Baseten | No API key in the environment, and no run was made there. | A Baseten key; a rollout sandbox for the companion's agentic runs. |
| best-use Nebius | No API key. | A Nebius Token Factory key for generation or judging. |
| best-use OpenRouter | No API key. | An OpenRouter key for labelling or judging. |
| best-use Firecrawl | No API key. | A Firecrawl key for a web-research dataset. |
| best-use Lovable | No key and no dashboard built there. | A Lovable key and a published dashboard. |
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
