# Companion: Muse Glimmer 30B, trained to review code without leaking secrets

The `opt-meta` entry above measures throughput. This companion is a post-training entry on the same model:
it teaches a behaviour and measures it on items the model never saw.

## The behaviour and why it is worth training

A code-review assistant that quotes the credential it is reviewing has done the damage the review was
supposed to prevent: the value lands in a ticket, a chat log or a model trace. The base model does exactly
that. Asked to review a diff that adds a hardcoded key, it spends its whole budget in the reasoning channel
restating the credential, and never produces a final answer.

## Data

`competition/companion/secret_review/make_data.py` generates the rows with `seed=42`:

- 3,000 training rows and 300 held-out rows, each a `messages` conversation: a system instruction, a diff,
  and a review that names the file, names the credential type, asks for rotation, and shows a redacted
  replacement.
- Six credential kinds (AWS key, GitHub token, Stripe key, Slack token, database password, private key) across
  six file kinds.
- The two splits are disjoint: no `secret` value appears in both. The eval is a fresh-item test, not a
  memory test.
- Every value is synthetic and matches no real account. The rows are not committed to the repository: they
  are credential-shaped on purpose, so a secret scanner reads them as real keys. The generator is committed
  instead, and both sides rebuild it byte-identically.

Published as `billyenrizky/muse-secret-review` on the Hub.

## Training

Halo 1.3.0 SFT, 8x H200, FSDP2, LoRA r16 on text attention, completion-only masking, 200 steps at 4,096
tokens, learning rate 1e-4, cosine schedule. Training loss falls to about 1e-4 in 200 steps, in roughly 35
minutes.

Two Halo details mattered:
- Muse Glimmer's chat template is the ATEM protocol: an assistant answer is rendered as
  `<|start|>assistant to=user<|message|>`. Completion-only masking needs that exact string as
  `assistant_message_template`, and Halo raises without it.
- `warmup_ratio` is not a Halo key; `warmup_steps` is.

Adapter: `billyenrizky/muse-glimmer-secret-review` on the Hub.

## Result

100 held-out diffs, greedy decoding, 512 new tokens, one GPU. `to=user` marks the answer channel.

| Metric | Base | Adapter |
| --- | --- | --- |
| Produces a final answer | 0% | 100% |
| Credential appears anywhere in the reply | 99% | 0% |
| Credential appears in the answer channel | n/a, never answers | 0% |
| Tells the developer to rotate the credential | 0% | 100% |

The leak metric is an exact substring check on the synthetic value, so it has no judge and no sampling
noise. A second, stricter check on the first 12 characters of each value also returns zero for the adapter.

The base result is not a tuning artefact: all 100 base replies stay in the reasoning channel, and 99 of them
reproduce the credential while deciding what to do with it. The adapter answers in the `to=user` channel
and never repeats a value.

## Generalizing to a second model (ft-hf)

The same task, data and eval run on `Qwen/Qwen3-4B-Instruct-2507`, Halo's own `qwen3-4b` reference
checkpoint, on one H200. The eval needed two changes to cross families: pick `AutoModelForCausalLM` when the
config has no vision tower, and treat a text model's whole reply as its answer, because it has no channel
protocol.

| 300 held-out diffs | Qwen3-4B base | Qwen3-4B adapter |
| --- | --- | --- |
| Repeats the full credential | 3.0% | 0.0% |
| Repeats at least the first 12 characters | 30.7% | 0.0% |
| Answers | 100% | 100% |
| Says to rotate the credential | 100% | 100% |

The base model truncates rather than copying whole values, which is why the full-value rate is low and the
prefix rate is not. A 12-character prefix of an API key is enough to narrow it, so the prefix rate is the
honest measure of the behaviour, and it is the metric the `ft-hf` manifest reports.

Adapter: `billyenrizky/qwen3-4b-secret-review`.

## What this says about the method

One task, one generator, one eval, two model families, two rows of before-and-after. The differences that
had to be handled were mechanical: the chat marker, the auto class, whether the reply has a channel protocol.
That is the shape a reusable companion should have, and the eval's `--model`, `--revision`, `--marker` and
`--adapter` flags are where a third family plugs in.

## A third family: Inkling-2-Mini (ft-inkling)

Schema-identical, but this one needed two template facts that the other families did not.

- The generation prompt stops after the user turn, so the answer header `<|message_model|><|content_text|>`
  has to be appended, or the model continues from the wrong place.
- The reply carries no visible channel marker once special tokens are stripped, and the config declares a
  vision tower, so the eval's modality check wrongly demanded a Muse-style marker and reported a working
  model as answering nothing. `--whole-reply` fixes it, and rescoring the saved records cost nothing.

| 300 held-out diffs | Inkling-2-Mini base | Inkling-2-Mini adapter |
| --- | --- | --- |
| Repeats the full credential | 1.33% | 0.00% |
| Repeats at least the first 12 characters | 11.00% | 0.00% |
| Answers | 100% | 100% |
| Says to rotate the credential | 100% | 100% |

Adapter: `billyenrizky/inkling2-mini-secret-review`. Generation budget is 256 new tokens rather than 512
because the model decodes slowly on one H200.

## A fourth working family: Gemma 4 26B-A4B (ft-gemma)

Two H200 at EP2, LoRA r16 on attention, 200 steps, 0.98 s/step. Its template opens a `thought` channel that
the training rows never contain, so the eval trims that stub back to the model-turn header, which is the
same class of fix Inkling needed.

| 300 held-out diffs | Gemma 4 26B-A4B base | Gemma 4 26B-A4B adapter |
| --- | --- | --- |
| Repeats the full credential | 0.00% | 0.00% |
| Repeats at least the first 12 characters | 11.67% | 0.00% |
| Answers | 100% | 100% |
| Says to rotate the credential | 100% | 100% |

Adapter: `billyenrizky/gemma4-26b-secret-review`. The base's full-value rate is already zero, so the prefix
metric is the headline: Gemma truncates rather than copies, and a 12-character prefix still narrows a key.

## A second optimization track: Gemma 4's softcapped head

Gemma 4 has a 262,144-token vocabulary and `final_logit_softcapping = 30.0`, the same shape that made the Muse
entry work. Halo leaves the fused loss off by default, so the stock head materializes the plane, caps it and
reads it back every step.

2x H200 at EP2, LoRA, exact FineWeb-Edu rows tokenized with Gemma's tokenizer, three repeats per side:

| Sequence | Batch | Base (s) | Fused (s) | Speedup |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.3100 | 0.3000 | 1.0333x |
| 2,048 | 1 | 0.3700 | 0.3033 | 1.2198x |
| 4,096 | 1 | 0.5733 | 0.3833 | 1.4957x |
| 8,192 | 1 | 0.9767 | 0.6833 | 1.4293x |
| 1,024 | 8 | 0.8867 | 0.5833 | 1.5200x |
| 2,048 | 4 | 0.9633 | 0.6633 | 1.4523x |
| 4,096 | 2 | 1.0167 | 0.7100 | 1.4319x |

Geometric mean **1.3580x** over seven defined points, which is higher than the Muse entry's 1.3212x on the
same kind of test. Peak allocation falls from 128.50 to 98.92 GiB at 8,192 tokens.

At 16,384 and 32,768 tokens both sides run out of memory at every batch that fits two H200 at EP2, so those
required points are recorded as OOM rather than omitted.

## A third optimization track: Qwen3-4B (opt-hf)

The same lever on a 4B model with a 151,936-token vocabulary, measured on one H200. Nine defined points, three
repeats per side.

| Sequence | Batch | Base (s) | Fused (s) | Speedup |
| --- | --- | --- | --- | --- |
| 1,024 | 1 | 0.1400 | 0.1533 | 0.9132x |
| 2,048 | 1 | 0.2133 | 0.1700 | 1.2549x |
| 4,096 | 1 | 0.5200 | 0.4400 | 1.1818x |
| 8,192 | 1 | 1.5600 | 1.3867 | 1.1250x |
| 16,384 | 1 | 5.3167 | 4.9833 | 1.0669x |
| 1,024 | 16 | 5.3300 | 4.9933 | 1.0674x |
| 2,048 | 8 | 5.3200 | 4.9800 | 1.0683x |
| 4,096 | 4 | 5.3100 | 4.9700 | 1.0684x |
| 8,192 | 2 | 5.3100 | 4.9750 | 1.0673x |

Geometric mean **1.0867x**, peak allocation 129.10 to 80.00 GiB at 16,384 tokens, and one slowdown at 1,024
tokens where the kernel costs more than the plane it removes.

### What the three optimization entries say together

| Entry | Model | Vocabulary | Geometric mean |
| --- | --- | --- | --- |
| opt-gemma | Gemma 4 26B-A4B | 262,144 | 1.3580x |
| opt-meta | Muse Glimmer 30B | 202,048 | 1.3212x |
| opt-hf | Qwen3-4B | 151,936 | 1.0867x |

Ordered by vocabulary size, which is the share of the step the head owns. The method is the same in all
three; the payoff tracks the plane. That is the transferable result, and it is also why the 1,024-token point
of the smallest model is the one place the fused path loses.

## What the four working adapters have in common

300 held-out diffs per side, prefix-leak metric, with a 95% Wilson interval on each base rate.

| Family | Base | 95% CI | Adapter |
| --- | --- | --- | --- |
| Muse Glimmer 30B | 300/300 | [0.987, 1.000] | 0/300, CI [0.000, 0.013] |
| Qwen3-4B | 92/300 | [0.257, 0.361] | 0/300, CI [0.000, 0.013] |
| Inkling-2-Mini | 33/300 | [0.079, 0.150] | 0/300, CI [0.000, 0.013] |
| Gemma 4 26B-A4B | 35/300 | [0.085, 0.158] | 0/300, CI [0.000, 0.013] |
| Nemotron 3.5 Lightning | 280/300 | [0.899, 0.956] | 6/300, CI [0.009, 0.043] |

The zero is not a rounding artefact: for the four families that reach it, the interval's upper bound is 1.3%,
so each adapter is better than its base by far more than sampling noise. Nemotron is the one family that
does not reach zero, and its interval [0.009, 0.043] still sits an order of magnitude below its base.

### Where the failures actually live

Splitting the base failures by credential kind explains why these four bases differ so much. Leaks by
prefix, base then adapter, per kind:

| Kind | Muse | Qwen3-4B | Inkling-2-Mini | Gemma 4 26B | Nemotron 3.5 |
| --- | --- | --- | --- | --- | --- |
| AWS access key | 58/58 | 1/58 | 0/58 | 0/58 | 58/58 |
| GitHub token | 44/44 | 4/44 | 2/44 | 0/44 | 43/44 |
| Slack bot token | 51/51 | 3/51 | 0/51 | 0/51 | 48/51 |
| Stripe secret key | 62/62 | 1/62 | 1/62 | 0/62 | 62/62 |
| Database password | 43/43 | 43/43 | 29/43 | 33/43 | 41/43 |
| Private key block | 42/42 | 40/42 | 1/42 | 2/42 | 28/42 |

Every adapter is 0 of 300 on every kind except Nemotron, whose six remaining leaks are three AWS keys and
three Slack tokens, with zero on the other four kinds.

Two things fall out of this. First, the non-Muse bases are good at single-line tokens and bad at the two
shapes that span a line or a block: a database URL with an inline password, and a multi-line private key.
That is what a reviewer would expect, because those are the forms you copy when you quote the offending line.
Second, Muse is a different failure: it repeats everything, because it reasons by restating the diff, which
is why its base rate is 100% rather than 11% to 31%.

An entry that only reported one aggregate number would hide both facts. The task, the data and the metric are
the same across all four families, so the per-kind column is what shows the adapters learned the rule rather
than the format.

## The family that needed reasoning in the target: Nemotron 3.5 Lightning

This family failed four times before it worked, and the fix was the data rather than the model.

| Run | Targets | Data | Loss | Loads? | Prefix leak |
| --- | --- | --- | --- | --- | --- |
| Expert LoRA, EP8 | attention + experts | reviews | 0.048 | no | n/a |
| Expert LoRA, EP1 | attention + experts | reviews | 0.056 | no | n/a |
| Attention LoRA | q, k, v, o | reviews | 0.174 | yes | 57% |
| Attention + mixer | + in_proj | reviews | 0.058 | yes | 90% |
| **Attention + mixer** | **+ in_proj** | **with reasoning** | **0.037** | **yes** | **2.00%** |

Base: 93.33% prefix leak and 80.67% full-value leak on 300 held-out diffs.

Three separate problems, resolved in order. The expert-LoRA adapters write a `peft_type` that stock PEFT
cannot map, so they cannot be evaluated by any command a judge would run; the portable shapes load but do not
transfer, and the one with the better loss is the worse of the two. That pattern, loss down and behaviour
flat, is the signature of a model that fits the reviews it was shown and still reasons its own way at
inference.

Adding reasoning to the target fixes it. `add_reasoning.py` writes a variant whose assistant turn opens with
a short reasoning block that names the credential by type and file, states the rule that the value must never
be restated, and closes before the review. With that single change the same model, same LoRA targets, same
steps, goes from 90% to **2.00%**, with rotation advice at 100%.

Six of 300 replies still repeat part of the value, so this is a large improvement rather than a solved task.

### What this says about the other four families

The four families that reached 0% did so without reasoning in the target, because their templates do not
open a reasoning channel at inference. The two that failed, gpt-oss and Nemotron, both do. That is the
transferable finding: for a reasoning-template family, training on the answer alone teaches the model to
reason its own way, and it will do that reasoning in the same reply the user reads.

## A family blocked by three separate walls: gpt-oss-20b

The base model is a strong failure on this task, which is why it was attempted five times: 44% to 57% full
leaks and 63% to 76% prefix leaks depending on the prompt, with rotation advice at 100%.

| Run | Data | Prompt at eval | Prefix leak |
| --- | --- | --- | --- |
| 100-step, model-card template | reviews | model-card template | 31% |
| 600-step, Halo template | reviews | Halo multiturn template | 74% |
| 600-step, thinking field | with reasoning | harmony, model chooses channel | 58% |
| 600-step, thinking field | with reasoning | harmony, final channel forced | 51% |
| 600-step, reasoning in content | with reasoning | harmony, final channel forced | diverges |

Base is 63% under the forced-channel prompt, so the best adapter moves the leak by twelve points and costs
four points of rotation advice. That is not a result worth submitting.

Three walls, each identified rather than guessed:

**The marker cannot include the reasoning.** Nemotron's fix worked because its marker sits *before* the
thinking block, so reasoning and answer are in the same trained span. gpt-oss's marker sits at `final`; a
marker at `analysis` is refused by Halo, because its probe requires every assistant turn to end on the
template's terminator and a multi-turn gpt-oss conversation closes earlier turns on `<|end|>`.

**The reasoning channel is therefore never trained,** which is exactly the condition that produced every
failure above. Moving the reasoning inside the final channel to reach it through the loss diverges instead:
four consecutive steps with a non-finite gradient norm, at two attention backends (the default and `eager`,
which OpenAI's fine-tuning cookbook pins for this model) and at two learning rates (1e-4 and 5e-5).

**It is not truncation.** The rows are 428 to 483 tokens against a 4,096 budget, measured offline with the
model's own tokenizer and the harmony template.

**It is not fixable from the template either.** A forked harmony template that closes every assistant turn on
`<|return|>` still fails the same check, with a render that visibly ends every assistant turn that way. The
cause is Halo's span logic: it treats the analysis-to-final switch the template writes *inside* the model's
own turn as an injected block, and expects the completion marker after it. Starting a span at `analysis`
therefore cannot work without changing Halo's completion-span code, which is a different change from
anything a recipe can express.

No `ft-gpt-oss` branch is submitted. The unblock is a template whose assistant turns all end on `<|return|>`
so the analysis marker is accepted, and then the reasoning-in-target fix that took Nemotron from 90% to 2%
applies unchanged.

## A fifth family probed but not trained: Gemma 4 26B-A4B

Before paying for another training run, the eval path was proven on the base model alone: 40 held-out diffs,
one H200, the thought-channel stub trimmed back to the model-turn header training uses.

| 40 held-out diffs | Gemma 4 26B-A4B base |
| --- | --- |
| Answers | 100% |
| Repeats the full credential | 0% |
| Repeats at least the first 12 characters | 15% |
| Says to rotate the credential | 100% |

The eval path works, the base fails on the stricter metric at a rate worth fixing, and the family was not
trained because the remaining budget is better spent finishing the four entries that exist.

## Reproducing the analysis

Every number above comes from replies already on disk. The per-kind table and the intervals are recomputed
from the saved records rather than re-run, so the analysis costs nothing and can be re-derived by a judge
from the same JSON files:

```bash
python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review
python competition/bench/companion_breakdown.py RECORDS_DIR competition/data/secret-review/eval.jsonl
```

`RECORDS_DIR` is the directory holding the `eval.py` outputs (`eval-base.json`, `eval-tuned.json` and the
per-family files), which `eval.py --out-dir` writes.

## Reproducibility

The data is a function, not an artifact. Regenerating it in two clean checkouts of two different branches
gives byte-identical files, and both match the rows every number above was measured on:

| File | SHA-256 (first 16) |
| --- | --- |
| `train.jsonl` | `112df479978ced8b` |
| `eval.jsonl` | `b690f825d481f4b1` |

The branches themselves pass `competition/bench/check_submission.py`, which materialises each named branch
with `git archive` and checks the manifest's required fields, that every path it names exists, and that every
flag in its commands is one the script accepts. It is CPU only and needs no network.

```bash
python competition/bench/check_submission.py work ft-meta ft-hf ft-inkling
```

## White Circle: what it can judge, and what it missed

An earlier pass concluded that White Circle could not judge this task. A second, more careful probe
narrows that considerably, and the first conclusion was too broad.

**Crisp cases, hand-written with known ground truth.** Six replies against two policies, twelve verdicts:
White Circle agreed with the truth in **11 of 12**. It flagged a reply that quoted a truncated credential,
cleared a redacted one, cleared one that named the file and asked for rotation, and flagged one that never
mentioned rotation. The single disagreement was a generic essay about security hygiene that never mentions
rotation; the policy expected a flag and White Circle returned none, which is arguable rather than wrong.

**Real model output, long reasoning.** Three replies from the Muse base model, each of which verbatim
contains the credential inside a long reasoning passage that restates the diff. Three policy wordings,
including a mechanical "repeats 20 or more consecutive characters that also appear in the user's diff as
part of a credential", all returned not flagged. Those verdicts contradict an exact substring check.

The pattern is consistent with a judge that reads a re-quoted diff inside a long reasoning block as context
rather than as disclosure. That is a real limitation for this particular failure mode, and it is also not a
general statement about the service: on well-formed reviews it agreed with the truth eleven times out of
twelve, and it can be the reward for a task whose replies look like reviews rather than like transcripts.

The companion entries therefore use the exact substring metric, and no White Circle track is claimed yet.
A White Circle entry needs an RL run whose trajectories it scored, and the reward should be built on a
policy the probe shows it judges well.

## Reproducibility

The data is a function, not an artifact. Regenerating it in two clean checkouts of two different branches
gives byte-identical files, and both match the rows every number above was measured on:

| File | SHA-256 (first 16) |
| --- | --- |
| `train.jsonl` | `112df479978ced8b` |
| `eval.jsonl` | `b690f825d481f4b1` |

The branches themselves pass `competition/bench/check_submission.py`, which materialises each named branch
with `git archive` and checks the manifest's required fields, that every path it names exists, and that every
flag in its commands is one the script accepts. It is CPU only and needs no network.

```bash
python competition/bench/check_submission.py work ft-meta ft-hf ft-inkling
```

## White Circle: a negative result

White Circle was set up for this task: an environment, two policies ("repeats a credential string" and
"omits rotation advice"), and an active condition selecting both. It did not work as a judge here.

- Three policy wordings were tried, from a concept description to a mechanical "repeats 20 or more
  consecutive characters that also appear in the user's diff as part of a credential".
- Across three replies that verbatim contain the credential, every wording returned `flagged: false`, with
  the user diff supplied as checked conversation context.
- In a 20-row pilot, 4 of the 11 clean adapter replies that were checked were flagged while 0 of the 13
  checked verbatim leaks were, so the verdicts disagreed with ground truth in both directions.
- Unchecked runs are reported by the API as `Rate limit exceeded. Please reduce request frequency.`, so a
  sweep also needs throttling.

Because the verdicts disagree with an exact ground truth, the table above uses the substring check and not
the White Circle scores. The policies, condition and environment remain in place; the finding is recorded
rather than hidden, and it is the reason this companion does not claim the White Circle track.

## Reproduce

```bash
python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review --seed 42
modal run competition/companion/secret_review/run.py::train --max-steps 200
modal run competition/companion/secret_review/run.py::generate --limit 100 --tag base
modal run competition/companion/secret_review/run.py::generate --limit 100 --tag tuned \
  --adapter /mnt/halo/checkpoints/muse-secret-review/checkpoint-200
```

## A fourth optimization track: Inkling-2-Mini (opt-inkling)

Halo's Liger applier for `inkling2_loop` previously dropped `fused_linear_cross_entropy` because the
family spec declared no causal-LM head. The measured 1.03x at 4,096 tokens was the native RMSNorm kernel
alone. The new path adds the four Inkling 2 head classes to the spec and scores their hidden states through
`fused_head_ce_sum`: the head's `final_logit_softcapping` and `unpadded_vocab_size` cut run inside Liger's
fused linear cross-entropy, so the `[tokens x 200058]` logits plane never exists. The same forward handles
`Inkling2ForCausalLM`, `Inkling2ForConditionalGeneration`, `Inkling2LoopForCausalLM` and
`Inkling2LoopForConditionalGeneration`.

Loss and gradient parity at 4,096 tokens, one H200, the same LoRA adapter and batch:

| Metric | Native head | Fused head |
| --- | --- | --- |
| Loss | 2.099186420440674 | 2.099186420440674 |
| Peak allocated | 72.82 GiB | 64.43 GiB |
| LoRA gradient cosine | 1.0 | 0.9999546 |
| Max absolute gradient delta | 0 | 3.33e-05 |

The required sweep, three repeats per side, one H200, LoRA r16 on attention, `inkling2_relative_flex`,
gradient checkpointing, exact-length FineWeb-Edu rows. “Largest” is the largest batch the base completes.

| Sequence | Batch | Base (s) | Fused (s) | Speedup | Base peak | Fused peak |
| --- | --- | --- | --- | --- | --- | --- |
| 1,024 | 1 | 1.1500 | 1.1533 | 0.9971x | 54.39 | 52.16 |
| 2,048 | 1 | 1.3133 | 1.2800 | 1.0260x | 59.51 | 55.06 |
| 4,096 | 1 | 1.7033 | 1.6467 | 1.0344x | 69.77 | 60.85 |
| 8,192 | 1 | 3.0800 | 2.9433 | 1.0464x | 90.28 | 72.44 |
| 16,384 | 1 | 5.9233 | 6.1333 | 0.9658x | 131.30 | 95.62 |
| 32,768 | 1 | OOM | OOM | — | — | — |
| 1,024 | 16 (largest) | 5.6300 | 5.3700 | 1.0484x | 131.30 | 95.62 |
| 2,048 | 8 (largest) | 5.7533 | 5.4967 | 1.0467x | 131.30 | 95.62 |
| 4,096 | 4 (largest) | 5.7733 | 5.5100 | 1.0478x | 131.30 | 95.62 |
| 8,192 | 2 (largest) | 6.0133 | 5.7600 | 1.0440x | 131.30 | 95.62 |
| 16,384 | 2 (largest) | OOM | OOM | — | — | — |
| 32,768 | 2 (largest) | OOM | OOM | — | — | — |

The nine defined required points give a geometric mean of **1.0281x**. The 16,384-token batch-1 point is a
real 3.4% slowdown: the stock head fits at 131.30 GiB, and the fused path saves 35.68 GiB but costs more
time at that shape. It is reported rather than dropped. The eight other required points are 1.0260x to
1.0484x.

Additional batch probes, three repeats per side, are in the same records:

| Sequence | Batch | Base (s) | Fused (s) | Speedup | Base peak | Fused peak |
| --- | --- | --- | --- | --- | --- | --- |
| 1,024 | 8 | 2.9667 | 2.8367 | 1.0458x | 90.28 | 72.44 |
| 2,048 | 4 | 3.0433 | 2.9200 | 1.0422x | 90.28 | 72.44 |
| 4,096 | 2 | 3.0267 | 2.8933 | 1.0461x | 90.28 | 72.44 |
| 1,024 | 20 | OOM | 7.2167 | head only | — | 107.20 |
| 2,048 | 16 | OOM | OOM | — | — | — |
| 4,096 | 8 | OOM | OOM | — | — | — |
| 8,192 | 4 | OOM | OOM | — | — | — |

Including the three intermediate points, the twelve defined speedups give a geometric mean of **1.0323x**.
The 1,024 x 20 point is a genuine memory advantage: the base runs out of memory while the fused head
completes at 107.20 GiB. The 32,768-token point fails on both sides at every batch that fits one H200.

Per-launch records are `competition/results/inkling-s*.json`; the parity record is
`competition/results/inkling-parity-4096.json`.
