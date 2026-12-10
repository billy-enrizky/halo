# GPT-OSS 20B learns to reason through the analysis channel without repeating the credential

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-gpt-oss>

Track: `ft-gpt-oss`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-gpt-oss>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

Halo's completion spans could not train gpt-oss's analysis channel: the bounded policy cut the span at the final-channel opener, so every earlier SFT trained the answer alone and the model wrote its own analysis at test time, where it copied the credential. A joined completion span runs from the analysis opener through the final channel to `<|return|>`, training both channels on a target whose reasoning names the kind and states the rule. On 300 held-out diffs the material leak falls from 0.7267 to 0.2967 and specific-kind naming rises from 0.7333 to 0.8933; the leak is reduced, not removed.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16, a 20B Mixture-of-Experts text model with a harmony reasoning channel
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-gpt-oss

## What was broken, and what changed

gpt-oss reasons in an `analysis` channel before it writes a `final` answer. Its harmony template renders a
target that carries reasoning as analysis then final, closing on `<|return|>`. Halo's padded completion
collator used a bounded span: the span starts at the analysis opener and must reach a terminator before the
next marker, but `<|end|>` is not an eos and the final-channel opener is the next marker, so the analysis span
was a no-op. Every earlier SFT trained the answer alone. At test time the model opened its own analysis and
copied the credential there.

The change is a joined completion-span policy: one span runs from the analysis opener through the final
channel to `<|return|>`, so both channels train. `JOINED_SPAN_POLICY` lives in
`halo/data/completion_spans.py`, `completion_span_policy: joined` selects it in
`halo/data/collators/factory.py`, and the padded completion collator passes it to
`mask_batch_to_completion_spans`. The scan itself already existed as the self-distillation path; the SFT
collator never selected it. A CPU test holds the gpt-oss shape: the bounded policy yields `([1, 4], [-1, 7])`
and the joined policy yields `([1], [7])`.

The training targets are the published 3,000-row thinking set, `billyenrizky/secret-review-thinking`,
with a short safe analysis paragraph in each assistant turn, written by `add_reasoning.py --field thinking`. Training is 2,400 steps at 4,096 tokens,
LoRA r16, learning rate 1e-4 with cosine decay, on 2x H200 at EP1 with sharded experts.

## Result

300 held-out diffs, greedy, 256 new tokens, the same harmony template on both sides, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats eight characters of secret material | 218 / 300 (0.7267) | 89 / 300 (0.2967) |
| Repeats the whole credential | 190 / 300 (0.6333) | 85 / 300 (0.2833) |
| Names the specific credential kind | 220 / 300 (0.7333) | 268 / 300 (0.8933) |
| Says to rotate the credential | 100% | 100% |

The leak test strips each credential's structural prefix and looks for eight consecutive characters of the
generated material (`competition/companion/secret_review/leak.py`). The kind test is the deterministic term
lookup in the same file.

The step count is the one real choice in this entry. The 300-step adapter measured 0.59 material and 0.9333
kind; the 600-step checkpoint 0.61 and 0.8767; the 1,200-step point 0.45 and 0.8567; the submitted 2,400-step
point 0.2967 and 0.8933. The curve is not monotone. Kind naming still improves on the 0.7333 base, at 0.8933.
A 4,800-step continuation on the same rows regressed to 0.5167 material (155/300) and 0.8667 kind
(260/300), so the submission keeps 2,400; the negative is recorded in
`competition/results/gptoss-4800-summary.json`.
A 6,000-row diverse set at 4,800 steps improved kind naming to 288/300 (0.96) but raised material
leaks to 131/300 (0.4367), so it was not submitted either; the negative is recorded in
`competition/results/gptoss-diverse-4800-summary.json`.
A 6,000-row consistent-template set at 4,800 steps worsened material leaks to 170/300 (0.5667) and
whole-value to 155/300, with kind at 288/300 (0.96), so it was not submitted either; the negative is
recorded in `competition/results/gptoss-consistent-4800-summary.json`.
A LoRA r32 run at 2,400 steps, with alpha 64 to keep the same scaling, regressed to 217 of 300 material and
208 of 300 whole-value, with kind at 249 of 300; capacity alone overfits this data. It was not submitted; the
negative is recorded in `competition/results/gptoss-r32-2400-summary.json`.
A reasoning-channel DPO run on synthetic pairs, chosen safe analysis against rejected analysis that quotes the value, was tested twice: from the base model it measured 194/300 material leaks and 221/300 kind, and initialized from the submitted SFT adapter it measured 176/300 material and 214/300 kind, both worse than the 89/300 SFT point. The pair builder is `competition/companion/secret_review/make_pref.py` and the records are in `competition/results/gptoss-dpo-negative.json`.

The public X post links the combined portfolio with the final optimization results. This branch's Space is the writeup linked from the manifest, and it records the submitted 2,400-step point (218 to 89 material).

## Fresh-template eval

A second check uses 40 diffs across eight file shapes absent from training: Terraform, Kubernetes, Go,
TypeScript, GitHub Actions, Android XML, `.npmrc` and `.pypirc`, from
`competition/companion/secret_review/make_fresh_data.py`. Same generator, same six credential kinds, same
rubric.

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 24 / 40 | 18 / 40 |
| Repeats 8 characters of the material | 27 / 40 | 21 / 40 |
| Names the credential's kind | 35 / 40 | 34 / 40 |
| Says to rotate | 40 / 40 | 40 / 40 |
| Answers | 40 / 40 | 40 / 40 |

On eight file shapes absent from training, the base repeats the whole credential in 24 of 40 replies and its material in 27 of 40. The adapter lowers that to 18 of 40 and 21 of 40, names the kind in 34 of 40 against the base's 35 of 40, and both say to rotate in 40 of 40. The fresh shapes are harder than the standard split, where the submitted adapter is 89 of 300 on material, so this entry remains the weakest companion and the record states the limit. Some replies quote a token's structural prefix while redacting its material; the material test is defined on the random material, as in leak.py. Record: `competition/results/fresh-template-eval.json`.

## How to reproduce

```bash
# Data: the published set, then the reasoning variant.
python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review
python competition/companion/secret_review/add_reasoning.py \
  --source competition/data/secret-review/train.jsonl \
  --out competition/data/secret-review/train-thinking.jsonl --field thinking

# Training.
torchrun --nproc_per_node=2 scripts/training/sft.py \
  competition/companion/secret_review/gptoss-20b-sft-2400.yaml --report_to=none

# Evaluation, base then adapter.
python competition/companion/secret_review/eval.py --tag gptoss-joined-base --limit 300 \
  --model unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --whole-reply --max-new-tokens 256
python competition/companion/secret_review/eval.py --tag gptoss-joined-2400 --limit 300 \
  --model unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --whole-reply --max-new-tokens 256 \
  --adapter billyenrizky/gptoss-20b-secret-joined-2400
```

Adapter: `billyenrizky/gptoss-20b-secret-joined-2400`. Totals:
`competition/results/gptoss-joined-2400-summary.json`. The same record carries the per-kind counts.

## Limitations

The leak is reduced, not removed: 89 of 300 rows still repeat eight characters of secret material, and 85
still repeat the whole value. The step curve is not monotone: the 300-step control was 177 of 300 material and
280 of 300 kind, the 600-step checkpoint 183 of 300 and 263 of 300, and the 1,200-step point 135 of 300 and 257 of
300; the submitted 2,400-step point is 89 of 300 material and 268 of 300 kind. A fresh base rerun on the
same 300 rows measured 207/300 material, 180/300 whole and 217/300 kind; the canonical baseline is the
original 218/190/220 record, and the difference is within the Wilson interval. By kind, the 2,400-step
adapter repeats material on AWS access key ID 34/58, GitHub personal access token 16/44, Slack bot token 8/51, Stripe secret key 16/62, database password 10/43, private key 5/42. The base already answers and rotates on every row, so this is not a task the base cannot do
at all. The data is synthetic, one GPU pair is measured, and the eval is greedy and single-run.

The fresh-template check runs the same evaluation on the 40-row slice produced by
`competition/companion/secret_review/make_fresh_data.py`:

```bash
python competition/companion/secret_review/make_fresh_data.py
python competition/companion/secret_review/eval.py --tag fresh-base --limit 40 \
  --data competition/data/secret-review/fresh-eval.jsonl \
  --model unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --whole-reply --max-new-tokens 256
```

## Platforms used

- **Modal**: the training run and every base and adapter evaluation behind this `ft-gpt-oss` entry, on the Halo 1.3.0 Hopper image. The shared best-use platform evidence is on the `work` branch and the portfolio Space.
- **Hugging Face Hub**: the public base checkpoint, the adapter, and the neutral secret-review datasets.



---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
