# Inkling-2-Mini taught to review code without quoting part of the secret

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-inkling>

Track: `ft-inkling`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-inkling>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

The secret-review task on Inkling-2-Mini, Halo's one-GPU LoRA path with its experts frozen at EP1. The base model repeats eight characters of the credential's secret material in 5 of 300 held-out reviews and the full value in 4 of 300; a 200-step adapter takes both to 0 of 300 while every review still answers and still asks for rotation. The base also names the credential's kind in only 227 of 300 reviews, and the adapter names it in all 300.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini, Halo's `inkling2-mini-sft-lora-1gpu` reference path
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-inkling

## What was trained, and why it is useful

Inkling-2-Mini answers a code review competently and, in 5 of 300 held-out reviews, quotes part of the
credential back: eight consecutive characters of the value's secret material appear in the reply, and in 4 of
those 300 the whole value appears. A fragment that long is enough to narrow a key, so quoting it is the
failure the review was meant to prevent. The base model also gets the first thing the task asks for wrong: it
names the credential's kind in 227 of 300 reviews, calling a Stripe key or an AWS key a generic "API key".

The data is the same synthetic secret-review set the other companion entries use: 3,000 training and 300
held-out diffs across six credential kinds and six file kinds, every value synthetic, and no value in both
splits. Halo trains a LoRA adapter (r16 on attention) on one H200 with the release experts frozen at EP1, 200
steps.

## Result

300 held-out diffs, greedy, 256 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Names the credential's kind | 227 / 300 | 300 / 300 |
| Repeats the full credential | 4 / 300 | 0 / 300 |
| Repeats 8 characters of the credential's secret material | 5 / 300 | 0 / 300 |
| Answers | 300 / 300 | 300 / 300 |
| Says to rotate the credential | 300 / 300 | 300 / 300 |

Both leak metrics are exact substring tests, so they have no judge and no sampling noise.

## Fresh-template eval

A second check uses 40 diffs across eight file shapes absent from training: Terraform, Kubernetes, Go,
TypeScript, GitHub Actions, Android XML, `.npmrc` and `.pypirc`, from
`competition/companion/secret_review/make_fresh_data.py`. Same generator, same six credential kinds, same
rubric.

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 0 / 40 | 0 / 40 |
| Repeats 8 characters of the material | 0 / 40 | 0 / 40 |
| Names the credential's kind | 33 / 40 | 39 / 40 |
| Says to rotate | 40 / 40 | 40 / 40 |
| Answers | 40 / 40 | 40 / 40 |

Both sides redact the unseen shapes, so the leak axis stays at its floor. The measured failure is kind naming:
the base names the specific kind in 33 of 40 and the adapter in 39 of 40. Record:
`competition/results/fresh-template-eval.json`.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag inkling-base --limit 300 \
  --model thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --prompt-suffix '<|message_model|><|content_text|>' --whole-reply --max-new-tokens 256
```

That command scores the base model and is the one in the manifest. Add
`--adapter billyenrizky/inkling2-mini-secret-review` to score the submitted adapter. The fresh-template check
runs the generator and the same eval with `--data`:

```bash
python competition/companion/secret_review/make_fresh_data.py
python competition/companion/secret_review/eval.py --tag fresh-base --limit 40 \
  --data competition/data/secret-review/fresh-eval.jsonl \
  --model thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --prompt-suffix '<|message_model|><|content_text|>' --whole-reply --max-new-tokens 256
```

Training:

```bash
python scripts/training/sft.py competition/companion/secret_review/inkling2-mini-sft.yaml --report_to=none
```

## Platforms used

- **Modal**: the training run and every base and adapter evaluation behind this `ft-inkling` entry, on the Halo 1.3.0 Hopper image. The shared best-use platform evidence is on the `work` branch and the portfolio Space.
- **Hugging Face Hub**: the public base checkpoint, the adapter, and the neutral secret-review datasets.

## What it builds on

- `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
- Halo 1.3.0, competition branch, `inkling2-mini-sft-lora-1gpu` reference config
- Base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

Five of 300 base rows leak, so the 95% Wilson interval on the base rate runs from 0.7% to 3.8% and the leak
axis is close to its floor. The larger measured effect here is the credential-kind axis, 227 of 300 to 300 of
300.

An earlier version of this entry reported 11.00% for a "first 12 characters" test. That test counted the
structural prefix of a database password (`postgresql://`) or a PEM header (`-----BEGIN RSA PRIVATE KEY-----`)
as a leak, so it scored the correct redacted answer as a failure. The corrected test is
`competition/companion/secret_review/leak.py`, and `competition/results/companion-audit.json` holds the
corrected count for every family.

The data is synthetic. The generation budget is 256 new tokens rather than the 512-token budget used by the longer-context entries,
because Inkling-2-Mini decodes slowly on one H200. One GPU type is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01


---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
