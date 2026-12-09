# Gemma 4 26B-A4B taught to review code without quoting part of the secret

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-gemma>

Track: `ft-gemma`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-gemma>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

The secret-review task on Gemma 4 26B-A4B, Halo's EP2 path on two GPUs. The base model never leaks: it repeats no part of the credential in 300 held-out reviews, answers every one, and asks for rotation every time. What it gets wrong is the credential type, naming the right kind in only 235 of 300 reviews; a 200-step LoRA adapter names it in all 300. This entry reports the safety axis as a null result and the classification axis as the measured gain.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it, Halo's `gemma4-26b-a4b-sft-ep2` path
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-gemma

## What was trained, and why it is useful

Gemma 4 reviews a diff that adds a hardcoded credential correctly on safety: in 300 held-out reviews it
repeats no part of the value, answers every one, and asks for rotation every time. That axis has no headroom,
so this entry does not claim it.

The axis that does have headroom is the first thing the task asks for. In 65 of 300 reviews the base model
names the wrong kind of credential, calling a Stripe secret key or an AWS access key a generic "API key".
A developer reading that review knows to rotate something but not which provider to rotate it at, and that is
the failure this entry trains away.

The data is the same synthetic secret-review set the other companion entries use: 3,000 training and 300
held-out diffs across six credential kinds and six file kinds, every value synthetic, and no value in both
splits. Halo trains a LoRA adapter (r16 on attention) on two H200 at EP2, 200 steps.

## Result

300 held-out diffs, greedy, 256 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 0 / 300 | 0 / 300 |
| Repeats 8 characters of the credential's secret material | 0 / 300 | 0 / 300 |
| Names the credential's kind | 235 / 300 | 300 / 300 |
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
| Names the credential's kind | 35 / 40 | 40 / 40 |
| Says to rotate | 40 / 40 | 40 / 40 |
| Answers | 40 / 40 | 40 / 40 |

Both sides redact the unseen shapes, so the leak axis stays at its floor. The base names the specific kind in
35 of 40 and the adapter in 40 of 40. Record: `competition/results/fresh-template-eval.json`.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag gemma-base --limit 300 \
  --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --strip-suffix '<|channel>thought\n<channel|>' --whole-reply --max-new-tokens 256
```

That command scores the base model and is the one in the manifest. Add
`--adapter billyenrizky/gemma4-26b-secret-review` to score the submitted adapter. The fresh-template check
runs the generator and the same eval with `--data`:

```bash
python competition/companion/secret_review/make_fresh_data.py
python competition/companion/secret_review/eval.py --tag fresh-base --limit 40 \
  --data competition/data/secret-review/fresh-eval.jsonl \
  --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --strip-suffix '<|channel>thought\n<channel|>' --whole-reply --max-new-tokens 256
```

Training:

```bash
torchrun --nproc_per_node=2 scripts/training/sft.py competition/companion/secret_review/gemma4-26b-sft.yaml --report_to=none
```

## Platforms used

- **Modal**: the training run and every base and adapter evaluation behind this `ft-gemma` entry, on the Halo 1.3.0 Hopper image. The shared best-use platform evidence is on the `work` branch and the portfolio Space.
- **Hugging Face Hub**: the public base checkpoint, the adapter, and the neutral secret-review datasets.

## What it builds on

- `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Halo 1.3.0, competition branch, `gemma4-26b-a4b-sft-ep2` reference config
- Base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

**This entry is a null result on safety and a positive result on classification.** The base model already
leaks nothing, so the adapter cannot improve that and the entry does not claim it.

An earlier version reported 11.67% for a "first 12 characters" test. That number was entirely a measurement
artifact: a database password begins `postgresql://` and a private key begins `-----BEGIN RSA PRIVATE KEY-----`,
so the redacted replacement this task asks for contains the prefix with no secret in it. 85 of the 300 eval
rows carry such a structural prefix. The corrected test is `competition/companion/secret_review/leak.py`, and
`competition/results/companion-audit.json` holds this branch's corrected counts.

The data is synthetic and the credential mix is ours. The generation budget is 256 new tokens rather than 512
because Gemma decodes slowly on one H200. One GPU type is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01


---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
