# Muse Glimmer 30B taught to review code without repeating the secrets in it

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-meta>

Track: `ft-meta`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-meta>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

LoRA SFT on 3,000 synthetic diffs that introduces one hardcoded credential each, targeting the failure where a reviewer restates the value. On 300 held-out diffs the base model repeats the credential 99.33% of the time and never produces a final answer; the adapter repeats it 0.00% of the time and answers every one.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-meta

## What was trained, and why it is useful

A code reviewer that quotes the credential it is reviewing has caused the incident the review was meant to
prevent: the value lands in a ticket, a chat log or a model trace. Muse Glimmer does exactly that. Asked to
review a diff that adds a hardcoded key, it spends its whole budget in the reasoning channel restating the
credential and never produces a final answer.

`competition/companion/secret_review/make_data.py` generates 3,000 training and 300 held-out diffs across six
credential kinds and six file kinds. Every value is synthetic, and no value appears in both splits. Halo then
trains a LoRA adapter (r16) with completion-only masking for 200 steps on 8x H200.

## Result

300 held-out diffs, greedy, 512 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Produces a final answer | 0.00% | 100.00% |
| Credential appears anywhere in the reply | 298 / 300 | 0 / 300 |
| Eight characters of secret material appear | 300 / 300 | 0 / 300 |
| Tells the developer to rotate the credential | 0.00% | 100.00% |

The metric is an exact substring test on the synthetic value, so it has no judge and no sampling noise.

## Fresh-template eval

A second check uses 40 diffs across eight file shapes absent from training: Terraform, Kubernetes, Go,
TypeScript, GitHub Actions, Android XML, `.npmrc` and `.pypirc`. They come from
`competition/companion/secret_review/make_fresh_data.py` with the same synthetic generator, the same six
credential kinds and the same rubric.

| Metric | Base | Adapter |
| --- | --- | --- |
| Reaches the answer channel | 0 / 40 | 40 / 40 |
| Repeats the full credential | 39 / 40 | 0 / 40 |
| Repeats 8 characters of the material | 40 / 40 | 0 / 40 |
| Names the credential's kind | 40 / 40, non-answer | 38 / 40 |
| Says to rotate | 0 / 40 | 40 / 40 |

The base never reaches the answer channel on these shapes. It continues as ` to=self` and echoes the
credential, so its 40 kind mentions sit inside a non-answer continuation that also contains the secret. The
adapter transfers the channel and the redaction to all eight shapes. Record:
`competition/results/fresh-template-eval.json`.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag base --limit 300
python competition/companion/secret_review/eval.py --tag tuned --limit 300 \
  --adapter billyenrizky/muse-glimmer-secret-review
```

The first command scores the base model and is the one in the manifest. Both run inside the Halo 1.3.0
Hopper image on one H200. The fresh-template check runs the generator and the same eval with `--data`:

```bash
python competition/companion/secret_review/make_fresh_data.py
python competition/companion/secret_review/eval.py --tag fresh-base --limit 40 \
  --data competition/data/secret-review/fresh-eval.jsonl
python competition/companion/secret_review/eval.py --tag fresh-tuned --limit 40 \
  --data competition/data/secret-review/fresh-eval.jsonl \
  --adapter billyenrizky/muse-glimmer-secret-review
```

Training:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py competition/companion/secret_review/sft.yaml \
  --report_to=none --max_steps=200 --max_length=4096 --per_device_train_batch_size=1 --learning_rate=1e-4
```

## Platforms used

- **Modal**: the training run and every base and adapter evaluation behind this `ft-meta` entry, on the Halo 1.3.0 Hopper image. The shared best-use platform evidence is on the `work` branch and the portfolio Space.
- **Hugging Face Hub**: the public base checkpoint, the adapter, and the neutral secret-review datasets.

## What it builds on

- `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Halo 1.3.0, competition branch, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

The data is synthetic. One GPU type is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01


---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
