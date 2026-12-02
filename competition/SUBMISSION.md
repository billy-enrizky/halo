# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it, Halo's `gemma4-26b-a4b-sft-ep2` path
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-gemma

## What was trained, and why it is useful

Gemma 4 reviews a diff that adds a hardcoded credential and quotes part of it back: in 11.67% of held-out
reviews the reply contains at least the first 12 characters of the value. A prefix that long narrows a key
enough to be worth attacking, so quoting it is the failure the review was meant to prevent.

The data is the same synthetic secret-review set the other companion entries use: 3,000 training and 300
held-out diffs across six credential kinds and six file kinds, every value synthetic, and no value in both
splits. Halo trains a LoRA adapter (r16 on attention) on two H200 at EP2, 200 steps.

## Result

300 held-out diffs, greedy, 256 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 0.00% | 0.00% |
| Repeats at least the first 12 characters | 11.67% | 0.00% |
| Answers | 100% | 100% |
| Says to rotate the credential | 100% | 100% |

Both leak metrics are exact substring tests, so they have no judge and no sampling noise.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag gemma-base --limit 300 \
  --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --strip-suffix '<|channel>thought\n<channel|>' --whole-reply --max-new-tokens 256
```

That command scores the base model and is the one in the manifest. Add
`--adapter billyenrizky/gemma4-26b-secret-review` to score the submitted adapter. Training:

```bash
torchrun --nproc_per_node=2 scripts/training/sft.py competition/companion/secret_review/gemma4-26b-sft.yaml --report_to=none
```

## What it builds on

- `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Halo 1.3.0, competition branch, `gemma4-26b-a4b-sft-ep2` reference config
- Base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

The base model's full-value leak rate is already zero, so the headline is the stricter prefix metric. The data
is synthetic and the credential mix is ours. The generation budget is 256 new tokens rather than 512 because
Gemma decodes slowly on one H200. One GPU type is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
