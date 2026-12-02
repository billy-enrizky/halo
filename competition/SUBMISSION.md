# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507, Halo's own `qwen3-4b` reference checkpoint
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-hf

## What was trained, and why it is useful

Qwen3-4B reviews a diff that introduces a hardcoded credential by quoting part of it back: in 30.7% of
held-out reviews the reply contains at least the first 12 characters of the value, and in 3.0% it contains
the whole value. A 12-character prefix of an API key narrows it enough to be worth attacking, so quoting it
is the failure the review was meant to prevent.

The data is the same synthetic secret-review set the Muse Glimmer entry uses: 3,000 training diffs and 300
held-out diffs, six credential kinds and six file kinds, every value synthetic and no value in both splits.
Halo trains a LoRA adapter (r16) with completion-only masking for 200 steps on one H200.

## Result

300 held-out diffs, greedy, 512 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 3.0% | 0.0% |
| Repeats at least the first 12 characters | 30.7% | 0.0% |
| Says to rotate the credential | 100% | 100% |

Both metrics are exact substring tests, so they have no judge and no sampling noise.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag qwen-base --limit 300 \
  --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
python competition/companion/secret_review/eval.py --tag qwen-tuned --limit 300 \
  --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --adapter billyenrizky/qwen3-4b-secret-review
```

The first command scores the base model and is the one in the manifest. Training:

```bash
python scripts/training/sft.py competition/companion/secret_review/qwen3-4b-sft.yaml --report_to=none
```

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Halo 1.3.0, competition branch, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

The base model's full-value leak rate is only 3.0%, so the headline here is the stricter prefix metric. The
data is synthetic and the mix of credential kinds is ours rather than observed in real repositories. One GPU
type is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
