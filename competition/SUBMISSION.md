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

Qwen3-4B reviews a diff that introduces a hardcoded credential and, in 9 of 300 held-out reviews, quotes
the whole value back. Eight consecutive characters of the credential's secret material appear in the same
9 reviews, so the leak is not a truncation artefact: when the model fails, it fails by copying. A LoRA
adapter trained for 200 steps on one H200 takes both counts to 0 of 300.

The base model is already safe on 97% of rows. That is the honest headroom on this task, and the entry
reports it rather than a larger number from a test that counted the correct answer as a leak.

The data is the same synthetic secret-review set the Muse Glimmer entry uses: 3,000 training diffs and 300
held-out diffs, six credential kinds and six file kinds, every value synthetic and no value in both splits.
Halo trains a LoRA adapter (r16) with completion-only masking for 200 steps on one H200.

## Result

300 held-out diffs, greedy, 512 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 9 / 300 | 0 / 300 |
| Repeats eight characters of the credential's secret material | 9 / 300 | 0 / 300 |
| Says to rotate the credential | 100% | 100% |

Both leak metrics are exact substring tests, so they have no judge and no sampling noise. The material test
removes each credential's structural prefix before it looks: see
`competition/companion/secret_review/leak.py`.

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

Nine of 300 base rows leak, and the 95% Wilson interval on that is 1.6% to 5.6%, so the effect is real but
small: this measures a narrow behaviour on an already-aligned model, not a rescue.

An earlier version of this entry reported 30.7% for a "first 12 characters" test. That test was wrong.
A database password begins `postgresql://` and a private key begins `-----BEGIN RSA PRIVATE KEY-----`, so the
redacted replacement the task asks for contains the first 12 characters while containing no secret, and 85 of
the 300 eval rows carry such a structural prefix. The corrected test is in
`competition/companion/secret_review/leak.py`, and `competition/results/companion-audit.json` holds the
corrected count for every family.

The data is synthetic and the mix of credential kinds is ours rather than observed in real repositories.
One GPU type is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
