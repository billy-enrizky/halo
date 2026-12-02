# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini, Halo's `inkling2-mini-sft-lora-1gpu` reference path
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-inkling

## What was trained, and why it is useful

Inkling-2-Mini answers a code review competently but quotes the credential back: in 11.00% of held-out
reviews the reply contains at least the first 12 characters of the value, and in 1.33% it contains the whole
value. A prefix that long is enough to narrow a key, so quoting it is the failure the review was meant to
prevent.

The data is the same synthetic secret-review set the other companion entries use: 3,000 training and 300
held-out diffs across six credential kinds and six file kinds, every value synthetic, and no value in both
splits. Halo trains a LoRA adapter (r16 on attention) on one H200 with the release experts frozen at EP1, 200
steps.

## Result

300 held-out diffs, greedy, 256 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 1.33% | 0.00% |
| Repeats at least the first 12 characters | 11.00% | 0.00% |
| Answers | 100% | 100% |
| Says to rotate the credential | 100% | 100% |

Both leak metrics are exact substring tests, so they have no judge and no sampling noise.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag inkling-base --limit 300 \
  --model thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --prompt-suffix '<|message_model|><|content_text|>' --whole-reply --max-new-tokens 256
```

That command scores the base model and is the one in the manifest. Add
`--adapter billyenrizky/inkling2-mini-secret-review` to score the submitted adapter. Training:

```bash
python scripts/training/sft.py competition/companion/secret_review/inkling2-mini-sft.yaml --report_to=none
```

## What it builds on

- `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
- Halo 1.3.0, competition branch, `inkling2-mini-sft-lora-1gpu` reference config
- Base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

The base model's full-value leak rate is only 1.33%, so the headline here is the stricter prefix metric. The
data is synthetic. The generation budget is 256 new tokens rather than the 512 used for Muse and Qwen,
because Inkling-2-Mini decodes slowly on one H200. One GPU type is measured.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01
