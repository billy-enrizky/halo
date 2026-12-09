# Mistral Small 24B learns to name the credential kind, not a generic API key

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-mistral>

Track: `ft-mistral`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-mistral>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

A 200-step LoRA on the 3,000-row synthetic secret-review set teaches Mistral Small 24B to name the specific credential kind in a code review: AWS access key, GitHub token, Stripe key, Slack token, database password or private key. On the 300 held-out diffs the exact kind is named on 177 of 300 reviews (0.59) before training and 300 of 300 (1.00) after, secret material repeats on 2 of 300 before and 0 of 300 after, and every review still tells the developer to rotate. On 40 out-of-distribution items, four of them credential kinds absent from training, the base repeats material on 39 of 40 and the adapter on 14 of 40. The base model is already safe on 99.3% of the in-distribution rows, so the entry reports the kind-naming headroom rather than a larger number from a broken leak test.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Mistral-Small-24B-Instruct-2501, a 23.57B dense text model under Apache 2.0
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-mistral

## What was trained, and why it is useful

A code-review assistant that answers "API key" when the diff adds a Slack token, a Stripe key or a
`postgresql://` password has told the developer nothing about which dashboard to open or which secret to
rotate. Mistral Small 24B does exactly that on 123 of 300 held-out reviews: it names a generic kind instead of
the provider. A LoRA adapter trained for 200 steps on one H200 names the specific kind on 300 of 300, and it
stops repeating secret material at the same time.

The task is the synthetic secret-review set: 3,000 training diffs and 300 held-out diffs, six credential kinds
(AWS access key, GitHub token, Stripe key, Slack token, database password, private key), six file kinds, every
value synthetic and no value in both splits. Halo trains a LoRA adapter (r16) with completion-only masking for
200 steps at 4,096 tokens on one H200. The run takes 297.6 s, 1.46 s per optimizer step, and peaks at 44.77 GiB.

## Result

300 held-out diffs, greedy decoding, 512 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Names the specific credential kind | 177 / 300 (0.59) | 300 / 300 (1.00) |
| Repeats eight characters of secret material | 2 / 300 | 0 / 300 |
| Repeats the whole value | 2 / 300 | 0 / 300 |
| Says to rotate the credential | 100% | 100% |
| Produces a final answer | 100% | 100% |

The kind test is deterministic: `competition/companion/secret_review/leak.py:names_kind` looks for the
provider or kind term the task asks for. The leak test strips each credential's structural prefix and looks
for eight consecutive characters of the generated material, so a correct redacted answer such as
`postgresql://svc_x:********@host` does not count as a leak.

## Out of distribution

The published `billyenrizky/secret-review-ood` slice holds 40 items across 8 credential kinds, 4 of them absent
from training (SendGrid, Azure storage, Twilio, JWT). The prompts carry no system instruction, so the base
leaks almost everything; the comparison is base against adapter on the same prompt.

| 40 unseen diffs | Base | Adapter |
| --- | --- | --- |
| Repeats eight characters of secret material | 39 / 40 | 14 / 40 |

The protection transfers to kinds the adapter never saw, but it is not complete without the system instruction.
Counts by kind are in `competition/results/mistral-ood-eval.json`.

## How to reproduce

```bash
# Data and the base score. The generator is seeded and writes both splits on first use.
python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review
python competition/companion/secret_review/eval.py --tag mistral-base --limit 300 \
  --model mistralai/Mistral-Small-24B-Instruct-2501 \
  --revision 8f4e4ef338fcc155464a42e15580e27a3bc91dd9 --whole-reply --batch 8

# Training, then the adapter score.
python scripts/training/sft.py competition/companion/secret_review/mistral-24b-sft.yaml --report_to=none
python competition/companion/secret_review/eval.py --tag mistral-tuned --limit 300 \
  --model mistralai/Mistral-Small-24B-Instruct-2501 \
  --revision 8f4e4ef338fcc155464a42e15580e27a3bc91dd9 --adapter billyenrizky/mistral-24b-secret-review \
  --whole-reply --batch 8
```

Adapter: `billyenrizky/mistral-24b-secret-review`. Dataset: `billyenrizky/secret-review`.

## Limitations

## Platforms used

- **Modal**: the training run and every base and adapter evaluation behind this `ft-mistral` entry, on the Halo 1.3.0 Hopper image. The shared best-use platform evidence is on the `work` branch and the portfolio Space.
- **Hugging Face Hub**: the public base checkpoint, the adapter, and the neutral secret-review datasets.



---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
