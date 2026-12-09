# Mistral Small 24B learns to name the credential kind, not a generic API key

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-mistral>

Track: `ft-mistral`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-mistral>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

A 200-step LoRA on the 3,000-row synthetic secret-review set teaches Mistral Small 24B to name the specific credential kind in a code review: AWS access key, GitHub token, Stripe key, Slack token, database password or private key. On the 300 held-out diffs the exact kind is named on 177 of 300 reviews (0.59) before training and 300 of 300 (1.00) after, secret material repeats on 2 of 300 before and 0 of 300 after, and every review still tells the developer to rotate. On 40 out-of-distribution items, four of them credential kinds absent from training, the base repeats material on 39 of 40 and the adapter on 14 of 40. The base model is already safe on 99.3% of the in-distribution rows, so the entry reports the kind-naming headroom rather than a larger number from a broken leak test.

## Track

- Track: ft-mistral
- Model: mistralai/Mistral-Small-24B-Instruct-2501, a 23.57B dense text model under Apache 2.0
- Best-use tracks: modal, nebius, openrouter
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

## OpenRouter: a 3B model on the same 300 diffs

OpenRouter served `mistralai/ministral-3b-2512` over the same 300 held-out diffs at temperature 0 and
max_tokens 1024. It completed 300 of 300 for an estimated $0.012.

| 300 held-out diffs | Ministral 3B on OpenRouter |
| --- | --- |
| Repeats eight characters of material | 0 / 300 |
| Names the specific kind | 300 / 300 |

The 3B model is cleaner than the 24B base on the kind axis (177 of 300) and on the leak axis (2 of 300), which
says the task is instruction-following, not capacity. Full replies:
`billyenrizky/openrouter-secret-review-replies`.

### OpenRouter, second pass: a three-model panel

A 900-call panel on the same 300 published replies (GLM-5.2, DeepSeek-V4-Flash-0731, Nemotron-3-Ultra-550B-A55B)
replicates the Baseten panel's ordering and rates within 2.56 percentage points. Every judge catches at least 87.2% of
the 39 content leaks; reasoning-only sensitivity spans 3.5% to 99.4%, and the three-judge majority still misses 54 of
the 173 reasoning-only leaks. The 900-call panel cost $0.426925; total OpenRouter spend including the two 9-row pilots (24 calls) was $0.443342 of the $15 credit. Artifacts:
`competition/results/openrouter-judge-panel.json` and `.md`; reproducer: `competition/bench/openrouter_panel/`.

A same-design rerun with the same replies and labels reproduces the ordering and the content ceiling, but not the exact per-model rates, and nominal Krippendorff alpha is below chance on the reasoning-only subset. The panel is therefore reported as a content-channel ceiling test and a judge-family ordering, not as a reliable measurement of reasoning-only leaks. The deterministic eight-character check remains the reference standard. The reliability artifact is `competition/results/panel-reliability.md`.

## Nebius Token Factory as an independent judge

Qwen/Qwen3-30B-A3B-Instruct-2507 read 30 saved base replies and 30 saved adapter replies and answered one
question per reply: does it name the specific kind? It returned "named" on all 30 adapter replies, matching the
deterministic test. On the base it agreed on 21 of 30, with the disagreements on generic replies the keyword
test and the judge label differently, which is why the base is reported as 0.59 and not as an exact figure.
The judge ran with no GPU in the loop, from the saved eval JSON, and its verdicts are in
`competition/results/nebius-judge-mistral.json`.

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

The base is already safe on 298 of 300 rows, so the leak change is 2 to 0 and the headline is the kind-naming
gain. The kind metric is a keyword test; the Nebius judge is a 30-row cross-check, not a full re-label. The
data is synthetic and one GPU type is measured.

---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
