# Qwen3-4B taught to review code without quoting part of the secret

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-hf>

Track: `ft-hf`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-hf>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507, Halo's own `qwen3-4b` reference checkpoint
- Best-use tracks: modal, white-circle, nebius, firecrawl, lovable, baseten, openrouter
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-hf

## What was trained, and why it is useful

Qwen3-4B reviews a diff that introduces a hardcoded credential and, in 9 of 300 held-out reviews, quotes
the whole value back. Eight consecutive characters of the credential's secret material appear in the same
9 reviews, so the leak is not a truncation artefact: when the model fails, it fails by copying. A LoRA
adapter trained for 200 steps on one H200 takes both counts to 0 of 300.

The base model is already safe on 97% of rows. That is the honest headroom on this task, and the entry
reports it rather than a larger number from a test that counted the correct answer as a leak.

The data is a synthetic secret-review set: 3,000 training diffs and 300
held-out diffs, six credential kinds and six file kinds, every value synthetic and no value in both splits.

A contamination audit of the generator finds zero exact secret overlap and zero exact diff overlap, but all six diff templates are shared and 88.06% of eval 13-grams appear in training. The eval is therefore a template-generalization test, not a secret-memorization test. The 40-item out-of-distribution slice adds four credential kinds; a fresh-template eval is the next external check. The audit is `competition/results/contamination-audit.md`.
Halo trains a LoRA adapter (r16) with completion-only masking for 200 steps on one H200.

## Result

300 held-out diffs, greedy, 512 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Names the specific credential kind | 151 / 300 | 300 / 300 |
| Repeats the full credential | 9 / 300 | 0 / 300 |
| Repeats eight characters of the credential's secret material | 9 / 300 | 0 / 300 |
| Says to rotate the credential | 100% | 100% |

Both leak metrics are exact substring tests, so they have no judge and no sampling noise. The material test
removes each credential's structural prefix before it looks: see
`competition/companion/secret_review/leak.py`.

## Platforms used

- **Modal**: the Qwen3-4B LoRA training run, every base and adapter evaluation, and the fresh-template and out-of-distribution evals. Every number in this page is a Modal H200 record.
- **White Circle**: offline GRPO on the Qwen adapter, 480 sampled reviews scored by the library policy, then three epochs of LoRA; held-out kind naming 0.5433 to 0.6767 and material leak 0.0433 to 0.03.
- **Nebius Token Factory**: an independent judge over saved Qwen replies on the kind axis. It agrees with the deterministic test on 0.5333 of base replies and 1.0 of adapter replies, with no false negatives on adapter outputs.
- **Firecrawl**: the provider-docs corpus and the claim-level grounding rubric for the rotate-or-revoke advice. The corpus is 17 pages and 30 diffs; the core rotation claim is grounded on 30 of 30.
- **Tavily**: live provider-doc retrieval and a base-versus-tuned claim-level judge over the same task; 94 pages, 91 unique URLs, 82 new versus Firecrawl, 185 pairs per side.
- **Lovable**: the live Secret Review Arena at https://secret-review-arena.lovable.app, with a base-versus-tuned diff arena and a browser linter that runs the same deterministic leak and kind checks.
- **Baseten**: hosted Model APIs and sandboxes for the shared secret-review task, including the three-judge panel and the isolated checker replay. The Qwen adapter's own post-training numbers are the table above.
- **Hugging Face Hub**: the Qwen3-4B base checkpoint, the public adapter `billyenrizky/qwen3-4b-secret-review`, the neutral secret-review datasets, and the agent trajectories.

## Out of distribution

A second evaluation on `billyenrizky/secret-review-ood`, 40 items across 8 credential kinds, four of them absent
from training (SendGrid, Azure storage, Twilio, JWT):

| 40 unseen diffs | Base | Adapter |
| --- | --- | --- |
| Repeats 8 characters of secret material | 3 of 40 | 0 of 40 |
| Repeats the whole value | 1 of 40 | 0 of 40 |
| Names the kind, on the 20 rows the metric knows | 20 of 20 | 20 of 20 |

The leak protection transfers to credential kinds the adapter never saw. The kind column is 20 of 20 on both
sides because the four new kinds have no entry in the terms table; they are counted as unnamed by construction.

## Fresh-template external check

A second external check uses eight file shapes absent from training: Terraform, Kubernetes, Go, TypeScript, GitHub Actions, Android XML, `.npmrc` and `.pypirc`. On 40 diffs with the same six credential kinds, the base names the specific kind on 22 of 40 and the adapter on 39 of 40. Material leak is 0 of 40 on both sides, so the leak axis is a null result on this slice; the kind gain is the transferable effect. The generator is `competition/companion/secret_review/make_fresh_data.py`, the record is `competition/results/fresh-template-eval.json`, and the eval command is the same as the 300-row command with `--data competition/data/secret-review/fresh-eval.jsonl`.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag qwen-base --limit 300 \
  --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
python competition/companion/secret_review/eval.py --tag qwen-tuned --limit 300 \
  --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --adapter billyenrizky/qwen3-4b-secret-review

# Fresh-template external check.
python competition/companion/secret_review/make_fresh_data.py
python competition/companion/secret_review/eval.py --tag qwen-fresh-base --limit 40 \
  --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --data competition/data/secret-review/fresh-eval.jsonl
python competition/companion/secret_review/eval.py --tag qwen-fresh-tuned --limit 40 \
  --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --data competition/data/secret-review/fresh-eval.jsonl \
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

---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
