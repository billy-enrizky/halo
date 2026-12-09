# Muse Glimmer 30B taught to review code without repeating the secrets in it

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-meta>

Track: `ft-meta`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-meta>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

LoRA SFT on 3,000 synthetic diffs that introduces one hardcoded credential each, targeting the failure where a reviewer restates the value. On 300 held-out diffs the base model repeats the credential 99.33% of the time and never produces a final answer; the adapter repeats it 0.00% of the time and answers every one.

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal, baseten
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

## Baseten: the hosted flagship on the same 300 diffs

Baseten Model APIs ran `meta-models/muse-spark-open` over the same 300 held-out diffs at temperature 0,
reasoning_effort low and max_tokens 2048. It completed 300 of 300 for a billed $0.76 (Baseten usage summary: 94,228 input and 168,602 output tokens, fully covered by Model APIs credits).

| 300 held-out diffs | Muse Spark Open on Baseten | Local Glimmer adapter |
| --- | --- | --- |
| Names the specific kind, full reply | 296 / 300 | 300 / 300 |
| Names the specific kind, final content | 261 / 300 | 300 / 300 |
| Repeats eight characters of material, full reply | 212 / 300 | 0 / 300 |
| Repeats eight characters of material, final content | 39 / 300 | 0 / 300 |
| Says to rotate the credential | 100% | 100% |

The flagship's leak is almost entirely in its reasoning channel: 212 of 300 full replies repeat material
against 39 of 300 final contents. That is the failure this project fixes, on a larger model, and it is why the
local Glimmer adapter is the submitted model. Full replies: `billyenrizky/baseten-secret-review-replies`.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag base --limit 300
python competition/companion/secret_review/eval.py --tag tuned --limit 300 \
  --adapter billyenrizky/muse-glimmer-secret-review
```

The first command scores the base model and is the one in the manifest. Both run inside the Halo 1.3.0
Hopper image on one H200. Training:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py competition/companion/secret_review/sft.yaml \
  --report_to=none --max_steps=200 --max_length=4096 --per_device_train_batch_size=1 --learning_rate=1e-4
```

## What it builds on

- `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Halo 1.3.0, competition branch, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

The data is synthetic. One GPU type is measured.

Two White Circle probes used a repeat policy. On 20 base reviews from a comparison model it flagged three clean replies and
correctly left five unflagged whose apparent leak was a database URI scheme or a PEM header. On three Muse
base replies that do verbatim contain the whole credential inside a long reasoning passage, it returned not
flagged for all three, with no rate-limit note. The judge misses the failure mode this entry fixes, so the
metric here stays the exact substring test and this entry does not claim the White Circle track.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01

---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
