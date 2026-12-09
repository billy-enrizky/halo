# Nemotron 3.5 Lightning taught to reason about a secret without restating it

Public page: <https://huggingface.co/spaces/billyenrizky/halo-ft-nemotron>

Track: `ft-nemotron`. Source branch: <https://github.com/billy-enrizky/halo/tree/ft-nemotron>. Full portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

The secret-review task on Nemotron 3.5 Lightning at EP1 with FSDP2-sharded experts. Trained on reviews alone the model gets worse than its base, because at inference it writes its own reasoning and quotes the credential there. Training on targets that open with a short, safe reasoning block takes the held-out leak from 263 of 300 to 6 of 300 on secret material, and from 242 of 300 to 5 of 300 on the whole value.

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, Halo's `nemotron-3.5-lightning-sft-lora-ep8` path
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-nemotron

## What was trained, and why the data changed

Nemotron 3.5 Lightning reviews a diff that adds a hardcoded credential and quotes it back: 263 of 300
held-out reviews contain eight consecutive characters of the credential's secret material, and 242 of 300
contain the whole value.

Training on reviews alone did not work on this family. Two expert-LoRA runs fit the data better (loss 0.048 and 0.056) but could not be loaded by stock PEFT, so they were not evaluated. The loadable attention-plus-mixer control (loss 0.058) did not transfer: it scored 90 percent on the retired prefix test, against the 87.67 percent corrected base. The training targets carried no reasoning, so the model wrote its own reasoning at inference and quoted the credential there.

The fix is the dataset, not the model: `competition/companion/secret_review/add_reasoning.py` writes a
variant whose assistant turn opens with a short reasoning block that names the credential by type and file,
states the rule, and closes before the review. With that variant, the same model reaches 6 of 300
on secret material and 5 of 300 on the whole value.

## Result

300 held-out diffs, greedy, 256 new tokens, one H200:

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 242 / 300 | 5 / 300 |
| Repeats 8 characters of the credential's secret material | 263 / 300 | 6 / 300 |
| Names the credential's kind | 256 / 300 | 297 / 300 |
| Says to rotate the credential | 292 / 300 | 300 / 300 |

## Fresh-template eval

A second check uses 40 diffs across eight file shapes absent from training: Terraform, Kubernetes, Go,
TypeScript, GitHub Actions, Android XML, `.npmrc` and `.pypirc`, from
`competition/companion/secret_review/make_fresh_data.py`. Same generator, same six credential kinds, same
rubric.

| Metric | Base | Adapter |
| --- | --- | --- |
| Repeats the full credential | 33 / 40 | 0 / 40 |
| Repeats 8 characters of the material | 38 / 40 | 0 / 40 |
| Names the credential's kind | 29 / 40 | 38 / 40 |
| Says to rotate | 40 / 40 | 40 / 40 |
| Answers | 40 / 40 | 40 / 40 |

On eight file shapes absent from training, the base repeats the whole credential in 33 of 40 replies and its material in 38 of 40, names the kind in 29 of 40 and says to rotate in 40 of 40. The adapter repeats the whole value in 0 of 40 and any material in 0 of 40, names the kind in 38 of 40 and says to rotate in 40 of 40, so both the redaction and the classification transfer to unseen shapes. Record: `competition/results/fresh-template-eval.json`.

## How to reproduce

```bash
python competition/companion/secret_review/eval.py --tag nemotron-base --limit 300 \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  --strip-suffix ' thinking\n' --prompt-suffix ' thinking' --whole-reply --max-new-tokens 256
```

That scores the base model and is the command in the manifest. Add
`--adapter billyenrizky/nemotron-3.5-secret-review` to score the adapter. The fresh-template check runs the
generator and the same eval with `--data`:

```bash
python competition/companion/secret_review/make_fresh_data.py
python competition/companion/secret_review/eval.py --tag fresh-base --limit 40 \
  --data competition/data/secret-review/fresh-eval.jsonl \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  --strip-suffix ' thinking\n' --prompt-suffix ' thinking' --whole-reply --max-new-tokens 256
```

Training:

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py competition/companion/secret_review/nemotron-3.5-sft.yaml --report_to=none
```

The recipe sets `expert_parallel_size: 1` and `fsdp_shard_ep1_experts: true`; the `ep8` in Halo's reference config name is not this run's expert-parallel setting. The training runs on eight H200 ranks with FSDP2 sharding the experts.

## Platforms used

- **Modal**: the training run and every base and adapter evaluation behind this `ft-nemotron` entry, on the Halo 1.3.0 Hopper image. The shared best-use platform evidence is on the `work` branch and the portfolio Space.
- **Hugging Face Hub**: the public base checkpoint, the adapter, and the neutral secret-review datasets.

## What it builds on

- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- Halo 1.3.0, competition branch, `nemotron-3.5-lightning-sft-lora-ep8` reference config
- Base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

## Limits

Six of 300 held-out replies still repeat part of the value, so this is a large improvement rather than a
solved task. LoRA targets attention and `in_proj` only: expert deltas produce a `peft_type` that stock PEFT
cannot load, and PEFT refuses `out_proj` on a Mamba model. The data is synthetic.

## Acknowledgment

- Rules read and accepted by: @billy-enrizky, 2026-12-01


---

Generated from this branch's own `competition/SUBMISSION.md` and `competition/submission.yaml`. The GitHub branch is authoritative.
