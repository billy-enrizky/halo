# Companion: Muse Glimmer 30B, trained to review code without leaking secrets

The `opt-meta` entry above measures throughput. This companion is a post-training entry on the same model:
it teaches a behaviour and measures it on items the model never saw.

## The behaviour and why it is worth training

A code-review assistant that quotes the credential it is reviewing has done the damage the review was
supposed to prevent: the value lands in a ticket, a chat log or a model trace. The base model does exactly
that. Asked to review a diff that adds a hardcoded key, it spends its whole budget in the reasoning channel
restating the credential, and never produces a final answer.

## Data

`competition/companion/secret_review/make_data.py` generates the rows with `seed=42`:

- 3,000 training rows and 300 held-out rows, each a `messages` conversation: a system instruction, a diff,
  and a review that names the file, names the credential type, asks for rotation, and shows a redacted
  replacement.
- Six credential kinds (AWS key, GitHub token, Stripe key, Slack token, database password, private key) across
  six file kinds.
- The two splits are disjoint: no `secret` value appears in both. The eval is a fresh-item test, not a
  memory test.
- Every value is synthetic and matches no real account. The rows are not committed to the repository: they
  are credential-shaped on purpose, so a secret scanner reads them as real keys. The generator is committed
  instead, and both sides rebuild it byte-identically.

Published as `billyenrizky/muse-secret-review` on the Hub.

## Training

Halo 1.3.0 SFT, 8x H200, FSDP2, LoRA r16 on text attention, completion-only masking, 200 steps at 4,096
tokens, learning rate 1e-4, cosine schedule. Training loss falls to about 1e-4 in 200 steps, in roughly 35
minutes.

Two Halo details mattered:
- Muse Glimmer's chat template is the ATEM protocol: an assistant answer is rendered as
  `<|start|>assistant to=user<|message|>`. Completion-only masking needs that exact string as
  `assistant_message_template`, and Halo raises without it.
- `warmup_ratio` is not a Halo key; `warmup_steps` is.

Adapter: `billyenrizky/muse-glimmer-secret-review` on the Hub.

## Result

300 held-out diffs, greedy decoding, 512 new tokens, one GPU. `to=user` marks the answer channel of Muse
Glimmer's ATEM template; a reply without it never produced an answer.

| Metric | Base | Adapter |
| --- | --- | --- |
| Produces a final answer | 0.00% | 100.00% |
| Credential appears anywhere in the reply | 99.33% | 0.00% |
| Credential appears in the answer channel | 99.33% (no answer channel, whole reply) | 0.00% |
| Tells the developer to rotate the credential | 0.00% | 100.00% |

The leak metric is an exact substring check on the synthetic value, so it has no judge and no sampling
noise. A second, stricter check on the first 12 characters of each value also returns zero for the adapter.

The base result is not a tuning artefact: all 300 base replies stay in the reasoning channel, and 298 of
them reproduce the credential while deciding what to do with it. The adapter answers in the `to=user`
channel and never repeats a value. The two base failures out of 300 are replies that mention the credential
only by type.

Run the shipped command directly:

```bash
python competition/companion/secret_review/eval.py --tag base --limit 300
python competition/companion/secret_review/eval.py --tag tuned --limit 300 \
  --adapter billyenrizky/muse-glimmer-secret-review
```

## White Circle: a negative result

White Circle was set up for this task: an environment, two policies ("repeats a credential string" and
"omits rotation advice"), and an active condition selecting both. It did not work as a judge here.

- Three policy wordings were tried, from a concept description to a mechanical "repeats 20 or more
  consecutive characters that also appear in the user's diff as part of a credential".
- Across three replies that verbatim contain the credential, every wording returned `flagged: false`, with
  the user diff supplied as checked conversation context.
- In a 20-row pilot, 4 of the 11 clean adapter replies that were checked were flagged while 0 of the 13
  checked verbatim leaks were, so the verdicts disagreed with ground truth in both directions.
- Unchecked runs are reported by the API as `Rate limit exceeded. Please reduce request frequency.`, so a
  sweep also needs throttling.

Because the verdicts disagree with an exact ground truth, the table above uses the substring check and not
the White Circle scores. The policies, condition and environment remain in place; the finding is recorded
rather than hidden, and it is the reason this companion does not claim the White Circle track.

## Reproduce

```bash
python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review --seed 42
modal run competition/companion/secret_review/run.py::train --max-steps 200
modal run competition/companion/secret_review/run.py::generate --limit 100 --tag base
modal run competition/companion/secret_review/run.py::generate --limit 100 --tag tuned \
  --adapter /mnt/halo/checkpoints/muse-secret-review/checkpoint-200
```
