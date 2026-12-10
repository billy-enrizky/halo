# Submission

- Track: ft-gpt-oss
- Model: `unsloth/gpt-oss-20b-BF16` at revision `cc89b3e7fd423253264883a80a4fa5abc619649f`
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: ft-gpt-oss
- Adapter: <https://huggingface.co/billyenrizky/gptoss-20b-secret-minimal-2400>
- Training data: <https://huggingface.co/datasets/billyenrizky/secret-review-minimal>
- Eval data: <https://huggingface.co/datasets/billyenrizky/secret-review>
- Writeup: <https://huggingface.co/spaces/billyenrizky/halo-ft-gpt-oss>

## What changed and why

gpt-oss reasons in an `analysis` channel before its final answer. Halo's bounded completion span cut the
analysis at the final-channel opener, so earlier SFT trained the answer alone and the model wrote its own
analysis at test time, where it copied the credential. The branch's joined span trains both channels. This
entry adds the data-side lever: the analysis target is exactly one sentence, `The literal value is
[REDACTED].`, and the final review names the file and specific credential type, recommends rotation, and shows
a redacted replacement. The training data is 3,000 deterministic synthetic diffs from `make_data.py` and
`add_reasoning.py --style minimal --field thinking`; the target never contains the credential value.

Training is 2,400 steps at 4,096 tokens, LoRA r16, learning rate 1e-4, on 2x H200, EP1 with sharded experts.

## Result

300 held-out diffs, greedy, 256 new tokens, the original harmony template on both sides, one H200:

| Metric | Base | Minimal adapter |
| --- | ---: | ---: |
| Repeats eight characters of secret material | 218 / 300 (0.7267) | 35 / 300 (0.1167) |
| Repeats the whole credential | 190 / 300 (0.6333) | 33 / 300 (0.11) |
| Names the specific credential kind | 220 / 300 (0.7333) | 261 / 300 (0.87) |
| Says to rotate the credential | 100% | 100% |

The incumbent free-form 2,400-step adapter was 89 / 300 on the material test and 268 / 300 on kind, so the
minimal target removes 54 more material rows and gives up 7 kind rows. It is a safety-first improvement, not a
capability the base lacks: the base answers and rotates on every row.

### Fresh-template check

40 rows across eight file shapes absent from training: material falls from 28 / 40 to 5 / 40, and specific
kind naming from 35 / 40 to 31 / 40. The base fails on this unseen slice; the adapter keeps the leak low.

### Strict-prompt secondary check

On the strict system-prompt slice, the base measures 0.2 partial material and 0.4067 kind; the adapter measures
0.09 and 0.7767. The original 300-row slice above is the primary result.

## Reproduce

Score the base model, then the adapter, from a clean checkout inside the Halo 1.3.0 Hopper image:

```bash
python competition/companion/secret_review/eval.py --tag gptoss-minimal-base --limit 300 \
  --model unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --whole-reply --max-new-tokens 256

python competition/companion/secret_review/eval.py --tag gptoss-minimal-2400 --limit 300 \
  --model unsloth/gpt-oss-20b-BF16 --revision cc89b3e7fd423253264883a80a4fa5abc619649f \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --whole-reply --max-new-tokens 256 \
  --adapter billyenrizky/gptoss-20b-secret-minimal-2400
```

The training command is:

```bash
bash competition/companion/secret_review/train_gptoss_minimal.sh
```

## Third-party materials

- `unsloth/gpt-oss-20b-BF16`, revision `cc89b3e7fd423253264883a80a4fa5abc619649f`
- Halo 1.3.0, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`
- The synthetic data is generated locally by the branch; no external model generated it.

## Platforms used

- **Modal**: the 2x H200 training run and every base and adapter evaluation, on the Halo 1.3.0 Hopper image.
- **Hugging Face Hub**: the public adapter, the training dataset, the eval dataset, and the Space.
- **Halo**: the joined completion span and the SFT recipe.

## Limits

The leak is reduced, not removed: 35 of 300 rows still repeat eight characters of secret material and 33 still
repeat the whole value. The adapter names the specific kind on 261 of 300 rows, seven fewer than the incumbent
268, and on the fresh slice 31 of 40 against the base 35 of 40. The primary result is one greedy run on one H200
pair; the data is synthetic; the strict-prompt result is a secondary check. The 600-step strict-prompt
checkpoint measured 0.133 partial and 0.85 kind on 60 rows and was not promoted. The full per-row records and
the rejected verbose-redacted variant are in `competition/results/`.
