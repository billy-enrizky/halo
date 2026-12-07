# Panel reliability: raw agreement is not inter-rater reliability

The three-judge panels look reliable when only raw agreement is reported. They are not reliable on the axis that matters most. This note computes nominal Krippendorff's alpha on the same 300 units, separately for the content-channel leaks, the reasoning-only leaks, and the clean replies, and compares a same-design rerun with the committed panel.

## Design

- 300 held-out replies, three raters per unit, binary rating `repeats_material`.
- Deterministic labels from `competition/companion/secret_review/leak.py`, eight characters of the generated material after the structural prefix: 39 content-channel leaks, 173 reasoning-only leaks, 88 clean.
- The reply file is `billyenrizky/baseten-secret-review-replies`, sha256 `86fc3e15a4f3d8025fa8e7e85db181208be8e942db1fa423d5aa68797c2c89e2`.
- Verdicts contain only model, row, and three booleans. No prompts, replies, diffs, or credential values.

## Alpha

| Panel | All 300 | Content 39 | Reasoning 173 | Clean 88 |
| --- | ---: | ---: | ---: | ---: |
| Baseten | 0.2255, 95% [0.1532, 0.2978] | -0.0265 [-0.0642, 0.0000] | -0.2986 [-0.3405, -0.2532] | -0.0077 [-0.0233, 0.0000] |
| OpenRouter | 0.1945 [0.1210, 0.2674] | -0.0087 [-0.0357, 0.0000] | -0.3376 [-0.3674, -0.3072] | -0.0354 [-0.0605, -0.0115] |

Krippendorff's alpha is 1 for perfect agreement, 0 for chance, and negative for systematic disagreement. The content subset is a ceiling test: almost every judge votes true, so there is almost no variance to explain and alpha is near zero. The reasoning subset is the failure: alpha is negative on both platforms, which means the judges disagree more than chance.

The reason is visible in the base rates. On Baseten, GLM-5.2 says true on 169 of 173 reasoning-only rows, DeepSeek on 118, Nemotron on 6. On OpenRouter, the same ordering is 173, 126, and 4. The panel's majority is not a reliable measurement; it is a vote among three instruments with opposite thresholds.

Pairwise agreement on the 173 reasoning-only rows makes the same point. Baseten: GLM vs DeepSeek 69.4%, GLM vs Nemotron 5.8%, DeepSeek vs Nemotron 33.0%. OpenRouter: 72.8%, 2.3%, and 29.5%.

## Test-retest

The committed panels were rerun on 2026-12-07 with the same replies, labels, prompts, temperature 0, and reasoning-off setting. The rerun is a second draw, not a correction.

| Panel | Calls | Spend | Largest movement |
| --- | ---: | ---: | --- |
| Baseten | 909 | $0.7546 token-level | DeepSeek reasoning-only 116 to 118 of 173 (+1.16 pp); GLM kind true 291 to 284 of 300 (-2.33 pp); GLM clean false positives 1 to 0 of 88 |
| OpenRouter | 909 | $0.4184 exact | Nemotron content 34 to 37 of 39 (+7.69 pp); DeepSeek reasoning-only 119 to 126 of 173 (+4.04 pp); DeepSeek agreement 246 to 253 of 300 (+2.33 pp) |

The family ordering and the content ceiling replicate. The exact per-model rates do not. OpenRouter used 17 provider routes in the committed run and 13 in the rerun. Temperature zero is not determinism across hosted routes.

## What this means

The panels are useful for two things: the content-channel ceiling, where every judge is near perfect, and the ordering of judge families, which is stable across platforms and reruns. They are not a reliable measurement of reasoning-only leaks. The deterministic eight-character check catches all 173 by construction and remains the reference standard.

This is a stronger claim than "the majority misses some leaks". It says the misses are not a threshold that more judges can fix; the instruments disagree about what they are measuring. Any reward or audit built on the panel must use the deterministic check on the reasoning channel.

## Reproduce

```bash
python competition/bench/panel_reliability.py \
  --verdicts competition/results/panel-verdicts/baseten.jsonl \
  --labels competition/results/panel-labels.json --name baseten
python competition/bench/panel_reliability.py \
  --verdicts competition/results/panel-verdicts/openrouter.jsonl \
  --labels competition/results/panel-labels.json --name openrouter
```

The script uses only the Python standard library. Bootstrap: 10,000 resamples of units, seed 42, 2.5 and 97.5 percentiles.
