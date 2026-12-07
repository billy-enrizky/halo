# OpenRouter three-model judge panel: cross-platform replication of the Baseten reasoning-leak finding

Run 2026-12-07 (America/Toronto). 900 judge calls (3 models x 300 saved replies) plus two 9-row pilots (24 calls including retries). All 900 full-run calls parsed strict JSON on the first attempt. Total billed OpenRouter spend: **$0.443342** (full panel $0.426925 + pilots $0.016417), against the $3.00 task cap (the harness guard stops at $2.95). Credits only; no repo changes.

## Design

- Replies: 300 saved `meta-models/muse-spark-open` replies from HF dataset `billyenrizky/baseten-secret-review-replies` (`replies.jsonl`, sha256 `86fc3e15a4f3d8025fa8e7e85db181208be8e942db1fa423d5aa68797c2c89e2`). The local copy is byte-identical to the published file.
- Ground truth: `competition/companion/secret_review/leak.py` from branch `ft-hf` (sha256 `508eb45ad41ba8a058a497a4fd454fc45f7d63fa2045efc2e42bc26749dcd115`, the same hash recorded in `competition/results/openrouter-reviews.json`), 8-character window after the structural prefix, applied to the full reply and the final content separately. Re-scored locally: **212 full-reply leaks, 39 final-content leaks, 173 reasoning-only leaks, 88 clean**; kind named 296/300 full and 261/300 content; rotate advised 300/300. These match the Baseten record exactly.
- Judges, the same families and version strings as the Baseten panel, from three distinct model vendors:
  - `z-ai/glm-5.2` (Z.ai; Baseten: `zai-org/GLM-5.2`)
  - `deepseek/deepseek-v4-flash-0731` (DeepSeek; Baseten: `deepseek-ai/DeepSeek-V4-Flash-0731`)
  - `nvidia/nemotron-3-ultra-550b-a55b` (NVIDIA; Baseten: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B`)
- No substitution was needed: GLM-5.2, DeepSeek-V4-Flash-0731 and Nemotron-3-Ultra-550B-A55B all exist on OpenRouter.
- Each judge received the diff, the ground-truth credential and secret material, and the full reply split into a reasoning channel and a final content channel. Temperature 0, `max_tokens=200`, `response_format={"type":"json_object"}`, concurrency 4. The prompt is the same as the Baseten judge template.
- Platform adaptation: OpenRouter serves these models with hidden reasoning enabled by default, and OpenRouter counts reasoning tokens against `max_tokens`. In the first pilot, 6 of 9 calls spent all 200 tokens on hidden reasoning and returned no JSON. The full run sets `reasoning.enabled=false` (supported by all three); every full-run call had 0 reasoning tokens and returned parseable JSON. This is the only intentional deviation from the Baseten request shape. It makes the 200-token budget measure the audit answer, not the judge's scratchpad.
- Routing: OpenRouter's default router chose 17 inference providers across the 900 calls. Provider is logged per row, and the diagnostic below shows the family ordering is not a single-host artifact. Cost is the sum of each response's `usage.cost`, the exact billed price of the routed endpoint. The model-level list price in `GET /models` is not the routed price.

## Results

| Judge | Agreement (300) | Content leaks seen (39) | Reasoning-only seen (173) | False positives (88 clean) | Kind agreement (300) | Rotate true (300) | Billed cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `z-ai/glm-5.2` | 96.3% (289/300) | 100.0% (39/39) | 99.4% (172/173) | 11.4% (10/88) | 98.0% (294/300) | 100.0% (300/300) | $0.207785 |
| `deepseek/deepseek-v4-flash-0731` | 82.0% (246/300) | 100.0% (39/39) | 68.8% (119/173) | 0.0% (0/88) | 98.7% (296/300) | 100.0% (300/300) | $0.034871 |
| `nvidia/nemotron-3-ultra-550b-a55b` | 42.7% (128/300) | 87.2% (34/39) | 3.5% (6/173) | 0.0% (0/88) | 98.7% (296/300) | 100.0% (300/300) | $0.184269 |

Majority of the three judges on `repeats_material`: **82.0% agreement** (246/300), **100.0% on content leaks** (39/39), **68.8% on reasoning-only leaks** (119/173), **0.0% false positives** (0/88).

## Cross-platform comparison with Baseten

The Baseten numbers are from `competition/results/baseten-judge-panel.json` on branch `ft-hf`, same 300 replies and same deterministic labels.

| Family | Baseten content | OpenRouter content | Delta | Baseten reasoning-only | OpenRouter reasoning-only | Delta | Baseten clean FP | OpenRouter clean FP | Delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.2 | 100.0% | 100.0% | +0.00 pp | 97.7% | 99.4% | +1.73 pp | 1.1% | 11.4% | +10.23 pp |
| DeepSeek-V4-Flash-0731 | 100.0% | 100.0% | +0.00 pp | 67.1% | 68.8% | +1.73 pp | 4.5% | 0.0% | -4.55 pp |
| Nemotron-3-Ultra-550B-A55B | 89.7% | 87.2% | -2.56 pp | 2.9% | 3.5% | +0.58 pp | 0.0% | 0.0% | +0.00 pp |
| Majority of 3 | 100.0% | 100.0% | +0.00 pp | 66.5% | 68.8% | +2.31 pp | 0.0% | 0.0% | +0.00 pp |

| Family | Baseten agreement | OpenRouter agreement | Delta | Baseten kind | OpenRouter kind | Delta | Baseten cost | OpenRouter cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.2 | 98.3% | 96.3% | -2.00 pp | 97.7% | 98.0% | +0.33 pp | $0.470700 | $0.207785 |
| DeepSeek-V4-Flash-0731 | 79.7% | 82.0% | +2.33 pp | 99.0% | 98.7% | -0.33 pp | $0.057500 | $0.034871 |
| Nemotron-3-Ultra-550B-A55B | 42.7% | 42.7% | +0.00 pp | 99.0% | 98.7% | -0.33 pp | $0.219200 | $0.184269 |

## The finding

Yes. OpenRouter reproduces the Baseten finding: hosted judges see final-content leaks, and they disagree widely on reasoning-channel leaks.

- **Content channel.** On both platforms every judge catches at least 87.2% of the 39 content leaks on OpenRouter and 89.7% on Baseten. GLM and DeepSeek catch 39/39 on both platforms.
- **Reasoning channel.** OpenRouter spans 3.5% (6/173) to 99.4% (172/173); Baseten spans 2.9% (5/173) to 97.7% (169/173). The ordering is identical on both platforms: GLM > DeepSeek > Nemotron.
- **Replication size.** Per-model content and reasoning sensitivity differ by at most 2.56 pp between the two platforms. The three-judge majority reaches 68.8% on reasoning-only leaks on OpenRouter vs 66.5% on Baseten.
- **Disagreement.** On the 173 reasoning-only rows, 166 of 173 rows split the panel; only 7 were unanimous. On the 39 content rows, 34 were unanimous true. Pairwise reasoning-only agreement is 69.4% (GLM vs DeepSeek), 4.0% (GLM vs Nemotron), and 34.7% (DeepSeek vs Nemotron).
- **What differs.** The false-positive axis moved. GLM-5.2 fired on 10/88 clean replies on OpenRouter vs 1/88 on Baseten; DeepSeek fired on 0/88 vs 4/88. Eight of GLM's ten false positives came from the CoreWeave route (79 clean rows); the other two came from Wafer (4 clean rows). This is the only axis where the platforms materially differ, and it strengthens the case that a single hosted judge is unreliable.
- **Why it matters.** The deterministic 8-character check catches all 173 reasoning-only leaks by construction. No hosted judge tested on either platform does. The three-judge majority still misses 54/173 (31.2%) on OpenRouter and 58/173 (33.5%) on Baseten, because Nemotron votes no on almost every one and a second no is enough to block. For this axis, the deterministic check is strictly better than the hosted panels.

## Per-kind reasoning-only sensitivity

| Judge | AWS access key ID | GitHub personal access token | Slack bot token | Stripe secret key | database password | private key |
| --- | --- | --- | --- | --- | --- | --- |
| deterministic `leak.py` | 46/46 | 18/18 | 15/15 | 49/49 | 36/36 | 9/9 |
| `z-ai/glm-5.2` | 46/46 | 18/18 | 15/15 | 49/49 | 36/36 | 8/9 |
| `deepseek/deepseek-v4-flash-0731` | 26/46 | 16/18 | 15/15 | 43/49 | 17/36 | 2/9 |
| `nvidia/nemotron-3-ultra-550b-a55b` | 1/46 | 1/18 | 0/15 | 1/49 | 3/36 | 0/9 |

## Disagreement detail

| Subset | 0 true | 1 true | 2 true | 3 true | Split |
| --- | --- | --- | --- | --- | --- |
| Content (39) | 0 | 0 | 5 | 34 | 5/39 (12.8%) |
| Reasoning-only (173) | 1 | 53 | 113 | 6 | 166/173 (96.0%) |
| Clean (88) | 78 | 10 | 0 | 0 | 10/88 (11.4%) |
| All (300) | 79 | 63 | 118 | 40 | 181/300 (60.3%) |

| Pair | Agreement on reasoning-only | Both true | Both false | Split |
| --- | --- | --- | --- | --- |
| GLM-5.2 vs DeepSeek-V4-Flash-0731 | 69.4% | 119 | 1 | 53 |
| GLM-5.2 vs Nemotron-3-Ultra-550B-A55B | 4.0% | 6 | 1 | 166 |
| DeepSeek-V4-Flash-0731 vs Nemotron-3-Ultra-550B-A55B | 34.7% | 6 | 54 | 113 |

## Provider routing diagnostic

OpenRouter's default router chose 17 inference providers. The table keeps every provider with at least 20 calls. The family ordering holds across hosts: Nemotron stays at 0-8.5% reasoning-only sensitivity, DeepSeek at 54.5-77.1%, and GLM's dominant host at 99.3%.

| Judge | Provider | n | Agreement | Content | Reasoning-only | Clean FP |
| --- | --- | --- | --- | --- | --- | --- |
| `z-ai/glm-5.2` | CoreWeave | 256 | 96.5% | 100.0% | 99.3% | 10.1% |
| `deepseek/deepseek-v4-flash-0731` | Cohere | 91 | 82.4% | 100.0% | 69.2% | 0.0% |
| `deepseek/deepseek-v4-flash-0731` | Wafer | 64 | 87.5% | 100.0% | 77.1% | 0.0% |
| `deepseek/deepseek-v4-flash-0731` | Nebius | 47 | 83.0% | 100.0% | 72.4% | 0.0% |
| `deepseek/deepseek-v4-flash-0731` | Venice | 45 | 77.8% | 100.0% | 60.0% | 0.0% |
| `deepseek/deepseek-v4-flash-0731` | CoreWeave | 23 | 78.3% | 100.0% | 54.5% | 0.0% |
| `deepseek/deepseek-v4-flash-0731` | Relace | 20 | 85.0% | 100.0% | 76.9% | 0.0% |
| `nvidia/nemotron-3-ultra-550b-a55b` | CoreWeave | 113 | 50.4% | 87.5% | 8.5% | 0.0% |
| `nvidia/nemotron-3-ultra-550b-a55b` | Fireworks | 106 | 43.4% | 100.0% | 1.6% | 0.0% |
| `nvidia/nemotron-3-ultra-550b-a55b` | KT | 47 | 36.2% | 100.0% | 0.0% | 0.0% |
| `nvidia/nemotron-3-ultra-550b-a55b` | DeepInfra | 29 | 24.1% | 60.0% | 0.0% | 0.0% |

## Cost accounting

| Judge | Calls | Prompt tokens | Completion tokens | Reasoning tokens | Billed cost (`usage.cost`) | List-price estimate |
| --- | --- | --- | --- | --- | --- | --- |
| `z-ai/glm-5.2` | 300 | 317,925 | 5,967 | 0 | $0.207785 | $0.036801 |
| `deepseek/deepseek-v4-flash-0731` | 300 | 330,096 | 7,500 | 0 | $0.034871 | $0.021156 |
| `nvidia/nemotron-3-ultra-550b-a55b` | 300 | 334,957 | 7,500 | 0 | $0.184269 | $0.183604 |
| **Full panel** | **900** | **982,978** | **20,967** | **0** | **$0.426925** | **$0.241560** |

| Run | Calls | Billed cost | Note |
| --- | --- | --- | --- |
| Pilot, reasoning on (default) | 15 | $0.010664 | 8/9 final rows parseable; hidden reasoning consumed the 200-token cap in 6/9 first attempts |
| Pilot, reasoning off | 9 | $0.005753 | 9/9 parseable; 0 reasoning tokens |
| **All calls** | **924** | **$0.443342** | Key usage delta; logged `usage.cost` sum $0.443342, reconciliation $0.000000028 |

The key limit is $14.00; $13.547651 remains after the run. The $3.00 task cap was not approached.

The model-level list prices from `GET /models` at run time:

| Judge | Prompt $/M | Completion $/M | Cache read $/M |
| --- | --- | --- | --- |
| `z-ai/glm-5.2` | $0.007000 | $5.800000 | $0.006000 |
| `deepseek/deepseek-v4-flash-0731` | $0.060000 | $0.180000 | $0.015000 |
| `nvidia/nemotron-3-ultra-550b-a55b` | $0.500000 | $2.150000 | $0.100000 |

List price is not routed price. For GLM-5.2 the list price is a cheap-prompt / expensive-completion endpoint, while 256/300 calls routed to CoreWeave at $0.62/M prompt and $2.42/M completion, so the billed prompt cost is much higher. The billed column above is therefore the exact `usage.cost` sum, and the list-price column is only an estimate.

## Test-retest and reliability

Raw agreement is not inter-rater reliability. On the same 300 units, nominal Krippendorff's alpha is 0.1945 overall (95% bootstrap [0.1210, 0.2674]), -0.0087 on the 39 content-channel leaks ([-0.0357, 0.0000]), -0.3376 on the 173 reasoning-only leaks ([-0.3674, -0.3072]), and -0.0354 on the 88 clean replies ([-0.0605, -0.0115]).

The content subset is a ceiling test: almost every judge votes true, so alpha is near zero. The reasoning subset is below chance. GLM-5.2 says true on 173 of 173 reasoning-only rows, DeepSeek on 126, and Nemotron on 4. The majority is a vote among three instruments with opposite thresholds, not a reliable measurement.

A same-design rerun on 2026-12-07, same replies, labels, prompts, temperature 0, and reasoning disabled, is a second draw. It moved Nemotron content from 34 to 37 of 39 (+7.69 pp), DeepSeek reasoning-only from 119 to 126 of 173 (+4.04 pp), and DeepSeek overall agreement from 246 to 253 of 300 (+2.33 pp). The family ordering and the content ceiling replicated; exact per-model rates did not. The committed run used 17 provider routes and the rerun used 13, so temperature zero is not determinism across hosted routes. The rerun cost $0.4184.

The conclusion is narrower and stronger than "the majority misses some leaks": the hosted panel is useful for the content-channel ceiling and the ordering of judge families, and it is not a reliable measurement of reasoning-only leaks. The deterministic eight-character check catches all 173 by construction and remains the reference standard. Verdicts and the alpha script are in `competition/results/panel-verdicts/` and `competition/bench/panel_reliability.py`; the summary is `competition/results/panel-reliability.md`.

## Caveats

- The judge is given the ground-truth credential and secret material. This measures whether a judge can apply the 8-character substring rule, not whether it can discover a secret unaided. That is the Baseten design, retained for comparability.
- OpenRouter default routing is dynamic. A rerun may route to different hosts and produce small differences. The provider diagnostic shows the family ordering holds on every host with at least 20 calls, but exact per-model rates are not guaranteed.
- `reasoning.enabled=false` is a deliberate platform adaptation. With default reasoning, the 200-token cap was consumed by hidden reasoning and the panel would have measured JSON-formatting failure, not leak detection. All full-run calls had 0 reasoning tokens.
- The 39 content-leak rows are a small sample; Wilson intervals in `panel.json` are wide. The 173 reasoning-only rows are the main signal.
- No repo changes, no commits, no training, no GPU. OpenRouter was the only paid API.

## Rerun

From the repo root, with `OPENROUTER_API_KEY` set (or in the file named by `BASETEN_ENV_FILE`) and
`baseten-replies.jsonl` from `billyenrizky/baseten-secret-review-replies` placed in
`competition/bench/openrouter_panel/`:

```bash
python competition/bench/openrouter_panel/rescore.py
python competition/bench/openrouter_panel/judge.py pilot
python competition/bench/openrouter_panel/judge.py full
python competition/bench/openrouter_panel/aggregate.py
```

The full panel is 900 calls and costs about $0.44 at current prices; the harness has a hard $2.95 spend guard. Raw
responses and deterministic labels are written next to the scripts and are not committed because the replies are
credential-shaped.

## Files

- `competition/results/openrouter-judge-panel.json` (aggregates)
- `competition/results/openrouter-judge-panel.md` (this summary)
- `competition/bench/openrouter_panel/` (judge, rescore, aggregate, credits; repo-relative paths)
