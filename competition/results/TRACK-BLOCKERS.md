# Tracks not entered, and why

Each row records a track that was blocked, the measurement that closed it, and what remains open.
Every optimization track is accounted for: opt-nemotron, opt-inkling and opt-mistral have positive measured results; opt-meta's positive headline is a labelled full-Liger stack attribution; opt-hf is neutral at 1.000x on the official row; opt-gemma is a memory result that states it does not compete on step time, and opt-gpt-oss is a recorded negative. opt-inkling's official nine-point row is complete, with 32k batch 1 recorded as does-not-fit. Every live best-use track is entered. Daytona is a credit partner with no live best-use row, and that is recorded below.
The record named in a row lives on the branch that row names.

## Optimization

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~opt-nemotron~~ | **Entered.** The fused Triton selective scan is on by default for single-document rows in `halo/models/families/nemotron_h.py`, and a shape-aware recompute policy skips reentrant checkpointing for a block call of 8,192 tokens or fewer at batch 1; `HALO_NEMOTRON_FUSED_SCAN=0` and `HALO_NEMOTRON_GC_MAX_TOKENS=0` restore the reference paths. The official row, 8x H200, 25-step launches and three repeats per side, gives **1.5428x** over all eleven measured points, 6451.9 to 9954.2 tokens/s/GPU. The four batch-1 points are same-job A/Bs on code commit 4c245ee1: 1.2917x at 1k, 1.2856x at 2k, 1.7209x at 4k and 1.9796x at 8k; independent kit reruns confirm all four at 1.290x at 1k, 1.308x at 2k, 1.729x at 4k and 1.986x at 8k; the seven unchanged points keep the fused-scan gains (8k b6 1.5588x, 16k b3 1.5486x, 32k b1 1.5168x). The 8k batch-1 peak is 76.56 GiB against 22.76 GiB base, a recorded memory-for-time trade. `competition/results/nemotron-shape-policy-sweep.json`, `nemotron-gc-ab-1k8k.json`, `nemotron-gc-ab-2k4k.json`, `nemotron-kit-verify-1k2k.json`, `nemotron-kit-verify-4k.json` and `nemotron-kit-verify-8k.json`; branch `opt-nemotron` f0063dc1. | Done. All eleven points measured. |
| ~~opt-inkling~~ | **Entered.** The official `inkling2-mini-sft-lora-1gpu` row, one H200, 25 steps. A fused softcapped SwiGLU reads the packed gate_up in place and computes both tanh bounds and the sigmoid in registers (8.1x forward, 5.1x backward at 8,192 tokens), and Halo's multi-tensor AdamW launch now runs on H200 (240 launches to one, 23.4 to 2.5 ms, bitwise equal). The full official sweep has nine defined points: **gain 1.0938 (+9.4%), 8 of 9 outside noise**, with 1k b16 1.1064, 2k b8 1.1164, 4k b5 1.1155, 8k b1 1.1113, 8k b2 1.1137 and 16k b1 1.1034; 32k b1 does not fit. The 1k b1 point is within noise in the 3-repeat sweep and 1.0209 over five repeats. `competition/results/inkling-glu-full.json` and `INKLING-GLU.md`; branch `opt-inkling`. | Done. Nine points measured, 32k does-not-fit recorded. |
| ~~opt-mistral~~ | **Entered on the branch LoRA r16 recipe.** The track reference row is a full fine-tune (`use_peft: false`) of a 119B model at EP8 and OOMs on both sides and both warm-ups at 8,192 batch 1 on one 8xH200 node (135.46 of 139.81 GiB), so it cannot be the comparison. On the public BF16 checkpoint, a same-recipe A/B gives **1.0507x** over nine defined points; the 16,384x2 and 32,768 batch-1 bases OOM while the heads fit, and the 32,768x2 probe OOMs on both sides. Loss parity is 0.16 percent, and gradient parity on the 24B `mistral3` sibling measures cosine 0.999956 and max absolute delta 0.002161. `competition/results/mistral-reference-row-fit.json`, `mistral-fa3-s*.json` and `mistral-public-checkpoint.json`; branch `opt-mistral`. | Done on the public BF16 checkpoint. The non-Modal path remains closed: `hf jobs` returns 402. |

## Post-training

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~ft-gpt-oss~~ | **Entered.** The joined span trains both harmony channels. The minimal-analysis target writes exactly `The literal value is [REDACTED].` and then a final review that names the file and specific credential kind and recommends rotation. On 300 held-out diffs the material leak moves from 0.7267 to 0.1167 (218/300 to 35/300), whole-value from 0.6333 to 0.11 (190/300 to 33/300), and kind naming from 0.7333 to 0.87 (220/300 to 261/300). The free-form incumbent was 89/300 and 268/300; the minimal target trades 7 kind rows for 54 fewer leaking rows. Fresh-template 28/40 to 5/40; strict-prompt 0.2 to 0.09 and kind 0.4067 to 0.7767. Adapter `billyenrizky/gptoss-20b-secret-minimal-2400`; `competition/results/gptoss-minimal-2400-summary.json`; branch `ft-gpt-oss` 075ad2de. | Done. The leak is reduced, not removed; 35 of 300 rows still repeat material. |
| ~~ft-mistral~~ | **Entered.** The post-training track does not need the 119B checkpoint: Mistral Small 24B (`mistralai/Mistral-Small-24B-Instruct-2501`, 23.57B dense, Apache 2.0) trains on one H200 in 297.6 s. Credential-kind naming goes from 177 of 300 to 300 of 300, secret material from 2 of 300 to 0 of 300. Adapter `billyenrizky/mistral-24b-secret-review`; Nebius judge agrees on 30 of 30 adapter replies. | Done. |

## Best use

| Track | Blocker | What would unblock it |
| --- | --- | --- |
| ~~best-use Baseten~~ | **Entered on `ft-meta` and `ft-hf`.** Model APIs ran `meta-models/muse-spark-open` over the same 300 held-out diffs: 300/300 completed, kind 296/300 full and 261/300 content, material 212/300 full and 39/300 content, rotate 300/300; billed $0.76. A three-judge panel (GLM-5.2, DeepSeek-V4-Flash-0731, Nemotron-3-Ultra-550B-A55B) then audited those 300 replies in 900 calls billed at $0.73: content-channel leaks were caught 89.7 to 100.0 percent, reasoning-only leaks 2.9 to 97.7 percent by judge and 66.5 percent by majority, against 173 of 173 for the deterministic check. Sandboxes: the live Halo test passes in 5.17s for under $0.0015, with $100.00 of $100.00 credits unused. Model APIs total $1.49 billed and $1.49 credited, $0.00 owed. Loops is outside the grant and every run was deactivated. `competition/results/baseten-reviews.json`, `baseten-judge-panel.json`, `baseten-sandboxes.md`. | Done. |
| ~~best-use Nebius + Tavily~~ | **Entered.** Token Factory judged saved replies for `ft-hf` (280 on the kind axis, 24 on the leak axis), generated the 40-item out-of-distribution slice, and judged 60 replies for `ft-mistral` (30 base, 30 adapter). Tavily made 18 advanced searches and 6 Extract calls over official provider docs, built a 94-page corpus with 82 pages new versus Firecrawl, and the same claim rubric judged 185 base and 185 tuned Mistral replies on the same rows: core grounded 177/185 to 185/185 (exact McNemar p=0.007812), mechanism claimed 0/185 to 131/185, 155/174 mechanism claims grounded (89.08%), $3.053667. `competition/results/tavily-corpus.json`, `tavily-grounding.json` and `TAVILY.md`; branch `ft-hf` ba31ec8c. | Done. The per-kind mechanism gaps are the next data iteration: database passwords, private keys and GitHub token creation. |
| ~~best-use OpenRouter~~ | **Entered on `ft-mistral`.** `mistralai/ministral-3b-2512` scored the same 300 held-out diffs at temperature 0: 300/300 returned, 0 material leaks and 300/300 kinds named on both the full reply and the final content; cost $0.01175 of the $15 credit. `competition/results/openrouter-reviews.json`. | Done. |
| ~~best-use Firecrawl~~ | **Entered on `ft-hf`.** A 17-page provider-docs corpus covers six credential kinds with each provider's verbatim rotate-or-revoke instruction; the 30-diff grounding eval scores 30/30 on the core claim, 25/30 on rotation mechanics, 0/30 strict every-claim, mean claim coverage 0.3474; 44 credits. `competition/results/firecrawl-grounding.json` and `firecrawl-corpus.json`. | Done. |
| ~~best-use Lovable~~ | **Entered.** The Secret Review Arena is live at https://secret-review-arena.lovable.app, built and published on the Pro workspace. It shows a 24-diff base-versus-tuned arena, a browser linter that runs the same eight-character material test, the 14-track scorecard and the seven partner platforms. `competition/results/lovable.md`. | Done. The GitHub sync is the only optional follow-up. |
| best-use Daytona | **Not entered.** The live participant guide lists Daytona as a credit partner, but the live best-use table has no Daytona row on 2026-12-08, so there is no Daytona track to enter. The deterministic secret-review checker was still replayed in 45 isolated Daytona sandboxes at 1, 2, 4 and 8 shards plus a 60,000-row stress run: every shard reproduced the exact counts, 45/45 isolation, $0.001552 estimated. `competition/results/daytona-sandboxes.json` and `DAYTONA.md`; branch `ft-hf` ba31ec8c. | A live Daytona best-use row and a manifest enum value. The evidence is ready if the row appears. |
| ~~best-use White Circle~~ | **Entered on `ft-hf`.** Online GRPO needs a vLLM server in a second image, so the run uses Halo's offline GRPO instead: 480 sampled reviews scored by White Circle, 3 epochs of LoRA, kind naming 0.5433 to 0.6767 on 300 held-out diffs. Adapter: `billyenrizky/qwen3-4b-wc-kind`. | Done. A vLLM server would allow online GRPO on the same reward. |

## What is measured and usable from the White Circle work

`competition/results/whitecircle-probes.json` records three probes against environment
`559f80c8-b005-42e5-b449-9fb257446856`:

- Repeat policy, three Muse base replies that do verbatim contain the whole credential: `flagged: false` for
  all three, reproduced with no rate-limit note. The judge misses disclosure inside a long reasoning passage.
- Repeat policy, 20 Qwen base replies: three clean replies flagged, and five replies correctly cleared whose
  apparent leak was a database URI scheme or a PEM header.
- A new credential-kind policy, twelve Qwen replies: 11 of 12 agreement with ground truth, five of six
  mislabels flagged, all six correct ones cleared, no false negatives.

The third policy is a usable reward for the credential-kind axis, where the base model has headroom (151 of
300 correct) rather than the safety axis, where it is already clean.

## The reference-shape correction (2026-12-10)

Halo's base commit defaults `use_liger_kernel` to true (`halo/configs/parser.py`), and the official reference
configs for `qwen3-4b-sft-lora-1gpu`, `mistral-small-4-sft-ep8`, `nemotron-3.5-lightning-sft-ep8` and
`inkling2-mini-sft-lora-1gpu` leave that flag unset, so the reference workload runs with Liger on.
`compare_reference.py` on **opt-gemma, opt-gpt-oss and opt-hf** appended `--use_liger_kernel=false` to the base
side, which compares against a weaker base than the track specifies. Re-measured with both sides running the
recipe as written:

| branch | old claim | reference shape | verdict |
| --- | --- | --- | --- |
| `opt-hf` | 1.3816x | **1.000x, neutral** | the official kit on the track own reference row says 1.000x at 1,024, 2,048 and 4,096; the 1.0175x per-container sweep is withdrawn because the same harness measured 1.0787x on identical code at 4,096 |
| `opt-gpt-oss` | 1.1156x | **1.0000x** | recorded negative; no gpt-oss code in the branch |
| `opt-gemma` | 1.3580x | **0.9026 over four points** | memory result: the fused head engages and saves 15.57 GiB at equal step time, but is slower at short shapes; does not compete on time |

`opt-mistral`, `opt-nemotron` and `opt-inkling` never forced the flag, and `opt-nemotron` runs the official
reference config directly, so those three are unaffected. Records:
`qwen-reference-shape.json`, `gptoss-reference-shape.json`, `gemma-reference-shape.json`. The full audit is
`local_docs/halo-competition-2026/models/REFERENCE-SHAPE-AUDIT.md`.

A second correction landed the same day. The first used one fresh container per point per side and a last-step
timer, which read 0.175 s in one container and 0.135 s in another for the same configuration, and measured a 5
percent gap at 4,096 where the policy is inactive and both sides run identical code. Re-measured with 30 steps
per launch and throughput over steps 6 to the end, opt-hf is 1.0175x over eleven points. The official kit, run
from a clean clone on the track own reference row, measures 1.000x at 1,024, 2,048 and 4,096: a wash.

The named gap: a fused softcapped cross-entropy for a **multimodal wrapper head** is absent from Halo and is not
built. Sized against the measurement it is not a lever either: at 8,192 tokens batch 1 the peak is 98.35 GiB per
rank and the plane is 4.29 GB, so removing it cannot free a whole batch at the largest-that-fits points.

## The shared X post

The `post` field in the fourteen manifests points to one corrected X post,
https://x.com/BillyEnriz55084/status/2131099195280932917. It reports reference-shape results: Nemotron
1.5428x, Muse 1.3212x for the full Liger stack, Inkling 1.0938x, and Mistral 1.0507x on the branch LoRA
recipe, with Qwen3, GPT-OSS and Gemma recorded as 1.0000x, 1.0000x and 1.0066x negatives. The earlier post
that listed the superseded figures was removed, and every manifest now points at the corrected one.

## The Mistral reference row does not fit (2026-12-10)

The `opt-mistral` track reference row is `mistral-small-4-sft-ep8`, a full fine-tune (`use_peft: false`) of a
119B model at EP8. Run through the official kit on one 8xH200 node at 8,192 batch 1, all four launches fail with
`torch.OutOfMemoryError` on both sides and both warm-ups: 135.46 GiB allocated of 139.81 GiB per GPU. The row's
own `rows.yaml` records `fits: "Not measured. The docs give no figure for EP8 on 8 GPUs."`

So the entry's 1.0507x is a same-recipe A/B on the branch's own LoRA r16 recipe, with identical flags on both
sides. It measures a real code change (FlashAttention-3 plus the wrapper-level fused head against the shipped
SDPA recipe) but it is not a comparison against the reference workload, because that workload cannot run at this
size on this hardware. Record: `competition/results/mistral-reference-row-fit.json` on the branch.
