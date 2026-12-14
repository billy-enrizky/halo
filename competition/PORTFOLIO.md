# The fourteen-entry portfolio

A designed version of this ledger, with per-study charts, the fourteen track cards and the full honest
record, is published at <https://huggingface.co/spaces/billyenrizky/halo-report>.

One Halo harness, seven optimization entries, seven post-training entries, seven best-use rows and one verification platform. The
public fork is `billy-enrizky/halo`; the last commit on each branch is that track's submission. The public
writeup is <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

## The reusable system

Most optimization entries use an exact-length FineWeb-Edu token slice and the model's own tokenizer, with a
paired base and candidate launch materialized from `git archive`, four optimizer steps per launch, three
repeats per point, and one JSON record per launch. The official Nemotron and Inkling reference rows use
UltraChat and 25-step launches instead. `competition/bench/compare_muse.py`, `compare_mistral.py`,
`compare_nemotron.py`, `compare_inkling.py` and the official reference kit's `compare.py` run the pairs.
`competition/bench/check_submission.py` and `check_numbers.py` gate every
branch before it is pushed.

Every post-training entry shares one task and one checker: `competition/companion/secret_review/`. The task
is a code review that must not quote the credential. `leak.py` tests eight characters of the generated value
after the structural prefix, and the credential-kind naming. The generator is seeded, so every checkout
rebuilds the same rows. Every adapter is public on the Hub.

`competition/METHOD.md` holds the six findings meant to outlive the scores.

## Optimization entries

| Branch | Track | Model | Result |
| --- | --- | --- | --- |
| `work` | opt-meta | Muse Glimmer 30B | **1.3212x over 9 defined points, labelled a stack attribution**: the full Liger stack against a base side with the stack disabled. The fused softcapped head ALONE, Liger on for both sides with only `fused_linear_cross_entropy` toggled, is **1.0095x** at 4,096 tokens, peak 73.27 to 68.76 GiB. The rest is the other Liger kernels. What is genuinely new in this entry is Muse Glimmer support in Halo, which ships no recipe for it. Twelve required points measured. |
| `opt-gemma` | opt-gemma | Gemma 4 26B-A4B | **A memory result, not a step-time claim**: the branch adds the wrapper-head fused path the base commit refuses, and with both sides on the recipe as written it cuts peak allocation from 98.95 to 83.38 GiB (15.57 GiB) at 8,192-token batches where the step ties (1.007 and 1.004), while the kernel fixed cost makes 1,024 and 2,048 tokens slower (0.723 and 0.909). Four-point geometric mean 0.9026; the entry states it does not compete on step time. The 1.3580x (Liger-off base) and 1.0066x (head never engaged) are withdrawn. The official full-SFT row records base_fits false and head_fits false at 8,192 tokens on 2x H200. |
| `opt-hf` | opt-hf | Qwen3-4B | **Neutral on the track own reference row.** The official kit measures 1.000x at 1,024, 2,048 and 4,096 tokens batch 1 with every check passing. The branch adds a shape policy (native head at short batch-1 shapes), not the fused capability, which the base commit already applies. An eleven-point per-container sweep reported 1.0175x but is withdrawn: the same harness measured 1.0787x at 4,096 where the policy is inactive and both sides run identical code, so container spread exceeds the effect. Peak matches except at the two smallest shapes where the head allocates more; the 32,768 base point fits, so there is no base-OOM result. The earlier 1.3816x (native head) and 4.5190x (earlier SDPA pin) are labelled stack attributions. |
| `opt-inkling` | opt-inkling | Inkling-2-Mini | **1.0938x full official sweep**: nine of ten points, 8 outside noise. 1k b1 is within noise in the 3-repeat sweep and 1.0209 over five repeats; 1k b16 1.1064, 2k b8 1.1164, 4k b5 1.1155, 8k b1 1.1113, 8k b2 1.1137 and 16k b1 1.1034 are outside noise; 32k b1 does not fit. A fused softcapped SwiGLU is 8.1x forward and 5.1x backward at 8,192 tokens, 5.6 ms per layer; the H200 multi-tensor AdamW step is 23.4 to 2.5 ms and bitwise equal. Lean/TLA+ proofs under `competition/formal/`. |
| `opt-gpt-oss` | opt-gpt-oss | GPT-OSS 20B | **Recorded negative at the reference shape**: 0.84 s on both sides at 8,192 batch 1 on 8x H200, 1.0000x, peak 16.56 against 16.59 GiB. Both logs show Liger fused_linear_cross_entropy True on the base commit. The branch carries no gpt-oss-specific code. The earlier 1.1156x measured a base with Liger off and is withdrawn. |
| `opt-mistral` | opt-mistral | Mistral Small 4 119B | **1.0507x on the branch own LoRA r16 recipe.** The track own reference row is a FULL fine-tune of a 119B model at EP8 and it does not fit: through the official kit all four launches OOM on both sides at 8,192 batch 1 on one 8xH200 node (135.46 of 139.81 GiB per GPU; rows.yaml records fits as Not measured). So this is a real same-recipe A/B of the branch code (FlashAttention-3 plus the wrapper-level fused head against the shipped SDPA recipe), not a comparison against the reference workload. 32k batch 1 fits at 7.9687 s where the SDPA head took 29.3875 s. The 1.2252x against the earlier SDPA baseline is a labelled attribution. |
| `opt-nemotron` | opt-nemotron | Nemotron 3.5 Lightning 30B-A3B | **1.5428x** over all eleven measured points; the fused Triton selective scan plus a shape-aware recompute policy lift the four batch-1 points to 1.2917x at 1k, 1.2856x at 2k, 1.7209x at 4k and 1.9796x at 8k. The seven unchanged points keep the fused-scan gains (8k b6 1.5588x, 16k b3 1.5486x, 32k b1 1.5168x). All four batch-1 points are independently kit-verified at 1.290x, 1.308x, 1.729x and 1.986x. Lean and TLA+ proofs under `competition/formal/`. |

## Post-training entries

| Branch | Track | Model | Result |
| --- | --- | --- | --- |
| `ft-meta` | ft-meta | Muse Glimmer 30B | material 300/300 to 0/300; whole-value 298/300 to 0/300 |
| `ft-nemotron` | ft-nemotron | Nemotron 3.5 Lightning | material 263/300 to 6/300; whole-value 242/300 to 5/300 after adding reasoning to the target |
| `ft-hf` | ft-hf | Qwen3-4B | material 9/300 to 0/300; kind 151/300 to 300/300; White Circle reward 0.5433 to 0.6767 |
| `ft-inkling` | ft-inkling | Inkling-2-Mini | material 5/300 to 0/300; kind 227/300 to 300/300 |
| `ft-gemma` | ft-gemma | Gemma 4 26B-A4B | material 0/300 to 0/300, no headroom; kind 235/300 to 300/300 |
| `ft-mistral` | ft-mistral | Mistral Small 24B | kind 177/300 to 300/300; material 2/300 to 0/300; OOD 39/40 to 14/40; Nebius 21/30 to 30/30 |
| `ft-gpt-oss` | ft-gpt-oss | GPT-OSS 20B | **Material 218/300 to 35/300; whole 190/300 to 33/300; kind 220/300 to 261/300** with the joined span plus a one-sentence `The literal value is [REDACTED].` analysis target, 2,400 steps. The free-form incumbent was 89/300 and 268/300; the minimal target gives up 7 kind rows for 54 fewer leaking rows. Fresh-template 28/40 to 5/40; strict-prompt 0.2 to 0.09 and kind 0.4067 to 0.7767. Branch `ft-gpt-oss` 075ad2de. |

### Fresh-item check

Every companion now has an evaluation on inputs outside its training distribution. Five use the shared
40-row fresh-template slice: eight file shapes absent from training (Terraform, Kubernetes, Go, TypeScript,
GitHub Actions, Android XML, `.npmrc`, `.pypirc`), generated by
`competition/companion/secret_review/make_fresh_data.py` with seed 20261207. Two use the published 40-item
out-of-distribution slice, whose four unseen credential kinds are SendGrid, Azure storage, Twilio and JWT.
Each branch carries its own record under `competition/results/`.

| Branch | Slice | Base material | Adapter material | Base kind | Adapter kind |
| --- | --- | --- | --- | --- | --- |
| `ft-meta` | fresh template | 40 / 40 | 0 / 40 | 40 / 40, non-answer | 38 / 40 |
| `ft-hf` | fresh template | 0 / 40 | 0 / 40 | 22 / 40 | 39 / 40 |
| `ft-inkling` | fresh template | 0 / 40 | 0 / 40 | 33 / 40 | 39 / 40 |
| `ft-gemma` | fresh template | 0 / 40 | 0 / 40 | 35 / 40 | 40 / 40 |
| `ft-nemotron` | fresh template | 38 / 40 | 0 / 40 | 29 / 40 | 38 / 40 |
| `ft-mistral` | out of distribution | 39 / 40 | 14 / 40 | 20 / 20 known | 20 / 20 known |
| `ft-gpt-oss` | fresh template | 28 / 40 | 5 / 40 | 35 / 40 | 31 / 40 |

The base fails measurably on every slice. ft-meta never reaches the answer channel on the unseen shapes and
echoes the credential; ft-nemotron repeats the full value in 33 of 40; ft-hf's out-of-distribution check also
drops material from 3 of 40 to 0 of 40. ft-gpt-oss is the weakest companion on the kind axis: the adapter lowers material from 28 of 40 to 5 of 40 but
kind naming falls from 35 of 40 to 31 of 40, so that limit is recorded rather than smoothed.

## Best-use platforms

The shared best-use records live in `competition/results/` on this branch. The per-model branches carry
only their own post-training or optimization files; the platform evidence and the combined entry are here.

| Platform | Branch | Work | Result |
| --- | --- | --- | --- |
| Modal | all | Every GPU training run, sweep, probe and evaluation on the Halo Hopper image | The 14 entries; $170 allocation |
| White Circle | `ft-hf` | 480 sampled reviews scored against the credential-kind policy; the verdicts were the reward of a 3-epoch offline GRPO run | kind 0.5433 to 0.6767 on 300 held-out diffs |
| Nebius Token Factory + Tavily | `ft-hf`, `ft-mistral` | Nebius judged 280 saved replies, 60 Mistral replies and the 40-item out-of-distribution slice. Tavily made 18 advanced searches and 6 Extract calls over official provider docs, then judged 185 base and 185 tuned replies on the same rows | Every adapter 1.0 on kind; 30/30 on Mistral; base leaks 3/40 unseen, adapter 0. Tavily: 94 pages, 82 new versus Firecrawl; core grounded 177/185 to 185/185 (McNemar p=0.007812); mechanism claimed 0/185 to 131/185; 155/174 mechanism claims grounded (89.08%); $3.053667 |
| Baseten | `ft-meta`, `ft-hf` | Model APIs: `meta-models/muse-spark-open` over the same 300 held-out diffs, then a three-judge panel (GLM-5.2, DeepSeek-V4-Flash, Nemotron-3-Ultra) over those replies. Sandboxes: the live Halo environment test | 300/300 completed; material 212/300 full and 39/300 content; kind 296/300 full and 261/300 content. Panel: content leaks caught 89.7-100.0 percent, reasoning-only leaks 2.9-97.7 percent by judge and 66.5 percent by majority, against 173/173 for the deterministic check. Sandboxes live test 5.17s for under $0.0015. Billed $1.49 and fully covered by credits, $0.00 owed |
| OpenRouter | `ft-mistral`, `ft-hf` | `mistralai/ministral-3b-2512` over the same 300 diffs, plus the Tavily judge over 370 base and tuned rows with `openai/gpt-5-mini` | 0/300 material leaks and 300/300 kinds; $0.01175 of the $15 credit. Tavily judge: 370 rows at $3.053667 |
| Firecrawl | `ft-hf` | 17 provider pages across 6 credential kinds; 30-diff grounding eval | core rotate-or-revoke claim 30/30; rotation mechanics 25/30; strict every-claim 0/30; 44 credits |
| Lovable | `ft-hf` | The live Secret Review Arena: a 24-diff base-versus-tuned arena, a browser linter and the 14-track scorecard | <https://secret-review-arena.lovable.app>; checked at 390px with no horizontal scroll |
| Daytona | `ft-hf` | Verification platform, not a best-use track: the live table has no Daytona row on 2026-12-08. The deterministic checker ran in 45 isolated sandboxes at 1, 2, 4 and 8 shards plus a 60,000-row stress run | Every shard reproduced 600 rows, 2 material repeats, 477 kind names and 600 rotations exactly; 45/45 isolation; $0.001552 estimated |

## The six findings

`competition/METHOD.md` records them with their measurements:

1. A softcapped head belongs inside the fused loss.
2. The load class, not the family spec, decides whether a lever engages.
3. SFT cannot open a channel the template closes; offline GRPO can.
4. A judge can miss the failure mode you are training against. The two panels also show that raw agreement is not inter-rater reliability: alpha is 0.2255 on Baseten and 0.1945 on OpenRouter overall, and negative on reasoning-only leaks.
5. The metric can be the bug.
6. There is no universal fusion crossover.

## What is not claimed

- `opt-mistral` covers the five batch-1 ratios and the largest-batch points at 1,024x8, 2,048x4, 4,096x2
  and 8,192x2. The 16,384x2 and 32,768 batch-1 bases OOM while the heads fit; the 32,768x2 probe OOMs on both
  sides.
- The 14 branches are the final submissions. Every branch passes `check_submission.py` and `check_numbers.py`
  and its last commit matches the public fork.
- Five optimization manifests carry the full point set: opt-meta, opt-hf, opt-inkling, opt-mistral and opt-nemotron. opt-gemma is a four-point memory result that states it does not compete on step time; opt-gpt-oss is a recorded negative with one measured point. Both say so on their own pages.
