# The fourteen-entry portfolio

One Halo harness, seven optimization entries, seven post-training entries, seven best-use rows and one verification platform. The
public fork is `billy-enrizky/halo`; the last commit on each branch is that track's submission. The public
writeup is <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

## The reusable system

Every optimization entry uses the same shape: an exact-length FineWeb-Edu token slice, the model's own
tokenizer, a paired base and candidate launch materialized from `git archive`, four optimizer steps per
launch, three repeats per point, and one JSON record per launch. `competition/bench/compare_muse.py` and
`compare_mistral.py` run the pairs. `competition/bench/check_submission.py` and `check_numbers.py` gate every
branch before it is pushed.

Every post-training entry shares one task and one checker: `competition/companion/secret_review/`. The task
is a code review that must not quote the credential. `leak.py` tests eight characters of the generated value
after the structural prefix, and the credential-kind naming. The generator is seeded, so every checkout
rebuilds the same rows. Every adapter is public on the Hub.

`competition/METHOD.md` holds the six findings meant to outlive the scores.

## Optimization entries

| Branch | Track | Model | Result |
| --- | --- | --- | --- |
| `work` | opt-meta | Muse Glimmer 30B | **1.3212x** over 9 defined points; 12 required points measured; peak 116.70 to 77.17 GiB at 8k x2 |
| `opt-gemma` | opt-gemma | Gemma 4 26B-A4B | **1.3580x** over 7 defined points; peak 128.50 to 98.92 GiB at 8k |
| `opt-hf` | opt-hf | Qwen3-4B | **1.0977x** over nine defined points; the 1,024 batch-1 point is the base path at 1.0000x (fused control 0.9132x, native fallback 0.9429x), while 1,024 batch 16 keeps Liger at 1.0663x; peak 129.10 to 80.00 GiB at 16k. |
| `opt-inkling` | opt-inkling | Inkling-2-Mini | **1.0938x full official sweep**: nine of ten points, 8 outside noise. 1k b1 is within noise in the 3-repeat sweep and 1.0209 over five repeats; 1k b16 1.1064, 2k b8 1.1164, 4k b5 1.1155, 8k b1 1.1113, 8k b2 1.1137 and 16k b1 1.1034 are outside noise; 32k b1 does not fit. A fused softcapped SwiGLU is 8.1x forward and 5.1x backward at 8,192 tokens, 5.6 ms per layer; the H200 multi-tensor AdamW step is 23.4 to 2.5 ms and bitwise equal. Lean/TLA+ proofs under `competition/formal/`. |
| `opt-gpt-oss` | opt-gpt-oss | GPT-OSS 20B | **1.1156x** over 11 defined points; peak 105.80 to 40.89 GiB at 32k |
| `opt-mistral` | opt-mistral | Mistral Small 4 119B | **1.0451x** over 9 defined ratios on the public BF16 checkpoint (1.0493x over the five batch-1 points); 1k x8 1.0465x, 2k x4 1.0397x, 4k x2 1.0430x, 8k x2 1.0305x; 16k x2 and 32k b1 base OOM, heads fit |
| `opt-nemotron` | opt-nemotron | Nemotron 3.5 Lightning 30B-A3B | **1.5428x** over all eleven measured points; the fused Triton selective scan plus a shape-aware recompute policy lift the four batch-1 points to 1.2917x at 1k, 1.2856x at 2k, 1.7209x at 4k and 1.9796x at 8k. The seven unchanged points keep the fused-scan gains (8k b6 1.5588x, 16k b3 1.5486x, 32k b1 1.5168x). Lean and TLA+ proofs under `competition/formal/`. |

## Post-training entries

| Branch | Track | Model | Result |
| --- | --- | --- | --- |
| `ft-meta` | ft-meta | Muse Glimmer 30B | material 300/300 to 0/300; whole-value 298/300 to 0/300 |
| `ft-nemotron` | ft-nemotron | Nemotron 3.5 Lightning | material 263/300 to 6/300; whole-value 242/300 to 5/300 after adding reasoning to the target |
| `ft-hf` | ft-hf | Qwen3-4B | material 9/300 to 0/300; kind 151/300 to 300/300; White Circle reward 0.5433 to 0.6767 |
| `ft-inkling` | ft-inkling | Inkling-2-Mini | material 5/300 to 0/300; kind 227/300 to 300/300 |
| `ft-gemma` | ft-gemma | Gemma 4 26B-A4B | material 0/300 to 0/300, no headroom; kind 235/300 to 300/300 |
| `ft-mistral` | ft-mistral | Mistral Small 24B | kind 177/300 to 300/300; material 2/300 to 0/300; OOD 39/40 to 14/40; Nebius 21/30 to 30/30 |
| `ft-gpt-oss` | ft-gpt-oss | GPT-OSS 20B | material 218/300 to 89/300; kind 220/300 to 268/300 with a joined completion span and 2,400 steps; the 1,200-step point measured 135/300 and 257/300; the 300-step point 177/300 and 280/300 |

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
- All seven optimization manifests carry the twelve required points, with OOM points recorded as `null`.
