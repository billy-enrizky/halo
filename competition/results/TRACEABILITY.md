# Every optimization claim, traced to its record

A judge reruns the commands, and these are the files the numbers come from. Each entry's `result.points` is
the **mean of every valid launch** for that side in the named records: a launch whose `step_time_seconds` is
`null` is an out-of-memory attempt and is excluded, which is how a point ends with `baseline: null`. The one
exception is `opt-mistral`, where the first launch on each side is a compile warm-up and is excluded; its
section says so.

## opt-meta (branch `work`)

Records: `compare-s{1024,2048,4096,8192,16384,32768}-b1.json`, `max-s{1024-b20,2048-b8,4096-b4,8192-b2,
16384-b2,32768-b2}.json`.

| Point | Base | Fused | Speedup |
| --- | --- | --- | --- |
| 1,024 | 0.6833 | 0.6700 | 1.0199x |
| 2,048 | 1.0067 | 0.8367 | 1.2032x |
| 4,096 | 1.7133 | 1.4033 | 1.2209x |
| 8,192 | 3.2167 | 2.6333 | 1.2215x |
| 16,384 | 6.3233 | 5.3900 | 1.1732x |
| 1,024 x20 | 18.9233 | 6.2367 | 3.0342x |
| 2,048 x8 | 6.0867 | 4.9167 | 1.2380x |
| 4,096 x4 | 6.1367 | 4.9700 | 1.2347x |
| 8,192 x2 | 6.1867 | 5.0233 | 1.2316x |

Nine defined points, geometric mean **1.3212x**. The 32,768 batch-1 point has `baseline: null` because all
three base launches OOMed; its head launches are 9.81, 9.78 and 9.81 s, mean 9.8000, in
`compare-s32768-b1.json`.

## opt-gemma (branch `opt-gemma`)

Records: `gemma-corrected-1024x1.json`, `gemma-corrected-1024x8.json`, `gemma-corrected-2048x1.json` and
`gemma-corrected-2048x4.json` hold the harness per-launch outputs; `gemma-corrected-reduced.json` holds the
steps 6 to 25 means recomputed from the saved launch logs; `gemma-corrected-summary.json` combines them. The
branch adds the wrapper-head fused path the base commit refuses, and both sides run the recipe as written with
Liger on. The fused head is a memory result, not a step-time win: 0.723 at 1,024x1, 1.007 at 1,024x8, 0.909 at
2,048x1 and 1.004 at 2,048x4, geometric mean **0.9026**, with peak allocation 15.57 and 15.62 GiB lower at the
two 8,192-token batches. The official full-SFT row records `base_fits: false` and `head_fits: false` at 8,192
tokens on 2x H200 (`gemma-official-row-8k-oom.json`). The earlier seven-point 1.3580x measured a base with
`--use_liger_kernel=false`, and 1.0066x measured a tree whose fused head did not engage; both are withdrawn.

## opt-hf (branch `opt-hf`)

Records: `qwen-kit-verify.json` (the official kit), `qwen-fa3-parity.json` (parity) and `qwen-reference-shape.json`
(the withdrawn per-container sweep). The official kit on the track's own reference row `qwen3-4b-sft-lora-1gpu`,
one H200, three repeats per side, measures **1.000x at 1,024, 2,048 and 4,096 tokens batch 1 with every check
passing**: 2609.3 against 2634.0, 5242.6 against 5253.3 and 10248.1 against 10480.7 tokens/s/GPU. The base commit
already applies fused_linear_cross_entropy for qwen3, so the branch is a shape policy and the policy is a wash on
the official row. The eleven-point per-container sweep is **not evidence**: the same harness measured 1.0787x at
4,096 where both sides run identical code, so container spread exceeds the effect it reports; its per-point
ratios stay in `qwen-reference-shape.json`, labelled withdrawn. The earlier 1.3816x (native head) and 4.5190x
(the branch's earlier SDPA pin) are labelled stack attributions, not reference gains.

## opt-inkling (branch `opt-inkling`)

Records: `inkling-glu-full.json`, `inkling-glu-1k-5rep.json`, `inkling-glu-2pt.json`. The official
`inkling2-mini-sft-lora-1gpu` row, one H200, 25 steps and UltraChat, nine of ten points defined:

| Point | Base | Head | Speedup |
| --- | ---: | ---: | ---: |
| 1k b1 | 1,198.1 | 1,236.4 | 1.0000 (within noise) |
| 1k b16 | 2,698.7 | 2,985.8 | 1.1064 |
| 2k b1 | 2,156.0 | 2,314.3 | 1.0734 |
| 2k b8 | 2,859.9 | 3,192.8 | 1.1164 |
| 4k b1 | 2,665.8 | 2,957.1 | 1.1093 |
| 4k b5 | 2,894.0 | 3,228.1 | 1.1155 |
| 8k b1 | 2,736.4 | 3,041.0 | 1.1113 |
| 8k b2 | 2,808.3 | 3,127.7 | 1.1137 |
| 16k b1 | 2,605.9 | 2,875.3 | 1.1034 |
| 32k b1 | - | - | does not fit |

`compare.py` reports **gain 1.0938 (+9.4%), 8 of 9 points outside noise, pass true**. The 1k b1 point is
within noise in the 3-repeat sweep; a separate five-repeat run is 1,103.1 to 1,126.1, 1.0209, outside noise.
The lever is a training-side fused softcapped SwiGLU (8.1x forward, 5.1x backward at 8,192 tokens'
assignment count, 5.6 ms per layer) plus Halo's multi-tensor AdamW launch enabled on H200 (240 adapters,
23.4 to 2.5 ms, bitwise equal). The earlier fused-head patch was flat on this row (1.0040x over four batch-1
points) and the custom four-step FineWeb 1.0335x was a harness artifact; both are kept as records. Lean 4 and
TLA+ proofs of the gradient formulas and the multi-tensor partition are under `competition/formal/` on the
branch.

## opt-gpt-oss (branch `opt-gpt-oss`)

Records: `gptoss-reference-shape.json`. **Recorded negative at the reference shape**: 0.84 s on both sides at
8,192 batch 1 on 8x H200, 1.0000x, peak 16.56 against 16.59 GiB. Both logs show Liger fused_linear_cross_entropy
True on the base commit, and the branch carries no gpt-oss-specific code. The earlier eleven-point 1.1156x
measured a base with `--use_liger_kernel=false` and is withdrawn.

## opt-mistral (branch `opt-mistral`)

Records: `mistral-fa3-s*.json`, `mistral-fa3-parity-1024.json`. The judged recipe runs FlashAttention-3 on both
sides. Nine defined ratios give **1.0507x**; against the SDPA reference baseline the same points are **1.2252x**
end to end. The five batch-1 points are 1.0296x at 1,024, 1.0412x at 2,048, 1.0710x at 4,096, 1.0494x at
8,192 and 1.0167x at 16,384; the largest-batch points add 1.0488x at 1,024x8, 1.0532x at 2,048x4, 1.0552x at
4,096x2 and 1.0934x at 8,192x2. At 16,384x2 and 32,768 batch 1 the bases OOM while the heads run 7.7113 and
7.9687 s; the 32,768x2 probe OOMs on both sides. Parity under FA3 at 1,024 tokens on the 24B sibling: identical
loss and a LoRA gradient cosine of 0.9999590010572368.

## opt-nemotron (branch `opt-nemotron`)

Records: `nemotron-shape-policy-sweep.json`, `nemotron-gc-ab-1k8k.json`,
`nemotron-gc-ab-2k4k.json`, `nemotron-gc-probe.json`, `nemotron-scan-chunk-probe.json` and
`nemotron-layer-profile.json`. The four batch-1 points at 1k, 2k, 4k and 8k are same-job A/Bs on code
commit `4c245ee1`; the other seven points are from the `2ec4a1e1` fused-scan sweep, where the shape
policy is inactive.

| Point | Base | Head | Speedup |
| --- | ---: | ---: | ---: |
| 1k b1 | 2593.5 | 3350.1 | 1.2917x |
| 1k b32 | 7894.8 | 12244.3 | 1.5509x |
| 2k b1 | 4408.5 | 5667.8 | 1.2856x |
| 2k b20 | 7939.9 | 12267.7 | 1.5451x |
| 4k b1 | 6727.1 | 11576.7 | 1.7209x |
| 4k b11 | 7856.5 | 12154.1 | 1.5470x |
| 8k b1 | 7293.3 | 14438.1 | 1.9796x |
| 8k b6 | 7720.2 | 12034.0 | 1.5588x |
| 16k b1 | 7328.5 | 11251.9 | 1.5354x |
| 16k b3 | 7367.5 | 11409.3 | 1.5486x |
| 32k b1 | 7002.7 | 10622.0 | 1.5168x |

All eleven points measured, geometric mean **1.5428x** from 6451.9 to 9954.2 tokens/s/GPU. The 8k
batch-1 peak is 76.56 GiB allocated against 22.76 GiB for the base; the trade fits an H200. The one-block
checkpointing probe is 1.37x at 1k, 1.34x at 2k, 1.31x at 4k, 1.30x at 8k and 1.30x at 16k with
recompute off. Chunk 128 remains the fused-scan default after a 64/128/256 probe. Lean and TLA+ artifacts
are under `competition/formal/`.

## Post-training entries

Their evidence is a different shape: the replies are credential-shaped on purpose and are not committed. What
is committed is the generator, seeded so every checkout rebuilds the same rows, plus the adapters on the Hub.
`competition/companion/secret_review/leak.py` holds the exact test, and
`competition/results/companion-audit.json` holds every family's counts.

## How this was checked

`competition/bench/check_submission.py` and `check_numbers.py` pass on all fourteen submitted branches. On
2026-12-04 each optimization entry's `result.points` was recomputed from the JSON above and compared with the
manifest: three values were corrected (Gemma's 2,048 batch-1 head, Qwen's two 16,384 points) and the rest
already matched. On 2026-12-06 the opt-mistral wrapper entry was added, the 16k and 32k records were recovered
from the Modal volume and committed, and the record was refreshed against the `mistral-s*.json` launches. The
largest-batch sweep (1k x8, 2k x4, 4k x2, 8k x2, 16k x2 and 32k x2) was run the same day; the nine defined
ratios give 1.0507x under FlashAttention-3. Every optimization manifest reports the reference row's full point
set, with OOM points recorded as `null`; the Nemotron 32k batch-1 and largest-batch labels resolve to the same
launch. On 2026-12-11 a brand-new clone of the public fork passed both gates on all fourteen branches
(opt-hf b49de81b, opt-gemma eca8e1da) and all fifteen Spaces byte-matched their branch artifacts.
