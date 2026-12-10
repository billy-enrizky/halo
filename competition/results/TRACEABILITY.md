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

Records: `gemma-s*.json`. Seven defined points, geometric mean **1.3580x**. Every point is the mean of three
base launches and three or four adapter launches; the 16,384 and 32,768 points are allocation failures on both
sides at every batch that fits two H200 at EP2.

## opt-hf (branch `opt-hf`)

Records: `qwen-fa3-s*.json`, `qwen-fa3-parity.json`. Nine defined points, geometric mean **1.3816x** under FlashAttention-3 with the shape-aware Liger policy, and **4.5190x** against the branch's earlier SDPA recipe. The 1,024- and 2,048-token batch-1 points run the base
path on both sides, at **1.0000x** and **1.0189x**; the 4,096-token step is 0.2600 against 0.1867 and the
largest-batch points run 1.5424x to 1.5714x. Peak allocation at 16,384 tokens falls from 104.3 to 55.0 GiB,
and the fused path fits 32,768 tokens batch 1 at 102.4 GiB where the base OOMs. Parity under FA3 at 4,096
and 8,192 tokens: loss deltas 0.0000005 and 0.0000002, gradient cosines 0.9999895295591547 and
0.9999938731566251.

Against the branch's earlier SDPA recipe on the nine points: 0.8331x at 1,024 batch 1, 1.2074x at 2,048 batch 1, 2.7857x at 4,096 batch 1, 4.6800x at 8,192 batch 1, 8.5295x at 16,384 batch 1, 9.4821x at 1,024 batch 16, 9.0169x at 2,048 batch 8, 9.1143x at 4,096 batch 4 and 9.0169x at 8,192 batch 2; the 32,768 batch-1 base OOMs while the head fits at 1.8900 s.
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

Records: `gptoss-s*.json`. Eleven defined points, geometric mean **1.1156x**. Peak allocation at 32,768 tokens
falls from 105.80 to 40.89 GiB, and the base OOMs above batch 1 there.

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
from the Modal volume and committed, and the record was refreshed against the `mistral-s*.json` launches. The largest-batch sweep (1k x8, 2k x4, 4k x2, 8k x2, 16k x2 and 32k x2) was run on the same
day; the nine defined ratios give 1.0507x under FlashAttention-3. Every optimization manifest reports the reference row's full point set, with OOM points recorded as `null`; the Nemotron 32k batch-1 and largest-batch labels resolve to the same launch.
