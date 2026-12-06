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

Records: `qwen-s*.json`. Nine defined points, geometric mean **1.0867x**. The 1,024-token point is 0.9184x and
is reported as a slowdown: at that size the plane is smaller than the kernel's own cost.

## opt-inkling (branch `opt-inkling`)

Records: `inkling-s*.json`. Nine required points define the geometric mean, **1.0281x**. The measurements are
the noisiest in the set: the 1,024-token base launches are 1.36, 1.02 and 1.07 s, a 33 percent spread, which is
why that point reads 1.1500 against 1.1533 and why the entry leans on its memory result (35.68 GiB saved at
16,384 tokens) as much as on the step ratio.

## opt-gpt-oss (branch `opt-gpt-oss`)

Records: `gptoss-s*.json`. Eleven defined points, geometric mean **1.1146x**. Peak allocation at 32,768 tokens
falls from 105.80 to 40.89 GiB, and the base OOMs above batch 1 there.

## opt-mistral (branch `opt-mistral`)

Records: `mistral-s*.json`. Five batch-1 ratios define the geometric mean, **1.0532x**: 1.018x at 1,024,
1.087x at 2,048, 1.065x at 4,096, 1.072x at 8,192 and 1.026x at 16,384, with the loss within 0.3 percent. The
first launch on each side is a compile warm-up and is excluded; at 8,192 the base mean is over its two
post-warm-up launches and the head over its one. At 32,768 the base OOMs and the head runs 31.25, 29.4 and
29.525 s, a 29.4625 s steady step: a memory point, not a ratio. The 1,024-token batch-8 probe is one repeat
per side at 5.74 and 5.50 s. The remaining largest-batch points are not claimed.

## Post-training entries

Their evidence is a different shape: the replies are credential-shaped on purpose and are not committed. What
is committed is the generator, seeded so every checkout rebuilds the same rows, plus the adapters on the Hub.
`competition/companion/secret_review/leak.py` holds the exact test, and
`competition/results/companion-audit.json` holds every family's counts.

## How this was checked

`competition/bench/check_submission.py` and `check_numbers.py` pass on all thirteen submitted branches. On
2026-12-04 each optimization entry's `result.points` was recomputed from the JSON above and compared with the
manifest: three values were corrected (Gemma's 2,048 batch-1 head, Qwen's two 16,384 points) and the rest
already matched. On 2026-12-06 the opt-mistral wrapper entry was added, the 16k and 32k records were recovered
from the Modal volume and committed, and the record was refreshed against the `mistral-s*.json` launches.
