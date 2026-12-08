# Submission

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 at revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
- Best-use tracks: modal
- Branch of the public fork that holds the final code: opt-nemotron

## What was slow, and what changed

The Mamba selective scan is the largest single component of the Lightning tower's forward and backward; Halo's
model notes put it at 58 percent of the tower at 8,192 tokens per rank. Its state contractions run in fp32 at
about 69 TFLOP/s while the rest of the model runs in bf16. `_scan_tf32` in
`halo/models/families/nemotron_h.py` wraps `_grouped_chunk_scan` in a scoped TF32 context: every operand and
every state stays fp32, the contractions use the tensor cores, and the previous matmul precision is restored
when the scan returns. A second policy uses a 64-token scan chunk only at 8,192-token sequences; 1,024,
16,384 and 32,768 keep chunk 128 because the one-layer probe measures chunk 64 at 0.954x, 0.7018x and 0.9223x
there.

## Result

| Point | Base tokens/s/GPU | Capped tokens/s/GPU |
| --- | --- | --- |
| seq 1k, batch 1 | 2221.6 | 2258.8 |
| seq 1k, largest batch that fits (32) | 7824.7 | 7980.2 |
| seq 2k, batch 1 | 4463.1 | 4453.8 |
| seq 2k, largest batch that fits (20) | 7875.3 | 8031.0 |
| seq 4k, batch 1 | 6720.7 | 6833.1 |
| seq 4k, largest batch that fits (11) | 7802.8 | 7982.6 |
| seq 8k, batch 1 | 7266.6 | 7556.3 |
| seq 8k, largest batch that fits (6) | 7691.7 | 7944.1 |
| seq 16k, batch 1 | 7329.2 | 7501.1 |
| seq 16k, largest batch that fits (3) | 7367.2 | 7563.0 |
| seq 32k, batch 1 | 7009.8 | 7192.2 |
| seq 32k, largest batch that fits (1) | 7009.8 | 7192.2 |

The geometric mean over the 11 measured points is **1.0207x**. The 8,192-token batch-1 point is 7,266.6 to
7,556.3 tokens/s/GPU (1.0399x), and batch 6 is 7,691.7 to 7,944.1 (1.0328x). Every point has three repeats per
side, and all seven parity checks pass.

## Conditions

The 8,192 batch-1 and batch-6 points are same-job A/Bs of the capped chunk-64 head against the base commit.
The other nine points are the full-sweep launches of the chunk-128 TF32 head, which the capped policy leaves
unchanged. The base is e4048dd7cbbfbc71dacf58281fa0f9063675af9f, 25 steps per launch, three interleaved
repeats per side.

## Earlier probe

A 4-step probe at 8,192 tokens measured 1.008x (1.30 to 1.29 s) and was recorded as a negative. The official
25-step launches and three repeats resolve the effect; the shorter probe was inside noise. The negative
record stays in `competition/results/NEMOTRON-SCAN-NEGATIVE.md`.

## How to reproduce

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The wrapper runs the kit's one-point `measure` command on the head tree, which now uses chunk 64 at 8,192
tokens. The full sweep is in `competition/results/nemotron-lora-sweep.json`; the 8k A/B is
`competition/results/nemotron-chunk64-8k.json`; the mixed record is
`competition/results/nemotron-capped-result.json`.

## Limits

One GPU type, one seed, three repeats. The 8,192 points are same-job A/Bs; the other nine points are the full
sweep. The 16,384 and 32,768 points keep chunk 128 because chunk 64 is slower there. The largest-batch points
are capped at 49,152 tokens per micro-batch. A point within noise counts as 1.0.
