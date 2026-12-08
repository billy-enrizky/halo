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
when the scan returns. It is on by default; `HALO_NEMOTRON_SCAN_TF32=0` measures the fp32 scan in the same tree.

## Result

| Point | Base tokens/s/GPU | Fused tokens/s/GPU |
| --- | --- | --- |
| seq 1k, batch 1 | 2221.6 | 2258.8 |
| seq 1k, largest batch that fits (32) | 7824.7 | 7980.2 |
| seq 2k, batch 1 | 4463.1 | 4453.8 |
| seq 2k, largest batch that fits (20) | 7875.3 | 8031.0 |
| seq 4k, batch 1 | 6720.7 | 6833.1 |
| seq 4k, largest batch that fits (11) | 7802.8 | 7982.6 |
| seq 8k, batch 1 | 7262.4 | 7419.2 |
| seq 8k, largest batch that fits (6) | 7628.0 | 7811.2 |
| seq 16k, batch 1 | 7329.2 | 7501.1 |
| seq 16k, largest batch that fits (3) | 7367.2 | 7563.0 |
| seq 32k, batch 1 | 7009.8 | 7192.2 |
| seq 32k, largest batch that fits (1) | 7009.8 | 7192.2 |

The geometric mean over the 11 measured points is **1.0182x**. The 8,192-token batch-1 point
is 7262.4 to 7419.2 tokens/s/GPU (1.0216x). Every point has three
repeats per side, and all seven parity checks pass.

## Earlier probe

A 4-step probe at 8,192 tokens measured 1.008x (1.30 to 1.29 s) and was recorded as a negative. The official
row's 25-step launches and three repeats resolve the effect; the shorter probe was inside noise. The negative
record stays in `competition/results/NEMOTRON-SCAN-NEGATIVE.md`.

## How to reproduce

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The wrapper runs the kit's one-point `measure` command on the head tree, which fits the 30-minute rerun. The
full sweep is in `competition/results/nemotron-lora-sweep.json`; the official row is
`nemotron-3.5-lightning-sft-lora-ep8` from `scripts/benchmarks/reference/rows.yaml`.

## Limits

One GPU type, one seed, three repeats. The largest-batch points are capped at 49,152 tokens per micro-batch.
The 32,768 batch-1 and largest-batch row points resolve to the same batch-1 launch. The gain is a whole-step
gain, not the scan-level 1.14x to 1.19x. A point within noise counts as 1.0.
A shape-aware chunk-64 policy is measured at 8,192 tokens (1.0855x on the scan; 1.0179x on the full
step, 7,446.6 to 7,579.8 tokens/s/GPU) but not at 16,384 or 32,768 (0.7018x and 0.9223x on the
scan), so the submitted tree keeps chunk 128 and the TF32 scan.
