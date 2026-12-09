# Submission

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 at revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
- Best-use tracks: modal
- Branch of the public fork that holds the final code: opt-nemotron

## What was slow, and what changed

The Mamba selective scan is 16.85 percent of the step kernel time, 516.39 ms of 3,064.29 ms, and 76 percent of
that scan was elementwise kernels. The reference path launches a chain of elementwise kernels every step.
`halo/kernels/nemotron_scan.py` routes a single-document mixer through the vendored mamba-ssm 2.3.2 Triton
SSD scan, one fused kernel. Multi-document `seq_idx` batches keep the reference path, and
`HALO_NEMOTRON_FUSED_SCAN=0` restores it.

A one-block probe measured eager 25.333 ms against fused 4.619 ms (5.4848x), with output relative L2 3.0e-3
and gradient relative L2 2.5e-4 to 6.7e-3. The fused path is default-on only after those parity checks.

## Result

Eleven points measured, three repeats per side, 8x H200, 25 steps per launch:

| Point | Base tokens/s/GPU | Fused tokens/s/GPU |
| --- | --- | --- |
| seq 1k, batch 1 | 2,536.3 | 2,525.5 |
| seq 1k, largest batch that fits (32) | 7,894.8 | 12,244.3 |
| seq 2k, batch 1 | 5,150.3 | 5,083.7 |
| seq 2k, largest batch that fits (20) | 7,939.9 | 12,267.7 |
| seq 4k, batch 1 | 6,799.3 | 9,605.2 |
| seq 4k, largest batch that fits (11) | 7,856.5 | 12,154.1 |
| seq 8k, batch 1 | 7,573.3 | 11,050.9 |
| seq 8k, largest batch that fits (6) | 7,720.2 | 12,034.0 |
| seq 16k, batch 1 | 7,328.5 | 11,251.9 |
| seq 16k, largest batch that fits (3) | 7,367.5 | 11,409.3 |
| seq 32k, batch 1 | 7,002.7 | 10,622.0 |

The geometric mean is **1.4053x**, from 6,559.3 to 9,217.9 tokens/s/GPU. The 8,192 largest-batch point is
1.5588x, the 16,384 largest-batch point is 1.5486x, the 32,768 batch-1 point is 1.5168x, the 8,192 batch-1
point is 1.4592x, and the 4,096 largest-batch point is 1.5470x. Peak allocation falls at every large-batch
point: 54.75 to 52.56 GiB at 1k, 65.45 to 62.76 GiB at 2k, 70.81 to 67.95 GiB at 4k, 76.15 to 73.14 GiB at 8k,
76.20 to 73.25 GiB at 16k, and 54.80 to 53.11 GiB at 32k. All seven parity checks pass on every repeat.

## Conditions and coverage

All eleven of the reference row's points are measured. The 1k, 2k, 4k, 8k batch-1, 16k and 32k points ran on
the enrizky-brillian workspace; the 8k batch-6 point ran on the muhammadenrizky-brillian workspace. Every
launch is 25 steps with three repeats per side and one discarded warm-up per side per point.

The two batch-1 points at 1k and 2k are slightly slower, 0.9957x and 0.9871x, and are reported as measured;
the geometric mean includes them. `torch.compile` was rejected on the same step: max-autotune 1.0557x and
reduce-overhead 1.047x, both below the fused scan.

## Reproduce

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The wrapper runs the kit's one-point measure command on the head tree, which uses the fused scan. The
eleven-point record is `competition/results/nemotron-fused-scan-sweep.json`; the 8k A/B is
`competition/results/nemotron-fused-scan-8k-ab.json`; the 8k batch-6 point is
`competition/results/nemotron-fused-scan-8k6.json`; the 16k and 32k points are
`competition/results/nemotron-fused-scan-long.json`; the profile and one-block probe are
`competition/results/nemotron-fused-scan-profile.json` and `competition/results/nemotron-fused-scan-scanprobe.json`.

## Limits

One GPU type, one seed, three repeats per side. All eleven points are measured. The fused path handles
single-document rows only; multi-document batches stay on the reference path. A point within noise counts as
1.0 in the geometric-mean comparison.
