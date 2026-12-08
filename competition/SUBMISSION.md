# Submission

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 at revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
- Best-use tracks: modal
- Branch of the public fork that holds the final code: opt-nemotron

## What was slow, and what changed

The Mamba selective scan is 16.85 percent of the step's kernel time, 516.39 ms of 3,064.29 ms, and 76 percent
of that scan was elementwise kernels. The reference path launches a chain of elementwise kernels every step.
`halo/kernels/nemotron_scan.py` routes a single-document mixer through the vendored mamba-ssm 2.3.2 Triton
SSD scan, one fused kernel. Multi-document `seq_idx` batches keep the reference path, and
`HALO_NEMOTRON_FUSED_SCAN=0` restores it.

A one-block probe measured eager 25.333 ms against fused 4.619 ms (5.4848x), with output relative L2 3.0e-3
and gradient relative L2 2.5e-4 to 6.7e-3. The fused path is default-on only after those parity checks.

## Result

Seven points measured, three repeats per side, 8x H200, 25 steps per launch:

| Point | Base tokens/s/GPU | Fused tokens/s/GPU |
| --- | --- | --- |
| seq 1k, batch 1 | 2,536.3 | 2,525.5 |
| seq 1k, largest batch that fits (32) | 7,894.8 | 12,244.3 |
| seq 2k, batch 1 | 5,150.3 | 5,083.7 |
| seq 2k, largest batch that fits (20) | 7,939.9 | 12,267.7 |
| seq 4k, batch 1 | 6,799.3 | 9,605.2 |
| seq 4k, largest batch that fits (11) | 7,856.5 | 12,154.1 |
| seq 8k, batch 1 | 7,573.3 | 11,050.9 |

The geometric mean is **1.3338x**, from 6,146.1 to 8,197.7 tokens/s/GPU. The 8,192 batch-1 point is 1.4592x
and the 4,096 largest-batch point is 1.5470x. Peak allocation falls at every large-batch point: 54.8 to 52.6
GiB at 1k, 65.5 to 62.8 GiB at 2k, 70.8 to 68.0 GiB at 4k, and 22.6 to 22.3 GiB at 8k batch 1. All seven
parity checks pass on every repeat.

## Conditions and coverage

The measured points are 1k, 2k and 4k at batch 1 and the largest batch that fits, plus 8k at batch 1. The 8k
largest-batch, 16k and 32k points are not measured: the reference kit requires at least three repeats and the
remaining four points would need about $320 of H200 time, above the remaining Modal credit. The competition
rerun covers the full row. The two batch-1 points at 1k and 2k are slightly slower, 0.9957x and 0.9871x, and
are reported as measured; the geometric mean includes them.

`torch.compile` was rejected on the same step: max-autotune 1.0557x and reduce-overhead 1.047x, both below the
fused scan.

## Reproduce

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The wrapper runs the kit's one-point measure command on the head tree, which uses the fused scan. The
seven-point record is `competition/results/nemotron-fused-scan-sweep.json`; the 8k A/B is
`competition/results/nemotron-fused-scan-8k-ab.json`; the profile and one-block probe are
`competition/results/nemotron-fused-scan-profile.json` and `competition/results/nemotron-fused-scan-scanprobe.json`.

## Limits

One GPU type, one seed, three repeats per side. The sweep covers seven of the row's eleven points; the
remaining four are disclosed above and are left to the competition rerun. The fused path handles
single-document rows only. A point within noise counts as 1.0 in the geometric-mean comparison.
