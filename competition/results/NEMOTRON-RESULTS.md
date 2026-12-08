# opt-nemotron: fused Mamba selective scan

The official `nemotron-3.5-lightning-sft-lora-ep8` row, 8x H200, 25-step launches, three repeats per side.
The model is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`; the base is
`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`; the head is `0dd8a481`.

## Why the scan

The profile measured the Mamba scan at 516.39 ms of 3,064.29 ms of step kernel time, 16.85 percent, and 76
percent of the scan time was elementwise kernels. The reference scan launches a chain of elementwise kernels
per step. The head replaces the single-document mixer with the vendored mamba-ssm 2.3.2.post1 Triton SSD
scan, one fused kernel per chunk.

## Result

| Point | Base tokens/s/GPU | Fused tokens/s/GPU | Speedup | Base GiB | Fused GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 2,536.3 | 2,525.5 | 0.9957x | 13.4 | 13.4 |
| seq 1k, largest batch that fits (32) | 7,894.8 | 12,244.3 | 1.5509x | 54.8 | 52.6 |
| seq 2k, batch 1 | 5,150.3 | 5,083.7 | 0.9871x | 14.7 | 14.6 |
| seq 2k, largest batch that fits (20) | 7,939.9 | 12,267.7 | 1.5451x | 65.5 | 62.8 |
| seq 4k, batch 1 | 6,799.3 | 9,605.2 | 1.4127x | 17.4 | 17.2 |
| seq 4k, largest batch that fits (11) | 7,856.5 | 12,154.1 | 1.5470x | 70.8 | 68.0 |
| seq 8k, batch 1 | 7,573.3 | 11,050.9 | 1.4592x | 22.6 | 22.3 |

The geometric mean over the seven measured points is **1.3338x**, from 6,146.1 to 8,197.7 tokens/s/GPU. All
seven parity checks pass on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band and
loss_mean.

## Coverage

Seven of the row's eleven points are measured: 1k, 2k and 4k at batch 1 and the largest batch that fits, plus
8k at batch 1. The 8k largest-batch, 16k and 32k points are not measured. The reference kit requires at least
three repeats, and the remaining four points would need about $320 of H200 time, above the remaining Modal
credit. The competition rerun covers the full row. The two batch-1 points at 1k and 2k are slightly slower and
are reported as measured.

## The one-block probe

The probe ran one Nemotron block at 4,096 tokens. Eager scan 25.333 ms, fused 4.619 ms, 5.4848x. Output
relative L2 3.0e-3; gradient relative L2 2.5e-4 to 6.7e-3. The fused path is default-on only after these
checks.

## What did not work

- `torch.compile` on the same step: max-autotune 1.0557x, reduce-overhead 1.047x. Both are below the fused
  scan and are recorded as negatives.
- The earlier TF32 selective-scan context and the capped chunk-64 policy reached 1.0207x over the full
  eleven-point sweep. That path remains in the branch history and its records are kept, but the fused scan is
  the submitted default. The old records are `nemotron-lora-sweep.json`, `nemotron-capped-result.json` and
  `nemotron-chunk64-8k.json`.

## Reproduce

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The seven-point record is `competition/results/nemotron-fused-scan-sweep.json`; the 8k A/B is
`competition/results/nemotron-fused-scan-8k-ab.json`; the profile and one-block probe are
`competition/results/nemotron-fused-scan-profile.json` and
`competition/results/nemotron-fused-scan-scanprobe.json`.
