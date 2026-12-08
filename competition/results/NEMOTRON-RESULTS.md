# opt-nemotron: the TF32 scan carries to the full step

The official `nemotron-3.5-lightning-sft-lora-ep8` row, 8x H200, 25-step launches, three repeats per side.
The model is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`; the base is
`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`.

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
is 7262.4 to 7419.2 tokens/s/GPU (1.0216x).

## Conditions

reference row nemotron-3.5-lightning-sft-lora-ep8 (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded warm-up launch per side per point, 3 interleaved repeats per side, base e4048dd7cbbfbc71dacf58281fa0f9063675af9f, gain 1.0182 (+1.82%): the geometric mean of the speedups of the 11 points both sides fit, a point within noise counted as 1.0 (seq 1k, batch 1; seq 2k, batch 1). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. Peak allocated GiB, base/head: seq 1k, batch 1 13.4/13.4; seq 1k, largest batch that fits (32) 54.8/54.8; seq 2k, batch 1 14.7/14.7; seq 2k, largest batch that fits (20) 65.4/65.4; seq 4k, batch 1 17.4/17.4; seq 4k, largest batch that fits (11) 70.8/70.8; seq 8k, batch 1 22.8/22.8; seq 8k, largest batch that fits (6) 76.1/76.1; seq 16k, batch 1 33.4/33.4; seq 16k, largest batch that fits (3) 76.2/76.2; seq 32k, batch 1 54.8/54.8; seq 32k, largest batch that fits (1) 54.8/54.8. Median seconds from launch to the end of step 1, base/head: seq 1k, batch 1 99.3/95.0; seq 1k, largest batch that fits (32) 102.7/101.3; seq 2k, batch 1 121.2/98.3; seq 2k, largest batch that fits (20) 104.2/116.0; seq 4k, batch 1 94.3/94.9; seq 4k, largest batch that fits (11) 123.8/106.0; seq 8k, batch 1 106.4/106.1; seq 8k, largest batch that fits (6) 110.4/109.4; seq 16k, batch 1 98.2/97.8; seq 16k, largest batch that fits (3) 115.8/119.4; seq 32k, batch 1 105.5/105.3; seq 32k, largest batch that fits (1) 105.5/105.3.

## Patch

`_scan_tf32` in `halo/models/families/nemotron_h.py` wraps `_grouped_chunk_scan`. It sets
`torch.set_float32_matmul_precision("high")` for the scan's fp32 contractions and restores the previous
precision when the scan returns. The default is on; `HALO_NEMOTRON_SCAN_TF32=0` measures the fp32 scan in the
same tree.

## Earlier probe

The 4-step full-step probe measured 1.008x (1.30 to 1.29 s) and is recorded in
`competition/results/NEMOTRON-SCAN-NEGATIVE.md`. The one-layer probe measured 1.14x at 8,192 and 1.19x at
32,768 on the scan, with output rel L2 1.6e-4 and gradient rel L2 4.9e-4. The official 25-step runs resolve
the full-step effect that the 4-step probe could not.

## Future lever: shape-aware chunk 64

The one-layer probe and a one-point full-step A/B measured a shape-aware chunk-64 policy. At 8,192 tokens,
chunk 64 is 1.0855x on the scan and 1.0179x on the full step against the submitted TF32 tree (7,446.6 to
7,579.8 tokens/s/GPU, all seven parity checks, peak 22.76 to 22.64 GiB). The lever does not extend to longer
sequences: at 16,384 tokens chunk 64 is 0.7018x on the scan (38.51 vs 27.02 ms), and at 32,768 tokens
0.9223x (59.73 vs 55.09 ms), because the inter-chunk recurrence grows with the chunk count. At 1,024 tokens
chunk 64 is 0.954x, so a safe policy would use it only in the 8,192 to 16,383 window. That would lift two of
the eleven measured points and about 0.3% of the geometric mean. The full-sweep cost for that gain was not
justified, so the submitted tree keeps chunk 128 and the TF32 scan. Records:
`competition/results/nemotron-chunk64-probe.json` and `competition/results/nemotron-chunk64-ab.json`.
