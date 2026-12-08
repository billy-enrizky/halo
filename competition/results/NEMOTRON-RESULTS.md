# opt-nemotron: TF32 scan plus a capped chunk-64 policy

The official `nemotron-3.5-lightning-sft-lora-ep8` row, 8x H200, 25-step launches, three repeats per side.
The model is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`; the base is
`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`.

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

The geometric mean over the 11 measured points is **1.0207x**. The 8,192 batch-1 and batch-6 points are
same-job A/Bs of the capped chunk-64 head against the base commit; the other nine points are the full-sweep
launches of the chunk-128 TF32 head, which the capped policy leaves unchanged.

## 8,192 A/B

| Point | Base tokens/s/GPU | Capped tokens/s/GPU | Speedup | Base GiB | Capped GiB |
| --- | --- | --- | --- | --- | --- |
| 8k, batch 1 | 7,266.6 | 7,556.3 | 1.0399x | 22.76 | 22.64 |
| 8k, batch 6 | 7,691.7 | 7,944.1 | 1.0328x | 76.14 | 76.43 |

All seven parity checks pass on every repeat.

## Patch

`_scan_tf32` in `halo/models/families/nemotron_h.py` wraps `_grouped_chunk_scan` in a TF32 context and restores
the previous matmul precision when the scan returns. The capped policy sets `_LONG_SCAN_CHUNK=64` only when
`8,192 <= length < 16,384`; every other length keeps the model's chunk 128.

## Length probe

The one-layer scan measures chunk 64 at 0.954x at 1,024 tokens, 1.0855x at 8,192, 0.7018x at 16,384
(38.51 vs 27.02 ms) and 0.9223x at 32,768 (59.73 vs 55.09 ms). The inter-chunk recurrence grows with the chunk
count, so the policy is capped at 16,384. The 8,192 full-step A/B confirms the short-sequence win; the longer
points keep chunk 128.

## Earlier probe

The 4-step full-step probe measured 1.008x (1.30 to 1.29 s) and is recorded in
`competition/results/NEMOTRON-SCAN-NEGATIVE.md`. The one-layer TF32 probe measured 1.14x at 8,192 and 1.19x at
32,768 on the scan with output rel L2 1.6e-4 and gradient rel L2 4.9e-4. The official 25-step runs resolve the
full-step effect that the 4-step probe could not.

## Records

- `competition/results/nemotron-lora-sweep.json`: the chunk-128 TF32 full sweep against the base.
- `competition/results/nemotron-chunk64-8k.json`: the same-job 8,192 batch-1 and batch-6 A/Bs of the capped head.
- `competition/results/nemotron-capped-result.json`: the mixed 11-point record.
- `competition/results/nemotron-scan-probe.json` and `nemotron-full-step-probe.json`: the earlier probes.
