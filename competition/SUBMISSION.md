# Submission

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 at revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
- Best-use tracks: modal
- Team lead: @billy-enrizky
- Branch of the public fork that holds the final code: opt-nemotron

## What was slow, and what changed

The Mamba selective scan is 16.85 percent of the step kernel time, 516.39 ms of 3,064.29 ms, and 76 percent
of that scan was elementwise kernels. `halo/kernels/nemotron_scan.py` routes a single-document mixer through
the vendored mamba-ssm 2.3.2.post1 Triton SSD scan, one fused kernel. The one-block probe measured eager
25.333 ms against fused 4.619 ms (5.4848x), with output relative L2 3.0e-3 and gradient relative L2
2.5e-4 to 6.7e-3. The fused path is default for single-document rows of 4,096 tokens or more; short rows
keep the grouped reference. Multi-document `seq_idx` rows keep the reference path.
`HALO_NEMOTRON_FUSED_SCAN=0` restores it.

A second, shape-aware lever removes reentrant gradient checkpointing for a block call of 8,192 tokens or
fewer, where the eager activations fit on one H200. The largest-batch and long points stay
memory-bounded. `HALO_NEMOTRON_GC_MAX_TOKENS=0` disables it.

## Result

The eleven official points, three repeats per side, 8x H200, 25 steps per launch:

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Base GiB | Head GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 2593.5 | 3350.1 | 1.2917x | 13.41 | 24.98 |
| seq 1k, largest batch that fits (32) | 7894.8 | 12244.3 | 1.5509x | 54.75 | 52.56 |
| seq 2k, batch 1 | 4408.5 | 5667.8 | 1.2856x | 14.75 | 37.63 |
| seq 2k, largest batch that fits (20) | 7939.9 | 12267.7 | 1.5451x | 65.45 | 62.76 |
| seq 4k, batch 1 | 6727.1 | 11576.7 | 1.7209x | 17.41 | 44.44 |
| seq 4k, largest batch that fits (11) | 7856.5 | 12154.1 | 1.5470x | 70.81 | 67.95 |
| seq 8k, batch 1 | 7293.3 | 14438.1 | 1.9796x | 22.76 | 76.56 |
| seq 8k, largest batch that fits (6) | 7720.2 | 12034.0 | 1.5588x | 76.15 | 73.14 |
| seq 16k, batch 1 | 7328.5 | 11251.9 | 1.5354x | 33.43 | 32.55 |
| seq 16k, batch 3 | 7367.5 | 11409.3 | 1.5486x | 76.20 | 73.25 |
| seq 32k, batch 1 | 7002.7 | 10622.0 | 1.5168x | 54.80 | 53.11 |

The geometric mean is **1.5428x**, from 6451.9 to
9954.2 tokens/s/GPU. The four batch-1 points that the policy changes are
same-job A/Bs on the final code commit `4c245ee1`: 1k 1.2917x, 2k
1.2856x, 4k 1.7209x and 8k
1.9796x. The other seven points come from the `2ec4a1e1` fused-scan sweep,
where the shape policy is inactive because their token count is above the recompute bound or they use the
largest batch.

All seven kit checks pass on every launch: finite loss, batch digests, order, data, step-1 loss, loss band
and loss mean.

Independent kit reruns on the four batch-1 shapes measured 1.290x at 1k, 1.308x at 2k, 1.729x at 4k and
1.986x at 8k, with all seven checks passing on every launch. Records: `nemotron-kit-verify-1k2k.json`,
`nemotron-kit-verify-4k.json` and `nemotron-kit-verify-8k.json`.

## Conditions and coverage

The four changed batch-1 points are same-job base-vs-head A/Bs on code commit `4c245ee1`. The seven other
points are from the `2ec4a1e1` fused-scan sweep, where the recompute policy is inactive and the scan path is
unchanged. Every launch is 25 steps with three repeats per side and one discarded warm-up per side. The
largest-batch points keep checkpointing, so their peaks and times are the original fused-scan values.

## Reproduce

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The wrapper runs the kit's one-point measure command on the head tree, which uses the fused scan and the
recompute policy. The composite record is `competition/results/nemotron-shape-policy-sweep.json`; the
same-job A/Bs are `nemotron-gc-ab-1k8k.json` and `nemotron-gc-ab-2k4k.json`; the probes are in the same
directory.

A clean public checkout at `02304e70` ran the same wrapper on 8x H200 and measured 14401.7 tokens/s/GPU at 8,192 tokens, 76.57 GiB allocated and return code 0. The record is `competition/results/nemotron-clean-repro.json`.

**Container note.** The kit allocates torchrun's master port from the range below
`net.ipv4.ip_local_port_range`. A container that narrows that range to start at 16000, as some sandboxes do,
makes `free_port` refuse before any launch, with a message naming the fix. On a normal Linux host the default
`32768 60999` is already correct. Inside a narrow container, run
`sysctl -w net.ipv4.ip_local_port_range="32768 60999"` (or `docker run --sysctl ...`) first. This was
reproduced here and is an environment property, not a branch defect.

## Formal verification

Lean 4 proves the chunk-composition, state-carry, document-independence and length-split reconstruction
theorems in `competition/formal/lean/LeanMathlib/MambaScan.lean`. TLA+ checks the interleaved two-document
state machine in `competition/formal/tla/MambaScanDocuments.tla`: 251 states, 251 distinct, no error. The
report names the boundary: this is the scan algebra and document partition, not the Triton bit-level
behaviour.

## Platforms used

- **Modal**: every GPU run behind these numbers on the Halo 1.3.0 Hopper image, across the recorded workspaces.
- **Hugging Face Hub**: the public Nemotron checkpoint and the UltraChat reference data.
- **Halo**: the framework, the fused-scan family patch, the recompute policy and the benchmark harness added here.

## Limits

One GPU type, one seed, three repeats per side. The 8k batch-1 head peak is 76.56 GiB allocated against
22.76 GiB for the base; the trade fits an H200 but is not a memory saving. The fused path handles
single-document rows only. A point within the kit's noise margin counts as 1.0.
