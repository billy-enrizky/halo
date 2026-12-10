# Nemotron 3.5 Lightning: a fused Mamba scan and a shape-aware recompute policy

Public page: <https://huggingface.co/spaces/billyenrizky/halo-opt-nemotron>

Track: `opt-nemotron`. Source branch: <https://github.com/billy-enrizky/halo/tree/opt-nemotron>. Full
portfolio: <https://huggingface.co/spaces/billyenrizky/halo-portfolio>.

Team lead: @billy-enrizky

The Mamba selective scan is 16.85 percent of the Nemotron 3.5 Lightning step kernel time, and the reference implementation is a chain of elementwise kernels. A fused Triton selective scan replaces that chain for single-document rows, and a shape-aware recompute policy removes the batch-1 replay where the eager activations fit. On the official UltraChat LoRA reference row, 8x H200, 25-step launches and three repeats per side, the eleven measured points give a geometric mean of 1.5428x, from 6451.9 to 9954.2 tokens/s/GPU. The 8,192-token batch-1 point is 1.9796x; the 1k and 2k batch-1 points keep the grouped scan and still gain from the recompute policy. All four batch-1 shape-policy points are independently confirmed through the official kit.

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

## The two levers

**1. Fused Mamba selective scan.** The reference Mamba scan is 16.85 percent of the step kernel time,
516.39 ms of 3,064.29 ms, and 76 percent of that scan is elementwise kernels. `halo/kernels/nemotron_scan.py`
routes a single-document mixer through the vendored mamba-ssm 2.3.2.post1 Triton SSD scan, one fused kernel.
The one-block probe measured eager 25.333 ms against fused 4.619 ms (5.4848x), with output relative L2
3.0e-3 and gradient relative L2 2.5e-4 to 6.7e-3. That is the scan's parity check: the fused kernel reproduces the reference output and its input gradient within those tolerances, and the full-step sweep re-checks the loss band on every repeat. The fused path is default for single-document rows of
4,096 tokens or more; the 1k and 2k batch-1 rows keep the grouped reference because the Triton launch and
state-passing setup outweigh the body there. Multi-document `seq_idx` rows keep the reference path.
`HALO_NEMOTRON_FUSED_SCAN=0` restores it.

**2. Shape-aware recompute.** Reentrant gradient checkpointing is the memory-bounded path for the
largest batches, but at batch 1 it only repeats the forward. The family now skips checkpointing for a
block call of 8,192 tokens or fewer, where the eager activations fit on one H200. The one-block probe
measures 1.30x to 1.37x per block at 1k to 16k with checkpointing off; the full-step A/B is the declared
gain. The largest-batch and long points stay checkpointed. `HALO_NEMOTRON_GC_MAX_TOKENS=0` disables the
policy.

## What did not work

- **Chunk sizes 64 and 256.** The fused scan's chunk 64, 128 and 256 were measured at 1k through 32k on
  one H200 forward and backward. Chunk 128 is fastest at 8k, 16k and 32k; 256 is 4.5 percent faster on
  the 4k scan in one probe, which is below the full-step noise, and 64 is slower at every long shape.
  The default stays 128. Record: `competition/results/nemotron-scan-chunk-probe.json`.
- **`torch.compile` on the same step.** max-autotune 1.0557x and reduce-overhead 1.047x, both below the
  fused scan.
- **A fused multi-document scan.** The fused kernel does not reproduce the document resets from
  `seq_idx`; that path stays on the grouped body. The official row is unpacked, so this is outside the
  measured result.

## Formal verification

`competition/formal/lean/LeanMathlib/MambaScan.lean` proves the chunk-composition, state-carry,
per-document independence and length-split reconstruction theorems over the reals. The TLA+ model
`MambaScanDocuments.tla` checks the interleaved two-document state machine: 251 states, 251 distinct, no
error. `competition/formal/REPORT.md` names the boundary: this is the scan algebra and document partition,
not the Triton or PTX bit-level behaviour. TensorLean is inspected but not claimed for this kernel family.

## Independent verification through the official kit

The participant package's own `compare.py run` was rerun on the four batch-1 shapes, 8x H200, three
repeats per side and two warm-up launches. Every launch passed all seven checks: `finite_loss`,
`batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Record |
| --- | ---: | ---: | ---: | --- |
| seq 1k, batch 1 | 2,231.4 | 2,879.0 | 1.290x | `nemotron-kit-verify-1k2k.json` |
| seq 2k, batch 1 | 4,419.6 | 5,781.9 | 1.308x | `nemotron-kit-verify-1k2k.json` |
| seq 4k, batch 1 | 6,726.6 | 11,630.8 | 1.729x | `nemotron-kit-verify-4k.json` |
| seq 8k, batch 1 | 7,304.4 | 14,504.7 | 1.986x | `nemotron-kit-verify-8k.json` |

The 1k and 2k points are a same-job two-point run with a geometric mean of 1.299x and both outside noise.
The 4k and 8k reruns reproduce the table's 1.7209x and 1.9796x to 0.5 and 0.3 percent. The app that ran
the 1k/2k verification is `competition/modal/halo_nemotron_gc_verify_1k2k.py`.

## Reproduce

Inside the Halo 1.3.0 Hopper image on one 8-GPU node:

```bash
python competition/bench/compare_nemotron.py --seq 8192 --root /tmp/nemotron-repro
```

The wrapper runs the reference kit's one-point measure command on the head tree, which uses the fused scan
and the recompute policy. The four-point A/B is reproducible from the public fork with the Modal app
`competition/modal/halo_nemotron_gc_ab.py`; the composite record is rendered by
`competition/bench/combine_nemotron_shape_policy.py`.

The full record is `competition/results/nemotron-shape-policy-sweep.json`; the same-job A/Bs are
`nemotron-gc-ab-1k8k.json` and `nemotron-gc-ab-2k4k.json`; the isolate probes are
`nemotron-gc-probe.json`, `nemotron-scan-chunk-probe.json` and `nemotron-layer-profile.json`.

A clean public checkout at `02304e70` ran the wrapper on 8x H200 and measured 14401.7 tokens/s/GPU at 8,192 tokens, 76.57 GiB allocated and return code 0; the record is `competition/results/nemotron-clean-repro.json`.

## Platforms used

- **Modal**: every GPU run behind these numbers, on the Halo 1.3.0 Hopper image. The shape-policy A/Bs ran
  on the `billy-enrizky` workspace; the original eleven-point fused-scan sweep ran on the recorded
  `enrizky-brillian` and `muhammadenrizky-brillian` workspaces. The apps are
  `competition/modal/halo_nemotron_gc_ab.py` and `competition/modal/halo_nemotron_gc_verify_1k2k.py`.
- **Hugging Face Hub**: the public Nemotron checkpoint and the UltraChat reference data.
- **Halo**: the training framework, the fused-scan family patch and the reference benchmark harness.

## Limits

- One GPU type, one seed, three repeats per side. The four changed batch-1 points are same-job A/Bs and
  all four are independently kit-verified; the other seven points are from the earlier fused-scan sweep and
  are used unchanged because the shape policy is inactive there.
- The 8k batch-1 head peak is 76.56 GiB allocated, against 22.76 GiB for the base. It fits an H200 with
  headroom, but it is a memory-for-time trade, not a memory saving. The largest-batch points keep
  checkpointing and their original peaks.
- The fused path handles single-document rows only; multi-document batches stay on the reference path.
- A point within the kit's noise margin counts as 1.0 in the geometric-mean comparison.


## Third-party materials

- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- `HuggingFaceH4/ultrachat_200k`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`
- mamba-ssm 2.3.2.post1's Triton SSD kernels, Apache 2.0, vendored under `halo/kernels/mamba_ssm/`
- Halo 1.3.0, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

---

Generated from `competition/results/nemotron-shape-policy-sweep.json` by
`competition/bench/render_nemotron_results.py`. The GitHub branch is authoritative.
