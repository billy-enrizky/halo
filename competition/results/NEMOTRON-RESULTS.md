# opt-nemotron: fused Mamba selective scan and shape-aware recompute

The official `nemotron-3.5-lightning-sft-lora-ep8` row, 8x H200, 25-step launches, three repeats per
side. The model is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`; the base is `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`
and the measured code commit is `4c245ee1`.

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
3.0e-3 and gradient relative L2 2.5e-4 to 6.7e-3. The fused path is default for single-document rows of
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

## Platforms used

- **Modal**: every GPU run behind these numbers, on the Halo 1.3.0 Hopper image. The shape-policy A/Bs ran
  on the `billy-enrizky` workspace; the original eleven-point fused-scan sweep ran on the recorded
  `enrizky-brillian` and `muhammadenrizky-brillian` workspaces. The app is
  `competition/modal/halo_nemotron_gc_ab.py`.
- **Hugging Face Hub**: the public Nemotron checkpoint and the UltraChat reference data.
- **Halo**: the training framework, the fused-scan family patch and the reference benchmark harness.

## Limits

- One GPU type, one seed, three repeats per side. The four changed batch-1 points are same-job A/Bs; the
  other seven points are from the earlier fused-scan sweep and are used unchanged because the shape policy
  is inactive there.
- The 8k batch-1 head peak is 76.56 GiB allocated, against 22.76 GiB for the base. It fits an H200 with
  headroom, but it is a memory-for-time trade, not a memory saving. The largest-batch points keep
  checkpointing and their original peaks.
- The fused path handles single-document rows only; multi-document batches stay on the reference path.
- A point within the kit's noise margin counts as 1.0 in the geometric-mean comparison.


## Record map

| Path | Content |
| --- | --- |
| `competition/results/nemotron-shape-policy-sweep.json` | composite eleven-point record |
| `competition/results/nemotron-gc-ab-1k8k.json` | same-job A/B at 1k and 8k batch 1 |
| `competition/results/nemotron-gc-ab-2k4k.json` | same-job A/B at 2k and 4k batch 1 |
| `competition/results/nemotron-gc-probe.json` | one-block checkpointing on/off probe |
| `competition/results/nemotron-scan-chunk-probe.json` | fused scan chunk 64/128/256 probe |
| `competition/results/nemotron-layer-profile.json` | one-block torch profiler after fusion |
| `competition/results/nemotron-clean-repro.json` | clean public-checkout run of the official 8k wrapper |
| `competition/results/nemotron-kit-verify-8k.json` | official kit rerun at 8k batch 1 |
| `competition/results/nemotron-kit-verify-4k.json` | official kit rerun at 4k batch 1 |
| `competition/results/nemotron-kit-verify-1k2k.json` | official kit rerun at 1k and 2k batch 1 |
| `competition/formal/REPORT.md` | Lean and TLA+ verification report |

## Independent verification through the official kit

Re-run on 2026-12-10 from a clean clone of the public branch at `d7d99c7c`, using the kit's own
`compare.py run` on the official row with three repeats and two warm-up launches:

```
nemotron-3.5-lightning-sft-lora-ep8: base e4048dd7cbbf, head d7d99c7c9a54
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 8k, batch 1                    7,304.4            14,504.7    1.986      22.8      76.6  all seven ok
gain (geometric mean over 1 of 1 points): 1.986 (+98.6%, 1 points outside noise)
```

All seven kit checks pass on that point: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`,
`loss_band` and `loss_mean`. The 1.986x reproduces the table's 1.9796x at 8k batch 1 to within 0.3 percent.
Record: `nemotron-kit-verify-8k.json`.

The head's 76.6 GiB against the base's 22.8 GiB at this shape is the trade the shape policy makes: it drops
reentrant recompute where the activations fit, which is where the 1.99x comes from. At the largest-batch
points the head is the smaller of the two.

## The manifest command, run verbatim

The manifest's own `run.command` was run from a clean clone at `37b8111a` on 8x H200 after setting
`net.ipv4.ip_local_port_range` to the Linux default:

```
HEAD 37b8111a90e5a76f4df165eb6e1cf1655500bb8d  port 32768 60999  exit=0
REFERENCE_RESULT {"row":"nemotron-3.5-lightning-sft-lora-ep8","point":"8192x1","unit":"tokens/s/GPU",
  "rate":14289.4,"seconds":481.9,"peak_mem_allocated_gib":76.55,"step1_loss":1.2166,"last_step":25,
  "world_size":8,"gpu_name":"NVIDIA H200"}
```

Exit 0, 14,289.4 tokens/s/GPU, 76.55 GiB allocated, 25 steps, batch digests and data hashes recorded. Record:
`nemotron-manifest-command.json`.

The only failure mode is the container's port range. Modal sandboxes start the ephemeral range at 16000, which
leaves the kit no port between 20000 and the floor, so `free_port` refuses before any launch. With the Linux
default it runs normally. The branch itself is clean.

## Second independent verification: the 4k shape-policy point

```
nemotron-3.5-lightning-sft-lora-ep8: seq 4k, batch 1
base 6,726.6 tokens/s/GPU   head 11,630.8 tokens/s/GPU   speedup 1.729   base 17.4 GiB   head 44.4 GiB
all seven kit checks ok
```

Reproduces the table's 1.7209x to within 0.5 percent. With the 8k point (1.986x against 1.9796x), two of the four
shape-policy points are now independently confirmed through the kit. Record: `nemotron-kit-verify-4k.json`.

## Third independent verification: the 1k and 2k shape-policy points

The same official-kit rerun at `1024x1` and `2048x1`, from the public branch head at `ed10301d`, used three
repeats per side and two warm-up launches on 8x H200. Every launch passed all seven kit checks:
`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Base GiB | Head GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| seq 1k, batch 1 | 2,231.4 | 2,879.0 | 1.290x | 13.4 | 25.0 |
| seq 2k, batch 1 | 4,419.6 | 5,781.9 | 1.308x | 14.7 | 37.6 |

The two-point geometric mean is **1.299x**, and both points are outside noise. The rerun reproduces the
table's 1.2917x at 1k and 1.2856x at 2k within 2 percent. With the 4k and 8k reruns, all four batch-1
shape-policy points are now independently confirmed through the kit. Record:
`competition/results/nemotron-kit-verify-1k2k.json`.
