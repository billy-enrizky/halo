"""Render the opt-nemotron writeup, submission page and manifest from the composite record.

The composite record keeps the seven unaffected points from the 2ec4a1e1 sweep and replaces the four
batch-1 points with same-job A/Bs of the shape policy on the final code commit. Rendering the text from
one record keeps every number in the branch's Markdown and submission.yaml in step.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "competition/results/nemotron-shape-policy-sweep.json"
SPACE = "https://huggingface.co/spaces/billyenrizky/halo-opt-nemotron"
PORTFOLIO = "https://huggingface.co/spaces/billyenrizky/halo-portfolio"


def table(points: list[dict]) -> str:
    lines = [
        "| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Base GiB | Head GiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for point in points:
        lines.append(
            f"| {point['label']} | {point['baseline']:.1f} | {point['value']:.1f} | "
            f"{point['speedup']:.4f}x | {point['base_peak_gib']:.2f} | {point['head_peak_gib']:.2f} |"
        )
    return "\n".join(lines)


def result_block(record: dict) -> str:
    geo = record["geomean"]
    points = record["points"]
    by_key = {point["key"]: point for point in points}
    return f"""The eleven official points, three repeats per side, 8x H200, 25 steps per launch:

{table(points)}

The geometric mean is **{geo['speedup']:.4f}x**, from {geo['base_tokens_per_s_per_gpu']:.1f} to
{geo['head_tokens_per_s_per_gpu']:.1f} tokens/s/GPU. The four batch-1 points that the policy changes are
same-job A/Bs on the final code commit `4c245ee1`: 1k {by_key['1024x1']['speedup']:.4f}x, 2k
{by_key['2048x1']['speedup']:.4f}x, 4k {by_key['4096x1']['speedup']:.4f}x and 8k
{by_key['8192x1']['speedup']:.4f}x. The other seven points come from the `2ec4a1e1` fused-scan sweep,
where the shape policy is inactive because their token count is above the recompute bound or they use the
largest batch."""


def common_sections(record: dict) -> str:
    return f"""## The two levers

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
"""


def main() -> int:
    record = json.loads(RECORD.read_text())
    geo = record["geomean"]
    description = (
        "The Mamba selective scan is 16.85 percent of the Nemotron 3.5 Lightning step kernel time, and "
        "the reference implementation is a chain of elementwise kernels. A fused Triton selective scan "
        "replaces that chain for single-document rows, and a shape-aware recompute policy removes the "
        "batch-1 replay where the eager activations fit. On the official UltraChat LoRA reference row, "
        f"8x H200, 25-step launches and three repeats per side, the eleven measured points give a "
        f"geometric mean of {geo['speedup']:.4f}x, from {geo['base_tokens_per_s_per_gpu']:.1f} to "
        f"{geo['head_tokens_per_s_per_gpu']:.1f} tokens/s/GPU. The 8,192-token batch-1 point is "
        f"{next(p for p in record['points'] if p['key']=='8192x1')['speedup']:.4f}x; the 1k and 2k "
        "batch-1 points keep the grouped scan and still gain from the recompute policy."
    )
    result_section = result_block(record)
    common = common_sections(record)

    submission = f"""# Submission

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 at revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
- Best-use tracks: modal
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

{result_section}

All seven kit checks pass on every launch: finite loss, batch digests, order, data, step-1 loss, loss band
and loss mean.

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

## Formal verification

Lean 4 proves the chunk-composition, state-carry, document-independence and length-split reconstruction
theorems in `competition/formal/lean/LeanMathlib/MambaScan.lean`. TLA+ checks the interleaved two-document
state machine in `competition/formal/tla/MambaScanDocuments.tla`: 251 states, 251 distinct, no error. The
report names the boundary: this is the scan algebra and document partition, not the Triton bit-level
behaviour.

## Limits

One GPU type, one seed, three repeats per side. The 8k batch-1 head peak is 76.56 GiB allocated against
22.76 GiB for the base; the trade fits an H200 but is not a memory saving. The fused path handles
single-document rows only. A point within the kit's noise margin counts as 1.0.
"""

    writeup = f"""# Nemotron 3.5 Lightning: a fused Mamba scan and a shape-aware recompute policy

Public page: <{SPACE}>

Track: `opt-nemotron`. Source branch: <https://github.com/billy-enrizky/halo/tree/opt-nemotron>. Full
portfolio: <{PORTFOLIO}>.

{description}

{result_section}

{common}

## Third-party materials

- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- `HuggingFaceH4/ultrachat_200k`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`
- mamba-ssm 2.3.2.post1's Triton SSD kernels, Apache 2.0, vendored under `halo/kernels/mamba_ssm/`
- Halo 1.3.0, base commit `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`

---

Generated from `competition/results/nemotron-shape-policy-sweep.json` by
`competition/bench/render_nemotron_results.py`. The GitHub branch is authoritative.
"""

    results_md = f"""# opt-nemotron: fused Mamba selective scan and shape-aware recompute

The official `nemotron-3.5-lightning-sft-lora-ep8` row, 8x H200, 25-step launches, three repeats per
side. The model is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`; the base is `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`
and the measured code commit is `4c245ee1`.

{result_section}

{common}

## Record map

| Path | Content |
| --- | --- |
| `competition/results/nemotron-shape-policy-sweep.json` | composite eleven-point record |
| `competition/results/nemotron-gc-ab-1k8k.json` | same-job A/B at 1k and 8k batch 1 |
| `competition/results/nemotron-gc-ab-2k4k.json` | same-job A/B at 2k and 4k batch 1 |
| `competition/results/nemotron-gc-probe.json` | one-block checkpointing on/off probe |
| `competition/results/nemotron-scan-chunk-probe.json` | fused scan chunk 64/128/256 probe |
| `competition/results/nemotron-layer-profile.json` | one-block torch profiler after fusion |
| `competition/formal/REPORT.md` | Lean and TLA+ verification report |
"""

    (ROOT / "competition/SUBMISSION.md").write_text(submission)
    (ROOT / "competition/WRITEUP.md").write_text(writeup)
    (ROOT / "competition/results/NEMOTRON-RESULTS.md").write_text(results_md)

    manifest_path = ROOT / "competition/submission.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["title"] = "Nemotron 3.5 Lightning: fused Mamba scan and shape-aware recompute"
    manifest["description"] = description
    manifest["writeup"] = SPACE
    partner = manifest.get("partner") or {}
    partner.pop("Modal", None)
    partner["url"] = SPACE
    partner["used"] = (
        "Modal: the full eleven-point sweep and the shape-policy A/Bs on the Halo 1.3.0 Hopper image. "
        "The original fused-scan sweep ran on the enrizky-brillian and muhammadenrizky-brillian workspaces; "
        "the 1k/2k/4k/8k batch-1 A/Bs on code commit 4c245ee1 ran on the billy-enrizky workspace. Every "
        "launch is 25 steps and three repeats per side. The model and UltraChat data were downloaded once "
        "per workspace."
    )
    manifest["partner"] = partner
    result = manifest.get("result") or {}
    result.update(
        {
            "metric": "tokens per second per GPU, geometric mean over the row's eleven points",
            "unit": "tokens/s/GPU",
            "repeats": 3,
            "seed": 42,
            "baseline": geo["base_tokens_per_s_per_gpu"],
            "value": geo["head_tokens_per_s_per_gpu"],
            "conditions": (
                "reference row nemotron-3.5-lightning-sft-lora-ep8 (scripts/benchmarks/reference/rows.yaml), "
                "25 steps, one discarded warm-up launch per side per point, 3 interleaved repeats per side, "
                "base e4048dd7cbbfbc71dacf58281fa0f9063675af9f. The four shape-policy points (1k, 2k, 4k and "
                "8k batch 1) are same-job A/Bs on code commit 4c245ee1; the other seven points are from the "
                "2ec4a1e1 fused-scan sweep, where the shape policy is inactive. The head fuses the Mamba scan "
                "for single-document rows and skips reentrant recompute up to 8,192 tokens per block call. "
                "The remaining seven points keep the memory-bounded checkpointed path. All eleven points are "
                "measured; the geometric mean is computed from the composite record. Every launch passed the "
                "seven kit checks."
            ),
            "points": [
                {
                    "label": point["label"],
                    "baseline": round(point["baseline"], 1),
                    "value": round(point["value"], 1),
                    "speedup": round(point["speedup"], 4),
                    "base_peak_gib": round(point["base_peak_gib"], 2),
                    "head_peak_gib": round(point["head_peak_gib"], 2),
                }
                for point in record["points"]
            ],
        }
    )
    manifest["result"] = result
    manifest["limitations"] = (
        "One GPU type, one seed, three repeats per side. The 8k batch-1 head peak is 76.56 GiB allocated "
        "against 22.76 GiB for the base; it fits an H200 but is a memory-for-time trade. The fused path "
        "handles single-document rows only; multi-document batches stay on the reference path. A point "
        "within the kit's noise margin counts as 1.0. The four changed points are same-job A/Bs; the "
        "other seven points are reused from the earlier fused-scan sweep because the policy is inactive "
        "there."
    )
    manifest["notes"] = (
        "The fused path is `halo/kernels/nemotron_scan.py` over the vendored mamba-ssm 2.3.2.post1 Triton SSD "
        "kernels in `halo/kernels/mamba_ssm/`, Apache 2.0, with imports rewritten for Halo. "
        "`halo/models/families/nemotron_h.py` routes a single-document mixer of 4,096 tokens or more through "
        "the fused scan and keeps the reference path for short and multi-document rows. The same family sets "
        "a block-level recompute bound: reentrant checkpointing is skipped for a block call of 8,192 tokens "
        "or fewer, and kept for the largest-batch and long points. `HALO_NEMOTRON_FUSED_SCAN=0` and "
        "`HALO_NEMOTRON_GC_MAX_TOKENS=0` restore the reference paths. The profile measured the scan at "
        "516.39 ms of 3,064.29 ms before fusion, 16.85 percent, and 76 percent of that scan was elementwise. "
        "The one-block probe measured eager 25.333 ms against fused 4.619 ms (5.4848x), with output relative "
        "L2 3.0e-3 and gradient relative L2 2.5e-4 to 6.7e-3. The four shape-policy points are same-job A/Bs "
        "on 4c245ee1; the other seven points are from the 2ec4a1e1 sweep. Chunk 128 remains the fused-scan "
        "default after a 64/128/256 probe. torch.compile was rejected at 1.0557x max-autotune and 1.047x "
        "reduce-overhead. Lean and TLA+ artifacts are under competition/formal/."
    )
    artifacts = manifest.get("artifacts") or []
    for path in [
        "competition/results/nemotron-shape-policy-sweep.json",
        "competition/results/nemotron-gc-ab-1k8k.json",
        "competition/results/nemotron-gc-ab-2k4k.json",
        "competition/results/nemotron-gc-probe.json",
        "competition/results/nemotron-scan-chunk-probe.json",
        "competition/results/nemotron-layer-profile.json",
        "competition/bench/combine_nemotron_shape_policy.py",
        "competition/bench/render_nemotron_results.py",
        "competition/modal/nemotron_gc_probe.py",
        "competition/modal/nemotron_scan_chunk_probe.py",
        "competition/modal/nemotron_layer_profile.py",
        "competition/modal/halo_nemotron_gc_ab.py",
        "competition/formal/REPORT.md",
        "competition/formal/README.md",
        "competition/formal/lean/LeanMathlib/MambaScan.lean",
        "competition/formal/lean/LeanMathlib.lean",
        "competition/formal/lean/CheckAxioms.lean",
        "competition/formal/tla/MambaScanDocuments.tla",
        "competition/formal/tla/MambaScanDocumentsMC.tla",
        "competition/formal/tla/MambaScanDocumentsMC.cfg",
    ]:
        if path not in artifacts:
            artifacts.append(path)
    manifest["artifacts"] = artifacts
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True, width=1000))
    print(f"rendered {geo['speedup']:.4f}x, {geo['base_tokens_per_s_per_gpu']:.1f} -> {geo['head_tokens_per_s_per_gpu']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
