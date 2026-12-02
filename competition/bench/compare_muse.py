#!/usr/bin/env python
"""Compare the base Halo tree with the Muse Glimmer fused-loss tree on one node.

The participant package ships no ``opt-meta`` reference row. This harness materializes the base
commit and the current commit from Git, copies the same Muse Glimmer config and FineWeb token slice
into both trees, and runs paired eight-GPU launches. The base side sets ``use_liger_kernel=false`` so
it measures the native softcapped head. The head side uses the config's Liger fused loss.

Run inside the Halo 1.3.0 Hopper image from the repository root:

    python competition/bench/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
      --seq 8192 --repeats 3

The command prints one JSON object and a manifest-ready point block. It downloads no private data,
installs nothing, and writes all work under ``--work-root``.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

CONFIG = "examples/sft/muse/muse-glimmer-fineweb-lora.yaml"
DATA = "competition/data/muse-fineweb-1048576"


def last_metric(text: str, name: str) -> float | None:
    matches = re.findall(rf"'{name}':\s*'([0-9.eE+-]+)'", text)
    return float(matches[-1]) if matches else None


def archive_tree(repo: Path, commit: str, destination: Path) -> None:
    archive = subprocess.run(["git", "archive", commit], cwd=repo, check=True, stdout=subprocess.PIPE).stdout
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        tar.extractall(destination, filter="data")


def prepare_tree(repo: Path, commit: str, destination: Path) -> None:
    archive_tree(repo, commit, destination)
    config_target = destination / CONFIG
    config_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / CONFIG, config_target)
    data_target = destination / DATA
    if data_target.exists():
        shutil.rmtree(data_target)
    shutil.copytree(repo / DATA, data_target)


def run_launch(
    tree: Path, seq: int, steps: int, batch: int, side: str, repeat: int, work_root: Path, attn: str
) -> dict:
    log = work_root / "logs" / f"{side}-s{seq}-r{repeat}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    output_dir = work_root / "outputs" / f"{side}-s{seq}-r{repeat}"
    command = [
        "torchrun",
        "--nproc_per_node=8",
        "scripts/training/sft.py",
        CONFIG,
        "--report_to=none",
        f"--max_steps={steps}",
        f"--max_length={seq}",
        f"--per_device_train_batch_size={batch}",
        f"--attn_implementation={attn}",
        f"--output_dir={output_dir}",
    ]
    if side == "base":
        command.append("--use_liger_kernel=false")
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(command, cwd=tree, stdout=handle, stderr=subprocess.STDOUT, check=False)
    text = log.read_text(encoding="utf-8")
    step_time = last_metric(text, "step_time_seconds")
    peak = last_metric(text, "peak_allocated_gb")
    record = {
        "seq": seq,
        "batch": batch,
        "side": side,
        "repeat": repeat,
        "returncode": proc.returncode,
        "wall_seconds": round(time.monotonic() - started, 2),
        "step_time_seconds": step_time,
        "peak_allocated_gb": peak,
        "log": str(log),
    }
    if proc.returncode and "OutOfMemoryError" in text:
        record["status"] = "oom"
    elif proc.returncode:
        record["status"] = "failed"
    else:
        record["status"] = "ok"
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Halo base commit")
    parser.add_argument("--seq", type=int, default=8192, help="sequence length")
    parser.add_argument("--repeats", type=int, default=3, help="pairs of base and head launches")
    parser.add_argument("--steps", type=int, default=4, help="optimizer steps per launch")
    parser.add_argument("--batch", type=int, default=1, help="per-device train batch")
    parser.add_argument("--attn", default="flash_attention_3", help="attention implementation")
    parser.add_argument("--work-root", default="/tmp/halo-muse-compare", help="scratch directory")
    parser.add_argument("--out", help="optional JSON result path")
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    repo = Path(__file__).resolve().parents[2]
    work_root = Path(args.work_root).expanduser().resolve()
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)
    base_tree, head_tree = work_root / "base", work_root / "head"
    base_commit = subprocess.run(
        ["git", "rev-parse", args.base], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    prepare_tree(repo, base_commit, base_tree)
    prepare_tree(repo, head_commit, head_tree)
    results = []
    for repeat in range(1, args.repeats + 1):
        sides = (("base", base_tree), ("head", head_tree))
        if repeat % 2 == 0:
            sides = sides[::-1]
        for side, tree in sides:
            results.append(
                run_launch(tree, args.seq, args.steps, args.batch, side, repeat, work_root, args.attn)
            )
    payload = {
        "base_commit": base_commit,
        "head_commit": head_commit,
        "seq": args.seq,
        "batch": args.batch,
        "steps": args.steps,
        "attention": args.attn,
        "results": results,
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.out:
        out = Path(args.out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")  # noqa: T201 - manifest output
    base_ok = [r for r in results if r["side"] == "base" and r["status"] == "ok"]
    head_ok = [r for r in results if r["side"] == "head" and r["status"] == "ok"]
    if base_ok and head_ok:
        base_time = sum(r["step_time_seconds"] for r in base_ok) / len(base_ok)
        head_time = sum(r["step_time_seconds"] for r in head_ok) / len(head_ok)
        print(  # noqa: T201 - manifest output
            f"point: seq {args.seq}, batch {args.batch}, base {base_time:.4f} s, head {head_time:.4f} s, "
            f"speedup {base_time / head_time:.4f}x"
        )
    else:
        base_record = next((record for record in results if record["side"] == "base"), None)
        head_record = next((record for record in results if record["side"] == "head"), None)
        base_status = base_record["status"] if base_record else "missing"
        head_status = head_record["status"] if head_record else "missing"
        print(  # noqa: T201 - manifest output
            f"point: seq {args.seq}, batch {args.batch}, base {base_status}, head {head_status}"
        )
    return 0 if all(r["status"] in ("ok", "oom") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
