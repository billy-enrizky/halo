#!/usr/bin/env python
"""Compare the base Halo tree with the Mistral Small 4 fused-wrapper tree on one node.

The participant package ships no ``opt-mistral`` reference row. This harness materializes the base
commit and the current commit from Git, copies the same Mistral Small 4 config and FineWeb token slice
into both trees, and runs paired eight-GPU launches. The first launch of each side is a compile
warm-up and is discarded when there are at least three, matching the reference kit. The head side
scores the wrapper's hidden states through the fused head; the tower's own Liger kernels stay on.

Run inside the Halo 1.3.0 Hopper image from the repository root:

    python competition/bench/compare_mistral.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
      --seq 8192 --repeats 3

The command prints one JSON object and a manifest-ready point block. It downloads no private data,
installs nothing, and writes all work under ``--work-root``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

CONFIG = "examples/sft/mistral4/mistral4-fineweb-lora-ep8-hub.yaml"
DATA = "competition/data/mistral-fineweb-1048576"


def last_metric(text: str, name: str) -> float | None:
    matches = re.findall(rf"'{name}':\s*'([0-9.eE+-]+)'", text)
    return float(matches[-1]) if matches else None


def archive_tree(repo: Path, commit: str, destination: Path) -> None:
    archive = subprocess.run(["git", "archive", commit], cwd=repo, check=True, stdout=subprocess.PIPE).stdout
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        tar.extractall(destination, filter="data")


def prepare_tree(
    repo: Path, commit: str, destination: Path, config: str = CONFIG, data: str = DATA, data_rel: str = DATA
) -> None:
    archive_tree(repo, commit, destination)
    config_target = destination / config
    config_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / config, config_target)
    # The tree always receives the rows at the recipe's own relative path; ``--data`` may point anywhere,
    # including a mounted volume, and is never the copy destination.
    source_data = Path(data) if Path(data).is_absolute() else repo / data
    data_target = destination / data_rel
    if data_target.exists():
        shutil.rmtree(data_target)
    data_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_data, data_target)


def run_launch(
    tree: Path,
    seq: int,
    steps: int,
    batch: int,
    side: str,
    repeat: int,
    work_root: Path,
    attn: str,
    nproc: int = 8,
    config: str = CONFIG,
) -> dict:
    log = work_root / "logs" / f"{side}-s{seq}-r{repeat}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    output_dir = work_root / "outputs" / f"{side}-s{seq}-r{repeat}"
    command = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        "scripts/training/sft.py",
        config,
        "--report_to=none",
        f"--max_steps={steps}",
        f"--max_length={seq}",
        f"--per_device_train_batch_size={batch}",
        f"--attn_implementation={attn}",
        f"--output_dir={output_dir}",
    ]
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        # Each side must import its own tree's ``halo``, not the caller's: an inherited PYTHONPATH would
        # make both sides run the same commit's code.
        environment = {**os.environ, "PYTHONPATH": str(tree)}
        proc = subprocess.run(command, cwd=tree, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=False)
    text = log.read_text(encoding="utf-8")
    step_time = last_metric(text, "step_time_seconds")
    if step_time is None:
        runtime = last_metric(text, "train_runtime")
        if runtime is not None and steps:
            step_time = runtime / steps
    peak = last_metric(text, "peak_allocated_gb")
    loss = last_metric(text, "train_loss") or last_metric(text, "loss")
    record = {
        "seq": seq,
        "batch": batch,
        "side": side,
        "repeat": repeat,
        "returncode": proc.returncode,
        "wall_seconds": round(time.monotonic() - started, 2),
        "step_time_seconds": step_time,
        "peak_allocated_gb": peak,
        "loss": loss,
        "log": str(log),
    }
    if proc.returncode and "OutOfMemoryError" in text:
        record["status"] = "oom"
    elif proc.returncode:
        record["status"] = "failed"
    else:
        record["status"] = "ok"
    return record


def flatten(payload: dict, discard_first: bool = True) -> tuple[float, float] | None:
    """Return the mean base and head step times when both sides produced timed steps.

    The first launch of each side is a compile warm-up when there are at least three launches. The
    reference kit discards its warm-ups, so the default does the same; ``--keep-warmup`` restores the
    raw all-launch mean for inspection.
    """
    # A launch can finish without a step metric when ``--steps`` is below the toolkit's reporting window.
    base_ok = [r for r in payload["results"] if r["side"] == "base" and r["step_time_seconds"] is not None]
    head_ok = [r for r in payload["results"] if r["side"] == "head" and r["step_time_seconds"] is not None]
    if not base_ok or not head_ok:
        return None
    if discard_first and len(base_ok) >= 3:
        base_ok = base_ok[1:]
    if discard_first and len(head_ok) >= 3:
        head_ok = head_ok[1:]
    base_time = sum(r["step_time_seconds"] for r in base_ok) / len(base_ok)
    head_time = sum(r["step_time_seconds"] for r in head_ok) / len(head_ok)
    return base_time, head_time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Halo base commit")
    parser.add_argument("--seq", type=int, default=8192, help="sequence length")
    parser.add_argument("--repeats", type=int, default=3, help="pairs of base and head launches")
    parser.add_argument("--keep-warmup", action="store_true", help="include the first compile launch in the mean")
    parser.add_argument("--steps", type=int, default=4, help="optimizer steps per launch")
    parser.add_argument("--batch", type=int, default=1, help="per-device train batch")
    parser.add_argument("--attn", default="flash_attention_3", help="attention implementation")
    parser.add_argument("--work-root", default="/tmp/halo-mistral-compare", help="scratch directory")
    parser.add_argument("--out", help="optional JSON result path, rewritten after every launch")
    parser.add_argument("--sides", default="both", choices=("both", "base", "head"), help="which sides to launch")
    parser.add_argument("--nproc", type=int, default=8, help="ranks per launch")
    parser.add_argument("--config", default=CONFIG, help="recipe compared on both sides")
    parser.add_argument("--data", default=DATA, help="token folder compared on both sides")
    parser.add_argument(
        "--data-rel",
        default=DATA,
        help="the path the recipe names for those rows, relative to the tree root",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    repo = Path(__file__).resolve().parents[2]
    out = Path(args.out).expanduser().resolve() if args.out else None
    payload = json.loads(out.read_text(encoding="utf-8")) if out and out.is_file() else {}
    if payload and (payload["seq"], payload["batch"]) != (args.seq, args.batch):
        raise SystemExit(f"{out} holds seq {payload['seq']} batch {payload['batch']}, not this point")
    work_root = Path(args.work_root).expanduser().resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    base_tree, head_tree = work_root / "base", work_root / "head"
    trees_ready = (base_tree / args.data_rel).is_dir() and (head_tree / args.config).is_file()
    if payload and not trees_ready:
        # A resumed point whose trees were built for another recipe or row set must rebuild them.
        payload = {}
    if not payload:
        base_commit = subprocess.run(
            ["git", "rev-parse", args.base], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()
        head_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()
        prepare_tree(repo, base_commit, base_tree, args.config, args.data, args.data_rel)
        prepare_tree(repo, head_commit, head_tree, args.config, args.data, args.data_rel)
        payload = {
            "base_commit": base_commit,
            "head_commit": head_commit,
            "seq": args.seq,
            "batch": args.batch,
            "steps": args.steps,
            "attention": args.attn,
            "results": [],
        }
    tree_of = {"base": base_tree, "head": head_tree}
    order = ("base", "head") if args.sides == "both" else (args.sides,)
    for repeat in range(1, args.repeats + 1):
        for side in order if repeat % 2 else order[::-1]:
            finished = {
                r["side"] for r in payload["results"] if r["repeat"] == repeat and r["status"] in ("ok", "oom")
            }
            if side in finished:
                continue
            if any(r["side"] == side and r["status"] in ("oom", "failed") for r in payload["results"]):
                continue
            payload["results"].append(
                run_launch(
                    tree_of[side],
                    args.seq,
                    args.steps,
                    args.batch,
                    side,
                    repeat,
                    work_root,
                    args.attn,
                    args.nproc,
                    args.config,
                )
            )
            if out:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))  # noqa: T201 - manifest output
    timed = flatten(payload, discard_first=not args.keep_warmup)
    if timed:
        base_time, head_time = timed
        print(  # noqa: T201 - manifest output
            f"point: seq {args.seq}, batch {args.batch}, base {base_time:.4f} s, head {head_time:.4f} s, "
            f"speedup {base_time / head_time:.4f}x"
        )
    else:
        statuses = " ".join(f"{r['side']}={r['status']}" for r in payload["results"])
        print(f"point: seq {args.seq}, batch {args.batch}, {statuses}")  # noqa: T201 - manifest output
    return 0 if all(r["status"] in ("ok", "oom") for r in payload["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
