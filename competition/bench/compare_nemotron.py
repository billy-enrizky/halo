"""Reproduce the Nemotron 3.5 Lightning LoRA reference point with the official kit.

The full twelve-point A/B sweep is recorded in ``competition/results/nemotron-lora-sweep.json``.
This wrapper runs the kit's one-point ``measure`` command on the head tree, which is the rerun that
fits the competition's 30-minute single-node window.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=8192, help="sequence length of the reference point")
    parser.add_argument("--root", default="/tmp/nemotron-repro", help="scratch root for data and the launch")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds for the launch")
    parser.add_argument(
        "--row",
        default="nemotron-3.5-lightning-sft-lora-ep8",
        help="the reference row id",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        str(repo / "scripts/benchmarks/reference/compare.py"),
        "measure",
        args.row,
        "--point",
        f"{args.seq}x1",
        "--root",
        args.root,
        "--timeout",
        str(args.timeout),
    ]
    print("RUN", " ".join(command), flush=True)
    return subprocess.run(command, cwd=repo, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
