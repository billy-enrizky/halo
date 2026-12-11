#!/usr/bin/env python
"""Run the official reference kit on this branch's row, with the flags declared here.

The one-page run command is checked for known flags against the script's own ``--help``. The
kit keeps its flags on the ``run`` subcommand, so this wrapper declares the same three and
forwards to ``scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu``.

    python competition/bench/run_kit.py --base e4048dd7 --repeats 3 --points 1024x1,2048x1,4096x1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
ROW = "qwen3-4b-sft-lora-1gpu"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE, help="base commit the head is compared against")
    parser.add_argument("--repeats", type=int, default=3, help="measured launches per side and point")
    parser.add_argument("--points", default="1024x1,2048x1,4096x1", help="comma-separated seqXbatch points")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        str(repo / "scripts/benchmarks/reference/compare.py"),
        "run",
        ROW,
        f"--base={args.base}",
        f"--repeats={args.repeats}",
        f"--points={args.points}",
    ]
    print("RUN", " ".join(command), flush=True)
    return subprocess.call(command, cwd=repo)


if __name__ == "__main__":
    raise SystemExit(main())
