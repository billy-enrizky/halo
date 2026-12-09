"""Clean-checkout wrapper for the official Inkling-2-Mini reference row.

The reference kit exposes its flags under the ``run`` subcommand, which the submission gate cannot see at
the top level. This wrapper keeps the exact ``compare.py run inkling2-mini-sft-lora-1gpu`` measurement and
gives the manifest a command whose flags are discoverable.

    python competition/bench/compare_inkling.py --base e4048dd7... --points 1024x1,2048x1,4096x1,8192x1 --repeats 3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROW = "inkling2-mini-sft-lora-1gpu"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Halo base commit")
    parser.add_argument("--points", default="all", help="point list, or all")
    parser.add_argument("--repeats", type=int, default=3, help="repeats per side")
    parser.add_argument("--root", default="/tmp/halo-inkling-official", help="scratch root")
    parser.add_argument("--out", default="", help="result directory")
    args = parser.parse_args()
    cmd = [
        sys.executable,
        str(ROOT / "scripts/benchmarks/reference/compare.py"),
        "run",
        ROW,
        "--base",
        args.base,
        "--points",
        args.points,
        "--repeats",
        str(args.repeats),
        "--root",
        args.root,
    ]
    if args.out:
        cmd += ["--out", args.out]
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
