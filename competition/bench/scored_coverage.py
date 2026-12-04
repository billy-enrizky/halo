"""Refuse a scored set the judge rate-limited: a row with a failed check is dropped, so a short file is a silent loss.

    python competition/bench/scored_coverage.py --rows rows.jsonl --scored scored.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--scored", required=True)
    parser.add_argument("--floor", type=float, default=0.9)
    args = parser.parse_args()
    want = sum(1 for _ in Path(args.rows).open())
    got = sum(1 for _ in Path(args.scored).open())
    print(json.dumps({"input_rows": want, "scored_rows": got}))  # noqa: T201 - CLI output
    if got < want * args.floor:
        raise SystemExit(f"only {got} of {want} rows scored: the judge rate-limited, so this run stops before training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
