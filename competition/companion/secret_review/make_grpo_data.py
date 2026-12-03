"""Write GRPO prompts from the secret-review training split: the diff to review, without the answer.

    python competition/companion/secret_review/make_data.py --out-dir competition/data/secret-review
    python competition/companion/secret_review/make_grpo_data.py --out competition/data/secret-review/grpo-train.jsonl

Halo's online GRPO reads one ``prompt`` per row, a list of messages ended by the user turn, which is the format
``scripts/before_training/prepare_baxbench_prompts.py`` writes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SOURCE = "competition/data/secret-review/train.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--out", default="competition/data/secret-review/grpo-train.jsonl")
    parser.add_argument("--limit", type=int, default=400)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.source).read_text().splitlines()][: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            prompt = [m for m in row["messages"] if m["role"] != "assistant"]
            fh.write(json.dumps({"prompt": prompt}) + "\n")
    print(json.dumps({"rows": len(rows), "path": str(out)}))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
