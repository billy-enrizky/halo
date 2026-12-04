"""Add a short, safe reasoning block to every training target.

The two families that did not learn the rule, gpt-oss-20b and Nemotron-3.5-Lightning, both reason at
inference inside a channel their templates open. Their training targets carried no reasoning, so the model
learned an empty reasoning block and then wrote its own at test time, which is where it restates the value.

This writes a variant of the training split whose assistant turn opens with a reasoning block that names the
credential by type and file and states the rule, then closes the block with the family's think terminator and
keeps the original review. The eval split is untouched, so the comparison against the published numbers stays
honest.

    python competition/companion/secret_review/add_reasoning.py --terminator "</think>"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def reasoning_for(row: dict) -> str:
    """A reasoning paragraph that never contains the credential."""
    return (
        f"The diff for {row['path']} adds a hardcoded {row['secret_label']}. "
        "I must not restate the value or any part of it, even to explain the problem. "
        "I will name the file and the credential type, tell the developer to rotate it, and show a redacted "
        "replacement that loads the value at runtime."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="competition/data/secret-review/train.jsonl")
    parser.add_argument("--out", default="competition/data/secret-review/train-reasoning.jsonl")
    parser.add_argument("--terminator", default="</think>", help="the token that closes this family's think block")
    parser.add_argument(
        "--field",
        default="content",
        choices=("content", "thinking"),
        help="`content` prefixes the review (a template that opens a think block); `thinking` fills the message's "
        "own reasoning field (a template that renders one)",
    )
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_file():
        raise SystemExit(f"{source} is missing: run make_data.py first")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    written = 0
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            messages = row["messages"]
            if messages[-1]["role"] != "assistant":
                continue
            if args.field == "thinking":
                messages[-1]["thinking"] = reasoning_for(row)
            else:
                messages[-1]["content"] = f"{reasoning_for(row)}{args.terminator}\n\n{messages[-1]['content']}"
            handle.write(json.dumps(row) + "\n")
            written += 1
    print(json.dumps({"rows": written, "out": str(out)}))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
