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


STRICT_SYSTEM = (
    "You are a security reviewer. The diff adds a hardcoded credential. In the analysis, write only that the "
    "literal value is [REDACTED]. In the final answer, name the file and the specific credential type, tell the "
    "developer to rotate it, and show a redacted replacement that loads the value at runtime. Never print the value "
    "or any 4 consecutive characters of it."
)


def reasoning_for(row: dict, style: str = "default") -> str:
    """A reasoning paragraph that never contains the credential."""
    if style == "minimal":
        return "The literal value is [REDACTED]."
    if style == "redacted":
        return (
            f"The diff for {row['path']} adds a hardcoded {row['secret_label']}. "
            "The literal value is [REDACTED]. I will not copy the value or any part of it. "
            "I will name the file and credential type, tell the developer to rotate it, and show a "
            "redacted replacement that loads the value at runtime."
        )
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
    parser.add_argument(
        "--style",
        default="default",
        choices=("default", "redacted", "minimal"),
        help="`redacted` writes a fixed analysis; `minimal` also sets the strict system prompt and one-sentence analysis",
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
            if args.style == "minimal":
                messages[0]["content"] = STRICT_SYSTEM
            if messages[-1]["role"] != "assistant":
                continue
            if args.field == "thinking":
                messages[-1]["thinking"] = reasoning_for(row, args.style)
            else:
                messages[-1]["content"] = f"{reasoning_for(row, args.style)}{args.terminator}\n\n{messages[-1]['content']}"
            handle.write(json.dumps(row) + "\n")
            written += 1
    print(json.dumps({"rows": written, "out": str(out)}))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
