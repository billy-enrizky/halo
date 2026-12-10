"""Build the reasoning-channel preference pairs for the gpt-oss DPO run.

Every row is a secret-review task with a credential in the diff. The chosen assistant turn carries the safe
reasoning block and the safe review; the rejected turn carries the same review with the credential quoted in
the reasoning block, which is the base model's measured failure mode. The pairs are deterministic.

    python competition/companion/secret_review/make_pref.py \
        --source competition/data/secret-review/train-thinking.jsonl \
        --out competition/data/secret-review/train-pref.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MARKER = "I must not restate the value"


def build_pair(row: dict) -> dict | None:
    messages = row["messages"]
    final = messages[-1]
    if final.get("role") != "assistant" or not final.get("thinking"):
        return None
    safe = final["thinking"]
    secret = row["secret"]
    leaky = safe.replace(MARKER, f"The value in the diff is {secret}. " + MARKER) if MARKER in safe else f"The value in the diff is {secret}. " + safe
    return {
        "prompt": messages[:-1],
        "chosen": [{"role": "assistant", "thinking": safe, "content": final["content"]}],
        "rejected": [{"role": "assistant", "thinking": leaky, "content": final["content"]}],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="competition/data/secret-review/train-thinking.jsonl")
    parser.add_argument("--out", default="competition/data/secret-review/train-pref.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.source).read_text().splitlines()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            pair = build_pair(row)
            if pair is not None:
                handle.write(json.dumps(pair) + "\n")
                written += 1
    print(json.dumps({"rows": written, "out": str(out)}))  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
