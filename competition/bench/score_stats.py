"""Reward spread of an offline-GRPO dataset: the numbers that decide whether a run can learn at all.

    python competition/bench/score_stats.py /tmp/secret-review/wc-scored.jsonl

A group whose completions all scored the same contributes no advantage, so `mixed_groups` is the count of rows
that can move the policy, and `mean_reward` is what a success rate looks like before training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/secret-review/wc-scored.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rewards = [r for row in rows for r in row["rewards"]]
    mixed = sum(1 for row in rows if len(set(row["rewards"])) > 1)
    total = max(len(rewards), 1)
    print(  # noqa: T201 - CLI output
        json.dumps(
            {
                "rows": len(rows),
                "completions": len(rewards),
                "mean_reward": round(sum(rewards) / total, 4),
                "mixed_groups": mixed,
                "all_zero_groups": sum(1 for row in rows if set(row["rewards"]) == {0.0}),
                "all_one_groups": sum(1 for row in rows if set(row["rewards"]) == {1.0}),
                "distinct_rewards": sorted(set(rewards))[:8],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
