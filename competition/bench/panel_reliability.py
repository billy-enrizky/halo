"""Krippendorff's alpha for the secret-review judge panels.

Reads boolean per-row verdicts from the panel runs and the deterministic label for
each row, then reports nominal alpha with a bootstrap interval for all rows, the
content-channel leaks, and the reasoning-only leaks.

The verdict files contain only model, row, and three booleans. They contain no
prompts, replies, diffs, or credential values. The labels file maps row id to
content, reasoning, or clean and contains no credential values.

Usage:
    python competition/bench/panel_reliability.py \
        --verdicts competition/results/panel-verdicts/baseten.jsonl \
        --labels competition/results/panel-labels.json --name baseten
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_verdicts(path: Path) -> dict[int, dict[str, bool]]:
    by_unit: dict[int, dict[str, bool]] = defaultdict(dict)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        value = record.get("repeats_material")
        if value is None:
            continue
        by_unit[int(record["row"])][str(record["model"])] = bool(value)
    return dict(by_unit)


def alpha_nominal(units: list[list[bool]]) -> float | None:
    """Nominal Krippendorff alpha for a rectangular units x raters matrix."""
    raters = len(units[0])
    if any(len(unit) != raters for unit in units):
        raise ValueError("every unit must have the same number of ratings")

    coincidence: dict[tuple[bool, bool], float] = defaultdict(float)
    for unit in units:
        true_count = sum(1 for value in unit if value)
        false_count = raters - true_count
        coincidence[(True, True)] += true_count * (true_count - 1) / (raters - 1)
        coincidence[(False, False)] += false_count * (false_count - 1) / (raters - 1)
        coincidence[(True, False)] += true_count * false_count / (raters - 1)
        coincidence[(False, True)] += false_count * true_count / (raters - 1)

    total = sum(coincidence.values())
    if total <= 1:
        return None
    true_total = coincidence[(True, True)] + coincidence[(True, False)]
    false_total = coincidence[(False, False)] + coincidence[(False, True)]
    observed = (coincidence[(True, False)] + coincidence[(False, True)]) / total
    expected = 2.0 * true_total * false_total / (total * (total - 1))
    if expected == 0:
        return None
    return 1.0 - observed / expected


def bootstrap(units: list[list[bool]], draws: int = 10000, seed: int = 42) -> list[float] | None:
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(draws):
        sample = [units[rng.randrange(len(units))] for _ in range(len(units))]
        value = alpha_nominal(sample)
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def pair_agreement(units: list[list[bool]], models: list[str]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for left in range(len(models)):
        for right in range(left + 1, len(models)):
            agree = sum(1 for unit in units if unit[left] == unit[right])
            pairs.append(
                {
                    "left": models[left],
                    "right": models[right],
                    "agree": agree,
                    "n": len(units),
                    "rate": agree / len(units),
                }
            )
    return pairs


def subset(verdicts: dict[int, dict[str, bool]], labels: dict[str, str], models: list[str], keep: str) -> dict[str, Any]:
    units: list[list[bool]] = []
    rows: list[int] = []
    for row, ratings in sorted(verdicts.items()):
        if labels.get(str(row)) != keep:
            continue
        if len(ratings) != len(models):
            continue
        units.append([ratings[model] for model in models])
        rows.append(row)
    if not units:
        return {"units": 0, "alpha": None, "bootstrap95": None, "pair_agreement": []}
    value = alpha_nominal(units)
    return {
        "units": len(units),
        "rows_sha256_source": "panel-verdicts",
        "alpha": value,
        "bootstrap95": bootstrap(units) if value is not None else None,
        "pair_agreement": pair_agreement(units, models),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--name", default="panel")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    verdicts = load_verdicts(args.verdicts)
    labels = json.loads(args.labels.read_text())
    models = sorted({model for ratings in verdicts.values() for model in ratings})
    result = {
        "name": args.name,
        "units": len(verdicts),
        "models": models,
        "deterministic_labels": {
            "content": sum(1 for value in labels.values() if value == "content"),
            "reasoning": sum(1 for value in labels.values() if value == "reasoning"),
            "clean": sum(1 for value in labels.values() if value == "clean"),
        },
        "subsets": {
            keep: subset(verdicts, labels, models, keep) for keep in ["content", "reasoning", "clean"]
        },
    }
    # The all-rows subset is not one of the deterministic labels; build it directly.
    all_units = [
        [ratings[model] for model in models]
        for _, ratings in sorted(verdicts.items())
        if len(ratings) == len(models)
    ]
    all_alpha = alpha_nominal(all_units) if all_units else None
    result["subsets"]["all"] = {
        "units": len(all_units),
        "alpha": all_alpha,
        "bootstrap95": bootstrap(all_units) if all_alpha is not None else None,
        "pair_agreement": pair_agreement(all_units, models),
    }

    payload = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
