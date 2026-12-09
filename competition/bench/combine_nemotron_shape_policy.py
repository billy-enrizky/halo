"""Combine the unchanged Nemotron sweep points with the shape-policy A/B records.

The old sweep measured points where the shape policy does not apply (largest batches and the long
batch-1 points). The four batch-1 points at 1k, 2k, 4k and 8k are same-job base-vs-head A/Bs of the
final code commit. This script refuses to mix a point that is present in both sources unless the
shaped record is explicitly selected for the four changed keys.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "competition/results"
OLD = RESULTS / "nemotron-fused-scan-sweep.json"
SHAPED = [RESULTS / "nemotron-gc-ab-1k8k.json", RESULTS / "nemotron-gc-ab-2k4k.json"]
OUT = RESULTS / "nemotron-shape-policy-sweep.json"
CHANGED = {"1024x1", "2048x1", "4096x1", "8192x1"}


def main() -> int:
    old = json.loads(OLD.read_text())
    shaped_points = {}
    shaped_commits = []
    for path in SHAPED:
        record = json.loads(path.read_text())
        shaped_commits.append(record["head_commit"])
        for point in record["points"]:
            if point["key"] in shaped_points:
                raise SystemExit(f"duplicate shaped point {point['key']} in {path}")
            shaped_points[point["key"]] = point
    if set(shaped_points) != CHANGED:
        raise SystemExit(f"shaped points {sorted(shaped_points)} do not match {sorted(CHANGED)}")

    points = []
    for old_point in old["points"]:
        key = old_point["key"]
        if key in CHANGED:
            shaped = shaped_points[key]
            points.append(
                {
                    "key": key,
                    "label": old_point["label"],
                    "baseline": shaped["base_rate"],
                    "value": shaped["head_rate"],
                    "speedup": shaped["speedup"],
                    "base_peak_gib": shaped["base_peak_allocated_gib"],
                    "head_peak_gib": shaped["head_peak_allocated_gib"],
                    "source": "same-job shape-policy A/B",
                }
            )
        else:
            points.append(
                {
                    "key": key,
                    "label": old_point["label"],
                    "baseline": old_point["baseline"],
                    "value": old_point["value"],
                    "speedup": old_point["speedup"],
                    "base_peak_gib": old_point["base_peak_gib"][0],
                    "head_peak_gib": old_point["head_peak_gib"][0],
                    "source": "2ec4a1e1 fused-scan sweep; policy inactive at this point",
                }
            )

    base_geomean = math.prod(point["baseline"] for point in points) ** (1 / len(points))
    head_geomean = math.prod(point["value"] for point in points) ** (1 / len(points))
    speedup_geomean = math.prod(point["speedup"] for point in points) ** (1 / len(points))
    result = {
        "row": old["row"],
        "gpu": old["gpu"],
        "world_size": old["world_size"],
        "protocol": old["protocol"],
        "old_head_commit": old["head_commit"],
        "shape_policy_head_commits": shaped_commits,
        "points": points,
        "geomean": {
            "speedup": round(speedup_geomean, 4),
            "base_tokens_per_s_per_gpu": round(base_geomean, 1),
            "head_tokens_per_s_per_gpu": round(head_geomean, 1),
            "points": len(points),
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{result['geomean']['speedup']}x over {len(points)} points, "
        f"{result['geomean']['base_tokens_per_s_per_gpu']} to "
        f"{result['geomean']['head_tokens_per_s_per_gpu']} tokens/s/GPU"
    )
    for point in points:
        print(
            f"{point['label']:<42} {point['baseline']:>9.1f} -> {point['value']:>9.1f} "
            f"{point['speedup']:>7.4f}x  {point['source']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
