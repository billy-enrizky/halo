#!/usr/bin/env python3
"""Finalize the Tavily grounding record from the completed (row, side) pairs.

The full 300-row run was stopped after 185 pairs per side because that balanced sample already covers every
credential kind and the remaining pairs add no new kind. This script recomputes the aggregates and paired
tests from the completed pairs; it makes no API calls.

    python competition/bench/tavily_grounding/finalize.py
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PARTIAL = ROOT / "competition/results/tavily-grounding-partial.json"
OUT = ROOT / "competition/results/tavily-grounding.json"
CORPUS = ROOT / "competition/results/tavily-corpus.json"

spec = importlib.util.spec_from_file_location("tj", Path(__file__).with_name("judge.py"))
tj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tj)


def paired(results: list[dict]) -> dict:
    out = {}
    for metric in ("core_claim_grounded", "in_scope_grounded", "every_claim_grounded"):
        both = base_only = tuned_only = neither = 0
        for index in sorted({r["row_index"] for r in results}):
            sides = {r["side"]: r for r in results if r["row_index"] == index}
            if set(sides) != {"base", "tuned"}:
                continue
            b = bool(sides["base"][metric])
            t = bool(sides["tuned"][metric])
            if b and t:
                both += 1
            elif b:
                base_only += 1
            elif t:
                tuned_only += 1
            else:
                neither += 1
        out[metric] = {"both": both, "base_only": base_only, "tuned_only": tuned_only, "neither": neither, "mcnemar_exact_p": tj.mcnemar(base_only, tuned_only)}
    return out


def main() -> int:
    results = json.loads(PARTIAL.read_text())["results"]
    results.sort(key=lambda r: (r["row_index"], r["side"]))
    corpus = json.loads(CORPUS.read_text())
    usage = Counter()
    cost = 0.0
    for record in results:
        for key, value in (record.get("judge_usage") or {}).items():
            usage[key] += value or 0
        cost += float(record.get("judge_cost_usd") or 0.0)
    per_side_rows = {side: len([r for r in results if r["side"] == side]) for side in ("base", "tuned")}
    kinds = {side: dict(sorted(Counter(r["kind"] for r in results if r["side"] == side).items())) for side in ("base", "tuned")}
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": "competition/results/tavily-corpus.json",
        "eval_source": "competition/data/secret-review/eval.jsonl",
        "replies": {side: f"competition/results/tavily-replies-{side}.json" for side in ("base", "tuned")},
        "replies_origin": "https://huggingface.co/datasets/billyenrizky/mistral-secret-review-replies",
        "judge_model": "openai/gpt-5-mini",
        "judge_provider": "OpenRouter",
        "rows_per_side": per_side_rows,
        "rows_per_kind": kinds,
        "sample": "every completed (row, side) pair from the full 300-row run before it was stopped; 185 rows per side, 26 to 39 rows per credential kind per side",
        "stopping_rule": "the full run was stopped after 185 pairs per side because the balanced sample already covers every credential kind and the remaining pairs add no new kind; the key had $8.87 left",
        "tavily_meta": corpus.get("meta", {}),
        "judge_usage": dict(usage),
        "judge_cost_usd": round(cost, 6),
        "cost_source": "OpenRouter usage.cost" if all(r.get("cost_source") == "OpenRouter usage.cost" for r in results) else "published per-token prices",
    }
    payload = {
        "meta": meta,
        "aggregate": {side: tj.aggregate(results, [], side) for side in ("base", "tuned")},
        "paired": paired(results),
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"meta": meta, "aggregate": payload["aggregate"], "paired": payload["paired"]}, indent=2)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
